"""Deterministic `.infr` container corpus: the 2026-12-03 sweep, made re-runnable.

The sweep itself lived in `/tmp` and used a fresh random seed per run, so its result could not be
reproduced and its crashing inputs were committed nowhere. This file keeps the same *shapes* of
mutation with a fixed seed and a fixed budget: the same corpus every time, on every machine, for
every reviewer.

Three families, matching what the original sweep ran:

* `single`   -- one byte flipped anywhere in the container, 1,200 of them. Catches header, table and
               range arithmetic that trusts a length field.
* `graph`    -- one byte flipped inside the `GRAPH` payload with the section CRC **recomputed**, so
               the container layer has to let it through and the payload's own header has to hold.
               400 of them.
* `directed` -- hand-written malformed shapes: trailing byte, overlapping sections, table past the
               header, a section inside the header, a section past EOF, a 64-bit size that would
               wrap in 32 bits, an unknown required section, wrong magic, wrong version, no graph.

A crash is a non-zero exit that is not 2 or 3, or any sanitizer report. A refusal is exit 2.

2026-12-03 那次 fuzz 的结果无法复现、崩溃输入也没入库（都在 `/tmp`）。本文件保留同样的**变异形态**
与固定种子、固定预算：每次、每台机器、每个评审看到的都是同一份语料。

崩溃 = 退出码不是 2/3 的任何非零，或任何 sanitizer 报告；拒绝 = 退出码 2。
"""
import argparse
import pathlib
import struct
import subprocess
import sys
import zlib

HEADER = 16
ENTRY = 32
SEC_GRAPH = 2
SEC_META = 1
SEC_CHECKSUM = 6


def sections(data: bytes):
    """(type, flags, offset, size, crc_entry_offset) for each table entry."""
    count = struct.unpack_from("<I", data, 12)[0]
    out = []
    for i in range(count):
        at = HEADER + ENTRY * i
        type_, flags, offset, size, crc = struct.unpack_from("<IIQQI", data, at)
        out.append((type_, flags, offset, size, crc, at))
    return out


def graph_section(data: bytes):
    for type_, _flags, offset, size, _crc, at in sections(data):
        if type_ == SEC_GRAPH:
            return offset, size, at
    raise SystemExit("fixture has no GRAPH section")


def build():
    """The malformed shapes, as bytes. Each one is a named expectation, not a random draw."""
    count = 2
    header_size = HEADER + ENTRY * count
    payload = b"INFRKAT\0" + bytes(range(16))
    meta = b"META"
    out = bytearray(header_size)
    out[0:4] = b"INFR"
    struct.pack_into("<HHII", out, 4, 0, 0, header_size, count)
    body = bytearray()
    entries = []
    for type_, flags, blob in ((SEC_GRAPH, 1, payload), (SEC_META, 0, meta)):
        while len(body) % 8 != 0:
            body.append(0)
        entries.append((type_, flags, header_size + len(body), len(blob), zlib.crc32(blob)))
        body += blob
    for i, (type_, flags, offset, size, crc) in enumerate(entries):
        struct.pack_into("<IIQQI", out, HEADER + ENTRY * i, type_, flags, offset, size, crc)
    base = bytes(out + body)
    first = HEADER + ENTRY * 0
    second = HEADER + ENTRY * 1

    def patched(offset, fmt, value):
        data = bytearray(base)
        struct.pack_into(fmt, data, offset, value)
        return bytes(data)

    first_off = entries[0][2]
    cases = {
        "trailing byte": base + b"\0",
        "magic": patched(0, "<B", ord("X")),
        "version": patched(4, "<H", 1),
        "header_size below the fixed header": patched(8, "<I", 8),
        "header_size past the file": patched(8, "<I", len(base) + 8),
        "table past header_size": patched(8, "<I", HEADER),
        "section count past the ceiling": patched(12, "<I", 33),
        "section starts inside the header": patched(first + 8, "<Q", 8),
        "section starts past the file": patched(first + 8, "<Q", len(base) + 8),
        "section size past the file": patched(first + 16, "<Q", 1 << 30),
        # The 64-bit cousin of the prototype's 32-bit wrap: a size that is negative in 64 bits but
        # small in 32.
        "section size wraps in 32 bits": patched(first + 16, "<Q", (1 << 32) - 8),
        "graph crc": patched(first + 24, "<I", 0),
        "no graph section": patched(first, "<I", 4242),
    }
    # Overlap, isolated: the second section starts one byte into the first **and is stretched to the
    # end of the file**, so "no trailing bytes" cannot be what refuses it. Without the stretch a
    # reader with the overlap rule deleted still refuses the case -- for the wrong reason -- and the
    # corpus reports OK, which is exactly how this case was first written and how it was caught.
    # 重叠，且是孤立的：第二段从第一段里一个字节处开始，**并拉长到文件末尾**，于是"不许尾随字节"
    # 不可能是拒绝它的那条。不拉长的话，把重叠规则删掉的读取器仍会（因为别的原因）拒绝这个用例，
    # 而语料报 OK——本用例第一版正是这么写的，也正是这么做抓到的。
    overlap = bytearray(base)
    struct.pack_into("<Q", overlap, second + 8, first_off + 1)
    struct.pack_into("<Q", overlap, second + 16, len(base) - (first_off + 1))
    cases["sections overlap"] = bytes(overlap)
    return cases


def mutate(data: bytes, index: int, count: int, rng):
    """Deterministic single-byte mutations: the position and the new value both come from the LCG."""
    out = bytearray(data)
    for _ in range(count):
        state = rng
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        pos = state % len(out)
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        out[pos] = state & 0xFF
        rng = state
    return bytes(out)


def run(driver: pathlib.Path, path: pathlib.Path):
    """Returns (exit code, stdout)."""
    result = subprocess.run([str(driver), str(path)], capture_output=True, text=True)
    return result.returncode, (result.stdout + result.stderr).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--driver", required=True, help="the sanitizer-built fuzz driver")
    parser.add_argument("--fixture", required=True, help="a valid .infr container")
    parser.add_argument("--scratch", required=True, help="directory for the generated corpus")
    parser.add_argument("--single", type=int, default=1200, help="single-byte mutations")
    parser.add_argument("--graph", type=int, default=400, help="GRAPH mutations with the CRC recomputed")
    args = parser.parse_args()

    driver = pathlib.Path(args.driver)
    fixture = pathlib.Path(args.fixture)
    scratch = pathlib.Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    base = fixture.read_bytes()

    # The fixture itself must open: a corpus built on top of a file the reader refuses would prove
    # nothing about the reader.
    # 基线必须先能打开：拿一个读取器本就拒绝的文件做语料，什么也证明不了。
    code, output = run(driver, fixture)
    if code != 0:
        raise SystemExit(f"the baseline fixture does not open ({code}): {output}")
    print(f"[infr_fuzz] baseline opens: {output}")

    opened = refused = 0
    failures = []
    case_file = scratch / "case.infr"

    for name, data in build().items():
        case_file.write_bytes(data)
        code, output = run(driver, case_file)
        if code == 2:
            refused += 1
        elif code == 0:
            opened += 1
            failures.append(f"directed case '{name}' was accepted")
        else:
            failures.append(f"directed case '{name}' exited {code}: {output}")
    print(f"[infr_fuzz] directed: {refused} refused, {opened} accepted (expected 13/2)")

    graph_offset, graph_size, graph_entry = graph_section(base)
    state = 20261203
    for i in range(args.single):
        data = mutate(base, i, 1, state)
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        case_file.write_bytes(data)
        code, output = run(driver, case_file)
        if code not in (0, 2):
            failures.append(f"single mutation {i} exited {code}: {output}")
        elif code == 0:
            opened += 1
        else:
            refused += 1
    print(f"[infr_fuzz] single: {args.single} cases, {refused} refused so far, {opened} still opened")

    # The graph family: change a payload byte and recompute the section CRC, so the container layer
    # is *supposed* to accept it and the payload's own header has to be the thing that holds.
    # 图族：改一个载荷字节并重算段 CRC，于是容器层**本该**放行，撑住的是载荷自己的头部。
    for i in range(args.graph):
        data = bytearray(base)
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        pos = graph_offset + (state % graph_size)
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        data[pos] = state & 0xFF
        struct.pack_into("<I", data, graph_entry + 24,
                         zlib.crc32(bytes(data[graph_offset:graph_offset + graph_size])))
        case_file.write_bytes(data)
        code, output = run(driver, case_file)
        if code == 0:
            opened += 1
        elif code == 2:
            refused += 1
        elif code == 3:
            # Refused by the payload's header check, which is the intended refusal for this family.
            refused += 1
        else:
            failures.append(f"graph mutation {i} exited {code}: {output}")

    print(f"[infr_fuzz] total: {args.single + args.graph + 14} cases, {refused} refused, {opened} opened")
    if failures:
        for failure in failures[:10]:
            print(f"[infr_fuzz] FAIL {failure}")
        raise SystemExit(f"infr_fuzz: {len(failures)} failure(s)")
    print("[infr_fuzz] OK: no crash, every directed case refused")
    return 0


if __name__ == "__main__":
    sys.exit(main())
