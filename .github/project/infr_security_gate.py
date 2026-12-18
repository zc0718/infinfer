#!/usr/bin/env python3
"""`infr_security`: the `.infr` container survives its own corpus, under ASan/UBSan.

Why a gate and not a note in the ledger: the 2026-12-03 sweep found three container defects and ten
graph-reader defects, fixed them in `/tmp`, and recorded "0 crash" in the gap log. Nothing in the
tree could re-run that sentence. This gate is the sentence, executable: it builds the shipped reader
with sanitizers, runs the same corpus shapes with a fixed seed, and fails if any input crashes it,
if any directed case is accepted, or if the fixture itself stops opening.

Why it is deliberately small: the corpus touches the **container** only. The graph reader's half of
that sweep (a CRC-valid payload indexing a slot table with a malicious reference) is covered where
it lives -- the C graph reader runs on the host and on eight QEMU targets through the KAT chains, and
`blob_graph.c` carries the ref check that fix added. Linking the whole runtime into a sanitizer
build here would make this gate slow enough that people stop running it, which is how the original
`/tmp` harness was lost.

为什么是门禁而不是台账里的一句话：2026-12-03 那次查出容器三处、图读取器十处缺陷，在 `/tmp` 修好
并记了"0 crash"，但树里没有任何东西能重跑这句话。本门禁就是那句话的可执行版本：用 sanitizer 构建
**已出货**的读取器、用固定种子跑同样形态的语料，任何输入崩溃、任何定向用例被接受、或基线文件打不
开，它都红。

为什么刻意做小：语料只碰**容器**。那次里图读取器那一半（CRC 合法的载荷用恶意引用索引槽表）由它
自己的位置覆盖——C 图读取器经 KAT 链在宿主与八个 QEMU 目标上跑，`blob_graph.c` 里就是那次修复
加的 ref 检查。把整个运行期拖进一个 sanitizer 构建会让这道门慢到没人跑，而 `/tmp` 那份骨架正是
这么丢的。

`--selftest` proves the gate can fail: it copies the reader, deletes the overlapping-section refusal,
and asserts the corpus then accepts a shape it must refuse.
"""
import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
DRIVER = ROOT / ".github/project/qa/infr/fuzz_driver.c"
RUNNER = ROOT / ".github/project/qa/infr/fuzz.py"
READER = ROOT / "src/format/container.c"
INCLUDE = ROOT / "include"
FORMAT = ROOT / "src/format"
FIXTURE = ROOT / "test_package/resources/format/detector.infr"

SANITIZERS = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-sanitize-recover=all"]


def build(scratch: pathlib.Path, reader: pathlib.Path) -> pathlib.Path:
    compiler = os.environ.get("CC", "cc")
    binary = scratch / "infr_fuzz_driver"
    command = [compiler, "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", *SANITIZERS,
               "-I", str(INCLUDE), "-I", str(FORMAT), str(reader), str(DRIVER), "-o", str(binary)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"[infr_security] FAIL: driver did not build\n{result.stdout}{result.stderr}")
    return binary


def corpus(scratch: pathlib.Path, driver: pathlib.Path, single: int, graph: int):
    return subprocess.run([sys.executable, str(RUNNER), "--driver", str(driver),
                           "--fixture", str(FIXTURE), "--scratch", str(scratch / "corpus"),
                           "--single", str(single), "--graph", str(graph)],
                          capture_output=True, text=True)


def selftest() -> int:
    """Mutate the reader, not the corpus: a gate whose rule can be deleted without it noticing is a
    gate that is already decorative.
    变异读取器而不是语料：一条能删掉而门禁毫无察觉的规则，等于已经是个摆设。"""
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="infr-security-selftest-"))
    try:
        weakened = scratch / "container_weakened.c"
        source = READER.read_text(encoding="utf-8")
        # Delete the line that refuses overlapping sections. The anchor is the reason string, so the
        # mutation survives any reformatting of the surrounding braces.
        # 删掉拒绝重叠段的那一行。锚点是那条理由字符串，于是周围的括号怎么重排都不影响这次变异。
        weakened_text, count = re.subn(r'[^\n]*"two sections overlap"[^\n]*\n', "\n", source)
        if count != 1:
            raise SystemExit(f"[infr_security] selftest FAIL: anchor matched {count} times")
        weakened.write_text(weakened_text, encoding="utf-8")

        driver = build(scratch, weakened)
        result = corpus(scratch, driver, single=0, graph=0)
        if result.returncode == 0:
            raise SystemExit("[infr_security] selftest FAIL: the corpus accepted a weakened reader")
        # The mutation must break *that* case for a reason the corpus names. A weakened reader can
        # also fail later (here the overlap makes the GRAPH length wrong, so the payload check
        # refuses it), and "it went red somehow" is not a proof that the deleted rule was the one
        # holding.
        # 变异必须让**那一条**用例以语料点名的理由失败。被削弱的读取器也可能在更后面失败（这里重叠
        # 让 GRAPH 长度不对，于是载荷检查拒了它），而"反正红了"并不能证明被删掉的那条规则是原来撑住
        # 它的那条。
        if "directed case 'sections overlap'" not in result.stdout:
            sys.stdout.write(result.stdout)
            raise SystemExit("[infr_security] selftest FAIL: it went red for an unexpected reason")
        print("[infr_security] selftest OK (deleting the overlap rule makes the corpus name that case)")
        return 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--single", type=int, default=1200)
    parser.add_argument("--graph", type=int, default=400)
    parser.add_argument("--keep", action="store_true", help="leave the scratch directory in place")
    parser.add_argument("--selftest", action="store_true", help="prove the gate can fail")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    if not FIXTURE.is_file():
        raise SystemExit(f"[infr_security] FAIL: fixture missing at {FIXTURE}")
    if shutil.which(os.environ.get("CC", "cc")) is None:
        raise SystemExit(f"[infr_security] FAIL: no C compiler ({os.environ.get('CC', 'cc')})")

    scratch = pathlib.Path(tempfile.mkdtemp(prefix="infr-security-"))
    try:
        driver = build(scratch, READER)
        result = corpus(scratch, driver, args.single, args.graph)
        sys.stdout.write(result.stdout)
        if result.returncode != 0:
            sys.stderr.write(result.stderr)
            raise SystemExit("[infr_security] FAIL: the corpus crashed or a directed case passed")
    finally:
        if args.keep:
            print(f"[infr_security] scratch kept at {scratch}")
        else:
            shutil.rmtree(scratch, ignore_errors=True)
    print("[infr_security] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
