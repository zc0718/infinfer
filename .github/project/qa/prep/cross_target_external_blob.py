#!/usr/bin/env python3
"""Cross-target same-blob check for v8 external weights (C-02.6).

Builds one v8 `.infr` container with a payload-less external-weight slot, then
compiles the same product source tree and the same harness for the host and for
the house `arm-toolchain/11.3.rel1` ARMv7 Linux target. Both run on the same
blob file and must print the same zero-copy/state/constants/output line; the
QEMU leg is the target evidence and no wall-clock claim is made.

Usage:
    python3 .github/project/qa/prep/cross_target_external_blob.py
    python3 .github/project/qa/prep/cross_target_external_blob.py --available
    python3 .github/project/qa/prep/cross_target_external_blob.py --selftest

Exit codes: 0 = check passed, 1 = check failed, 3 = host cannot run the
cross-target leg (no house compiler or qemu-arm); the CI hook asks --available
first and prints the reason instead of treating a missing toolchain as a red
gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[4]
HERE = pathlib.Path(__file__).resolve().parent
HARNESS = HERE / "cross_target_external_blob.cpp"
BOARD = ROOT / ".github" / "project" / "qa" / "boards" / "armv7hf-linux.json"
CACHE = pathlib.Path(os.environ.get("INFRINFER_QA_CACHE", pathlib.Path.home() / ".cache" / "infinfer" / "qa")) / "cross-target"
ELEMENTS = 8
WEIGHT_BYTES = ELEMENTS * 4
EXPECTED_FRAGMENTS = ("external_count=1", "external_bytes=32", "state_used=0", "constants=0", "out0=40400000",
                      "out7=41200000")


def board_record() -> dict:
    try:
        value = json.loads(BOARD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def house_arm_tools() -> tuple[pathlib.Path, pathlib.Path] | None:
    """The house ARM Linux compiler pair selected by the board's version probe."""
    toolchain = board_record().get("toolchain") or {}
    probe = str(toolchain.get("version_probe") or "11.3")
    candidates = sorted(pathlib.Path.home().glob(".conan2/p/b/arm-*/p/bin/arm-none-linux-gnueabihf-gcc"))
    for cc in candidates:
        cxx = cc.with_name("arm-none-linux-gnueabihf-g++")
        if not cxx.is_file():
            continue
        done = subprocess.run([str(cc), "--version"], capture_output=True, text=True, check=False)
        first = (done.stdout.splitlines() or [""])[0]
        if probe in first:
            return cc, cxx
    return None


def available() -> str | None:
    if not BOARD.is_file():
        return f"missing board record {BOARD}"
    if house_arm_tools() is None:
        return ("no house arm-none-linux-gnueabihf compiler reporting the board version probe "
                f"in the Conan cache")
    if shutil.which("qemu-arm") is None:
        return "qemu-arm is not on PATH"
    return None


def fixture() -> tuple[bytes, bytes]:
    sys.path.insert(0, str(ROOT / "api" / "infinfer_import"))
    import blobfmt  # noqa: E402

    weights = (b"\x00\x00\x00\x40" * ELEMENTS)  # 2.0F x 8
    graph = blobfmt.build(
        [
            ("input", [ELEMENTS], b"", blobfmt.DTYPE_F32, None),
            ("weight", [ELEMENTS], b"", blobfmt.DTYPE_F32, None),
            ("output", [ELEMENTS], b"", blobfmt.DTYPE_F32, None),
        ],
        [
            {"op": "input", "inputs": [], "outputs": ["input"]},
            {"op": "add", "inputs": ["input", "weight"], "outputs": ["output"]},
            {"op": "output", "inputs": ["output"], "outputs": []},
        ],
        version=blobfmt.VERSION_V8,
    )
    table = blobfmt.encode_external_table([
        {
            "slot_index": 1,
            "offset": 0,
            "length": WEIGHT_BYTES,
            "crc32": blobfmt.container_crc32(weights),
        }
    ])
    return blobfmt.container_from_graph(graph, external_table=table), weights


def source_list() -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    c_sources = sorted((ROOT / "src").rglob("*.c"))
    cpp_sources = sorted((ROOT / "src").rglob("*.cpp"))
    return c_sources, cpp_sources


def cache_key(cc_version: str, target: str) -> str:
    digest = hashlib.sha256()
    digest.update(target.encode("utf-8"))
    digest.update(cc_version.encode("utf-8"))
    digest.update(HARNESS.read_bytes())
    c_sources, cpp_sources = source_list()
    for path in [*c_sources, *cpp_sources]:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def compile_one(cmd: list[str]) -> str | None:
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        return done.stderr.strip() or done.stdout.strip() or "compiler failed"
    return None


def build_binary(target: str) -> pathlib.Path:
    c_sources, cpp_sources = source_list()
    if target == "arm":
        tools = house_arm_tools()
        assert tools is not None
        cc, cxx = tools
        machine = ["-march=armv7-a", "-mfpu=neon-vfpv4", "-mfloat-abi=hard"]
        link_flags = ["-static"]
        version_cmd = [str(cc), "--version"]
    else:
        cc = pathlib.Path(os.environ.get("CC", "cc"))
        cxx = pathlib.Path(os.environ.get("CXX", "c++"))
        machine = []
        link_flags = []
        version_cmd = [str(cc), "--version"]
    version = subprocess.run(version_cmd, capture_output=True, text=True, check=False).stdout.splitlines()
    version_text = version[0] if version else ""
    out_dir = CACHE / f"{target}-{cache_key(version_text, target)}"
    exe = out_dir / f"cross_target_external_blob_{target}"
    if exe.is_file():
        return exe
    out_dir.mkdir(parents=True, exist_ok=True)
    c_flags = [*machine, "-O2", "-std=c11", "-ffp-contract=off", "-I", str(ROOT / "include")]
    cpp_flags = [*machine, "-O2", "-std=c++17", "-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics",
                 "-ffp-contract=off", "-I", str(ROOT / "include")]
    jobs: list[tuple[list[str], pathlib.Path]] = []
    objects: list[pathlib.Path] = []
    for index, path in enumerate(c_sources):
        obj = out_dir / f"c_{index:03d}_{path.stem}.o"
        objects.append(obj)
        jobs.append(([str(cc), *c_flags, "-c", str(path), "-o", str(obj)], obj))
    for index, path in enumerate(cpp_sources):
        obj = out_dir / f"cpp_{index:03d}_{path.stem}.o"
        objects.append(obj)
        jobs.append(([str(cxx), *cpp_flags, "-c", str(path), "-o", str(obj)], obj))
    harness_obj = out_dir / "harness.o"
    objects.append(harness_obj)
    jobs.append(([str(cxx), *cpp_flags, "-c", str(HARNESS), "-o", str(harness_obj)], harness_obj))
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() or 4)) as pool:
        for error in pool.map(compile_one, (command for command, _ in jobs)):
            if error:
                errors.append(error)
    if errors:
        raise SystemExit("cross_target_external_blob: compile failed:\n" + "\n".join(errors[:5]))
    done = subprocess.run(
        [str(cxx), *machine, *link_flags, *[str(obj) for obj in objects], "-lm", "-o", str(exe)],
        capture_output=True, text=True, check=False,
    )
    if done.returncode != 0:
        raise SystemExit(
            "cross_target_external_blob: link failed:\n" + (done.stderr.strip() or done.stdout.strip())
        )
    return exe


def run_target(exe: pathlib.Path, blob: pathlib.Path, weights: pathlib.Path, target: str) -> subprocess.CompletedProcess:
    if target == "arm":
        cmd = ["qemu-arm", "-cpu", "cortex-a7", str(exe), str(blob), str(weights)]
    else:
        cmd = [str(exe), str(blob), str(weights)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)


def check(selftest: bool = False) -> int:
    reason = available()
    if reason is not None:
        print(f"[cross-target] SKIP {reason}")
        return 3
    blob_bytes, weights = fixture()
    with tempfile.TemporaryDirectory(prefix="cross-target-ext-") as workdir:
        work = pathlib.Path(workdir)
        blob_path = work / "external_v8.infr"
        weights_path = work / "weights.bin"
        blob_path.write_bytes(blob_bytes)
        weights_path.write_bytes(weights)
        host_exe = build_binary("host")
        arm_exe = build_binary("arm")
        host = run_target(host_exe, blob_path, weights_path, "host")
        arm = run_target(arm_exe, blob_path, weights_path, "arm")
        host_line = host.stdout.strip()
        arm_line = arm.stdout.strip()
        if host.returncode != 0 or arm.returncode != 0 or host_line != arm_line:
            print(f"[cross-target] FAIL host_rc={host.returncode} arm_rc={arm.returncode}\n"
                  f"  host: {host_line or host.stderr.strip()}\n  arm: {arm_line or arm.stderr.strip()}")
            return 1
        missing = [token for token in EXPECTED_FRAGMENTS if token not in arm_line]
        if missing:
            print(f"[cross-target] FAIL missing expected fields {missing}: {arm_line}")
            return 1
        print(f"[cross-target] OK same blob {hashlib.sha256(blob_bytes).hexdigest()[:12]} "
              f"host == qemu-arm ({arm_line})")
        if selftest:
            tampered = bytearray(weights)
            tampered[0] ^= 0xFF
            weights_path.write_bytes(bytes(tampered))
            bad = run_target(host_exe, blob_path, weights_path, "host")
            if bad.returncode == 0:
                print("[cross-target] SELFTEST FAIL tampered weights still passed")
                return 1
            print("[cross-target] SELFTEST ok tampered caller bytes are refused")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true", help="only report whether the leg can run")
    parser.add_argument("--selftest", action="store_true", help="also prove tampered bytes fail")
    args = parser.parse_args()
    if args.available:
        reason = available()
        if reason is None:
            print("[cross-target] available")
            return 0
        print(f"[cross-target] {reason}")
        return 3
    return check(selftest=args.selftest)


if __name__ == "__main__":
    sys.exit(main())
