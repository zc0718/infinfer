#!/usr/bin/env python3
"""C-04 VLEN matrix evidence: run the RVV done cells at QEMU VLEN 128/256/512 and
verify the platform VLEN query reports the runtime width, not only the compile-time floor.

The house `rv-toolchain/14.3.rel1` Linux compiler is resolved through the
`rv64-linux` board's `version_probe`; the probe links only the kernel tier sources
and the backend registry, then runs under `qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=N`.
Every RVV `done` cell is compared with its scalar reference (bitwise where the
existing parity contract says bitwise, float window for exp/tanh/sum/fc), and
the matrix `done/todo/na` counts are recorded for the C-04 audit.

Usage:
    python3 .github/project/qa/prep/vlen_matrix.py [--available|--selftest|--write]

Exit codes: 0 pass, 1 fail, 3 unavailable (no house RV compiler / qemu-riscv64).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[4]
HERE = pathlib.Path(__file__).resolve().parent
PROBE = HERE / "vlen_matrix_probe.c"
BOARD = ROOT / ".github" / "project" / "qa" / "boards" / "rv64-linux.json"
RECORD = HERE / "vlen_matrix_result.json"
CACHE = pathlib.Path(os.environ.get("INFRINFER_QA_CACHE", pathlib.Path.home() / ".cache" / "infinfer" / "qa")) / "vlen"
VLENS = (128, 256, 512)


def board_record():
    try:
        return json.loads(BOARD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def house_rvcc():
    toolchain = board_record().get("toolchain") or {}
    triplet = str(toolchain.get("triplet") or "riscv64-buildroot-linux-gnu")
    probe = str(toolchain.get("version_probe") or "14.3")
    for cc in sorted(pathlib.Path.home().glob(f".conan2/p/b/rv-*/p/bin/{triplet}-gcc")):
        done = subprocess.run([str(cc), "--version"], capture_output=True, text=True, check=False)
        first = (done.stdout.splitlines() or [""])[0]
        if probe in first:
            return cc, first
    return None, None


def available():
    if not BOARD.is_file():
        return f"missing board record {BOARD}"
    cc, _ = house_rvcc()
    if cc is None:
        return "no house riscv64-buildroot-linux-gnu-gcc reporting the rv64-linux version probe"
    if shutil.which("qemu-riscv64") is None:
        return "qemu-riscv64 is not on PATH"
    return None


def kernel_sources():
    sources = [ROOT / "src/kernel/contract.c", ROOT / "src/kernel/dispatch.c",
               ROOT / "src/backend/backend_registry.c", ROOT / "src/runtime/dtype.c"]
    for tier in sorted((ROOT / "src/kernel").iterdir()):
        if tier.is_dir():
            sources += sorted(tier.glob("*.c"))
    return sorted(set(sources))


def cache_key(cc_version: str) -> str:
    digest = hashlib.sha256()
    digest.update(cc_version.encode("utf-8"))
    digest.update(PROBE.read_bytes())
    for path in kernel_sources():
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def build_probe():
    cc, cc_version = house_rvcc()
    assert cc is not None and cc_version is not None
    out_dir = CACHE / cache_key(cc_version)
    exe = out_dir / "vlen_matrix_probe"
    if exe.is_file():
        return exe
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = ["-O2", "-std=c11", "-march=rv64gcv", "-mabi=lp64d", "-ffp-contract=off",
             "-I", str(ROOT / "include"), "-I", str(ROOT / "src/kernel")]
    objects = []
    for index, src in enumerate([*kernel_sources(), PROBE]):
        obj = out_dir / f"obj_{index:03d}_{src.stem}.o"
        objects.append(obj)
        done = subprocess.run([str(cc), *flags, "-c", str(src), "-o", str(obj)],
                              capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"vlen_matrix: compile failed {src}: {done.stderr[-2000:]}")
    done = subprocess.run([str(cc), "-march=rv64gcv", "-mabi=lp64d", "-static",
                           *[str(obj) for obj in objects], "-lm", "-o", str(exe)],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"vlen_matrix: link failed: {done.stderr[-2000:]}")
    return exe


def run_vlen(exe, vlen):
    cmd = ["qemu-riscv64", "-cpu", f"rv64,v=true,vext_spec=v1.0,vlen={vlen}", str(exe), str(vlen)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)


def matrix_review():
    matrix = yaml.safe_load((ROOT / "src/kernel/matrix.yml").read_text(encoding="utf-8"))
    counts = collections.Counter()
    todo = []
    na = []
    done = []
    for name, entry in (matrix.get("kernels") or {}).items():
        pairs = [tuple(pair) for pair in (entry.get("dtype_quant") or [])]
        claim = (entry.get("tiers") or {}).get("rvv")
        if isinstance(claim, str):
            resolved = {pair: claim for pair in pairs}
        elif isinstance(claim, dict):
            resolved = {tuple(key.split("/")): value for key, value in claim.items()}
        else:
            resolved = {}
        for pair in pairs:
            status = resolved.get(pair, "absent")
            counts[status] += 1
            if status == "done":
                done.append(f"{name}/{pair[0]}/{pair[1]}")
            elif status == "todo":
                todo.append(f"{name}/{pair[0]}/{pair[1]}")
            elif status == "na":
                na.append(f"{name}/{pair[0]}/{pair[1]}")
    return {
        "counts": dict(sorted(counts.items())),
        "done_cells": len(done),
        "todo_cells": len(todo),
        "na_cells": len(na),
        "todo_fp16": [cell for cell in todo if "/fp16/" in cell],
        "todo_int8": [cell for cell in todo if "/int8/" in cell],
        "todo_other": [cell for cell in todo if "/fp16/" not in cell and "/int8/" not in cell],
        "na_cells_list": na,
    }


def measure(write=False):
    reason = available()
    if reason is not None:
        print(f"[vlen] SKIP {reason}")
        return 3
    cc, cc_version = house_rvcc()
    assert cc is not None
    qemu_version = (subprocess.run(["qemu-riscv64", "--version"], capture_output=True, text=True,
                                   check=False).stdout.splitlines() or [""])[0]
    exe = build_probe()
    review = matrix_review()
    rows = []
    for vlen in VLENS:
        done = run_vlen(exe, vlen)
        line = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
        expected = f"VLEN_MATRIX_OK vlen={vlen} platform_vlen={vlen} cells={review['done_cells']}"
        if done.returncode != 0 or expected not in line:
            print(f"[vlen] FAIL vlen={vlen} rc={done.returncode} out={line!r} err={done.stderr.strip()[-400:]!r}")
            return 1
        print(f"[vlen] PASS {line}")
        rows.append({"vlen_bits": vlen, "result": line})
    record = {
        "schema": 1,
        "claim_level": "instruction/correctness evidence only; no qemu timing as chip performance",
        "toolchain": {"compiler": cc_version, "triplet": "riscv64-buildroot-linux-gnu", "package": "rv-toolchain/14.3.rel1"},
        "qemu": qemu_version,
        "vlen_rows": rows,
        "cells_checked": review["done_cells"],
        "matrix_review": review,
        "note": ("D-07(a): in-tree RVV stays the bare-metal fallback/oracle; the 32 done cells now "
                 "include the FP16 hottest-path vector cells and int8 add/sub, while the remaining "
                 "todo cells stay open by trigger and the na cells are recorded as not-applicable."),
    }
    if write:
        RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"[vlen] wrote {RECORD.relative_to(ROOT)}")
    return record


def check_record(record, review):
    problems = []
    if not isinstance(record, dict) or record.get("schema") != 1:
        return ["record: missing schema 1"]
    rows = record.get("vlen_rows")
    if not isinstance(rows, list) or [row.get("vlen_bits") for row in rows if isinstance(row, dict)] != list(VLENS):
        problems.append(f"record: vlen_rows must cover {list(VLENS)}")
    if record.get("cells_checked") != review["done_cells"]:
        problems.append("record: cells_checked disagrees with the current matrix done count")
    if record.get("matrix_review") != review:
        problems.append("record: matrix_review disagrees with the current matrix RVV cells")
    if not str(record.get("toolchain", {}).get("version_probe", "")).startswith("14.3") and \
            "14.3" not in str(record.get("toolchain", {}).get("compiler", "")):
        problems.append("record: toolchain version is not the house 14.3 regression")
    return problems


def selftest():
    record = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.is_file() else {}
    review = matrix_review()
    bad = json.loads(json.dumps(record))
    bad["matrix_review"]["done_cells"] = -1
    if check_record(bad, review):
        print("[vlen:selftest] PASS a stale matrix review is red")
    else:
        print("[vlen:selftest] FAIL a stale matrix review stayed green")
        return 1
    if record and not check_record(record, review):
        bad_toolchain = json.loads(json.dumps(record))
        bad_toolchain.setdefault("toolchain", {})["compiler"] = "riscv64-buildroot-linux-gnu-gcc 12.3.0"
        if check_record(bad_toolchain, review):
            print("[vlen:selftest] PASS a non-house toolchain record is red")
        else:
            print("[vlen:selftest] FAIL a non-house toolchain record stayed green")
            return 1
    reason = available()
    if reason is not None:
        print(f"[vlen:selftest] SKIP runtime leg {reason} (record check already ran)")
        return 0
    exe = build_probe()
    done = run_vlen(exe, 256)
    wrong = subprocess.run(
        ["qemu-riscv64", "-cpu", "rv64,v=true,vext_spec=v1.0,vlen=256", str(exe), "128"],
        capture_output=True, text=True, check=False, timeout=120,
    )
    if wrong.returncode == 0 or "platform vlen=256 expected=128" not in wrong.stdout:
        print(f"[vlen:selftest] FAIL runtime vlen mismatch was not detected: rc={wrong.returncode} "
              f"out={wrong.stdout.strip()!r} normal={done.stdout.strip()!r}")
        return 1
    print("[vlen:selftest] PASS runtime VLEN 256 is reported and a stale 128 expectation is rejected")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true", help="check the committed record against the matrix")
    args = parser.parse_args()
    if args.available:
        reason = available()
        if reason:
            print(f"[vlen] unavailable: {reason}")
            return 3
        print("[vlen] available")
        return 0
    if args.selftest:
        return selftest()
    if args.check:
        record = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.is_file() else {}
        problems = check_record(record, matrix_review())
        for problem in problems:
            print(f"[vlen] {problem}")
        print(f"[vlen] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s))")
        return 0 if not problems else 1
    result = measure(write=args.write)
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    sys.exit(main())
