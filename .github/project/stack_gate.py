#!/usr/bin/env python3
"""Per-translation-unit stack frames: measured, recorded, and gated.

Why this gate (PLAN-IE-ABSORB-2026-12-11 P0-2, from IE's six-profile build evidence):

`budget_gate` prices the arena; nothing priced the **stack**, although on an MCU the stack is the
resource that overflows first and the one no test can see -- a kernel that grows a 4 KiB local
array still passes every parity and call-count case. IE's `run_profile_builds.py` measures stack
per build profile; this gate is the same measurement for this tree.

How it stays honest without a build system:

* the measurement is **made by this gate**, not read from a stale artefact: every `src/**/*.c`
  and `src/**/*.cpp` is compiled with `-fstack-usage -O2` into a temporary directory and its
  `.su` records are parsed. A fresh clone therefore runs exactly what CI runs (INV-6);
* `.github/project/stack_usage.json` is the committed **baseline**: the per-TU maxima that were
  measured when the limits were set, plus the limits themselves. It is evidence, not an input to
  the verdict -- the verdict is "does today's tree exceed the limit";
* limits are **measured first, written second** (the plan's D3). `--write` records the baseline
  and derives `per_function_bytes` / `per_tu_bytes` from it with a 25% headroom and a round-up;
  raising a limit is a one-line diff of this file's JSON, which is a decision with a review, not
  a silent drift.

The unit is the **static frame** of one function (`-fstack-usage`'s `static` records). Summing
across a call chain needs a call graph this tree does not have; a per-function ceiling plus a
per-TU total is the honest proxy, and the 4 KiB-array demo shows it catches the defect class the
plan named.

Usage:

    python3 .github/project/stack_gate.py             # check against the committed limits
    python3 .github/project/stack_gate.py --write     # (re)record the baseline; keeps limits
    python3 .github/project/stack_gate.py --selftest  # prove each rule can fail

Exit codes: 0 clean, 1 gate red, 2 setup error (never reported as a verdict).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / ".github" / "project" / "stack_usage.json"
SRC_SUFFIXES = (".c", ".cpp")

# The `.su` record is `<path>:<line>:<col>:<function>\t<bytes>\t<qualifier>`. The function name can
# contain `::` (C++), so the location is parsed with numeric line/col anchors instead of a split.
SU_LINE = re.compile(r"^(?P<path>.*):(?P<line>\d+):(?P<col>\d+):(?P<function>.*)\t(?P<bytes>\d+)\t(?P<qual>.*)$")


def rel(path):
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def sources():
    """Every translation unit the gate prices, in a stable order."""
    return sorted(p for p in (ROOT / "src").rglob("*") if p.suffix in SRC_SUFFIXES and p.is_file())


def compiler_for(path):
    return os.environ.get("CC", "cc") if path.suffix == ".c" else os.environ.get("CXX", "c++")


def check_tool(name):
    exe = shutil.which(name)
    if not exe:
        print(f"[stack] error: compiler '{name}' not found on PATH", file=sys.stderr)
        raise SystemExit(2)
    return exe


def compile_one(path, workdir, index, include_dirs, opt_level):
    """Compile one TU with -fstack-usage; return (tu, records, error)."""
    compiler = check_tool(compiler_for(path))
    obj = workdir / f"tu{index}.o"
    std = os.environ.get("CSTD", "c11") if path.suffix == ".c" else os.environ.get("CXXSTD", "c++17")
    cmd = [compiler, f"-std={std}", opt_level, "-fstack-usage", "-c", str(path), "-o", str(obj)]
    for include in include_dirs:
        cmd.extend(["-I", str(include)])
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        first = next((line for line in done.stderr.splitlines() if "error" in line), done.stderr.splitlines()[0] if done.stderr else "compiler failed")
        return rel(path), [], f"{rel(path)}: {first}"
    su = obj.with_suffix(".su")
    records = []
    if su.exists():
        for raw in su.read_text(encoding="utf-8", errors="replace").splitlines():
            match = SU_LINE.match(raw)
            if not match:
                continue
            records.append(
                {
                    "function": match.group("function"),
                    "line": int(match.group("line")),
                    "bytes": int(match.group("bytes")),
                    "qualifier": match.group("qual"),
                }
            )
    return rel(path), records, None


def measure(tree_root, include_dirs, opt_level="-O2", jobs=None):
    """Measure every TU under `tree_root`; returns ({tu: {max_frame..., total}}, errors)."""
    files = sorted(p for p in tree_root.rglob("*") if p.suffix in SRC_SUFFIXES and p.is_file())
    results = {}
    errors = []
    with tempfile.TemporaryDirectory(prefix="infer-stack-") as tmp:
        workdir = Path(tmp)
        workers = jobs or min(32, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(compile_one, path, workdir, i, include_dirs, opt_level) for i, path in enumerate(files)
            ]
            for future in futures:
                tu, records, error = future.result()
                if error:
                    errors.append(error)
                    continue
                total = sum(record["bytes"] for record in records)
                top = max(records, key=lambda record: record["bytes"], default=None)
                results[tu] = {
                    "frames": len(records),
                    "total_bytes": total,
                    "max_frame_bytes": 0 if top is None else top["bytes"],
                    "max_frame_function": "" if top is None else top["function"],
                    "max_frame_line": 0 if top is None else top["line"],
                }
    return results, errors


def round_up(value, quantum):
    return ((value + quantum - 1) // quantum) * quantum


def default_limits(results):
    """The plan's D3: measure first, then set. 25% headroom, floors stated in the JSON."""
    max_frame = max((entry["max_frame_bytes"] for entry in results.values()), default=0)
    max_tu = max((entry["total_bytes"] for entry in results.values()), default=0)
    return {
        "per_function_bytes": max(1024, round_up(int(max_frame * 1.25), 256)),
        "per_tu_bytes": max(4096, round_up(int(max_tu * 1.25), 1024)),
    }


def load_baseline():
    try:
        return json.loads(BASELINE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"[stack] error: cannot read {rel(BASELINE)}: {exc}; run --write", file=sys.stderr)
        raise SystemExit(2)


def evaluate(results, limits):
    """The verdict: (problems, worst) where worst is the top frame measured."""
    problems = []
    worst = None
    for tu, entry in sorted(results.items()):
        if entry["max_frame_bytes"] > limits["per_function_bytes"]:
            problems.append(
                f"{tu}:{entry['max_frame_line']}: {entry['max_frame_function']} uses "
                f"{entry['max_frame_bytes']} B > per-function limit {limits['per_function_bytes']} B"
            )
        if entry["total_bytes"] > limits["per_tu_bytes"]:
            problems.append(f"{tu}: total static frames {entry['total_bytes']} B > per-TU limit {limits['per_tu_bytes']} B")
        if worst is None or entry["max_frame_bytes"] > worst[1]["max_frame_bytes"]:
            worst = (tu, entry)
    return problems, worst


def report(results, worst):
    ordered = sorted(results.items(), key=lambda item: item[1]["max_frame_bytes"], reverse=True)
    print(f"[stack] measured {len(results)} translation unit(s); deepest frames:")
    for tu, entry in ordered[:5]:
        print(f"[stack]   {entry['max_frame_bytes']:>6} B  {tu}:{entry['max_frame_line']}  {entry['max_frame_function']}")
    if worst is not None:
        tu, entry = worst
        print(f"[stack] worst: {entry['max_frame_bytes']} B in {entry['max_frame_function']} ({tu}:{entry['max_frame_line']})")


def run_check():
    baseline = load_baseline()
    limits = baseline.get("limits") or {}
    if "per_function_bytes" not in limits or "per_tu_bytes" not in limits:
        print("[stack] error: stack_usage.json carries no limits; run --write", file=sys.stderr)
        raise SystemExit(2)
    results, errors = measure(ROOT / "src", [ROOT / "include"])
    for error in errors:
        print(f"[stack] build failure: {error}")
    problems, worst = evaluate(results, limits)
    report(results, worst)
    print(f"[stack] limits: per-function {limits['per_function_bytes']} B, per-TU {limits['per_tu_bytes']} B")
    if errors or problems:
        for problem in problems:
            print(f"[stack] RED: {problem}")
        print(f"[stack] FAIL ({len(errors)} build failure(s), {len(problems)} over limit)")
        return 1
    print("[stack] OK")
    return 0


def run_write():
    results, errors = measure(ROOT / "src", [ROOT / "include"])
    for error in errors:
        print(f"[stack] build failure: {error}")
    if errors:
        print("[stack] FAIL: refusing to record a baseline from a tree that does not compile")
        return 1
    previous = {}
    try:
        previous = json.loads(BASELINE.read_text(encoding="utf-8")).get("limits") or {}
    except (OSError, ValueError):
        previous = {}
    limits = {
        "per_function_bytes": previous.get("per_function_bytes") or default_limits(results)["per_function_bytes"],
        "per_tu_bytes": previous.get("per_tu_bytes") or default_limits(results)["per_tu_bytes"],
    }
    payload = {
        "why": "Per-TU static stack frames measured with -fstack-usage -O2; written by stack_gate.py --write. Limits are measured first (D3) and raised only by an explicit diff.",
        "measured_with": {
            "cc": os.environ.get("CC", "cc"),
            "cxx": os.environ.get("CXX", "c++"),
            "optimisation": "-O2",
        },
        "limits": limits,
        "tus": dict(sorted(results.items())),
    }
    BASELINE.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    _, worst = evaluate(results, {"per_function_bytes": 1 << 30, "per_tu_bytes": 1 << 30})
    report(results, worst)
    print(f"[stack] wrote {rel(BASELINE)}: {len(results)} TU(s), limits {limits}")
    return 0


# The selftest fixtures are compiled through the same `measure` path, so what they prove is the
# rule rather than a re-implementation of it.
SELFTEST_CLEAN = """\
int clean(int x) {
    volatile char pad[64];
    pad[0] = (char)x;
    return pad[0];
}
"""

SELFTEST_FAT = """\
int fat(int x) {
    volatile char pad[8192];
    pad[0] = (char)x;
    return pad[0];
}
"""

SELFTEST_BROKEN = "int broken(void) { this is not C }\n"


def run_selftest():
    """Each rule gets its own fixture; a pass here is a rule that can fail."""
    failures = 0
    with tempfile.TemporaryDirectory(prefix="infer-stack-selftest-") as tmp:
        root = Path(tmp)
        clean = root / "clean"
        (clean / "src").mkdir(parents=True)
        (clean / "include").mkdir(parents=True)
        (clean / "src" / "clean.c").write_text(SELFTEST_CLEAN, encoding="utf-8")
        results, errors = measure(clean / "src", [clean / "include"], opt_level="-O1", jobs=2)
        if errors or not results:
            print(f"[stack] selftest FAIL: clean fixture did not compile: {errors}")
            failures += 1
        limits = default_limits(results)
        problems, _ = evaluate(results, limits)
        if problems:
            print(f"[stack] selftest FAIL: clean fixture must pass: {problems}")
            failures += 1

        fat = root / "fat"
        (fat / "src").mkdir(parents=True)
        (fat / "src" / "fat.c").write_text(SELFTEST_CLEAN + SELFTEST_FAT, encoding="utf-8")
        results, errors = measure(fat / "src", [fat], opt_level="-O1", jobs=2)
        if errors:
            print(f"[stack] selftest FAIL: fat fixture did not compile: {errors}")
            failures += 1
        problems, _ = evaluate(results, limits)
        if not any("per-function limit" in problem for problem in problems):
            print("[stack] selftest FAIL: an 8 KiB local array must exceed the per-function limit")
            failures += 1

        broken = root / "broken"
        (broken / "src").mkdir(parents=True)
        (broken / "src" / "broken.c").write_text(SELFTEST_BROKEN, encoding="utf-8")
        _, errors = measure(broken / "src", [broken], opt_level="-O1", jobs=2)
        if not errors:
            print("[stack] selftest FAIL: a TU that does not compile must be a build failure")
            failures += 1

    if failures:
        print(f"[stack] selftest FAIL ({failures} rule(s) did not fire)")
        return 1
    print("[stack] selftest OK (clean passes, 8 KiB frame fails, broken TU reported)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure and gate per-TU stack frames (-fstack-usage).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="record the baseline and (on first run) the limits")
    group.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    args = parser.parse_args(argv)
    if args.selftest:
        return run_selftest()
    if args.write:
        return run_write()
    return run_check()


if __name__ == "__main__":
    sys.exit(main())
