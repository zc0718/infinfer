#!/usr/bin/env python3
"""APP-2 scenario-matrix reproducibility check (`--check`).

Runs `make_outputs.py --only thermal` in a temporary directory and compares the
result with the committed files under `docs/sphinx/source/_generated/`.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
FILES = ["thermal_matrix.csv", "thermal_trace.csv", "thermal_summary.txt"]


def check():
    problems = []
    generated = ROOT / "docs/sphinx/source/_generated"
    with tempfile.TemporaryDirectory(prefix="thermal-matrix-") as workdir:
        out = pathlib.Path(workdir)
        done = subprocess.run(
            [sys.executable, str(ROOT / "docs/sphinx/scripts/make_outputs.py"),
             "--only", "thermal", "--out", str(out)],
            cwd=str(ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True,
        )
        if done.returncode != 0:
            detail = (done.stderr or done.stdout or "").strip().splitlines()
            return [f"thermal rerun failed: {' | '.join(detail[:6])}"]
        for name in FILES:
            expected = generated / name
            actual = out / name
            if not expected.is_file():
                problems.append(f"{name}: committed file is missing")
            elif not actual.is_file():
                problems.append(f"{name}: rerun did not produce it")
            elif expected.read_bytes() != actual.read_bytes():
                problems.append(f"{name}: committed matrix differs from rerun")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare committed matrix with a rerun")
    parser.parse_args()
    problems = check()
    if problems:
        for problem in problems:
            print(f"[thermal_matrix] {problem}", file=sys.stderr)
        return 1
    print("[thermal_matrix] OK (3 scenarios, 63 parameters, matrix matches a rerun)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
