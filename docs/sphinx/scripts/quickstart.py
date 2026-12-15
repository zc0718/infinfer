#!/usr/bin/env python3
"""Run one application prototype on the host with one command.

The six prototypes are the same C++ examples the Doxygen case pages include.
This script compiles the library once, links the selected example, runs it, and
prints the program's output. No board, cross compiler, or emulator is needed.
The `thermal` prototype is the second plant of the merged adaptive-control page.

Usage::

    python3 docs/sphinx/scripts/quickstart.py nnpid
    python3 docs/sphinx/scripts/quickstart.py all
    python3 docs/sphinx/scripts/quickstart.py --out-dir DIR all
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_outputs  # noqa: E402

ROOT = make_outputs.ROOT
DEMOS = ROOT / "docs/doxygen/dox/demos"
CASES = {
    "nnpid": ("adaptive-pid.cxx", "run"),
    "thermal": ("adaptive-thermal.cxx", "run"),
    "vision": ("vision-detector.cxx", "fixture:test_package/resources/kat/detector"),
    "digit": ("digit-recognizer.cxx", "fixture:test_package/resources/kat/digit"),
    "audio": ("real-time-audio.cxx", "plain"),
    "llm": ("mcu-llm.cxx", "fixture:test_package/resources/kat/minimind_q8"),
}


def run_case(case, build_dir, c_archive, cpp_archive):
    source_name, mode = CASES[case]
    source = DEMOS / source_name
    exe = make_outputs._link_example(source, build_dir, c_archive, cpp_archive, f"quick_{case}")
    with tempfile.TemporaryDirectory(prefix=f"quickstart-{case}-") as out_dir:
        argv = [str(exe)]
        if mode == "run":
            argv.append(out_dir)
        elif mode.startswith("fixture:"):
            argv.append(str(ROOT / mode.split(":", 1)[1]))
        done = subprocess.run(argv, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True)
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip().splitlines()
        raise RuntimeError(f"{case}: failed ({done.returncode}): {' | '.join(detail[:6])}")
    return done.stdout.strip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=[*CASES, "all"], help="which prototype to run")
    parser.add_argument("--out-dir", default=None,
                        help="write quickstart_<case>.txt files here instead of only printing")
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    selected = list(CASES) if args.case == "all" else [args.case]
    try:
        with tempfile.TemporaryDirectory(prefix="quickstart-build-") as temporary:
            work = pathlib.Path(temporary)
            c_archive, cpp_archive = make_outputs.build_library(work)
            outputs = {case: run_case(case, work, c_archive, cpp_archive) for case in selected}
    except Exception as exc:  # pragma: no cover - command errors are reported verbatim
        print(f"[quickstart] FAIL: {exc}", file=sys.stderr)
        return 1

    if args.case == "all":
        combined = "".join(f"=== {case} ===\n{outputs[case]}" for case in selected)
        if out_dir is None:
            sys.stdout.write(combined)
        else:
            for case in selected:
                (out_dir / f"quickstart_{case}.txt").write_text(outputs[case], encoding="utf-8", newline="\n")
            (out_dir / "quickstart_all.txt").write_text(combined, encoding="utf-8", newline="\n")
            print(f"[quickstart] OK: wrote {', '.join(f'quickstart_{c}.txt' for c in [*selected, 'all'])}")
    else:
        output = outputs[args.case]
        if out_dir is None:
            sys.stdout.write(output)
        else:
            target = out_dir / f"quickstart_{args.case}.txt"
            target.write_text(output, encoding="utf-8", newline="\n")
            print(f"[quickstart] OK: wrote {target.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
