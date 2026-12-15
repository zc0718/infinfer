#!/usr/bin/env python3
"""Compile every Doxygen example: the documentation's code is a build artefact.

`docs/doxygen/dox/demos/*.cxx` is not prose about the library; it is the code
the tutorial includes, and it goes stale the moment a signature changes. A
tutorial that shows code nobody compiles is a tutorial that teaches code that
does not build.

Rules:

  M1 every `demos/*.cxx` compiles as C++17 against the installed `include/`
     tree (compile-only: linking against a built library is the
     `example_outputs` check's job, not this gate's)
  M2 the example set is not empty -- a gate that compiles nothing must not be
     green

`--selftest` proves M1 fails on a broken example and passes on a valid one,
and that M2 fails on an empty directory.
"""

import argparse
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEMO_DIR = ROOT / "docs/doxygen/dox/demos"
INCLUDE = ROOT / "include"


def compile_one(source, include_dir=INCLUDE):
    """Compile one example to an object; returns an error string or None."""
    with tempfile.TemporaryDirectory(prefix="demo-gate-") as workdir:
        obj = pathlib.Path(workdir) / (pathlib.Path(source).stem + ".o")
        done = subprocess.run(
            ["c++", "-std=c++17", "-I", str(include_dir), "-c", str(source), "-o", str(obj)],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        if done.returncode != 0:
            lines = (done.stderr.strip().splitlines() or ["compile failed"])[:6]
            return " | ".join(lines)
    return None


def check(demo_dir=DEMO_DIR):
    """Compile every example under demo_dir; returns (problems, examples)."""
    examples = sorted(pathlib.Path(demo_dir).glob("*.cxx"))
    problems = []
    if not examples:
        problems.append(f"no *.cxx under {demo_dir} -- the example set is empty")
        return problems, examples
    for source in examples:
        error = compile_one(source)
        if error:
            problems.append(f"{source.name}: {error}")
    return problems, examples


def selftest():
    failures = 0
    with tempfile.TemporaryDirectory(prefix="demo-selftest-") as workdir:
        root = pathlib.Path(workdir)
        good = root / "good.cxx"
        good.write_text(
            "#include <infinfer/infinfer.h>\nint main() { return infr_kernel_init() == INFR_OK ? 0 : 1; }\n",
            encoding="utf-8",
        )
        bad = root / "bad.cxx"
        bad.write_text(
            "#include <infinfer/infinfer.h>\nint main() { return int missing_symbol(; }\n",
            encoding="utf-8",
        )
        wrong_api = root / "wrong_api.cxx"
        wrong_api.write_text(
            "#include <infinfer/infinfer.h>\nint main() { return infr_does_not_exist(0); }\n",
            encoding="utf-8",
        )

        if compile_one(good) is not None:
            failures += 1
            print(f"[demo:selftest] FAIL a valid example should compile: {compile_one(good)}")
        if compile_one(bad) is None:
            failures += 1
            print("[demo:selftest] FAIL a syntax error should not compile")
        if compile_one(wrong_api) is None:
            failures += 1
            print("[demo:selftest] FAIL an undeclared infr_* call should not compile")

        empty = root / "empty"
        empty.mkdir()
        problems, _ = check(empty)
        if not any("empty" in p for p in problems):
            failures += 1
            print(f"[demo:selftest] FAIL an empty example set should fail, got {problems}")

        ok_dir = root / "ok"
        ok_dir.mkdir()
        (ok_dir / "good.cxx").write_text(good.read_text(encoding="utf-8"), encoding="utf-8")
        problems, _ = check(ok_dir)
        if problems:
            failures += 1
            print(f"[demo:selftest] FAIL a directory with one valid example should pass, got {problems}")

    if failures:
        print(f"[demo:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[demo:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove the compile rule can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    problems, examples = check()
    if problems:
        for problem in problems:
            print(f"[demo] {problem}", file=sys.stderr)
        print(f"[demo] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print(f"[demo] OK ({len(examples)} example(s) compiled: {', '.join(p.name for p in examples)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
