#!/usr/bin/env python3
"""P3 · the documentation examples are compiled artifacts, not hand-edited text.

The pages include files under `docs/sphinx/source/_generated/` with
`literalinclude` / `csv-table` and figures from `docs/images/`. Those files are
outputs of `docs/sphinx/scripts/make_outputs.py` (EX-1/2/3) and
`docs/sphinx/scripts/make_figures.py` (EX-4/EX-5 tables and figures). A page
that quotes a number the program no longer prints is a wrong answer, not a stale
file; this gate reruns the generators in a temporary directory and compares the
bytes.

Rules:

  E1 the committed EX-1/EX-2/EX-3 files match a fresh `make_outputs.py` run
     byte for byte;
  E2 the committed EX-4/EX-5 CSV tables match a fresh `make_figures.py` run when
     the git-ignored `workspace/` measurement directory exists; on a clean
     clone the absence is a stated skip (same rule as `performance_surface.py`);
  E3 the committed figures match a fresh `make_figures.py` run when the pinned
     matplotlib 3.11.0 is importable; another version (or no matplotlib) is a
     stated skip, because PNG rasterisation differs between matplotlib
     versions and the project-gates job does not install the pinned one;
  E4 every P3 figure in `docs/images/` has an identical copy in
     `docs/sphinx/images/`, the sibling directory Sphinx reads during a direct
     `sphinx-build`;
  E5 `_generated/` contains no unregistered file -- a new output has to be added
     to this gate (and to a page) instead of appearing silently.

`--selftest` proves the byte comparison, missing-file check and stale-copy
check can each go red.

Usage::

    python3 .github/project/example_outputs_gate.py
    python3 .github/project/example_outputs_gate.py --check
    python3 .github/project/example_outputs_gate.py --selftest
"""
from __future__ import annotations

import argparse
import difflib
import importlib.metadata
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
GENERATED = ROOT / "docs/sphinx/source/_generated"
IMAGES = ROOT / "docs/images"
SPHINX_IMAGES = ROOT / "docs/sphinx/images"
RESULTS = ROOT / "workspace/qa/soc-accel/results"
MAKE_OUTPUTS = ROOT / "docs/sphinx/scripts/make_outputs.py"
MAKE_FIGURES = ROOT / "docs/sphinx/scripts/make_figures.py"

EX123_FILES = [
    "run_a_blob.txt",
    "inspect_summary.txt",
    "inspect_slots.csv",
    "inspect_nodes.csv",
    "train_loss.csv",
    "train_summary.txt",
]
APP12_FILES = [
    "nnpid_matrix.csv",
    "nnpid_trace.csv",
    "nnpid_summary.txt",
    "thermal_matrix.csv",
    "thermal_trace.csv",
    "thermal_summary.txt",
]
EX45_FILES = ["emulator_ab.csv", "int8_size.csv"]
APP345_FILES = [
    "vision_budget.csv",
    "vision_detections.csv",
    "audio_budget.csv",
    "audio_context.csv",
    "mcu_llm_numbers.csv",
]
QUICKSTART_FILES = [
    "quickstart_nnpid.txt",
    "quickstart_thermal.txt",
    "quickstart_vision.txt",
    "quickstart_audio.txt",
    "quickstart_llm.txt",
    "quickstart_all.txt",
]
P3_FIGURES = ["OUT_train_loss.png", "OUT_emulator_ab.png", "OUT_int8_size.png"]
P4_FIGURES = [
    "ALL_adaptive_pid.png",
    "ALL_adaptive_thermal.png",
    "ALL_detector_boxes.png",
    "ALL_vision_budget.png",
    "ALL_audio_timeline.png",
    "ALL_audio_budget.png",
    "ALL_mcu_llm_ladder.png",
]
EX45_FIGURES = ["OUT_emulator_ab.png", "OUT_int8_size.png"]
ALL_FIGURES = P3_FIGURES + P4_FIGURES
PINNED_MATPLOTLIB = "3.11.0"


def _matplotlib_version():
    try:
        return importlib.metadata.version("matplotlib")
    except importlib.metadata.PackageNotFoundError:
        return None


def _diff_detail(expected, actual, limit=6):
    try:
        expected_text = expected.read_text(encoding="utf-8").splitlines()
        actual_text = actual.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return "binary content differs"
    lines = list(difflib.unified_diff(expected_text, actual_text,
                                      fromfile="committed", tofile="rerun", n=0))
    return " | ".join(lines[:limit]) if lines else "content differs"


def compare_outputs(expected_dir, actual_dir, names):
    """Compare named output files byte for byte; return a list of problems."""
    problems = []
    expected_dir = pathlib.Path(expected_dir)
    actual_dir = pathlib.Path(actual_dir)
    for name in names:
        expected = expected_dir / name
        actual = actual_dir / name
        if not expected.is_file():
            problems.append(f"{name}: committed output is missing from {expected_dir}")
            continue
        if not actual.is_file():
            problems.append(f"{name}: rerun did not produce {actual}")
            continue
        if expected.read_bytes() != actual.read_bytes():
            detail = _diff_detail(expected, actual)
            problems.append(f"{name}: committed output drifted from a fresh run ({detail})")
    return problems


def compare_copies(images_dir, sphinx_images_dir, names):
    """Ensure the sibling `docs/sphinx/images/` copy matches `docs/images/`."""
    problems = []
    images_dir = pathlib.Path(images_dir)
    sphinx_images_dir = pathlib.Path(sphinx_images_dir)
    for name in names:
        source = images_dir / name
        copy = sphinx_images_dir / name
        if not source.is_file():
            problems.append(f"{name}: figure is missing from {images_dir}")
            continue
        if not copy.is_file():
            problems.append(f"{name}: Sphinx copy is missing from {sphinx_images_dir}")
            continue
        if source.read_bytes() != copy.read_bytes():
            problems.append(f"{name}: Sphinx copy in {sphinx_images_dir} is stale")
    return problems


def unexpected_generated(generated_dir, allowed):
    generated_dir = pathlib.Path(generated_dir)
    if not generated_dir.is_dir():
        return ["docs/sphinx/source/_generated: directory is missing"]
    known = set(allowed)
    extra = sorted(path.name for path in generated_dir.iterdir()
                   if path.is_file() and path.name not in known)
    return [f"_generated/{name}: unregistered generated file" for name in extra]


def _run_script(script, arguments):
    command = [sys.executable, str(script), *map(str, arguments)]
    done = subprocess.run(command, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True)
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip().splitlines()
        return " | ".join(detail[:8]) or f"exit {done.returncode}"
    return None


def check(root=ROOT):
    root = pathlib.Path(root)
    generated = root / "docs/sphinx/source/_generated"
    images = root / "docs/images"
    sphinx_images = root / "docs/sphinx/images"
    doxygen_images = root / "docs/doxygen/images"
    results = root / "workspace/qa/soc-accel/results"
    make_outputs = root / "docs/sphinx/scripts/make_outputs.py"
    make_figures = root / "docs/sphinx/scripts/make_figures.py"

    problems = []
    for script in (make_outputs, make_figures,
                   root / "docs/sphinx/scripts/inspect_infr.c",
                   root / "docs/sphinx/scripts/train_mlp.c",
                   root / "docs/doxygen/dox/demos/adaptive-pid.cxx",
                   root / "docs/doxygen/dox/demos/adaptive-thermal.cxx",
                   root / "docs/doxygen/dox/demos/vision-detector.cxx",
                   root / "docs/doxygen/dox/demos/real-time-audio.cxx",
                   root / "docs/doxygen/dox/demos/mcu-llm.cxx",
                   root / "docs/sphinx/scripts/readings/target_readings.json",
                   root / "docs/sphinx/scripts/quickstart.py",
                   root / "docs/doxygen/dox/demos/run-a-blob.cxx"):
        if not script.is_file():
            problems.append(f"example source is missing: {script}")
    if problems:
        return problems

    problems.extend(unexpected_generated(generated, EX123_FILES + APP12_FILES + EX45_FILES +
                                         APP345_FILES + QUICKSTART_FILES))

    have_results = results.is_dir()
    matplotlib_version = _matplotlib_version()
    figures_available = matplotlib_version == PINNED_MATPLOTLIB

    if not figures_available:
        found = f"version {matplotlib_version}" if matplotlib_version else "not installed"
        print(f"[example_outputs] SKIP figure comparison: matplotlib {found} in {sys.executable}, "
              f"pinned is {PINNED_MATPLOTLIB}; run with ~/venv/build/bin/python3 to check figures")
    if not have_results:
        print("[example_outputs] SKIP EX-4/EX-5 comparison: workspace/qa/soc-accel/results "
              "is absent (clean clone; workspace/ is git-ignored)")

    with tempfile.TemporaryDirectory(prefix="example-outputs-") as workdir:
        work = pathlib.Path(workdir)
        work_generated = work / "generated"
        work_images = work / "images"
        work_generated.mkdir()
        work_images.mkdir()

        failure = _run_script(make_outputs, ["--out", work_generated])
        if failure:
            problems.append(f"make_outputs.py failed: {failure}")
        else:
            problems.extend(compare_outputs(generated, work_generated,
                                            EX123_FILES + APP12_FILES))

        figure_args = ["--generated", work_generated, "--images", work_images,
                       "--workspace", root / "workspace"]
        if not figures_available:
            figure_args.append("--no-figures")
        failure = _run_script(make_figures, figure_args)
        if failure:
            problems.append(f"make_figures.py failed: {failure}")
        else:
            problems.extend(compare_outputs(generated, work_generated, APP345_FILES))
            if have_results:
                problems.extend(compare_outputs(generated, work_generated, EX45_FILES))
            if figures_available:
                figures = ["OUT_train_loss.png"] + P4_FIGURES
                if have_results:
                    figures.extend(EX45_FIGURES)
                problems.extend(compare_outputs(images, work_images, figures))

        quickstart = root / "docs/sphinx/scripts/quickstart.py"
        failure = _run_script(quickstart, ["--out-dir", work_generated, "all"])
        if failure:
            problems.append(f"quickstart.py failed: {failure}")
        else:
            problems.extend(compare_outputs(generated, work_generated, QUICKSTART_FILES))

    problems.extend(compare_copies(images, sphinx_images, ALL_FIGURES))
    problems.extend(compare_copies(images, doxygen_images, P4_FIGURES))
    return problems


def selftest():
    failures = 0
    with tempfile.TemporaryDirectory(prefix="example-outputs-selftest-") as workdir:
        work = pathlib.Path(workdir)
        expected = work / "expected"
        actual = work / "actual"
        expected.mkdir()
        actual.mkdir()
        for folder in (expected, actual):
            (folder / "a.csv").write_text("step,loss\n0,1\n", encoding="utf-8")

        if compare_outputs(expected, actual, ["a.csv"]):
            failures += 1
            print(f"[example_outputs:selftest] FAIL identical files should pass, got "
                  f"{compare_outputs(expected, actual, ['a.csv'])}")

        (actual / "a.csv").write_text("step,loss\n0,2\n", encoding="utf-8")
        if not any("drifted" in p for p in compare_outputs(expected, actual, ["a.csv"])):
            failures += 1
            print("[example_outputs:selftest] FAIL a one-digit drift should fail")

        (actual / "a.csv").write_text("step,loss\n0,1\n", encoding="utf-8")
        (actual / "a.csv").unlink()
        if not any("rerun did not produce" in p for p in compare_outputs(expected, actual, ["a.csv"])):
            failures += 1
            print("[example_outputs:selftest] FAIL a missing rerun file should fail")

        (actual / "a.csv").write_text("step,loss\n0,1\n", encoding="utf-8")
        (expected / "a.csv").unlink()
        if not any("committed output is missing" in p
                   for p in compare_outputs(expected, actual, ["a.csv"])):
            failures += 1
            print("[example_outputs:selftest] FAIL a missing committed file should fail")

        images = work / "images"
        sphinx_images = work / "sphinx_images"
        images.mkdir()
        sphinx_images.mkdir()
        (images / "x.png").write_bytes(b"same")
        (sphinx_images / "x.png").write_bytes(b"same")
        if compare_copies(images, sphinx_images, ["x.png"]):
            failures += 1
            print("[example_outputs:selftest] FAIL identical figure copies should pass")
        (sphinx_images / "x.png").write_bytes(b"stale")
        if not any("stale" in p for p in compare_copies(images, sphinx_images, ["x.png"])):
            failures += 1
            print("[example_outputs:selftest] FAIL a stale Sphinx copy should fail")

        extra = work / "generated"
        extra.mkdir()
        (extra / "known.csv").write_text("x\n", encoding="utf-8")
        (extra / "surprise.csv").write_text("x\n", encoding="utf-8")
        if not any("unregistered" in p for p in unexpected_generated(extra, ["known.csv"])):
            failures += 1
            print("[example_outputs:selftest] FAIL an unregistered generated file should fail")

    if failures:
        print(f"[example_outputs:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[example_outputs:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="compare committed generated outputs with a fresh run (default)")
    parser.add_argument("--selftest", action="store_true", help="prove the drift checks can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    problems = check()
    if problems:
        for problem in problems:
            print(f"[example_outputs] {problem}", file=sys.stderr)
        print(f"[example_outputs] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print("[example_outputs] OK (EX/APP/quickstart outputs match a fresh run; figures checked "
          "when their inputs and matplotlib are available)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
