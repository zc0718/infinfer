#!/usr/bin/env python3
"""Compile and run EX-1..EX-3, APP-1/APP-2 and the motor-aging simulation; write
outputs under `_generated/`.

The examples and application cases are source files first:
`docs/doxygen/dox/demos/run-a-blob.cxx`, `docs/sphinx/scripts/inspect_infr.c`,
`docs/sphinx/scripts/train_mlp.c`,
`docs/doxygen/dox/demos/adaptive-pid.cxx`,
`docs/doxygen/dox/demos/adaptive-thermal.cxx`,
`docs/sphinx/scripts/motor_aging_case/motor_aging.cxx` and
`docs/doxygen/dox/demos/nn-mab.cxx`. This script compiles the
library from `src/` with the documented `cc`/`c++` flags (no Conan, no CMake),
links each program against the resulting archives, runs it, and writes the
text/CSV outputs the Sphinx pages include.

Usage::

    python3 docs/sphinx/scripts/make_outputs.py
    python3 docs/sphinx/scripts/make_outputs.py --out /tmp/generated
    python3 docs/sphinx/scripts/make_outputs.py --only nnpid

The default output directory is `docs/sphinx/source/_generated`. The EX-4/EX-5
and APP-3/APP-4/APP-5 tables and the figures are produced by `make_figures.py`,
not here.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
DEFAULT_OUT = ROOT / "docs/sphinx/source/_generated"
INCLUDE = ROOT / "include"
RUN_A_BLOB = ROOT / "docs/doxygen/dox/demos/run-a-blob.cxx"
INSPECT_INFR = ROOT / "docs/sphinx/scripts/inspect_infr.c"
TRAIN_MLP = ROOT / "docs/sphinx/scripts/train_mlp.c"
NNPID_CASE = ROOT / "docs/doxygen/dox/demos/adaptive-pid.cxx"
THERMAL_CASE = ROOT / "docs/doxygen/dox/demos/adaptive-thermal.cxx"
MOTOR_AGING_CASE = ROOT / "docs/sphinx/scripts/motor_aging_case/motor_aging.cxx"
NN_MAB_CASE = ROOT / "docs/doxygen/dox/demos/nn-mab.cxx"
NN_MAB_DATA = ROOT / "workspace/datasets/nn_mab/treasury_yields_2019_2024.csv"
KAT = ROOT / "test_package/resources/kat"
K2_FIXTURE = KAT / "k2_conv_micro"
K7_FIXTURE = KAT / "k7_adapt"

EX123_FILES = [
    "run_a_blob.txt",
    "inspect_summary.txt",
    "inspect_slots.csv",
    "inspect_nodes.csv",
    "train_loss.csv",
    "train_summary.txt",
]
NNPID_FILES = ["nnpid_matrix.csv", "nnpid_trace.csv", "nnpid_summary.txt"]
THERMAL_FILES = ["thermal_matrix.csv", "thermal_trace.csv", "thermal_summary.txt"]
MOTOR_AGING_FILES = ["motor_aging_cycles.csv", "motor_aging_summary.txt"]
MAB_FILES = ["mab_matrix.csv", "mab_trace.csv", "mab_summary.txt"]

# The documented "build without Conan" flags, kept in one place so every example
# in the docs is compiled with the same optimization and floating-point rules.
C_FLAGS = ["-std=c11", "-O2", "-ffp-contract=off", "-I", str(INCLUDE)]
CXX_FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-I", str(INCLUDE)]
LINK_FLAGS = ["-lm"]


def _run(command, *, capture=False, check=True, cwd=None):
    env = dict(os.environ)
    env.setdefault("LC_ALL", "C")
    env.setdefault("LANG", "C")
    done = subprocess.run(
        [str(part) for part in command],
        cwd=str(cwd or ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=capture,
        text=True,
    )
    if check and done.returncode != 0:
        detail = ""
        if capture:
            detail = (done.stderr or done.stdout or "").strip().splitlines()
            detail = " | ".join(detail[:8])
        raise RuntimeError(f"command failed ({done.returncode}): {' '.join(map(str, command))}"
                           + (f" :: {detail}" if detail else ""))
    return done


def _object_path(build_dir, relative):
    safe = relative.as_posix().replace("/", "__")
    return build_dir / "obj" / f"{safe}.o"


def build_library(build_dir):
    """Compile every `src/` unit with the documented plain-compiler flags."""
    build_dir = pathlib.Path(build_dir)
    (build_dir / "obj").mkdir(parents=True, exist_ok=True)
    sources = sorted(
        [path for path in (ROOT / "src").rglob("*.c")]
        + [path for path in (ROOT / "src").rglob("*.cpp")]
    )
    if not sources:
        raise RuntimeError("no sources found under src/")

    def compile_one(source):
        relative = source.relative_to(ROOT)
        obj = _object_path(build_dir, relative)
        compiler = "cc" if source.suffix == ".c" else "c++"
        flags = C_FLAGS if source.suffix == ".c" else CXX_FLAGS
        _run([compiler, *flags, "-c", source, "-o", obj])
        return source.suffix, obj

    object_files = {"c": [], "cpp": []}
    workers = max(1, min(32, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for suffix, obj in pool.map(compile_one, sources):
            object_files[suffix[1:]].append(obj)

    c_archive = build_dir / "libinfinfer_c.a"
    cpp_archive = build_dir / "libinfinfer_cpp.a"
    _run(["ar", "rcs", c_archive, *sorted(object_files["c"])])
    _run(["ar", "rcs", cpp_archive, *sorted(object_files["cpp"])])
    return c_archive, cpp_archive


def _link_example(source, build_dir, c_archive, cpp_archive, name):
    build_dir = pathlib.Path(build_dir)
    if source.suffix == ".c":
        obj = build_dir / f"{name}.o"
        _run(["cc", *C_FLAGS, "-c", source, "-o", obj])
    else:
        obj = source
    exe = build_dir / name
    _run(["c++", *CXX_FLAGS, obj, cpp_archive, c_archive, *LINK_FLAGS, "-o", exe])
    return exe


def generate(out_dir, build_dir=None, only=None):
    """Run the selected doc programs and write their outputs; returns out_dir."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = set(only) if only else {"ex", "nnpid", "thermal", "aging"}

    with tempfile.TemporaryDirectory(prefix="infinfer-examples-") as temporary:
        work = pathlib.Path(build_dir) if build_dir else pathlib.Path(temporary)
        work.mkdir(parents=True, exist_ok=True)
        c_archive, cpp_archive = build_library(work)

        if "ex" in selected:
            # EX-1: run-a-blob.cxx against k2_conv_micro.
            exe = _link_example(RUN_A_BLOB, work, c_archive, cpp_archive, "run_a_blob")
            done = _run([exe, K2_FIXTURE], capture=True)
            (out_dir / "run_a_blob.txt").write_text(done.stdout, encoding="utf-8", newline="\n")

            # EX-2: inspect_infr.c --csv <out_dir>.
            exe = _link_example(INSPECT_INFR, work, c_archive, cpp_archive, "inspect_infr")
            done = _run([exe, K2_FIXTURE / "model.blob", "--csv", out_dir], capture=True)
            (out_dir / "inspect_summary.txt").write_text(done.stdout, encoding="utf-8",
                                                         newline="\n")

            # EX-3: train_mlp.c <fixture> <csv>.
            exe = _link_example(TRAIN_MLP, work, c_archive, cpp_archive, "train_mlp")
            done = _run([exe, K7_FIXTURE, out_dir / "train_loss.csv"], capture=True)
            (out_dir / "train_summary.txt").write_text(done.stdout, encoding="utf-8",
                                                       newline="\n")

        if "nnpid" in selected:
            exe = _link_example(NNPID_CASE, work, c_archive, cpp_archive, "nnpid_case")
            done = _run([exe, out_dir], capture=True)
            (out_dir / "nnpid_summary.txt").write_text(done.stdout, encoding="utf-8",
                                                       newline="\n")

        if "thermal" in selected:
            exe = _link_example(THERMAL_CASE, work, c_archive, cpp_archive, "thermal_case")
            done = _run([exe, out_dir], capture=True)
            (out_dir / "thermal_summary.txt").write_text(done.stdout, encoding="utf-8",
                                                         newline="\n")

        if "aging" in selected:
            exe = _link_example(MOTOR_AGING_CASE, work, c_archive, cpp_archive,
                                "motor_aging_case")
            done = _run([exe, out_dir], capture=True)
            (out_dir / "motor_aging_summary.txt").write_text(done.stdout,
                                                              encoding="utf-8",
                                                              newline="\n")

        if "mab" in selected:
            if not NN_MAB_DATA.is_file():
                raise RuntimeError(
                    f"missing {NN_MAB_DATA}; run docs/sphinx/scripts/nn_mab_case/run_case.py --fetch-only")
            exe = _link_example(NN_MAB_CASE, work, c_archive, cpp_archive, "nn_mab_case")
            done = _run([exe, NN_MAB_DATA, out_dir], capture=True)
            (out_dir / "mab_summary.txt").write_text(done.stdout, encoding="utf-8",
                                                       newline="\n")

    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help="output directory for the EX-1/2/3 text and CSV files")
    parser.add_argument("--build-dir", default=None,
                        help="keep the compiled objects in this directory instead of a temp dir")
    parser.add_argument("--only", nargs="+", choices=["ex", "nnpid", "thermal", "aging", "mab"],
                        default=None, help="run only the named group(s)")
    args = parser.parse_args()

    try:
        out_dir = generate(args.out, args.build_dir, only=args.only)
    except Exception as exc:  # pragma: no cover - command errors are reported verbatim
        print(f"[make_outputs] FAIL: {exc}", file=sys.stderr)
        return 1
    written = EX123_FILES + NNPID_FILES + THERMAL_FILES + MOTOR_AGING_FILES + MAB_FILES
    if args.only:
        wanted = {"ex": EX123_FILES, "nnpid": NNPID_FILES, "thermal": THERMAL_FILES,
                  "aging": MOTOR_AGING_FILES, "mab": MAB_FILES}
        written = [name for group in args.only for name in wanted[group]]
    print(f"[make_outputs] OK: wrote {', '.join(written)} under {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
