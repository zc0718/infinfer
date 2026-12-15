#!/usr/bin/env python3
"""A5 · no template-identity residue in the shipped documentation surface.

The template this repository was derived from names itself `fcpp`,
`MyLibrary`, `mylib.h` and `Chen Zhang` in its README, its Doxygen landing
page, its tutorial and its Sphinx index. Those strings are how a reader sees
"the rename never happened", and they survive every rename that only touches
filenames and package metadata.

The surface is the three documentation faces a reader lands on:

  - `README.md`
  - `docs/doxygen/dox/**` (`.dox` pages and `.cxx` examples)
  - `docs/sphinx/source/**` (`.rst` pages)

Rules:

  I1 every template-identity pattern is matched case-insensitively where the
     name is a word, so `FCPP` is caught as well as `fcpp`
  I2 the scan must find files (an empty surface is red, not green)
  I3 per-group limits: README and the Doxygen tree have limit 0; the Sphinx
     tree carries a declared baseline for the `components/*.rst` pages that
     belong to the template's configuration tour (they are migrated or deleted
     in the structure pass)

`--selftest` proves every pattern fires on a synthetic line, that legitimate
infinfer prose is not caught, and that a ratchet limit really fails when
exceeded.
"""

import argparse
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Group -> (scan roots, suffixes, limit). A limit is a ratchet ceiling: it may
# only go down. `docs/sphinx/source` still names the template in the three
# configuration pages; P0 removed README and index.rst, P1 removed the Doxygen
# tree, and the structure pass removes the remaining pages.
GROUPS = {
    "README.md": ((pathlib.Path("README.md"),), (".md",), 0),
    "docs/doxygen/dox": ((pathlib.Path("docs/doxygen/dox"),), (".dox", ".cxx"), 0),
    "docs/sphinx/source": ((pathlib.Path("docs/sphinx/source"),), (".rst",), 3),
}

PATTERNS = (
    ("template-name", re.compile(r"\bfcpp\b", re.I), "template project name"),
    ("template-library", re.compile(r"\bMyLibrary\b"), "template library name"),
    ("template-header", re.compile(r"\bmylib\.h\b", re.I), "template header name"),
    ("template-author", re.compile(r"Chen Zhang", re.I), "template author line"),
    ("template-welcome", re.compile(r"Welcome to API documentation", re.I), "template landing text"),
    ("template-title", re.compile(r"A Modern C/CPP Library Build System", re.I), "template README title"),
    ("template-demo", re.compile(r"simple demo", re.I), "template demo text"),
)


def scan_text(text, patterns=PATTERNS):
    """Return [(line_no, rule, fragment, reason)] for every template hit."""
    hits = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule, pattern, reason in patterns:
            match = pattern.search(line)
            if match:
                hits.append((line_no, rule, match.group(0), reason))
    return hits


def scan_group(root, paths, suffixes):
    """Scan one group; returns (files_scanned, [(relative_path, hits)])."""
    files = []
    for entry in paths:
        base = pathlib.Path(root) / entry
        if base.is_file():
            files.append(base)
        elif base.is_dir():
            for path in sorted(base.rglob("*")):
                if path.is_file() and path.suffix in suffixes:
                    files.append(path)
    findings = []
    for path in files:
        hits = scan_text(path.read_text(encoding="utf-8", errors="replace"))
        if hits:
            findings.append((path.relative_to(pathlib.Path(root)).as_posix(), hits))
    return len(files), findings


def check(root=ROOT, limits=None):
    """Return (problems, summary) where summary is {group: (scanned, hits, limit)}."""
    problems = []
    summary = {}
    for group, (paths, suffixes, default_limit) in GROUPS.items():
        limit = default_limit if limits is None else limits.get(group, default_limit)
        scanned, findings = scan_group(root, paths, suffixes)
        total = sum(len(hits) for _, hits in findings)
        summary[group] = (scanned, total, limit)
        if scanned == 0:
            problems.append(f"{group}: no files found -- the scan surface is broken")
        elif total > limit:
            for relative, hits in findings:
                for line_no, rule, fragment, reason in hits:
                    problems.append(f"{relative}:{line_no}: {rule} '{fragment}' -- {reason}")
            problems.append(f"{group}: {total} hit(s) > limit {limit}")
    return problems, summary


def selftest():
    failures = 0
    samples = [
        ("# fcpp", True),
        ("MyLibrary::init();", True),
        ('#include "mylib.h"', True),
        ("@author Chen Zhang <x@example.com>", True),
        ("Welcome to API documentation of this project!", True),
        ("# A Modern C/CPP Library Build System", True),
        ("This is simple demo main page", True),
        ("# infinfer", False),
        ("a portable C11/C++17 compute-graph runtime", False),
        ("Cortex-M4 and Cortex-M7 are hardware names", False),
        ("run-a-blob.cxx", False),
    ]
    for text, want in samples:
        red = bool(scan_text(text))
        if red != want:
            failures += 1
            print(f"[docidentity:selftest] FAIL {text!r}: expected red={want}, got {red}")

    with tempfile.TemporaryDirectory(prefix="docidentity-selftest-") as workdir:
        root = pathlib.Path(workdir)
        (root / "docs" / "doxygen" / "dox").mkdir(parents=True)
        (root / "docs" / "sphinx" / "source").mkdir(parents=True)
        (root / "README.md").write_text("# infinfer\n", encoding="utf-8")
        (root / "docs" / "doxygen" / "dox" / "mainpage.dox").write_text(
            "/*! @mainpage infinfer */\n", encoding="utf-8")
        (root / "docs" / "sphinx" / "source" / "index.rst").write_text(
            "infinfer documentation\n", encoding="utf-8")

        problems, _ = check(root, {"README.md": 0, "docs/doxygen/dox": 0, "docs/sphinx/source": 0})
        if problems:
            failures += 1
            print(f"[docidentity:selftest] FAIL a clean tree should pass, got {problems}")

        (root / "README.md").write_text("# fcpp\n", encoding="utf-8")
        problems, _ = check(root, {"README.md": 0, "docs/doxygen/dox": 0, "docs/sphinx/source": 0})
        if not any("README.md" in p for p in problems):
            failures += 1
            print(f"[docidentity:selftest] FAIL a README hit at limit 0 should fail, got {problems}")

        problems, _ = check(root, {"README.md": 1, "docs/doxygen/dox": 0, "docs/sphinx/source": 0})
        if any("README.md" in p for p in problems):
            failures += 1
            print(f"[docidentity:selftest] FAIL the same hit at limit 1 should pass, got {problems}")

        (root / "README.md").unlink()
        problems, _ = check(root, {"README.md": 0, "docs/doxygen/dox": 0, "docs/sphinx/source": 0})
        if not any("no files found" in p for p in problems):
            failures += 1
            print(f"[docidentity:selftest] FAIL an empty surface should fail, got {problems}")

    if failures:
        print(f"[docidentity:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[docidentity:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove the patterns and the ratchet can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    problems, summary = check()
    if problems:
        for problem in problems:
            print(f"[docidentity] {problem}", file=sys.stderr)
        print(f"[docidentity] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    parts = ", ".join(f"{group}: {hits}/{limit} in {scanned} file(s)"
                      for group, (scanned, hits, limit) in summary.items())
    print(f"[docidentity] OK ({parts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
