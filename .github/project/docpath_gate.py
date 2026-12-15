#!/usr/bin/env python3
"""A7 · no internal paths, dead cross-references or missing includes in docs.

A clean checkout does not carry the development workspace, so a page that points
at a workspace path or at a build artefact under ``doxygen/build`` sends a
reader to a dead end. A ``:doc:`` target that names no page and a
``literalinclude`` that names no file are the same kind of broken pointer: they
build silently until someone follows them.

Rules:

  P1 no ``workspace/`` path in Sphinx pages or Doxygen documentation files.
  P2 no ``doxygen/build`` path in a Sphinx page.
  P3 every ``:doc:`` reference resolves to an existing ``.rst`` page.
  P4 every ``literalinclude`` path resolves to an existing file.

``--selftest`` proves each rule can fail and that relative references resolve.
"""

import argparse
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPHINX = pathlib.Path("docs/sphinx/source")
DOX = pathlib.Path("docs/doxygen/dox")
DOC_REF = re.compile(r":doc:`([^`]+)`")
LITERAL = re.compile(r"^\s*\.\.\s+literalinclude::\s+(\S+)\s*$")


def target_of(raw):
    """`Title <path>` -> path; otherwise the raw reference."""
    match = re.search(r"<([^>]+)>\s*$", raw)
    return (match.group(1) if match else raw).strip()


def resolve_doc(source, page, target):
    if target.startswith("/"):
        candidate = source / target.lstrip("/")
    else:
        candidate = page.parent / target
    if candidate.suffix != ".rst":
        candidate = candidate.with_suffix(".rst")
    return candidate.is_file()


def resolve_include(source, page, path):
    if path.startswith("/"):
        return (source / path.lstrip("/")).is_file()
    if (page.parent / path).is_file():
        return True
    return (source / path).is_file()


def check(root=ROOT):
    root = pathlib.Path(root)
    source = root / SPHINX
    problems = []
    pages = sorted(source.rglob("*.rst"))
    if not pages:
        problems.append(f"{SPHINX}: no Sphinx page found")
    for page in pages:
        rel = page.relative_to(root)
        text = page.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), 1):
            if "workspace/" in line:
                problems.append(f"{rel}:{line_no}: points at a local workspace path")
            if "doxygen/build" in line:
                problems.append(f"{rel}:{line_no}: points at a doxygen/build artefact")
            for raw in DOC_REF.findall(line):
                target = target_of(raw)
                if not resolve_doc(source, page, target):
                    problems.append(f"{rel}:{line_no}: :doc:`{raw}` names no Sphinx page")
            match = LITERAL.match(line)
            if match and not resolve_include(source, page, match.group(1)):
                problems.append(f"{rel}:{line_no}: literalinclude '{match.group(1)}' names no file")

    dox_root = root / DOX
    if dox_root.is_dir():
        for path in sorted([*dox_root.rglob("*.dox"), *dox_root.rglob("*.cxx")]):
            text = path.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(text.splitlines(), 1):
                if "workspace/" in line:
                    problems.append(f"{path.relative_to(root)}:{line_no}: points at a local workspace path")
    return problems


def selftest():
    failures = 0

    def make_tree(work):
        root = pathlib.Path(work)
        source = root / "docs/sphinx/source"
        (source / "guides").mkdir(parents=True, exist_ok=True)
        (root / "docs/doxygen/dox").mkdir(parents=True, exist_ok=True)
        (source / "index.rst").write_text("Index\n=====\n", encoding="utf-8")
        (source / "guides/infr-quickstart.rst").write_text("Guide\n=====\n", encoding="utf-8")
        return root, source

    with tempfile.TemporaryDirectory(prefix="docpath-selftest-") as workdir:
        root, source = make_tree(workdir)
        clean = source / "clean.rst"
        clean.write_text(
            "Clean\n=====\n\nSee :doc:`guides/infr-quickstart` and :doc:`/index`.\n\n"
            ".. literalinclude:: guides/infr-quickstart.rst\n",
            encoding="utf-8",
        )
        if check(root):
            failures += 1
            print(f"[docpath:selftest] FAIL a clean tree should pass, got {check(root)}")

        clean.write_text("Bad\n===\n\nSee ``workspace/gaps.md``.\n", encoding="utf-8")
        if not any("workspace path" in p for p in check(root)):
            failures += 1
            print(f"[docpath:selftest] FAIL a workspace path should fail, got {check(root)}")

        clean.write_text("Bad\n===\n\nSee ``doxygen/build/html/index.html``.\n", encoding="utf-8")
        if not any("doxygen/build" in p for p in check(root)):
            failures += 1
            print(f"[docpath:selftest] FAIL a doxygen/build link should fail, got {check(root)}")

        clean.write_text("Bad\n===\n\nSee :doc:`guides/missing`.\n", encoding="utf-8")
        if not any("names no Sphinx page" in p for p in check(root)):
            failures += 1
            print(f"[docpath:selftest] FAIL a dead :doc: target should fail, got {check(root)}")

        clean.write_text("Bad\n===\n\n.. literalinclude:: guides/missing.c\n", encoding="utf-8")
        if not any("literalinclude" in p for p in check(root)):
            failures += 1
            print(f"[docpath:selftest] FAIL a missing literalinclude should fail, got {check(root)}")

        clean.unlink()
        (source / "dox.rst").write_text("Dox\n===\n\nworkspace/plan.md\n", encoding="utf-8")
        if not any("workspace path" in p for p in check(root)):
            failures += 1
            print(f"[docpath:selftest] FAIL a workspace path in a page should fail, got {check(root)}")

    if failures:
        print(f"[docpath:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[docpath:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove each path rule can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    problems = check()
    if problems:
        for problem in problems:
            print(f"[docpath] {problem}", file=sys.stderr)
        print(f"[docpath] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print("[docpath] OK (no local workspace paths, dead :doc: targets or missing includes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
