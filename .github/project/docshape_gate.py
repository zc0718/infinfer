#!/usr/bin/env python3
"""D4 · every Sphinx page states what it answers and what it does not.

A documentation page is a promise about a question. Without a visible scope
statement, readers cannot tell whether a page that omits a topic is silent on
purpose or simply incomplete, and reviewers have no machine-checkable place to
look when a page starts to drift into another page's subject.

Each page under ``docs/sphinx/source/**/*.rst`` must therefore carry the standard
admonition:

.. admonition:: Scope of this page

   **Answers:** ...
   **Not here:** ...

Generated pages emit the same block from their generators; hand-written pages
carry it themselves. A second shape rule rejects a list-table whose first row
has only one cell: that is what a ``* -`` on every cell produces, and it
silently turns a generated multi-column table into a one-column list.
``--selftest`` proves that a missing admonition, a missing label, a one-column
list-table and an empty scan are each red.
"""

import argparse
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "sphinx" / "source"
DIRECTIVE = re.compile(r"^\.\. admonition:: Scope of this page\s*$")
LABELS = ("Answers:", "Not here:")


def block_after(lines, start):
    """The indented lines that belong to the admonition starting at `start`."""
    body = []
    for line in lines[start + 1 :]:
        if not line.strip():
            body.append(line)
            continue
        if not line.startswith((" ", "\t")):
            break
        body.append(line)
    return "\n".join(body)


def list_table_problems(path):
    """Return problems for list-tables whose first row has no second cell."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    problems = []
    for index, line in enumerate(lines):
        if line.strip() != ".. list-table::":
            continue
        cursor = index + 1
        while cursor < len(lines) and not re.match(r"^\s*\* - ", lines[cursor]):
            cursor += 1
        if cursor >= len(lines):
            problems.append(f"{path}:{index + 1}: list-table has no row")
            continue
        row_indent = len(lines[cursor]) - len(lines[cursor].lstrip())
        cells = 1
        cursor += 1
        while cursor < len(lines):
            candidate = lines[cursor]
            if (candidate.strip() and candidate.startswith(" " * (row_indent + 2))
                    and candidate.lstrip().startswith("- ")):
                cells += 1
                cursor += 1
                continue
            break
        if cells < 2:
            problems.append(f"{path}:{index + 1}: list-table first row has one cell (cells must use ``* -`` then ``  -``)")
    return problems


def check_page(path):
    """Return a problem string for one page, or None."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for index, line in enumerate(lines):
        if DIRECTIVE.match(line):
            body = block_after(lines, index)
            missing = [label for label in LABELS if not re.search(re.escape(label) + r"\s*\S", body)]
            if missing:
                return f"{path}: scope admonition misses {', '.join(missing)}"
            table = list_table_problems(path)
            return "\n".join(table) if table else None
    return f"{path}: no '.. admonition:: Scope of this page' block"


def check(root=ROOT):
    source = pathlib.Path(root) / "docs" / "sphinx" / "source"
    pages = sorted(source.rglob("*.rst"))
    if not pages:
        return [f"no Sphinx page under {source} -- the scan surface is empty"], pages
    problems = []
    for page in pages:
        problem = check_page(page)
        if problem:
            try:
                shown = page.relative_to(root)
            except ValueError:
                shown = page
            problems.append(str(problem).replace(str(page), str(shown), 1))
    return problems, pages


def selftest():
    failures = 0
    good = ".. admonition:: Scope of this page\n\n   **Answers:** one question.\n   **Not here:** another page.\n"
    samples = [
        (good, False, "a clean page"),
        ("Title\n=====\n\nbody\n", True, "a page without the admonition"),
        (
            ".. admonition:: Scope of this page\n\n   **Answers:** one question.\n",
            True,
            "an admonition without Not here",
        ),
        (
            ".. admonition:: Scope of this page\n\n   **Not here:** another page.\n",
            True,
            "an admonition without Answers",
        ),
    ]
    with tempfile.TemporaryDirectory(prefix="docshape-selftest-") as workdir:
        root = pathlib.Path(workdir)
        pages = root / "docs" / "sphinx" / "source"
        pages.mkdir(parents=True)
        for index, (text, want_red, label) in enumerate(samples):
            path = pages / f"p{index}.rst"
            path.write_text(text, encoding="utf-8")
            problems, _ = check(root)
            red = bool(problems)
            if red != want_red:
                failures += 1
                print(f"[docshape:selftest] FAIL {label}: expected red={want_red}, got {problems}")
            path.unlink()

        broken_table = pages / "broken-table.rst"
        broken_table.write_text(
            "Table\n=====\n\n" + good + "\n.. list-table::\n   :header-rows: 1\n\n"
            "   * - a\n   * - b\n",
            encoding="utf-8",
        )
        problems, _ = check(root)
        if not any("list-table first row has one cell" in p for p in problems):
            failures += 1
            print(f"[docshape:selftest] FAIL a one-column list-table should fail, got {problems}")
        broken_table.unlink()

        empty = root / "empty"
        empty.mkdir()
        problems, _ = check(empty)
        if not any("empty" in p or "no Sphinx page" in p for p in problems):
            failures += 1
            print(f"[docshape:selftest] FAIL an empty source tree should fail, got {problems}")

    if failures:
        print(f"[docshape:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[docshape:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove the page-contract rule can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    problems, pages = check()
    if problems:
        for problem in problems:
            print(f"[docshape] {problem}", file=sys.stderr)
        print(f"[docshape] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print(f"[docshape] OK ({len(pages)} page(s) carry a scope contract)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
