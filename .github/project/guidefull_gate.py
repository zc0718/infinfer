#!/usr/bin/env python3
"""A9 · the Sphinx structure and its guide/showcase commitments agree.

The six-chapter page map is a structural contract: readers enter by the question
they have, so a chapter that is missing, out of order, or not reachable from the
root index breaks the map even when every individual page builds. The guide
index and the showcase index are commitment tables: every guide page must be
listed there and reachable through the Guides toctree, and every showcase page
must be reachable through the Showcase toctree.

Rules (the structural half of A9):

  S1 the root ``index.rst`` carries toctree captions in the documented order
     ``Start here``, ``Guides``, ``Concepts``, ``Evidence & limits``,
     ``Reference``, ``Development & provenance``, ``Showcase`` and each
     toctree is non-empty;
  S2 the root index toctrees contain ``guides/index`` and every ``guides/*.rst``
     page (a guide linked from Start here counts);
  S3 the commitment table in ``guides/index.rst`` names every guide page and
     nothing else;
  S4 the Showcase toctree contains ``showcase/index`` and the toctree inside
     ``showcase/index.rst`` names every ``showcase/*.rst`` page;
  S5 every toctree entry resolves to an existing page.

The example and evidence completeness rules (literalinclude, claim pointer,
"what it is not", showcase figure/status) arrive with the example pass; this
gate keeps the structure honest in the meantime.

``--selftest`` proves each structural rule can fail.
"""

import argparse
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPHINX = pathlib.Path("docs/sphinx/source")
CAPTIONS = [
    "Start here",
    "Guides",
    "Concepts",
    "Evidence & limits",
    "Reference",
    "Development & provenance",
    "Showcase",
]


def rel_pages(source, subdir):
    folder = source / subdir
    if not folder.is_dir():
        return set()
    return {
        f"{subdir}/{path.relative_to(folder).with_suffix('').as_posix()}"
        for path in folder.rglob("*.rst")
        if path.name != "index.rst"
    }


def parse_toctrees(text, base_dir):
    """Return [(caption, [entry targets])] for each toctree directive."""
    lines = text.splitlines()
    blocks = []
    index = 0
    while index < len(lines):
        if re.match(r"^\.\. toctree::\s*$", lines[index]):
            caption = ""
            entries = []
            index += 1
            while index < len(lines):
                line = lines[index]
                if line.strip() and not line.startswith((" ", "\t")):
                    break
                stripped = line.strip()
                if stripped.startswith(":caption:"):
                    caption = stripped.split(":", 2)[2].strip()
                elif stripped and not stripped.startswith(":"):
                    match = re.search(r"<([^>]+)>\s*$", stripped)
                    entries.append(match.group(1).strip() if match else stripped)
                index += 1
            blocks.append((caption, entries))
            continue
        index += 1
    return blocks


def resolve_entry(source, base_dir, entry):
    if entry.startswith("/"):
        candidate = source / entry.lstrip("/")
    else:
        candidate = base_dir / entry
    if candidate.suffix != ".rst":
        candidate = candidate.with_suffix(".rst")
    return candidate.is_file()


def check(root=ROOT):
    root = pathlib.Path(root)
    source = root / SPHINX
    index = source / "index.rst"
    problems = []
    if not index.is_file():
        return [f"{SPHINX}/index.rst: missing"]

    blocks = parse_toctrees(index.read_text(encoding="utf-8", errors="replace"), source)
    captions = [caption for caption, _ in blocks]
    if captions != CAPTIONS:
        problems.append(f"index.rst: chapter captions {captions!r}, expected {CAPTIONS!r}")
    for caption, entries in blocks:
        if not entries:
            problems.append(f"index.rst: chapter {caption!r} has an empty toctree")
        for entry in entries:
            if not resolve_entry(source, source, entry):
                problems.append(f"index.rst: toctree entry '{entry}' resolves to no page")

    guides_index = source / "guides" / "index.rst"
    guide_pages = rel_pages(source, "guides")
    guide_entries = {
        entry for _caption, entries in blocks for entry in entries if entry.startswith("guides/")
    }
    if "guides/index" not in guide_entries:
        problems.append("index.rst: Guides toctree does not include guides/index")
    missing = sorted((guide_pages | {"guides/index"}) - guide_entries)
    extra = sorted(guide_entries - guide_pages - {"guides/index"})
    if missing:
        problems.append(f"index.rst: guide toctrees miss guide page(s): {', '.join(missing)}")
    if extra:
        problems.append(f"index.rst: guide toctrees list non-guide entry(s): {', '.join(extra)}")

    if not guides_index.is_file():
        problems.append(f"{SPHINX}/guides/index.rst: missing")
    else:
        named = set()
        for raw in re.findall(r":doc:`([^`]+)`", guides_index.read_text(encoding="utf-8", errors="replace")):
            match = re.search(r"<([^>]+)>\s*$", raw)
            target = (match.group(1) if match else raw).strip()
            if target.startswith("../") or target.startswith("/"):
                continue
            target = target[:-4] if target.endswith(".rst") else target
            candidate = f"guides/{target}"
            if (source / f"{candidate}.rst").is_file():
                named.add(candidate)
        missing = sorted(guide_pages - named)
        extra = sorted(named - guide_pages)
        if missing:
            problems.append(f"guides/index.rst: commitment table misses: {', '.join(missing)}")
        if extra:
            problems.append(f"guides/index.rst: commitment table names non-guide page(s): {', '.join(extra)}")

    showcase_index = source / "showcase" / "index.rst"
    showcase_pages = rel_pages(source, "showcase")
    if not showcase_index.is_file():
        problems.append(f"{SPHINX}/showcase/index.rst: missing")
    else:
        if not any(caption == "Showcase" and "showcase/index" in entries for caption, entries in blocks):
            problems.append("index.rst: Showcase toctree does not include showcase/index")
        nested = parse_toctrees(showcase_index.read_text(encoding="utf-8", errors="replace"), showcase_index.parent)
        targets = {entry for _, entries in nested for entry in entries}
        named = {f"showcase/{entry[:-4] if entry.endswith('.rst') else entry}" for entry in targets}
        missing = sorted(showcase_pages - named)
        extra = sorted(named - showcase_pages)
        if missing:
            problems.append(f"showcase/index.rst: toctree misses: {', '.join(missing)}")
        if extra:
            problems.append(f"showcase/index.rst: toctree lists unknown page(s): {', '.join(extra)}")

    return problems


def selftest():
    failures = 0

    def make_tree(root):
        source = root / "docs/sphinx/source"
        for sub in ("guides", "concepts", "reference", "development", "showcase"):
            (source / sub).mkdir(parents=True, exist_ok=True)
        (source / "index.rst").write_text(
            "\n".join(
                [
                    "Index",
                    "=====",
                    "",
                    ".. toctree::",
                    "   :caption: Start here",
                    "",
                    "   scope",
                    "",
                    ".. toctree::",
                    "   :caption: Guides",
                    "",
                    "   guides/index",
                    "   guides/a",
                    "",
                    ".. toctree::",
                    "   :caption: Concepts",
                    "",
                    "   concepts/index",
                    "",
                    ".. toctree::",
                    "   :caption: Evidence & limits",
                    "",
                    "   capability",
                    "",
                    ".. toctree::",
                    "   :caption: Reference",
                    "",
                    "   reference/config",
                    "",
                    ".. toctree::",
                    "   :caption: Development & provenance",
                    "",
                    "   development/add-a-kernel",
                    "",
                    ".. toctree::",
                    "   :caption: Showcase",
                    "",
                    "   showcase/index",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (source / "scope.rst").write_text("Scope\n=====\n", encoding="utf-8")
        (source / "capability.rst").write_text("Capability\n==========\n", encoding="utf-8")
        (source / "concepts/index.rst").write_text("Concepts\n========\n", encoding="utf-8")
        (source / "reference/config.rst").write_text("Config\n======\n", encoding="utf-8")
        (source / "development/add-a-kernel.rst").write_text("Kernel\n======\n", encoding="utf-8")
        (source / "guides/index.rst").write_text(
            "Guides\n======\n\n.. list-table::\n\n   * - :doc:`a`\n     - question\n", encoding="utf-8"
        )
        (source / "guides/a.rst").write_text("Guide\n=====\n", encoding="utf-8")
        (source / "showcase/index.rst").write_text(
            "Showcase\n========\n\n.. toctree::\n\n   showcase-a\n", encoding="utf-8"
        )
        (source / "showcase/showcase-a.rst").write_text("Show\n====\n", encoding="utf-8")
        return root, source

    with tempfile.TemporaryDirectory(prefix="guidefull-selftest-") as workdir:
        root, source = make_tree(pathlib.Path(workdir))
        if check(root):
            failures += 1
            print(f"[guidefull:selftest] FAIL a clean structure should pass, got {check(root)}")

        index = source / "index.rst"
        clean_index = index.read_text(encoding="utf-8")
        index.write_text(
            clean_index.replace(":caption: Reference", ":caption: Reference & config"), encoding="utf-8"
        )
        if not any("chapter captions" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL an out-of-order caption should fail, got {check(root)}")
        index.write_text(clean_index, encoding="utf-8")

        (source / "guides/b.rst").write_text("Other\n=====\n", encoding="utf-8")
        if not any("guide toctrees miss" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL an unlisted guide should fail, got {check(root)}")
        (source / "guides/b.rst").unlink()

        guide_index = source / "guides/index.rst"
        clean_guides = guide_index.read_text(encoding="utf-8")
        guide_index.write_text("Guides\n======\n", encoding="utf-8")
        if not any("commitment table misses" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a missing commitment entry should fail, got {check(root)}")
        guide_index.write_text(clean_guides, encoding="utf-8")

        (source / "showcase/showcase-b.rst").write_text("Other\n=====\n", encoding="utf-8")
        if not any("showcase/index.rst: toctree misses" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL an unlisted showcase page should fail, got {check(root)}")
        (source / "showcase/showcase-b.rst").unlink()

        index.write_text(clean_index.replace("   capability\n", "   missing-page\n"), encoding="utf-8")
        if not any("resolves to no page" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL an unresolved toctree entry should fail, got {check(root)}")

    if failures:
        print(f"[guidefull:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[guidefull:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove each structural rule can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    problems = check()
    if problems:
        for problem in problems:
            print(f"[guidefull] {problem}", file=sys.stderr)
        print(f"[guidefull] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print("[guidefull] OK (chapter order, guides commitment table and showcase toctree agree)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
