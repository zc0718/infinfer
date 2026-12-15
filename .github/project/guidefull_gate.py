#!/usr/bin/env python3
"""A9 · the Sphinx structure and its guide/showcase commitments agree.

The chapter page map is a structural contract: readers enter by the question
they have, so a chapter that is missing, out of order, or not reachable from the
root index breaks the map even when every individual page builds. Showcase is
intentionally the first stop after Start here (quick start) because it answers
what most readers arrive to see. The guide index and the showcase index are
commitment tables: every guide page must be listed there and reachable through
the Guides toctree, and every showcase page must be reachable through the
Showcase toctree.

Rules (the structural half of A9):

  S1 the root ``index.rst`` carries toctree captions in the documented order
     ``Start here``, ``Showcase``, ``Guides``, ``Concepts``, ``Evidence & limits``,
     ``Reference``, ``Development & provenance`` and each toctree is non-empty;
  S2 the root index toctrees contain ``guides/index`` and every ``guides/*.rst``
     page (a guide linked from Start here counts);
  S3 the commitment table in ``guides/index.rst`` names every guide page and
     nothing else;
  S4 the root Showcase toctree directly names ``showcase/index`` and every
     ``showcase/*.rst`` page, and ``showcase/index.rst`` carries no nested
     toctree hiding the cases behind its own subsections;
  S5 every toctree entry resolves to an existing page.
  S6 every guide page carries at least one ``literalinclude`` whose file exists
     (the P3 example pass: a guide without an included source/output is prose
     that can drift from the code it describes);
  S7 every showcase page has a hook (a bold lead sentence), a figure, and a
     figure caption that says what it does **not** show;
  S8 every showcase page has a ``Where it ran`` section carrying an explicit
     ``host``, ``emulated`` or ``not yet`` status;
  S9 every showcase page has a ``What it is not`` section with at least three
     boundaries;
  S10 the showcase index names the four cards and links every showcase page
     with ``:doc:``;
  S11 every showcase page has a ``Quick run`` section with the one-line
     ``quickstart.py`` command and an included expected output, and
     ``showcase/quickstart.rst`` links all five case pages.

``--selftest`` proves each rule can fail; ``--showcase`` runs only S7-S11.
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
    "Showcase",
    "Guides",
    "Concepts",
    "Evidence & limits",
    "Reference",
    "Development & provenance",
]
LITERAL = re.compile(r"^\s*\.\.\s+literalinclude::\s+(\S+)\s*$", re.M)
FIGURE = re.compile(r"^\s*\.\.\s+figure::\s+(\S+)\s*$", re.M)
DOC_ROLE = re.compile(r":doc:`([^`]+)`")
CARD_NAMES = (
    "Learn on the device",
    "See the scene",
    "Hear the word",
    "Dream in tokens",
)
STATUS_RE = re.compile(r"\b(host|emulated|not yet)\b", re.I)
QUICKSTART_CASE = {
    "adaptive-pid": "nnpid",
    "adaptive-thermal": "thermal",
    "vision-detector": "vision",
    "real-time-audio": "audio",
    "mcu-llm": "llm",
}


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


def section_text(text, title):
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == title and index + 1 < len(lines) and re.match(
                r"^[=\-~^\"`]{3,}\s*$", lines[index + 1]):
            end = len(lines)
            for cursor in range(index + 2, len(lines) - 1):
                if lines[cursor].strip() and re.match(
                        r"^[=\-~^\"`]{3,}\s*$", lines[cursor + 1]):
                    end = cursor
                    break
            return "\n".join(lines[index + 2:end])
    return ""


def figure_captions(text):
    lines = text.splitlines()
    captions = []
    index = 0
    while index < len(lines):
        if not FIGURE.match(lines[index]):
            index += 1
            continue
        index += 1
        block = []
        while index < len(lines) and (not lines[index].strip() or lines[index].startswith((" ", "\t"))):
            block.append(lines[index])
            index += 1
        caption = []
        for line in block:
            stripped = line.strip()
            if not stripped:
                if caption:
                    caption.append("")
                continue
            if stripped.startswith(":"):
                continue
            caption.append(stripped)
        captions.append(" \n".join(caption))
    return captions


def showcase_problems(root):
    source = pathlib.Path(root) / SPHINX
    problems = []
    showcase_pages = rel_pages(source, "showcase")
    case_pages = showcase_pages - {"showcase/quickstart"}
    for showcase in sorted(case_pages):
        page = source / f"{showcase}.rst"
        text = page.read_text(encoding="utf-8", errors="replace")
        # S7: hook + figure + caption that states what is not shown.
        lines = text.splitlines()
        lead_lines = []
        for index in range(1, len(lines) - 1):
            if (lines[index].strip()
                    and not lines[index].startswith((" ", "\t", ".."))
                    and re.match(r"^[=\-~^\"`]{3,}\s*$", lines[index + 1])):
                break
            lead_lines.append(lines[index])
        lead = "\n".join(lead_lines)
        if not re.search(r"^\*\*(?!Where it ran:)[^\n]+", lead, re.M):
            problems.append(f"{showcase}.rst: showcase page has no hook (bold lead sentence)")
        captions = figure_captions(text)
        if not captions:
            problems.append(f"{showcase}.rst: showcase page has no figure")
        elif not any(re.search(r"does\s+(?:\*\*)?not(?:\*\*)?\s+show", caption, re.I)
                     for caption in captions):
            problems.append(f"{showcase}.rst: showcase figure caption does not say what it does not show")
        # S8: explicit where-it-ran status.
        ran = section_text(text, "Where it ran")
        if not ran:
            problems.append(f"{showcase}.rst: showcase page has no Where it ran section")
        elif not STATUS_RE.search(ran):
            problems.append(f"{showcase}.rst: Where it ran has no host/emulated/not-yet status")
        if not re.search(r"^\*\*Where it ran:\*\*.*\b(host|emulated|not yet)\b", text, re.M | re.I):
            problems.append(f"{showcase}.rst: showcase page has no bold Where it ran status line")
        # S9: at least three explicit boundaries.
        boundaries = section_text(text, "What it is not")
        if not boundaries:
            problems.append(f"{showcase}.rst: showcase page has no What it is not section")
        else:
            bullets = re.findall(r"^[ \t]*[-*][ \t]+\S", boundaries, re.M)
            if len(bullets) < 3:
                problems.append(f"{showcase}.rst: What it is not has {len(bullets)} boundary bullet(s), needs 3")
        # S11: a runnable quick-start block before the evidence sections.
        quick = section_text(text, "Quick run")
        stem = showcase.split("/", 1)[1]
        command = QUICKSTART_CASE.get(stem, stem)
        if not quick:
            problems.append(f"{showcase}.rst: showcase page has no Quick run section")
        else:
            if f"quickstart.py {command}" not in quick:
                problems.append(f"{showcase}.rst: Quick run does not name quickstart.py {command}")
            if not LITERAL.findall(quick):
                problems.append(f"{showcase}.rst: Quick run has no included expected output")
    showcase_index = source / "showcase" / "index.rst"
    if showcase_index.is_file():
        index_text = showcase_index.read_text(encoding="utf-8", errors="replace")
        for card in CARD_NAMES:
            if card not in index_text:
                problems.append(f"showcase/index.rst: four-card contract misses card {card!r}")
        docs = set()
        for raw in DOC_ROLE.findall(index_text):
            match = re.search(r"<([^>]+)>\s*$", raw)
            target = (match.group(1) if match else raw).strip()
            if target.startswith("../") or target.startswith("/"):
                continue
            target = target[:-4] if target.endswith(".rst") else target
            docs.add(f"showcase/{target}")
        missing_links = sorted(case_pages - docs)
        if missing_links:
            problems.append(f"showcase/index.rst: card links miss: {', '.join(missing_links)}")
    quickstart = source / "showcase" / "quickstart.rst"
    if not quickstart.is_file():
        problems.append("showcase/quickstart.rst: missing")
    else:
        quick_text = quickstart.read_text(encoding="utf-8", errors="replace")
        quick_docs = set()
        for raw in DOC_ROLE.findall(quick_text):
            match = re.search(r"<([^>]+)>\s*$", raw)
            target = (match.group(1) if match else raw).strip()
            if target.startswith("../") or target.startswith("/"):
                continue
            target = target[:-4] if target.endswith(".rst") else target
            quick_docs.add(f"showcase/{target}")
        missing_links = sorted(case_pages - quick_docs)
        if missing_links:
            problems.append(f"showcase/quickstart.rst: links miss: {', '.join(missing_links)}")
        if "quickstart.py" not in quick_text:
            problems.append("showcase/quickstart.rst: names no quickstart.py command")
    return problems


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

    # S6: every guide page has at least one included artifact, and the include's
    # target exists. This is what keeps a guide from becoming prose that talks
    # about an example the reader cannot see.
    for guide in sorted(guide_pages):
        page = source / f"{guide}.rst"
        text = page.read_text(encoding="utf-8", errors="replace")
        includes = LITERAL.findall(text)
        if not includes:
            problems.append(f"{guide}.rst: guide page has no literalinclude example")
            continue
        for path in includes:
            if path.startswith("/"):
                candidate = source / path.lstrip("/")
            else:
                candidate = page.parent / path
            if not candidate.is_file():
                problems.append(f"{guide}.rst: literalinclude '{path}' names no file")

    showcase_index = source / "showcase" / "index.rst"
    showcase_pages = rel_pages(source, "showcase")
    showcase_entries = {
        entry for caption, entries in blocks if caption == "Showcase" for entry in entries
    }
    if not showcase_index.is_file():
        problems.append(f"{SPHINX}/showcase/index.rst: missing")
    else:
        missing = sorted((showcase_pages | {"showcase/index"}) - showcase_entries)
        extra = sorted(showcase_entries - showcase_pages - {"showcase/index"})
        if missing:
            problems.append(f"index.rst: Showcase toctree misses: {', '.join(missing)}")
        if extra:
            problems.append(f"index.rst: Showcase toctree lists unknown page(s): {', '.join(extra)}")
        nested = parse_toctrees(showcase_index.read_text(encoding="utf-8", errors="replace"), showcase_index.parent)
        if nested:
            problems.append("showcase/index.rst: must not carry a nested toctree (Showcase pages are direct entries)")

    problems.extend(showcase_problems(root))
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
                    "   :caption: Showcase",
                    "",
                    "   showcase/index",
                    "   showcase/quickstart",
                    "   showcase/showcase-a",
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
        (source / "example.c").write_text("int example(void) { return 0; }\n", encoding="utf-8")
        (source / "guides/a.rst").write_text(
            "Guide\n=====\n\n.. literalinclude:: ../example.c\n", encoding="utf-8"
        )
        (source / "showcase/index.rst").write_text(
            "Showcase\n========\n\n"
            ".. list-table::\n\n"
            "   * - **Learn on the device**\n"
            "     - one\n     - a number\n     - host; :doc:`showcase-a`\n"
            "   * - **See the scene**\n"
            "     - one\n     - a number\n     - host\n"
            "   * - **Hear the word**\n"
            "     - one\n     - a number\n     - host\n"
            "   * - **Dream in tokens**\n"
            "     - one\n     - a number\n     - not yet\n\n"
            "Next: :doc:`quickstart`.\n",
            encoding="utf-8",
        )
        (source / "showcase/quickstart.rst").write_text(
            "Quick\n=====\n\n"
            "Start at :doc:`showcase-a`.\n\n"
            ".. code-block:: sh\n\n   python3 docs/sphinx/scripts/quickstart.py all\n",
            encoding="utf-8",
        )
        (source / "showcase/showcase-a.rst").write_text(
            "Show\n====\n\n"
            ".. admonition:: Scope of this page\n\n"
            "   **Answers:** fixture.\n"
            "   **Not here:** fixture.\n\n"
            "**A hook sentence with a number.**\n\n"
            "**Where it ran:** ``host``.\n\n"
            ".. figure:: ../images/x.png\n"
            "   :alt: fixture\n\n"
            "   Caption that does **not** show a proof.\n\n"            "Quick run\n---------\n\n"
            ".. code-block:: sh\n\n   python3 docs/sphinx/scripts/quickstart.py showcase-a\n\n"
            ".. literalinclude:: ../example.c\n   :language: text\n\n"            "What it is\n----------\n\nFixture.\n\n"
            "Where it ran\n------------\n\n"
            "``host`` here, **not yet** on target.\n\n"
            "What it is not\n--------------\n\n"
            "- **Not one.** First boundary.\n"
            "- **Not two.** Second boundary.\n"
            "- **Not three.** Third boundary.\n",
            encoding="utf-8",
        )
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

        guide_a = source / "guides/a.rst"
        clean_guide_a = guide_a.read_text(encoding="utf-8")
        guide_a.write_text("Guide\n=====\n", encoding="utf-8")
        if not any("has no literalinclude" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a guide without an example should fail, got {check(root)}")
        guide_a.write_text("Guide\n=====\n\n.. literalinclude:: ../missing.c\n", encoding="utf-8")
        if not any("names no file" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a missing literalinclude file should fail, got {check(root)}")
        guide_a.write_text(clean_guide_a, encoding="utf-8")

        guide_index = source / "guides/index.rst"
        clean_guides = guide_index.read_text(encoding="utf-8")
        guide_index.write_text("Guides\n======\n", encoding="utf-8")
        if not any("commitment table misses" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a missing commitment entry should fail, got {check(root)}")
        guide_index.write_text(clean_guides, encoding="utf-8")

        (source / "showcase/showcase-b.rst").write_text("Other\n=====\n", encoding="utf-8")
        if not any("index.rst: Showcase toctree misses" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL an unlisted showcase page should fail, got {check(root)}")
        (source / "showcase/showcase-b.rst").unlink()

        index.write_text(clean_index.replace("   capability\n", "   missing-page\n"), encoding="utf-8")
        if not any("resolves to no page" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL an unresolved toctree entry should fail, got {check(root)}")
        index.write_text(clean_index, encoding="utf-8")

        showcase_a = source / "showcase/showcase-a.rst"
        clean_showcase_a = showcase_a.read_text(encoding="utf-8")
        showcase_a.write_text(clean_showcase_a.replace(".. figure:: ../images/x.png", ""), encoding="utf-8")
        if not any("showcase page has no figure" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a showcase page without a figure should fail, got {check(root)}")
        showcase_a.write_text(clean_showcase_a.replace("does **not** show", "shows"), encoding="utf-8")
        if not any("caption does not say what it does not show" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a showcase caption without a boundary should fail, got {check(root)}")
        showcase_a.write_text(clean_showcase_a, encoding="utf-8")

        showcase_a.write_text(clean_showcase_a.replace(
            "- **Not three.** Third boundary.\n", ""), encoding="utf-8")
        if not any("What it is not has 2" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a showcase page with two boundaries should fail, got {check(root)}")
        showcase_a.write_text(clean_showcase_a.replace("Quick run", "Run it"), encoding="utf-8")
        if not any("showcase page has no Quick run section" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a showcase page without Quick run should fail, got {check(root)}")
        showcase_a.write_text(clean_showcase_a, encoding="utf-8")

        showcase_index = source / "showcase/index.rst"
        clean_showcase_index = showcase_index.read_text(encoding="utf-8")
        showcase_index.write_text(clean_showcase_index + "\n.. toctree::\n\n   showcase-a\n", encoding="utf-8")
        if not any("must not carry a nested toctree" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a nested Showcase toctree should fail, got {check(root)}")
        showcase_index.write_text(clean_showcase_index, encoding="utf-8")

        showcase_index.write_text(clean_showcase_index.replace("Dream in tokens", "Dream"), encoding="utf-8")
        if not any("four-card contract misses" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a missing card should fail, got {check(root)}")
        showcase_index.write_text(clean_showcase_index, encoding="utf-8")
        showcase_index.write_text(clean_showcase_index.replace(":doc:`showcase-a`", "showcase-a"), encoding="utf-8")
        if not any("card links miss" in p for p in check(root)):
            failures += 1
            print(f"[guidefull:selftest] FAIL a showcase page without a card link should fail, got {check(root)}")
        showcase_index.write_text(clean_showcase_index, encoding="utf-8")

    if failures:
        print(f"[guidefull:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[guidefull:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove each structural rule can fail")
    parser.add_argument("--showcase", action="store_true",
                        help="run only the showcase figure/status/not-claimed/card rules")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.showcase:
        problems = showcase_problems(ROOT)
        label = "showcase"
    else:
        problems = check()
        label = "guidefull"
    if problems:
        for problem in problems:
            print(f"[{label}] {problem}", file=sys.stderr)
        print(f"[{label}] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    if args.showcase:
        print("[guidefull] OK (showcase hook, figure, status, boundaries, quick run and four cards agree)")
    else:
        print("[guidefull] OK (chapter order, guide commitments, guide examples and showcase toctree agree)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
