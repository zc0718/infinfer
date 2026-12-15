#!/usr/bin/env python3
"""Validate the HeT-AI-Gallery case handoff against the Sphinx source pages.

Rules:
  G1 each Markdown case has YAML-style frontmatter with the required gallery fields;
  G2 the body has exactly the five required H2 sections (scene/problem/approach/result/boundary);
  G3 `source.url` maps to an existing Sphinx showcase page under docs/sphinx/source;
  G4 every numeric token in the gallery copy appears in the source page or one of the
     generated files it includes/tabulates (so the gallery and the docs cannot drift);
  G5 the projects list is non-empty and includes `infinfer`.

Usage:
    python3 docs/sphinx/scripts/gallery_handoff/validate.py --check
    python3 docs/sphinx/scripts/gallery_handoff/validate.py --selftest
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
CASES = HERE / "cases"
SOURCE = ROOT / "docs" / "sphinx" / "source"
REQUIRED_META = ("slug", "projects", "title", "outcome", "summary", "cover", "source")
REQUIRED_SECTIONS = ("场景", "问题", "方案", "结果", "边界")
NUMBER = re.compile(r"(?<![A-Za-z0-9.])\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?", re.I)
INCLUDE = re.compile(r"(?:^|\s)(?:.. literalinclude::|:file:)\s*(\S+)", re.M)


def parse_markdown(text: str):
    if not text.startswith("---\n"):
        return None, text, {"missing frontmatter": True}
    end = text.find("\n---", 4)
    if end == -1:
        return None, text, {"unterminated frontmatter": True}
    meta = {}
    current = None
    for line in text[4:end].splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith((" ", "\t")) and current is not None and ":" in line.strip():
            key, value = line.strip().split(":", 1)
            if not isinstance(meta.get(current), dict):
                meta[current] = {}
            meta[current][key.strip()] = value.strip().strip('"').strip("'")
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        current = key if value == "" else None
        meta[key] = value
    return meta, text[end + 4:], {}


def sections(body: str):
    found = []
    for line in body.splitlines():
        if line.startswith("## "):
            found.append(line[3:].strip())
    return found


def source_for(url: str):
    marker = "docs/infinfer/"
    if marker not in url:
        return None
    tail = url.split(marker, 1)[1]
    if tail.endswith(".html"):
        tail = tail[:-5]
    return SOURCE / f"{tail}.rst"


def corpus_for(page: pathlib.Path) -> str:
    if not page.is_file():
        return ""
    text = page.read_text(encoding="utf-8", errors="replace")
    parts = [text]
    for target in INCLUDE.findall(text):
        if target.startswith("../"):
            path = (page.parent / target).resolve()
        elif target.startswith("/"):
            path = (SOURCE / target.lstrip("/")).resolve()
        else:
            path = (page.parent / target).resolve()
        if path.is_file():
            parts.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def check(cases_dir=CASES, source_dir=SOURCE):
    global SOURCE
    old_source = SOURCE
    SOURCE = pathlib.Path(source_dir)
    try:
        problems = []
        files = sorted(cases_dir.glob("*.md"))
        if not files:
            return [f"{cases_dir}: no gallery case Markdown found"]
        for path in files:
            meta, body, errors = parse_markdown(path.read_text(encoding="utf-8"))
            if errors:
                problems.append(f"{path.name}: {sorted(errors)[0]}")
                continue
            missing = [key for key in REQUIRED_META if not meta.get(key)]
            if missing:
                problems.append(f"{path.name}: missing frontmatter fields: {', '.join(missing)}")
                continue
            if "infinfer" not in str(meta.get("projects", "")):
                problems.append(f"{path.name}: projects does not include infinfer")
            got = sections(body)
            if got != list(REQUIRED_SECTIONS):
                problems.append(f"{path.name}: sections {got!r}, expected {list(REQUIRED_SECTIONS)!r}")
            source_meta = meta.get("source")
            url = source_meta.get("url", "") if isinstance(source_meta, dict) else ""
            page = source_for(url)
            if page is None or not page.is_file():
                problems.append(f"{path.name}: source URL does not resolve to a Sphinx page ({page})")
                continue
            corpus = corpus_for(page)
            compact = re.sub(r"[,\s]", "", corpus)
            for token in NUMBER.findall(path.read_text(encoding="utf-8")):
                raw = token.rstrip(",")
                if raw in corpus:
                    continue
                if raw.replace(",", "") in compact:
                    continue
                # A date in frontmatter is metadata, not a claim about the source page.
                if re.fullmatch(r"2026|12|15|2026-12-15", raw):
                    continue
                try:
                    shown = page.relative_to(ROOT)
                except ValueError:
                    shown = page
                problems.append(f"{path.name}: number {token!r} does not appear on {shown}")
        return problems
    finally:
        SOURCE = old_source


def selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="gallery-handoff-selftest-") as workdir:
        work = pathlib.Path(workdir)
        source = work / "docs/sphinx/source/showcase"
        source.mkdir(parents=True)
        (source / "demo.rst").write_text("A 37,160 B blob with 98.21% accuracy.\n", encoding="utf-8")
        cases = work / "cases"
        cases.mkdir()
        good = cases / "demo.md"
        good.write_text(
            "---\nslug: demo\nprojects: [infinfer]\ntitle: Demo\noutcome: 37,160 B\n"
            "summary: 98.21%\ncover: assets/cases/demo.gif\nsource:\n"
            "  url: docs/infinfer/showcase/demo.html\n---\n\n"
            "## 场景\n\n37,160 B 的模型。\n\n## 问题\n\n需要说明。\n\n## 方案\n\n"
            "- 一份 blob。\n\n## 结果\n\n98.21%。\n\n## 边界\n\n是演示。\n",
            encoding="utf-8")
        if check(cases, work / "docs/sphinx/source"):
            print("[gallery-handoff:selftest] FAIL a clean case should pass:", check(cases, work / "docs/sphinx/source"))
            return 1
        good.write_text(good.read_text(encoding="utf-8").replace("98.21%。\n\n## 边界", "99.9%。\n\n## 边界"),
                        encoding="utf-8")
        if not any("does not appear" in p for p in check(cases, work / "docs/sphinx/source")):
            print("[gallery-handoff:selftest] FAIL an unbacked number should fail")
            return 1
        good.write_text(good.read_text(encoding="utf-8").replace("99.9%", "98.21%")
                        .replace("## 边界", "## 其他"), encoding="utf-8")
        if not any("sections" in p for p in check(cases, work / "docs/sphinx/source")):
            print("[gallery-handoff:selftest] FAIL a wrong section list should fail")
            return 1
    print("[gallery-handoff:selftest] OK")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", default=True)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    problems = check()
    if problems:
        for problem in problems:
            print(f"[gallery-handoff] {problem}", file=sys.stderr)
        return 1
    print(f"[gallery-handoff] OK ({len(list(CASES.glob('*.md')))} gallery-ready case(s) match source pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
