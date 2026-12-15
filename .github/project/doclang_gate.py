#!/usr/bin/env python3
"""A14 · Sphinx is English-only and Doxygen keeps its two languages paired.

The two documentation faces use different language contracts. Sphinx is the
delivery site and is written in English; a Chinese paragraph in an RST page
reaches a reader who cannot rely on the locale being built. Doxygen is bilingual
on purpose, so every block that carries one language marker has to carry the
other one as well -- otherwise the language-filtered build silently drops text
from one of the two leaves.

Rules:

  L1 ``docs/sphinx/source/conf.py`` pins ``language`` to ``en``.
  L2 no Sphinx page under ``docs/sphinx/source/**/*.rst`` contains CJK text.
  L3 every Doxygen ``.dox`` page carries both ``[en]`` and ``[zh]`` markers in
     equal numbers.

``--selftest`` proves each rule can go red and that a clean tree is green.
"""

import argparse
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONF = pathlib.Path("docs/sphinx/source/conf.py")
SOURCE = pathlib.Path("docs/sphinx/source")
DOX = pathlib.Path("docs/doxygen/dox")
CJK = re.compile(r"[\u4e00-\u9fff]")
LANGUAGE = re.compile(r"^language\s*=\s*['\"]([^'\"]+)['\"]", re.M)


def check(root=ROOT):
    root = pathlib.Path(root)
    problems = []
    conf = root / CONF
    if not conf.is_file():
        problems.append(f"{CONF}: missing")
    else:
        match = LANGUAGE.search(conf.read_text(encoding="utf-8", errors="replace"))
        if match is None:
            problems.append(f"{CONF}: no language assignment")
        elif match.group(1) != "en":
            problems.append(f"{CONF}: language is {match.group(1)!r}, expected 'en'")

    pages = sorted((root / SOURCE).rglob("*.rst"))
    if not pages:
        problems.append(f"{SOURCE}: no Sphinx page found")
    for page in pages:
        for line_no, line in enumerate(page.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if CJK.search(line):
                problems.append(f"{page.relative_to(root)}:{line_no}: CJK text in an English-only Sphinx page")
                break

    dox_files = sorted((root / DOX).rglob("*.dox"))
    if not dox_files:
        problems.append(f"{DOX}: no Doxygen page found")
    for path in dox_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        en = len(re.findall(r"\[en\]", text))
        zh = len(re.findall(r"\[zh\]", text))
        if en == 0 or zh == 0:
            problems.append(f"{path.relative_to(root)}: missing [en] or [zh] markers ({en} en, {zh} zh)")
        elif en != zh:
            problems.append(f"{path.relative_to(root)}: {en} [en] markers against {zh} [zh] markers")

    return problems, len(pages), len(dox_files)


def selftest():
    failures = 0

    def fixture(work, conf_text, page_text, dox_text):
        root = pathlib.Path(work)
        (root / "docs/sphinx/source").mkdir(parents=True, exist_ok=True)
        (root / "docs/doxygen/dox").mkdir(parents=True, exist_ok=True)
        (root / "docs/sphinx/source/conf.py").write_text(conf_text, encoding="utf-8")
        (root / "docs/sphinx/source/index.rst").write_text(page_text, encoding="utf-8")
        (root / "docs/doxygen/dox/mainpage.dox").write_text(dox_text, encoding="utf-8")
        return check(root)[0]

    with tempfile.TemporaryDirectory(prefix="doclang-selftest-") as workdir:
        clean_conf = "language = 'en'\n"
        clean_page = "Title\n=====\n\nEnglish prose.\n"
        clean_dox = "/*! @brief [en] x\n    @brief [zh] x */\n"
        if fixture(workdir, clean_conf, clean_page, clean_dox):
            failures += 1
            print(f"[doclang:selftest] FAIL a clean fixture should pass, got {fixture(workdir, clean_conf, clean_page, clean_dox)}")

        problems = fixture(workdir, "language = 'zh_CN'\n", clean_page, clean_dox)
        if not any("expected 'en'" in p for p in problems):
            failures += 1
            print(f"[doclang:selftest] FAIL a non-English pin should fail, got {problems}")

        problems = fixture(workdir, clean_conf, "Title\n=====\n\n中文段落。\n", clean_dox)
        if not any("CJK" in p for p in problems):
            failures += 1
            print(f"[doclang:selftest] FAIL a CJK Sphinx page should fail, got {problems}")

        problems = fixture(workdir, clean_conf, clean_page, "/*! @brief [en] only */\n")
        if not any("missing [en] or [zh]" in p for p in problems):
            failures += 1
            print(f"[doclang:selftest] FAIL unpaired Doxygen markers should fail, got {problems}")

        problems = fixture(workdir, clean_conf, clean_page, "/*! [en] a [en] b [zh] c */\n")
        if not any("against" in p for p in problems):
            failures += 1
            print(f"[doclang:selftest] FAIL unbalanced markers should fail, got {problems}")

    if failures:
        print(f"[doclang:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[doclang:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove each language rule can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    problems, pages, dox_files = check()
    if problems:
        for problem in problems:
            print(f"[doclang] {problem}", file=sys.stderr)
        print(f"[doclang] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print(f"[doclang] OK ({pages} Sphinx page(s) English-only, {dox_files} Doxygen page(s) paired, conf.py pins en)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
