#!/usr/bin/env python3
"""Every declaration in the installed headers must be callable from C *and* from C++ under one name.

Gaps G-40 recorded the failure this rule exists for: `tensor.h` and `graph.h` were missing
`extern "C"`, the whole C++ test suite stayed green (every consumer was C++, and the recipe's
`_make_c_compatible()` re-wrapped the *exported* headers), and the first C consumer -- the
bare-metal KAT image -- failed at link time. Nothing in the tree notices the difference, because
a C compiler does not mangle and a C++ one does.

So the check is done by looking at what a **C++** consumer references. Each probe takes the
address of every declared function; the object then carries one undefined symbol per function,
and those symbols must be unmangled. If a header forgot `extern "C"`, the C++ probe emits
`_Z...` and the rule goes red.

Rules:

  A1 the header scan finds a plausible number of declarations (an empty set is red, not green)
  A2 the C probe compiles and every referenced symbol is unmangled
  A3 the C++ probe compiles and every referenced symbol is unmangled -- the G-40 catch
  A4 both probes reference the same names, so neither language can drift from the other

`--selftest` builds a header without `extern "C"` and proves A3 fails on it, and one with it and
proves it passes.
"""

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
INCLUDE = ROOT / "include"
DOWNSTREAM_SCAN = ("include",)
BANNED = ("include/cpptest.hpp", "include/ctest.h", "include/doctest.hpp", "include/etl.hpp")
CLAIM_BASIS = ROOT / ".github" / "project" / "claim-basis.json"

DECL_RE = re.compile(r"\b(infr_[a-z0-9_]+)\s*\(")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
LINE_COMMENT = re.compile(r"//[^\n]*")
SYMBOL_RE = re.compile(r"^\s+U (\S+)$", re.M)

# Extended rules (P1): every public header carries one bilingual claim @note
# (id + level + pinning case), and every infr_status-returning function names
# at least one non-OK status code in its Doxygen block.
REFUSAL_CODES = (
    "INFR_ERR_INVALID_ARGUMENT",
    "INFR_ERR_UNSUPPORTED",
    "INFR_ERR_BUFFER_TOO_SMALL",
    "INFR_ERR_NOT_IMPLEMENTED",
)
FILE_BLOCK_RE = re.compile(r"/\*!.*?\*/", re.S)
DOC_BLOCK_RE = re.compile(r"/\*\*(.*?)\*/", re.S)
CLAIM_NOTE_EN_RE = re.compile(r"@note \[en\] Claim `([^`]+)` \(L([1-5])\), pinned by\s+`([^`]+)`")
CLAIM_NOTE_ZH_RE = re.compile(r"@note \[zh\] 主张 `([^`]+)`（L([1-5])），由\s+`([^`]+)`")
STATUS_DECL_RE = re.compile(r"infr_status\s+(infr_[a-z0-9_]+)\s*\(")


def headers():
    out = []
    for path in sorted((ROOT / "include").rglob("*.h")):
        relative = path.relative_to(ROOT).as_posix()
        if relative in BANNED:
            continue  # template-owned test/utility headers, not the product ABI
        out.append(path)
    return out


def declared(paths):
    """Function names declared in the installed headers.

    Two kinds of false positive have to be removed, and both were caught by the gate failing
    on its first run rather than by reading the regex: `typedef infr_status (*infr_kernel_fn)(...)`
    matches `infr_status (` as if it were a call, and the typedef's own name matches too. So a
    candidate is dropped when its line says `typedef`, and when it appears inside a
    function-pointer declarator.
    """
    names = set()
    fnptr = set()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        text = BLOCK_COMMENT.sub(" ", text)
        text = LINE_COMMENT.sub(" ", text)
        fnptr.update(re.findall(r"\(\s*\*\s*(infr_[a-z0-9_]+)\s*\)", text))
        for match in DECL_RE.finditer(text):
            line_start = text.rfind("\n", 0, match.start()) + 1
            line = text[line_start:match.start()]
            if "typedef" in line:
                continue
            names.add(match.group(1))
    return sorted(names - fnptr)


def probe(names, language):
    lines = ["#include <infinfer/infinfer.h>", ""]
    if language == "cxx":
        lines.append("extern \"C\" {")
    lines.append("void *const infr_probe_table[] = {")
    for name in names:
        lines.append(f"    (void *)&{name},")
    lines.append("};")
    if language == "cxx":
        lines.append("}")
    lines.append("")
    return "\n".join(lines)


def compile_probe(source, language, workdir):
    suffix = ".cpp" if language == "cxx" else ".c"
    src = pathlib.Path(workdir) / ("probe" + suffix)
    src.write_text(source, encoding="utf-8")
    obj = pathlib.Path(workdir) / ("probe" + suffix + ".o")
    compiler = "c++" if language == "cxx" else "cc"
    std = "-std=c++17" if language == "cxx" else "-std=c11"
    done = subprocess.run(
        [compiler, std, "-I", str(INCLUDE), "-c", str(src), "-o", str(obj)],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        return None, (done.stderr.strip().splitlines() or ["compile failed"])[-1]
    nm = subprocess.run(
        ["nm", "-u", str(obj)], capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    if nm.returncode != 0:
        return None, "nm failed on the probe object"
    return sorted(set(SYMBOL_RE.findall(nm.stdout))), None


def check(names, workdir):
    problems = []
    if len(names) < 10:
        problems.append(
            f"api: only {len(names)} declaration(s) found under include/ -- the scan is broken, "
            "and a rule that finds nothing must not be green"
        )
        return problems

    seen = {}
    for language in ("c", "cxx"):
        symbols, error = compile_probe(probe(names, language), language, workdir)
        if error:
            problems.append(f"api: the {language} consumer does not compile: {error}")
            continue
        seen[language] = set(symbols)
        mangled = [s for s in symbols if not s.startswith("infr_")]
        if mangled:
            problems.append(
                f"api: the {language} consumer references mangled symbol(s) {mangled[:4]} -- a "
                "declaration is missing extern \"C\" (see gaps G-40)"
            )
        missing = [n for n in names if f"__imp_{n}" not in symbols and n not in symbols]
        if missing:
            problems.append(
                f"api: the {language} consumer does not reference {missing[:4]} -- they were "
                "declared in a header but the linker would not find them"
            )
    if "c" in seen and "cxx" in seen and seen["c"] != seen["cxx"]:
        only_c = sorted(seen["c"] - seen["cxx"])[:4]
        only_cxx = sorted(seen["cxx"] - seen["c"])[:4]
        problems.append(
            f"api: the two consumers disagree on names (only C: {only_c}, only C++: {only_cxx})"
        )
    return problems


def _relative(path):
    try:
        return pathlib.Path(path).relative_to(ROOT).as_posix()
    except ValueError:
        return pathlib.Path(path).name


def _normalized_file_block(path):
    """The header's first /*! ... */ block, joined into one line for regex work."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    match = FILE_BLOCK_RE.search(text)
    if match is None:
        return ""
    return re.sub(r"\n\s*\*?\s?", " ", match.group(0))


def _claim_notes(path):
    """Return [(lang, id, level, case)] from the header's file block."""
    block = _normalized_file_block(path)
    notes = [("en",) + match for match in CLAIM_NOTE_EN_RE.findall(block)]
    notes += [("zh",) + match for match in CLAIM_NOTE_ZH_RE.findall(block)]
    return notes


def claims_from_basis(path=CLAIM_BASIS):
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return {claim["id"]: claim for claim in data.get("claims", [])}


def case_corpus(root=ROOT):
    """Every test/gate source outside include/, so a case name can be checked."""
    root = pathlib.Path(root)
    chunks = []
    basis = root / ".github" / "project" / "claim-basis.json"
    if basis.is_file():
        chunks.append(basis.read_text(encoding="utf-8", errors="replace"))
    roots = (root / "test_package", root / ".github" / "project", root / "src", root / "api",
             root / "docs" / "doxygen" / "dox")
    suffixes = (".c", ".cpp", ".h", ".hpp", ".py", ".json", ".rst", ".dox", ".cxx")
    for base in roots:
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in suffixes:
                chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def case_exists(case, corpus):
    if case in corpus:
        return True
    if "." in case:
        suite, _, name = case.partition(".")
        pattern = re.compile(r"TEST\s*\(\s*" + re.escape(suite) + r"\s*,\s*" + re.escape(name) + r"\s*\)")
        if pattern.search(corpus):
            return True
    return False


def check_claim_notes(paths, claims, corpus):
    """PA1-PA4: one bilingual claim note per header, agreeing with the basis."""
    problems = []
    for path in paths:
        notes = _claim_notes(path)
        en = [note for note in notes if note[0] == "en"]
        zh = [note for note in notes if note[0] == "zh"]
        rel = _relative(path)
        if len(en) != 1 or len(zh) != 1:
            problems.append(
                f"api: {rel}: needs exactly one [en] and one [zh] claim @note, found {len(en)} [en] and "
                f"{len(zh)} [zh]"
            )
            continue
        _, claim_id, level, case = en[0]
        zh_id, zh_level, zh_case = zh[0][1], zh[0][2], zh[0][3]
        if (claim_id, level, case) != (zh_id, zh_level, zh_case):
            problems.append(
                f"api: {rel}: the [en] and [zh] claim notes disagree ([en] {claim_id}/L{level}/{case} vs "
                f"[zh] {zh_id}/L{zh_level}/{zh_case})"
            )
            continue
        claim = claims.get(claim_id)
        if claim is None:
            problems.append(f"api: {rel}: claim '{claim_id}' is not in claim-basis.json")
            continue
        if int(level) != int(claim.get("level", -1)):
            problems.append(
                f"api: {rel}: claim '{claim_id}' is declared L{claim.get('level')} in claim-basis.json but "
                f"the header says L{level}"
            )
        if not case_exists(case, corpus):
            problems.append(f"api: {rel}: pinning case '{case}' for claim '{claim_id}' was not found in the tree")
    return problems


def _declaration_after(block_match, text):
    after = text[block_match.end():]
    index = 0
    while True:
        while index < len(after) and after[index] in " \t\r\n":
            index += 1
        if after.startswith("//", index):
            newline = after.find("\n", index)
            index = len(after) if newline < 0 else newline + 1
            continue
        break
    return STATUS_DECL_RE.match(after[index:])


def status_coverage(paths):
    """Return (total, covered, uncovered) for infr_status-returning functions."""
    total = 0
    covered = 0
    uncovered = []
    for path in paths:
        text = pathlib.Path(path).read_text(encoding="utf-8")
        rel = _relative(path)
        for match in DOC_BLOCK_RE.finditer(text):
            decl = _declaration_after(match, text)
            if decl is None:
                continue
            total += 1
            if any(code in match.group(1) for code in REFUSAL_CODES):
                covered += 1
            else:
                uncovered.append(f"{rel}:{decl.group(1)}")
    return total, covered, uncovered


def selftest_claim_rules():
    failures = 0
    with tempfile.TemporaryDirectory(prefix="api-claim-selftest-") as workdir:
        root = pathlib.Path(workdir)

        def write(name, en_claim, zh_claim, extra=""):
            path = root / name
            note_en = f" * @note [en] Claim `{en_claim}` (L2), pinned by `demo_case`.\n" if en_claim else ""
            note_zh = f" * @note [zh] 主张 `{zh_claim}`（L2），由 `demo_case` 钉住。\n" if zh_claim else ""
            path.write_text(
                "/*!\n * @ingroup group_runtime\n * @file\n" + note_en + note_zh + extra + " * @since 0.1.0\n */\n",
                encoding="utf-8",
            )
            return path

        claims = {"demo-claim": {"id": "demo-claim", "level": 2}}
        corpus = "void demo_case() {}\n"

        good = write("good.h", "demo-claim", "demo-claim")
        problems = check_claim_notes([good], claims, corpus)
        if problems:
            failures += 1
            print(f"[api:selftest] FAIL a matching bilingual claim note should pass, got {problems}")

        missing_zh = write("missing_zh.h", "demo-claim", "")
        problems = check_claim_notes([missing_zh], claims, corpus)
        if not any("exactly one" in p for p in problems):
            failures += 1
            print(f"[api:selftest] FAIL a missing [zh] note should fail, got {problems}")

        wrong_level = write("wrong_level.h", "demo-claim", "demo-claim").read_text(encoding="utf-8")
        wrong_level = wrong_level.replace("(L2)", "(L3)")
        wrong_level_path = root / "wrong_level.h"
        wrong_level_path.write_text(wrong_level, encoding="utf-8")
        problems = check_claim_notes([wrong_level_path], claims, corpus)
        if not any("L2" in p and "L3" in p for p in problems):
            failures += 1
            print(f"[api:selftest] FAIL a level mismatch should fail, got {problems}")

        unknown_case = write("unknown_case.h", "demo-claim", "demo-claim").read_text(encoding="utf-8")
        unknown_case = unknown_case.replace("demo_case", "no_such_case")
        unknown_case_path = root / "unknown_case.h"
        unknown_case_path.write_text(unknown_case, encoding="utf-8")
        problems = check_claim_notes([unknown_case_path], claims, corpus)
        if not any("not found" in p for p in problems):
            failures += 1
            print(f"[api:selftest] FAIL a missing case should fail, got {problems}")

        unknown_id = write("unknown_id.h", "demo-claim", "demo-claim").read_text(encoding="utf-8")
        unknown_id = unknown_id.replace("demo-claim", "missing-claim")
        unknown_id_path = root / "unknown_id.h"
        unknown_id_path.write_text(unknown_id, encoding="utf-8")
        problems = check_claim_notes([unknown_id_path], claims, corpus)
        if not any("not in claim-basis.json" in p for p in problems):
            failures += 1
            print(f"[api:selftest] FAIL an unknown claim id should fail, got {problems}")

        covered = root / "covered.h"
        covered.write_text(
            "/**\n * @brief [en] Demo.\n * @brief [zh] 演示。\n * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT on null.\n */\n"
            "infr_status infr_demo(void);\n",
            encoding="utf-8",
        )
        uncovered = root / "uncovered.h"
        uncovered.write_text(
            "/**\n * @brief [en] Demo.\n * @brief [zh] 演示。\n * @return INFR_OK on success.\n */\n"
            "infr_status infr_demo(void);\n",
            encoding="utf-8",
        )
        total, got, missing = status_coverage([covered])
        if (total, got, missing) != (1, 1, []):
            failures += 1
            print(f"[api:selftest] FAIL a refusal code should count, got {total}/{got}/{missing}")
        total, got, missing = status_coverage([uncovered])
        if got != 0 or not any("infr_demo" in item for item in missing):
            failures += 1
            print(f"[api:selftest] FAIL a missing refusal code should be reported, got {total}/{got}/{missing}")

    return failures


def selftest():
    failures = 0
    workdir = tempfile.mkdtemp(prefix="api-selftest-")
    try:
        with_marker = pathlib.Path(workdir) / "with.h"
        without_marker = pathlib.Path(workdir) / "without.h"
        with_marker.write_text(
            '#ifdef __cplusplus\nextern "C" {\n#endif\n'
            "void infr_alpha(void);\n"
            '#ifdef __cplusplus\n}\n#endif\n',
            encoding="utf-8",
        )
        without_marker.write_text("void infr_alpha(void);\n", encoding="utf-8")

        for label, header, want_red in (
            ("A3 a header with extern \"C\" is green", with_marker, False),
            ("A3 a header without extern \"C\" is red", without_marker, True),
        ):
            src = pathlib.Path(workdir) / "probe.cpp"
            src.write_text(
                f'#include "{header}"\n'
                "void *const infr_probe_table[] = {(void *)&infr_alpha};\n",
                encoding="utf-8",
            )
            obj = pathlib.Path(workdir) / "probe.o"
            done = subprocess.run(
                ["c++", "-std=c++17", "-c", str(src), "-o", str(obj)],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
            )
            if done.returncode != 0:
                failures += 1
                print(f"[api:selftest] FAIL {label}: probe did not compile")
                continue
            nm = subprocess.run(
                ["nm", "-u", str(obj)], capture_output=True, text=True, stdin=subprocess.DEVNULL
            )
            symbols = SYMBOL_RE.findall(nm.stdout)
            red = any(not s.startswith("infr_") for s in symbols)
            if red == want_red:
                print(f"[api:selftest] PASS {label} (symbols: {symbols})")
            else:
                failures += 1
                print(f"[api:selftest] FAIL {label}: symbols were {symbols}")

        problems = check(["infr_only_a", "infr_only_b"], workdir)
        if any("scan is broken" in p for p in problems):
            print("[api:selftest] PASS A1 an empty scan is red")
        else:
            failures += 1
            print(f"[api:selftest] FAIL A1 expected an empty-scan report, got {problems}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    failures += selftest_claim_rules()

    if failures:
        print(f"[api:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[api:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove the rules can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    paths = headers()
    names = declared(paths)
    workdir = tempfile.mkdtemp(prefix="api-gate-")
    try:
        problems = check(names, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    claims = claims_from_basis()
    corpus = case_corpus()
    problems.extend(check_claim_notes(paths, claims, corpus))

    total, covered, uncovered = status_coverage(paths)
    if total < 10:
        problems.append(f"api: only {total} infr_status function(s) found -- the scan is broken")
    if uncovered:
        problems.append(
            f"api: refusal-code coverage is {covered}/{total}; document a non-OK code for: "
            + ", ".join(uncovered[:8])
            + (" ..." if len(uncovered) > 8 else "")
        )

    if problems:
        for problem in problems:
            print(f"[api] {problem}", file=sys.stderr)
        print(f"[api] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print(f"[api] OK ({len(names)} declaration(s) reachable from C and C++ under one name; "
          f"{len(paths)} header claim note(s); refusal-code coverage {covered}/{total})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
