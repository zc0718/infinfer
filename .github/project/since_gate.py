#!/usr/bin/env python3
"""S1 -- no annotation may claim a release this project has not made.

**Why this gate exists.** `@since 0.2.0` reads like a fact and is checked by nobody: `docannot`
D2 only asks that the tag is *present*, so a body annotated `0.2.0` in a package whose
`metadata.json` says `0.1.0` is a statement about a release that will never exist. The tree had
170 of them (97 x `0.2.0`, 73 x `0.3.0`) inherited from the upstream template's own release
history, which is exactly the kind of inherited detail that survives every review because it
looks like somebody else's business.

The rule is one-sided on purpose: `@since V` must satisfy `V <= package version`. Equality is
not required, because a 0.2.0 release would legitimately keep `0.1.0` on the bodies that shipped
in 0.1.0 -- what must never happen is an annotation **ahead of** the package, because that is a
claim about the future wearing the clothes of a record about the past. Today the two coincide
(this repository ships 0.1.0 and nothing else), so the rule reads as "everything says 0.1.0";
at the next release it keeps being true without a rewrite of history.

  S1 `@since V` in a file this project owns satisfies `V <= metadata.json:version`.
  S2 the scan is not vacuous: the globs have to match files and find annotations, because a
     gate that walks nothing is green for the wrong reason.

The four vendored test frameworks in `include/` are exempt with a reason: their `@since` is
upstream history (doctest writes `@since 1.0` and `2.0` about *its own* releases), and rewriting
it would falsify provenance rather than fix a claim.

S1 存在的理由：`@since 0.2.0` 读起来像事实，却没人检查——`docannot` D2 只要求标签**存在**。于是
一个 `metadata.json` 写着 `0.1.0` 的包里，体上标着 `0.2.0` 就是在陈述一个永远不会存在的版本。树里
曾有 170 处（`0.2.0` 97 处、`0.3.0` 73 处），全部继承自上游模板自己的发布史——正是那种"看起来
是别人的事"而穿越每一轮评审的继承细节。

规则刻意是单边的：`@since V` 只需满足 `V <= 包版本`。不要求相等，因为 0.2.0 发布时，0.1.0 就存在
的体理应继续写 `0.1.0`；绝不能发生的是标注**跑到包版本前面**——那是披着"记录过去"外衣的未来主张。
今天两者重合（本仓只发 0.1.0），所以规则读起来就是"全部写 0.1.0"；下一版发布时它依然成立，且不必
改写历史。

`include/` 下四个内置测试框架带理由豁免：它们的 `@since` 是上游自己的发布史（doctest 用 `1.0`/
`2.0` 讲它自己的版本），改写它是伪造出处，而不是修正主张。

Usage: ``python3 .github/project/since_gate.py`` / ``--selftest``.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Everything this project authors. `include/` is deliberately not a directory glob: the four
# vendored frameworks live next to our own headers, so the owned tree is named file-pattern by
# file-pattern and the frameworks are exempted by name below.
#
# 本仓自己写的东西。`include/` 刻意不按目录通配：四个内置框架就躺在我们自己的头文件旁边，所以
# 只点名我们自己那几个子目录，框架按文件名豁免。
OWNED = (
    "include/infinfer/**/*.h",
    "include/infinfer/**/*.hpp",
    "src/**/*.c",
    "src/**/*.cpp",
    "src/**/*.h",
    "src/**/*.hpp",
    "test_package/test/**/*.cpp",
    ".github/project/**/*.c",
    ".github/project/**/*.h",
    "docs/doxygen/dox/**/*.dox",
    "docs/doxygen/dox/**/*.cxx",
    "api/**/*.cpp",
)

EXEMPT = {
    "include/ctest.h": "vendored C test framework; its @since is upstream history",
    "include/cpptest.hpp": "vendored C++ test framework; its @since is upstream history",
    "include/doctest.hpp": "vendored doctest (UNLICENSED, see NOTICE); it annotates its own releases 1.0 and 2.0",
    "include/etl.hpp": "vendored header kept with the template's demo unit; its @since is not ours to rewrite",
}

SINCE = re.compile(r"@since\s+(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.\-]+)?)")
MIN_FILES = 40


def package_version(root):
    data = json.loads((Path(root) / "metadata.json").read_text(encoding="utf-8"))
    return str(data["version"])


def semver(text):
    """Comparable form of `MAJOR.MINOR.PATCH[...]`: the numeric triple, since a pre-release tag
    only ever sorts below the release it precedes and this gate compares against a release."""
    core = re.split(r"[-+]", text, maxsplit=1)[0]
    return tuple(int(part) for part in core.split("."))


def owned_files(root):
    base = Path(root)
    found = []
    for pattern in OWNED:
        found.extend(sorted(base.glob(pattern)))
    return [path for path in found if path.is_file()]


def audit(root=ROOT):
    version = package_version(root)
    wanted = semver(version)
    problems = []
    scanned = 0
    annotations = 0
    for path in owned_files(root):
        rel = path.relative_to(Path(root)).as_posix()
        if rel in EXEMPT:
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in SINCE.finditer(text):
            annotations += 1
            claimed = match.group(1)
            if semver(claimed) > wanted:
                line = text.count("\n", 0, match.start()) + 1
                problems.append(
                    f"S1 {rel}:{line}: `@since {claimed}` is ahead of the package version "
                    f"{version} -- an annotation may record a release, never announce one"
                )
    if annotations == 0:
        problems.append(
            "S2 no `@since` annotation was found in any owned file -- the globs match "
            f"{scanned} file(s), so either the tree moved or this gate is scanning nothing and "
            "would be green forever"
        )
    elif scanned < MIN_FILES:
        problems.append(
            f"S2 only {scanned} owned file(s) matched (expected at least {MIN_FILES}) -- a "
            f"shrinking scan is how a gate quietly stops covering the tree"
        )
    return problems, scanned, annotations


def selftest():
    """Two fixtures on their own trees: an annotation ahead of the package is red, one that is
    behind it is green (the rule is one-sided by design), and an empty tree is red for being
    empty rather than green for having no problems."""
    import tempfile

    cases = [
        ("S1 a body annotated with a future version is red", "0.2.0", "is ahead of the package version"),
        ("S1 a body annotated with the package version is green", "0.1.0", None),
        ("S1 a body annotated with an older version is green", "0.0.9", None),
    ]
    failures = 0
    for name, since, expected in cases:
        with tempfile.TemporaryDirectory(prefix="since-selftest-") as workdir:
            base = Path(workdir)
            (base / "src").mkdir(parents=True)
            (base / "metadata.json").write_text('{"version": "0.1.0"}\n', encoding="utf-8")
            for index in range(MIN_FILES):
                (base / "src" / f"unit{index:02d}.c").write_text(
                    f"/**\n * @brief [en] x\n * @brief [zh] 好\n * @since {since}\n */\nvoid f(void) {{}}\n",
                    encoding="utf-8",
                )
            problems, _, _ = audit(base)
            joined = "\n".join(problems)
            ok = not problems if expected is None else expected in joined
            print(f"[since:selftest] {'PASS' if ok else 'FAIL'} {name}")
            if not ok:
                failures += 1
                print(f"[since:selftest]   expected: {expected!r}\n[since:selftest]   got: {problems}")
    with tempfile.TemporaryDirectory(prefix="since-selftest-") as workdir:
        base = Path(workdir)
        (base / "metadata.json").write_text('{"version": "0.1.0"}\n', encoding="utf-8")
        problems, _, _ = audit(base)
        ok = "S2 no `@since` annotation" in "\n".join(problems)
        print(f"[since:selftest] {'PASS' if ok else 'FAIL'} S2 a tree with no annotations is red")
        if not ok:
            failures += 1
            print(f"[since:selftest]   got: {problems}")
    if failures:
        print(f"[since:selftest] {failures} case(s) FAILED", file=sys.stderr)
        return 1
    print(f"[since:selftest] {4} case(s) behave as specified")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--selftest", action="store_true", help="prove the rule can fail")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    problems, scanned, annotations = audit(ROOT)
    for problem in problems:
        print(f"[since] {problem}")
    print(
        f"[since] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s); "
        f"{annotations} annotation(s) in {scanned} file(s), package version {package_version(ROOT)})"
    )
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
