#!/usr/bin/env python3
"""G1 -- a `grad: done` row's evidence must be a finite-difference test.

**Why this gate exists.** `census_gate` R9b already refuses a `grad: done` row whose
`grad_tests` names a test that does not exist -- but "exists" is a low bar, and the
interesting failure is one level up: `relu`'s row could name the *forward* parity test
(`kernel_parity/relu_scalar_fp32`) and stay green, because that test is real, is in the
census, and has nothing whatsoever to do with a derivative. That is the same lie R9c
refuses from the other side, and the same reasoning that made R8 necessary ("the index
pointed at nothing" was cheap to reach by rename).

So the rule is structural rather than nominal: the named test's **file** has to include the
shared finite-difference harness (`test_package/test/unit/grad_fd.hpp`). A name can be
chosen; an include cannot be faked without writing the comparison. It also keeps the content
of INV-9 in one place -- the tolerance `1e-4` lives in `grad_fd.hpp`, so a test that does not
include it cannot be quietly using a looser number.

G1 存在的理由：`census_gate` 的 R9b 只要求 `grad_tests` 点名的测试**存在**，而"存在"是条很低
的线。真正会发生的失败在高一层：`relu` 那一行可以点名**前向**的 parity 测试
（`kernel_parity/relu_scalar_fp32`），而那条测试是真的、在 census 里、与导数毫无关系。这与
R9c 从另一侧拒绝的是同一种谎，也正是不需要 R8 的那种廉价状态（"索引指向空"改个名字就能到）。

所以规则是结构性的、不是名义上的：被点名测试所在的**文件**必须 include 共用的有限差分骨架
（`test_package/test/unit/grad_fd.hpp`）。名字可以挑，include 不了就得真写那段比较。它同时把
INV-9 的内容固定在一处——容差 `1e-4` 写在 `grad_fd.hpp` 里，没有 include 它的测试就不可能
悄悄用了一个更松的数。

Usage: ``python3 .github/project/grad_gate.py`` / ``--selftest``.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "src" / "kernel" / "matrix.yml"
TESTS = ROOT / "test_package" / "test"
HARNESS = "grad_fd.hpp"

# The id shape `census_gate.collect_tests` produces, and the reason this gate re-implements the
# lookup instead of importing it: `census_gate` is a sibling script, not a module on any path, and
# an import would make one gate's behaviour depend on the other's `sys.path` when `ci.sh` runs
# them in sequence.
#
# 与 `census_gate.collect_tests` 相同的 id 形状。这里重新实现而不是 import：`census_gate` 是同级
# 脚本、不在任何搜索路径上，import 会让一个门禁的行为取决于另一个门禁在 `ci.sh` 里跑过之后留下
# 的 `sys.path`。
TEST_RE = re.compile(r"\bTEST(?:_F|_P)?\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")


def load_matrix(path):
    try:
        import yaml
    except ImportError:
        raise SystemExit("grad: PyYAML is required (`pip install pyyaml`)")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def test_files(root):
    """Map `Suite/Name` -> path for every test defined under `test_package/test/`."""
    found = {}
    tests_root = Path(root) / "test_package" / "test"
    if not tests_root.is_dir():
        return found
    for path in sorted(tests_root.rglob("*.cpp")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for suite, name in TEST_RE.findall(text):
            found[f"{suite}/{name}"] = path
    return found


def audit(matrix_path=MATRIX, root=ROOT):
    """G1 over every row that claims `grad: done`. Returns a problem list."""
    problems = []
    data = load_matrix(matrix_path)
    files = test_files(root)
    for section in ("kernels", "composed"):
        for name, entry in sorted((data.get(section) or {}).items()):
            if not isinstance(entry, dict) or entry.get("grad") != "done":
                continue
            kind = "kernel" if section == "kernels" else "composed"
            for test in entry.get("grad_tests") or []:
                path = files.get(str(test))
                if path is None:
                    # R9b owns the "does not exist" case; say so instead of repeating it, so a
                    # reader is not sent to two gates for one defect.
                    problems.append(
                        f"G1 {kind} '{name}' names grad test '{test}', which is not defined by any "
                        f"TEST/TEST_F/TEST_P under test_package/test/ -- G1 needs the file to read "
                        f"its includes, and an id it cannot resolve is an id it cannot judge"
                    )
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                if f'"{HARNESS}"' not in text and f"<{HARNESS}>" not in text:
                    problems.append(
                        f"G1 {kind} '{name}' names grad test '{test}' from "
                        f"{path.relative_to(Path(root)).as_posix()}, which does not include "
                        f"{HARNESS} -- a gradient claim has to be proven against a finite "
                        f"difference of the forward body, and naming a forward parity test would "
                        f"otherwise satisfy every other rule"
                    )
    return problems


def selftest():
    """Two fixtures: the forward-parity test is refused, the finite-difference one passes.

    The fixtures write their own tree, so the rule is exercised without depending on which rows
    happen to claim `done` today. The negative fixture is the exact state this gate exists for.
    """
    import tempfile

    cases = [
        (
            "G1 a grad row that names the forward parity test is red",
            "kernel_parity/relu_scalar_fp32",
            "does not include grad_fd.hpp",
        ),
        (
            "G1 a grad row that names the finite-difference test is green",
            "GradRelu/MatchesCentralDifference",
            None,
        ),
    ]
    failures = 0
    for name, test_id, expected in cases:
        with tempfile.TemporaryDirectory(prefix="grad-selftest-") as workdir:
            base = Path(workdir)
            (base / "test_package" / "test" / "unit").mkdir(parents=True)
            (base / "src" / "kernel").mkdir(parents=True)
            (base / "src" / "kernel" / "matrix.yml").write_text(
                "schema: 1\n"
                "kernels:\n"
                "  relu:\n"
                "    grad: done\n"
                f"    grad_tests: [{test_id}]\n",
                encoding="utf-8",
            )
            # The forward parity test: real, in the census, and about the value rather than the
            # derivative -- the exact thing R9b accepts and this rule must refuse.
            (base / "test_package" / "test" / "unit" / "kernel_parity.cpp").write_text(
                'TEST(kernel_parity, relu_scalar_fp32) { /* compares values */ }\n', encoding="utf-8"
            )
            (base / "test_package" / "test" / "unit" / "grad_relu.cpp").write_text(
                '#include "grad_fd.hpp"\nTEST(GradRelu, MatchesCentralDifference) {}\n',
                encoding="utf-8",
            )
            problems = audit(base / "src" / "kernel" / "matrix.yml", base)
            joined = "\n".join(problems)
            ok = not problems if expected is None else expected in joined
            print(f"[grad:selftest] {'PASS' if ok else 'FAIL'} {name}")
            if not ok:
                failures += 1
                print(f"[grad:selftest]   expected: {expected!r}\n[grad:selftest]   got: {problems}")
    if failures:
        print(f"[grad:selftest] {failures} case(s) FAILED", file=sys.stderr)
        return 1
    print(f"[grad:selftest] {len(cases)} case(s) behave as specified")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", default=str(MATRIX), help="matrix.yml to read")
    parser.add_argument("--selftest", action="store_true", help="prove the rule can fail")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    problems = audit(args.matrix, ROOT)
    for problem in problems:
        print(f"[grad] {problem}")
    print(f"[grad] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s))")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
