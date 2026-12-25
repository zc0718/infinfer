#!/usr/bin/env python3
"""The blob format's operator vocabulary exists **once**, and the readers' dispatch agrees with it.

ADR-010's target is the defect class "a second spelling": the same fact written twice, where the two
copies are right on their own and disagree only when something new arrives. The blob format had
three spellings of one table -- `blobfmt.OP` (Python, the writer), the C reader's
`#define KAT_BLOB_OP_*` and the C++ reader's `constexpr kOp*` -- and they had already drifted: the C
reader never learned `quantize = 30` (it has 31 entries where the other two have 32), so a blob
carrying that node dies at parse time in one reader and runs in the other, and nothing said so.

Two properties, both mechanical:

  V1 the three tables name the same ops with the same codes
  V2 each reader's dispatch has an arm for every op it claims, and every arm names a declared op

V2 is what "parse-time whitelist and dispatch come from one definition" means in practice: the sets
must be equal, and a reader that cannot run an op has to say so **by name** (`ABSENT`) rather than
by falling off the end of an `if` chain. `ABSENT` entries carry the reason, so removing one is a
decision rather than a deletion.

Nothing here generates code. Generating the readers' tables from `blobfmt.OP` would be the stronger
form of the same rule, and it is what the plan asks for; this gate is the half that can be proven
today, and it is strictly stronger than a generator in one respect -- a generated table can be stale
against the arms, and a comparison cannot.

ADR-010 针对的缺陷类是"第二种拼法"：同一件事写两遍，两份各自都对，只有来了新东西才分歧。blob 格式
就有一张表的三份拼法——`blobfmt.OP`（Python，写出器）、C 读取器的 `#define KAT_BLOB_OP_*`、C++
读取器的 `constexpr kOp*`——而且**已经漂了**：C 读取器从没学到 `quantize = 30`（它 31 条，另两份
32 条），于是带那个节点的 blob 在一个读取器解析期就死、在另一个里能跑，而且没有任何东西说过这件事。

两条性质，都是机械可查的：V1 三张表同名同码；V2 每个读取器的分派对它声称支持的每个算子都有分支，
且每个分支都点到一个声明过的算子。V2 就是"解析期白名单与分派同源"在实践里的意思：两个集合必须相等，
而跑不了某个算子的读取器必须**按名字**说（`ABSENT`），而不是从 if 链末尾掉出去。

这里不生成代码。从 `blobfmt.OP` 生成读取器的表是同一条规则的更强形式，也是计划要求的；本门禁是今天
能被证明的那一半，而且在一个方面比生成器更强——生成的表可能相对分支是旧的，比较不可能。

Usage:
    python3 .github/project/blob_vocab_gate.py            # check
    python3 .github/project/blob_vocab_gate.py --selftest # prove each rule can fail
"""

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
# The writer now lives with the library; `qa/prep/blobfmt.py` is a re-export shim kept so the dozens
# of QA scripts that say `import blobfmt` keep working. The gate reads the **real** module: reading
# the shim found no `OP` table at all, which is how this gate sat red without anyone noticing.
#
# 写出器现在随库走；`qa/prep/blobfmt.py` 是给几十个 `import blobfmt` 的 QA 脚本保留的再导出
# shim。门禁读**真模块**：读 shim 会找不到 `OP` 表——这个门禁就是这样红了却没人发现。
WRITER = ROOT / "api" / "infinfer_import" / "blobfmt.py"
PY_VOCAB = ROOT / "api" / "infinfer_import" / "vocab_py_generated.py"
MANIFEST = ROOT / "src" / "spec" / "vocab.yml"
C_READER = ROOT / ".github" / "project" / "qa" / "kat" / "blob_graph.c"
CPP_READER = ROOT / "test_package" / "test" / "unit" / "blob_graph.hpp"
C_CODES = ROOT / ".github" / "project" / "qa" / "kat" / "vocab_generated_kat.h"
CPP_CODES = ROOT / "test_package" / "test" / "unit" / "vocab_generated_test.hpp"


def manifest_table(path: pathlib.Path) -> dict:
    """The format vocabulary in the hand-written L0 manifest."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {item["name"].upper(): int(item["code"]) for item in data.get("ops", [])}

# An op a reader deliberately does not run, with the reason. Deleting an entry is a decision; adding
# one without a reason is how a missing arm becomes invisible again.
#
# 读取器刻意不跑的算子，带理由。删掉一条是一个决定；不带理由地加一条，正是"缺的分支又变得看不见"
# 的方式。
ABSENT = {
    "c": {
        "QUANTIZE": "writes an int8 **runtime** slot, and this executor's arena is planned in floats",
        "MATMUL": "this reader has no rank-2 slot form to bind `a` and `b` to, and the `fc` row it "
                  "would compose is already reachable through the `fc` node; a blob carrying it is "
                  "refused by name instead of being mis-run",
        "LEAKY_RELU": "the target executor reaches `leaky_relu` through the composed graph path this "
                      "reader does not run; a blob carrying it is refused by name instead of being "
                      "mis-run",
        "LUT": "a lookup table is a node the composed graph path runs, and this reader binds only "
               "the fused node kinds its chains ask for; a blob carrying it is refused by name "
               "instead of being mis-run",
        "SPLIT": "a two-output node: none of this reader's chains splits, and its node loop carries "
                 "one output; a blob carrying one is refused by name instead of being mis-run",
        "STATEFUL_SCAN": "the committed fixture runs the product decoder and graph executor "
                         "(`structure_scan_route.cpp`); this reader has no recurrence arm and "
                         "refuses a blob carrying it by name instead of being mis-run",
        "SPARSE_CONDITIONAL": "same: the committed fixture runs the product decoder and graph "
                               "executor (`structure_scan_route.cpp`), not this test-side "
                               "interpreter",
        "GATHER": "the committed fixture (`structure_sample_shape.cpp`) runs the product decoder "
                  "and graph executor; this reader has no data-dependent index arm and refuses "
                  "a blob carrying it by name instead of being mis-run",
    },
    "cpp": {
        "DIV": "no committed host fixture drives a `div` node through this reader; the C reader "
               "has the arm",
        "MAXIMUM": "same: `maximum` reaches the target through the C reader and has no host arm",
        "MINIMUM": "same: `minimum` reaches the target through the C reader and has no host arm",
        "LEAKY_RELU": "host fixtures for this op run the graph executor (the product path P1-5 "
                      "makes reachable), not this test-side interpreter",
        "LUT": "same: the committed fixture for this op runs the product decoder and executor "
               "(the path a customer has), not this test-side interpreter",
        "DEQUANTIZE_I4": "same: this interpreter plans its arena in floats and has no four-bit "
                         "slot form; the committed fixture runs the product executor",
        "SPLIT": "same: no committed host fixture splits, and this interpreter's node loop carries "
                 "one output; the unit test drives the product executor instead",
        "STATEFUL_SCAN": "the committed fixture (`structure_scan_route.cpp`) runs the product "
                         "decoder and graph executor, not this test-side interpreter",
        "SPARSE_CONDITIONAL": "same: the committed fixture runs the product decoder and graph "
                               "executor, not this test-side interpreter",
        "GATHER": "the committed fixture (`structure_sample_shape.cpp`) runs the product decoder "
                  "and graph executor, not this test-side interpreter",
    },
}


def snake(camel: str) -> str:
    """`MaxPool2d` -> `MAX_POOL2D`, the one direction both spellings can be normalised to.

    `MaxPool2d` -> `MAX_POOL2D`：两种拼法都能归一到的那一个方向。"""
    out = []
    for index, char in enumerate(camel):
        if char.isupper() and index and not camel[index - 1].isupper():
            out.append("_")
        out.append(char)
    return "".join(out).upper()


def python_table(text: str) -> dict:
    """`OP = {...}` in `blobfmt.py` -- the format's own definition.

    `blobfmt.py` 里的 `OP = {...}`——格式自己的定义。"""
    match = re.search(r"^OP\s*=\s*\{(.*?)^\s*\}", text, re.S | re.M)
    if match is None:
        raise SystemExit("blob_vocab_gate: blobfmt.py has no OP table")
    table = {}
    for name, code in re.findall(r'"([a-z0-9_]+)":\s*(\d+)', match.group(1)):
        table[name.upper()] = int(code)
    return table


def c_table(text: str) -> dict:
    return {name: int(code) for name, code in
            re.findall(r"^#define KAT_BLOB_OP_([A-Z0-9_]+) (\d+)U", text, re.M)}


def cpp_table(text: str) -> dict:
    return {snake(name): int(code) for name, code in
            re.findall(r"constexpr std::uint8_t kOp([A-Za-z0-9]+) = (\d+);", text)}


def c_arms(text: str) -> set:
    """Every shape an arm takes in this reader, because "one arm per op" is not one spelling either.

    Three shapes exist and all three are dispatch: an `if (node->op == ...)` arm, a `case` in the
    binary-op table (`binary_kernel_name`, which the run loop calls once for six ops), and the two
    places that treat `activation` as a node. Missing any of them would report a false absence --
    which is how this rule would have been weakened into a check nobody believes.

    这个读取器里分支的**每一种形状**，因为"每算子一个分支"本身也不是一种拼法。三种形状都是分派：
    `if (node->op == ...)` 分支、二元算子表里的 `case`（`binary_kernel_name`，运行循环对六个算子
    调一次）、以及两处把 `activation` 当节点处理的地方。漏掉任何一种都会报出假缺席——这条规则正是
    这样被削弱成一条没人信的检查的。"""
    names = set(re.findall(r"node->op == KAT_BLOB_OP_([A-Z0-9_]+)", text))
    names |= set(re.findall(r"^\s*case KAT_BLOB_OP_([A-Z0-9_]+):", text, re.M))
    names |= set(re.findall(r"node_op\[[a-z_]+\] == KAT_BLOB_OP_([A-Z0-9_]+)", text))
    return names - {"INPUT", "OUTPUT"}


def cpp_arms(text: str) -> set:
    """Both runners' arms, normalised. `run` compares `node.op`, `run_i8` compares `node->op`.

    两个运行器的分支，归一化后合并：`run` 比的是 `node.op`，`run_i8` 比的是 `node->op`。"""
    names = re.findall(r"node\.op == kOp([A-Za-z0-9]+)", text)
    names += re.findall(r"node->op == kOp([A-Za-z0-9]+)", text)
    return {snake(name) for name in names} - {"INPUT", "OUTPUT"}


def check(source_root: pathlib.Path = ROOT) -> list:
    problems = []
    py_vocab = source_root / "api" / "infinfer_import" / "vocab_py_generated.py"
    manifest = source_root / "src" / "spec" / "vocab.yml"
    c_reader = source_root / ".github" / "project" / "qa" / "kat" / "blob_graph.c"
    cpp_reader = source_root / "test_package" / "test" / "unit" / "blob_graph.hpp"
    c_codes = source_root / ".github" / "project" / "qa" / "kat" / "vocab_generated_kat.h"
    cpp_codes = source_root / "test_package" / "test" / "unit" / "vocab_generated_test.hpp"

    reference = manifest_table(manifest)
    py_ref = python_table(py_vocab.read_text(encoding="utf-8"))
    c_text = c_reader.read_text(encoding="utf-8")
    cpp_text = cpp_reader.read_text(encoding="utf-8")
    c_codes_text = c_codes.read_text(encoding="utf-8")
    cpp_codes_text = cpp_codes.read_text(encoding="utf-8")
    c_ref = c_table(c_codes_text)
    cpp_ref = cpp_table(cpp_codes_text)

    # V1: same names, same codes, in the manifest and every spelling.
    for label, table in (("Python writer", py_ref), ("C reader", c_ref), ("C++ reader", cpp_ref)):
        for name, code in sorted(reference.items()):
            if name not in table:
                problems.append(f"V1 {label} has no code for '{name}' ({code}); vocab.yml declares it")
            elif table[name] != code:
                problems.append(f"V1 {label} spells '{name}' as {table[name]}, vocab.yml says {code}")
        for name, code in sorted(table.items()):
            if name not in reference:
                problems.append(f"V1 {label} invents '{name}' = {code}, which vocab.yml does not declare")

    # V2: dispatch agrees with the vocabulary, per reader, with the absences named.
    for label, arms, absent in (("C reader", c_arms(c_text), ABSENT["c"]),
                                ("C++ reader", cpp_arms(cpp_text), ABSENT["cpp"])):
        for name in sorted(set(reference) - arms - set(absent) - {"INPUT", "OUTPUT"}):
            problems.append(f"V2 {label} declares '{name}' but has no arm for it and does not list "
                            "it in ABSENT")
        for name in sorted(set(absent) - set(reference)):
            problems.append(f"V2 ABSENT names '{name}', which vocab.yml does not declare")
        for name in sorted(arms - set(reference)):
            problems.append(f"V2 {label} has an arm for '{name}', which is not in vocab.yml")

    # V3: the reader constants are generated, not hand-written. A reader that
    # spells its own numeric op table would drift independently of the manifest
    # even when the current values happen to match.
    if '#include "vocab_generated_kat.h"' not in c_text:
        problems.append("V3 C reader does not include vocab_generated_kat.h")
    if re.search(r"^#define KAT_BLOB_OP_[A-Z0-9_]+ \d+U", c_text, re.M):
        problems.append("V3 C reader hand-writes KAT_BLOB_OP_* numeric constants")
    if '#include "vocab_generated_test.hpp"' not in cpp_text:
        problems.append("V3 C++ reader does not include vocab_generated_test.hpp")
    if re.search(r"^constexpr std::uint8_t kOp[A-Za-z0-9]+ = \d+;", cpp_text, re.M):
        problems.append("V3 C++ reader hand-writes kOp* numeric constants")
    return problems


def selftest() -> int:
    """Three mutations, each of which must be reported.

    三处改动，每一处都必须被报出来。"""
    import tempfile

    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        root = pathlib.Path(scratch)
        for rel in ("api/infinfer_import/vocab_py_generated.py", "src/spec/vocab.yml",
                    ".github/project/qa/kat/blob_graph.c", "test_package/test/unit/blob_graph.hpp",
                    ".github/project/qa/kat/vocab_generated_kat.h",
                    "test_package/test/unit/vocab_generated_test.hpp"):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text((ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")
        if check(root):
            failures.append("the clean copy was refused")

        c_codes = root / ".github/project/qa/kat/vocab_generated_kat.h"
        good_c_codes = c_codes.read_text(encoding="utf-8")
        c_codes.write_text(good_c_codes.replace("#define KAT_BLOB_OP_FC 4U", "#define KAT_BLOB_OP_FC 41U", 1),
                           encoding="utf-8")
        if not any("V1 C reader spells 'FC' as 41" in p for p in check(root)):
            failures.append("a renamed code was accepted")
        c_codes.write_text(good_c_codes, encoding="utf-8")

        cpp_codes = root / "test_package/test/unit/vocab_generated_test.hpp"
        good_cpp_codes = cpp_codes.read_text(encoding="utf-8")
        cpp_codes.write_text(good_cpp_codes.replace("constexpr std::uint8_t kOpMul = 5;", "", 1),
                             encoding="utf-8")
        if not any("V1 C++ reader has no code for 'MUL'" in p for p in check(root)):
            failures.append("a dropped constant was accepted")
        cpp_codes.write_text(good_cpp_codes, encoding="utf-8")

        c_file = root / ".github/project/qa/kat/blob_graph.c"
        good_c = c_file.read_text(encoding="utf-8")
        c_file.write_text(good_c.replace("} else if (node->op == KAT_BLOB_OP_FC) {",
                                         "} else if (node->op == KAT_BLOB_OP_NMS) {", 1),
                          encoding="utf-8")
        if not any("V2 C reader declares 'FC' but has no arm" in p for p in check(root)):
            failures.append("a missing arm was accepted")
        c_file.write_text(good_c, encoding="utf-8")
        c_file.write_text(good_c + "\n#define KAT_BLOB_OP_FC 4U\n", encoding="utf-8")
        if not any("hand-writes KAT_BLOB_OP_*" in p for p in check(root)):
            failures.append("a hand-written C op constant was accepted")
        c_file.write_text(good_c, encoding="utf-8")

        manifest_file = root / "src/spec/vocab.yml"
        good_manifest = manifest_file.read_text(encoding="utf-8")
        manifest_file.write_text(
            good_manifest.replace("\nactivations:\n", "\n  - {name: probe, code: 37}\n\nactivations:\n", 1),
            encoding="utf-8")
        py_file = root / "api/infinfer_import/vocab_py_generated.py"
        good_py = py_file.read_text(encoding="utf-8")
        py_file.write_text(good_py.replace("OP = {\n", "OP = {\n    \"probe\": 37,\n", 1), encoding="utf-8")
        reported = check(root)
        if not (any("V1 C reader has no code for 'PROBE'" in p for p in reported)
                and any("V1 C++ reader has no code for 'PROBE'" in p for p in reported)):
            failures.append("a manifest-only op did not expose both readers as divergent")
        else:
            print("[blob-vocab:selftest] ok a manifest-only op makes both readers diverge visibly")
        manifest_file.write_text(good_manifest, encoding="utf-8")
        py_file.write_text(good_py, encoding="utf-8")

    for line in failures:
        print(f"[blob-vocab:selftest] FAIL {line}")
    if failures:
        return 1
    print("[blob-vocab:selftest] OK (a renamed code, a dropped constant, a missing arm and a "
          "hand-written C table are each reported)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        return selftest()
    problems = check()
    for line in problems:
        print(f"[blob-vocab] FAIL {line}")
    if problems:
        print(f"[blob-vocab] {len(problems)} problem(s): the format's vocabulary is spelled more than "
              "once, or a reader's dispatch disagrees with it")
        return 1
    reference = manifest_table(MANIFEST)
    absent = sum(len(entry) for entry in ABSENT.values())
    print(f"[blob-vocab] OK (2 check(s): {len(reference)} op code(s) in vocab.yml + generated writer table + reader tables, dispatch covers "
          f"them with {absent} named absence(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
