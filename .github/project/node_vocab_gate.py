#!/usr/bin/env python3
"""The set of operator names a graph can dispatch exists **once**, and `matrix.yml` is not a second copy.

Why this gate exists. On 2026-12-08 `resize` was a composed row with everything except a node: a
runtime body (`infr_resize_f32`, fp32 and int8), a blob op code (`resize = 10`), an ONNX translation
(`Resize`, restricted to nearest/asymmetric/floor), a `kat` fixture, and a `dtype_quant` declaring
both pairs. What it did not have was a dispatch branch, and **no gate could have noticed** -- not
when it was missing, and not on the day someone wrote `node: true` without writing the branch. The
two facts lived in two files with nothing comparing them.

Eight properties, all mechanical:

  N1 every name `graph_exec.cpp` dispatches **by name** is a row of `matrix.yml`
  N2 every composed row carrying `node: true` is dispatched **by name** (or by the builtin table)
  N3 every dispatched name is in the executor's own row table (`kOps`), because `infr_graph_init`
     looks a node's name up there and refuses what it does not know -- a branch for an unknown name
     is dead code that reads like a feature
  N6 every `kOps` row has an entry in `kBuiltinHandlers[]`, so built-in operators cannot fall
     back to a hand-written branch (the complete migration is checked mechanically)
  N7 `handler_modes` in `vocab.yml` names every `kOps` row exactly once, so the single readable
     capability matrix cannot silently miss or invent a runtime handler

N2 needs the "by name" qualifier, and that qualifier is the whole subtlety: a **kernel row needs no
branch at all**. The executor ends in `find_body(node.op, dtype, quant)`, so any name with a
registered kernel body is dispatchable, which is why `relu`, `scale` and `copy` are legal nodes
without a `same_name` anywhere. A **composed** row has no body by definition (`conv2d` is `fc` plus
`add`, not a kernel), so `node: true` on a composed row can only be true if a branch exists. Getting
this wrong in either direction produces a gate nobody believes: too strict and it would demand a
branch for `relu`, too loose and it would pass `resize` today.

本门禁为什么存在。2026-12-08 那天，`resize` 是一行"除了节点之外什么都有"的组合算子：运行期实现
（`infr_resize_f32`，fp32 与 int8）、blob 操作码（`resize = 10`）、ONNX 翻译（`Resize`，限定
nearest/asymmetric/floor）、一个 `kat` 夹具、以及声明了两种配对的 `dtype_quant`。它没有的是派发
分支，而**没有任何门能发现**这件事——既发现不了它当时缺着，也发现不了某天有人写了 `node: true`
却没写分支。两个事实住在两个文件里，中间没有东西做比较。

三条性质，都是机械可查的：N1 `graph_exec.cpp` **按名字**派发的每一个名字都是 `matrix.yml` 的一
行；N2 每一行带 `node: true` 的组合算子都**按名字**派发；N3 每个派发名都在执行器自己的行表
（`kOps`）里，因为 `infr_graph_init` 会拿节点名去那里查、查不到就拒绝——给一个表里没有的名字写
分支，是读起来像功能的一段死代码。

N2 需要"按名字"这个限定，而这个限定正是全部微妙之处：**内核行根本不需要分支**。执行器末尾是
`find_body(node.op, dtype, quant)`，所以任何注册了内核实现的名字都能派发——这正是 `relu`、
`scale`、`copy` 没有任何 `same_name` 也是合法节点的原因。而**组合**行按定义没有实现体
（`conv2d` 是 `fc` 加 `add`，不是一个内核），所以组合行上的 `node: true` 只有当分支存在时才
可能为真。这个理解错在任何一个方向，都会做出一条没人信的门：太严会给 `relu` 要分支，太松会让
今天的 `resize` 通过。

Usage:
    python3 .github/project/node_vocab_gate.py            # check
    python3 .github/project/node_vocab_gate.py --selftest # prove each rule can fail
"""

import argparse
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MATRIX = pathlib.Path("src/kernel/matrix.yml")
EXECUTOR = pathlib.Path("src/runtime/graph_exec.cpp")
ROW_TABLE = pathlib.Path("src/runtime/graph_internal.hpp")
MANIFEST = pathlib.Path("src/spec/vocab.yml")
IMPORTERS = (
    (pathlib.Path("api/infinfer_import/onnx_subset.py"), "NODE_OPS"),
    (pathlib.Path("api/infinfer_import/tflite_subset.py"), "BUILTINS"),
)

# The one spelling of "this branch dispatches this name". Counted as well as matched: a gate whose
# pattern silently stops matching reports an empty dispatch table and passes everything, which is
# the failure mode this file is written to avoid.
#
# "这个分支派发这个名字"的唯一拼法。既匹配也**计数**：一个模式悄悄匹配不到东西的门会报出一张空的
# 派发表并让一切通过——正是本文件要避免的那种失效方式。
DISPATCH = re.compile(r'same_name\(node\.op, "([a-z0-9_]+)"\)')
DISPATCH_HEAD = "same_name(node.op"
BUILTIN_BLOCK = "kBuiltinHandlers[]"
BUILTIN_ENTRY = re.compile(r'\{"([a-z0-9_]+)",\s*builtin_')
# Every call to the comparison, whatever it compares. `heads` catches a renamed variable (the head
# stops matching while the call is still there); `matches` catches a changed argument shape.
#
# 每一次比较调用，不管比的是什么。`heads` 抓的是"变量改了名（调用还在，头部匹配不上了）"，
# `matches` 抓的是"实参形状变了"。
SAME_NAME = "same_name("


def dispatch_names(text: str) -> tuple:
    """The explicitly dispatched names, and how many heads were read.

    The count is of **matches**, not of unique names: one name appears once in the validation pass
    and once in the run pass, so comparing a unique-name count against a head count would report a
    false N0 on a healthy file. What the count does catch is a head whose argument this pattern no
    longer parses -- exactly the drift N0 exists for.

    显式派发的名字，以及读到的头部数量。计的是**匹配次数**而不是去重后的名字数：同一个名字在校验段
    出现一次、在运行段出现一次，拿去重后的名字数去比头部数量会在一个健康的文件上报假 N0。这个计数
    真正能抓到的是"某个头部的实参本模式已经解析不了"——正是 N0 存在的理由。"""
    matches = DISPATCH.findall(text)
    return set(matches), len(matches), text.count(DISPATCH_HEAD), text.count(SAME_NAME)


def builtin_dispatch_names(text: str) -> set:
    """Names in the executor's builtin handler table, bounded to its initializer."""
    start = text.find(BUILTIN_BLOCK)
    if start < 0:
        return set()
    brace = text.find("{", start)
    end = text.find("\n};", brace) if brace >= 0 else -1
    if brace < 0 or end < 0:
        return set()
    return set(BUILTIN_ENTRY.findall(text[brace:end]))


def row_table_names(text: str) -> set:
    """The names in `kOps`, the executor's own row table.

    Bounded to the initialiser rather than scanning the whole header: `op_row` appears in the struct
    definition too, and a scan of the file would pick up field names as operators.

    截取到 `kOps` 的初始化列表，而不是扫整个头文件：`op_row` 也出现在结构体定义里，扫全文件会把字段
    名当成算子名。"""
    start = text.find("kOps[]")
    if start < 0:
        raise SystemExit("node_vocab_gate: graph_internal.hpp has no `kOps[]` table")
    # The initialiser ends at the first `};` after the opening brace of the array.
    brace = text.find("{", start)
    end = text.find("\n};", brace)
    if brace < 0 or end < 0:
        raise SystemExit("node_vocab_gate: the `kOps[]` initialiser has no closing `};`")
    return set(re.findall(r'\{"([a-z0-9_]+)"', text[brace:end]))


def load_matrix(path: pathlib.Path) -> tuple:
    """`(kernel names, composed names, composed names carrying node: true)`.

    `（内核名，组合名，带 node: true 的组合名）`。"""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    kernels = set((data.get("kernels") or {}).keys())
    composed = data.get("composed") or {}
    nodes = {name for name, entry in composed.items() if isinstance(entry, dict) and entry.get("node")}
    return kernels, set(composed.keys()), nodes


def load_descriptors(path: pathlib.Path) -> dict:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("op_descriptors") or {}


def importer_targets(path: pathlib.Path, variable: str) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == variable for target in node.targets):
            value = ast.literal_eval(node.value)
            return {str(item) for item in value.values()}
    raise SystemExit(f"node_vocab_gate: {path} has no literal {variable} table")


def check(source_root: pathlib.Path = ROOT) -> list:
    problems = []
    kernels, composed, nodes = load_matrix(source_root / MATRIX)
    rows = kernels | composed

    executor_text = (source_root / EXECUTOR).read_text(encoding="utf-8")
    dispatched, matched, heads, calls = dispatch_names(executor_text)
    builtins = builtin_dispatch_names(executor_text)
    dispatched |= builtins
    if heads != matched or calls != heads:
        # Not a drift between two files: the gate can no longer read one of them. Reported as a
        # problem rather than a crash, because a crash in CI reads like an infrastructure fault.
        #
        # 这不是两个文件之间的漂移：门已经读不懂其中一个了。报成问题而不是崩溃，因为 CI 里的崩溃读
        # 起来像基础设施故障。
        problems.append(
            f"N0 the executor has {calls} `same_name(` call(s), {heads} `{DISPATCH_HEAD}` head(s) "
            f"and this gate parsed {matched} name(s): the dispatch spelling changed and N1-N3 are "
            "no longer looking at it")

    table = row_table_names((source_root / ROW_TABLE).read_text(encoding="utf-8"))

    for name in sorted(dispatched - rows):
        problems.append(f"N1 '{name}' is dispatched by name but is not a row of matrix.yml")
    for name in sorted(nodes - dispatched):
        problems.append(
            f"N2 composed '{name}' carries node: true but the executor has no branch for it -- a "
            "composed row has no kernel body, so nothing can dispatch it")
    for name in sorted(dispatched - table):
        problems.append(
            f"N3 '{name}' is dispatched by name but is not in `kOps`, so `infr_graph_init` refuses "
            "the node before the branch can ever run")
    for name in sorted(table - builtins):
        problems.append(
            f"N6 '{name}' is in `kOps` but has no entry in `kBuiltinHandlers[]` -- every built-in "
            "operator must dispatch through the handler table")

    descriptors = load_descriptors(source_root / MANIFEST)
    for name, descriptor in sorted(descriptors.items()):
        if not isinstance(descriptor, dict):
            continue
        lowering = str(descriptor.get("lowering") or "")
        handler = str(descriptor.get("handler") or "")
        if (lowering == "direct" or lowering.startswith("alias:")) and handler not in table:
            problems.append(
                f"N4 op descriptor '{name}' lowers to handler '{handler}', which has no row in "
                "the executor's `kOps` table")

    manifest = __import__("yaml").safe_load((source_root / MANIFEST).read_text(encoding="utf-8")) or {}
    declared = {item.get("name") for item in manifest.get("ops") or [] if isinstance(item, dict)}
    for path, variable in IMPORTERS:
        targets = importer_targets(source_root / path, variable)
        for ghost in sorted(targets - declared):
            problems.append(
                f"N5 {path}:{variable} targets '{ghost}', which is not a manifest-declared op")

    handler_modes = manifest.get("handler_modes")
    if not isinstance(handler_modes, list) or not handler_modes:
        problems.append("N7 handler_modes must be a non-empty list in vocab.yml")
    else:
        mode_names = set()
        for index, row in enumerate(handler_modes):
            if not isinstance(row, dict):
                problems.append(f"N7 handler_modes[{index}] must be a mapping")
                continue
            name = row.get("name")
            if not isinstance(name, str) or not name:
                problems.append(f"N7 handler_modes[{index}] has no valid name")
                continue
            if name in mode_names:
                problems.append(f"N7 handler_modes duplicates '{name}'")
            mode_names.add(name)
        for name in sorted(table - mode_names):
            problems.append(f"N7 handler '{name}' in kOps has no row in handler_modes")
        for name in sorted(mode_names - table):
            problems.append(f"N7 handler_modes row '{name}' has no kOps entry")
    return problems


def selftest() -> int:
    """Seven mutations, each of which must be reported.

    七处改动，每一处都必须被报出来。"""
    import shutil
    import tempfile

    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        root = pathlib.Path(scratch)
        for rel in (MATRIX, EXECUTOR, ROW_TABLE, MANIFEST,
                    pathlib.Path("api/infinfer_import/onnx_subset.py"),
                    pathlib.Path("api/infinfer_import/tflite_subset.py")):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)

        if check(root):
            failures.append("the clean copy was refused")
        else:
            print("[node-vocab:selftest] ok clean tree is green")

        # 1: a composed row claims a node it does not have.
        matrix_file = root / MATRIX
        good_matrix = matrix_file.read_text(encoding="utf-8")
        matrix_file.write_text(
            good_matrix.replace("  nms:\n", "  nms:\n    node: true\n", 1), encoding="utf-8")
        if not any("N2 composed 'nms'" in p for p in check(root)):
            failures.append("a composed row claiming a node it does not have was accepted")
        matrix_file.write_text(good_matrix, encoding="utf-8")

        # 2: a builtin handler entry is renamed: the old name loses its dispatch, the new name is
        # invented, and the kOps row without a handler is reported by N6.
        executor_file = root / EXECUTOR
        good_executor = executor_file.read_text(encoding="utf-8")
        executor_file.write_text(
            good_executor.replace('{"mean", builtin_validate_mean, builtin_execute_mean, 0U},',
                                  '{"nope", builtin_validate_mean, builtin_execute_mean, 0U},', 1),
            encoding="utf-8")
        reported = check(root)
        if not any("N2 composed 'mean'" in p for p in reported):
            failures.append("a deleted handler entry was accepted")
        if not any("N1 'nope'" in p for p in reported):
            failures.append("an invented dispatch name was accepted")
        if not any("N6 'mean'" in p for p in reported):
            failures.append("a missing builtin handler entry was accepted")
        executor_file.write_text(good_executor, encoding="utf-8")

        # 2b: a builtin handler entry disappears; the composed row must be reported as undispatched.
        executor_file.write_text(
            good_executor.replace('{"shape", builtin_shape_validate, builtin_shape_execute, 0U},', '', 1),
            encoding="utf-8")
        reported = check(root)
        if not any("N2 composed 'shape'" in p for p in reported):
            failures.append("a deleted builtin handler entry was accepted")
        if not any("N6 'shape'" in p for p in reported):
            failures.append("a kOps row without a builtin handler entry was accepted")
        executor_file.write_text(good_executor, encoding="utf-8")

        # 3: the row exists and is dispatched, but the row table never heard of it.
        # 3: the row exists and is dispatched, but the row table never heard of it.
        table_file = root / ROW_TABLE
        good_table = table_file.read_text(encoding="utf-8")
        table_file.write_text(good_table.replace('{"rope", nullptr', '{"ropex", nullptr', 1),
                              encoding="utf-8")
        if not any("N3 'rope'" in p for p in check(root)):
            failures.append("a dispatched name missing from `kOps` was accepted")
        table_file.write_text(good_table, encoding="utf-8")

        # 4: a `same_name(` call that the dispatch parser cannot read is still caught.
        executor_file.write_text(
            good_executor.replace(
                'const builtin_handler_entry* find_builtin_handler(const char* op) {',
                'const builtin_handler_entry* find_builtin_handler(const char* op) {\n'
                '    (void)same_name(op, "drift");', 1),
            encoding="utf-8")
        if not any("N0 the executor has" in p for p in check(root)):
            failures.append("a changed dispatch spelling went unnoticed")
        executor_file.write_text(good_executor, encoding="utf-8")

        manifest_file = root / MANIFEST
        good_manifest = manifest_file.read_text(encoding="utf-8")
        manifest_file.write_text(
            good_manifest.replace("  - {name: relu, modes: [eval, grad, step]}\n", "", 1),
            encoding="utf-8")
        if not any("N7 handler 'relu'" in p for p in check(root)):
            failures.append("a kOps handler missing from handler_modes was accepted")
        manifest_file.write_text(
            good_manifest.replace(
                "  - {name: relu, modes: [eval, grad, step]}",
                "  - {name: relu, modes: [eval, grad, step]}\n  - {name: ghost, modes: [eval]}", 1),
            encoding="utf-8")
        if not any("N7 handler_modes row 'ghost'" in p for p in check(root)):
            failures.append("a handler_modes row absent from kOps was accepted")
        manifest_file.write_text(good_manifest, encoding="utf-8")
        manifest_file.write_text(
            good_manifest.replace("conv2d: {handler: conv2d", "conv2d: {handler: conv2dx", 1),
            encoding="utf-8")
        if not any("N4 op descriptor 'conv2d'" in p for p in check(root)):
            failures.append("an op descriptor naming an absent runtime handler was accepted")
        manifest_file.write_text(good_manifest, encoding="utf-8")

        onnx_file = root / "api/infinfer_import/onnx_subset.py"
        good_onnx = onnx_file.read_text(encoding="utf-8")
        onnx_file.write_text(
            good_onnx.replace('"Conv": "conv2d"', '"Conv": "ghost"', 1), encoding="utf-8")
        if not any("N5 api/infinfer_import/onnx_subset.py:NODE_OPS targets 'ghost'" in p for p in check(root)):
            failures.append("an importer target absent from the manifest was accepted")
        onnx_file.write_text(good_onnx, encoding="utf-8")

    for line in failures:
        print(f"[node-vocab:selftest] FAIL {line}")
    if failures:
        return 1
    print("[node-vocab:selftest] OK (an unwired node, a deleted branch or builtin entry, an invented "
          "name, a missing row, a missing/invented handler_modes row and a changed spelling are each reported)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        return selftest()
    problems = check()
    for line in problems:
        print(f"[node-vocab] FAIL {line}")
    if problems:
        print(f"[node-vocab] {len(problems)} problem(s): the dispatchable vocabulary is spelled more "
              "than once, or one copy has drifted from the other")
        return 1
    kernels, composed, nodes = load_matrix(ROOT / MATRIX)
    executor_text = (ROOT / EXECUTOR).read_text(encoding="utf-8")
    dispatched, _, _, _ = dispatch_names(executor_text)
    builtins = builtin_dispatch_names(executor_text)
    print(f"[node-vocab] OK (7 check(s): {len(kernels)} kernel row(s) dispatch through their bodies, "
          f"{len(nodes)} of {len(composed)} composed row(s) are dispatched by name, "
          f"{len(dispatched | builtins)} name(s) in the dispatch table "
          f"({len(builtins)} builtin handler(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
