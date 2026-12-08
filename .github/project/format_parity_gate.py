#!/usr/bin/env python3
"""F3 -- the same model through both front ends must produce the same graph.

**Why this gate exists, and why it is not a byte comparison.** The plan claims
`infr_format_parity`. Measured on 2026-12-08 with one `y = x + w` model authored in both formats:
the two blobs agree on the operator sequence, the parameters, every slot's dtype, dims and element
count -- and they are **not** byte-identical, because the ONNX front end declares a node's output
before its operand while the TFLite front end declares tensors in file order. `[x, y, w]` against
`[x, w, y]` renumbers every reference and moves the constant's payload.

So byte identity is false for a **numbering convention**, not for arithmetic. Two ways out: make
both importers emit one canonical slot order (which renumbers every committed fixture, every KAT
golden and every blob-golden test), or state parity as what actually matters -- the two graphs are
the **same graph up to a renaming of slots**. This gate does the second, and its own `--selftest`
proves it can still go red: change one weight and the payload check fires.

The honest cost of the first option is written down here rather than in a plan nobody re-reads:
canonical ordering is a renumbering of 30+ committed fixtures, and the property it would buy (byte
equality) is not one any consumer needs -- the executor reads slots by id, not by position.

F3 存在的理由，以及为什么它不是逐字节比较：计划里写着 `infr_format_parity`。2026-12-08 用一个
`y = x + w` 的双格式模型实测：两个 blob 在算子序列、参数、每个槽的 dtype/dims/元素数上完全一致，
而它们**不**逐字节相同——因为 ONNX 前端先声明节点的输出、TFLite 前端按文件里的张量顺序声明。
`[x, y, w]` 对 `[x, w, y]` 会让每一处引用重新编号，并把常量的载荷挪位。

所以逐字节相同是因为**编号约定**而不成立，不是因为算术。两条出路：让两个导入器产出同一种规范
槽序（那会重编所有已提交夹具、KAT golden 与 blob-golden 测试），或者把 parity 写成真正要紧
的那件事——两张图在**槽重命名之下是同构的**。本门禁做后者，并用自己的 `--selftest` 证明它仍会
变红：改一个权重，载荷检查就会响。

第一条路要付的账写在这里，而不是写在没人再读的计划里：规范槽序等于重编 30 多个已提交夹具，而它
能买到的性质（逐字节相等）没有任何消费者需要——执行器按 id 读槽，不按位置。

Usage: ``python3 .github/project/format_parity_gate.py`` / ``--selftest``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / ".github/project" / "qa" / "prep"
sys.path.insert(0, str(PREP))

WEIGHTS = np.array([0.5, -1.0, 0.25, 1.5], dtype=np.float32)


def onnx_blob(weights):
    """`y = x + w` as an ONNX model, translated to a blob."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    import onnx_subset

    node = helper.make_node("Add", ["x", "w"], ["y"])
    graph = helper.make_graph(
        [node],
        "add",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1, 1])],
        [numpy_helper.from_array(weights.reshape(1, 4, 1, 1), "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    return onnx_subset.translate(model)


def tflite_blob(weights):
    """The same graph as a TFLite model, translated to a blob.

    The tensor is NHWC here and NCHW above on purpose: that is what each format actually stores, so a
    parity check whose fixture pretended otherwise would be checking the fixture.
    """
    import tflite_subset

    schema = tflite_subset._schema()
    model = schema.ModelT()
    model.version = 3
    subgraph = schema.SubGraphT()
    subgraph.tensors = []
    model.buffers = [schema.BufferT()]
    for name, payload in (("x", None), ("w", weights.reshape(1, 1, 1, 4).tobytes()), ("y", None)):
        tensor = schema.TensorT()
        tensor.name = name
        tensor.shape = [1, 1, 1, 4]
        tensor.type = schema.TensorType.FLOAT32
        tensor.buffer = 0
        if payload is not None:
            # The payload belongs to the **model's** buffer table; a `BufferT` that only hangs off
            # the tensor is a fixture that imports as a slot with no constant in it, and the parity
            # check would then be comparing two absent weights.
            #
            # 载荷属于**模型**的 buffer 表；只挂在张量上的 `BufferT` 是一个「导入后槽里没有常量」
            # 的夹具，那样比较的就是两份不存在的权重。
            tensor.buffer = len(model.buffers)
            baked = schema.BufferT()
            baked.data = payload
            model.buffers.append(baked)
        subgraph.tensors.append(tensor)
    subgraph.inputs = [0]
    subgraph.outputs = [2]
    op = schema.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1]
    op.outputs = [2]
    options = schema.AddOptionsT()
    options.fusedActivationFunction = schema.ActivationFunctionType.NONE
    op.builtinOptions = options
    op.builtinOptionsType = schema.BuiltinOptions.AddOptions
    subgraph.operators = [op]
    model.subgraphs = [subgraph]
    model.operatorCodes = [schema.OperatorCodeT()]
    model.operatorCodes[0].builtinCode = schema.BuiltinOperator.ADD
    return tflite_subset.translate(model)


def parse(blob):
    """`(ops, params, slots)` in file order."""
    import blobfmt

    ops = []
    params = []
    for op, _act, _inputs, _outputs, entry_params in blobfmt.nodes(blob):
        ops.append(op)
        params.append(tuple(entry_params))
    slots = blobfmt.walk_slots(blob)[3]
    return ops, params, slots


def mapping_of(left, right, problems):
    """A bijection between the two slot namings, derived from the node lists.

    Derived rather than assumed: a hard-coded map would keep passing after the front ends changed
    what slot 0 means. A conflict -- one id on the left met two on the right -- is a failure, not
    something to overwrite.
    """
    import blobfmt

    name_of = {}
    pair = {}
    for blob, side in ((left, "left"), (right, "right")):
        slots = blobfmt.walk_slots(blob)[3]
        name_of[side] = {index: entry["name"] for index, entry in enumerate(slots)}

    for left_blob, right_blob in ((left, right),):
        for left_node, right_node in zip(blobfmt.nodes(left_blob), blobfmt.nodes(right_blob)):
            for side_index in (2, 3):  # inputs, outputs
                for left_id, right_id in zip(left_node[side_index], right_node[side_index]):
                    if left_id in pair and pair[left_id] != right_id:
                        problems.append(
                            f"slot {left_id} ({name_of['left'].get(left_id)}) maps to both "
                            f"{pair[left_id]} and {right_id} on the right"
                        )
                        return {}
                    pair[left_id] = right_id
    return pair


def onnx_leaky_blob(alpha=0.1):
    """`y = leaky_relu(x)`, as the ONNX front end lowers it."""
    from onnx import TensorProto, helper

    import onnx_subset

    node = helper.make_node("LeakyRelu", ["x"], ["y"], alpha=alpha)
    graph = helper.make_graph(
        [node],
        "leaky",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1, 1])],
        [],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    return onnx_subset.translate(model)


def tflite_leaky_blob(alpha=0.1):
    """The same model as TFLite states it, which is the case that did not exist until the TFLite
    front end learned the lowering. A model this gate could only build on one side would be a gate
    about the fixture rather than about the front ends.

    同一个模型按 TFLite 的写法——也就是 TFLite 前端学会这个降级之前并不存在的那个用例。只能在一侧
    造出来的模型，是一条关于夹具而不是关于前端的门禁。"""
    import tflite_subset

    schema = tflite_subset._schema()
    model = schema.ModelT()
    model.version = 3
    subgraph = schema.SubGraphT()
    subgraph.tensors = []
    model.buffers = [schema.BufferT()]
    for name in ("x", "y"):
        tensor = schema.TensorT()
        tensor.name = name
        tensor.shape = [1, 1, 1, 4]
        tensor.type = schema.TensorType.FLOAT32
        tensor.buffer = 0
        subgraph.tensors.append(tensor)
    subgraph.inputs = [0]
    subgraph.outputs = [1]
    op = schema.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]
    op.outputs = [1]
    options = schema.LeakyReluOptionsT()
    options.alpha = alpha
    op.builtinOptions = options
    op.builtinOptionsType = schema.BuiltinOptions.LeakyReluOptions
    subgraph.operators = [op]
    model.subgraphs = [subgraph]
    model.operatorCodes = [schema.OperatorCodeT()]
    model.operatorCodes[0].builtinCode = schema.BuiltinOperator.LEAKY_RELU
    return tflite_subset.translate(model)


# Every model this gate puts through both front ends. Adding one is a line here, and the count in the
# pass line is derived from it so the message cannot claim more coverage than the loop has.
#
# 本门禁送进两个前端的每个模型。加一个就是这里一行，而通过行里的数量由它推导——消息不能声称比循环
# 实际覆盖得更多。
PAIRS = (
    ("add", onnx_blob, tflite_blob),
    ("leaky_relu", onnx_leaky_blob, tflite_leaky_blob),
)


def audit_pair(left, right):
    """Parity problems between two blobs of the same model."""
    import blobfmt

    problems = []

    left_ops, left_params, left_slots = parse(left)
    right_ops, right_params, right_slots = parse(right)

    if left_ops != right_ops:
        problems.append(f"operator sequence differs: {left_ops} against {right_ops}")
    if left_params != right_params:
        problems.append(f"node parameters differ: {left_params} against {right_params}")
    if len(left_slots) != len(right_slots):
        problems.append(f"slot count differs: {len(left_slots)} against {len(right_slots)}")

    pair = mapping_of(left, right, problems)
    left_constants = blobfmt.parse_constants(left)
    right_constants = blobfmt.parse_constants(right)
    for left_id, right_id in sorted(pair.items()):
        one, two = left_slots[left_id], right_slots[right_id]
        for field in ("name", "dtype", "dims", "count"):
            if one[field] != two[field]:
                problems.append(f"slot {left_id} -> {right_id}: {field} {one[field]!r} against {two[field]!r}")
        # Constant **content**, by name: `walk_slots`' `payload` is an offset into a blob of a
        # different length, so comparing it would compare two numbers that mean nothing to each
        # other.
        #
        # 按名字比常量**内容**：`walk_slots` 的 `payload` 是长度不同的两块 blob 里的偏移，比它等于
        # 比两个互不相干的数。
        one_baked = one["name"] in left_constants
        two_baked = two["name"] in right_constants
        if one_baked != two_baked:
            problems.append(f"slot {left_id} -> {right_id}: one side has no baked constant "
                            f"({one['name']})")
        elif one_baked and left_constants[one["name"]] != right_constants[two["name"]]:
            problems.append(f"slot {left_id} -> {right_id}: constant {one['name']} differs")

    # Every slot has to be reachable from the mapping: a slot the nodes never mention would slip past
    # all of the above, and an unreferenced slot is exactly the kind of thing a front end emits by
    # accident.
    #
    # 每个槽都必须能被映射到达：节点从不提及的槽会从上面所有检查里溜过去，而一个没人引用的槽正是前端
    # 会误发出来的那种东西。
    if len(pair) != len(left_slots):
        reached = {left_slots[index]["name"] for index in pair}
        problems.append(f"slots no node references: {sorted({s['name'] for s in left_slots} - reached)}")
    return problems


def audit(left_weights=WEIGHTS, right_weights=WEIGHTS):
    """Every parity problem, over every model the two front ends both accept.

    The weight arguments exist for the selftest: it perturbs one side of the first pair and expects
    the constant check to fire.

    两个前端都接受的每个模型上的全部不一致问题。权重参数是给自检用的：它扰动第一对的一侧，期望常量检查
    响起来。
    """
    problems = []
    for name, left_builder, right_builder in PAIRS:
        if name == "add":
            left, right = left_builder(left_weights), right_builder(right_weights)
        else:
            left, right = left_builder(), right_builder()
        problems += [f"{name}: {problem}" for problem in audit_pair(left, right)]
    return problems


def selftest():
    """The gate must be able to fail: one different weight has to be caught."""
    problems = audit(left_weights=WEIGHTS, right_weights=WEIGHTS + np.float32(0.5))
    if not problems:
        raise SystemExit("format-parity selftest: a changed weight produced no problem")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)

    if args.selftest:
        caught = selftest()
        for problem in caught:
            print(f"[format-parity:selftest] caught: {problem}")
        print("[format-parity:selftest] PASS (a changed weight is reported)")
        return 0

    problems = audit()
    for problem in problems:
        print(f"[format-parity] {problem}")
    if problems:
        print(f"[format-parity] FAIL ({len(problems)} problem(s))")
        return 1
    print(f"[format-parity] OK ({len(PAIRS)} models, two front ends each, one graph per model up to "
          "slot naming)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
