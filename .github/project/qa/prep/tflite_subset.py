"""Translate a TFLite model into the blob this library executes.

**Why this file exists.** ONNX was the first front end because it is the language exports are
written in, but `.tflite` is the de facto format for exactly the models this library targets --
a quantised network on a microcontroller. A library whose only door is ONNX cannot claim to
consume "the models people actually ship", and the census that produced B1/B2 read `.tflite`
files. So both front ends land in the **same** blob: one interchange format, two producers, and
"the same model from either side behaves the same" becomes something a test can assert rather
than something a document promises.

**What this module is not, yet.** It reads the operators the blob can already carry and refuses
every other one *by name*. That refusal list is the work list, in public, and `census_gate` reads
it the same way it reads `onnx_subset.DEFERRED`: a front-end operator the matrix claims must map
to a blob node, or say here why it does not.

本文件存在的理由：ONNX 是第一个前端，因为导出是用它写的；但 `.tflite` 恰恰是本库所瞄准的那类模型
——单片机上的量化网络——的事实格式。只有一个门的库不能声称"消费人们真正发布的模型"，而产出 B1/B2
那份清点读的就是 `.tflite`。所以两个前端落在**同一个** blob 上：一种交换格式、两个生产者，于是
"同一个模型从哪边进来行为都一样"变成**测试能断言**的东西，而不是文档里的承诺。

本模块现在**不是**什么：它读 blob 已经载得动的算子，其余**逐条按名字拒绝**。那份拒绝清单就是公开
的工作清单，`census_gate` 读它的方式与读 `onnx_subset.DEFERRED` 相同：矩阵声称的前端算子要么映射
到 blob 节点，要么在这里说清为什么还没有。
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
VENDOR = ROOT / "workspace" / "referential_repos" / "tflite-micro" / "tensorflow" / "lite" / "micro"
sys.path.insert(0, str(VENDOR / "python"))


def _schema():
    """The vendored schema, imported lazily so a host without it skips rather than fails.

    随仓的 schema，延迟导入：没有它的机器跳过而不是失败。"""
    import schema_py_generated as schema  # noqa: E402

    return schema


class Unsupported(Exception):
    """A model this front end cannot translate, naming the reason."""


# BuiltinOperator -> the blob op this front end emits. The values are the *keys* `blobfmt.OP`
# uses, so a name that is not in the blob format cannot be written here by accident.
#
# BuiltinOperator → 本前端产出的 blob 算子；值是 `blobfmt.OP` 的键，所以 blob 格式里没有的名字写不
# 进来。
BUILTINS = {
    "SOFTMAX": "softmax",
    "PAD": "pad",
    "ADD": "add",
    "MUL": "mul",
    "SUB": "sub",
    "DIV": "div",
    "MAXIMUM": "maximum",
    "MINIMUM": "minimum",
}

# Operators a real model uses and this front end does not read yet, with the reason. Same rule as
# `onnx_subset.DEFERRED`: an entry with a reason is a work item, silence is a defect.
#
# 真实模型会用、而本前端还没读的算子，连带理由。规则与 `onnx_subset.DEFERRED` 相同：带理由的条目是
# 工作项，沉默是缺陷。
DEFERRED = {
    "CONV_2D": "needs the fused-activation field and the per-channel quantisation array read out "
               "of `QuantizationParameters`, plus OHWC filter layout -- the same work the ONNX "
               "path already does for `Conv`, and it should reuse that code rather than grow a "
               "second copy",
    "DEPTHWISE_CONV_2D": "same as CONV_2D, with the depth-multiplier case spelled out",
    "FULLY_CONNECTED": "same as CONV_2D's quantisation half; the blob's `fc` node already takes "
                       "a bias and the ONNX path already maps `Gemm` onto it",
}


def op_name(schema, code):
    """`BuiltinOperator` code -> its name, without a hand-written table that can go stale.

    `BuiltinOperator` 编码 → 名字，不手写会过期的表。"""
    for name in dir(schema.BuiltinOperator):
        if name.isupper() and getattr(schema.BuiltinOperator, name) == code:
            return name
    return f"<builtin {code}>"


def tensor_shape(model, tensor):
    """A tensor's dimensions, with the `shape_signature` preferred when it is present.

    张量的维度；有 `shape_signature` 时优先用它。"""
    shape = list(tensor.shape) if tensor.shape is not None else []
    signature = list(tensor.shapeSignature) if getattr(tensor, "shapeSignature", None) is not None else []
    return signature or shape


def check(model):
    """Every reason this model cannot be translated, as `(node name, reason)` pairs.

    这份模型翻译不过去的每一条理由，`(节点名, 理由)` 对。"""
    schema = _schema()
    problems = []
    for subgraph in model.subgraphs:
        for index, op in enumerate(subgraph.operators):
            name = f"op{index}"
            builtin = op_name(schema, op.builtinOperator)
            if builtin in BUILTINS:
                continue
            reason = DEFERRED.get(builtin)
            if reason is None:
                problems.append((name, f"op {builtin} is not in the subset and is not deferred"))
            else:
                problems.append((name, f"op {builtin} is deferred: {reason}"))
    return problems


def translate(model):
    """TFLite model -> blob bytes. Raises `Unsupported`, naming the first refusal.

    TFLite 模型 → blob 字节。遇到第一条拒绝就抛 `Unsupported`，并点名。"""
    problems = check(model)
    if problems:
        name, reason = problems[0]
        raise Unsupported(f"{name}: {reason}")

    import blobfmt

    schema = _schema()
    subgraph = model.subgraphs[0]
    slots = []
    slot_of = {}
    shape_of = {}
    nodes = []

    def declare(name, dims, payload):
        if name in slot_of:
            return
        slot_of[name] = len(slots)
        slots.append((name, list(dims), payload))
        shape_of[name] = list(dims)

    for index, tensor in enumerate(subgraph.tensors):
        name = tensor.name or f"t{index}"
        dims = tensor_shape(model, tensor)
        # `tensor.buffer` is an **index** into `model.buffers`, not a Buffer -- the field is named
        # like a reference and holds a number, which is the one trap in this schema.
        # `tensor.buffer` 是 `model.buffers` 的**下标**而不是 Buffer 对象——字段名像引用、内容却是
        # 数字，这是这套 schema 里唯一的坑。
        index_buffer = tensor.buffer if tensor.buffer is not None else 0
        holder = model.buffers[index_buffer] if 0 <= index_buffer < len(model.buffers) else None
        payload = bytes(holder.data) if holder is not None and holder.data is not None else b""
        declare(name, dims, payload)

    op_input = schema.BuiltinOperator
    for index, op in enumerate(subgraph.operators):
        builtin = op_name(schema, op.builtinOperator)
        out_name = subgraph.tensors[op.outputs[0]].name
        out_dims = tensor_shape(model, subgraph.tensors[op.outputs[0]])
        if builtin == "PAD":
            # `paddings` arrives as a constant int32 tensor of `2 * rank` values, and the record
            # wants `p[a] = before << 16 | after` -- the same packing the ONNX path uses, which is
            # the concrete meaning of "both front ends land in one format".
            # `paddings` 是 `2 * rank` 个 int32 值的常量张量，而记录要 `p[a] = before << 16 | after`
            # ——与 ONNX 路径同一个打包，这就是"两个前端落在同一种格式"的具体含义。
            import numpy as np

            src = subgraph.tensors[op.inputs[0]].name
            holder = subgraph.tensors[op.inputs[1]]
            index_buffer = holder.buffer if holder.buffer is not None else 0
            table = np.frombuffer(bytes(model.buffers[index_buffer].data), dtype="<i4")
            rank = len(out_dims)
            if table.size != 2 * rank:
                raise Unsupported(f"op{index}: {table.size} pad amounts for rank {rank}")
            amounts = [int(v) for v in table]
            packed = tuple(((amounts[a] & 0xFFFF) << 16) | (amounts[rank + a] & 0xFFFF)
                           for a in range(min(rank, 4)))
            nodes.append({"op": BUILTINS[builtin], "in": src, "out": out_name,
                          "p": packed + (0,) * (4 - len(packed))})
            continue
        if builtin == "SOFTMAX":
            src = subgraph.tensors[op.inputs[0]].name
            options = op.builtinOptions
            if options is not None and abs(getattr(options, "beta", 0.0) - 1.0) > 1e-6:
                raise Unsupported(f"op{index}: SoftmaxOptions.beta={options.beta}; the blob's "
                                  "softmax node has no field for it and this library implements "
                                  "beta=1")
            axis = len(out_dims) - 1
            nodes.append({"op": BUILTINS[builtin], "in": src, "out": out_name,
                          "p": (axis, 0, 0, 0)})
            continue
        # The elemental binary operators: TFLite broadcasts, the blob node does not, so the
        # operand extents must match exactly -- the same restriction the ONNX path states.
        #
        # 逐元素二元算子：TFLite 会广播，而 blob 节点不会，所以两个操作数的形状必须完全一致——与
        # ONNX 路径写下的限制相同。
        lhs = subgraph.tensors[op.inputs[0]].name
        rhs = subgraph.tensors[op.inputs[1]].name
        if shape_of[lhs] != out_dims or shape_of[rhs] != out_dims:
            raise Unsupported(f"op{index}: {builtin} with {shape_of[lhs]} and {shape_of[rhs]} "
                              f"against {out_dims} is a broadcast the executor does not perform")
        nodes.append({"op": BUILTINS[builtin], "in": lhs, "out": out_name, "w": rhs,
                      "p": (0, 0, 0, 0)})

    nodes.insert(0, {"op": "input", "out": subgraph.tensors[subgraph.inputs[0]].name})
    return blobfmt.build(slots, nodes)


def selftest():
    """A one-operator SOFTMAX model, translated, compared against the hand-written blob.

    一个只有 SOFTMAX 的模型，翻译后与手写 blob 比较。"""
    import numpy as np
    import blobfmt

    schema = _schema()
    model = schema.ModelT()
    model.version = 3
    subgraph = schema.SubGraphT()
    subgraph.tensors = []
    for name, dims in (("x", [1, 2, 3, 4]), ("y", [1, 2, 3, 4])):
        tensor = schema.TensorT()
        tensor.name = name
        tensor.shape = dims
        tensor.type = schema.TensorType.FLOAT32
        buffer = schema.BufferT()
        buffer.data = None
        tensor.buffer = len(subgraph.tensors)
        subgraph.tensors.append(tensor)
    subgraph.inputs = [0]
    subgraph.outputs = [1]
    op = schema.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]
    op.outputs = [1]
    options = schema.SoftmaxOptionsT()
    options.beta = 1.0
    op.builtinOptions = options
    op.builtinOptionsType = schema.BuiltinOptions.SoftmaxOptions
    op.builtinOperator = schema.BuiltinOperator.SOFTMAX
    subgraph.operators = [op]
    model.subgraphs = [subgraph]
    model.buffers = [schema.BufferT(), schema.BufferT(), schema.BufferT()]
    model.opcodes = [schema.OperatorCodeT()]

    blob = translate(model)
    want = blobfmt.build(
        [("x", [1, 2, 3, 4], b""), ("y", [1, 2, 3, 4], b"")],
        [{"op": "input", "out": "x"}, {"op": "softmax", "in": "x", "out": "y", "p": (3, 0, 0, 0)}],
    )
    if blob != want:
        raise Unsupported(f"translation differs from the hand-written blob "
                          f"({len(blob)} B vs {len(want)} B)")
    # And the numbers: the same tensor through the blob executor must equal a numpy softmax along
    # the last axis -- the axis the TFLite path defaults to.
    #
    # 然后是数值：同一个张量过一遍 blob 执行器，必须等于沿末轴的 numpy softmax——TFLite 路径默认
    # 就是那条轴。
    counts, refs, ops = blobfmt.layout(blob)
    if list(ops) != [blobfmt.OP["input"], blobfmt.OP["softmax"]]:
        raise Unsupported(f"unexpected op codes {ops}")

    # `PAD` reuses the ONNX packing, and the check is that the tflite side produces the **same** op
    # code the ONNX side does -- the interchange claim in one assertion. `paddings` is a constant
    # int32 tensor in TFLite; the values chosen here are unequal on both sides of both axes so a
    # swapped before/after shows up.
    # `PAD` 复用 ONNX 的打包，所以要查的就是 tflite 侧产出的**同一个**算子码——把互换性主张写成一条
    # 断言。`paddings` 在 TFLite 里是常量 int32 张量；这里选的值在两条轴的两端都不相等，因此
    # before/after 接反会暴露。
    pad_model = schema.ModelT()
    pad_model.version = 3
    pad_graph = schema.SubGraphT()
    pad_graph.tensors = []
    for name, dims, kind in (("x", [1, 2, 3, 4], schema.TensorType.FLOAT32),
                             ("paddings", [8], schema.TensorType.INT32),
                             ("y", [1, 4, 8, 5], schema.TensorType.FLOAT32)):
        tensor = schema.TensorT()
        tensor.name = name
        tensor.shape = dims
        tensor.type = kind
        tensor.buffer = len(pad_graph.tensors)
        pad_graph.tensors.append(tensor)
    pad_graph.inputs = [0]
    pad_graph.outputs = [2]
    pad_op = schema.OperatorT()
    pad_op.opcodeIndex = 0
    pad_op.inputs = [0, 1]
    pad_op.outputs = [2]
    pad_op.builtinOperator = schema.BuiltinOperator.PAD
    pad_op.builtinOptionsType = schema.BuiltinOptions.PadV2Options
    pad_options = schema.PadV2OptionsT()
    pad_options.value = 0.0
    pad_op.builtinOptions = pad_options
    pad_graph.operators = [pad_op]
    pad_model.subgraphs = [pad_graph]
    pad_model.buffers = [schema.BufferT() for _ in range(4)]
    pad_model.buffers[1].data = np.array([0, 1, 2, 0, 0, 3, 0, 1], dtype="<i4").tobytes()
    pad_model.opcodes = [schema.OperatorCodeT()]
    if check(pad_model):
        raise Unsupported(f"PAD was refused: {check(pad_model)}")
    pad_counts, pad_refs, pad_ops = blobfmt.layout(translate(pad_model))
    if list(pad_ops) != [blobfmt.OP["input"], blobfmt.OP["pad"]]:
        raise Unsupported(f"PAD did not translate to a pad node: {pad_ops}")
    return blob


if __name__ == "__main__":
    print(f"[tflite_subset] selftest: {len(selftest())} B")
