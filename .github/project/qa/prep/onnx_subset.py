#!/usr/bin/env python3
"""The ONNX **subset** this library can run, and the translation into a v2 blob.

Why a subset with a named refusal instead of "best effort": a graph one op outside the
subset does not fail at import, it fails as a wrong number three layers later, and the
question "why is my model not supported" then has no answer. Every refusal carries the
node name, the op and the reason.

What is translated, and what that costs:

  * **Layout.** ONNX is NCHW, the blob is NHWC. Conv weights are transposed
    `(oc, ic/g, kh, kw) -> (oc, kh, kw, ic/g)` and shapes `(n, c, h, w) -> (n, h, w, c)`.
    This is the one place the two conventions disagree, so it is the one place a silent
    error can live -- which is why the self-check compares the result byte for byte
    against a blob written out by hand.
  * **Shape-only ops are dropped.** `Flatten` / `Reshape` that preserve the element count
    emit no node (`fc` reads a slot's element count), but the count is checked first.
  * **Activations ride on the producing node**, because that is where the blob carries
    them (the `act` byte). An activation on a graph input, or one whose output feeds more
    than one consumer, is refused rather than silently mis-fused.
  * **`HardSigmoid`** is accepted only with `alpha = 1/6, beta = 0.5` (i.e.
    `relu6(x + 3) / 6`). ONNX's default is `alpha = 0.2`, a **different function**, so
    accepting it would be a wrong answer that looks right.

`nchw_to_nhwc_payload` is exported because the *fixture* writer needs the same permutation:
an input tensor handed to the executor has to be in the layout the blob declares, and both
layouts have the same element count, so getting it wrong is invisible to every shape check.
The subset, its refusals and its honest boundaries are recorded as gaps G-104.

`nchw_to_nhwc_payload` 对外导出，是因为**夹具**写入方需要同一个置换：交给执行器的输入张量必须
是 blob 声明的布局，而两种布局元素个数相同，换错了任何形状检查都看不见。这个子集、它的拒绝规则
和诚实的边界记录在 gaps G-104。
"""
import math
import numpy as np

import blobfmt

# ONNX op_type -> the blob op name (a `blobfmt.OP` key).
#
# `ReduceMean` is in here with a condition (axes = the two spatial ones, keepdims = 1) which
# `check()` enforces: that is how a modern exporter spells a global average pool, and refusing
# it was a mistake of *reason* rather than of taste -- the first real MobileNetV3 export arrived
# as 10 `ReduceMean` nodes where the synthetic fixture had `GlobalAveragePool`.
#
# `ReduceMean` 带条件（轴是两个空间轴、keepdims=1），条件在 `check()` 里查：这正是新导出器表达
# global average pool 的方式。当初拒绝它是个**理由写错**，不是口味问题——第一份真 MobileNetV3
# 导出里是 10 个 `ReduceMean`，而合成夹具里是 `GlobalAveragePool`。
NODE_OPS = {
    "Conv": "conv2d",
    "MaxPool": "max_pool2d",
    "GlobalAveragePool": "mean_hw",
    "ReduceMean": "mean_hw",
    "Gemm": "fc",
    "Mul": "mul",
    "Add": "add",
    # B1: the four elemental operators. They ride the same binary path as Add/Mul -- one operand
    # in a slot, the other either a constant of the same extent or one factor per channel -- so
    # the only thing that differs is which kernel the graph node names.
    #
    # B1：四个逐元素算子。它们走与 Add/Mul 同一条二元路径（一个操作数在槽里，另一个要么是等长
    # 常量、要么是每通道一个因子），差别只在图节点点名的内核不同。
    "Sub": "sub",
    "Div": "div",
    "Max": "maximum",
    "Min": "minimum",
}
# Ops that change how a tensor is spelled, never its numbers.
PASSTHROUGH = {"Flatten", "Reshape", "Identity"}
# Ops the translator handles in their own branch rather than through `NODE_OPS`: one becomes two
# nodes (`LeakyRelu` -> mul + maximum) and one carries a per-axis parameter ONNX keeps as an
# attribute (`Softmax` -> `p[0]`). They are translated all the same, so they belong in the set the
# census reads as "the importer serves this" -- leaving them out made R13a report a served op as
# unserved, which is the same class of mistake in the other direction.
#
# 翻译器用**独立分支**而不是 `NODE_OPS` 处理的算子：一个变成一个节点（`LeakyRelu` → mul + maximum），
# 另一个的参数在 ONNX 里是属性（`Softmax` → `p[0]`）。它们同样是被翻译的，所以必须进 census 读作
# "导入器服务这个算子"的集合——漏掉它们会让 R13a 把一个已服务的算子报成未服务，是反方向的同一类错。
SPECIAL = {"LeakyRelu", "Softmax", "Pad", "Transpose", "Concat", "LayerNormalization", "Resize",
           "Slice"}
# ONNX op_type -> the blob activation name (a `blobfmt.ACT` key).
ACTIVATIONS = {
    "Relu": "relu",
    # `sigmoid` became an activation code when the detector case asked for it (G-302): a class
    # branch is `sigmoid(conv(x))`, and without the code the graph had to spell it as a second
    # node whose output the blob would then have to store.
    #
    # `sigmoid` 在检测器案例要求它时成了激活码（G-302）：类分支是 `sigmoid(conv(x))`，没有这个码
    # 时图只能把它拼成第二个节点，blob 还得为那个节点的输出分配一个槽。
    "Sigmoid": "sigmoid",
    "Clip": "relu6",          # the (0, 6) form only; checked in `check()`
    "HardSigmoid": "hard_sigmoid",
    "HardSwish": "hard_swish",
}
# Ops a kernel in `src/kernel/matrix.yml` claims, which the importer deliberately does not
# translate yet, with the reason. Silence was the old behaviour and it was indistinguishable
# from "we serve this": `census_gate` R13a now refuses a matrix claim that is neither
# translated nor listed here, and R13b refuses an entry that outlives the work.
#
# 内核在 `matrix.yml` 里声称、而导入器**故意**还没翻译的 ONNX 算子，连带理由。旧行为是“沉默”，
# 而沉默与“我们支持它”无法区分：`census_gate` 的 R13a 现在拒绝“既没翻译也没登记”的矩阵声称，
# R13b 拒绝“工作已经完成却还留着”的条目。
DEFERRED = {
    # What is left is the set the project **decided not to translate**, with the reason: a bare
    # `MatMul` would restate `Gemm`'s bias/transB rules, quantisation is the post-training step's
    # output rather than an import, a general reduce needs an axis rule the format does not carry,
    # and `LSTM` needs a sequence unrolled that this importer does not write. The seven composed
    # operators that used to be deferred here (Softmax, Pad, Transpose, Concat, LayerNormalization,
    # Resize, Slice) have all closed; they were never missing bodies, only the packing.
    #
    # 剩下的都是项目**裁定不翻译**的，连带理由：裸 `MatMul` 要把 `Gemm` 的 bias/transB 规则重述一遍，
    # 量化是训练后步骤的产物而不是导入，通用归约需要格式并不携带的轴规则，`LSTM` 要解开一段序列而本
    # 导入器不写那种循环。原先在这里的七个组合算子（Softmax、Pad、Transpose、Concat、
    # LayerNormalization、Resize、Slice）都已收口——它们缺的从来不是实现体，只是打包。
    "MatMul": "`fc` serves it at the library level, but the importer only translates `Gemm`, "
              "which carries the bias and transB handling; a bare MatMul would need those "
              "rules restated here, and MobileNetV3 has none",
    "QuantizeLinear": "quantisation is the PTQ step's output (PLAN P5.3), which emits the blob "
                       "directly; a model that still carries Q/DQ pairs is not translated yet",
    "DequantizeLinear": "the other half of the same pair; see QuantizeLinear",
    "ReduceSum": "the blob has `mean_hw` and no general reduce -- a reduction needs an axis "
                 "and a shape rule the format does not carry",
    "ReduceMax": "same as ReduceSum; `max` is a kernel, not a graph node in this format",
    "NonMaxSuppression": "the operator exists in the blob as op 27, but ONNX's spelling puts "
                         "`max_output_size` in an *input tensor* and suppresses per batch per class "
                         "(the blob has one flat coordinate list and one score list, and every bound "
                         "is a node parameter), so translating it means building a loop over batch x "
                         "class with a per-class slice: that is the detection front-end (PLAN P4.8)",
    "LSTM": "the cell exists as `infr_lstm_f32`, shaped like `onnx.LSTM` at `seq_length == 1`, and "
            "the v4 blob can carry its six-to-seven inputs and two outputs -- what this importer "
            "still does not do is unroll a sequence and permute nothing (ONNX's order is ours), so "
            "an `LSTM` node here would have to be rewritten as a loop this importer does not write: "
            "that is the state region (PLAN P2.8)",
}
HARD_SIGMOID_ALPHA = 1.0 / 6.0
HARD_SIGMOID_BETA = 0.5
MAX_OPSET = 20
# The only initializer families this importer accepts: float weights, integer shape constants.
# One spelling, so `initializers` and `shape_constants` cannot disagree about what 7 means.
# 本导入器只接受的两类初始化器：浮点权重与整数形状常量。只在此处写一次，
# 好让 `initializers` 与 `shape_constants` 对“7 是什么”没有第二种说法。
_DTYPES = {"float32": 1, "int32": 6, "int64": 7}


class Unsupported(Exception):
    """One node is outside the subset; the message names it and says why."""


def _attrs(node):
    return {attr.name: attr for attr in node.attribute}


def _ints(attr, default):
    return list(default) if attr is None else list(attr.ints)


def _scalar(attr, default):
    return default if attr is None else float(attr.f)


def initializers(model):
    """Every static **float** weight, as `{name: ndarray}`.

    A model whose weights are not all static cannot run where there is no allocator, so a
    missing one is a refusal rather than a TODO. Integer initializers are not weights -- they
    are the shape constants a `Reshape` carries -- so they are read by `shape_constants`
    instead of being refused here, and only those two families are accepted at all.

    每个静态**浮点**权重。权重不静态的模型在无分配器的目标上跑不了，所以缺一个就是拒绝而不是 TODO。
    整数初始化器不是权重（它们是 `Reshape` 携带的形状常量），由 `shape_constants` 读取；只接受
    这两类，其它类型仍然拒绝。
    """
    arrays = {}
    for tensor in model.graph.initializer:
        if tensor.data_type == _DTYPES["int64"] or tensor.data_type == _DTYPES["int32"]:
            continue
        if tensor.data_type != _DTYPES["float32"]:
            raise Unsupported(f"initializer {tensor.name!r} has data_type={tensor.data_type}, "
                              "which is neither FLOAT nor an integer shape constant")
        dims = list(tensor.dims)
        if tensor.raw_data:
            values = np.frombuffer(tensor.raw_data, dtype="<f4")
        else:
            values = np.asarray(tensor.float_data, dtype="<f4")
        arrays[tensor.name] = np.asarray(values, dtype=np.float32).reshape(dims)
    return arrays


def shape_constants(model):
    """Integer initializers, as `{name: [int, ...]}` -- `Reshape` targets and the like.

    Kept apart from `initializers` so that "every weight is fp32" stays an invariant the rest
    of the module can rely on: a blob slot is fp32 and an integer array has no place in one.

    与 `initializers` 分开，好让“所有权重都是 fp32”这条不变量继续成立：blob 槽是 fp32，
    整数数组在那里没有位置。
    """
    shapes = {}
    for tensor in model.graph.initializer:
        if tensor.data_type not in (_DTYPES["int64"], _DTYPES["int32"]):
            continue
        if tensor.raw_data:
            dtype = "<i8" if tensor.data_type == _DTYPES["int64"] else "<i4"
            values = np.frombuffer(tensor.raw_data, dtype=dtype)
        else:
            values = np.asarray(
                tensor.int64_data if tensor.data_type == _DTYPES["int64"] else tensor.int32_data,
                dtype=np.int64)
        shapes[tensor.name] = [int(v) for v in np.asarray(values).ravel()]
    return shapes


def silu_pairs(model):
    """`{sigmoid_output: base}` for every `Mul(Sigmoid(base), base)` in the graph.

    This is how `torch.nn.SiLU` exports to ONNX, and it is the one activation pattern that cannot ride
    on its producer: `Sigmoid`'s input has **two** consumers (the sigmoid and the multiply), so the
    usual "fuse the activation into the node that produced the tensor" rule would change the value
    the other consumer sees. The pattern is recognised **whole** instead -- one fused `silu` on the
    producer, and the multiply becomes an alias -- which is also what keeps the two spellings
    honest: `silu(x)` and `mul(sigmoid(x), x)` must translate to the same node, or a model and this
    library would disagree about how many nodes a detector's conv block has.

    这就是 `torch.nn.SiLU` 导出到 ONNX 的样子，也是唯一**不能**让激活"骑"在产出者上的模式：`Sigmoid`
    的输入有**两个**消费者（sigmoid 与乘法），常规的"把激活融进产出该张量的节点"会改变另一个消费者
    看到的值。所以这个模式是**整体**识别的——产出者上一个融合 `silu`，乘法退化成别名——这也让两种
    拼写保持诚实：`silu(x)` 与 `mul(sigmoid(x), x)` 必须翻译成同一个节点，否则模型与本库会在
    "检测器的卷积块有几个节点"这件事上各说各话。
    """
    sigmoid_of = {}
    for node in model.graph.node:
        if node.op_type == "Sigmoid" and len(node.input) == 1:
            sigmoid_of[node.output[0]] = node.input[0]
    pairs = {}
    for node in model.graph.node:
        if node.op_type != "Mul" or len(node.input) != 2:
            continue
        first, second = node.input[0], node.input[1]
        if sigmoid_of.get(first) == second:
            pairs[first] = second
        elif sigmoid_of.get(second) == first:
            pairs[second] = first
    return pairs


def check(model):
    """`[(node_name, reason)]` for everything outside the subset.

    Nothing is executed and nothing is translated: this answers "will this model work
    here" without running it.
    """
    problems = []
    silu_outputs = set(silu_pairs(model))
    opset = max((entry.version for entry in model.opset_import), default=0)
    if opset > MAX_OPSET:
        problems.append(("<model>", f"opset {opset} is newer than this importer knows (<={MAX_OPSET})"))
    try:
        weights = initializers(model)
    except Unsupported as exc:
        return problems + [("<model>", str(exc))]
    shapes = shape_constants(model)
    static = set(weights) | set(shapes)
    known = set(NODE_OPS) | PASSTHROUGH | set(ACTIVATIONS) | SPECIAL | {"Constant"}
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    graph_inputs = {entry.name for entry in model.graph.input}
    for node in model.graph.node:
        label = node.name or node.op_type
        if node.op_type not in known:
            problems.append((label, f"op {node.op_type} is not in the subset"))
            continue
        if node.op_type == "Constant":
            problems.append((label, "a Constant node is not supported; use an initializer"))
        if node.op_type in ("Max", "Min") and len(node.input) > 2:
            problems.append((label, f"{node.op_type} with {len(node.input)} operands: the kernel "
                                    "is binary, and folding a variadic node into a chain would "
                                    "change the association order (and with it the last bits) "
                                    "without saying so"))
        if node.op_type == "HardSigmoid":
            attrs = _attrs(node)
            alpha = _scalar(attrs.get("alpha"), 0.2)
            beta = _scalar(attrs.get("beta"), 0.5)
            # The attributes are float32 on the wire, so an exporter that means 1/6 hands us
            # 0.16666667163372040 -- a strict == against the Python double is a check of the
            # fixture's precision, not of the semantics. It was written that way and it refused
            # the first real MobileNetV3 export for exactly this reason.
            #
            # 属性在线上是 float32，所以导出器想写 1/6 时交给我们的是 0.16666667163372040；
            # 拿 Python double 去严格相等，量的是夹具的精度而不是语义。原实现就是这么写的，
            # 于是它拒绝了第一份真 MobileNetV3 导出，理由正是这个。
            if (not math.isclose(alpha, HARD_SIGMOID_ALPHA, rel_tol=1e-6, abs_tol=1e-9)
                    or not math.isclose(beta, HARD_SIGMOID_BETA, rel_tol=1e-6, abs_tol=1e-9)):
                problems.append((label, f"alpha={alpha}, beta={beta}; this library implements "
                                        "alpha=1/6, beta=0.5 (relu6(x+3)/6)"))
        if node.op_type == "Clip":
            # opset <= 10 carries min/max as attributes, 11+ as inputs. Both forms are read
            # here so the answer does not depend on which opset the exporter chose.
            #
            # opset <= 10 把 min/max 当属性，11+ 当输入。两种都读，免得答案取决于导出器选的 opset。
            attrs = _attrs(node)
            if "min" in attrs or "max" in attrs:
                low = _scalar(attrs.get("min"), 0.0)
                high = _scalar(attrs.get("max"), 6.0)
            else:
                bounds = []
                for slot, default in ((1, 0.0), (2, 6.0)):
                    if len(node.input) > slot and node.input[slot] in weights:
                        bounds.append(float(np.asarray(weights[node.input[slot]]).ravel()[0]))
                    elif len(node.input) > slot and node.input[slot]:
                        problems.append((label, "Clip bounds must be static initializers"))
                        bounds.append(default)
                    else:
                        bounds.append(default)
                low, high = bounds
            if low != 0.0 or high != 6.0:
                problems.append((label, f"Clip({low}, {high}) is not relu6; only (0, 6) is in the subset"))
        if node.op_type == "Gemm":
            attrs = _attrs(node)
            if _scalar(attrs.get("alpha"), 1.0) != 1.0 or _scalar(attrs.get("beta"), 1.0) != 1.0:
                problems.append((label, "alpha/beta scaling has no representation in a blob node"))
            if "transB" not in attrs or attrs["transB"].i != 1:
                problems.append((label, "only transB=1 is accepted (a blob stores the weight as (out, in))"))
        # A `Sigmoid` that is one half of `Mul(Sigmoid(base), base)` is not a riding activation: the
        # pair is fused into a single `silu` on `base`'s producer, so the "two consumers" objection
        # does not apply -- the second consumer is the multiply that the fusion absorbs.
        #
        # 作为 `Mul(Sigmoid(base), base)` 一半的 `Sigmoid` 不是骑乘式激活：这一对会被融成 `base` 产出
        # 者上的一个 `silu`，所以"两个消费者"这条反对不适用——第二个消费者就是被融掉的那次乘法。
        if node.op_type == "Sigmoid" and node.output[0] in silu_outputs:
            continue
        if node.op_type in ACTIVATIONS and node.input:
            source = node.input[0]
            if source in graph_inputs:
                problems.append((label, "an activation on a graph input cannot ride on a node"))
            elif len(consumers.get(source, [])) > 1:
                problems.append((label, f"{source!r} feeds {len(consumers[source])} nodes; fusing "
                                        "the activation would change the others"))
        if node.op_type == "Reshape":
            if len(node.input) < 2 or node.input[1] not in static:
                problems.append((label, "only a static Reshape target is supported"))
        if node.op_type == "ReduceMean":
            # Only the global-pool form. A ReduceMean over anything else would need an axis and
            # a shape rule the blob format does not carry, and accepting it because the numbers
            # happen to match for one shape is how a wrong answer looks right.
            #
            # Two spellings, like `Clip`: opset < 18 carries `axes` as an attribute, opset 18
            # moved it to input[1]. Reading only the attribute reports `axes=[]` for a modern
            # export, which is what happened first.
            #
            # 只接受 global-pool 形式；其余 ReduceMean 需要 blob 格式并不携带的轴与形状规则。
            # 两种写法（与 `Clip` 同理）：opset < 18 把 `axes` 当属性，opset 18 挪到了 input[1]。
            # 只读属性会对新导出报 `axes=[]`——第一次就是这么撞上的。
            attrs = _attrs(node)
            axes = _ints(attrs.get("axes"), [])
            if not axes and len(node.input) > 1 and node.input[1]:
                axes = list(shapes.get(node.input[1]) or [])
                if not axes:
                    problems.append((label, "ReduceMean axes must be a static integer "
                                            "initializer when given as an input"))
            keepdims = int(attrs["keepdims"].i) if "keepdims" in attrs else 1
            if sorted(axis % 4 for axis in axes) != [2, 3] or keepdims != 1:
                problems.append((label, f"ReduceMean(axes={axes}, keepdims={keepdims}) is not a "
                                        "global average pool; only axes=[2,3] with keepdims=1 "
                                        "is in the subset"))
    return problems


def _nchw_to_nhwc(dims):
    n, c, h, w = dims
    return [n, h, w, c]


def nchw_axis_to_nhwc(axis, rank):
    """Where an axis of an NCHW tensor sits in the NHWC tensor the blob stores.

    `np.transpose(x, (0, 2, 3, 1))` is the forward map (NHWC position `j` holds NCHW axis
    `(0,2,3,1)[j]`), so the map needed when *reading* an ONNX axis is the inverse, `(0,3,1,2)`.
    The two differ -- the permutation is not an involution -- and using the forward one silently
    slices the wrong axis, which no shape check can see when two extents happen to be equal.

    This is the second place that maps an ONNX axis onto the blob's layout, so it lives in one
    function: the layer-norm branch and the slice branch both go through it.

    NCHW 张量的某条轴在 blob 所存 NHWC 张量里的位置。`np.transpose(x, (0, 2, 3, 1))` 是正向映射
    （NHWC 的第 j 位装 NCHW 的第 `(0,2,3,1)[j]` 轴），所以**读**一条 ONNX 轴时要用逆映射
    `(0,3,1,2)`。两者不同——这个置换不是对合——用错会切错轴，而两个尺寸恰好相等时任何形状检查都
    看不出来。这是第二处把 ONNX 轴映射到 blob 布局的代码，所以合成一个函数：层归一化分支与切片
    分支都走它。
    """
    if rank != 4:
        raise Unsupported(f"a rank-{rank} tensor has no NCHW -> NHWC axis map here; this "
                          "importer carries every tensor at rank 4")
    return (0, 3, 1, 2)[axis]


def nchw_to_nhwc_payload(array):
    """A rank-4 NCHW array as the contiguous NHWC bytes a blob slot wants.

    Exported because the *fixture* writer needs the same permutation: a test that reads an
    input tensor has to put it in the layout the blob declares, and both layouts have the
    same element count, so a mistake here is invisible to any shape check.

    对外导出是因为**夹具**写入方需要同一个置换：读入一个输入张量并对准 blob 声明的布局时，
    两种布局元素个数相同，任何形状检查都看不见换错布局这种错。
    """
    if array.ndim != 4:
        raise Unsupported(f"a rank-{array.ndim} tensor has no NCHW layout to change")
    return np.ascontiguousarray(np.transpose(array, (0, 2, 3, 1)), dtype="<f4")


BINARY_OPS = ("Mul", "Add", "Sub", "Div", "Max", "Min")


def ensure_constant_slot(name, declare, shape_of, slot_of, weights):
    """Declare a constant as a blob slot if the node table is about to point at it.

    Returns its shape. A constant that some node names has to be a slot with its payload, because
    the record refers to operands by **index** -- and a constant that no node names stays out of
    the blob, which is why this is done on demand rather than for every initializer.

    若某个节点要点名一个常量，它就必须是带 payload 的槽——记录是按**下标**引用操作数的。没有节点
    点名的常量不进 blob，所以这是按需声明而不是把所有 initializer 都铺进去。
    """
    import numpy as np

    if name in shape_of:
        return shape_of[name]
    if name in slot_of:
        # Already a slot but never went through `shape_of` (a constant declared by an earlier
        # node): its shape still has to be readable, and it comes from the initializer.
        # 已经是槽但没进 `shape_of`（被更早的节点声明的常量）：形状仍要能读，从 initializer 取。
        array = weights.get(name)
        if array is None:
            raise Unsupported(f"the constant {name!r} has a slot but no shape")
        return [int(d) for d in np.asarray(array).shape]

    array = weights.get(name)
    if array is None:
        raise Unsupported(f"the constant {name!r} is neither a slot nor an initializer")
    dims = [int(d) for d in np.asarray(array).shape]
    declare(name, dims, np.ascontiguousarray(array, dtype="<f4").tobytes())
    shape_of[name] = dims
    return dims


def translate(model):
    """ONNX model -> v2 blob bytes. Raises `Unsupported`, naming the node."""
    problems = check(model)
    if problems:
        name, reason = problems[0]
        raise Unsupported(f"{name}: {reason}")
    weights = initializers(model)
    shapes = shape_constants(model)
    static = set(weights) | set(shapes)
    opset = max((entry.version for entry in model.opset_import), default=0)
    if opset == 0:
        raise Unsupported("<model>: no opset_import")

    slots = []          # [(name, dims, payload)] in blob order
    slot_of = {}
    shape_of = {}
    alias_of = {}
    silu_outputs = set(silu_pairs(model))
    nodes = []          # {"op": <OP key>, "in"/"out"/"w"/"b": names, "p": tuple, "act": key}

    def declare(name, dims, payload):
        if name in slot_of:
            raise Unsupported(f"<model>: tensor {name!r} is produced twice")
        slot_of[name] = len(slots)
        slots.append((name, dims, payload))

    def edge(name):
        """Follow Flatten/Reshape/activation aliases to the tensor that actually holds bytes."""
        seen = set()
        while name in alias_of:
            if name in seen:
                raise Unsupported(f"<model>: alias cycle at {name!r}")
            seen.add(name)
            name = alias_of[name]
        return name

    def stamp_act(tensor_name, act_key):
        for entry in nodes:
            if entry.get("out") == tensor_name:
                entry["act"] = act_key
                return
        raise Unsupported(f"<model>: an activation on {tensor_name!r} has no producing node")

    graph_inputs = [entry for entry in model.graph.input if entry.name not in static]
    if len(graph_inputs) != 1:
        raise Unsupported(f"<model>: exactly one graph input is supported, found {len(graph_inputs)}")
    source = graph_inputs[0]
    dims = [axis.dim_value for axis in source.type.tensor_type.shape.dim]
    if len(dims) != 4:
        raise Unsupported(f"{source.name}: only rank-4 NCHW inputs are supported, got rank {len(dims)}")
    shape_of[source.name] = _nchw_to_nhwc(dims)
    declare(source.name, shape_of[source.name], b"")
    nodes.append({"op": "input", "out": source.name})

    for node in model.graph.node:
        label = node.name or node.op_type
        kind = node.op_type

        if kind in PASSTHROUGH:
            src = edge(node.input[0])
            if src not in shape_of:
                raise Unsupported(f"{label}: {src!r} is read before it is produced")
            if kind == "Reshape":
                target = shapes.get(node.input[1])
                if target is None:
                    raise Unsupported(f"{label}: Reshape target {node.input[1]!r} is not a static "
                                      "integer initializer")
                requested = [int(axis) for axis in target]
                after = int(np.prod([v for v in requested if v != 0]))
                before = int(np.prod(shape_of[src]))
                if after != before:
                    raise Unsupported(f"{label}: Reshape changes the element count ({before} -> "
                                      f"{after}); only shape-only reshapes are dropped")
            alias_of[node.output[0]] = src
            shape_of[node.output[0]] = list(shape_of[src])
            continue

        if kind == "Concat":
            # The blob's `concat` node is binary (operands in `in`/`w`) and carries the axis in
            # `p[0]`, so a three-input ONNX node is refused by name instead of folded -- folding
            # changes the association order silently.
            #
            # The first version of this branch died on a constant operand: a constant never goes
            # through `declare`, so `shape_of` had no entry and the slot table no name. Both are
            # fixed here, and the fix is general -- any operator with a constant operand needs the
            # same three lines, so they live in one helper instead of in each branch.
            #
            # blob 的 `concat` 节点是二元的（操作数在 `in`/`w`），轴在 `p[0]`，所以三输入的 ONNX
            # 节点按名字拒绝而不是折链——折链会悄悄改变结合顺序。第一版分支栽在常量操作数上：常量
            # 不走 `declare`，于是 `shape_of` 没有它、槽表也没有名字。下面两处都修了，而且这个修法
            # 是通用的——任何带常量操作数的算子都需要这三行，所以它们住在一个助手函数里，而不是每个
            # 分支各写一遍。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            if len(node.input) != 2:
                raise Unsupported(f"{label}: {len(node.input)} inputs -- the blob's concat node "
                                  "is binary, and folding a variadic concat would change the "
                                  "association order silently")
            rank = len(src_shape)
            axis = int(_attrs(node).get("axis").i) if "axis" in _attrs(node) else 0
            if axis < 0:
                axis += rank
            if axis < 0 or axis >= rank:
                raise Unsupported(f"{label}: axis {axis} is outside rank {rank}")
            other = edge(node.input[1])
            other_shape = ensure_constant_slot(other, declare, shape_of, slot_of, weights)
            out_dims = list(src_shape)
            out_dims[axis] += other_shape[axis]
            declare(node.output[0], out_dims, b"")
            shape_of[node.output[0]] = out_dims
            nodes.append({"op": "concat", "in": src, "out": node.output[0], "w": other,
                          "p": (axis, 0, 0, 0)})
            continue

        if kind == "Transpose":
            # Both were deferred with the same finding -- the blob carries the parameters and the
            # importer was not packing them -- and both are pure packing, so they close here.
            # `transpose` wants `(rank, perm packed as four 3-bit fields)`; `concat` wants the axis
            # in `p[0]` and its two operands in `in`/`w`, which is why a variadic node with three
            # or more inputs is refused by name rather than folded.
            #
            # 两条 deferred 的结论相同——blob 带得动参数、导入器没打包——而它们都是纯打包，所以在这里
            # 收口。`transpose` 要 `(rank, perm 四个 3 位字段打包)`；`concat` 要轴在 `p[0]`、两个
            # 操作数在 `in`/`w`，所以三个以上输入的变长节点按名字拒绝而不是折链。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            rank = len(src_shape)
            if kind == "Transpose":
                perm = _attrs(node).get("perm")
                perm = [int(v) for v in perm.ints] if perm is not None else list(range(rank))[::-1]
                if sorted(perm) != list(range(rank)):
                    raise Unsupported(f"{label}: perm {perm} is not a permutation of rank {rank}")
                out_dims = [src_shape[axis] for axis in perm]
                packed = 0
                for axis, value in enumerate(perm):
                    packed |= (value & 0x7) << (3 * axis)
                declare(node.output[0], out_dims, b"")
                shape_of[node.output[0]] = out_dims
                nodes.append({"op": "transpose", "in": src, "out": node.output[0],
                              "p": (rank, packed, 0, 0)})
                continue
        if kind == "Pad":
            # Opset 11+: `pads` is an initializer tensor of `2 * rank` values (before..., after...).
            # The record has four u32 and the blob's packing is `p[a] = before << 16 | after`, so
            # this branch is the conversion the deferred entry said was missing. A non-constant
            # mode is refused by name: `edge`/`reflect` are different index arithmetic, and the
            # runtime operator does not implement them.
            #
            # opset 11+：`pads` 是一个 `2 * rank` 值的 initializer 张量。记录只有四个 u32，而 blob
            # 的打包是 `p[a] = before << 16 | after`，所以这个分支就是那条 deferred 里说缺的转换。
            # 非常量模式按名字拒绝：`edge`/`reflect` 是另外的索引算术，运行期算子没实现。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            pads_source = None
            if len(node.input) > 1:
                pads_source = weights.get(node.input[1], shapes.get(node.input[1]))
            if pads_source is not None:
                pads = [int(v) for v in np.asarray(pads_source).ravel()]
            else:
                lst = _attrs(node).get("pads")
                pads = [int(v) for v in lst.ints] if lst is not None else []
            rank = len(src_shape)
            if len(pads) != 2 * rank:
                raise Unsupported(f"{label}: {len(pads)} pad amounts for rank {rank}")
            value = 0.0
            if len(node.input) > 2 and node.input[2] in weights:
                value = float(np.asarray(weights[node.input[2]]).ravel()[0])
            elif "value" in _attrs(node):
                value = float(_attrs(node)["value"].f)
            if value != 0.0:
                raise Unsupported(f"{label}: only a zero fill is expressible -- the record has no "
                                  "value field, and folding a constant into the pad would change "
                                  "which side of the operator owns it")
            packed = tuple(((pads[a] & 0xFFFF) << 16) | (pads[rank + a] & 0xFFFF)
                           for a in range(min(rank, 4)))
            out_dims = [src_shape[a] + pads[a] + pads[rank + a] for a in range(rank)]
            declare(node.output[0], out_dims, b"")
            shape_of[node.output[0]] = out_dims
            nodes.append({"op": "pad", "in": src, "out": node.output[0],
                          "p": packed + (0,) * (4 - len(packed))})
            continue

        if kind == "Softmax":
            # The first of the seven composed operators G-214 deferred, and the one that proves
            # the work is a per-axis packing problem rather than a missing body: the runtime
            # operator and both blob decoders have carried `softmax` since k5, and ONNX keeps the
            # axis in an attribute (opset < 13) or in `axis` on the node -- the blob record wants
            # it as `p[0]`, so this branch is the packing.
            #
            # G-214 推迟的七个组合算子里的第一个，也是证明"那块工作其实是逐轴参数打包、不是缺实现体"
            # 的那一个：运行期算子与两套 blob 解码器从 k5 起就带着 `softmax`，而 ONNX 把轴放在属性
            # 里（opset < 13）——blob 记录要的是 `p[0]`，所以这个分支就是那次打包。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            axis = int(_attrs(node).get("axis").i) if "axis" in _attrs(node) else -1
            if axis < 0:
                axis += len(src_shape)
            if axis < 0 or axis >= len(src_shape):
                raise Unsupported(f"{label}: axis {axis} is outside rank {len(src_shape)}")
            declare(node.output[0], list(src_shape), b"")
            nodes.append({"op": "softmax", "in": src, "out": node.output[0],
                          "p": (axis, 0, 0, 0)})
            shape_of[node.output[0]] = list(src_shape)
            continue

        if kind == "LayerNormalization":
            # The second of the two entries G-221 reclassified from "not packed yet" to "the format
            # cannot say it yet": the node record has always had room for two operands beyond the
            # input (`w` and `b`), and both decoders called the operator with `NULL, NULL` -- so the
            # missing piece was never the format, it was the decoder not asking. With the decoders
            # fixed this branch is the packing: `Scale`/`B` are initializers, the record wants them
            # as slots, and `epsilon` moves from an attribute into the float bits of `p[1]`.
            #
            # **The layout is the part that can be silently wrong.** ONNX normalises over the NCHW
            # axes `axis..3`, while the blob's tensors are NHWC and the runtime normalises over the
            # *trailing* axes. Under the (0,2,3,1) permutation those two descriptions agree only
            # when `axis <= 1`: `axis=1` normalises (C,H,W), which in NHWC is the trailing (H,W,C),
            # and `axis=0` normalises everything. `axis=2` would normalise (H,W) in ONNX, which in
            # NHWC is (H,W) at positions (1,2) -- **not** a trailing run, so translating it as
            # `p[0] = 1` would silently normalise the channel axis too, and `axis=3` would normalise
            # one axis where the runtime normalises two. Both are refused by name.
            #
            # `Scale`/`B` arrive in ONNX axis order (`X.shape[axis:]`), so they are permuted by the
            # same rule the weights are -- a scale applied along the wrong axis is a wrong number
            # that every shape check accepts.
            #
            # G-221 把两条从"还没打包"改判为"格式还说不出来"的条目里的第二条：节点记录一直有两个
            # 输入之外的操作数位（`w` 与 `b`），而两套解码器都拿 `NULL, NULL` 调算子——缺的从来不是
            # 格式，是解码器没去要。解码器修好之后，这个分支就是那次打包：`Scale`/`B` 是 initializer，
            # 记录要的是槽，`epsilon` 从属性搬进 `p[1]` 的浮点位。
            #
            # **布局才是会悄悄错的那一半。** ONNX 在 NCHW 的 `axis..3` 上归一化，而 blob 的张量是
            # NHWC、运行期归一化的是**末尾**轴。在 (0,2,3,1) 置换下，两种说法只在 `axis <= 1` 时一致：
            # `axis=1` 归一化 (C,H,W)，在 NHWC 里正是末尾的 (H,W,C)；`axis=0` 归一化全部。`axis=2`
            # 在 ONNX 里是 (H,W)，在 NHWC 里落在位置 (1,2)，**不是**一段末尾轴——照 `p[0] = 1` 翻译
            # 会把通道轴也一起归一化，而 `axis=3` 会只归一化一条轴、运行期却归一化两条。两种都按名字
            # 拒绝。`Scale`/`B` 按 ONNX 轴序到达（`X.shape[axis:]`），所以用与权重同一条规则置换——
            # 沿错轴应用的 scale 是一个所有形状检查都接受的错数。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            if len(src_shape) != 4:
                raise Unsupported(f"{label}: rank {len(src_shape)}; the axis map below is the "
                                  "NCHW -> NHWC permutation of a rank-4 tensor, and this importer "
                                  "carries every tensor at rank 4")
            attrs = _attrs(node)
            axis = int(attrs["axis"].i) if "axis" in attrs else -1
            if axis < 0:
                axis += 4
            if axis < 0 or axis >= 4:
                raise Unsupported(f"{label}: axis {axis} is outside rank 4")
            normalised = sorted(nchw_axis_to_nhwc(a, 4) for a in range(axis, 4))
            if normalised != list(range(4 - len(normalised), 4)):
                raise Unsupported(
                    f"{label}: axis={axis} normalises NCHW axes {list(range(axis, 4))}, which in "
                    f"the blob's NHWC layout is {normalised} -- not a trailing run, and the runtime "
                    "normalises trailing axes only; only axis 0 (everything) and axis 1 (C,H,W -> "
                    "H,W,C) keep the two descriptions equal")
            nhwc_axis = 4 - len(normalised)
            # The source in ONNX order: NHWC [N,H,W,C] read back as NCHW [N,C,H,W].
            nchw_dims = [src_shape[0], src_shape[3], src_shape[1], src_shape[2]]
            wanted = nchw_dims[axis:]
            scale_name = node.input[1] if len(node.input) > 1 and node.input[1] else None
            scale = weights.get(scale_name) if scale_name else None
            if scale is None:
                raise Unsupported(f"{label}: Scale must be a static initializer")
            bias_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
            bias = weights.get(bias_name) if bias_name else None
            for what, array in (("Scale", scale), ("B", bias)):
                if array is not None and list(array.shape) != wanted:
                    raise Unsupported(f"{label}: {what} has shape {list(array.shape)}, "
                                      f"{wanted} expected (X.shape[axis:]) -- only the exact "
                                      "normalised extent is accepted, because a broadcast this "
                                      "importer does not model would apply the wrong factors")
            # `axis == 1`'s operands are (C,H,W) and have to become (1,H,W,C); `axis == 0`'s are
            # already full rank. `nchw_to_nhwc_payload` is the same permutation the conv weights go
            # through, so the two places that can swap an axis share one implementation.
            def affine_slot(array):
                ranked = np.asarray(array, dtype=np.float32)
                ranked = ranked.reshape([1] + wanted) if axis == 1 else ranked
                return _nchw_to_nhwc(list(ranked.shape)), nchw_to_nhwc_payload(ranked)

            epsilon = float(_scalar(attrs.get("epsilon"), 1e-5))
            epsilon_bits = int(np.array([epsilon], dtype="<f4").view("<u4")[0])
            out_shape = list(src_shape)
            declare(node.output[0], out_shape, b"")
            scale_dims, scale_payload = affine_slot(scale)
            declare(scale_name, scale_dims, scale_payload.tobytes())
            if bias is not None:
                bias_dims, bias_payload = affine_slot(bias)
                declare(bias_name, bias_dims, bias_payload.tobytes())
            nodes.append({"op": "layer_norm", "in": src, "out": node.output[0],
                          "w": scale_name, "b": bias_name,
                          "p": (nhwc_axis, epsilon_bits, 0, 0)})
            shape_of[node.output[0]] = out_shape
            continue

        if kind == "Resize":
            # The third of the composed operators G-214 deferred, and the one where the
            # **attributes** decide whether the numbers are right. ONNX's defaults are
            # `half_pixel` + `round_prefer_floor`, which pick a different source pixel than the
            # runtime's integer `src = (dst * in) / out` -- accepting the default would be the
            # HardSigmoid mistake again: a graph that looks right and computes other numbers. Only
            # `asymmetric` + `floor` are translated, which is exactly what TFLite's
            # `ResizeNearestNeighbor` computes with `half_pixel_centers = false`, so the two front
            # ends still land on the same arithmetic.
            #
            # The target arrives as an *input* (`sizes` or `scales`), in NCHW order, possibly
            # restricted to a subset of axes; the record wants four 8-bit extents in NHWC order,
            # which is the packing `blobfmt` states next to the op code.
            #
            # G-214 推迟的组合算子里的第三个，也是**属性**决定数字对不对的那一个。ONNX 默认
            # `half_pixel` + `round_prefer_floor`，取的源像素与运行期的整数 `src = (dst * in) / out`
            # 不同——接受默认值会重演 HardSigmoid 那个错：图看起来对，算出来是别的数。只翻译
            # `asymmetric` + `floor`，这恰好就是 TFLite 在 `half_pixel_centers = false` 时算的东西，
            # 于是两个前端仍落在同一套算术上。
            #
            # 目标以**输入**（`sizes` 或 `scales`）到达，按 NCHW 顺序，可能只覆盖一部分轴；记录要
            # 的是 NHWC 顺序的四个 8 位尺寸——即 `blobfmt` 在算子码旁写下的那个打包。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            if len(src_shape) != 4:
                raise Unsupported(f"{label}: rank {len(src_shape)}; only rank-4 resizes are "
                                  "translated")
            attrs = _attrs(node)

            def _text(name, default):
                return attrs[name].s.decode() if name in attrs else default

            mode = _text("mode", "nearest")
            coord = _text("coordinate_transformation_mode", "half_pixel")
            nearest = _text("nearest_mode", "round_prefer_floor")
            if mode != "nearest":
                raise Unsupported(f"{label}: mode={mode}; the runtime operator implements "
                                  "nearest only (bilinear is window arithmetic that belongs to "
                                  "`conv2d`'s family)")
            if coord != "asymmetric":
                raise Unsupported(f"{label}: coordinate_transformation_mode={coord}; the runtime's "
                                  "index rule is `src = (dst * in) / out`, which is ONNX's "
                                  "'asymmetric' with nearest_mode='floor' -- half_pixel picks a "
                                  "different source pixel and would compute other numbers")
            if nearest != "floor":
                raise Unsupported(f"{label}: nearest_mode={nearest}; only 'floor' matches "
                                  "`src = (dst * in) / out`")
            if "antialias" in attrs and int(attrs["antialias"].i) != 0:
                raise Unsupported(f"{label}: antialias=1 is a different filter")
            if _text("keep_aspect_ratio_policy", "stretch") != "stretch":
                raise Unsupported(f"{label}: keep_aspect_ratio_policy="
                                  f"{_text('keep_aspect_ratio_policy', 'stretch')}; the record "
                                  "carries literal output extents")
            nchw = [src_shape[0], src_shape[3], src_shape[1], src_shape[2]]
            sizes = shapes.get(node.input[3]) if len(node.input) > 3 and node.input[3] else None
            scales = weights.get(node.input[2]) if len(node.input) > 2 and node.input[2] else None
            axes_attr = attrs.get("axes")
            axes = [int(v) for v in axes_attr.ints] if axes_attr is not None else [0, 1, 2, 3]
            axes = [axis + 4 if axis < 0 else axis for axis in axes]
            if any(axis < 0 or axis >= 4 for axis in axes):
                raise Unsupported(f"{label}: axes {axes} are outside rank 4")
            if sizes is not None:
                values = [int(v) for v in sizes]
            elif scales is not None:
                # ONNX: `output_dimension = floor(input_dimension * scale)`.
                flat_scales = np.asarray(scales).ravel()
                values = [int(math.floor(nchw[axis] * float(flat_scales[position])))
                          for position, axis in enumerate(axes)]
            else:
                raise Unsupported(f"{label}: needs a static `sizes` or `scales` input")
            if len(values) != len(axes):
                raise Unsupported(f"{label}: {len(values)} size(s) for {len(axes)} axis/axes")
            target = list(nchw)
            for position, axis in enumerate(axes):
                target[axis] = values[position]
            if any(extent < 1 or extent > 255 for extent in target):
                raise Unsupported(f"{label}: target {target} is outside 1..255, the eight bits "
                                  "per axis the record carries")
            nhwc = [target[0], target[2], target[3], target[1]]
            packed = sum((nhwc[axis] & 0xFF) << (8 * axis) for axis in range(4))
            declare(node.output[0], nhwc, b"")
            nodes.append({"op": "resize", "in": src, "out": node.output[0],
                          "p": (0, packed, 0, 0)})
            shape_of[node.output[0]] = nhwc
            continue

        if kind == "Slice":
            # The last of G-214's composed operators, and the one that is **not** a packing: the
            # node record carries one axis (`p = (axis, start, end, step)`) while an ONNX `Slice`
            # carries one entry per axis in four initializer-fed inputs. Rather than invent a
            # variable-length record or squeeze a rank-4 slice into one axis, the translation
            # **decomposes**: one node per axis, each naming exactly one axis, chained through
            # intermediate slots. Slicing along distinct axes is independent -- step and bounds on
            # one axis do not depend on another axis's extent -- so the chain is exact, and the
            # element count shrinks at every step instead of the rank being silently compressed.
            #
            # Every number is resolved against the **known source extents** before it is packed:
            # ONNX allows negative starts/ends (counted from the end) and any out-of-range values
            # (clamped), while the record is `u32`. Resolving here is exact because the shapes are
            # static, and it keeps the "no negative numbers in a `u32` field" rule the format
            # states. A negative step is refused by name: the runtime refuses it too, and a
            # reversal is a different index mapping, not a slice.
            #
            # G-214 的组合算子里的最后一个，也是**不能靠打包**解决的那一个：节点记录只带一条轴
            #（`p = (axis, start, end, step)`），而 ONNX 的 `Slice` 用四个 initializer 输入、每条轴
            # 一个条目。与其发明变长记录、或把秩 4 的切片挤进一条轴，翻译选择**分解**：每条轴一个
            # 节点、每个节点只点名一条轴，用中间槽串起来。不同轴上的切片彼此独立——一条轴的步长与
            # 边界不依赖另一条轴的长度——所以这条链是精确的，而且每一步都在缩小元素个数，而不是把
            # 秩悄悄压掉。
            #
            # 每个数字在打包前都对着**已知的源尺寸**解开：ONNX 允许负的 start/end（自末尾数）与任意
            # 越界值（夹取），而记录是 `u32`。因为形状是静态的，在这里解开是精确的，也维持了格式写明
            # 的"`u32` 字段里不放负数"那条规矩。负步长按名字拒绝：运行期同样拒绝，而且反转是另一种
            # 索引映射，不是切片。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            rank = len(src_shape)
            attrs = _attrs(node)

            def _int_input(slot):
                """A Slice operand the translator needs as numbers, or None when absent."""
                if len(node.input) <= slot or not node.input[slot]:
                    return None
                values = shapes.get(node.input[slot])
                if values is None:
                    raise Unsupported(f"{label}: Slice operand {slot} must be a static integer "
                                      "initializer; a computed slice of a static graph is not "
                                      "translated")
                return [int(v) for v in values]

            if "starts" in attrs:
                starts = _ints(attrs.get("starts"), [])
                ends = _ints(attrs.get("ends"), [])
                axes = _ints(attrs.get("axes"), list(range(len(starts))))
                steps = [1] * len(starts)
            else:
                starts = _int_input(1)
                ends = _int_input(2)
                if starts is None or ends is None:
                    raise Unsupported(f"{label}: Slice needs static `starts` and `ends`")
                axes = _int_input(3)
                axes = list(range(len(starts))) if axes is None else axes
                steps = _int_input(4)
                steps = [1] * len(starts) if steps is None else steps
            if not len(starts) == len(ends) == len(axes) == len(steps):
                raise Unsupported(f"{label}: starts/ends/axes/steps lengths disagree "
                                  f"({len(starts)}/{len(ends)}/{len(axes)}/{len(steps)})")
            if not starts:
                # An empty Slice cuts nothing: it is an alias, not a node.
                # 空的 Slice 什么都不切：它是别名，不是节点。
                alias_of[node.output[0]] = src
                shape_of[node.output[0]] = list(src_shape)
                continue
            current = src
            current_shape = list(src_shape)
            taken = set()
            for position, raw_axis in enumerate(axes):
                axis = raw_axis + rank if raw_axis < 0 else raw_axis
                if axis < 0 or axis >= rank:
                    raise Unsupported(f"{label}: axis {raw_axis} is outside rank {rank}")
                # ONNX names an axis of the **NCHW** tensor; the blob slices its NHWC image.
                # ONNX 的轴号指**NCHW** 张量，而 blob 切的是它的 NHWC 像。
                axis = nchw_axis_to_nhwc(axis, rank)
                if axis in taken:
                    raise Unsupported(f"{label}: axis {axis} appears twice")
                taken.add(axis)
                step = steps[position]
                if step < 1:
                    raise Unsupported(f"{label}: step {step} on axis {axis}; the record and the "
                                      "runtime both carry a non-negative step, and a reversal is "
                                      "a different index mapping")
                dim = int(src_shape[axis])
                start = starts[position]
                end = ends[position]
                if start < 0:
                    start += dim
                if end < 0:
                    end += dim
                start = max(0, min(start, dim))
                end = max(0, min(end, dim))
                length = 0 if end <= start else (end - start + step - 1) // step
                if length == 0:
                    raise Unsupported(f"{label}: axis {axis} slices to nothing "
                                      f"(start {start}, end {end}, step {step}, extent {dim})")
                last = position == len(axes) - 1
                out_name = node.output[0] if last else f"{node.output[0]}~s{position}"
                current_shape[axis] = length
                declare(out_name, list(current_shape), b"")
                nodes.append({"op": "slice", "in": current, "out": out_name,
                              "p": (axis, start, end, 0 if step == 1 else step)})
                shape_of[out_name] = list(current_shape)
                current = out_name
            continue

        if kind == "LeakyRelu":
            # `leaky_relu(x) = maximum(x, alpha * x)`, lowered into two nodes that already exist
            # rather than given a cell of its own: `alpha` is a parameter, and a kernel signature
            # carries a pointer, a length and the quantisation -- no room for a scalar. The
            # per-channel `mul` form (`p[0] == 1`) carries alpha as a constant of one element per
            # channel, which is the shape a rank-4 map already has, so nothing new is needed in
            # the blob either.
            #
            # The default 0.01 is PyTorch's, and ONNX records whatever the exporter meant; reading
            # the attribute rather than assuming it is the whole point of this branch.
            #
            # `leaky_relu(x) = maximum(x, alpha * x)`，降级成两个已有节点而不是单独给一格：
            # `alpha` 是参数，而内核签名里只有指针、长度与量化参数，放不下一个标量。每通道 `mul`
            # 形式（`p[0] == 1`）用"每通道一个元素的常量"承载 alpha，正好是 4 维特征图本来就有的
            # 形状，于是 blob 里也不需要新东西。默认 0.01 是 PyTorch 的，ONNX 记的是导出者当时的
            # 意图——读属性而不是假设它，正是这个分支的全部意义。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            channels = int(src_shape[-1])
            if channels <= 0:
                raise Unsupported(f"{label}: the last axis is {channels}")
            alpha = float(_attrs(node).get("alpha").f) if "alpha" in _attrs(node) else 0.01
            alpha_name = f"{node.name or node.output[0]}~alpha"
            declare(alpha_name, [1, 1, 1, channels],
                    np.ascontiguousarray(np.full((channels,), alpha, dtype="<f4")).tobytes())
            scaled = f"{node.output[0]}~scaled"
            declare(scaled, list(src_shape), b"")
            declare(node.output[0], list(src_shape), b"")
            nodes.append({"op": "mul", "in": src, "out": scaled, "w": alpha_name,
                          "p": (1, 0, 0, 0)})
            nodes.append({"op": "maximum", "in": src, "out": node.output[0], "w": scaled,
                          "p": (0, 0, 0, 0)})
            continue

        # `Mul(Sigmoid(base), base)` is one `silu`, not a sigmoid followed by a multiply -- and it has
        # to be folded **here**, before the generic `Mul` arm, because after the sigmoid has "ridden"
        # on the producer both operands would alias the same slot and the multiply would square the
        # sigmoid (the aliasing defect G-296's neighbourhood is full of).
        #
        # `Mul(Sigmoid(base), base)` 是一个 `silu`，不是"先 sigmoid 再乘"——而且必须在通用 `Mul` 分支
        # **之前**折掉：一旦 sigmoid"骑"到产出者上，两个操作数就会别名到同一个槽，乘法会把 sigmoid 平方
        # （G-296 附近全是这类别名缺陷）。
        if kind == "Mul" and any(operand in silu_outputs for operand in node.input):
            pair_output = next(operand for operand in node.input if operand in silu_outputs)
            base = silu_pairs(model)[pair_output]
            stamp_act(edge(base), "silu")
            alias_of[node.output[0]] = edge(base)
            shape_of[node.output[0]] = list(shape_of[edge(base)])
            continue
        if kind == "Sigmoid" and node.output[0] in silu_outputs:
            # Its value is produced by the `Mul` arm above, fused into the base tensor's producer.
            # 它的值由上面的 `Mul` 分支产出，已融进 base 张量的产出者。
            continue
        if kind in ACTIVATIONS:
            src = edge(node.input[0])
            stamp_act(src, ACTIVATIONS[kind])
            alias_of[node.output[0]] = src
            shape_of[node.output[0]] = list(shape_of[src])
            continue

        src = edge(node.input[0])

        if kind == "Conv":
            weight = weights.get(node.input[1])
            if weight is None:
                raise Unsupported(f"{label}: a non-static filter is not supported")
            bias_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
            bias = weights.get(bias_name) if bias_name else None
            attrs = _attrs(node)
            groups = int(attrs["group"].i) if "group" in attrs else 1
            strides = _ints(attrs.get("strides"), [1, 1])
            pads = _ints(attrs.get("pads"), [0, 0, 0, 0])
            kh, kw = int(weight.shape[2]), int(weight.shape[3])
            if strides[0] != strides[1] or kh != kw:
                raise Unsupported(f"{label}: only square kernels and equal strides are supported")
            if pads[0] != pads[2] or pads[1] != pads[3] or pads[0] != kh // 2 or pads[1] != kw // 2:
                raise Unsupported(f"{label}: padding {pads} is not the kernel//2 form the "
                                  "executor derives")
            src_shape = shape_of[src]
            out_c = int(weight.shape[0])
            if src_shape[3] != int(weight.shape[1]) * groups or out_c % groups:
                raise Unsupported(f"{label}: {weight.shape} does not divide the {src_shape[3]}-channel "
                                  f"input into {groups} group(s)")
            stride, pad = strides[0], pads[0]
            oh = (src_shape[1] + 2 * pad - kh) // stride + 1
            ow = (src_shape[2] + 2 * pad - kw) // stride + 1
            shape_of[node.output[0]] = [src_shape[0], oh, ow, out_c]
            declare(node.output[0], shape_of[node.output[0]], b"")
            payload = nchw_to_nhwc_payload(weight)
            declare(node.input[1], _nchw_to_nhwc(list(weight.shape)), payload.tobytes())
            if bias is not None:
                declare(bias_name, list(bias.shape), np.ascontiguousarray(bias, dtype="<f4").tobytes())
            nodes.append({"op": "conv2d", "in": src, "out": node.output[0],
                          "w": node.input[1], "b": bias_name,
                          "p": (kh, stride, pad, groups)})
            continue

        if kind == "MaxPool":
            attrs = _attrs(node)
            kernels = _ints(attrs.get("kernel_shape"), [1, 1])
            strides = _ints(attrs.get("strides"), [1, 1])
            pads = _ints(attrs.get("pads"), [0, 0, 0, 0])
            if kernels[0] != kernels[1] or strides[0] != strides[1]:
                raise Unsupported(f"{label}: only square kernels and equal strides are supported")
            if pads[0] != pads[2] or pads[1] != pads[3]:
                raise Unsupported(f"{label}: only symmetric padding is supported")
            src_shape = shape_of[src]
            k, stride, pad = kernels[0], strides[0], pads[0]
            oh = (src_shape[1] + 2 * pad - k) // stride + 1
            ow = (src_shape[2] + 2 * pad - k) // stride + 1
            shape_of[node.output[0]] = [src_shape[0], oh, ow, src_shape[3]]
            declare(node.output[0], shape_of[node.output[0]], b"")
            nodes.append({"op": "max_pool2d", "in": src, "out": node.output[0],
                          "p": (k, stride, pad, 0)})
            continue

        if kind in ("GlobalAveragePool", "ReduceMean"):
            src_shape = shape_of[src]
            shape_of[node.output[0]] = [src_shape[0], 1, 1, src_shape[3]]
            declare(node.output[0], shape_of[node.output[0]], b"")
            nodes.append({"op": "mean_hw", "in": src, "out": node.output[0]})
            continue

        if kind == "Gemm":
            weight = weights.get(node.input[1])
            if weight is None or weight.ndim != 2:
                raise Unsupported(f"{label}: a non-static or non-2-D Gemm weight is not supported")
            bias_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
            bias = weights.get(bias_name) if bias_name else None
            if int(np.prod(shape_of[src])) != int(weight.shape[1]):
                raise Unsupported(f"{label}: Gemm expects {weight.shape[1]} inputs, the tensor "
                                  f"holds {int(np.prod(shape_of[src]))}")
            shape_of[node.output[0]] = [1, 1, 1, int(weight.shape[0])]
            declare(node.output[0], shape_of[node.output[0]], b"")
            declare(node.input[1], list(weight.shape),
                    np.ascontiguousarray(weight, dtype="<f4").tobytes())
            if bias is not None:
                declare(bias_name, list(bias.shape), np.ascontiguousarray(bias, dtype="<f4").tobytes())
            nodes.append({"op": "fc", "in": src, "out": node.output[0],
                          "w": node.input[1], "b": bias_name})
            continue

        if kind in BINARY_OPS:
            lhs_name, rhs_name = node.input[0], node.input[1]
            lhs, rhs = edge(lhs_name), edge(rhs_name)
            lhs_shape, rhs_shape = shape_of.get(lhs), shape_of.get(rhs)

            # A **runtime** per-channel gate: real squeeze-and-excite computes its gate, so the
            # multiply has an (1,1,1,C) tensor against an (N,H,W,C) map and neither side is a
            # constant. The constant form below was written first and it is what made the
            # synthetic MobileNet's "SE" block not an SE block at all (gaps G-107).
            #
            # **运行时**的逐通道门：真的 squeeze-and-excite 是算出门的，所以乘法一边是
            # (1,1,1,C) 张量、另一边是 (N,H,W,C) 特征图，两侧都不是常量。下面那种常量形式是先
            # 写的，而它正是让合成 MobileNet 的"SE"块根本不是 SE 的原因（gaps G-107）。
            if kind == "Mul" and lhs_shape and rhs_shape:
                pair = None
                for feat, feat_shape, gate, gate_shape in (
                        (lhs, lhs_shape, rhs, rhs_shape), (rhs, rhs_shape, lhs, lhs_shape)):
                    if (gate_shape[:3] == [1, 1, 1] and gate_shape[3] == feat_shape[3]
                            and feat_shape[1:3] != [1, 1]):
                        pair = (feat, feat_shape, gate)
                        break
                if pair is not None:
                    feat, feat_shape, gate = pair
                    shape_of[node.output[0]] = list(feat_shape)
                    declare(node.output[0], shape_of[node.output[0]], b"")
                    nodes.append({"op": "mul", "in": feat, "out": node.output[0],
                                  "w": gate, "p": (1, 0, 0, 0)})
                    continue

            lhs_shape = shape_of[src]
            gate_name = node.input[1]
            rhs = weights.get(gate_name)
            if rhs is None:
                # A runtime right operand of the same extent: the residual connection, which is
                # `Add(feature, skip)` with both sides computed. The blob stores both as slots
                # and the binary kernel runs over the whole map.
                #
                # 等长的运行期右操作数：残差连接，`Add(feature, skip)` 两边都是算出来的。blob 把
                # 两者都存成槽，二元核在整张图上跑。
                runtime_rhs = edge(gate_name)
                if shape_of.get(runtime_rhs) == lhs_shape:
                    shape_of[node.output[0]] = list(lhs_shape)
                    declare(node.output[0], shape_of[node.output[0]], b"")
                    nodes.append({"op": NODE_OPS[kind], "in": src, "out": node.output[0],
                                  "w": runtime_rhs, "p": (0, 0, 0, 0)})
                    continue
                raise Unsupported(f"{label}: only a constant or equal-extent right operand is "
                                  "supported")
            rhs_nhwc = _nchw_to_nhwc(list(rhs.shape)) if rhs.ndim == 4 else list(rhs.shape)
            if rhs_nhwc == lhs_shape:
                payload = np.ascontiguousarray(rhs, dtype="<f4").tobytes()
                params = (0, 0, 0, 0)
            elif kind in ("Mul", "Div") and rhs.ndim == 4 and rhs_nhwc[:3] == [1, 1, 1] \
                    and rhs_nhwc[3] == lhs_shape[3]:
                # The squeeze-and-excite gate: one factor per output channel.
                payload = np.ascontiguousarray(np.transpose(rhs, (0, 2, 3, 1)),
                                               dtype="<f4").tobytes()
                params = (1, 0, 0, 0)
            else:
                raise Unsupported(f"{label}: {list(rhs.shape)} against {lhs_shape} is not a "
                                  "broadcast this executor performs")
            shape_of[node.output[0]] = list(lhs_shape)
            # Output first, then its operand: every other branch declares in that order, and a
            # slot table whose order depends on which op produced it is a needless difference
            # between two blobs that mean the same thing.
            # 先声明输出、再声明操作数：其它分支都是这个顺序。让槽表顺序取决于算子种类，只会
            # 给"意思相同的两个 blob"制造无谓的差异。
            declare(node.output[0], shape_of[node.output[0]], b"")
            declare(gate_name, rhs_nhwc, payload)
            nodes.append({"op": NODE_OPS[kind], "in": src, "out": node.output[0],
                          "w": gate_name, "p": params})
            continue

        raise Unsupported(f"{label}: op {kind} is not in the subset")

    graph_outputs = [entry.name for entry in model.graph.output]
    if len(graph_outputs) != 1:
        raise Unsupported(f"<model>: exactly one graph output is supported, found {len(graph_outputs)}")
    produced = {entry["out"] for entry in nodes}
    if edge(graph_outputs[0]) not in produced:
        raise Unsupported(f"<model>: output {graph_outputs[0]!r} is not produced by a translated node")
    if nodes[-1]["out"] != edge(graph_outputs[0]):
        raise Unsupported("<model>: a blob's output is its last node's, so the graph output must "
                          f"be produced last (it is {graph_outputs[0]!r})")
    return blobfmt.build(slots, nodes)
