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
           "Slice", "ConvTranspose", "MatMul", "Split"}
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
    # What is left is the set the project **decided not to translate**, with the reason: quantisation
    # is the post-training step's output rather than an import, a general reduce needs an axis rule
    # the format does not carry, and `LSTM` needs a sequence unrolled that this importer does not
    # write. A bare `MatMul` used to be here on the grounds that it would restate `Gemm`'s
    # bias/transB rules; that reason died when a real exported segmentation head arrived with a
    # `MatMul` whose two operands are both dynamic (gaps G-522), which `fc` cannot express at all.
    #
    # 剩下的都是项目**裁定不翻译**的，连带理由：量化是训练后步骤的产物而不是导入，通用归约需要格式
    # 并不携带的轴规则，`LSTM` 要解开一段序列而本导入器不写那种循环。裸 `MatMul` 原先在这里，理由
    # 是它会把 `Gemm` 的 bias/transB 规则重述一遍；当一份真实的导出分割头带来一个**两个操作数都是
    # 动态的** `MatMul` 时，那条理由就不成立了（gaps G-522）——那种乘积 `fc` 根本表达不了。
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
    # `Shape` produces **integer data about a tensor** rather than a value computed from it. The
    # library has a node for it (`shape`, an int32 output over an f32 operand), but this importer
    # emits blobs whose ops are the matrix's rows, and a blob would additionally have to say that
    # the one int32 slot is not a quantised activation. That is a real extension of the blob
    # vocabulary rather than a translation, so it is deferred with the reason instead of claimed.
    #
    # `Shape` 产出的是**关于张量的整数数据**，而不是从张量算出的值。本库有它的节点（`shape`，f32 操作数
    # 上的 int32 输出），但本导入器产出的是"算子是矩阵里的行"的 blob，而一个 blob 还得额外说明那个
    # int32 槽不是量化激活。那是 blob 词汇的一次真实扩展、不是一次翻译，所以带理由 defer，而不是认领。
    "Shape": "the library has a `shape` node, but a blob would also have to say that its int32 slot "
             "is not a quantised activation -- an extension of the blob vocabulary, not a translation",
}
HARD_SIGMOID_ALPHA = 1.0 / 6.0
HARD_SIGMOID_BETA = 0.5
MAX_OPSET = 20
# The only initializer families this importer accepts: float weights, integer shape constants.
# One spelling, so `initializers` and `shape_constants` cannot disagree about what 7 means.
# 本导入器只接受的两类初始化器：浮点权重与整数形状常量。只在此处写一次，
# 好让 `initializers` 与 `shape_constants` 对“7 是什么”没有第二种说法。
# Built-in ONNX TensorProto codes come from the generated L0 table. `int64` is only ONNX
# shape/constant metadata (the library has no int64 slot dtype), so it stays a local
# conversion constant.
_DTYPES = {
    "float32": blobfmt.BUILTIN_DTYPES["f32"]["onnx_code"],
    "int32": blobfmt.BUILTIN_DTYPES["i32"]["onnx_code"],
    "int64": 7,
}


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


def _fold_constant_nodes(model):
    """A `Constant` **node** is an initializer written as a node; fold it back.

    Modern exporters emit shape and weight constants this way, and treating them as unsupported
    refused a whole graph over a difference in spelling -- the defect class ADR-010 names. The fold
    is done on a copy so neither entry point can be surprised by a model it has seen before.

    现代导出器把形状与权重常量写成这种方式，而把它当不支持，会因为一种拼写差异拒绝整张图——正是
    ADR-010 点名的缺陷类。折叠在副本上做，于是两个入口都不会被"已经见过的模型"绊到。
    """
    if not any(node.op_type == "Constant" for node in model.graph.node):
        return model
    folded = type(model)()
    folded.CopyFrom(model)
    keep = []
    for node in folded.graph.node:
        if node.op_type != "Constant":
            keep.append(node)
            continue
        value = None
        for attr in node.attribute:
            if attr.name == "value":
                value = attr.t
        if value is None or len(node.output) != 1:
            raise Unsupported(f"{node.name or 'Constant'}: a Constant node needs a `value` tensor "
                              "and exactly one output")
        tensor = folded.graph.initializer.add()
        tensor.CopyFrom(value)
        tensor.name = node.output[0]
    del folded.graph.node[:]
    folded.graph.node.extend(keep)
    return folded


def _tensor_array(tensor):
    """One initializer as an `ndarray`, read exactly the way `initializers` reads it."""
    dims = [int(d) for d in tensor.dims]
    if tensor.raw_data:
        values = np.frombuffer(tensor.raw_data, dtype="<f4")
    else:
        values = np.asarray(tensor.float_data, dtype="<f4")
    return np.asarray(values, dtype=np.float32).reshape(dims)


def _tensor_store(tensor, values):
    """Write `values` back into an initializer, keeping its dims."""
    tensor.raw_data = np.ascontiguousarray(values, dtype="<f4").tobytes()
    tensor.ClearField("float_data")


def _fold_batch_norm(model):
    """Fold an inference `BatchNormalization` into the `Conv` that feeds it.

    An inference-mode `BatchNormalization` is a per-channel affine map and the `Conv` in front
    of it is an affine map too, so the pair is one `Conv` with rescaled weights and a rewritten
    bias. Folding at import time -- instead of adding a node -- is what makes a ResNet-family
    export runnable without growing the operator vocabulary: after this pass the graph holds
    only operators the blob already names.

    Every unsupported shape of the pattern is refused **by name**, because the alternative is
    not a missing feature but silently wrong numbers: a training-mode BN (several outputs), a
    producer that is not a `Conv`, a `Conv` output with a second consumer, or parameters that
    are not static all have a correct reading that this formula does not implement.

    推理态 `BatchNormalization` 折进喂它的 `Conv`：逐通道仿射映射套在另一个仿射映射上，结果
    仍是一个 `Conv`，只是权重被缩放、bias 被改写。折在导入期（而不是加节点）正是 ResNet 族
    导出无需扩算子词汇的原因——这一遍之后图里只剩 blob 已经点过名的算子。

    每一种不适用的形状都**按名拒绝**，因为替代品不是"少一个功能"而是静默错值：训练态 BN
    （多输出）、生产��不是 `Conv`、`Conv` 输出还有第二个消费者、参数不是静态——这四种都有
    一个正确的读法，而本公式不实现它。
    """
    if not any(node.op_type == "BatchNormalization" for node in model.graph.node):
        return model
    folded = type(model)()
    folded.CopyFrom(model)
    for _ in range(8):  # a chain of BNs needs several passes; 8 is far past any real graph
        inits = {tensor.name: tensor for tensor in folded.graph.initializer}
        producers = {}
        consumers = {}
        for node in folded.graph.node:
            for out in node.output:
                producers[out] = node
            for name in node.input:
                consumers.setdefault(name, []).append(node)
        keep = []
        folded_any = False
        for node in folded.graph.node:
            if node.op_type != "BatchNormalization":
                keep.append(node)
                continue
            label = node.name or node.output[0]
            if len(node.output) != 1 or len(node.input) < 5:
                raise Unsupported(f"{label}: only inference-mode BatchNormalization is folded "
                                  "(it needs one output and scale/B/mean/var operands)")
            conv = producers.get(node.input[0])
            if conv is None or conv.op_type != "Conv":
                raise Unsupported(f"{label}: BatchNormalization is only folded into a Conv, not "
                                  f"into {conv.op_type if conv is not None else 'a graph input'}")
            if len(consumers.get(conv.output[0], [])) != 1:
                raise Unsupported(f"{label}: the Conv output `{conv.output[0]}` feeds another "
                                  "node, so folding would change that node's input")
            if len(conv.input) < 2 or conv.input[1] not in inits:
                raise Unsupported(f"{label}: the Conv filter is not a static initializer")
            params = []
            for name in node.input[1:5]:
                tensor = inits.get(name)
                if tensor is None:
                    raise Unsupported(f"{label}: `{name}` is not a static initializer")
                params.append(_tensor_array(tensor))
            scale, shift, mean, var = params
            attrs = _attrs(node)
            epsilon = float(attrs["epsilon"].f) if "epsilon" in attrs else 1e-5
            gain = scale / np.sqrt(var + epsilon)
            weight = _tensor_array(inits[conv.input[1]])
            if weight.shape[0] != gain.shape[0]:
                raise Unsupported(f"{label}: {gain.shape[0]} normalisation channels against "
                                  f"{weight.shape[0]} filters")
            has_bias = len(conv.input) > 2 and bool(conv.input[2])
            bias = _tensor_array(inits[conv.input[2]]) if has_bias else np.zeros(
                weight.shape[0], dtype=np.float32)
            _tensor_store(inits[conv.input[1]], weight * gain[:, None, None, None])
            folded_bias = (bias - mean) * gain + shift
            if has_bias:
                _tensor_store(inits[conv.input[2]], folded_bias)
            else:
                name = f"{conv.output[0]}__bn_fold_bias"
                while name in inits:
                    name += "_"
                tensor = folded.graph.initializer.add()
                tensor.name = name
                tensor.data_type = inits[conv.input[1]].data_type
                tensor.dims.append(int(weight.shape[0]))
                _tensor_store(tensor, folded_bias)
                while len(conv.input) < 3:
                    conv.input.append("")
                conv.input[2] = name
            conv.output[0] = node.output[0]
            folded_any = True
        del folded.graph.node[:]
        folded.graph.node.extend(keep)
        if not folded_any:
            break
    return folded


def check(model):
    """`[(node_name, reason)]` for everything outside the subset.

    Nothing is executed and nothing is translated: this answers "will this model work
    here" without running it.
    """
    problems = []
    model = _fold_batch_norm(_fold_constant_nodes(model))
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
            if not math.isclose(low, 0.0, rel_tol=0.0, abs_tol=1e-6) or not math.isclose(
                    high, 6.0, rel_tol=0.0, abs_tol=1e-6):
                problems.append((label, f"Clip({low}, {high}) is not relu6; only (0, 6) is in the subset"))
        if node.op_type == "Gemm":
            attrs = _attrs(node)
            if not math.isclose(_scalar(attrs.get("alpha"), 1.0), 1.0, rel_tol=0.0, abs_tol=1e-6) or not math.isclose(
                    _scalar(attrs.get("beta"), 1.0), 1.0, rel_tol=0.0, abs_tol=1e-6):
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
            # `keepdims=0` is accepted as well, because it is the same arithmetic: `mean_hw` writes
            # one value per channel, and `[1, C]` and `[1, 1, 1, C]` hold those values in the same
            # order. The blob spells the result rank 4 like every other tensor in it (the importer
            # already normalises NCHW to NHWC globally), and a consumer that needs another rank
            # carries its own geometry -- `matmul` states it, `fc` reads element counts. Refusing
            # the keepdims-free spelling only made a real export's tail un-importable.
            #
            # `keepdims=0` 也接受，因为算术是同一个：`mean_hw` 每通道写一个值，而 `[1, C]` 与
            # `[1, 1, 1, C]` 装的就是那组值、顺序相同。blob 把结果拼成秩 4（导入器本来就全局
            # 做 NCHW→NHWC 归一化），需要别的秩的消费者自带几何——`matmul` 显式声明，`fc` 读元素
            # 个数。拒绝不写 keepdims 的那种拼法，只是让一份真导出的尾巴变得无法导入。
            if sorted(axis % 4 for axis in axes) != [2, 3] or keepdims not in (0, 1):
                problems.append((label, f"ReduceMean(axes={axes}, keepdims={keepdims}) is not a "
                                        "global average pool; only axes=[2,3] with keepdims 0 or 1 "
                                        "is in the subset"))
    return problems


def _nchw_to_nhwc(dims):
    n, c, h, w = dims
    return [n, h, w, c]


def _resolve_reshape(requested, source):
    """The concrete shape a **static** Reshape target asks for, or None.

    ONNX's own rule for the two special values: `0` copies that axis from the input, `-1` takes
    whatever is left. Anything else that is not positive is refused rather than guessed -- a
    reshape this function cannot read is one the importer cannot honestly place.

    ONNX 自己对两个特殊值的规则：`0` 照抄输入的该轴、`-1` 拿剩下的量。任何其它非正数一律拒绝而不是
    猜——这个函数读不出的 reshape，就是导入器无法诚实地安置的那一种。
    """
    out = []
    unknown = None
    for axis, value in enumerate(requested):
        if value == 0:
            if axis >= len(source):
                return None
            out.append(int(source[axis]))
        elif value == -1:
            if unknown is not None:
                return None
            unknown = axis
            out.append(1)
        elif value > 0:
            out.append(int(value))
        else:
            return None
    if unknown is not None:
        known = int(np.prod(out))
        total = int(np.prod(source))
        if known == 0 or total % known != 0:
            return None
        out[unknown] = total // known
    return out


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


def nchw_perm_to_nhwc(perm, rank):
    """The same permutation, spelled on the NHWC axes of the tensor the blob stores.

    A transpose names its permutation in the **NCHW** axes ONNX uses; the tensor in hand is the
    NHWC image, so both the permutation and the extents it produces have to be re-expressed. The
    element count is unchanged either way, which is why applying the raw perm to NHWC dims is
    invisible to every shape check -- it silently transposes the channel axis instead of the one
    the model asked for (found on 2026-12-11 by a `perm=(0,1,3,2)` fixture compared against ONNX
    Runtime: 0.74 of absolute disagreement on a tensor whose maximum is 1.9).

    同一个置换，按 blob 所存张量的 NHWC 轴重写。转置按 ONNX 使用的 **NCHW** 轴命名置换，而手里
    的张量是 NHWC 像，所以置换与它产生的尺寸都要重新表达。两种写法元素个数都不变，这正是把原始
    perm 用在 NHWC 尺寸上对任何形状检查都不可见的原因——它会静默地转置通道轴，而不是模型要的那
    条（2026-12-11 由一个 `perm=(0,1,3,2)` 夹具与 ONNX Runtime 对比发现：最大值为 1.9 的张量上
    相差 0.74）。
    """
    to_nhwc = [nchw_axis_to_nhwc(axis, rank) for axis in range(rank)]
    from_nhwc = [0] * rank
    for nchw_axis, nhwc_axis in enumerate(to_nhwc):
        from_nhwc[nhwc_axis] = nchw_axis
    return [to_nhwc[perm[from_nhwc[nhwc_axis]]] for nhwc_axis in range(rank)]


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


def ensure_constant_slot(name, declare, shape_of, slot_of, slots, weights):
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
        # node): its shape is the slot's recorded blob shape, already in NHWC order for rank-4
        # constants.
        # 已经是槽但没进 `shape_of`（被更早的节点声明的常量）：形状取槽记录里的 blob 形状；
        # rank-4 常量在那里已经是 NHWC 顺序。
        return list(slots[slot_of[name]][1])

    array = weights.get(name)
    if array is None:
        raise Unsupported(f"the constant {name!r} is neither a slot nor an initializer")
    rank4 = np.asarray(array).ndim == 4
    if rank4:
        # A rank-4 constant is a **feature map**, and every tensor this importer writes is NHWC.
        # Declaring it in ONNX order kept every shape check happy and changed the arithmetic: a
        # segment head's skip constant made `concat` refuse the block when the image was not
        # square, and on a square image it concatenated permuted bytes and answered 2.7e-01 off
        # (measured, G-735). The product/add branches have permuted their rank-4 constants all
        # along; this path was the one that did not.
        #
        # rank-4 常量是一张**特征图**，而本导入器写出的每个张量都是 NHWC。按 ONNX 顺序声明它会让
        # 每个形状检查都通过而算术改变：分割头的 skip 常量在图像不是正方形时让 `concat` 整块被拒，
        # 正方形时则拼接了置换过的字节、答出 2.7e-01 的偏差（实测，G-735）。乘积/加法分支一直在
        # 置换自己的 rank-4 常量，只有这条路径没有。
        dims = _nchw_to_nhwc([int(d) for d in np.asarray(array).shape])
        payload = nchw_to_nhwc_payload(np.asarray(array, dtype=np.float32)).tobytes()
    else:
        dims = [int(d) for d in np.asarray(array).shape]
        payload = np.ascontiguousarray(array, dtype="<f4").tobytes()
    declare(name, dims, payload)
    shape_of[name] = dims
    return dims


def translate(model):
    """ONNX model -> v2 blob bytes. Raises `Unsupported`, naming the node."""
    model = _fold_batch_norm(_fold_constant_nodes(model))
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
    # Who produced each tensor, by ONNX op type. Needed by the rank-changing `Reshape` guard below:
    # a reshape's meaning is defined in ONNX's own layout, and the importer converts NCHW to NHWC
    # for the operators that care -- so the same bytes flattened after a conversion are a different
    # tensor. Failing closed is the only honest option; the remedy (make the layout explicit with a
    # `Transpose` before the `view`) is named in the message.
    #
    # 每个张量由哪种 ONNX 算子产出。下面的"改秩 Reshape"守卫需要它：reshape 的含义是在 ONNX 自己的
    # 布局里定义的，而导入器对在意布局的算子做了 NCHW→NHWC 转换——所以转换之后同样的字节摊开是另一个
    # 张量。失败关闭（fail closed）是唯一诚实的做法；补救办法（在 `view` 之前用 `Transpose` 把布局
    # 写明）写在消息里。
    producer = {}
    producer_node = {}
    for entry in model.graph.node:
        for name in entry.output:
            producer[name] = entry.op_type
            producer_node[name] = entry
    layout_converted = {"Conv", "ConvTranspose", "MaxPool", "GlobalAveragePool", "ReduceMean"}
    # Tensors whose NHWC order the model itself has stated -- the outputs of a `(0, 2, 3, 1)`
    # transpose. A rank-changing `Reshape` on one of these flattens the same order the model meant,
    # so the guard below accepts it; a reshape straight off a converted producer does not, because
    # then only this importer knows the order and the model's meaning is the NCHW one (G-524).
    #
    # 模型自己**说明过** NHWC 顺序的张量——`(0, 2, 3, 1)` 转置的输出。对其一做改秩 `Reshape`，摊开
    # 的顺序就是模型的本意，所以下面的闸接受它；而直接接在被转换算子的产出上则不行，因为那时只有
    # 本导入器知道那个顺序、模型的意思是 NCHW 那个（G-524）。
    layout_declared: set = set()

    # A 2-D transpose whose only job is to feed a product is folded into that product's
    # `transpose_b` flag, so the node itself must not be emitted: it would be a node the reader has
    # to run for no result anyone reads, and over a *reshaped view* it is one the reader cannot run
    # at all (gaps G-524). Computing the set up front is what makes the skip possible at emit time,
    # because the product comes after the transpose in the graph.
    #
    # 只为喂乘积而存在的 2 维转置会被折进那个乘积的 `transpose_b` 标志，所以那个节点本身不能再发出：
    # 它会让读取器为一个没人读的结果跑一次，而作用在**改秩视图**上时更是读取器根本跑不了的那种
    # （gaps G-524）。提前算好这个集合，才能在发射时跳过它——因为乘积在图上位于转置之后。
    folded_into_product = set()
    for entry in model.graph.node:
        if entry.op_type != "MatMul":
            continue
        for name in entry.input:
            maker = producer_node.get(name)
            if maker is None or maker.op_type != "Transpose":
                continue
            perm = _attrs(maker).get("perm")
            perm = [int(v) for v in perm.ints] if perm is not None else []
            if perm == [1, 0]:
                folded_into_product.add(name)
    silu_outputs = set(silu_pairs(model))
    nodes = []          # {"op": <OP key>, "in"/"out"/"w"/"b": names, "p": tuple, "act": key}

    def declare(name, dims, payload):
        if name in slot_of:
            raise Unsupported(f"<model>: tensor {name!r} is produced twice")
        slot_of[name] = len(slots)
        slots.append((name, dims, payload))

    def declare_constant(name, dims, payload):
        """Declare a constant, or reuse the slot if a previous node already named it.

        A constant is not *produced* by anything, so several nodes naming it is normal rather than
        an error -- the decode's grid constant feeds four subtractions. The dims are compared
        instead of assumed because a slot that is reused must hold the same layout for every use.

        常量不是被谁**生产**的，所以被多个节点点名是常态而不是错误——解码里的网格常量被四次减法
        用到。尺寸要比较而不是假定：复用的槽对每种用途都必须装同一种布局。
        """
        if name in slot_of:
            existing = list(slots[slot_of[name]][1])
            if existing != list(dims):
                raise Unsupported(f"<model>: the constant {name!r} is named twice, as "
                                  f"{existing} and as {list(dims)} -- a shared slot holds one "
                                  "layout")
            return
        declare(name, dims, payload)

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
    # A symbolic **batch** is what an exporter writes when it was not told a fixed batch size, and
    # it is the one dynamic dimension with a reading that is both true and useful here: every graph
    # this library builds is single-sample (`batch` is not a field the format carries), so `N`
    # becomes 1. A symbolic *spatial* dimension is still refused -- shapes are graph properties,
    # and inferring one would be the dynamic-shape feature this library deliberately does not have.
    # 符号化的**批次**维是导出器在没被告知固定 batch 时写下的，而它在这里恰好只有一种读法既诚实又
    # 有用：本库构建的每张图都是单样本的（格式里没有 `batch` 字段），所以 `N` 读作 1。符号化的
    # **空间**维仍然拒绝——形状是图的属性，去推断它等于引入本库刻意不做的动态形状。
    dims = []
    for index, axis in enumerate(source.type.tensor_type.shape.dim):
        if axis.dim_param:
            if index != 0:
                names = ("N", "H", "W", "C")
                raise Unsupported(
                    f"{source.name}: symbolic {names[index] if index < len(names) else index} is not "
                    f"supported -- shapes are graph properties here, and only the batch axis has a "
                    f"reading that does not invent one"
                )
            dims.append(1)
            continue
        dims.append(axis.dim_value)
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
                # Resolved **before** the element count is compared: a `-1` axis is part of the
                # target's spelling and not part of its size, and comparing `prod` on the raw list
                # counted it as a -1 extent (a real export's `view(k, -1)` came out as 8 * -1 = -8).
                #
                # 元素个数比较**之前**先解析：`-1` 是目标形状的拼法而不是它的尺寸，直接在原始表上算
                # `prod` 会把它当成 -1 的尺寸（一份真导出的 `view(k, -1)` 被算成 8 * -1 = -8）。
                resolved = _resolve_reshape(requested, shape_of[src])
                if resolved is None:
                    raise Unsupported(f"{label}: Reshape target {requested} is not a static shape "
                                      "this importer can resolve")
                after = int(np.prod(resolved))
                before = int(np.prod(shape_of[src]))
                if after != before:
                    raise Unsupported(f"{label}: Reshape changes the element count ({before} -> "
                                      f"{after}); only shape-only reshapes are dropped")
                # A reshape that **changes the rank** stays an alias for its *bytes* -- the blob has
                # one slot per tensor and no second view of them -- but its **shape** is recorded as
                # the reshape asked, because that is the truth about the tensor. A consumer that
                # cannot derive the geometry from a slot (the mask product, whose slot still says
                # rank 4) reads it from `shape_of` and carries it in the node's parameters, which is
                # how `conv2d` already says what it means. Materialising the view instead would need
                # a `copy` op code the format does not have.
                #
                # 改秩的 reshape 在**字节**上仍是别名——blob 是每个张量一个槽、没有第二个视图——但它的
                # **形状**按 reshape 的要求记下来，因为那才是这个张量的真相。无法从槽推出几何的消费者
                # （mask 乘积，它的槽还说秩 4）从 `shape_of` 读、并把几何带在节点参数里，这正是 `conv2d`
                # 已有的"节点说出它的意思"。物化视图则需要一个格式里没有的 `copy` 操作码。
                if (len(resolved) != len(shape_of[src])
                        and producer.get(src) in layout_converted
                        and node.input[0] not in layout_declared):
                    raise Unsupported(
                        f"{label}: a rank-changing Reshape after {producer.get(src)} would flatten a "
                        "tensor whose layout this importer has already converted (NCHW -> NHWC), so "
                        "the reshape's meaning would change. Make the layout explicit before the "
                        "view -- e.g. `x.permute(0, 2, 3, 1).reshape(...)` -- and the same graph "
                        "becomes expressible")
                shape_of[node.output[0]] = list(resolved)
                alias_of[node.output[0]] = src
                continue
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
            operands = [edge(name) for name in node.input]
            if len(operands) < 2:
                raise Unsupported(f"{label}: {len(operands)} input(s) -- a concat needs two")

            def concat_operand_dims(name):
                """The operand's extent in the blob's layout (NHWC), or a refusal.

                操作数在 blob 布局（NHWC）下的尺寸，否则拒绝。
                """
                if name in shape_of:
                    return list(shape_of[name])
                # A constant never goes through `declare`, so `shape_of` has no entry for it until
                # the helper below declares one -- and that helper now declares a rank-4 constant
                # already permuted, so its answer is in the blob's layout like every other
                # operand's. The permutation used to live here, which left the **slot** in ONNX
                # order while the dims returned to this branch were NHWC: the two disagreed and
                # `concat` refused the node (G-735).
                # 常量不走 `declare`，所以在下面的助手为它声明槽之前 `shape_of` 里没有它——而那个
                # 助手现在声明 rank-4 常量时已经置换过，所以它的答案和其它操作数一样是 blob 的布局。
                # 置换原先住在这里，于是**槽**是 ONNX 顺序、返回给本分支的 dims 是 NHWC：两者对不上，
                # `concat` 拒掉了那个节点（G-735）。
                return list(ensure_constant_slot(name, declare, shape_of, slot_of, slots, weights))

            src_shape = concat_operand_dims(operands[0])
            rank = len(src_shape)
            axis = int(_attrs(node).get("axis").i) if "axis" in _attrs(node) else 0
            if axis < 0:
                axis += rank
            if axis < 0 or axis >= rank:
                raise Unsupported(f"{label}: axis {axis} is outside rank {rank}")
            # ONNX names an axis of the **NCHW** tensor; `shape_of` holds the NHWC image, so the
            # axis has to be mapped before it is used to grow an extent. Unmapped, a channel
            # concat (ONNX axis 1) grows the *height* instead, and the next conv asks for
            # 16 channels from an 8-channel input -- which is how this was found.
            # ONNX 的轴号指 **NCHW** 张量，而 `shape_of` 装的是 NHWC 像，所以用它改维度之前必须先
            # 映射。不映射时，通道拼接（ONNX 的轴 1）长的是**高**，紧接着的 conv 就会向一个 8 通道
            # 输入要 16 通道——这个缺陷就是这么暴露的。
            axis = nchw_axis_to_nhwc(axis, rank)
            # A variadic concat is folded into a binary chain. The earlier version refused it,
            # on the grounds that folding changes the association order -- that argument holds
            # for a non-associative operator (subtract, divide) but not here: concatenation is
            # associative, `cat([cat([a,b]),c]) == cat([a,cat([b,c])])` element for element,
            # along an axis that every link of the chain carries in `p[0]`. The cost is real and
            # is the reason the refusal existed: each link materialises an intermediate slot
            # that a variadic kernel would not need. The detector's SPPF concat has four
            # operands, so refusing would have meant the operator is unimplemented for real
            # graphs, not merely unimplemented for wide ones.
            #
            # 多输入 concat 折成二元链。上一版按名字拒绝，理由是"折链会悄悄改变结合顺序"——
            # 这个理由对**非结合**算子（减法、除法）成立，对拼接不成立：拼接是结合的，
            # `cat([cat([a,b]),c]) == cat([a,cat([b,c])])` 逐元素相等，而链上每一环都把轴带在
            # `p[0]` 里。代价是真实的，也正是当初拒绝的理由：每一环都要多物化一个中间槽，多变
            # 量核不需要。但检测头的 SPPF concat 有四个操作数，拒绝它等于"这个算子在真图上
            # 没实现"，而不只是"对宽的没实现"。
            accumulator = operands[0]
            accumulator_dims = list(src_shape)
            for position, operand in enumerate(operands[1:], start=1):
                operand_dims = concat_operand_dims(operand)
                if len(operand_dims) != rank:
                    raise Unsupported(f"{label}: operand {position} has rank "
                                      f"{len(operand_dims)}, rank {rank} expected")
                for axis_index in range(rank):
                    if axis_index == axis:
                        continue
                    if operand_dims[axis_index] != accumulator_dims[axis_index]:
                        raise Unsupported(
                            f"{label}: operand {position} has extent "
                            f"{operand_dims[axis_index]} on axis {axis_index} where the "
                            f"accumulated tensor has {accumulator_dims[axis_index]}; only the "
                            "concatenated axis may differ")
                is_last = position == len(operands) - 1
                out_name = node.output[0] if is_last else \
                    f"{node.output[0]}__concat{position}"
                out_dims = list(accumulator_dims)
                out_dims[axis] += operand_dims[axis]
                declare(out_name, out_dims, b"")
                shape_of[out_name] = out_dims
                nodes.append({"op": "concat", "in": accumulator, "out": out_name, "w": operand,
                              "p": (axis, 0, 0, 0)})
                accumulator = out_name
                accumulator_dims = out_dims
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
            if node.output[0] in folded_into_product:
                src = edge(node.input[0])
                alias_of[node.output[0]] = src
                shape_of[node.output[0]] = list(shape_of[src])
                continue
            src = edge(node.input[0])
            # The **immediate** operand's declared shape, not the aliased source's: a rank-changing
            # `Reshape` records what the tensor it names is, while `edge()` walks back to the bytes.
            # Reading the aliased shape made a transposed rank-2 view look like rank 4, and the
            # permutation was then refused -- correctly, for the wrong question.
            #
            # 取**紧邻操作数**声明的形状，而不是别名源的：改秩的 `Reshape` 记下的是它命名的那个张量
            # 是什么，而 `edge()` 走回到字节。读别名源的形状，会让被转置的秩 2 视图看起来像秩 4，
            # 于是排列被拒——拒得对，但问的是错的问题。
            src_shape = shape_of.get(node.input[0]) or shape_of.get(src)
            if not src_shape:
                raise Unsupported(f"{label}: the input shape is not known")
            rank = len(src_shape)
            if kind == "Transpose":
                perm = _attrs(node).get("perm")
                perm = [int(v) for v in perm.ints] if perm is not None else list(range(rank))[::-1]
                if sorted(perm) != list(range(rank)):
                    raise Unsupported(f"{label}: perm {perm} is not a permutation of rank {rank}")
                # A rank-4 `(0, 2, 3, 1)` transpose is the model **declaring** NCHW->NHWC, which is
                # the layout the blob already stores. It is therefore an identity here, not an
                # arithmetic step: emitting it would permute bytes that are already in that order,
                # and the graph would run to completion with every downstream number wrong -- the
                # failure a shape check cannot see, because the permuted rank-4 shape is legal.
                # The rank-2 view of this tensor is stated by the product's own `(m, k, n)` record,
                # so nothing needs materialising.
                #
                # 秩 4 的 `(0, 2, 3, 1)` 转置是模型在**声明** NCHW->NHWC，而这正是 blob 已经存着的
                # 布局。所以它在这里是恒等，不是一步算术：照发一个节点会把已经按这个顺序排好的字节
                # 再置换一次，图照样跑完、而下游每个数都是错的——形状检查看不见这种失败，因为置换后
                # 的秩 4 形状是合法的。这张张量的秩 2 视图由乘积自己的 `(m, k, n)` 记录说明，不需要
                # 落地。
                if len(src_shape) == 4 and perm == [0, 2, 3, 1]:
                    alias_of[node.output[0]] = src
                    shape_of[node.output[0]] = list(src_shape)
                    layout_declared.add(node.output[0])
                    continue
                # The perm indexes the **NCHW** axes ONNX names, and the tensor in hand is the
                # NHWC image: the permutation has to be re-expressed on NHWC axes before it is
                # packed, or it transposes the channel axis instead of the one the model asked
                # for -- with the element count unchanged, so no shape check can see it.
                # perm 索引的是 ONNX 命名的 **NCHW** 轴，而手里的张量是 NHWC 像：必须先把置换按
                # NHWC 轴重新表达再打包，否则转置的是通道轴而不是模型要的那一条——而元素个数不变，
                # 任何形状检查都看不见。
                perm = nchw_perm_to_nhwc(perm, rank)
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
            if not math.isclose(value, 0.0, rel_tol=0.0, abs_tol=1e-6):
                raise Unsupported(f"{label}: only a zero fill is expressible -- the record has no "
                                  "value field, and folding a constant into the pad would change "
                                  "which side of the operator owns it")
            # ONNX names the axes of the **NCHW** tensor and the blob stores the NHWC image, so
            # both the packed pairs and the declared extents have to be moved onto NHWC axes.
            # Applying them in NCHW order is invisible while every pad is symmetric -- which is
            # what the committed fixtures happened to be -- and shifts the halo by one axis as
            # soon as one is not (found 2026-12-11 against ONNX Runtime).
            #
            # ONNX 的轴号指 **NCHW** 张量，而 blob 存的是 NHWC 像，所以打包的对与声明的尺寸都要搬到
            # NHWC 轴上。每一条填充都对称时按 NCHW 顺序处理是不可见的——既有的夹具恰好都是这样——
            # 而一旦有一条不对称，整个 halo 就偏了一个轴（2026-12-11 对照 ONNX Runtime 发现）。
            before = [0] * rank
            after = [0] * rank
            for axis in range(rank):
                nhwc = nchw_axis_to_nhwc(axis, rank)
                before[nhwc] = pads[axis]
                after[nhwc] = pads[rank + axis]
            packed = tuple(((before[a] & 0xFFFF) << 16) | (after[a] & 0xFFFF)
                           for a in range(min(rank, 4)))
            out_dims = [src_shape[a] + before[a] + after[a] for a in range(rank)]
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
            # ONNX names an axis of the **NCHW** tensor and the runtime normalises the axis of the
            # NHWC image the blob stores, so `axis=1` (the channel axis, which is what a softmax
            # before a box decode means) is axis 3 here. Unmapped it normalises the *height* -- and
            # this is the third place that maps an ONNX axis onto this layout, after layer-norm and
            # slice, each of which was found the same way: by a real model. It was found here by the
            # detector's DFL head, whose softmax over four bins disagreed with ONNX Runtime by 0.24
            # while the four `Slice` nodes feeding it agreed to 5e-7.
            #
            # ONNX 的轴号指**NCHW** 张量，而运行期归一化的是 blob 所存 NHWC 像的轴，所以 `axis=1`
            # （通道轴，也就是框解码前那次 softmax 的意思）在这里是轴 3。不映射时它归一化的是
            # **高**——这是继层归一化与切片之后第三处把 ONNX 轴映射到本布局的代码，每一处都是用
            # 真模型发现的：这里是检测头的 DFL，它对四个箱的 softmax 与 ONNX Runtime 差 0.24，而
            # 喂给它的四个 `Slice` 节点与它差 5e-7。
            axis = nchw_axis_to_nhwc(axis, len(src_shape))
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
            # Two modes are translated, and each is pinned to the **one** coordinate rule whose
            # arithmetic the runtime implements. `nearest` needs `asymmetric` + `floor` (the
            # integer `src = (dst * in) / out`); `linear` needs `half_pixel`, which is
            # `(x + 0.5) * in / out - 0.5` and is what `F.interpolate(align_corners=False)` exports.
            # Accepting either mode under the other rule would be the HardSigmoid mistake again: a
            # graph that looks right and computes other numbers.
            #
            # 翻译两种模式，每一种都钉在运行期真正实现了的**那一条**坐标规则上。`nearest` 要
            # `asymmetric` + `floor`（整数 `src = (dst * in) / out`）；`linear` 要 `half_pixel`，即
            # `(x + 0.5) * in / out - 0.5`，也正是 `F.interpolate(align_corners=False)` 导出的东西。
            # 把任一模式放到另一条规则下接受，就是 HardSigmoid 那个错的重演：图看着对，算出来是别的数。
            if mode not in ("nearest", "linear"):
                raise Unsupported(f"{label}: mode={mode}; the runtime operator implements nearest "
                                  "(asymmetric/floor) and linear (half_pixel)")
            if mode == "nearest" and coord != "asymmetric":
                raise Unsupported(f"{label}: coordinate_transformation_mode={coord}; the runtime's "
                                  "nearest index rule is `src = (dst * in) / out`, which is ONNX's "
                                  "'asymmetric' with nearest_mode='floor' -- half_pixel picks a "
                                  "different source pixel and would compute other numbers")
            if mode == "nearest" and nearest != "floor":
                raise Unsupported(f"{label}: nearest_mode={nearest}; only 'floor' matches "
                                  "`src = (dst * in) / out`")
            if mode == "linear" and coord != "half_pixel":
                raise Unsupported(f"{label}: mode=linear with coordinate_transformation_mode="
                                  f"{coord}; the runtime's linear rule is half_pixel (the "
                                  f"align_corners=False export) and nothing else")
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
                          "p": (1 if mode == "linear" else 0, packed, 0, 0)})
            shape_of[node.output[0]] = nhwc
            continue

        if kind == "Split":
            # Two equal halves along one axis, and nothing else. That is the shape YOLOv8's C2f
            # block asks for (it halves the channel axis and concatenates the halves back), and it
            # is the only split whose output count `infr_graph_node` can carry -- `outputs` is a
            # row cell, so a graph operator's answer width is fixed in the table rather than in the
            # node. An unequal split is refused with its own message instead of being rounded to
            # halves.
            #
            # 两条轴上的两个相等的半，别的都不接受。那正是 YOLOv8 的 C2f 块要的形状（把通道轴对半切开、
            # 再把两半拼回去），也是 `infr_graph_node` 唯一能携带输出个数的切分——`outputs` 是表里的一格，
            # 于是一个图算子的答案宽度钉在表里而不是节点里。不相等的切分会被单独报出来，而不是被四舍五入
            # 成两半。
            src = edge(node.input[0])
            src_shape = shape_of.get(src)
            if not src_shape or len(src_shape) != 4:
                raise Unsupported(f"{label}: only rank-4 NHWC splits are translated")
            attrs = _attrs(node)
            axis = int(attrs["axis"].i) if "axis" in attrs else 0
            nhwc_axis = nchw_axis_to_nhwc(axis, 4)
            if len(node.output) != 2:
                raise Unsupported(f"{label}: {len(node.output)} outputs; the runtime operator "
                                  "produces two equal halves")
            if len(node.input) > 1 and node.input[1]:
                sizes = shapes.get(node.input[1])
                halves = [int(v) for v in sizes] if sizes is not None else None
                if halves is None or len(halves) != 2 or halves[0] != halves[1]:
                    raise Unsupported(f"{label}: an explicit `split` input must name two equal "
                                      "halves; the runtime operator has no unequal form")
            extent = src_shape[nhwc_axis]
            if extent % 2 != 0:
                raise Unsupported(f"{label}: axis {nhwc_axis} has extent {extent}, which does not "
                                  "halve")
            for half in range(2):
                out_shape = list(src_shape)
                out_shape[nhwc_axis] = extent // 2
                shape_of[node.output[half]] = out_shape
                declare(node.output[half], out_shape, b"")
            nodes.append({"op": "split", "inputs": [src], "outputs": list(node.output),
                          "p": (nhwc_axis, 0, 0, 0)})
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
            # Slots are declared **produced before named**: the operator's own outputs, then the
            # constants it reads. This branch used to write the constant first, which made a
            # different slot order from every other branch; nothing depended on the order, which is
            # exactly why the difference survived -- two blobs that mean the same thing differed in
            # their bytes for no reason. The self-test that pinned the old order now pins the rule.
            #
            # 槽按**先产出、后点名**的顺序声明：算子自己的输出，然后它读的常量。这个分支原本先写常量，
            # 于是槽序与其它每个分支都不同；没有任何东西依赖这个顺序，而这也正是它活下来的原因——两个
            # 意思相同的 blob 在字节上无理由地不同。原先钉住旧顺序的自检，现在钉的是那条规则。
            scaled = f"{node.output[0]}~scaled"
            declare(scaled, list(src_shape), b"")
            declare(node.output[0], list(src_shape), b"")
            declare(alpha_name, [1, 1, 1, channels],
                    np.ascontiguousarray(np.full((channels,), alpha, dtype="<f4")).tobytes())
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
            dilations = _ints(attrs.get("dilations"), [1, 1])
            if dilations[0] != dilations[1]:
                raise Unsupported(f"{label}: dilations={dilations}; the blob's convolution carries "
                                  "one spacing for both axes")
            reach_h = ((kh - 1) * dilations[0]) + 1
            reach_w = ((kw - 1) * dilations[1]) + 1
            # Same-padding is `reach // 2`, not `filter // 2`: a 3x3 window at spacing 2 reaches
            # five pixels, and its same-padding is two.
            #
            # 同值填充是 `reach // 2` 而不是 `filter // 2`：3x3 的窗口在间隔 2 时覆盖五个像素，
            # 它的同值填充是 2。
            if (pads[0] != pads[2] or pads[1] != pads[3] or pads[0] != reach_h // 2
                    or pads[1] != reach_w // 2):
                raise Unsupported(f"{label}: padding {pads} is not the reach//2 form the "
                                  "executor derives")
            src_shape = shape_of[src]
            out_c = int(weight.shape[0])
            if src_shape[3] != int(weight.shape[1]) * groups or out_c % groups:
                raise Unsupported(f"{label}: {weight.shape} does not divide the {src_shape[3]}-channel "
                                  f"input into {groups} group(s)")
            # The runtime's `conv2d` promises dense (group 1) and depthwise (one group per input
            # channel); a general grouping is expressible but not promised, and it says so by
            # returning UNSUPPORTED at load time -- after the image exists, with no name attached.
            # Refusing here instead is the same refusal said while there is still a node to name.
            #
            # 运行期的 `conv2d` 承诺稠密（1 组）与深度（每个输入通道一组）；一般分组可以表达但
            # 没有承诺，它靠装载时返回 UNSUPPORTED 说这句话——而那时映像已经存在、名字已经没有了。
            # 改在这里拒绝，是同一句拒绝在还有节点可以点名的时候说出来。
            if groups != 1 and groups != src_shape[3]:
                raise Unsupported(f"{label}: group={groups} over a {src_shape[3]}-channel input; "
                                  "only dense and depthwise convolutions are promised, so a "
                                  "general grouping is refused rather than approximated")
            stride, pad = strides[0], pads[0]
            # A dilated window reaches `(k - 1) * d + 1` pixels while the filter still holds `k`
            # taps, so the extent is computed from the reach and not from the filter.
            #
            # 扩张窗口覆盖 `(k - 1) * d + 1` 个像素，而滤波器里仍然只有 `k` 个抽头，所以范围
            # 按这个跨度算，不按滤波器长度算。
            oh = (src_shape[1] + 2 * pad - reach_h) // stride + 1
            ow = (src_shape[2] + 2 * pad - reach_w) // stride + 1
            shape_of[node.output[0]] = [src_shape[0], oh, ow, out_c]
            declare(node.output[0], shape_of[node.output[0]], b"")
            # A weight may be **shared** by several conv nodes -- the detector's DFL head runs
            # the same expectation conv on each of the four sides, so its initializer is named by
            # four nodes. The record refers to operands by index, so one slot serves all four;
            # declaring it again would read as "this tensor is produced twice", which is what the
            # first version of this branch did. The dims are compared rather than assumed,
            # because the slot holds NHWC permuted bytes and a tensor that is also used as a raw
            # operand elsewhere would mean the two uses want different layouts.
            #
            # 权重可以**被共享**——检测头的 DFL 对四侧跑同一个期望卷积，那个 initializer 被四个
            # 节点点名。记录按**下标**引用操作数，所以一个槽服务四个节点；再声明一次会被读成"这个
            # 张量被生产了两次"，第一版分支正是这样。尺寸要比较而不是假定：槽里装的是 NHWC 置换后
            # 的字节，而同一个张量若在别处被当作裸操作数使用，两种用途要的布局就不同了。
            weight_dims = _nchw_to_nhwc(list(weight.shape))
            if node.input[1] in slot_of:
                shared_dims = list(slots[slot_of[node.input[1]]][1])
                if shared_dims != weight_dims:
                    raise Unsupported(f"{label}: the weight {node.input[1]!r} is shared with a "
                                      f"slot of shape {shared_dims}, {weight_dims} expected")
            else:
                declare(node.input[1], weight_dims, nchw_to_nhwc_payload(weight).tobytes())
            if bias is not None and bias_name not in slot_of:
                declare(bias_name, list(bias.shape), np.ascontiguousarray(bias, dtype="<f4").tobytes())
            nodes.append({"op": "conv2d", "in": src, "out": node.output[0],
                          "w": node.input[1], "b": bias_name,
                          "p": (kh, stride, pad, groups), "dil": (dilations[0], dilations[1])})
            continue

        if kind == "ConvTranspose":
            weight = weights.get(node.input[1])
            if weight is None:
                raise Unsupported(f"{label}: a non-static filter is not supported")
            bias_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
            bias = weights.get(bias_name) if bias_name else None
            attrs = _attrs(node)
            groups = int(attrs["group"].i) if "group" in attrs else 1
            dilations = _ints(attrs.get("dilations"), [1, 1])
            strides = _ints(attrs.get("strides"), [1, 1])
            pads = _ints(attrs.get("pads"), [0, 0, 0, 0])
            output_padding = _ints(attrs.get("output_padding"), [0, 0])
            declared = _ints(attrs.get("kernel_shape"), [])
            # Four refusals, each with the reason the runtime is what it is. They are refusals
            # rather than silent approximations because every one of them would produce a tensor of
            # the right shape holding the wrong numbers -- the failure mode this importer's whole
            # `HardSigmoid`/`Resize` history is about.
            #
            # 四条拒绝，各自带上"运行期为什么是那样"的理由。它们是拒绝而不是悄悄近似，因为其中任何
            # 一条都会产出形状正确、数字错误的张量——正是本导入器 `HardSigmoid`/`Resize` 那段历史的
            # 全部教训。
            if groups != 1:
                raise Unsupported(f"{label}: group={groups}; the runtime's transpose convolution is "
                                  "one filter over the whole input")
            if dilations != [1, 1]:
                raise Unsupported(f"{label}: dilations={dilations}; the runtime's tap pattern is the "
                                  "filter's own size")
            if "auto_pad" in attrs and attrs["auto_pad"].s.decode() != "NOTSET":
                raise Unsupported(f"{label}: auto_pad={attrs['auto_pad'].s.decode()}; only explicit "
                                  "`pads` are translated, because the runtime derives nothing")
            if output_padding != [0, 0]:
                raise Unsupported(f"{label}: output_padding={output_padding}; the runtime's geometry "
                                  "is `(in - 1) * stride + kernel - pad_top - pad_bottom` and has no "
                                  "cell for extents the filter itself does not produce")
            kh, kw = int(weight.shape[2]), int(weight.shape[3])
            if declared and declared != [kh, kw]:
                raise Unsupported(f"{label}: kernel_shape={declared} disagrees with the filter "
                                  f"{list(weight.shape)}")
            src_shape = shape_of[src]
            if int(weight.shape[0]) != src_shape[3]:
                raise Unsupported(f"{label}: a filter of {list(weight.shape)} does not consume the "
                                  f"{src_shape[3]}-channel input")
            out_c = int(weight.shape[1])
            oh = (src_shape[1] - 1) * strides[0] + kh - pads[0] - pads[2]
            ow = (src_shape[2] - 1) * strides[1] + kw - pads[1] - pads[3]
            if oh <= 0 or ow <= 0:
                raise Unsupported(f"{label}: pads {pads} remove more than the filter produces "
                                  f"({oh}x{ow})")
            shape_of[node.output[0]] = [src_shape[0], oh, ow, out_c]
            declare(node.output[0], shape_of[node.output[0]], b"")
            # ONNX stores a transpose convolution's filter as **IOHW** (input channels first) while
            # the runtime, like the TFLite importer, reads **OHWI**. The permutation is (1,2,3,0)
            # and it is deliberately not the forward convolution's (0,2,3,1): sharing one helper
            # between the two would mean one of them is transposed the other's way, and the result
            # would be a plausible image rather than an error.
            #
            # ONNX 把转置卷积的滤波器存成 **IOHW**（输入通道在前），而运行期与 TFLite 导入器一样读
            # **OHWI**。置换是 (1,2,3,0)，而且刻意**不**复用前向卷积的 (0,2,3,1)：两者共用一个辅助
            # 函数，就等于其中一个按另一个的方式转了置，结果会是一张看起来合理的图而不是一个错误。
            ohwi = np.ascontiguousarray(weight.transpose(1, 2, 3, 0), dtype="<f4")
            weight_dims = [out_c, kh, kw, int(weight.shape[0])]
            if node.input[1] in slot_of:
                shared_dims = list(slots[slot_of[node.input[1]]][1])
                if shared_dims != weight_dims:
                    raise Unsupported(f"{label}: the filter {node.input[1]!r} is shared with a slot "
                                      f"of shape {shared_dims}, {weight_dims} expected")
            else:
                declare(node.input[1], weight_dims, ohwi.tobytes())
            if bias is not None and bias_name not in slot_of:
                declare(bias_name, list(bias.shape), np.ascontiguousarray(bias, dtype="<f4").tobytes())
            # The four parameter words pack the geometry in pairs, which is the layout the C reader
            # decodes (`p[0]` kernel, `p[1]` stride, `p[2]` top/bottom, `p[3]` left/right). Written
            # from the reader's side rather than from memory, because top and bottom swapped is a
            # one-pixel shift that no shape check can see.
            #
            # 四个参数字把几何按对打包，这正是 C 读取器解码的布局（`p[0]` 核、`p[1]` 步长、`p[2]`
            # 上下、`p[3]` 左右）。按读取器那一侧写，而不是凭记忆写：上下交换是一次一像素的平移，
            # 任何形状检查都看不见。
            nodes.append({"op": "transpose_conv", "in": src, "out": node.output[0],
                          "w": node.input[1], "b": bias_name,
                          "p": ((kh << 16) | kw, (strides[0] << 16) | strides[1],
                                (pads[0] << 16) | pads[2], (pads[1] << 16) | pads[3])})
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

        if kind == "MatMul":
            # A product whose second operand is **not** a static weight -- the case `fc` cannot
            # express, because `fc` reads one `[out][in]` matrix the graph was built around while
            # this node's operands are both produced by other nodes. A rank-changing `Reshape`
            # upstream has already been materialised into its own slot by the passthrough branch,
            # so both operands arrive here as rank-2 shapes the blob can point at.
            #
            # 第二操作数**不是**静态权重的乘积——`fc` 表达不了的那种：`fc` 读的是图围绕它搭起来的
            # 一个 `[out][in]` 矩阵，而这个节点的两个操作数都由其它节点产出。上游那个改秩的
            # `Reshape` 已经由直穿分支物化成自己的槽，所以两个操作数到这里时都是 blob 能指的秩 2 形状。
            lhs_name, rhs_name = node.input[0], node.input[1]

            def operand_dims(name):
                """A MatMul operand is either produced by a node or is a constant initializer."""
                if name in shape_of:
                    return list(shape_of[name])
                value = weights.get(name)
                return list(value.shape) if value is not None else None

            def operand_slot(name):
                """Declare a constant operand as its own slot; a produced one already has a name."""
                if name in shape_of:
                    return edge(name)
                value = weights[name]
                shape_of[name] = list(value.shape)
                declare_constant(name, list(value.shape),
                                 np.ascontiguousarray(value, dtype="<f4").tobytes())
                return name

            # The fold happens **before** the rank and extent checks, because it changes which tensor
            # the second operand *is*: `A @ B.t()` has a rank-2 `B`, and the transpose wrapping it is
            # the only reason the expression looks rank-4 on one side.
            #
            # 折叠发生在**秩与尺寸检查之前**，因为它改变了第二操作数**是**哪个张量：`A @ B.t()` 的
            # `B` 是秩 2 的，外面那层转置只是让这个表达式在某一侧看起来像秩 4。
            transpose_b = 0
            folded = producer_node.get(rhs_name)
            if folded is not None and folded.op_type == "Transpose":
                perm = _attrs(folded).get("perm")
                perm = [int(v) for v in perm.ints] if perm is not None else []
                if perm == [1, 0]:
                    rhs_name = folded.input[0]
                    transpose_b = 1
            a_dims = operand_dims(lhs_name)
            b_dims = operand_dims(rhs_name)
            if a_dims is None or b_dims is None:
                raise Unsupported(f"{label}: a MatMul operand is neither produced nor a constant")
            if len(a_dims) != 2 or len(b_dims) != 2:
                raise Unsupported(f"{label}: only a rank-2 MatMul is supported, got {a_dims} x {b_dims}")
            # The reduction axis sits first in `[K, N]` and last in `[N, K]`, and which one this is
            # depends on whether a transpose was folded a few lines up.
            #
            # 归约轴在 `[K, N]` 里排第一、在 `[N, K]` 里排最后，而这里是哪一种取决于上面几行有没有
            # 折掉一层转置。
            reduction = int(b_dims[1] if transpose_b else b_dims[0])
            if a_dims[1] != reduction:
                raise Unsupported(f"{label}: the reduction extents disagree ({a_dims} x {b_dims}, "
                                  f"transpose_b={transpose_b})")
            out_dims = [int(a_dims[0]), int(b_dims[0] if transpose_b else b_dims[1])]
            shape_of[node.output[0]] = list(out_dims)
            declare(node.output[0], list(out_dims), b"")
            a_slot = operand_slot(lhs_name)
            b_slot = operand_slot(rhs_name)
            # The geometry travels in the node's four words, because one operand's slot still carries
            # the rank the `Reshape` above it did not change on disk. `p = (m, k, n, transpose_b)`.
            #
            # 几何放在节点的四个字里，因为其中一个操作数的槽还带着上游 `Reshape` 在盘上没有改掉的秩。
            # `p = (m, k, n, transpose_b)`。
            nodes.append({"op": "matmul", "inputs": [a_slot, b_slot],
                          "outputs": [node.output[0]],
                          "p": (int(a_dims[0]), int(a_dims[1]),
                                int(b_dims[0] if transpose_b else b_dims[1]), transpose_b)})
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

            lhs_shape = shape_of.get(src)
            if lhs_shape is None:
                # A constant on the **left**: torch folds the decode's meshgrid term (`grid + 0.5`)
                # into an initializer, so `centre - side` arrives with the constant first and the
                # computed tensor second. Only the right side was handled below, and until the
                # left was too, a real detector died on a `KeyError` naming an initializer -- a
                # name that is not a node at all, which is what made it look like a graph defect.
                #
                # 常量在**左边**：torch 把解码里的网格项（`grid + 0.5`）折进 initializer，于是
                # `centre - side` 到达时常量在前、算出来的张量在后。下面只处理了右边，左边没处理，
                # 于是真检测器死在一个指向 initializer 的 `KeyError` 上——那个名字根本不是节点，这
                # 也正是它看起来像图缺陷的原因。
                if src not in weights:
                    raise Unsupported(f"{label}: the left operand {src!r} is not a known tensor")
                array = np.asarray(weights[src], dtype=np.float32)
                if array.ndim == 4:
                    lhs_shape = _nchw_to_nhwc(list(array.shape))
                    left_payload = nchw_to_nhwc_payload(array).tobytes()
                else:
                    lhs_shape = list(array.shape)
                    left_payload = np.ascontiguousarray(array, dtype="<f4").tobytes()
                shape_of[src] = lhs_shape
                declare_constant(src, lhs_shape, left_payload)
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
                # Equal extents say nothing about the **order** of the elements: the blob's tensor
                # is NHWC and the initializer is NCHW, so a rank-4 constant has to be permuted
                # here exactly like the gate case below. Storing it unpermuted keeps every shape
                # check happy and changes the arithmetic, which is the worst combination.
                #
                # 尺寸相等并不说明元素的**顺序**：blob 的张量是 NHWC、initializer 是 NCHW，所以
                # rank-4 常量在这里必须和下面的门控分支一样做置换。不置换则所有形状检查都通过、算术
                # 却变了，这是最糟的组合。
                if rhs.ndim == 4:
                    payload = nchw_to_nhwc_payload(rhs).tobytes()
                else:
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
            declare_constant(gate_name, rhs_nhwc, payload)
            nodes.append({"op": NODE_OPS[kind], "in": src, "out": node.output[0],
                          "w": gate_name, "p": params})
            continue

        raise Unsupported(f"{label}: op {kind} is not in the subset")

    # Every graph output is **declared** by a trailing `output` node, in the model's order. This is
    # the general form of "the answer is these slots": a detector answers with `boxes` *and*
    # `scores`, and the older rule (a blob's output is its last node's) can only ever say one of
    # them. A single-output model gets the same treatment, so there is one rule rather than two --
    # and the declaration changes nothing about the arithmetic (G-304).
    #
    # 每个图输出都由末尾一个 `output` 节点**声明**，顺序与模型一致。这是"答案是这些槽"的一般形式：检测器的
    # 答案是 `boxes` **和** `scores`，而旧规则（blob 的输出就是最后一个节点的输出）永远只能说其中一个。
    # 单输出模型走同一条路，于是只有一条规则而不是两条——而这次声明不改变任何算术（G-304）。
    graph_outputs = [entry.name for entry in model.graph.output]
    # Both spellings, for the same reason the trailing comparison below reads both: a node that
    # needs two operands writes `outputs`, and a `produced` set built from `out` alone would have
    # called that node's result unproduced.
    #
    # 两种写法都认，理由与下面那处末尾比较相同：需要两个操作数的节点写的是 `outputs`，而只用 `out`
    # 构造的 `produced` 集合会把那个节点的结果说成"没有生产者"。
    produced = set()
    for entry in nodes:
        if "outputs" in entry:
            produced.update(entry["outputs"])
        elif entry.get("out") is not None:
            produced.add(entry["out"])
    declared = []
    for name in graph_outputs:
        resolved = edge(name)
        if resolved not in produced:
            raise Unsupported(f"<model>: output {name!r} is not produced by a translated node")
        declared.append(resolved)
    # The declaration is written **only where the old rule cannot say the same thing**, so every
    # blob this importer wrote before today keeps its exact bytes. The old rule is "the answer is
    # the last node's outputs"; when that list is already what the model answers with, a
    # declaration would be a second spelling of one sentence. It is needed exactly when the model
    # answers with something the last node does not -- `boxes` *and* `scores` from a graph whose
    # last node produces only `boxes`.
    #
    # 声明**只在旧规则说不出同一句话的地方**写，于是本导入器今天之前写下的每个 blob 都保持逐字节
    # 不变。旧规则是"答案是最后一个节点的输出"；当那张表已经就是模型的答案时，声明只是同一句话的
    # 第二种写法。它恰好在模型答出最后一个节点没有的东西时才需要——图的最后一个节点只产出
    # `boxes`，而模型答的是 `boxes` **和** `scores`。
    # The last node's outputs, read in **either** spelling. Most branches here write the v2/v3
    # form (`out`), so a comparison that only looked at an `outputs` key silently found an empty
    # list and appended a declaration to every graph -- which turns a byte-identical promise into a
    # version bump on all of them.
    #
    # 最后一个节点的输出，**两种写法**都要认。这里多数分支写的是 v2/v3 形式（`out`），所以只看
    # `outputs` 键的比较会静悄悄地读到空表、给每张图都加上声明——把"逐字节不变"的承诺变成所有 blob
    # 的一次版本升级。
    last = nodes[-1]
    last_outputs = list(last["outputs"]) if "outputs" in last else (
        [last["out"]] if last.get("out") is not None else [])
    # A graph with a node written in the **wide** spelling (`inputs`/`outputs`, which a two-operand
    # product needs) has to be written with the wide record even when its answer is one tensor.
    # `blobfmt.encode_node` translates the old spelling up, so only the version choice changes --
    # and every graph without such a node keeps the bytes it had.
    #
    # 带**宽**写法节点（`inputs`/`outputs`，两操作数的乘积需要它）的图，即便答案只有一个张量，也必须
    # 用宽记录写出。`blobfmt.encode_node` 会把旧写法向上翻译，所以变的只有版本选择——而没有这种节点的
    # 图逐字节不变。
    wide = any("inputs" in entry for entry in nodes)
    # A dilated convolution needs the v6 record even when everything else would fit v2, and a
    # graph that has neither stays on the narrow record -- byte for byte as before.
    #
    # 扩张卷积即便其余部分都装得进 v2，也需要 v6 记录；两者都没有的图继续用窄记录——字节与
    # 从前完全一致。
    spaced = any(tuple(entry.get("dil", (1, 1))) != (1, 1) for entry in nodes)
    if declared == last_outputs and not wide and not spaced:
        return blobfmt.build(slots, nodes)
    # A declaration names two or more slots and produces none, which the v2/v3 record cannot say:
    # it has exactly one `out` field. The wide record exists for this, and a graph that needs it
    # is a graph whose answer is wider than one tensor.
    #
    # 声明点名两个以上槽、自己不产出任何槽，v2/v3 记录说不出这件事：它只有一个 `out` 字段。宽
    # 记录正是为这个存在的，而需要它的图就是"答案宽于一个张量"的图。
    nodes.append({"op": "output", "inputs": declared})
    # The version describes the file, so it is decided by what the nodes ended up carrying: a
    # graph with no dilated convolution is still written as v5, byte for byte as before.
    #
    # 版本描述的是文件，所以由节点实际携带的东西决定：没有扩张卷积的图仍然写成 v5，字节与从前
    # 完全一致。
    version = blobfmt.VERSION_V6 if spaced else blobfmt.VERSION_V5
    return blobfmt.build(slots, nodes, version=version)


def _selftest():
    """Prove the one dynamic dimension this importer reads, and the one it refuses.

    Found by a real model: `onnx/models`' `resnet18-v1-7.onnx` declares its input as `['N', 3, 224,
    224]`, and reading `dim_value` turned that `N` into 0 -- which made every downstream shape a
    zero, so the graph failed at `Gemm` with "expects 512 inputs, the tensor holds 0". A symbolic
    batch has exactly one honest reading here (single sample, because the format carries no batch
    field); a symbolic spatial dimension still has none.

    由一份真模型发现：`onnx/models` 的 `resnet18-v1-7.onnx` 把输入声明为 `['N', 3, 224, 224]`，
    而读 `dim_value` 把那个 `N` 变成 0——于是下游每个形状都是零，图在 `Gemm` 上报
    "expects 512 inputs, the tensor holds 0"。符号化批次在这里恰好只有一种诚实读法（单样本，因为
    格式里没有 batch 字段）；符号化的空间维仍然一种都没有。
    """
    import numpy as np
    import onnx
    from onnx import helper, TensorProto

    failures = 0

    def build(input_dims, weight_shape=(4, 3, 1, 1)):
        weight = np.arange(np.prod(weight_shape), dtype="<f4").reshape(weight_shape)
        bias = np.zeros((weight_shape[0],), dtype="<f4")
        graph = helper.make_graph(
            [helper.make_node("Conv", ["data", "w", "b"], ["y"],
                              kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1])],
            "symbolic-batch",
            [helper.make_tensor_value_info(
                "data", TensorProto.FLOAT,
                list(input_dims))],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
            [helper.make_tensor("w", TensorProto.FLOAT, list(weight.shape), weight.flatten().tolist()),
             helper.make_tensor("b", TensorProto.FLOAT, list(bias.shape), bias.flatten().tolist())],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        return model

    symbolic = build(["N", 3, 8, 8])
    try:
        blob = translate(symbolic)
        ok = isinstance(blob, (bytes, bytearray)) and blob[:4] == b"INFR"
        print(f"[onnx_subset:selftest] {'PASS' if ok else 'FAIL'} a symbolic batch reads as one sample")
        failures += 0 if ok else 1
    except Unsupported as exc:
        failures += 1
        print(f"[onnx_subset:selftest] FAIL a symbolic batch was refused: {exc}")

    for axes, label in ((("N", "H", "W", "C"), "every axis"), ((1, "H", 8, 3), "one spatial axis")):
        model = build(list(axes))
        try:
            translate(model)
            failures += 1
            print(f"[onnx_subset:selftest] FAIL a symbolic spatial dimension ({label}) was accepted")
        except Unsupported:
            print(f"[onnx_subset:selftest] PASS a symbolic spatial dimension ({label}) is refused")

    print(f"[onnx_subset:selftest] {'OK' if not failures else 'FAIL'} ({failures} failure(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    import sys as _sys

    if "--selftest" in _sys.argv:
        _sys.exit(_selftest())
    print("usage: onnx_subset.py --selftest", file=_sys.stderr)
    _sys.exit(2)
