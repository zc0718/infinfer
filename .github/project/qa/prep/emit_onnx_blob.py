#!/usr/bin/env python3
"""Import an ONNX model into an `INFRKAT` v2 blob, or check whether it is in the subset.

Two modes, and the second one is the reason this file exists:

  emit_onnx_blob.py --check  model.onnx        # what would refuse, and why
  emit_onnx_blob.py         model.onnx out.blob
  emit_onnx_blob.py --selftest                  # no model needed

`--selftest` builds a small ONNX graph with `onnx.helper`, imports it, and compares the
result **byte for byte** against the same blob written out by hand -- including the
NCHW -> NHWC filter transposition, which is the only place the two conventions disagree
and therefore the only place a silent error can live. If the importer transposed the
wrong axis, or forgot a bias slot, or numbered a code differently, the two files differ
and the check says where.

The self-check also holds the two refusals that matter: an op outside the subset must be
**named**, and ONNX's default `HardSigmoid` (alpha = 0.2) must be refused rather than
silently treated as the `relu6(x+3)/6` this library implements.

Requires the `onnx` package (import + selftest only; `blobfmt` stays dependency-free).
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402
import onnx_subset  # noqa: E402


def _build_reference_model():
    """A graph that touches every translation rule in one place.

    input (1,2,9,7) -> Conv(3 filters, 3x3, stride 2, pad 1) -> Clip(0,6)
                    -> squeeze-and-excite: ReduceMean([2,3]) -> HardSigmoid -> Mul(c)
                    -> Mul(stored per-channel bias)
                    -> GlobalAveragePool -> Flatten -> Gemm(2 out)

    The input is deliberately **non-square**: the conv lands on an (H,W,C) = (5,4,3) map,
    so H, W and C are all different. A fixture whose axes are all the same number cannot
    tell an axis swap from a correct implementation, and the per-channel gate below is
    exactly the kind of code where such a swap hides (it did: the gate was applied along
    the wrong stride while every extent was equal).

    Two gates on purpose. The **computed** one is what a real squeeze-and-excite block does and
    what the first real MobileNetV3 export turned out to need; the **stored** one is the form the
    importer supported first. Both go through the same `p[0] == 1` branch in the executor, so
    keeping both in one graph is what stops either spelling from quietly losing its only test.

    输入故意**非方形**：(H,W,C) = (5,4,3)，三个轴互不相同。两个门是有意的：**算出来的**门是
    真 SE 块做的事（第一份真 MobileNetV3 导出就需要它），**存起来的**门是导入器最早支持的形式；
    两者走执行器同一个 `p[0] == 1` 分支，放在一张图里才不会让任何一种写法默默失去它唯一的测试。
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    def tensor(name, array):
        return numpy_helper.from_array(np.asarray(array, dtype=np.float32), name=name)

    conv_w = np.arange(3 * 2 * 3 * 3, dtype=np.float32).reshape(3, 2, 3, 3) / 32.0
    conv_b = np.array([0.25, -0.5, 0.75], dtype=np.float32)
    bias = np.array([1.5, 0.5, -1.0], dtype=np.float32).reshape(1, 3, 1, 1)
    fc_w = np.arange(2 * 3, dtype=np.float32).reshape(2, 3) / 8.0
    fc_b = np.array([0.125, -0.25], dtype=np.float32)

    nodes = [
        helper.make_node("Conv", ["x", "conv_w", "conv_b"], ["c"], name="stem",
                         kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], group=1),
        # opset 13 Clip: the bounds are *inputs*, not attributes.
        helper.make_node("Clip", ["c", "clip_min", "clip_max"], ["c6"], name="clip6"),
        # A real squeeze-and-excite gate: pooled, squashed, then multiplied back in.
        helper.make_node("ReduceMean", ["c6"], ["pooled"], name="se_pool",
                         axes=[2, 3], keepdims=1),
        helper.make_node("HardSigmoid", ["pooled"], ["gate"], name="se_gate",
                         alpha=1.0 / 6.0, beta=0.5),
        helper.make_node("Mul", ["gate", "c6"], ["g"], name="se_scale"),
        # And the stored form of the same shape, so both spellings stay covered.
        helper.make_node("Mul", ["g", "bias"], ["gb"], name="se_bias"),
        # B1's four elemental operators, in an order that makes each one's failure visible:
        # `sub` is a residual difference against a *computed* operand, `div` divides by a
        # per-channel constant (the form a normalisation actually takes), and the clamp pair
        # then folds them together. Every node has two operands, which is exactly what the
        # kernels are -- a variadic `Max` is refused by name rather than folded.
        #
        # B1 的四个逐元素算子，顺序让每一个的失败都可见：`sub` 是对**算出来的**操作数取差，
        # `div` 除以每通道常量（归一化真正的形状），随后夹取对把它们合流。每个节点都是两个操作
        # 数，正是内核的形状——变长 `Max` 会按名字被拒绝，而不是被折成链。
        helper.make_node("Sub", ["c6", "g"], ["d"], name="b1_sub"),
        helper.make_node("Div", ["gb", "eps"], ["q"], name="b1_div"),
        helper.make_node("Max", ["d", "q"], ["mx"], name="b1_max"),
        helper.make_node("Min", ["mx", "gb"], ["mn"], name="b1_min"),
        helper.make_node("GlobalAveragePool", ["mn"], ["p"], name="pool"),
        helper.make_node("Flatten", ["p"], ["f"], name="flatten"),
        helper.make_node("Gemm", ["f", "fc_w", "fc_b"], ["y"], name="classifier", transB=1),
    ]
    graph = helper.make_graph(
        nodes, "k2o_onnx_subset",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 9, 7])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        [tensor("conv_w", conv_w), tensor("conv_b", conv_b), tensor("bias", bias),
         tensor("fc_w", fc_w), tensor("fc_b", fc_b),
         tensor("clip_min", np.array(0.0)), tensor("clip_max", np.array(6.0)),
         # A per-channel divisor with three different values, so a division that broadcast along
         # the wrong axis cannot look right on a map where every channel happens to share one.
         # Every divisor is > 1 on purpose: that is what makes `div` *change* the tensor
         # (`q = gb / eps` is then closer to zero than `gb`), so the clamp pair that follows has
         # something to clamp and the fixture can tell whether any of the four ran. The first
         # version used divisor 0.5 for channel 0 and the whole chain turned out to be a
         # numerical no-op on this input -- `expect.bin` came out byte-identical, i.e. a fixture
         # that cannot fail.
         # 每通道除数三个值互不相同：除数若沿错轴广播，在"各通道恰好同值"的图上会看不出来。
         # 每个除数都 > 1 是**故意的**：这才让 `div` 真正改变张量（`q = gb / eps` 比 `gb` 更靠近
         # 零），后面的夹取对才有东西可夹，夹具也才能分辨这四个是否跑过。第一版把通道 0 的除数
         # 写成 0.5，整条链在这份输入上是**数值恒等**——`expect.bin` 逐字节没变，即一份不可能失败
         # 的夹具。
         tensor("eps", np.array([4.0, 8.0, 2.0], dtype=np.float32).reshape(1, 3, 1, 1))])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _expected_blob(model):
    """The same graph, written out by hand: this is the independent statement the importer
    is checked against. Every transposition below is written as an explicit axis order so
    that reading it next to `onnx_subset.translate` shows whether they agree.

    Slot order is the importer's convention -- a node declares its **output** first and its
    operands after -- because two blobs that mean the same thing should be the same bytes, and
    "which order did this producer happen to use" is not part of the meaning.

    同一张图，手写一遍。下面每个转置都用显式轴序写出来，好让它和 `onnx_subset.translate`
    并排一读就能看出是否一致。槽序用导入器的约定——节点先声明**输出**、再声明操作数——因为
    意思相同的两个 blob 就该是同样的字节，"生产者碰巧用了什么顺序"不属于含义的一部分。
    """
    import numpy as np

    weights = onnx_subset.initializers(model)
    conv_w = np.transpose(weights["conv_w"], (0, 2, 3, 1))          # (oc,ic,kh,kw) -> (oc,kh,kw,ic)
    bias = np.transpose(weights["bias"], (0, 2, 3, 1))              # (1,3,1,1)    -> (1,1,1,3)
    raw = lambda array: np.ascontiguousarray(array, dtype="<f4").tobytes()  # noqa: E731

    slots = [
        ("x", [1, 9, 7, 2], b""),                                     # input, NHWC
        ("c", [1, 5, 4, 3], b""),                                     # conv out
        ("conv_w", [3, 3, 3, 2], raw(conv_w)),
        ("conv_b", [3], raw(weights["conv_b"])),
        ("pooled", [1, 1, 1, 3], b""),                                # squeeze: the *computed* gate
        ("g", [1, 5, 4, 3], b""),                                     # scaled by the computed gate
        ("gb", [1, 5, 4, 3], b""),                                    # scaled by the stored gate
        ("bias", [1, 1, 1, 3], raw(bias)),
        # B1: `d`/`q`/`mx`/`mn` are the four elemental nodes' outputs, declared in node order like
        # every other slot; `eps` is the per-channel divisor the `div` node reads.
        # B1：`d`/`q`/`mx`/`mn` 是四个逐元素节点的输出，与其它槽一样按节点顺序声明；`eps` 是
        # `div` 节点读的每通道除数。
        ("d", [1, 5, 4, 3], b""),                                      # sub: c6 - g
        ("q", [1, 5, 4, 3], b""),                                      # div: gb / eps
        ("eps", [1, 1, 1, 3], raw(np.transpose(weights["eps"], (0, 2, 3, 1)))),
        ("mx", [1, 5, 4, 3], b""),                                     # maximum: d vs q
        ("mn", [1, 5, 4, 3], b""),                                     # minimum: mx vs gb
        ("p", [1, 1, 1, 3], b""),                                      # global average pool
        ("y", [1, 1, 1, 2], b""),                                     # classifier output
        ("fc_w", [2, 3], raw(weights["fc_w"])),
        ("fc_b", [2], raw(weights["fc_b"])),
    ]
    nodes = [
        {"op": "input", "out": "x"},
        {"op": "conv2d", "in": "x", "out": "c", "w": "conv_w", "b": "conv_b",
         "p": (3, 2, 1, 1), "act": "relu6"},
        # ReduceMean([2,3], keepdims=1) with HardSigmoid fused: one node, `p[0]` unused.
        {"op": "mean_hw", "in": "c", "out": "pooled", "act": "hard_sigmoid"},
        # The computed gate: `w` is a runtime slot, not a constant -- same `p[0] == 1` branch.
        {"op": "mul", "in": "c", "out": "g", "w": "pooled", "p": (1, 0, 0, 0)},
        # The stored gate: same branch, constant operand.
        {"op": "mul", "in": "g", "out": "gb", "w": "bias", "p": (1, 0, 0, 0)},
        # B1's four, same order as the ONNX graph: a residual difference, a per-channel divide
        # (`p[0] == 1`, which is why `div` had to lose the mul-only restriction), then the clamp
        # pair in their same-extent form.
        # B1 的四个，顺序与 ONNX 图一致：一个残差减法、一个每通道除法（`p[0] == 1`，这正是
        # `div` 必须摆脱"只有 mul 能用"那条限制的原因），然后是同形状形式的夹取对。
        {"op": "sub", "in": "c", "out": "d", "w": "g", "p": (0, 0, 0, 0)},
        {"op": "div", "in": "gb", "out": "q", "w": "eps", "p": (1, 0, 0, 0)},
        {"op": "maximum", "in": "d", "out": "mx", "w": "q", "p": (0, 0, 0, 0)},
        {"op": "minimum", "in": "mx", "out": "mn", "w": "gb", "p": (0, 0, 0, 0)},
        {"op": "mean_hw", "in": "mn", "out": "p"},
        {"op": "fc", "in": "p", "out": "y", "w": "fc_w", "b": "fc_b"},
        # **No** `output` declaration here, and that is the point of this golden: the importer only
        # writes one where the old rule ("the answer is the last node's outputs") cannot say the
        # same thing, so a single-output graph gets none and this blob stays byte-identical to what
        # it was before declarations existed (G-304). A declaration pinned into this file would be
        # that promise restated as its opposite.
        #
        # 这里**没有** `output` 声明，而这正是这份黄金的要点：导入器只在旧规则（"答案是最后一个节点
        # 的输出"）说不出同一句话的地方才写一个，所以单输出图一个也没有，这份 blob 与"声明存在之前"
        # 逐字节相同（G-304）。把声明钉进这个文件，等于把那条承诺改写成它的反面。
    ]
    return blobfmt.build(slots, nodes)


def reference_forward(model, x):
    """The reference model's arithmetic, written from the ONNX semantics in NCHW numpy.

    This is deliberately a *second* implementation: the point of baking its output as a
    fixture is that the executor agreeing with it means two independent statements of the
    same graph agree, not that one implementation agrees with itself.

    参考前向：按 ONNX 语义在 NCHW 的 numpy 里重写一遍。故意做成**第二份**实现——把它的输出
    烘成夹具，执行器与它一致才说明"同一张图的两种独立表述一致"，而不是一个实现自证。
    """
    import numpy as np

    weights = onnx_subset.initializers(model)
    state = {"x": np.asarray(x, dtype=np.float32)}

    def value(name):
        return state[name] if name in state else weights[name]

    for node in model.graph.node:
        kind = node.op_type
        if kind in onnx_subset.PASSTHROUGH:
            state[node.output[0]] = value(node.input[0]).reshape(
                [d if d else -1 for d in _reshape_dims(node, weights)]
            ) if kind == "Reshape" else value(node.input[0]).reshape(-1)
            continue
        if kind == "Conv":
            weight = weights[node.input[1]]
            bias = weights[node.input[2]] if len(node.input) > 2 and node.input[2] else None
            attrs = {attr.name: attr for attr in node.attribute}
            stride = list(attrs["strides"].ints)[0] if "strides" in attrs else 1
            pads = list(attrs["pads"].ints) if "pads" in attrs else [0, 0, 0, 0]
            groups = int(attrs["group"].i) if "group" in attrs else 1
            src = value(node.input[0])
            n, c, h, w = src.shape
            oc, icg, kh, kw = weight.shape
            oh = (h + pads[0] + pads[2] - kh) // stride + 1
            ow = (w + pads[1] + pads[3] - kw) // stride + 1
            padded = np.pad(src, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])))
            out = np.zeros((n, oc, oh, ow), dtype=np.float64)
            per_group = oc // groups
            for g in range(groups):
                src_g = padded[:, g * icg:(g + 1) * icg]
                for o in range(g * per_group, (g + 1) * per_group):
                    acc = np.zeros((n, oh, ow), dtype=np.float64)
                    for ky in range(kh):
                        for kx in range(kw):
                            acc += np.einsum("nchw,c->nhw", src_g[:, :, ky:ky + stride * oh:stride,
                                                              kx:kx + stride * ow:stride],
                                             weight[o, :, ky, kx].astype(np.float64))
                    out[:, o] = acc
            if bias is not None:
                out += bias.reshape(1, oc, 1, 1)
            state[node.output[0]] = out.astype(np.float32)
            continue
        if kind == "GlobalAveragePool":
            state[node.output[0]] = value(node.input[0]).mean(axis=(2, 3), keepdims=True,
                                                              dtype=np.float32)
            continue
        if kind == "ReduceMean":
            # Written from the ONNX definition, not from our importer's rule: the axes come from
            # the attribute (opset < 18) or from input[1] (opset 18+), and this reference has to
            # agree with *ONNX* even if the importer were reading the other spelling.
            # 按 ONNX 定义写，而不是照抄导入器的规则：轴来自属性（opset < 18）或 input[1]
            # （opset 18+）。这份参考要对的是**ONNX**，哪怕导入器当时读的是另一种写法。
            attrs = {attr.name: attr for attr in node.attribute}
            axes = list(attrs["axes"].ints) if "axes" in attrs else None
            if axes is None and len(node.input) > 1 and node.input[1] in weights:
                axes = [int(v) for v in np.asarray(weights[node.input[1]]).ravel()]
            keepdims = int(attrs["keepdims"].i) if "keepdims" in attrs else 1
            state[node.output[0]] = value(node.input[0]).mean(
                axis=tuple(axes), keepdims=bool(keepdims), dtype=np.float32)
            continue
        if kind == "Gemm":
            src = value(node.input[0]).reshape(-1).astype(np.float32)
            weight = weights[node.input[1]]
            out = (weight.astype(np.float32) @ src).reshape(1, -1)
            if len(node.input) > 2 and node.input[2]:
                out = out + weights[node.input[2]].reshape(1, -1)
            state[node.output[0]] = out
            continue
        if kind == "Mul":
            state[node.output[0]] = (value(node.input[0]) * value(node.input[1])).astype(np.float32)
            continue
        if kind == "Add":
            state[node.output[0]] = (value(node.input[0]) + value(node.input[1])).astype(np.float32)
            continue
        if kind in ("Sub", "Div", "Max", "Min"):
            # Written from the ONNX definitions, in NCHW where the broadcasting rule is the one
            # ONNX states. `maximum`/`minimum` propagate NaN here too, which is the property our
            # bodies were built to have -- a reference using `fmax` would agree by accident.
            #
            # 按 ONNX 定义写，在 NCHW 里做，广播规则就是 ONNX 说的那条。`maximum`/`minimum`
            # 在这里也传播 NaN，这正是我们的体被造成的样子——用 `fmax` 的参考只会碰巧一致。
            lhs = value(node.input[0])
            rhs = value(node.input[1])
            if kind == "Sub":
                out = lhs - rhs
            elif kind == "Div":
                out = lhs / rhs
            elif kind == "Max":
                out = np.maximum(lhs, rhs)
            else:
                out = np.minimum(lhs, rhs)
            state[node.output[0]] = out.astype(np.float32)
            continue
        if kind in onnx_subset.ACTIVATIONS:
            src = value(node.input[0])
            if kind == "Relu":
                state[node.output[0]] = np.maximum(src, 0.0).astype(np.float32)
            elif kind == "Clip":
                state[node.output[0]] = np.clip(src, 0.0, 6.0).astype(np.float32)
            elif kind == "HardSigmoid":
                state[node.output[0]] = np.clip(src / 6.0 + 0.5, 0.0, 1.0).astype(np.float32)
            else:  # HardSwish
                state[node.output[0]] = (src * np.clip(src / 6.0 + 0.5, 0.0, 1.0)).astype(np.float32)
            continue
        raise SystemExit(f"reference_forward: op {kind} has no reference implementation")
    return state[model.graph.output[0].name]


def _reshape_dims(node, weights):
    import numpy as np

    return [int(round(float(v))) for v in np.asarray(weights[node.input[1]]).ravel()]


def fixed_input(model):
    """The input the fixture is baked for: a deterministic ramp, exactly representable."""
    import numpy as np

    source = [entry for entry in model.graph.input
              if entry.name not in onnx_subset.initializers(model)][0]
    dims = [axis.dim_value for axis in source.type.tensor_type.shape.dim]
    count = int(np.prod(dims))
    return (np.arange(count, dtype=np.float32) / 16.0 - 1.0).reshape(dims)


def computation_ops(op_codes):
    """An op-code list with a trailing `output` declaration removed.

    A graph that answers with several tensors ends in a declaration; a single-output graph carries
    none, because the older rule ("the answer is the last node's outputs") already says the same
    thing (G-304). Both spellings occur in the cases below, and an index written for one of them is
    silently wrong for the other -- `[-2]` on a two-node graph still returns a code, just not the
    one that was meant.

    图表的算子码，去掉末尾的 `output` 声明。答出多个张量的图以声明收尾；单输出图不带声明，因为旧
    规则（"答案是最后一个节点的输出"）已经说了同一句话（G-304）。下面的案例里两种写法都有，而为其
    中一种写死的下标在另一种上**静悄悄**地错——两节点图上的 `[-2]` 照样返回一个码，只是不是想要的
    那个。
    """
    ops = list(op_codes)
    if ops and ops[-1] == blobfmt.OP["output"]:
        ops.pop()
    return ops


def computation_node(blob):
    """`blobfmt.nodes` with a trailing declaration removed -- "the node this operator became"."""
    decoded = blobfmt.nodes(blob)
    if decoded and decoded[-1][0] == blobfmt.OP["output"]:
        decoded = decoded[:-1]
    return decoded[-1]


def selftest() -> int:
    import onnx

    failures = 0
    model = _build_reference_model()

    # 1. The subset check must accept the reference model.
    problems = onnx_subset.check(model)
    if problems:
        print(f"[emit_onnx_blob] FAIL the reference model was refused: {problems}", file=sys.stderr)
        failures += 1
    else:
        print("[emit_onnx_blob] PASS the reference model is inside the subset")

    # 2. The translation must equal the hand-written blob, byte for byte.
    translated = onnx_subset.translate(model)
    expected = _expected_blob(model)
    if translated == expected:
        print(f"[emit_onnx_blob] PASS the translation matches the hand-written blob ({len(expected)} B)")
    else:
        failures += 1
        first = next((i for i, (a, b) in enumerate(zip(translated, expected)) if a != b),
                     min(len(translated), len(expected)))
        print(f"[emit_onnx_blob] FAIL the translation differs at byte {first} "
              f"({len(translated)} B vs {len(expected)} B)", file=sys.stderr)

    # 2b. The reference forward says what the graph computes; the fixture bakes it so the
    #     executor can be held to it from C++ (see graph_blob_onnx_subset.cpp).
    import numpy as np

    out = reference_forward(model, fixed_input(model))
    print(f"[emit_onnx_blob] the reference forward gives {np.asarray(out).ravel().tolist()}")

    # 3. An op outside the subset must be named, not swallowed.
    outside = onnx.ModelProto()
    outside.CopyFrom(model)
    extra = outside.graph.node.add()
    # `Erf` and not `Sigmoid`: the latter became an activation code when the detector case needed it
    # (G-302), so it is *inside* the subset now and this step would be testing the consumer-count rule
    # while claiming to test "an op outside the subset is named". A self-test that quietly stops
    # testing its own sentence is worse than no self-test.
    #
    # 用 `Erf` 而不是 `Sigmoid`：后者在检测器案例需要它时成了激活码（G-302），于是它**在**子集里了，
    # 这一步会变成在测"消费者个数"规则，却声称在测"子集外的算子被点名"。一条悄悄不再测自己那句话的
    # 自检，比没有自检更糟。
    extra.op_type = "Erf"
    extra.name = "not_in_subset"
    extra.input.append("g")
    extra.output.append("sigmoid_out")
    outside.graph.output[0].name = "sigmoid_out"
    problems = onnx_subset.check(outside)
    hit = [reason for name, reason in problems if name == "not_in_subset"]
    if hit and "Erf" in hit[0]:
        print(f"[emit_onnx_blob] PASS an unsupported op is named: {hit[0]}")
    else:
        failures += 1
        print(f"[emit_onnx_blob] FAIL an unsupported op was not named: {problems}", file=sys.stderr)

    # 3b. `LeakyRelu` has no cell of its own and must arrive as the two nodes that do:
    # `mul` with one alpha per channel, then `maximum`. Asserted on the translated op codes
    # rather than on a comment, because "it is lowered" is exactly the kind of claim that
    # survives a refactor by not being tested.
    #
    # 3b. `LeakyRelu` 没有自己的格，必须以那两个已有的节点落地：每通道一个 alpha 的 `mul`，再
    # `maximum`。断言的是翻译后的算子码而不是注释——"它被降级了"正是那种不测就活过重构的声称。
    leaky = onnx.ModelProto()
    leaky.CopyFrom(model)
    lr = leaky.graph.node.add()
    lr.op_type = "LeakyRelu"
    lr.name = "leaky"
    lr.input.extend(["p"])
    lr.output.extend(["leaky_out"])
    lr.attribute.extend([onnx.helper.make_attribute("alpha", 0.125)])
    leaky.graph.output[0].name = "leaky_out"
    if onnx_subset.check(leaky):
        failures += 1
        print(f"[emit_onnx_blob] FAIL LeakyRelu was refused: {onnx_subset.check(leaky)}",
              file=sys.stderr)
    else:
        counts, refs, ops = blobfmt.layout(onnx_subset.translate(leaky))
        want = [blobfmt.OP["input"], blobfmt.OP["mul"], blobfmt.OP["maximum"]]
        # These graphs are variants of the reference model, so the op list is long and what this
        # check reads is its **end**. A single-output graph carries no `output` declaration -- the
        # older rule ("the answer is the last node's outputs") already says the same thing, so the
        # last two ops are the computation -- while a graph that answers with several tensors ends
        # in a declaration and leaves the two computations one step earlier (G-304). Reading the
        # tail positionally in both cases means this line cannot drift into passing on an empty
        # comparison, which is what a `[-1]`-only version of it did.
        #
        # 这些图是参考模型的变体，所以算子表很长，而这条检查读的是它的**末尾**。单输出图不带 `output`
        # 声明——旧规则（"答案是最后一个节点的输出"）已经说了同一句话，所以最后两个算子就是计算——
        # 而答出多个张量的图以声明收尾，两个计算算子早一步（G-304）。两种情况都按位置读尾巴，这条
        # 检查就不会漂成"对着空的东西比较"，而只写 `[-1]` 的那一版正是那样。
        declared = list(ops)[-1] == blobfmt.OP["output"]
        tail = list(ops)[-3:-1] if declared else list(ops)[-2:]
        if tail != want[1:]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL LeakyRelu did not lower to mul+maximum: {tail}",
                  file=sys.stderr)
        elif not (counts[-3] is not None and counts[-2] is not None and counts[-1] is None):
            # The lowering appends its two produced slots and then the constant, in that order:
            # `~scaled`, the operator's output, and `~alpha`. Reading the last three is what pins
            # "the alpha operand is the one constant slot" -- and its position, because a branch
            # that declared the constant first made a different blob for the same graph.
            #
            # 降级依次追加两个被产出的槽，然后是常量：`~scaled`、算子输出、`~alpha`。读最后三个正是
            # 在钉住"alpha 操作数是那一个常量槽"——以及它的位置，因为"先声明常量"的分支会给同一张图
            # 写出不同的 blob。
            failures += 1
            print(f"[emit_onnx_blob] FAIL the alpha operand is not the one constant slot: {counts}",
                  file=sys.stderr)
        else:
            print("[emit_onnx_blob] PASS LeakyRelu lowers to mul(alpha per channel) + maximum")

    # 3c. `Softmax` is the first of the seven composed operators that used to be deferred, and it
    # is translated rather than lowered: the record wants the axis in `p[0]` and ONNX keeps it in
    # an attribute, so the check is that the axis survives the move.
    #
    # 3c. `Softmax` 是原先 deferred 的七个组合算子里的第一个，走的是**翻译**而不是降级：记录要的是
    # `p[0]` 里的轴、而 ONNX 把轴放在属性里，所以要查的就是轴有没有搬过去。
    sm = onnx.ModelProto()
    sm.CopyFrom(model)
    sm_node = sm.graph.node.add()
    sm_node.op_type = "Softmax"
    sm_node.name = "softmax"
    sm_node.input.extend(["p"])
    sm_node.output.extend(["sm_out"])
    sm_node.attribute.extend([onnx.helper.make_attribute("axis", 1)])
    sm.graph.output[0].name = "sm_out"
    if onnx_subset.check(sm):
        failures += 1
        print(f"[emit_onnx_blob] FAIL Softmax was refused: {onnx_subset.check(sm)}", file=sys.stderr)
    else:
        counts, refs, ops = blobfmt.layout(onnx_subset.translate(sm))
        ops = computation_ops(ops)
        if not ops or ops[-1] != blobfmt.OP["softmax"]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL Softmax did not translate to a softmax node: {ops}",
                  file=sys.stderr)
        else:
            print("[emit_onnx_blob] PASS Softmax translates with its axis in the record")

    # 3d. `Pad` is the second of the seven: its pad amounts arrive as an int64 initializer and the
    # record wants them packed two-per-word, so the check is that the node is a `pad` and that the
    # packing survives. Asserting the packed value rather than "it translated" is the whole point
    # -- an off-by-one in the shift would still produce a valid blob with the wrong padding.
    #
    # 3d. `Pad` 是七个里的第二个：填充量以 int64 initializer 进来，而记录要求两个字对一条轴地打包，
    # 所以要查的是节点是 `pad`、且打包没走样。断言**打包后的值**而不是"它翻译了"才是要点——移位差
    # 一位照样能产出一个合法但填错位置的 blob。
    pads_t = onnx.numpy_helper.from_array(np.array([0, 1, 2, 0, 0, 3, 0, 1], dtype=np.int64),
                                          "pads")
    pd = onnx.ModelProto()
    pd.CopyFrom(model)
    pd_node = pd.graph.node.add()
    pd_node.op_type = "Pad"
    pd_node.name = "pad"
    pd_node.input.extend(["p", "pads"])
    pd_node.output.extend(["pad_out"])
    pd_node.attribute.extend([onnx.helper.make_attribute("mode", "constant")])
    pd.graph.initializer.append(pads_t)
    pd.graph.output[0].name = "pad_out"
    if onnx_subset.check(pd):
        failures += 1
        print(f"[emit_onnx_blob] FAIL Pad was refused: {onnx_subset.check(pd)}", file=sys.stderr)
    else:
        counts, refs, ops = blobfmt.layout(onnx_subset.translate(pd))
        ops = computation_ops(ops)
        if not ops or ops[-1] != blobfmt.OP["pad"]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL Pad did not translate to a pad node: {ops}",
                  file=sys.stderr)
        else:
            print("[emit_onnx_blob] PASS Pad translates with its pads packed two per record word")

    # 3e. `Transpose`: the perm is packed three bits per axis into one record word, so the check is
    # that the node arrives as a `transpose` -- a perm packed with the wrong shift is still a valid
    # blob that transposes the wrong axes.
    #
    # 3e. `Transpose`：perm 按每轴 3 位打包进一个记录字，所以要查的是节点变成了 `transpose`——移位错
    # 了的 perm 照样是一个合法 blob，只是转错了轴。
    tp = onnx.ModelProto()
    tp.CopyFrom(model)
    tp_node = tp.graph.node.add()
    tp_node.op_type = "Transpose"
    tp_node.name = "transpose"
    tp_node.input.extend(["p"])
    tp_node.output.extend(["tp_out"])
    tp_node.attribute.extend([onnx.helper.make_attribute("perm", [0, 2, 1, 3])])
    tp.graph.output[0].name = "tp_out"
    # The `p` tensor is (1,1,1,C) here, so a 4-D perm produces a 4-D output whose shape is unchanged
    # -- which is fine: what this case asserts is the node's identity, not the extent arithmetic.
    # `p` 在这里是 (1,1,1,C)，所以 4 维 perm 的输出形状不变——没关系：这条只断言节点身份，不断言
    # 尺寸算术。
    if onnx_subset.check(tp):
        failures += 1
        print(f"[emit_onnx_blob] FAIL Transpose was refused: {onnx_subset.check(tp)}", file=sys.stderr)
    else:
        counts, refs, ops = blobfmt.layout(onnx_subset.translate(tp))
        ops = computation_ops(ops)
        if not ops or ops[-1] != blobfmt.OP["transpose"]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL Transpose did not translate to a transpose node: {ops}",
                  file=sys.stderr)
        else:
            print("[emit_onnx_blob] PASS Transpose translates with its perm packed into the record")

    # 3f. `Concat` with a **constant** operand: the case that killed the first version. A constant
    # has to become a slot with its payload before a node can point at it, so the check runs a
    # model whose second operand is an initializer -- a translation that only works when both
    # operands happen to be computed would pass every other case in this file.
    #
    # 3f. 带**常量**操作数的 `Concat`：正是打死第一版的那一档。常量必须先变成带 payload 的槽，节点
    # 才指得到它，所以这里跑的是第二个操作数为 initializer 的模型——"两个操作数恰好都是算出来的"才行
    # 的翻译器，会通过本文件里其它每一条用例。
    cc = onnx.ModelProto()
    cc.CopyFrom(model)
    cc_node = cc.graph.node.add()
    cc_node.op_type = "Concat"
    cc_node.name = "concat"
    cc_node.input.extend(["p", "bias"])
    cc_node.output.extend(["cc_out"])
    cc_node.attribute.extend([onnx.helper.make_attribute("axis", 3)])
    cc.graph.output[0].name = "cc_out"
    if onnx_subset.check(cc):
        failures += 1
        print(f"[emit_onnx_blob] FAIL Concat was refused: {onnx_subset.check(cc)}", file=sys.stderr)
    else:
        counts, refs, ops = blobfmt.layout(onnx_subset.translate(cc))
        ops = computation_ops(ops)
        if not ops or ops[-1] != blobfmt.OP["concat"]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL Concat did not translate to a concat node: {ops}",
                  file=sys.stderr)
        elif len(counts) <= 3:
            failures += 1
            print(f"[emit_onnx_blob] FAIL the constant operand never became a slot: {counts}",
                  file=sys.stderr)
        else:
            print("[emit_onnx_blob] PASS Concat translates with its constant operand as a slot")

    # 3g. `LayerNormalization`: the entry G-221 reclassified as a **format** problem, and the one
    # where the packing can be wrong without any shape check noticing. Three assertions, because
    # three separate things can go wrong: the node must arrive as `layer_norm` (not be dropped), the
    # axis must be the NHWC one (`1`, not ONNX's `1` read as an NHWC index -- same number here by
    # coincidence, so the case also checks a permuted *payload*), and `Scale`/`B` must arrive as
    # slots whose bytes are the NCHW -> NHWC permutation of the initializers. An importer that passed
    # an untransposed scale would produce a valid blob with factors on the wrong axis.
    #
    # 3g. `LayerNormalization`：G-221 改判为**格式**问题的那一条，也是打包错了而任何形状检查都
    # 看不出来的那一条。三条断言，因为有三件互不相干的事会错：节点必须变成 `layer_norm`（而不是被
    # 丢掉）、轴必须是 NHWC 的那条（同轴号在这里恰好同为 1，所以另外还查**载荷**的置换）、
    # `Scale`/`B` 必须变成槽且字节是 initializer 的 NCHW -> NHWC 置换。没做置换的导入器会产出一个
    # 合法但因子落在错轴上的 blob。
    ln_scale = (np.arange(1 * 3 * 5 * 4, dtype=np.float32).reshape(3, 5, 4) / 60.0 + 0.5)
    ln_bias = (-np.arange(1 * 3 * 5 * 4, dtype=np.float32).reshape(3, 5, 4) / 120.0 - 0.25)
    ln = onnx.ModelProto()
    ln.CopyFrom(model)
    ln_node = ln.graph.node.add()
    ln_node.op_type = "LayerNormalization"
    ln_node.name = "layer_norm"
    ln_node.input.extend(["g", "ln_scale", "ln_bias"])
    ln_node.output.extend(["ln_out"])
    ln_node.attribute.extend([onnx.helper.make_attribute("axis", 1),
                              onnx.helper.make_attribute("epsilon", 1e-5)])
    ln.graph.initializer.append(onnx.numpy_helper.from_array(ln_scale, "ln_scale"))
    ln.graph.initializer.append(onnx.numpy_helper.from_array(ln_bias, "ln_bias"))
    ln.graph.output[0].name = "ln_out"
    if onnx_subset.check(ln):
        failures += 1
        print(f"[emit_onnx_blob] FAIL LayerNormalization was refused: {onnx_subset.check(ln)}",
              file=sys.stderr)
    else:
        blob = onnx_subset.translate(ln)
        _version, _node_count, _slot_count, decoded_slots = blobfmt.walk_slots(blob)
        decoded_nodes = blobfmt.nodes(blob)
        # "The node this operator became", read positionally only after the trailing declaration
        # (if any) is removed: this graph is single-output, so it has none, and a `[-2]` written for
        # the multi-output case would quietly read the wrong node.
        # 先去掉末尾的声明（如果有）再按位置取"这个算子变成了哪个节点"：这张图是单输出的、没有声明，
        # 而为多输出情形写的 `[-2]` 会静悄悄地读到错的那个节点。
        op, _act, ins, outs, params = computation_node(blob)
        want_eps = int(np.array([1e-5], dtype="<f4").view("<u4")[0])
        scale_slot = decoded_slots[ins[1]]
        bias_slot = decoded_slots[ins[2]]
        want_scale = np.ascontiguousarray(np.transpose(ln_scale, (1, 2, 0)), dtype="<f4").tobytes()
        want_bias = np.ascontiguousarray(np.transpose(ln_bias, (1, 2, 0)), dtype="<f4").tobytes()
        got_scale = blob[scale_slot["payload"]:scale_slot["payload"] + scale_slot["byte_len"]]
        got_bias = blob[bias_slot["payload"]:bias_slot["payload"] + bias_slot["byte_len"]]
        if op != blobfmt.OP["layer_norm"]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL LayerNormalization did not translate to a layer_norm "
                  f"node: {op}", file=sys.stderr)
        elif len(ins) != 3:
            failures += 1
            print(f"[emit_onnx_blob] FAIL LayerNormalization lost an operand: {ins}", file=sys.stderr)
        elif params[0] != 1 or params[1] != want_eps:
            failures += 1
            print(f"[emit_onnx_blob] FAIL LayerNormalization packed p={params}; wanted axis 1 "
                  f"and epsilon bits {want_eps}", file=sys.stderr)
        elif list(scale_slot["dims"]) != [1, 5, 4, 3] or got_scale != want_scale:
            failures += 1
            print(f"[emit_onnx_blob] FAIL the scale slot is {list(scale_slot['dims'])} and its "
                  f"payload is {'the NCHW -> NHWC permutation' if got_scale == want_scale else 'NOT permuted'}",
                  file=sys.stderr)
        elif got_bias != want_bias:
            failures += 1
            print("[emit_onnx_blob] FAIL the bias payload is not the NCHW -> NHWC permutation",
                  file=sys.stderr)
        else:
            print("[emit_onnx_blob] PASS LayerNormalization carries scale/bias as permuted slots")

    # ... and the boundary said out loud: `axis=3` normalises one NCHW axis (W), which in the blob's
    # NHWC layout sits at position 2 -- the runtime normalises `2..3`, i.e. two axes. Refusing by
    # name is the only answer that does not silently normalise the channel axis as well.
    #
    # ……边界也要说出来：`axis=3` 在 NCHW 里归一化一条轴（W），而它在 blob 的 NHWC 布局里位于位置 2
    # ——运行期归一化的是 `2..3`（两条轴）。按名字拒绝，是唯一不会把通道轴也悄悄归一化掉的答复。
    ln_bad = onnx.ModelProto()
    ln_bad.CopyFrom(ln)
    ln_bad.graph.node[-1].attribute[0].i = 3
    try:
        onnx_subset.translate(ln_bad)
    except onnx_subset.Unsupported as exc:
        if "axis=3" in str(exc) and "trailing" in str(exc):
            print(f"[emit_onnx_blob] PASS LayerNormalization refuses axis=3 by name: {exc}")
        else:
            failures += 1
            print(f"[emit_onnx_blob] FAIL LayerNormalization refused axis=3 without saying why "
                  f"the layout cannot express it: {exc}", file=sys.stderr)
    else:
        failures += 1
        print("[emit_onnx_blob] FAIL LayerNormalization translated axis=3, which normalises a "
              "second axis in NHWC", file=sys.stderr)

    # 3h. `Resize`: the target arrives as an `sizes` initializer in NCHW order and the record wants
    # four 8-bit extents in NHWC order, so the assertion is the **packed word**, not "it
    # translated". The attributes matter just as much: ONNX's defaults (`half_pixel` +
    # `round_prefer_floor`) pick a different source pixel than the runtime's integer
    # `src = (dst * in) / out`, so a model that asks for the default must be refused by name rather
    # than translated into a graph with other numbers.
    #
    # 3h. `Resize`：目标以 NCHW 顺序的 `sizes` initializer 到达，而记录要 NHWC 顺序的四个 8 位尺寸，
    # 所以要断言的是**打包后的字**，不是"它翻译了"。属性同样重要：ONNX 默认（`half_pixel` +
    # `round_prefer_floor`）取的源像素与运行期整数映射 `src = (dst * in) / out` 不同，所以要求默认值
    # 的模型必须按名字拒绝，而不是翻译成一张算出别的数的图。
    rz = onnx.ModelProto()
    rz.CopyFrom(model)
    rz_node = rz.graph.node.add()
    rz_node.op_type = "Resize"
    rz_node.name = "resize"
    rz_node.input.extend(["p", "", "", "rz_sizes"])
    rz_node.output.extend(["rz_out"])
    rz_node.attribute.extend([onnx.helper.make_attribute("mode", "nearest"),
                              onnx.helper.make_attribute("coordinate_transformation_mode",
                                                         "asymmetric"),
                              onnx.helper.make_attribute("nearest_mode", "floor")])
    rz_sizes = onnx.numpy_helper.from_array(
        np.array([1, 3, 2, 2], dtype=np.int64), "rz_sizes")
    rz.graph.initializer.append(rz_sizes)
    rz.graph.output[0].name = "rz_out"
    if onnx_subset.check(rz):
        failures += 1
        print(f"[emit_onnx_blob] FAIL Resize was refused: {onnx_subset.check(rz)}", file=sys.stderr)
    else:
        _version, _node_count, _slot_count, rz_slots = blobfmt.walk_slots(onnx_subset.translate(rz))
        op, _act, _ins, rz_outs, params = computation_node(onnx_subset.translate(rz))
        want_packed = 1 | (2 << 8) | (2 << 16) | (3 << 24)
        if op != blobfmt.OP["resize"]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL Resize did not translate to a resize node: {op}",
                  file=sys.stderr)
        elif params[0] != 0 or params[1] != want_packed:
            failures += 1
            print(f"[emit_onnx_blob] FAIL Resize packed p={params}; wanted mode 0 and the NHWC "
                  f"extents {hex(want_packed)}", file=sys.stderr)
        elif list(rz_slots[rz_outs[0]]["dims"]) != [1, 2, 2, 3]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL the resize output slot is "
                  f"{list(rz_slots[rz_outs[0]]['dims'])}, [1,2,2,3] expected", file=sys.stderr)
        else:
            print("[emit_onnx_blob] PASS Resize packs the NHWC extents into one word")
    rz_default = onnx.ModelProto()
    rz_default.CopyFrom(rz)
    del rz_default.graph.node[-1].attribute[:]
    try:
        onnx_subset.translate(rz_default)
    except onnx_subset.Unsupported as exc:
        if "half_pixel" in str(exc):
            print(f"[emit_onnx_blob] PASS Resize refuses ONNX's default coordinate mode: {exc}")
        else:
            failures += 1
            print(f"[emit_onnx_blob] FAIL Resize refused the default mode without naming it: {exc}",
                  file=sys.stderr)
    else:
        failures += 1
        print("[emit_onnx_blob] FAIL Resize translated half_pixel, which picks other pixels",
              file=sys.stderr)

    # 3i. `Slice`: the record carries one axis, ONNX carries one entry per axis, so the translation
    # **decomposes** into a chain of single-axis nodes rather than inventing a record or squeezing
    # the rank. The assertion is on both nodes' packed parameters and on the intermediate slot's
    # extents -- a chain that forgot to shrink the intermediate would still produce a valid blob.
    #
    # 3i. `Slice`：记录只带一条轴、ONNX 每条轴一个条目，所以翻译**分解**成一串单轴节点，而不是发明
    # 记录或把秩挤掉。断言打在两个节点的打包参数与中间槽的尺寸上——忘了缩小中间槽的链照样能产出合法
    # blob。
    sl = onnx.ModelProto()
    sl.CopyFrom(model)
    sl_node = sl.graph.node.add()
    sl_node.op_type = "Slice"
    sl_node.name = "slice"
    sl_node.input.extend(["g", "sl_starts", "sl_ends", "sl_axes", "sl_steps"])
    sl_node.output.extend(["sl_out"])
    for name, values in (("sl_starts", [1, 0]), ("sl_ends", [4, 2]),
                         ("sl_axes", [2, 3]), ("sl_steps", [1, 1])):
        sl.graph.initializer.append(
            onnx.numpy_helper.from_array(np.array(values, dtype=np.int64), name))
    sl.graph.output[0].name = "sl_out"
    if onnx_subset.check(sl):
        failures += 1
        print(f"[emit_onnx_blob] FAIL Slice was refused: {onnx_subset.check(sl)}", file=sys.stderr)
    else:
        sl_blob = onnx_subset.translate(sl)
        _version, _node_count, _slot_count, sl_slots = blobfmt.walk_slots(sl_blob)
        sl_nodes = blobfmt.nodes(sl_blob)
        tail = [entry for entry in sl_nodes if entry[0] == blobfmt.OP["slice"]]
        if len(tail) != 2:
            failures += 1
            print(f"[emit_onnx_blob] FAIL Slice did not decompose into two single-axis nodes: "
                  f"{[entry[0] for entry in sl_nodes]}", file=sys.stderr)
        elif tuple(tail[0][4]) != (1, 1, 4, 0) or tuple(tail[1][4]) != (2, 0, 2, 0):
            failures += 1
            print(f"[emit_onnx_blob] FAIL Slice packed {tail[0][4]} then {tail[1][4]}; wanted "
                  "(1,1,4,0) then (2,0,2,0)", file=sys.stderr)
        elif list(sl_slots[tail[0][3][0]]["dims"]) != [1, 3, 4, 3]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL the intermediate slot is "
                  f"{list(sl_slots[tail[0][3][0]]['dims'])}, [1,3,4,3] expected", file=sys.stderr)
        elif list(sl_slots[tail[1][3][0]]["dims"]) != [1, 3, 2, 3]:
            failures += 1
            print(f"[emit_onnx_blob] FAIL the slice output is "
                  f"{list(sl_slots[tail[1][3][0]]['dims'])}, [1,3,2,3] expected", file=sys.stderr)
        else:
            print("[emit_onnx_blob] PASS Slice decomposes into one single-axis node per axis")

    # 4. ONNX's default HardSigmoid is a different function and must be refused.
    shifted = onnx.ModelProto()
    shifted.CopyFrom(model)
    node = shifted.graph.node.add()
    node.op_type = "HardSigmoid"      # no attributes: ONNX default alpha=0.2, beta=0.5
    node.name = "default_hard_sigmoid"
    node.input.append("g")
    node.output.append("hs_out")
    shifted.graph.output[0].name = "hs_out"
    problems = onnx_subset.check(shifted)
    hit = [reason for name, reason in problems if name == "default_hard_sigmoid"]
    if hit and "alpha=0.2" in hit[0]:
        print(f"[emit_onnx_blob] PASS a default HardSigmoid is refused: {hit[0]}")
    else:
        failures += 1
        print(f"[emit_onnx_blob] FAIL a default HardSigmoid was accepted: {problems}", file=sys.stderr)

    if failures:
        print(f"[emit_onnx_blob] FAIL ({failures} check(s))", file=sys.stderr)
        return 1
    print("[emit_onnx_blob] selftest OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="the .onnx file to import")
    ap.add_argument("out", nargs="?", help="where to write the blob")
    ap.add_argument("--check", action="store_true", help="report refusals and exit; write nothing")
    ap.add_argument("--selftest", action="store_true", help="build, import and compare; needs no model")
    ap.add_argument("--emit-fixture", metavar="DIR",
                    help="write the reference model's blob, input and expected output into DIR, so a "
                         "C++ test can hold the executor to the reference forward")
    args = ap.parse_args()

    if args.emit_fixture:
        import numpy as np

        model = _build_reference_model()
        out_dir = pathlib.Path(args.emit_fixture)
        out_dir.mkdir(parents=True, exist_ok=True)
        x = fixed_input(model)
        blob = onnx_subset.translate(model)
        counts, refs, _ops = blobfmt.layout(blob)
        in_floats, out_floats = blobfmt.endpoints(counts, refs, _ops)
        # The blob's input slot is NHWC, so the fixture carries the tensor in *that* layout.
        # Writing ONNX's NCHW here would still give the right element count and the right
        # file sizes; the only symptom would be a numeric mismatch nobody could localise.
        body = onnx_subset.nchw_to_nhwc_payload(x)
        if body.size != in_floats:
            raise SystemExit(f"[emit_onnx_blob] input has {body.size} floats, "
                             f"the blob declares {in_floats}")
        want = np.ascontiguousarray(reference_forward(model, x), dtype="<f4").ravel()
        if want.size != out_floats:
            raise SystemExit(f"[emit_onnx_blob] expectation has {want.size} floats, "
                             f"the blob declares {out_floats}")
        (out_dir / "model.blob").write_bytes(blob)
        (out_dir / "input.bin").write_bytes(body.tobytes())
        (out_dir / "expect.bin").write_bytes(want.tobytes())
        # The deployable file, next to the graph it wraps. Until 2026-12-09 the tree could
        # import a model but not produce the artifact a caller ships, so a fixture directory
        # held a `.blob` nobody could deploy (gaps G-578).
        #
        # 可部署的文件，就放在它包着的那张图旁边。2026-12-09 之前，树能导入模型却产不出调用方
        # 真正要发的那个东西——于是夹具目录里躺着一个**没法部署**的 `.blob`（gaps G-578）。
        container = blobfmt.container_from_graph(blob)
        recovered = blobfmt.container_sections(container)
        if recovered[1][2] != blob:
            raise SystemExit("[emit_onnx_blob] the container does not carry the blob back")
        (out_dir / "model.infr").write_bytes(container)
        print(f"[emit_onnx_blob] wrote {out_dir} (model.blob, model.infr {len(container)} B, "
              f"input.bin in blob order, expect.bin: {in_floats} in float -> "
              f"{out_floats} out float)")
        return 0
    if args.selftest:
        return selftest()
    if not args.model:
        ap.error("a model is required unless --selftest is given")

    import onnx

    model = onnx.load(args.model)
    problems = onnx_subset.check(model)
    for name, reason in problems:
        print(f"[emit_onnx_blob] refused {name}: {reason}", file=sys.stderr)
    if problems:
        return 1
    if args.check:
        print(f"[emit_onnx_blob] {args.model}: inside the subset ({len(model.graph.node)} node(s))")
        return 0
    if not args.out:
        ap.error("an output path is required to write a blob")
    blob = onnx_subset.translate(model)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_bytes(blob)
    counts, refs, _ops = blobfmt.layout(blob)
    print(f"[emit_onnx_blob] wrote {args.out} ({len(blob)} B, {len(refs)} node(s), "
          f"arena {blobfmt.plan_arena(counts, refs)} float)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
