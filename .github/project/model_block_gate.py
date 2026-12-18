#!/usr/bin/env python3
"""Prove the blocks this roster lands on -- without a committed model and without a committed image.

Each block is written here from the ONNX helper API with a fixed seed, ONNX Runtime says what it
computes, and the library is asked the same question through the path a customer takes
(`onnx_to_infr` -> `load` -> `forward`). A block is the smallest thing that can carry the operators
one family needs, so a family stops being "planned because nobody looked" and becomes "planned
because this builder says so".

The blocks come from the four families whose shape can be written down as ONNX at all -- ResNet,
DS-CNN, a segmentation head and a C2f neck. The two families that cannot be built this way are named
beside the registry, with the reason: ONNX `LSTM` is deferred by design, and a decoder's operators
are not ONNX operators.

Why this file exists instead of a KAT chain with a fixture: the model that taught this project the
lessons is `onnx/models`' resnet18-v1-7 (45 MB). Committing it would put a vendor weight file in the
tree; committing the *image* it translates to would be 46 MB of the same bytes. Neither is a
fixture -- a fixture is something a reader can check by eye and a machine can rebuild.

`--selftest` exists for the reason every other self-test in this tree exists: an instrument that
cannot be shown to fail is not evidence. It perturbs one weight and requires the comparison to
**reject** the result.

Run it where `onnx`, `onnxruntime`, `numpy` and `infinfer_python` all import; otherwise it says so and
exits 0 with `SKIP`, because "this interpreter cannot run the check" is a setup fact, not a verdict.

每个块在这里用 ONNX helper API 以固定随机种子写出来，ONNX Runtime 说出它算出什么，本库走客户走的那
条路径（`onnx_to_infr` → `load` → `forward`）回答同一个问题。一个块是能承载某个族所需算子的最小东
西，于是族的 `planned` 不再是"没人看过"，而是"这个构造器这么说"。

块来自四个形状写得成 ONNX 的族——ResNet、DS-CNN、分割头与 C2f 颈部。两个用这种方法造不出来的族写在
登记表旁边、带理由：ONNX 的 `LSTM` 按设计 defer，而解码器的算子根本不是 ONNX 算子。

这个文件为什么存在、而不是用一条带夹具的 KAT 链：教会本项目这些教训的模型是 `onnx/models` 的
resnet18-v1-7（45 MB）。把它提交进树，等于把厂商权重放进仓库；把它译出的映像提交进树，就是同一批
字节的 46 MB。两者都不是夹具——夹具是"人能用眼睛核对、机器能重建"的东西。

`--selftest` 的理由与本树每个自检相同：证明不了会失败的仪器不是证据。它扰动一个权重，要求比较**拒绝**
那个结果。

在 `onnx`、`onnxruntime`、`numpy` 与 `infinfer_python` 都能 import 的解释器上跑；否则它照实说并
以 0 退出、打 `SKIP`——"这个解释器跑不了这项检查"是环境事实，不是裁决。
"""

import argparse
import sys

TOLERANCE = 1e-4


def build_ds_cnn(seed=20261214, channels=8, side=8, classes=5, perturb=0):
    """A DS-CNN keyword spotter: a depthwise-separable block, global average pool, biased fc, softmax.

    This is the shape the always-on speech family is built from (`keyword-spotting` in the roster): a
    3x3 conv, a depthwise 3x3, ReLU, global average pooling, one biased fully-connected layer and a
    softmax. Every operator is one the roster already lands that family on.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    scale = 1.0 + perturb
    weights = [
        numpy_helper.from_array((rng.standard_normal((channels, 3, 3, 3)) * 0.2 * scale).astype("<f4"), "w1"),
        numpy_helper.from_array(np.zeros((channels,), dtype="<f4"), "b1"),
        numpy_helper.from_array((rng.standard_normal((channels, 1, 3, 3)) * 0.3 * scale).astype("<f4"), "w2"),
        numpy_helper.from_array(np.zeros((channels,), dtype="<f4"), "b2"),
        numpy_helper.from_array(rng.standard_normal((classes, channels)).astype("<f4"), "wf"),
        numpy_helper.from_array(rng.standard_normal((classes,)).astype("<f4"), "bf"),
    ]
    nodes = [
        helper.make_node("Conv", ["data", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Conv", ["c1", "w2", "b2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         group=channels),
        helper.make_node("Relu", ["c2"], ["r"]),
        helper.make_node("GlobalAveragePool", ["r"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "wf", "bf"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["y"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "ds_cnn",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 3, side, side])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        weights,
    )
    return onnx.helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def build_deeplab_head(seed=20261214, channels=6, side=8, perturb=0):
    """A segmentation head: dilated conv, relu, bilinear upsample, concat with the skip, 1x1 conv.

    This block is the one that needs the two operators the queue paid for this week: a dilation that
    has to survive the image (v6) and a linear resize that has to use ONNX's `half_pixel` rule.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    scale = 1.0 + perturb
    scales = numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype="<f4"), "scales")
    # The skip is a **constant**, not a second graph input: this importer takes exactly one input
    # (the graph ABI is single-sample), so a block with two inputs could not be translated at all.
    # 跳过连接是**常量**而不是第二个图输入：本导入器只收一个输入（图 ABI 是单样本的），于是带两个
    # 输入的块根本翻译不了。
    skip = numpy_helper.from_array(
        rng.standard_normal((1, channels, side * 2, side * 2)).astype("<f4") * 0.1, "skip"
    )
    weights = [
        numpy_helper.from_array((rng.standard_normal((channels, 3, 3, 3)) * 0.2 * scale).astype("<f4"), "w1"),
        numpy_helper.from_array(np.zeros((channels,), dtype="<f4"), "b1"),
        numpy_helper.from_array((rng.standard_normal((channels, channels * 2, 1, 1)) * 0.3).astype("<f4"), "w2"),
        numpy_helper.from_array(np.zeros((channels,), dtype="<f4"), "b2"),
        scales,
        skip,
    ]
    nodes = [
        helper.make_node("Conv", ["data", "w1", "b1"], ["c1"], kernel_shape=[3, 3],
                         dilations=[2, 2], pads=[2, 2, 2, 2]),
        helper.make_node("Relu", ["c1"], ["r"]),
        helper.make_node("Resize", ["r", "", "scales"], ["up"], mode="linear",
                         coordinate_transformation_mode="half_pixel"),
        helper.make_node("Concat", ["up", "skip"], ["joined"], axis=1),
        helper.make_node("Conv", ["joined", "w2", "b2"], ["y"], kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(
        nodes,
        "deeplab_head",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 3, side, side])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        weights,
    )
    return onnx.helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def build_c2f(seed=20261214, channels=8, side=8, perturb=0):
    """A C2f block: split the channels in half, convolve one half, concatenate, gate with sigmoid.

    The block YOLOv8 repeats through its neck, and the reason `split` exists: two outputs along the
    channel axis, a convolution over one of them, both halves concatenated back.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    half = channels // 2
    scale = 1.0 + perturb
    weights = [
        numpy_helper.from_array((rng.standard_normal((half, half, 3, 3)) * 0.2 * scale).astype("<f4"), "w1"),
        numpy_helper.from_array(np.zeros((half,), dtype="<f4"), "b1"),
    ]
    nodes = [
        helper.make_node("Split", ["data"], ["left", "right"], axis=1),
        helper.make_node("Conv", ["right", "w1", "b1"], ["mid"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Concat", ["left", "mid"], ["joined"], axis=1),
        helper.make_node("Sigmoid", ["joined"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "c2f",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, channels, side, side])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        weights,
    )
    return onnx.helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def build_vgg_kws(seed=20261214, channels=8, side=8, classes=5, perturb=0):
    """The other half of the speech family: a VGG-style stack of conv, relu, max pool, then a classifier.

    `ds-cnn` covers the depthwise-separable shape and this covers the plain one -- both are in the
    published architectures the roster's sources name, and they exercise different rows: this one
    needs `max_pool2d`, which DS-CNN never touches.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    scale = 1.0 + perturb
    weights = [
        numpy_helper.from_array((rng.standard_normal((channels, 3, 3, 3)) * 0.2 * scale).astype("<f4"), "w1"),
        numpy_helper.from_array(np.zeros((channels,), dtype="<f4"), "b1"),
        numpy_helper.from_array((rng.standard_normal((channels, channels, 3, 3)) * 0.2 * scale).astype("<f4"), "w2"),
        numpy_helper.from_array(np.zeros((channels,), dtype="<f4"), "b2"),
        numpy_helper.from_array(rng.standard_normal((classes, channels)).astype("<f4"), "wf"),
        numpy_helper.from_array(rng.standard_normal((classes,)).astype("<f4"), "bf"),
    ]
    nodes = [
        helper.make_node("Conv", ["data", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv", ["p1", "w2", "b2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("MaxPool", ["r2"], ["p2"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("GlobalAveragePool", ["p2"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "wf", "bf"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["y"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "vgg_kws",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 3, side, side])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        weights,
    )
    return onnx.helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def build_block(seed=20261214, channels=8, side=8, classes=5, perturb=0):
    """A ResNet block: conv+BN, conv+BN, residual add, relu, global average pool, flatten, biased fc.

    The weights come from a fixed seed so the model is the same on every machine; `perturb` scales one
    convolution's weights, which is how `--selftest` makes the comparison fail on purpose.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)

    def conv_weight(shape, scale=1.0):
        return numpy_helper.from_array(
            (rng.standard_normal(shape) * (0.2 * scale)).astype("<f4"), name=None
        )

    def named(tensor, name):
        tensor.name = name
        return tensor

    weights = [
        named(conv_weight((channels, 3, 3, 3), 1.0 + perturb), "w1"),
        named(numpy_helper.from_array(np.zeros((channels,), dtype="<f4"), "b1"), "b1"),
        named(numpy_helper.from_array(rng.standard_normal((channels,)).astype("<f4"), "bn1_scale"), "bn1_scale"),
        named(numpy_helper.from_array(rng.standard_normal((channels,)).astype("<f4"), "bn1_bias"), "bn1_bias"),
        named(numpy_helper.from_array(rng.standard_normal((channels,)).astype("<f4"), "bn1_mean"), "bn1_mean"),
        named(
            numpy_helper.from_array(
                (np.abs(rng.standard_normal((channels,))) + 0.5).astype("<f4"), "bn1_var"
            ),
            "bn1_var",
        ),
        named(conv_weight((channels, channels, 3, 3)), "w2"),
        named(numpy_helper.from_array(np.zeros((channels,), dtype="<f4"), "b2"), "b2"),
        named(numpy_helper.from_array(rng.standard_normal((classes, channels)).astype("<f4"), "wf"), "wf"),
        named(numpy_helper.from_array(rng.standard_normal((classes,)).astype("<f4"), "bf"), "bf"),
    ]
    nodes = [
        helper.make_node("Conv", ["data", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["c1", "bn1_scale", "bn1_bias", "bn1_mean", "bn1_var"], ["n1"]),
        helper.make_node("Relu", ["n1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["c2", "r1"], ["a"]),
        helper.make_node("GlobalAveragePool", ["a"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "wf", "bf"], ["y"], transB=1),
    ]
    graph = helper.make_graph(
        nodes,
        "resnet_block",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 3, side, side])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        weights,
    )
    return onnx.helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


BLOCKS = {
    "c2f": (build_c2f, 8, 4),
    "deeplab-head": (build_deeplab_head, 3, 4),
    "ds-cnn": (build_ds_cnn, 3, 2),
    "resnet": (build_block, 3, 2),
    "vgg-kws": (build_vgg_kws, 3, 2),
}
# The third number is the **rank of the model's own output**, and it decides how the reference is
# read: a blob slot holds NHWC, so a rank-4 answer is compared after the same permutation the input
# takes, while a rank-2 answer (a classifier's logits) is already flat. Getting this wrong is not a
# tolerance question -- it is comparing two different orderings of the same 128 numbers.
#
# 第三个数是**模型自己输出的秩**，它决定参照怎么读：blob 槽装的是 NHWC，所以 rank-4 的答案要按输入
# 同样的置换读完再比，而 rank-2（分类器的 logits）本来就是扁的。这里弄错不是公差问题——那是拿同一批
# 128 个数的两种顺序互比。
#
# Two blocks spent a day as reproducers before they could be registered, and they are why this file
# grew a registry instead of a single function:
#
#   `ds-cnn`      the depthwise convolution was refused by the loader, which read the **input**
#                 channel count from the filter (`in / groups`) and so described a depthwise
#                 convolution as one over a single channel.
#   `deeplab-head` a rank-4 **constant** was declared in ONNX order while every slot holds NHWC, so
#                 `concat` refused the block on a non-square image and concatenated permuted bytes on
#                 a square one.
#
# Both are fixed in the loader/importer (`G-735`), and the blocks are the regression: a block that
# passes here is a shape no unit test was covering.
#
# 有两个块当过一天的复现器才被登记进来，它们正是这个文件从单个函数长成一张登记表的原因：
#
#   `ds-cnn`      深度卷积被装载器拒掉，因为它把**输入**通道数从滤波器上读（`in / groups`），于是把
#                 深度卷积描述成单通道输入上的卷积。
#   `deeplab-head` rank-4 **常量**按 ONNX 顺序声明，而每个槽装的都是 NHWC，于是 `concat` 在非正方形
#                 图像上拒掉整个块，在正方形上拼接了置换过的字节。
#
# 两者都在装载器/导入器里修好了（`G-735`），而这些块就是回归：这里能过的块，是一个没有单元测试覆盖到
# 的形状。
# A gate that ships a known-red block teaches people to read a red line as normal, which is the one
# thing this tree keeps refusing to do.
#
# 一个把已知红块一起出货的门禁，教人把红线当成正常——正是这棵树一直在拒绝的那件事。


def check_block(name, build, channels, out_rank, ip, ort, np, selftest):
    """Ask ONNX Runtime and this library the same question about one block.

    The reference always comes from the **clean** model; only the graph handed to the library is
    perturbed, which is what makes `--selftest` mean something. Comparing a perturbed model against
    its own reference would agree by construction -- measured, on the first version of this file.
    """
    import pathlib
    import tempfile

    model_clean = build()
    model = build(perturb=1 if selftest else 0)
    source = np.random.default_rng(7).standard_normal((1, channels, 8, 8)).astype("f4")

    with tempfile.TemporaryDirectory(prefix=f"block-{name}-") as workdir:
        onnx_path = pathlib.Path(workdir) / "block.onnx"
        clean_path = pathlib.Path(workdir) / "block_clean.onnx"
        image_path = pathlib.Path(workdir) / "block.infr"
        onnx_path.write_bytes(model.SerializeToString())
        clean_path.write_bytes(model_clean.SerializeToString())
        reference = ort.InferenceSession(str(clean_path), providers=["CPUExecutionProvider"]).run(
            None, {"data": source}
        )[0]
        if out_rank == 4:
            reference = np.transpose(reference, (0, 2, 3, 1))
        reference = np.ascontiguousarray(reference, dtype="f4").reshape(-1)

        findings = ip.onnx_check(str(onnx_path))
        if findings:
            return False, f"the importer refuses the block: {findings}"
        ip.onnx_to_infr(str(onnx_path), str(image_path))
        graph = ip.load(str(image_path), "EVAL", 256 << 20)
        graph.slot(0)[...] = np.transpose(source, (0, 2, 3, 1)).reshape(graph.slot(0).shape)
        # The status is the graph's answer to "did every node run". Ignoring it made a refused
        # convolution look like a slot full of zeros -- measured, on the depthwise block, which is
        # exactly how long this went unnoticed.
        # 状态码是图对"每个节点都跑了吗"的回答。忽略它会让一次被拒的卷积看起来像一槽零——这是实测
        # 的，就发生在深度块上，也是它藏了这么久的原因。
        status = graph.forward()
        if status != 0:
            return False, f"forward answered {status} on a {graph.node_count}-node graph"

        best = None
        for index in range(graph.slot_count):
            flat = graph.slot(index).reshape(-1)
            if flat.size != reference.size:
                continue
            difference = float(np.abs(flat - reference).max())
            if best is None or difference < best[0]:
                best = (difference, index)
        if best is None:
            return False, "no slot holds the graph's answer"
        difference, slot = best
        detail = (f"{ip.inspect(str(image_path))} image, {graph.node_count} nodes, "
                  f"answer in slot {slot}: max |diff| vs ONNX Runtime = {difference:.3e}")
        if selftest:
            if difference <= TOLERANCE:
                return False, detail + " -- a perturbed weight was not caught"
            return True, detail + " -- the comparison rejects a perturbed weight"
        if difference > TOLERANCE:
            return False, detail + f" -- above the {TOLERANCE:.0e} tolerance"
        return True, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true",
                        help="require the comparison to reject a perturbed weight")
    parser.add_argument("--block", choices=sorted(BLOCKS), help="check one block instead of all")
    args = parser.parse_args()

    try:
        import numpy as np
        import onnxruntime as ort
        import infinfer_python as ip
    except ImportError as exc:  # a setup fact, printed rather than raised
        print(f"[model-block] SKIP ({exc}) -- not verified; install the host dependencies to run this heavy check")
        return 2

    # `infinfer_python` looks for the importer beside it at import time; in a source tree that is
    # `api/infinfer_import`, which is not on `sys.path` when this file is run as a script.
    import pathlib
    import sys as _sys

    api_dir = pathlib.Path(__file__).resolve().parents[2] / "api"
    if str(api_dir) not in _sys.path:
        _sys.path.insert(0, str(api_dir))

    names = [args.block] if args.block else list(BLOCKS)
    failures = 0
    for name in names:
        build, channels, out_rank = BLOCKS[name]
        ok, detail = check_block(name, build, channels, out_rank, ip, ort, np, args.selftest)
        print(f"[model-block] {'PASS' if ok else 'FAIL'} {name}: {detail}")
        failures += 0 if ok else 1
    if failures:
        print(f"[model-block] FAIL ({failures} of {len(names)} block(s))")
        return 1
    print(f"[model-block] OK ({len(names)} block(s){', selftest' if args.selftest else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
