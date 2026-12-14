#!/usr/bin/env python3
"""Prove the ResNet block end to end -- without a committed model and without a committed image.

Why this file exists instead of a KAT chain with a fixture: the model that taught this project the
lessons is `onnx/models`' resnet18-v1-7 (45 MB). Committing it would put a vendor weight file in the
tree; committing the *image* it translates to would be 46 MB of the same bytes. Neither is a
fixture -- a fixture is something a reader can check by eye and a machine can rebuild.

So the proof is a **builder**: a ResNet block is written here from the ONNX helper API with fixed
seeds, ONNX Runtime says what it computes, and the library is asked the same question through the
path a customer takes (`onnx_to_infr` -> `load` -> `forward`). The block carries the four operators
the real model needed and one of them is the one a real model found: `BatchNormalization` folded into
`Conv`, `Add` across the residual, `GlobalAveragePool` -> `Flatten` -> biased `Gemm`.

`--selftest` exists for the reason every other self-test in this tree exists: an instrument that
cannot be shown to fail is not evidence. It perturbs one weight and requires the comparison to
**reject** the result.

Run it where `onnx`, `onnxruntime`, `numpy` and `infinfer_python` all import; otherwise it says so and
exits 0 with `SKIP`, because "this interpreter cannot run the check" is a setup fact, not a verdict.

这个文件为什么存在、而不是用一条带夹具的 KAT 链：教会本项目这些教训的模型是 `onnx/models` 的
resnet18-v1-7（45 MB）。把它提交进树，等于把厂商权重放进仓库；把它译出的映像提交进树，就是同一批
字节的 46 MB。两者都不是夹具——夹具是"人能用眼睛核对、机器能重建"的东西。

所以这份证明是一个**构造器**：ResNet 块在这里用 ONNX helper API 以固定随机种子写出来，ONNX Runtime
说出它算出什么，本库走客户走的那条路径（`onnx_to_infr` → `load` → `forward`）回答同一个问题。这个块
带着真模型需要的四个算子，其中之一正是真模型抓出来的那个：`BatchNormalization` 折进 `Conv`、残差上的
`Add`、`GlobalAveragePool` → `Flatten` → 带偏置的 `Gemm`。

`--selftest` 的理由与本树每个自检相同：证明不了会失败的仪器不是证据。它扰动一个权重，要求比较**拒绝**
那个结果。

在 `onnx`、`onnxruntime`、`numpy` 与 `infinfer_python` 都能 import 的解释器上跑；否则它照实说并
以 0 退出、打 `SKIP`——"这个解释器跑不了这项检查"是环境事实，不是裁决。
"""

import argparse
import sys

TOLERANCE = 1e-4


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true", help="require the comparison to reject a perturbed weight")
    args = parser.parse_args()

    try:
        import numpy as np
        import onnxruntime as ort
        import infinfer_python as ip
    except ImportError as exc:  # a setup fact, printed rather than raised
        print(f"[resnet-block] SKIP ({exc})")
        return 0

    # `infinfer_python` looks for the importer beside it at import time; in a source tree that is
    # `api/infinfer_import`, which is not on `sys.path` when this file is run as a script.
    # `infinfer_python` 在 import 时会在自己旁边找导入器；在源码树里那是 `api/infinfer_import`，
    # 而本文件作为脚本运行时它不在 `sys.path` 上。
    import pathlib as _pathlib
    import sys as _sys

    api_dir = _pathlib.Path(__file__).resolve().parents[2] / "api"
    if str(api_dir) not in _sys.path:
        _sys.path.insert(0, str(api_dir))

    import tempfile
    import pathlib

    perturb = 1 if args.selftest else 0
    # The reference always comes from the **clean** model; only the graph handed to the library is
    # perturbed. Comparing a perturbed model against its own reference would agree by construction
    # and the self-test would pass while proving nothing -- measured, on the first version of this
    # file.
    #
    # 参照永远来自**干净**的那个模型；只有交给本库的图是被扰动的。拿被扰动的模型与它自己的参照比，
    # 按构造就会一致，于是自检会在什么也没证明的情况下通过——这是在本文件的第一版上实测到的。
    model_clean = build_block()
    model = build_block(perturb=perturb)
    source = np.random.default_rng(7).standard_normal((1, 3, 8, 8)).astype("f4")

    with tempfile.TemporaryDirectory(prefix="resnet-block-") as workdir:
        onnx_path = pathlib.Path(workdir) / "block.onnx"
        clean_path = pathlib.Path(workdir) / "block_clean.onnx"
        image_path = pathlib.Path(workdir) / "block.infr"
        onnx_path.write_bytes(model.SerializeToString())
        clean_path.write_bytes(model_clean.SerializeToString())
        reference = ort.InferenceSession(str(clean_path), providers=["CPUExecutionProvider"]).run(None, {"data": source})[0]

        findings = ip.onnx_check(str(onnx_path))
        if findings:
            print(f"[resnet-block] FAIL the importer refuses the block: {findings}")
            return 1
        ip.onnx_to_infr(str(onnx_path), str(image_path))
        graph = ip.load(str(image_path), "EVAL", 8 << 20)
        graph.slot(0)[...] = np.transpose(source, (0, 2, 3, 1)).reshape(graph.slot(0).shape)
        graph.forward()

        # The logits are the slot whose extent matches; the others are intermediates.
        best = None
        for index in range(graph.slot_count):
            flat = graph.slot(index).reshape(-1)
            if flat.size != reference.size:
                continue
            difference = float(np.abs(flat - reference.reshape(-1)).max())
            if best is None or difference < best[0]:
                best = (difference, index)
        if best is None:
            print("[resnet-block] FAIL no slot holds the graph's answer")
            return 1
        difference, slot = best
        print(
            f"[resnet-block] {ip.inspect(str(image_path))} image, {graph.node_count} nodes, "
            f"answer in slot {slot}: max |diff| vs ONNX Runtime = {difference:.3e}"
        )
        if args.selftest:
            if difference <= TOLERANCE:
                print("[resnet-block] FAIL a perturbed weight was not caught -- the comparison is blind")
                return 1
            print("[resnet-block] PASS the comparison rejects a perturbed weight")
            return 0
        if difference > TOLERANCE:
            print(f"[resnet-block] FAIL max |diff| {difference:.3e} exceeds {TOLERANCE:.0e}")
            return 1
        print("[resnet-block] PASS the ResNet block agrees with ONNX Runtime")
        return 0


if __name__ == "__main__":
    sys.exit(main())
