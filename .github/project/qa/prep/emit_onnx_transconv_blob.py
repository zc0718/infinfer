#!/usr/bin/env python3
"""Import an ONNX `ConvTranspose` and prove it lands on the graph the TFLite fixture already runs.

Why this file exists. `transpose_conv` had a runtime implementation, a blob op code, a committed
KAT chain (`test_package/resources/kat/transconv/`) and a TFLite importer, while the ONNX side was
an explicit empty column in `matrix.yml` with the reason written out (G-476). The two segmentations
that need it -- the proto branch of a YOLOv5/v8/v11 segmentation head -- arrive as ONNX. Filling the
column means translating a node whose ONNX spelling differs from ours in three places, and every one
of them is a place where a wrong answer looks like a right one:

  * the filter is **IOHW** in ONNX and **OHWI** here, and the permutation is (1,2,3,0) -- not the
    forward convolution's (0,2,3,1), so sharing that helper would transpose the wrong way;
  * the geometry is packed into four parameter words in pairs, and top/bottom swapped is a
    one-pixel shift no shape check can see;
  * ONNX lets `output_padding` grow the result past what the filter produces, and the runtime's
    formula `(in - 1) * stride + kernel - pad_top - pad_bottom` has no cell for that.

So the fixture is a **twin of the committed TFLite fixture**: same weights, same geometry, same
slot names. The two blobs are compared as graphs (slot name -> dims and payload bytes, plus the
node's op and packed parameters) rather than byte for byte, because the two importers declare slots
in a different order -- ONNX writes the result before the filter, TFLite the filter before the
result -- and slot order is not part of what either front end promises. What *is* promised is that
the same model lands on the same graph, and that is what this compares.

为什么有这个文件。`transpose_conv` 早就有运行期实现、blob 操作码、已提交的 KAT 链
（`test_package/resources/kat/transconv/`）与 TFLite 导入器，而 ONNX 那边是 `matrix.yml` 里一个
带理由的显式空列（G-476）。需要它的两份分割模型（YOLOv5/v8/v11 分割头的 proto 分支）是以 ONNX 到达
的。填上这一列意味着翻译一个在三处与我们拼法不同的节点，而每一处都是"错答案看起来像对答案"的地方：

  * 滤波器在 ONNX 里是 **IOHW**、这里是 **OHWI**，置换是 (1,2,3,0)——**不是**前向卷积的 (0,2,3,1)，
    共用那个辅助函数就会朝错的方向转置；
  * 几何按对打包进四个参数词，而上下交换是一次任何形状检查都看不见的一像素平移；
  * ONNX 允许 `output_padding` 把结果撑到滤波器并不产出的长度之外，而运行期的公式
    `(in - 1) * stride + kernel - pad_top - pad_bottom` 没有那个格子。

所以这份夹具是**已提交 TFLite 夹具的双胞胎**：同一组权重、同一套几何、同一批槽名。两个 blob 按**图**
比较（槽名 -> 尺寸与载荷字节，加上节点的算子与打包参数），而不是逐字节比较——因为两个导入器声明槽的
顺序不同（ONNX 先写结果再写滤波器，TFLite 反之），而槽顺序不属于任何一方的承诺。被承诺的是"同一个
模型落在同一张图上"，这正是这里所比较的。

Requires `onnx` and `numpy`; run it from a python that has both.

Usage:
    python3 .github/project/qa/prep/emit_onnx_transconv_blob.py --selftest
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402
import emit_transconv_blob  # noqa: E402  the twin's constants, field generator and fixture path
import onnx_subset  # noqa: E402

PACKED = ((emit_transconv_blob.KERNEL_H << 16) | emit_transconv_blob.KERNEL_W,
          (emit_transconv_blob.STRIDE_H << 16) | emit_transconv_blob.STRIDE_W,
          (emit_transconv_blob.PAD_TOP << 16) | emit_transconv_blob.PAD_BOTTOM,
          (emit_transconv_blob.PAD_LEFT << 16) | emit_transconv_blob.PAD_RIGHT)


def _weights():
    """The TFLite fixture's own ints, in **its** OHWI order.

    已提交 TFLite 夹具自己的那组整数，按**它的** OHWI 顺序。"""
    return emit_transconv_blob.field(
        emit_transconv_blob.OUT_C * emit_transconv_blob.KERNEL_H * emit_transconv_blob.KERNEL_W
        * emit_transconv_blob.IN_C, 777, -3, 3)


def _bias():
    return emit_transconv_blob.field(emit_transconv_blob.OUT_C, 99, -2, 2)


def _build_model(group=1, output_padding=(0, 0), auto_pad=None, dilations=(1, 1), pads=(1, 1, 1, 1)):
    """A one-operator graph: `tconv_x (NCHW) -> ConvTranspose -> tconv_y (NCHW)`.

    单算子图：`tconv_x (NCHW) -> ConvTranspose -> tconv_y (NCHW)`。"""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    ohwi = np.asarray(_weights(), dtype=np.float32).reshape(
        emit_transconv_blob.OUT_C, emit_transconv_blob.KERNEL_H, emit_transconv_blob.KERNEL_W,
        emit_transconv_blob.IN_C)
    # ONNX wants IOHW, which is the reverse of the permutation the importer applies.
    #
    # ONNX 要 IOHW，正是导入器施加的那个置换的反向。
    iohw = np.ascontiguousarray(ohwi.transpose(3, 0, 1, 2))

    initializers = [
        numpy_helper.from_array(iohw, name="tconv_w"),
        numpy_helper.from_array(np.asarray(_bias(), dtype=np.float32), name="tconv_b"),
    ]
    node = helper.make_node(
        "ConvTranspose", ["tconv_x", "tconv_w", "tconv_b"], ["tconv_y"], name="tconv",
        kernel_shape=[emit_transconv_blob.KERNEL_H, emit_transconv_blob.KERNEL_W],
        strides=[emit_transconv_blob.STRIDE_H, emit_transconv_blob.STRIDE_W],
        pads=list(pads), group=group, output_padding=list(output_padding), dilations=list(dilations))
    if auto_pad is not None:
        for attribute in node.attribute:
            if attribute.name == "auto_pad":
                attribute.s = auto_pad.encode()
                break
        else:
            node.attribute.append(helper.make_attribute("auto_pad", auto_pad))
    graph = helper.make_graph(
        [node], "onnx_transconv_twin",
        [helper.make_tensor_value_info(
            "tconv_x", TensorProto.FLOAT,
            [1, emit_transconv_blob.IN_C, emit_transconv_blob.IN_H, emit_transconv_blob.IN_W])],
        [helper.make_tensor_value_info("tconv_y", TensorProto.FLOAT, None)],
        initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = min(model.ir_version, 9)
    return model


def _graph_of(blob: bytes) -> dict:
    """`{slot name: (dims, payload bytes)}` plus the decoded nodes -- the part of a blob that is
    promised to be the same whichever front end wrote it.

    `{槽名: (尺寸, 载荷字节)}`，外加解码后的节点——blob 里"无论哪个前端写的都必须一样"的那部分。"""
    import struct

    _version, _nodes, _slots, slots = blobfmt.walk_slots(blob)
    graph = {}
    for entry in slots:
        start = entry["payload"]
        graph[entry["name"]] = (tuple(entry["dims"]),
                                blob[start:start + entry["byte_len"]])
    names = [entry["name"] for entry in slots]
    decoded = []
    # `blobfmt.nodes` returns the raw op **code** for a v2 blob (v4/v5 carry the name), so the code
    # is mapped back through the format's own table here rather than in each caller.
    #
    # `blobfmt.nodes` 对 v2 blob 返回的是算子**码**（v4/v5 才带名字），所以在这里用格式自己的表把码
    # 映射回去，而不是让每个调用方各自映射。
    code_to_name = {code: name for name, code in blobfmt.OP.items()}
    for op, act, inputs, outputs, params in blobfmt.nodes(blob):
        decoded.append((code_to_name.get(op, f"<{op}>"), act, tuple(names[ref] for ref in inputs),
                        tuple(names[ref] for ref in outputs), tuple(params)))
    return {"slots": graph, "nodes": decoded, "order": names}


def selftest() -> int:
    import numpy as np

    failures = []

    def expect(condition, message):
        if not condition:
            failures.append(message)
            print(f"[onnx-transconv] FAIL {message}")

    model = _build_model()
    problems = onnx_subset.check(model)
    if problems:
        print(f"[onnx-transconv] FAIL the twin was refused: {problems}")
        return 1
    print("[onnx-transconv] PASS the twin is inside the subset")

    blob = onnx_subset.translate(model)
    ours = _graph_of(blob)
    twin_blob = (emit_transconv_blob.FIXTURE / "model.blob").read_bytes()
    theirs = _graph_of(twin_blob)

    # 1. The node itself: the operator, its operands in the runtime's order, and the packed geometry.
    expect([node[0] for node in ours["nodes"]] == ["input", "transpose_conv"],
           f"the ONNX twin emitted {[node[0] for node in ours['nodes']]}, expected input + transpose_conv")
    ours_node = ours["nodes"][1]
    expect(ours_node[2] == ("tconv_x", "tconv_w", "tconv_b"),
           f"the twin's operands are {ours_node[2]}, expected (input, filter, bias)")
    expect(ours_node[4] == PACKED, f"the twin packed {ours_node[4]}, expected {PACKED}")

    # 2. Same graph as the committed TFLite fixture, slot by slot.
    expect(set(ours["slots"]) == set(theirs["slots"]),
           f"slot names differ: {sorted(set(ours['slots']) ^ set(theirs['slots']))}")
    for name in sorted(set(ours["slots"]) & set(theirs["slots"])):
        our_dims, our_payload = ours["slots"][name]
        their_dims, their_payload = theirs["slots"][name]
        expect(our_dims == their_dims, f"slot {name!r}: dims {our_dims} vs TFLite's {their_dims}")
        expect(our_payload == their_payload,
               f"slot {name!r}: payload differs from the TFLite fixture at byte "
               f"{next((i for i, (a, b) in enumerate(zip(our_payload, their_payload)) if a != b), -1)}")
    expect(ours_node[3] == theirs["nodes"][1][3] and ours_node[4] == theirs["nodes"][1][4],
           "the node's outputs or packed parameters differ from the TFLite fixture")

    # 3. The filter really is OHWI: the first float of the payload is the value at IOHW index
    #    (0,0,0,0), and the second is (0,0,0,1) -- an axis mistake shows up here and nowhere else.
    #
    # 滤波器确实是 OHWI：载荷的第一个浮点是 IOHW 下标 (0,0,0,0) 处的值，第二个是 (0,0,0,1)——轴的错误
    # 只在这里露出来，别处看不出来。
    ohwi = np.asarray(_weights(), dtype=np.float32).reshape(
        emit_transconv_blob.OUT_C, emit_transconv_blob.KERNEL_H, emit_transconv_blob.KERNEL_W,
        emit_transconv_blob.IN_C)
    filter_payload = ours["slots"]["tconv_w"][1]
    expect(filter_payload == ohwi.tobytes(), "the filter payload is not the OHWI permutation")

    # 4. Every spelling the runtime cannot compute is refused **by name**.
    #
    # 运行期算不出来的每一种拼法都必须**按名字**被拒绝。
    refusals = [
        ("group", dict(group=2), "group=2"),
        ("output_padding", dict(output_padding=(1, 1)), "output_padding"),
        ("auto_pad", dict(auto_pad="SAME_UPPER"), "auto_pad=SAME_UPPER"),
        ("dilations", dict(dilations=(2, 2)), "dilations=[2, 2]"),
        ("pads", dict(pads=(9, 9, 9, 9)), "pads"),
    ]
    for name, kwargs, needle in refusals:
        try:
            onnx_subset.translate(_build_model(**kwargs))
        except onnx_subset.Unsupported as exc:
            expect(needle in str(exc), f"{name}: the refusal does not name the cause: {exc}")
            print(f"[onnx-transconv] PASS {name} is refused: {str(exc).split(': ', 1)[-1][:70]}...")
        else:
            expect(False, f"{name}: an unsupported spelling was translated")

    if failures:
        print(f"[onnx-transconv] {len(failures)} problem(s)")
        return 1
    print(f"[onnx-transconv] OK (the twin lands on the committed TFLite graph: {len(ours['slots'])} "
          f"slot(s), packed {PACKED}, and five unsupported spellings are refused by name)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if not arguments.selftest:
        parser.error("only --selftest is implemented; this file is a fixture, not a converter")
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
