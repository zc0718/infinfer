#!/usr/bin/env python3
"""Import a **segmentation-shaped** ONNX graph and commit the blob the reader runs.

What "支持 seg" has to mean. A segmentation head is not one operator: it is a detection head plus a
prototype branch, and that branch is a `Conv -> ConvTranspose -> Conv` chain whose result is a
second graph output. Every piece of the chain existed in this library before the 2026-12-08 session
-- `transpose_conv` as a routine and a blob op code, the reader's two-output declaration -- and none
of them proved the **composition**: an operator can be right on its own and wrong once its output
becomes the next node's input.

So this fixture is that composition, and it is the smallest one that still has the shape of the real
thing:

    seg_x (1,2,3,4) -> Conv 1x1 -> seg_neck (1,4,3,4)
                    -> ConvTranspose 2x2 / stride 2 -> seg_proto (1,2,6,8)   [graph output]
                    -> Conv 1x1 -> seg_mask (1,1,6,8)                      [graph output]

The mask branch reads the **prototype**, which is what makes this a chain rather than three
operators that happen to sit in one file, and the two outputs are declared in the upstream head's
order (dense output first, prototype second).

The weights are small integers, so every number the graph computes is exact and the comparison
downstream can be equality rather than a tolerance -- the only kind of comparison that means
anything for a chain, because a shared tolerance lets one operator's error cancel another's.

`--selftest` recomputes everything and compares it to the **committed** files, so the fixture cannot
drift from the generator that made it.

"支持 seg" 必须是什么意思。分割头不是一个算子：它是检测头加一个原型分支，而那个分支是一条
`Conv -> ConvTranspose -> Conv` 链、结果作为图的第二个输出。这条链的每一块在 2026-12-08 之前就
已经在本库里存在——`transpose_conv` 有例程也有 blob 操作码、读取器有两输出声明——而没有一块证明过
**组合**：一个算子可以自己是正确的，一旦它的输出成为下一个节点的输入就变错。

所以这份夹具就是那个组合，而且取成"最小但仍然有真东西的形状"：mask 分支吃的是**原型**，这正是它
成为一条链、而不是三个恰好放在一个文件里的算子的原因；两个输出按上游头部的顺序声明（先稠密输出、
后原型）。

权重是小整数，于是图算出的每个数都精确，下游比较可以是相等而不是容差——对一条链来说这是唯一有意义
的比较，因为共享的容差会让一个算子的误差抵掉另一个的。

`--selftest` 重算一切并与**已提交**的文件比较，于是夹具不可能与造它的生成器漂开。

Requires `onnx`.

Usage:
    python3 .github/project/qa/prep/emit_onnx_seg_blob.py --selftest
"""

import argparse
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402
import onnx_subset  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "seg_head"

IN_H, IN_W, IN_C = 3, 4, 2
NECK_C = 4
PROTO_C = 2
KERNEL, STRIDE = 2, 2
PROTO_H = (IN_H - 1) * STRIDE + KERNEL
PROTO_W = (IN_W - 1) * STRIDE + KERNEL


def _integers(count, seed, low, high):
    """The same generator the other fixtures use: small integers, exact in fp32.

    与其它夹具同一个生成器：小整数，在 fp32 里精确。"""
    values = []
    state = seed
    span = (high - low) + 1
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        values.append(float(low + ((state >> 16) % span)))
    return values


def weights():
    """`(neck 1x1 conv as OIHW, prototype filter as IOHW, mask 1x1 conv as OIHW)`.

    The prototype filter is **IOHW** because that is ONNX's storage order for `ConvTranspose`; the
    importer is the thing that has to permute it, and a reference that permuted it the same way by
    accident would be no reference at all -- so this side keeps ONNX's order and the reference
    indexes it as `(in_channel, out_channel, kh, kw)`.

    `(neck 1x1 卷积，OIHW)、(原型滤波器，IOHW)、(mask 1x1 卷积，OIHW)`。

    原型滤波器是 **IOHW**，因为那是 ONNX 对 `ConvTranspose` 的存储顺序；该做置换的是导入器，而一个
    恰好也这样置换的参考实现就根本不算参考——所以这一侧保持 ONNX 的顺序，参考实现按
    `(输入通道, 输出通道, kh, kw)` 索引它。"""
    neck = _integers(NECK_C * IN_C, 2024, -2, 2)
    proto = _integers(IN_C * NECK_C * KERNEL * KERNEL, 77, -2, 2)
    mask = _integers(1 * PROTO_C, 31, -2, 2)
    return neck, proto, mask


def input_values():
    return _integers(IN_H * IN_W * IN_C, 90210, -3, 3)


def build_model():
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    neck, proto, mask = weights()
    initializers = [
        numpy_helper.from_array(np.asarray(neck, dtype=np.float32).reshape(NECK_C, IN_C, 1, 1),
                                name="seg_w1"),
        numpy_helper.from_array(np.asarray(proto, dtype=np.float32).reshape(
            NECK_C, PROTO_C, KERNEL, KERNEL), name="seg_wt"),
        numpy_helper.from_array(np.asarray(mask, dtype=np.float32).reshape(1, PROTO_C, 1, 1),
                                name="seg_w2"),
    ]
    nodes = [
        helper.make_node("Conv", ["seg_x", "seg_w1"], ["seg_neck"], name="neck",
                         kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("ConvTranspose", ["seg_neck", "seg_wt"], ["seg_proto"], name="proto",
                         kernel_shape=[KERNEL, KERNEL], strides=[STRIDE, STRIDE],
                         pads=[0, 0, 0, 0]),
        helper.make_node("Conv", ["seg_proto", "seg_w2"], ["seg_mask"], name="mask",
                         kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0]),
    ]
    graph = helper.make_graph(
        nodes, "onnx_seg_head",
        [helper.make_tensor_value_info("seg_x", TensorProto.FLOAT, [1, IN_C, IN_H, IN_W])],
        [helper.make_tensor_value_info("seg_mask", TensorProto.FLOAT, None),
         helper.make_tensor_value_info("seg_proto", TensorProto.FLOAT, None)],
        initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = min(model.ir_version, 9)
    return model


def reference(values):
    """The three stages by hand, in NHWC: `(neck, proto, mask)`.

    No numpy contraction anywhere, so this cannot inherit a mistake from the library's own layout;
    every loop is written from the tensor's meaning rather than from the code being tested.

    三段手写，按 NHWC：`(neck, proto, mask)`。

    全程不用 numpy 的收缩运算，于是它不可能从库自己的布局里继承一个错误；每个循环都从张量的含义写，
    而不是从被测试的代码写。"""
    neck_w, proto_w, mask_w = weights()

    neck = [0.0] * (IN_H * IN_W * NECK_C)
    for h in range(IN_H):
        for w in range(IN_W):
            for o in range(NECK_C):
                total = 0.0
                for c in range(IN_C):
                    total += values[((h * IN_W) + w) * IN_C + c] * neck_w[(o * IN_C) + c]
                neck[((h * IN_W) + w) * NECK_C + o] = total

    # A transpose convolution written from the **input's** side: each pixel scatters its
    # contribution. That is the opposite direction to the runtime's output-driven loop, which is
    # exactly why it is a useful reference -- the two cannot share a mistake.
    #
    # 转置卷积从**输入**那一侧写：每个像素把自己的贡献撒出去。这与运行期从输出驱动的循环方向相反，
    # 正是它作为参考有用的原因——两者不可能共有一个错误。
    proto = [0.0] * (PROTO_H * PROTO_W * PROTO_C)
    for h in range(IN_H):
        for w in range(IN_W):
            for c in range(NECK_C):
                source = neck[((h * IN_W) + w) * NECK_C + c]
                for o in range(PROTO_C):
                    for kh in range(KERNEL):
                        for kw in range(KERNEL):
                            tap = proto_w[(((c * PROTO_C + o) * KERNEL + kh) * KERNEL) + kw]
                            proto[(((h * STRIDE + kh) * PROTO_W) + (w * STRIDE + kw)) * PROTO_C + o] += (
                                source * tap)

    mask_out = [0.0] * (PROTO_H * PROTO_W)
    for p in range(PROTO_H * PROTO_W):
        total = 0.0
        for c in range(PROTO_C):
            total += proto[(p * PROTO_C) + c] * mask_w[c]
        mask_out[p] = total
    return neck, proto, mask_out


def _floats(values):
    return b"".join(struct.pack("<f", value) for value in values)


def expected_files():
    """`({filename: bytes}, blob)` -- what a clean generation produces and what must be committed.

    `({文件名: 字节}, blob)`——一次干净生成会产生的东西，也正是必须被提交的东西。"""
    blob = onnx_subset.translate(build_model())
    _neck, proto, mask = reference(input_values())
    return {
        "model.blob": blob,
        "input.f32": _floats(input_values()),
        "expect_proto.f32": _floats(proto),
        "expect_mask.f32": _floats(mask),
    }, blob


def manifest_for(blob):
    return {
        "graph": "seg_head",
        "blob_version": blobfmt.VERSION_V5,
        "blob_bytes": len(blob),
        "input": [1, IN_H, IN_W, IN_C],
        "outputs": [[1, PROTO_H, PROTO_W, 1], [1, PROTO_H, PROTO_W, PROTO_C]],
        "output_order": ["seg_mask", "seg_proto"],
        "note": ("a segmentation head's shape: Conv -> ConvTranspose -> Conv, the mask branch "
                 "reading the prototype. Two graph outputs in the upstream head's order; the mask "
                 "assembly itself happens outside the graph, as it does upstream."),
    }


def selftest() -> int:
    failures = []

    def expect(condition, message):
        if not condition:
            failures.append(message)
            print(f"[onnx-seg] FAIL {message}")

    model = build_model()
    problems = onnx_subset.check(model)
    if problems:
        print(f"[onnx-seg] FAIL the seg-shaped model was refused: {problems}")
        return 1
    print("[onnx-seg] PASS the seg-shaped model is inside the subset")

    files, blob = expected_files()
    code_to_name = {code: name for name, code in blobfmt.OP.items()}
    decoded = [(code_to_name.get(op, f"<{op}>"), inputs, outputs, params)
               for op, _act, inputs, outputs, params in blobfmt.nodes(blob)]
    sequence = [entry[0] for entry in decoded]
    expect(sequence == ["input", "conv2d", "transpose_conv", "conv2d", "output"],
           f"the blob decodes as {sequence}, expected input/conv2d/transpose_conv/conv2d/output")

    _version, _node_count, _slot_count, slots = blobfmt.walk_slots(blob)
    names = [entry["name"] for entry in slots]
    dims = {entry["name"]: tuple(entry["dims"]) for entry in slots}
    expect(dims.get("seg_neck") == (1, IN_H, IN_W, NECK_C), f"seg_neck is {dims.get('seg_neck')}")
    expect(dims.get("seg_proto") == (1, PROTO_H, PROTO_W, PROTO_C),
           f"seg_proto is {dims.get('seg_proto')}, expected (1,{PROTO_H},{PROTO_W},{PROTO_C})")
    expect(dims.get("seg_mask") == (1, PROTO_H, PROTO_W, 1), f"seg_mask is {dims.get('seg_mask')}")

    # The two graph outputs are **declared**, in the model's order: the reader can only answer
    # "which slots are the answer" if the blob says so. The declaration lives in the node's
    # **inputs**, because an `output` node produces nothing -- it names what is already there.
    #
    # 两个图输出被**声明**出来，顺序就是模型的顺序：只有 blob 说了，读取器才能回答"哪些槽是答案"。
    # 声明住在节点的**输入**列表里，因为 `output` 节点自己不产出任何东西——它点名已经在那里的是哪些。
    declared = tuple(names[ref] for ref in decoded[-1][1])
    expect(declared == ("seg_mask", "seg_proto"),
           f"the output declaration names {declared}, expected ('seg_mask', 'seg_proto')")

    if not FIXTURE.is_dir():
        print(f"[onnx-seg] FAIL the fixture directory is missing: {FIXTURE}")
        return 1
    for name, data in files.items():
        committed = FIXTURE / name
        if not committed.is_file():
            failures.append(f"{name} is not committed")
        elif committed.read_bytes() != data:
            failures.append(f"{name} differs from what the generator produces")
    manifest_file = FIXTURE / "manifest.json"
    if not manifest_file.is_file():
        failures.append("manifest.json is not committed")
    elif json.loads(manifest_file.read_text(encoding="utf-8")) != manifest_for(blob):
        failures.append("manifest.json does not match the generator")

    if failures:
        print(f"[onnx-seg] {len(failures)} problem(s)")
        return 1
    print(f"[onnx-seg] OK ({len(blob)} B blob decodes as a five-node segmentation head "
          f"(input/conv2d/transpose_conv/conv2d/output), both outputs declared in the model's "
          f"order, and the committed blob/input/expectations are what this generator produces)")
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
