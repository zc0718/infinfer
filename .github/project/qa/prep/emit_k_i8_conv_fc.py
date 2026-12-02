"""A v3 blob whose int8 graph mixes the two operator families the reader dispatches on.

Why a second fixture rather than a bigger first one: `k2_i8_conv` proves a *chain of one operator*
runs, and its expectations are re-derived here in Python. The claim this file exists to make is
different -- **the reader picks the arm from the operator the model declares, and two different
int8 operators can share one arena** -- so the graph has to contain one of each. A convolution that
took its operands from the wrong slot, or an FC that read the convolution's scales, changes these
bytes.

Everything numeric is imported from `emit_k2_i8_blob` on purpose. A second transcription of the
fixed-point rule would be a second definition, and the two would drift exactly on the boundary
values that make this format worth having.

为什么另起一份夹具而不是把第一份做大：`k2_i8_conv` 证明的是「同一种算子的链」能跑，它的期望值也在
这里用 Python 重算。本文件要主张的是另一件事——**读取器按模型声明的算子选分支，而且两种不同的 int8
算子能共用一块 arena**——所以图里必须各有一个。卷积从错的槽取操作数、或 FC 读了卷积的 scale，都会
改变这些字节。

所有数值都刻意从 `emit_k2_i8_blob` 导入。把定点规则再转写一遍就是第二个定义，而两者会恰好在那些让
这个格式值得存在的边界值上漂移。
"""
import argparse
import hashlib
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402
import emit_k2_i8_blob as k2  # noqa: E402

IN_H = 5
IN_W = 5
IN_C = 4
KERNEL = k2.KERNEL  # 3, so the convolution reference below is reused rather than re-written
CONV_OUT_C = 3
MID_H = IN_H - KERNEL + 1
MID_W = IN_W - KERNEL + 1
FC_OUT = 5

INPUT_SCALE = 0.03125
MID_SCALE = 0.05
MID_ZERO_POINT = -4
# The FC output keeps a non-zero zero point and the mid slot keeps a non-zero one too: a middle
# tensor with a non-zero zero point is exactly what an FC can take (the correction is folded into
# the bias), and an all-zero-point fixture would not exercise that fold at all.
# FC 输出保留非零零点，中间槽也保留：非零零点的中间张量正是 FC 能接的（校正折进偏置），
# 而全零点的夹具根本碰不到那次折叠。
FC_SCALE = 0.02
FC_ZERO_POINT = 7

CONV_SCALES = [0.010, 0.014, 0.018]
FC_SCALES = [0.011, 0.013, 0.017, 0.019, 0.023]


def weights():
    conv_weights = []
    for oc in range(CONV_OUT_C):
        channel = []
        for ky in range(KERNEL):
            row = []
            for kx in range(KERNEL):
                row.append([(((oc * 11) + (ky * 5) + (kx * 3) + ci) % 37) - 18 for ci in range(IN_C)])
            channel.append(row)
        conv_weights.append(channel)
    conv_bias = [-13, 7, 25]
    fc_weights = [[(((oc * 7) + i) % 29) - 14 for i in range(MID_H * MID_W * CONV_OUT_C)] for oc in range(FC_OUT)]
    fc_bias = [31, -17, 5, -9, 12]
    return conv_weights, conv_bias, fc_weights, fc_bias


def fc_stage(values, fc_weights, fc_bias, input_scale, input_zero_point, output_scale, output_zero_point):
    """One fully-connected layer, from the definition: a raw integer dot product, the zero-point
    correction folded into the bias, then the same fixed-point requantisation the convolution uses.

    一层全连接，按定义写出：纯整数点积、零点校正折进偏置，然后用与卷积同一套定点再量化。
    """
    out = []
    for oc, row in enumerate(fc_weights):
        accumulator = sum(values[i] * row[i] for i in range(len(values)))
        correction = input_zero_point * sum(row) if input_zero_point else 0
        ratio = (k2.as_f32(input_scale) * k2.as_f32(FC_SCALES[oc])) / k2.as_f32(output_scale)
        out.append(k2.requant(accumulator - correction, fc_bias[oc], k2.quantize_multiplier(ratio),
                              output_zero_point))
    return out


def reference(input_bytes, conv_weights, conv_bias, fc_weights, fc_bias):
    activations = [k2.as_i8(b) for b in input_bytes]
    middle = k2.reference_stage(activations, IN_H, IN_W, IN_C, conv_weights, conv_bias, CONV_SCALES, 0, 1,
                                INPUT_SCALE, MID_SCALE, MID_ZERO_POINT)
    return fc_stage(middle, fc_weights, fc_bias, MID_SCALE, MID_ZERO_POINT, FC_SCALE, FC_ZERO_POINT)


def build(out_dir: pathlib.Path):
    input_values = [(((i * 17) % 89) - 44) for i in range(IN_H * IN_W * IN_C)]
    input_bytes = k2.quantise_input(input_values)
    conv_weights, conv_bias, fc_weights, fc_bias = weights()

    def flatten_conv(filters):
        body = bytearray()
        for oc in range(len(filters)):
            for ky in range(KERNEL):
                for kx in range(KERNEL):
                    for ci in range(len(filters[oc][ky][kx])):
                        body.append(filters[oc][ky][kx][ci] & 0xFF)
        return bytes(body)

    fc_flat = bytearray()
    for row in fc_weights:
        for value in row:
            fc_flat.append(value & 0xFF)

    slots = [
        ("input", [1, IN_H, IN_W, IN_C], b"", blobfmt.DTYPE_I8,
         {"kind": "tensor", "scale": INPUT_SCALE, "zero_point": 0}),
        ("conv_w", [CONV_OUT_C, KERNEL, KERNEL, IN_C], flatten_conv(conv_weights), blobfmt.DTYPE_I8,
         {"kind": "channel", "scale": CONV_SCALES[0], "zero_point": 0, "channel_scales": CONV_SCALES}),
        ("conv_b", [CONV_OUT_C], struct.pack(f"<{CONV_OUT_C}i", *conv_bias), blobfmt.DTYPE_I32, None),
        ("mid", [1, MID_H, MID_W, CONV_OUT_C], b"", blobfmt.DTYPE_I8,
         {"kind": "tensor", "scale": MID_SCALE, "zero_point": MID_ZERO_POINT}),
        ("fc_w", [FC_OUT, MID_H * MID_W * CONV_OUT_C], bytes(fc_flat), blobfmt.DTYPE_I8,
         {"kind": "channel", "scale": FC_SCALES[0], "zero_point": 0, "channel_scales": FC_SCALES}),
        ("fc_b", [FC_OUT], struct.pack(f"<{FC_OUT}i", *fc_bias), blobfmt.DTYPE_I32, None),
        ("out", [1, FC_OUT], b"", blobfmt.DTYPE_I8,
         {"kind": "tensor", "scale": FC_SCALE, "zero_point": FC_ZERO_POINT}),
    ]
    nodes = [
        {"op": "input", "out": "input"},
        {"op": "conv2d", "in": "input", "out": "mid", "w": "conv_w", "b": "conv_b", "p": (KERNEL, 1, 0, 1)},
        {"op": "fc", "in": "mid", "out": "out", "w": "fc_w", "b": "fc_b", "p": (0, 0, 0, 0)},
    ]
    blob = blobfmt.build(slots, nodes, version=blobfmt.VERSION)
    expected = reference(input_bytes, conv_weights, conv_bias, fc_weights, fc_bias)
    expect = bytes(bytearray((v & 0xFF) for v in expected))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.i8").write_bytes(input_bytes)
    (out_dir / "expect.i8").write_bytes(expect)
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "k_i8_conv_fc",
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "blob_sha256": hashlib.sha256(blob).hexdigest()[:16],
        "input_dims": [1, IN_H, IN_W, IN_C],
        "output_dims": [1, FC_OUT],
        "stages": ["conv2d(dense)", "fc"],
        "mid_zero_point": MID_ZERO_POINT,
        "fc_zero_point": FC_ZERO_POINT,
        "note": ("two int8 operators in one graph: the reader must pick each arm from the blob's "
                 "own node table, and the FC's non-zero input zero point must be folded into its "
                 "bias the same way the convolution folds it"),
    }, indent=2) + "\n")
    return blob, input_bytes, expect, expected


def selftest():
    """Re-derive the fixture in memory and check what makes it usable.

    Unlike `k2_i8_conv` this fixture is not regenerated by CI: the arithmetic is, but the committed
    bytes are the evidence. So the selftest's job is narrower -- the expectation must be
    reproducible from this file's own inputs, and the two stages must not saturate (a saturated
    fixture cannot tell a wrong scale from a wrong operator).

    fixture 值得入库，需要这两条：期望值能从本文件自己的输入复现，且两个阶段都不饱和（饱和的夹具分不清
    “scale 错了”和“算子错了”）。
    """
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, input_bytes, expect, expected = build(pathlib.Path(scratch))
        version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION, f"version {version}"
        assert node_count == 3, f"{node_count} nodes"
        assert slot_count == 7, f"{slot_count} slots"
        by_name = {entry["name"]: entry for entry in slots}
        assert by_name["mid"]["quant"]["zero_point"] == MID_ZERO_POINT, "mid zero point"
        assert by_name["fc_w"]["dtype"] == blobfmt.DTYPE_I8, "fc weights are int8"
        assert by_name["fc_b"]["dtype"] == blobfmt.DTYPE_I32, "fc bias is int32"
        again = reference(input_bytes, *weights())
        assert again == expected, "the reference is not deterministic"
        assert not any(v in (-128, 127) for v in expected), "the fixture saturates; pick smaller weights"
        return blob, expect, expected

    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[4] / "test_package"
                                              / "resources" / "kat" / "k_i8_conv_fc"),
                        help="directory for model.blob / input.i8 / expect.i8 / manifest.json")
    parser.add_argument("--selftest", action="store_true", help="check the fixture's own claims")
    args = parser.parse_args()

    if args.selftest:
        _blob, _expect, expected = selftest()
        print(f"[emit_k_i8_conv_fc] selftest OK (expected {expected})")
        return 0
    blob, _input_bytes, expect, expected = build(pathlib.Path(args.out))
    print(f"[emit_k_i8_conv_fc] v{blobfmt.VERSION} blob {len(blob)} B -> {args.out}")
    print(f"[emit_k_i8_conv_fc] expected {len(expect)} B: {expected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
