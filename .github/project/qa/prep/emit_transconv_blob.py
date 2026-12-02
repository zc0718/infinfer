#!/usr/bin/env python3
"""Emit the transpose-convolution fixture: a blob, its input and an expectation.

The operator's own unit test compares against a reference written from the input's side. This one
exists for the **blob path**: it checks that the packed geometry in a node decodes back into the
same convolution, that the reader hands the operator the operands in the order it expects, and that
the output extent the graph declared is the extent the arithmetic produces.

The expectation is computed here from the declaration -- the scatter form, walking the input and
spreading each pixel's contribution -- over the same `int` weights the blob carries, so all the
arithmetic is exact and the comparison downstream is equality rather than a tolerance.

算子自己的单元测试对着"从输入侧写"的参考比。这一份是为 **blob 路径**存在的：检查节点里打包的几何
能解码回同一个卷积、读取器按它期望的顺序把操作数交给算子、图声明的输出尺寸就是算术产出的尺寸。

期望值在这里从声明算出来——撒点形式，走输入、把每个像素的贡献摊开——用的就是 blob 携带的那组小整数
权重，所以算术精确，下游比较是**相等**而不是容差。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "transconv"

IN_H, IN_W, IN_C = 3, 4, 2
OUT_C, KERNEL_H, KERNEL_W = 3, 3, 3
STRIDE_H, STRIDE_W = 2, 2
PAD_TOP, PAD_BOTTOM = 1, 1
PAD_LEFT, PAD_RIGHT = 1, 1
OUT_H = (IN_H - 1) * STRIDE_H + KERNEL_H - PAD_TOP - PAD_BOTTOM
OUT_W = (IN_W - 1) * STRIDE_W + KERNEL_W - PAD_LEFT - PAD_RIGHT


def field(count: int, seed: int, low: int, high: int) -> list:
    """A deterministic field of small integers: exact in fp32, so equality is honest.

    小整数的确定性序列：在 fp32 里精确，于是"相等"这个判据是诚实的。"""
    values = []
    state = seed
    span = (high - low) + 1
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        values.append(float(low + ((state >> 16) % span)))
    return values


def payload(values: list) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def reference(inputs: list, weights: list, bias: list) -> list:
    """The declaration, from the input's side: every pixel spreads into the output it reaches.

    定义，从输入侧写：每个像素摊进它能到达的输出位置。"""
    out = [0.0] * (OUT_H * OUT_W * OUT_C)
    for oh in range(OUT_H):
        for ow in range(OUT_W):
            for oc in range(OUT_C):
                out[((oh * OUT_W) + ow) * OUT_C + oc] = bias[oc]
    for ih in range(IN_H):
        for iw in range(IN_W):
            for kh in range(KERNEL_H):
                oh = (ih * STRIDE_H) - PAD_TOP + kh
                if oh < 0 or oh >= OUT_H:
                    continue
                for kw in range(KERNEL_W):
                    ow = (iw * STRIDE_W) - PAD_LEFT + kw
                    if ow < 0 or ow >= OUT_W:
                        continue
                    for oc in range(OUT_C):
                        accumulator = 0.0
                        for ic in range(IN_C):
                            x = inputs[((ih * IN_W) + iw) * IN_C + ic]
                            # OHWI: `[out_channels, kernel_h, kernel_w, in_channels]`.
                            w = weights[((((oc * KERNEL_H) + kh) * KERNEL_W) + kw) * IN_C + ic]
                            accumulator += x * w
                        out[((oh * OUT_W) + ow) * OUT_C + oc] += accumulator
    return out


def build(out_dir: pathlib.Path):
    inputs = field(IN_H * IN_W * IN_C, 12345, -4, 4)
    weights = field(OUT_C * KERNEL_H * KERNEL_W * IN_C, 777, -3, 3)
    bias = field(OUT_C, 99, -2, 2)

    specs = [
        ("tconv_x", [1, IN_H, IN_W, IN_C], b"", blobfmt.DTYPE_F32, None),
        ("tconv_w", [OUT_C, KERNEL_H, KERNEL_W, IN_C], payload(weights), blobfmt.DTYPE_F32, None),
        ("tconv_b", [OUT_C], payload(bias), blobfmt.DTYPE_F32, None),
        ("tconv_y", [1, OUT_H, OUT_W, OUT_C], b"", blobfmt.DTYPE_F32, None),
    ]
    packed = ((KERNEL_H << 16) | KERNEL_W, (STRIDE_H << 16) | STRIDE_W,
              (PAD_TOP << 16) | PAD_BOTTOM, (PAD_LEFT << 16) | PAD_RIGHT)
    node = {"op": "transpose_conv", "in": "tconv_x", "w": "tconv_w", "b": "tconv_b",
            "out": "tconv_y", "p": packed}
    blob = blobfmt.build(specs, [{"op": "input", "out": "tconv_x"}, node])
    expected = reference(inputs, weights, bias)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.f32").write_bytes(payload(inputs))
    (out_dir / "expect.f32").write_bytes(payload(expected))
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "transpose_conv",
        "blob_version": 2,
        "blob_bytes": len(blob),
        "input": [1, IN_H, IN_W, IN_C],
        "filter": [OUT_C, KERNEL_H, KERNEL_W, IN_C],
        "output": [1, OUT_H, OUT_W, OUT_C],
        "stride": [STRIDE_H, STRIDE_W],
        "padding": [PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT],
        "note": ("the filter is OHWI, the layout the real models carry; the padding is four "
                 "numbers because an odd total does not split evenly"),
    }, indent=2) + "\n")
    return blob, expected


def build_i8(out_dir: pathlib.Path):
    """The same geometry in int8. Scales are one throughout, and the filter carries one scale per
    output channel, so the requantisation is an exact copy with a clamp and this fixture exercises
    **the per-channel branch and the integer reference** rather than a rounding rule.

    同一几何的 int8 版本。全程 scale 为一，滤波器每个输出通道一个 scale，于是再量化是带截断的精确复制，
    这份夹具因此考的是**逐通道分支与整数参考**，而不是某条舍入规则。
    """
    inputs = [int(value) for value in field(IN_H * IN_W * IN_C, 12345, -4, 4)]
    weights = [int(value) for value in field(OUT_C * KERNEL_H * KERNEL_W * IN_C, 777, -3, 3)]
    bias = [int(value) for value in field(OUT_C, 99, -2, 2)]

    def scatter() -> list:
        accum = [[[bias[oc] for oc in range(OUT_C)] for _ in range(OUT_W)] for _ in range(OUT_H)]
        for ih in range(IN_H):
            for iw in range(IN_W):
                for kh in range(KERNEL_H):
                    oh = (ih * STRIDE_H) - PAD_TOP + kh
                    if oh < 0 or oh >= OUT_H:
                        continue
                    for kw in range(KERNEL_W):
                        ow = (iw * STRIDE_W) - PAD_LEFT + kw
                        if ow < 0 or ow >= OUT_W:
                            continue
                        for oc in range(OUT_C):
                            total = 0
                            for ic in range(IN_C):
                                total += inputs[((ih * IN_W) + iw) * IN_C + ic] * \
                                         weights[((((oc * KERNEL_H) + kh) * KERNEL_W) + kw) * IN_C + ic]
                            accum[oh][ow][oc] += total
        return [max(-128, min(127, accum[oh][ow][oc]))
                for oh in range(OUT_H) for ow in range(OUT_W) for oc in range(OUT_C)]

    expected = scatter()
    slots = [
        ("tconv_x", [1, IN_H, IN_W, IN_C], b"", blobfmt.DTYPE_I8,
         {"kind": "tensor", "scale": 1.0, "zero_point": 0}),
        ("tconv_w", [OUT_C, KERNEL_H, KERNEL_W, IN_C], bytes((value & 0xFF) for value in weights),
         blobfmt.DTYPE_I8, {"kind": "channel", "scale": 1.0, "zero_point": 0,
                            "channel_scales": [1.0] * OUT_C}),
        ("tconv_b", [OUT_C], struct.pack(f"<{OUT_C}i", *bias), blobfmt.DTYPE_I32, None),
        ("tconv_y", [1, OUT_H, OUT_W, OUT_C], b"", blobfmt.DTYPE_I8,
         {"kind": "tensor", "scale": 1.0, "zero_point": 0}),
    ]
    packed = ((KERNEL_H << 16) | KERNEL_W, (STRIDE_H << 16) | STRIDE_W,
              (PAD_TOP << 16) | PAD_BOTTOM, (PAD_LEFT << 16) | PAD_RIGHT)
    node = {"op": "transpose_conv", "in": "tconv_x", "w": "tconv_w", "b": "tconv_b",
            "out": "tconv_y", "p": packed}
    blob = blobfmt.build(slots, [{"op": "input", "out": "tconv_x"}, node], version=blobfmt.VERSION)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.i8").write_bytes(bytes((value & 0xFF) for value in inputs))
    (out_dir / "expect.i8").write_bytes(bytes((value & 0xFF) for value in expected))
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "transpose_conv_i8",
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "note": "int8 weights with one scale per output channel, and an int32 bias",
    }, indent=2) + "\n")
    return blob, expected


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, expected = build(pathlib.Path(scratch))
        version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V2, f"version {version}"
        assert node_count == 2, f"{node_count} nodes"
        assert slot_count == 4, f"{slot_count} slots"
        decoded = blobfmt.nodes(blob)
        assert decoded[1][0] == blobfmt.OP["transpose_conv"], "the node is not the transpose conv"
        assert (PACKED := decoded[1][4]) == ((3 << 16) | 3, (2 << 16) | 2, (1 << 16) | 1,
                                            (1 << 16) | 1), f"packed {PACKED}"
        assert len(decoded[1][2]) == 3 and len(decoded[1][3]) == 1, "operand counts"
        # The geometry in the record is the geometry the slots carry: a decoder that trusted one
        # and not the other would still run, so both are checked here.
        # 记录里的几何就是槽携带的几何：只信一边的解码器照样能跑，所以两边都在这里查。
        assert slots[1]["dims"][:4] == [OUT_C, KERNEL_H, KERNEL_W, IN_C], slots[1]["dims"]
        assert slots[3]["dims"][:4] == [1, OUT_H, OUT_W, OUT_C], slots[3]["dims"]
        assert len(expected) == OUT_H * OUT_W * OUT_C, f"{len(expected)} outputs"
        assert reference(field(IN_H * IN_W * IN_C, 12345, -4, 4),
                         field(OUT_C * KERNEL_H * KERNEL_W * IN_C, 777, -3, 3),
                         field(OUT_C, 99, -2, 2)) == expected, "the reference is not deterministic"
        return blob, expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(FIXTURE))
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        blob, expected = selftest()
        print(f"[emit_transconv_blob] selftest OK ({len(blob)} B, {len(expected)} outputs, "
              f"out {OUT_H}x{OUT_W}x{OUT_C}, argmax first = {expected.index(max(expected))})")
        return 0
    target = pathlib.Path(arguments.out)
    blob, expected = build(target)
    print(f"[emit_transconv_blob] {len(blob)} B, {len(expected)} outputs -> {target}")
    i8_target = target.parent / "transconv_i8"
    i8_blob, i8_expected = build_i8(i8_target)
    print(f"[emit_transconv_blob] int8: {len(i8_blob)} B, {len(i8_expected)} outputs -> {i8_target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
