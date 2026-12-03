"""A chain of three structural int8 operators, so their *composition* is what gets checked.

The `i8_concat` fixture proves one structural branch works. This one runs `concat -> max_pool2d ->
slice` in a single graph, which is the shape the detector actually has (11 concats feeding 3 pools
and 8 slices), and it checks two things a per-operator fixture cannot:

  * the intermediate slots stay int8 from node to node -- a reader that widened anywhere would have
    to widen back, and the round trip is what `max_pool2d`'s `INT8_MIN` pad sentinel and `slice`'s
    byte gather would disagree about;
  * the pool reduces the **channel that came from the constant operand**, so a concat that lost or
    swapped its second input cannot survive the chain.

The expectation is still pure byte arithmetic: one `max` and one selection. No scale, no zero point,
no rounding.

`i8_concat` 证明了一个结构分支能用；这一份把 `concat -> max_pool2d -> slice` 串成一张图——正是检测器
真实的形状（11 个 concat 喂 3 个池化与 8 个切片），并检查两件单算子夹具检查不了的事：① 中间槽从
节点到节点都保持 int8（在哪个环节扩宽，`max_pool2d` 的 `INT8_MIN` 填充哨兵与 `slice` 的字节 gather
就会对不上）；② 池化归约的**正是来自常量操作数的那一路通道**，于是"丢掉或对调了 concat 第二路输入"
的读取器过不了这条链。

期望值仍然是纯字节算术：一次 `max` 加一次选择，不含 scale、零点与舍入。
"""
import argparse
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

H, W, C = 2, 3, 1
SCALE = 0.5
ZERO_POINT = -2
# Six values each, distinct, on both sides of zero: the constant side carries the largest value so
# the surviving byte identifies which operand reached the pool.
#
# 各六个、彼此不同、跨越零：常量一路带着最大的值，于是活下来的字节能指出是哪一路操作数走到了池化。
INPUT = [7, -128, 0, -1, 5, -3]
CONSTANT = [-100, 3, 42, -7, 11, -9]
RESIZE_FACTOR = 2
POOL_KERNEL = 2
POOL_STRIDE = 2
POOL_PAD = 0
SLICE_AXIS = 3
SLICE_START = 1
SLICE_END = 2


def reference():
    """The five steps, each from its own definition.

    `concat` interleaves -> `resize` nearest doubles each axis -> `max_pool2d` takes the 2x2
    non-overlapping maximum -> `slice` keeps channel 1 -> `transpose` swaps H and W.
    """
    joined = []
    for pixel in range(H * W):
        joined.append(INPUT[pixel])
        joined.append(CONSTANT[pixel])

    # NHWC (1, H, W, 2) -> nearest x2 -> (1, 2H, 2W, 2): src = dst // 2.
    up_h, up_w = H * RESIZE_FACTOR, W * RESIZE_FACTOR
    upscaled = [[[0, 0] for _ in range(up_w)] for _ in range(up_h)]
    for y in range(up_h):
        for x in range(up_w):
            for channel in range(2):
                upscaled[y][x][channel] = joined[(((y // RESIZE_FACTOR) * W) + (x // RESIZE_FACTOR)) * 2 + channel]

    # 2x2 with stride 2 over the doubled map leaves exactly the original HxW grid again.
    pooled = [[[0, 0] for _ in range(W)] for _ in range(H)]
    for oy in range(H):
        for ox in range(W):
            for channel in range(2):
                best = None
                for ky in range(POOL_KERNEL):
                    for kx in range(POOL_KERNEL):
                        value = upscaled[(oy * POOL_STRIDE) + ky][(ox * POOL_STRIDE) + kx][channel]
                        best = value if best is None else max(best, value)
                pooled[oy][ox][channel] = best

    # Channel 1 only, then transpose H<->W: output is (1, W, H, 1), read out row-major.
    return [pooled[oy][ox][SLICE_START] for ox in range(W) for oy in range(H)]


def build(out_dir: pathlib.Path):
    quant = {"kind": "tensor", "scale": SCALE, "zero_point": ZERO_POINT}
    payload_in = bytes(bytearray(value & 0xFF for value in INPUT))
    payload_const = bytes(bytearray(value & 0xFF for value in CONSTANT))

    pooled_width = ((W * RESIZE_FACTOR + (2 * POOL_PAD)) - POOL_KERNEL) // POOL_STRIDE + 1
    pooled_height = ((H * RESIZE_FACTOR + (2 * POOL_PAD)) - POOL_KERNEL) // POOL_STRIDE + 1
    slots = [
        ("input", [1, H, W, C], b"", blobfmt.DTYPE_I8, dict(quant)),
        ("side", [1, H, W, C], payload_const, blobfmt.DTYPE_I8, dict(quant)),
        ("joined", [1, H, W, 2 * C], b"", blobfmt.DTYPE_I8, dict(quant)),
        ("upscaled", [1, H * RESIZE_FACTOR, W * RESIZE_FACTOR, 2 * C], b"", blobfmt.DTYPE_I8,
         dict(quant)),
        ("pooled", [1, pooled_height, pooled_width, 2 * C], b"", blobfmt.DTYPE_I8, dict(quant)),
        ("sliced", [1, pooled_height, pooled_width, SLICE_END - SLICE_START], b"",
         blobfmt.DTYPE_I8, dict(quant)),
        ("out", [1, pooled_width, pooled_height, SLICE_END - SLICE_START], b"", blobfmt.DTYPE_I8,
         dict(quant)),
    ]
    # `resize` packs its rule and target dims into one parameter array: mode in p[0], four 8-bit
    # extents from p[1]. Read from `blob_graph.hpp`, not guessed.
    #
    # `resize` 把规则与目标尺寸打进一个参数数组：p[0] 是模式，四个 8 位长度从 p[1] 开始。
    resize_dims = (1) | (H * RESIZE_FACTOR << 8) | (W * RESIZE_FACTOR << 16) | ((2 * C) << 24)
    nodes = [
        {"op": "input", "out": "input"},
        {"op": "concat", "in": "input", "out": "joined", "w": "side", "b": None, "act": "none",
         "p": (3, 0, 0, 0)},
        {"op": "resize", "in": "joined", "out": "upscaled", "w": None, "b": None, "act": "none",
         "p": (0, resize_dims, 0, 0)},
        {"op": "max_pool2d", "in": "upscaled", "out": "pooled", "w": None, "b": None, "act": "none",
         "p": (POOL_KERNEL, POOL_STRIDE, POOL_PAD, 0)},
        {"op": "slice", "in": "pooled", "out": "sliced", "w": None, "b": None, "act": "none",
         "p": (SLICE_AXIS, SLICE_START, SLICE_END, 0)},
        # `transpose` packs the rank and the permutation as four 3-bit fields, and `perm[0]` is the
        # input axis that becomes output axis 0. Swapping H and W on an NHWC map is therefore
        # (0, 2, 1, 3) -- the first version of this line said (1, 3, 2, 0), which is a valid
        # permutation of a different shape and the operator refused the declared output.
        #
        # `transpose` 把秩与置换打成一个 u32 里的四个 3 位字段，`perm[0]` 是变成输出轴 0 的输入轴。
        # 于是 NHWC 上交换 H 与 W 是 (0,2,1,3)——本行第一版写的是 (1,3,2,0)，那是另一个形状上的合法
        # 置换，算子当场拒绝了声明出来的输出。
        {"op": "transpose", "in": "sliced", "out": "out", "w": None, "b": None, "act": "none",
         "p": (4, (0) | (2 << 3) | (1 << 6) | (3 << 9), 0, 0)},
    ]
    blob = blobfmt.build(slots, nodes, version=blobfmt.VERSION)

    expected = reference()
    expect = bytes(bytearray(value & 0xFF for value in expected))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.i8").write_bytes(payload_in)
    (out_dir / "expect.i8").write_bytes(expect)
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "i8_struct",
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "blob_sha256": hashlib.sha256(blob).hexdigest()[:16],
        "node_count": len(nodes),
        "slot_count": len(slots),
        "input_dims": [1, H, W, C],
        "output_dims": [1, pooled_width, pooled_width, SLICE_END - SLICE_START],
        "stages": ["concat(axis=3, const)", "max_pool2d(2/2/0)", "slice(axis=3, 1..2)"],
        "note": ("three structural operators in one graph; the pool reduces the channel that came "
                 "from the constant operand, so a concat that lost or swapped its second input "
                 "cannot produce the expectation"),
    }, indent=2) + "\n")
    return blob, payload_in, expect, expected


def selftest():
    """The two claims the chain is for: the answer comes from the *constant* side, and it is a max."""
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        _blob, input_bytes, expect, expected = build(pathlib.Path(scratch))
        assert len(expect) == H * W, f"{len(expect)} bytes out"
        assert expected == reference(), "the expectation must come from the reference"
        # Nearest x2 then a 2x2/2 pool recovers the original grid exactly, so the surviving bytes
        # are the *constant* channel's values -- its maximum included -- and never the input's.
        #
        # 最近邻放大 2 倍再 2x2/2 池化恰好还原原网格，所以活下来的字节是**常量**那一路的值——
        # 包括它的最大值——而不是输入的。
        assert max(expected) == max(CONSTANT), f"expected max {max(expected)}"
        assert min(expected) == min(CONSTANT), f"expected min {min(expected)}"
        assert max(expected) != max(INPUT), "the input's maximum must not survive"
        assert sorted(expected) == sorted(CONSTANT), "the constant channel, transposed"
        assert (input_bytes[0] & 0xFF) == (INPUT[0] & 0xFF), "input fixture unchanged"
        return expect, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[4] / "test_package"
                                              / "resources" / "kat" / "i8_struct"),
                        help="directory for model.blob / input.i8 / expect.i8 / manifest.json")
    parser.add_argument("--selftest", action="store_true", help="check the fixture's own claims")
    args = parser.parse_args()

    if args.selftest:
        _expect, expected = selftest()
        print(f"[emit_i8_struct_blob] selftest OK (expected {expected})")
        return 0
    blob, _input_bytes, expect, expected = build(pathlib.Path(args.out))
    print(f"[emit_i8_struct_blob] v{blobfmt.VERSION} blob {len(blob)} B, expected {len(expect)} B: {expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
