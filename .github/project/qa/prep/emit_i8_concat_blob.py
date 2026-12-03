"""An int8 `concat` node, so the blob reader's structural-op path stops being untested in int8.

`run_i8` could only walk `input -> conv2d/fc/transpose_conv`: every node it knew carried a weight slot
and an int32 bias, which is the shape of a convolution and not the shape of anything else. The
detector's own blob is 50 nodes of which 24 are *structural* -- `concat` 11, `slice` 8, `max_pool2d`
3, `resize` 1, `transpose` 1 -- so an int8 detector cannot run until those ops do.

This fixture pins the first of them, and it is deliberately a pure byte move: `concat` along the
channel axis of a `1x2x2x1` map with a `1x2x2x1` constant. No scale, no zero point, no rounding
enters the expectation, so a wrong answer can only come from the wrong bytes reaching the wrong
place. That is the part a structural branch can get wrong; the arithmetic of the ops that do compute
is covered by their own tests.

`run_i8` 以前只能走 `input -> conv2d/fc/transpose_conv`：它认识的每个节点都带权重槽与 int32 偏置，
那是卷积的形状，不是别的算子的形状。检测器自己的 blob 有 50 个节点，其中 **24 个是结构算子**
（`concat` 11、`slice` 8、`max_pool2d` 3、`resize` 1、`transpose` 1），所以 int8 检测器要跑起来，
这些算子必须能跑。本夹具钉住其中第一个，而且刻意做成纯字节搬运。

它刻意是**纯字节搬移**：把 `1x2x2x1` 的特征图与一个 `1x2x2x1` 常量沿通道轴拼接，scale、零点、
舍入都不进入期望值——于是错误答案只可能来自**字节走错位置**，而那正是结构算子分支唯一能错的
地方；会做算术的那些算子由它们自己的测试覆盖。
"""
import argparse
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

H, W, C = 2, 2, 1
SCALE = 0.25
ZERO_POINT = -3
# Distinct values on both sides of zero, so a reader that lost one operand (and
# duplicated the other) or swapped them is visible in the byte pattern rather than plausible.
#
# 两侧都有越过零的不同取值，于是"丢掉一路操作数、把另一路复制两遍"或"两路对调"的读取器会
# 以字节图案现形，而不是给出看起来合理的答案。
INPUT = [7, -128, 0, -1]
CONSTANT = [-100, 3, 42, -7]


def reference():
    """The concatenation, spelled as "for each pixel, the two channels".

    Written per pixel rather than by zipping two lists, because the axis is the innermost one: the
    two operands interleave, they do not sit end to end. A fixture that concatenated along the
    outermost axis would pass just as well against a reader that only ever appends.
    """
    out = []
    for pixel in range(H * W):
        out.append(INPUT[pixel])
        out.append(CONSTANT[pixel])
    return out


def build(out_dir: pathlib.Path):
    quant = {"kind": "tensor", "scale": SCALE, "zero_point": ZERO_POINT}
    payload_in = bytes(bytearray(value & 0xFF for value in INPUT))
    payload_const = bytes(bytearray(value & 0xFF for value in CONSTANT))

    slots = [
        ("input", [1, H, W, C], b"", blobfmt.DTYPE_I8, dict(quant)),
        ("side", [1, H, W, C], payload_const, blobfmt.DTYPE_I8, dict(quant)),
        ("out", [1, H, W, 2 * C], b"", blobfmt.DTYPE_I8, dict(quant)),
    ]
    nodes = [
        {"op": "input", "out": "input"},
        # Both operands carry the same quantisation record, which is not decoration: an operator
        # that moves bytes has to refuse a differing mapping (G-339), so a fixture whose two sides
        # disagreed would be asking the reader for something the operator rejects.
        #
        # 两路操作数带同一份量化记录，这不是装饰：搬字节的算子必须拒绝不同的映射（G-339），
        # 所以两侧不一致的夹具是在要求读取器做算子会拒绝的事。
        {"op": "concat", "in": "input", "out": "out", "w": "side", "b": None, "act": "none",
         "p": (3, 0, 0, 0)},
    ]
    blob = blobfmt.build(slots, nodes, version=blobfmt.VERSION)

    expected = reference()
    expect = bytes(bytearray(value & 0xFF for value in expected))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.i8").write_bytes(payload_in)
    (out_dir / "expect.i8").write_bytes(expect)
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "i8_concat",
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "blob_sha256": hashlib.sha256(blob).hexdigest()[:16],
        "node_count": len(nodes),
        "slot_count": len(slots),
        "input_dims": [1, H, W, C],
        "output_dims": [1, H, W, 2 * C],
        "note": ("int8 concat along the innermost axis; the expectation is an interleave of two "
                 "byte lists, so no quantisation arithmetic can hide a placement bug"),
    }, indent=2) + "\n")
    return blob, payload_in, expect, expected


def selftest():
    """The two properties that make the expectation usable: it interleaves, and it is not a copy."""
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        _blob, input_bytes, expect, expected = build(pathlib.Path(scratch))
        assert len(expect) == 2 * H * W * C, f"{len(expect)} bytes out"
        assert expected == reference(), "the expectation must come from the reference"
        # Interleaving, not appending: the second output byte belongs to the constant, not to the
        # input's second byte.
        #
        # 是交错而不是追加：第二个输出字节来自常量，而不是输入的第二字节。
        assert expect[1] & 0xFF == (CONSTANT[0] & 0xFF), "the second byte must be the constant's"
        assert expect[0] & 0xFF == (INPUT[0] & 0xFF), "the first byte must be the input's"
        assert (expect[1] & 0xFF) != (input_bytes[1] & 0xFF), "appending would put the input's 2nd byte here"
        return expect, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[4] / "test_package"
                                              / "resources" / "kat" / "i8_concat"),
                        help="directory for model.blob / input.i8 / expect.i8 / manifest.json")
    parser.add_argument("--selftest", action="store_true", help="check the fixture's own claims")
    args = parser.parse_args()

    if args.selftest:
        _expect, expected = selftest()
        print(f"[emit_i8_concat_blob] selftest OK (expected {expected})")
        return 0
    blob, _input_bytes, expect, expected = build(pathlib.Path(args.out))
    print(f"[emit_i8_concat_blob] v{blobfmt.VERSION} blob {len(blob)} B, expected {len(expect)} B: {expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
