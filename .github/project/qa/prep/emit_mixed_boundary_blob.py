"""A blob whose only two nodes are the boundary pair: `dequantize` then `quantize`.

Why a fixture this small exists: the boundary operators are the one place a graph changes dtype, and
the readers had no way to express that at all. A four-node graph (`input -> dequantize -> quantize ->
out`) is the smallest thing that proves three separate facts at once -- the codes are in the
vocabulary, the runner sizes an f32 slot correctly inside an int8 graph, and the quantisation record
is read from the **integer** side (the input for `dequantize`, the output for `quantize`).

The expectation is the input bytes themselves: i8 -> f32 -> i8 through the same record is the
identity within half a step, so a reader that took the wrong record (or the wrong width) misses it by
a whole lattice spacing rather than by a rounding.

为什么要有这么小的夹具：边界算子是图里唯一改变 dtype 的地方，而两个读取器此前根本无法表达它。
四节点（`input -> dequantize -> quantize -> out`）是最小的、能同时证明三件事的东西——码进了词表、
运行器在 int8 图里给 f32 槽算对了尺寸、以及量化记录取自**整数**那侧（`dequantize` 是输入、
`quantize` 是输出）。期望值就是输入字节本身：i8 -> f32 -> i8 走同一份记录在半步内是恒等，
所以取错记录（或算错宽度）的读取器会差一整格，而不是差一个舍入。
"""
import argparse
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
OUT = ROOT / "test_package" / "resources" / "kat" / "mixed_boundary"

WIDTH = 4
SCALE = 0.25
ZERO_POINT = -3
INPUT = [-5, 0, 7, 12]


def build(out_dir: pathlib.Path):
    quant = {"kind": "tensor", "scale": SCALE, "zero_point": ZERO_POINT}
    slots = [
        ("x", [1, WIDTH], bytes(bytearray(v & 0xFF for v in INPUT)), blobfmt.DTYPE_I8, dict(quant)),
        ("xf", [1, WIDTH], b"", blobfmt.DTYPE_F32, {"kind": "none"}),
        ("y", [1, WIDTH], b"", blobfmt.DTYPE_I8, dict(quant)),
    ]
    nodes = [
        {"op": "input", "out": "x"},
        {"op": "dequantize", "in": "x", "out": "xf", "w": None, "b": None, "act": "none",
         "p": (0, 0, 0, 0)},
        {"op": "quantize", "in": "xf", "out": "y", "w": None, "b": None, "act": "none",
         "p": (0, 0, 0, 0)},
    ]
    blob = blobfmt.build(slots, nodes, version=blobfmt.VERSION)
    expect = bytes(bytearray(v & 0xFF for v in INPUT))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.i8").write_bytes(expect)
    (out_dir / "expect.i8").write_bytes(expect)
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "mixed_boundary",
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "blob_sha256": hashlib.sha256(blob).hexdigest()[:16],
        "node_count": len(nodes),
        "slot_count": len(slots),
        "scale": SCALE,
        "zero_point": ZERO_POINT,
        "note": ("i8 -> f32 -> i8 through one boundary pair; the expectation is the input bytes, "
                 "because the round trip is the identity within half a step"),
    }, indent=2) + "\n")
    return blob, expect


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, expect = build(pathlib.Path(scratch))
        version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION, version
        assert (node_count, slot_count) == (3, 3), (node_count, slot_count)
        dtypes = [slot["dtype"] for slot in slots]
        assert dtypes == [blobfmt.DTYPE_I8, blobfmt.DTYPE_F32, blobfmt.DTYPE_I8], dtypes
        assert expect == bytes(bytearray(v & 0xFF for v in INPUT))
        return len(blob), expect


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(OUT), help="directory for model.blob / input.i8 / expect.i8")
    parser.add_argument("--selftest", action="store_true", help="check the fixture's own claims")
    args = parser.parse_args()

    if args.selftest:
        size, expect = selftest()
        print(f"[emit_mixed_boundary_blob] selftest OK ({size} B, expect {list(expect)})")
        return 0
    blob, expect = build(pathlib.Path(args.out))
    print(f"[emit_mixed_boundary_blob] v{blobfmt.VERSION} blob {len(blob)} B, expect {list(expect)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
