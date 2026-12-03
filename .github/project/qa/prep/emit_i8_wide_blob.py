"""An int8 graph wide enough to sit past the reader's compile-time ceilings, so those ceilings are
tested rather than assumed.

Why this fixture exists: `kat_blob_run_i8` keeps its slot and node tables in fixed arrays sized by
`KAT_I8_MAX_SLOTS` / `KAT_I8_MAX_NODES`, and the largest int8 blob in this repository is four nodes
and ten slots. A ceiling that no fixture reaches is a number nobody has run at -- the first version
of that reader said eight nodes and failed on `hello_world_int8`, which was already ten slots. The
detector needs fifty nodes and sixty-five slots, so the tables have to be indexed at a size they
have never been indexed at before this file exists.

The graph is deliberately dull: ten identity `fc` stages over an int8 vector, the last one with
`RELU`. Identity is the point -- every stage is exact under scale 1.0 / zero point 0, so the
expectation is `max(input, 0)` and a reader that mixed up two stages' slots, lost a stage's bias
slot or wrapped a slot index cannot produce it. A more interesting graph would make the expectation
harder to state without making the table-size claim any stronger.

为什么另起一份夹具：`kat_blob_run_i8` 的槽表与节点表按 `KAT_I8_MAX_SLOTS` / `KAT_I8_MAX_NODES`
定长，而本仓最大的 int8 blob 只有 4 节点 / 10 槽——没有夹具够得着的上限就是**没人跑过的数字**
（该读取器初版写 8 节点，而 `hello_world_int8` 已经是 10 槽）。检测器要 50 节点 / 65 槽，所以
在写这个文件之前，那两张表从没在它们后来要承受的尺寸上被索引过。

图画得很无趣：int8 向量上十级恒等 `fc`，最后一级带 `RELU`。恒等正是重点——每级在 scale 1.0 /
零点 0 下都精确，于是期望值就是 `max(input, 0)`；串错两级槽、漏掉某级的偏置槽、或槽下标回绕的
读取器都给不出它。把图做得更有意思只会让期望值更难写，不会让「表够大」这个主张更强。
"""
import argparse
import hashlib
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

WIDTH = 4
STAGES = 10
SCALE = 1.0
ZERO_POINT = 0
# Chosen so the answer is not the input and not the input's sign: two negatives, one zero, one
# positive. -100 rather than -128 because the asymmetric bound is the one value a reader that
# widens to `int` and back can get wrong for a reason that has nothing to do with slot tables.
# 让答案既不是输入本身也不是输入的符号：两个负数、一个零、一个正数。-100 而不是 -128，因为
# 非对称下界恰好是"先扩宽到 int 再收窄"的读取器会因为与槽表无关的原因搞错的那个值。
INPUT = [-100, 0, 3, -7]


def weights():
    """One diagonal int8 matrix, shared by every stage: `out[i] = in[i]`."""
    return [[1 if row == col else 0 for col in range(WIDTH)] for row in range(WIDTH)]


def reference():
    """`max(input, 0)`, stated independently of the blob.

    Ten identity stages, the last one `RELU` at zero point 0. Written as the composition it is
    rather than as the shortcut, so that changing `STAGES` or the activation has to change this
    line too instead of silently matching.
    """
    values = list(INPUT)
    for stage in range(STAGES):
        values = [sum(values[i] * weights()[row][i] for i in range(WIDTH)) for row in range(WIDTH)]
        if stage == STAGES - 1:
            values = [max(value, ZERO_POINT) for value in values]
    return values


def build(out_dir: pathlib.Path):
    matrix = weights()
    flattened = bytes(bytearray(value & 0xFF for row in matrix for value in row))
    bias = struct.pack(f"<{WIDTH}i", *([0] * WIDTH))
    quant = {"kind": "tensor", "scale": SCALE, "zero_point": ZERO_POINT}

    slots = [("input", [1, WIDTH], b"", blobfmt.DTYPE_I8, dict(quant))]
    nodes = [{"op": "input", "out": "input"}]
    previous = "input"
    for stage in range(STAGES):
        last = stage == STAGES - 1
        out_name = f"out{stage}"
        slots.append((out_name, [1, WIDTH], b"", blobfmt.DTYPE_I8, dict(quant)))
        # A weight and a bias slot per stage, because that is what makes the slot table wide: one
        # shared weight slot would halve it and halve the claim with it.
        # 每级各一份权重与偏置槽，这正是槽表变宽的原因：共用一份权重槽会把槽表砍一半，
        # 主张也跟着砍一半。
        slots.append((f"w{stage}", [WIDTH, WIDTH], flattened, blobfmt.DTYPE_I8, dict(quant)))
        slots.append((f"b{stage}", [WIDTH], bias, blobfmt.DTYPE_I32, None))
        nodes.append({"op": "fc", "in": previous, "out": out_name, "w": f"w{stage}",
                      "b": f"b{stage}", "act": "relu" if last else "none", "p": (0, 0, 0, 0)})
        previous = out_name

    blob = blobfmt.build(slots, nodes, version=blobfmt.VERSION)
    input_bytes = bytes(bytearray(value & 0xFF for value in INPUT))
    expected = reference()
    expect = bytes(bytearray(value & 0xFF for value in expected))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.i8").write_bytes(input_bytes)
    (out_dir / "expect.i8").write_bytes(expect)
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "i8_wide",
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "blob_sha256": hashlib.sha256(blob).hexdigest()[:16],
        "node_count": 1 + STAGES,
        "slot_count": 1 + 3 * STAGES,
        "input_dims": [1, WIDTH],
        "output_dims": [1, WIDTH],
        "stages": ["fc(identity)"] * STAGES,
        "note": ("sized past KAT_I8_MAX_NODES / KAT_I8_MAX_SLOTS so the reader's tables are "
                 "indexed at a width no earlier fixture reached; identity stages, so the "
                 "expectation is max(input, 0)"),
    }, indent=2) + "\n")
    return blob, input_bytes, expect, expected


def selftest():
    """Check the two things that make this fixture usable: it is past the old ceilings, and its
    expectation follows from its own inputs.

    两条让它可用的性质：它是**过老上限**的，且期望值能从本文件自己的输入推出来。
    """
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, _input_bytes, expect, expected = build(pathlib.Path(scratch))
        version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION, f"version {version}"
        assert node_count == 1 + STAGES, f"{node_count} nodes"
        assert slot_count == 1 + 3 * STAGES, f"{slot_count} slots"
        # The numbers this fixture exists to beat, restated here rather than imported: importing
        # them would let a future edit lower the ceiling and take this check down with it.
        # 它要超过的那两个数在这里重写而不是 import：import 会让将来改低上限的同时把这条检查
        # 一起改低。
        assert node_count > 8, f"{node_count} nodes does not exceed the 8 the reader first used"
        assert slot_count > 16, f"{slot_count} slots does not exceed the 16 the reader first used"
        assert expected == [max(value, 0) for value in INPUT], f"expectation {expected}"
        assert len(expect) == WIDTH, f"{len(expect)} bytes out"
        by_name = {entry["name"]: entry for entry in slots}
        assert by_name["w0"]["dtype"] == blobfmt.DTYPE_I8, "weights are int8"
        assert by_name["b0"]["dtype"] == blobfmt.DTYPE_I32, "bias is int32"
        assert by_name["input"]["byte_len"] == 0, "the input slot is a runtime slot"
        return blob, expect, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[4] / "test_package"
                                              / "resources" / "kat" / "i8_wide"),
                        help="directory for model.blob / input.i8 / expect.i8 / manifest.json")
    parser.add_argument("--selftest", action="store_true", help="check the fixture's own claims")
    args = parser.parse_args()

    if args.selftest:
        _blob, _expect, expected = selftest()
        print(f"[emit_i8_wide_blob] selftest OK (expected {expected})")
        return 0
    blob, _input_bytes, expect, expected = build(pathlib.Path(args.out))
    print(f"[emit_i8_wide_blob] v{blobfmt.VERSION} blob {len(blob)} B, {1 + STAGES} nodes, "
          f"{1 + 3 * STAGES} slots -> {args.out}")
    print(f"[emit_i8_wide_blob] expected {len(expect)} B: {expected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
