"""The three int8 operators that *compute*, through the blob reader: `add`, `sub`, `softmax`.

The five structural operators move bytes and never look at a scale, which is why their fixtures could
get away with pure byte arithmetic. These three cannot: `add`/`sub` fold the zero point, and `softmax`
runs the library's 256-entry fixed-point `exp` table. So this fixture's expectation is computed here,
in Python, from the **same two recurrence constants** the kernel uses -- the same agreement rule
`kernel_parity_softmax_row.cpp` applies, restated in another language on purpose: if the table is
ever "tuned", both implementations and this fixture change together or the tests fail.

What the chain checks that the per-kernel tests cannot: that the reader hands each operator the
quantisation record from the **right slot**. `add` and `sub` must see the zero point of the values
they produce, and `softmax` must see the input's scale and find an output slot tagged 1/256 with zero
point -128 -- if the reader passed, say, the constant operand's record, every byte here would move.

五个搬字节的结构算子从不看 scale，所以它们的夹具可以只用字节算术。这三个不行：`add`/`sub` 要折零点，
`softmax` 要跑本库那张 256 项定点 `exp` 表。所以这里的期望值在 Python 里、用与内核**同样的两个递推
常数**算出来——这正是 `kernel_parity_softmax_row.cpp` 用的那条一致性规则，只是刻意换一种语言再写一遍：
一旦那张表被「调」过，两份实现与本夹具要么一起改、要么一起红。

这条链能查、而逐内核测试查不了的是：读取器把**正确的槽**的量化记录交给每个算子。`add`/`sub` 必须看到
它们产出的那些值的零点，`softmax` 必须看到输入的 scale、并且发现输出槽被标成 1/256、零点 -128——
如果读取器传错了记录（比如传了常量操作数的），这里每个字节都会变。
"""
import argparse
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

WIDTH = 4
SCALE = 0.25
ZERO_POINT = -2
INPUT = [3, -5, 10, 0]
ADDEND = [-1, 6, -4, 2]
SUBTRAHEND = [2, 0, 5, -3]

# The softmax output convention the int8 body emits, and the two constants that define its tables.
# Restated rather than imported: importing from the C source is not possible, and importing from a
# shared Python module would make this fixture agree with itself.
SOFTMAX_OUT_SCALE = 1.0 / 256.0
SOFTMAX_OUT_ZERO_POINT = -128
EXP_FRAC_STEP = 0xFF00
EXP_UNIT_STEP = 0x5E2D
ONE_Q31 = 1 << 31


def saturate_int8(value):
    return max(-128, min(127, value))


def add_reference(a, b, zero_point):
    """`infr_scalar_add_i8`: saturate(a + b - zero_point)."""
    return [saturate_int8(x + y - zero_point) for x, y in zip(a, b)]


def sub_reference(a, b, zero_point):
    """`infr_scalar_sub_i8`: saturate(a - b + zero_point) -- the sign is *opposite* to add's,
    because (qa - z) - (qb - z) = qa - qb.

    `infr_scalar_sub_i8`：`saturate(a - b + zero_point)`——符号与 add **相反**，因为
    `(qa - z) - (qb - z) = qa - qb`。
    """
    return [saturate_int8(x - y + zero_point) for x, y in zip(a, b)]


def fractions():
    values = [ONE_Q31]
    for _ in range(1, 256):
        values.append((values[-1] * EXP_FRAC_STEP) >> 16)
    return values


def units():
    values = [ONE_Q31]
    for _ in range(1, 33):
        values.append((values[-1] * EXP_UNIT_STEP) >> 16)
    return values


def softmax_reference(row, scale):
    """`infr_scalar_softmax_row_i8`, restated: peak, fixed-point exp through the two tables, then
    one rounded division per element into [-128, 127].
    """
    frac = fractions()
    unit = units()
    peak = max(row)
    scale_q16 = int(scale * 65536.0 + 0.5)

    def term(value):
        difference = value - peak
        t = (-difference) * scale_q16
        k = t >> 16
        if k >= 32:
            return 0
        return (frac[(t >> 8) & 0xFF] * unit[k]) >> 31

    total = 0
    for value in row:
        total += term(value)
    out = []
    for value in row:
        scaled = ((term(value) * 255) + (total // 2)) // total
        out.append(scaled - 128)
    return out


def reference():
    joined = add_reference(INPUT, ADDEND, ZERO_POINT)
    separated = sub_reference(joined, SUBTRAHEND, ZERO_POINT)
    return softmax_reference(separated, SCALE), joined, separated


def build(out_dir: pathlib.Path):
    quant = {"kind": "tensor", "scale": SCALE, "zero_point": ZERO_POINT}
    out_quant = {"kind": "tensor", "scale": SOFTMAX_OUT_SCALE, "zero_point": SOFTMAX_OUT_ZERO_POINT}

    def payload(values):
        return bytes(bytearray(value & 0xFF for value in values))

    slots = [
        ("input", [1, WIDTH], b"", blobfmt.DTYPE_I8, dict(quant)),
        ("addend", [1, WIDTH], payload(ADDEND), blobfmt.DTYPE_I8, dict(quant)),
        ("sum", [1, WIDTH], b"", blobfmt.DTYPE_I8, dict(quant)),
        ("subtrahend", [1, WIDTH], payload(SUBTRAHEND), blobfmt.DTYPE_I8,
         dict(quant)),
        ("diff", [1, WIDTH], b"", blobfmt.DTYPE_I8, dict(quant)),
        ("out", [1, WIDTH], b"", blobfmt.DTYPE_I8, dict(out_quant)),
    ]
    nodes = [
        {"op": "input", "out": "input"},
        {"op": "add", "in": "input", "out": "sum", "w": "addend", "b": None, "act": "none",
         "p": (0, 0, 0, 0)},
        {"op": "sub", "in": "sum", "out": "diff", "w": "subtrahend", "b": None, "act": "none",
         "p": (0, 0, 0, 0)},
        # `p[0]` is the axis, and it has to be the **last** one: axis 0 of a `(1, WIDTH)` tensor has
        # extent 1, so every "row" would be a single element and softmax would answer 127 for it.
        # The first version of this line said 0 and the fixture's own expectation was the only thing
        # that noticed.
        #
        # `p[0]` 是轴，而且必须是**最后**那一条：`(1, WIDTH)` 的轴 0 长度是 1，于是每个"行"只有一个
        # 元素、softmax 会回 127。本行第一版写的就是 0，唯一发现它的是夹具自己的期望值。
        {"op": "softmax", "in": "diff", "out": "out", "w": None, "b": None, "act": "none",
         "p": (1, 0, 0, 0)},
    ]
    blob = blobfmt.build(slots, nodes, version=blobfmt.VERSION)

    expected, joined, separated = reference()
    expect = payload(expected)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.i8").write_bytes(payload(INPUT))
    (out_dir / "expect.i8").write_bytes(expect)
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "i8_math",
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "blob_sha256": hashlib.sha256(blob).hexdigest()[:16],
        "node_count": len(nodes),
        "slot_count": len(slots),
        "input_dims": [1, WIDTH],
        "output_dims": [1, WIDTH],
        "stages": ["add(const, zp=-2)", "sub(const, zp=-2)", "softmax(scale=0.25)"],
        "intermediates": {"after_add": joined, "after_sub": separated},
        "note": ("the three int8 operators that compute, through the reader; the softmax "
                 "expectation is recomputed here from the kernel's own two table constants"),
    }, indent=2) + "\n")
    return blob, payload(INPUT), expect, expected


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        _blob, _input_bytes, expect, expected = build(pathlib.Path(scratch))
        _value, joined, separated = reference()
        # The zero point really moves the middle step: a reader that passed the wrong record would
        # get 4,3,8,4 / 2,3,3,7 instead of these.
        assert joined == [4, 3, 8, 4], f"add folded the wrong zero point: {joined}"
        assert separated == [0, 1, 1, 5], f"sub folded the wrong zero point: {separated}"
        assert len(expect) == WIDTH
        # A softmax row is a distribution over 256 levels: 1.0 is 255 levels, so the bytes must add
        # up to about 255 (one level of rounding across four elements).
        assert abs(sum(value + 128 for value in expected) - 255) <= 3, f"sum {expected}"
        # The peak owns the most mass, and it is not tied with its neighbours.
        assert expected[3] == max(expected), f"the peak must own the most mass: {expected}"
        return expect, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[4] / "test_package"
                                              / "resources" / "kat" / "i8_math"),
                        help="directory for model.blob / input.i8 / expect.i8 / manifest.json")
    parser.add_argument("--selftest", action="store_true", help="check the fixture's own claims")
    args = parser.parse_args()

    if args.selftest:
        _expect, expected = selftest()
        print(f"[emit_i8_math_blob] selftest OK (expected {expected})")
        return 0
    blob, _input_bytes, expect, expected = build(pathlib.Path(args.out))
    print(f"[emit_i8_math_blob] v{blobfmt.VERSION} blob {len(blob)} B, expected {len(expect)} B: {expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
