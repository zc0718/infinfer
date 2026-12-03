"""The reference int8 softmax, restated in Python -- constants and order of operations included.

Why a second copy exists: `test_package/resources/kat/i8_math/expect.i8` is a blob fixture whose
expected bytes have to come from *somewhere other than* the C that runs them. When the operator used
the library's own 256-entry `exp` table, the fixture restated that table. It no longer does: the
operator now reproduces TFLite's fixed-point softmax (`infr_softmax_i8`), so this file restates
*that* -- a transcription written from the reference source, not from our C.

What keeps the transcription honest is `selftest()`: it runs the 58 rows of
`test_package/test/unit/softmax_i8_oracle.h` -- whose expected bytes come from TFLite's own
interpreter, not from us -- and requires a byte-for-byte match. A transcription that drifts fails
there before it can be used to bless a fixture.

为什么要第二份实现：`test_package/resources/kat/i8_math/expect.i8` 是一个 blob 夹具，它的期望值必须
来自**跑它的那段 C 之外**。算子过去用的是本库那张 256 项 `exp` 表，夹具就复述那张表；现在不是了——
算子改为复现 TFLite 的定点 softmax（`infr_softmax_i8`），所以本文件复述的是**那个算法**：照参考
源码写下的转写，而不是照我们的 C 抄的。

让这份转写站得住的是 `selftest()`：它跑 `test_package/test/unit/softmax_i8_oracle.h` 里的 58 行
——那些期望字节来自 TFLite 自己的解释器、不来自我们——要求逐字节相同。转写一旦漂移，会先在那里
失败，而不会被用来给夹具背书。
"""
import math
import pathlib

INT32_MAX = (1 << 31) - 1
INT32_MIN = -(1 << 31)
ONE_Q31 = 1 << 31
F5_FRACTIONAL_BITS = 26


def _trunc_div(value, divisor):
    """C's integer division: truncation toward zero, not Python's floor."""
    quotient = abs(value) // divisor
    return quotient if value >= 0 else -quotient


def srdhm(a, b):
    """`SaturatingRoundingDoublingHighMul`: (a * b + nudge) / 2^31."""
    if a == INT32_MIN and b == INT32_MIN:
        return INT32_MAX
    product = a * b
    nudge = (1 << 30) if product >= 0 else 1 - (1 << 30)
    return _trunc_div(product + nudge, ONE_Q31)


def round_divide_pot(x, exponent):
    """`RoundingDivideByPOT`: correctly-rounded division by 2^exponent."""
    mask = (1 << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> exponent) + (1 if remainder > threshold else 0)


def srmpot(x, exponent):
    """`SaturatingRoundingMultiplyByPOT`: left shifts saturate, right shifts round."""
    if exponent == 0:
        return x
    if exponent < 0:
        return round_divide_pot(x, -exponent)
    threshold = (1 << (31 - exponent)) - 1
    if x > threshold:
        return INT32_MAX
    if x < -threshold:
        return INT32_MIN
    return x << exponent


def rounding_half_sum(a, b):
    total = a + b
    sign = 1 if total >= 0 else -1
    return _trunc_div(total + sign, 2)


def exp_interval(a):
    """`exp` on [-1/4, 0) in F0: a Taylor expansion around -1/8."""
    constant_term = 1895147668
    constant_1_over_3 = 715827883
    x = a + (1 << 28)
    x2 = srdhm(x, x)
    x3 = srdhm(x2, x)
    x4 = srdhm(x2, x2)
    x4_over_4 = round_divide_pot(x4, 2)
    tail = round_divide_pot(srdhm(x4_over_4 + x3, constant_1_over_3) + x2, 1)
    return constant_term + srdhm(constant_term, x + tail)


_EXP_MULTIPLIERS = (1672461947, 1302514674, 790015084, 290630308, 39332535, 720401, 242)


def exp_negative_q5(a):
    """`exp_on_negative_values` for a Q5.26 input, returning F0."""
    one_quarter = 1 << (F5_FRACTIONAL_BITS - 2)
    modded = (a & (one_quarter - 1)) - one_quarter
    result = exp_interval(srmpot(modded, 5))
    remainder = modded - a
    for index, multiplier in enumerate(_EXP_MULTIPLIERS):
        shift = F5_FRACTIONAL_BITS + index - 2  # Exponent runs from -2 to +4
        if remainder & (1 << shift):
            result = srdhm(result, multiplier)
    if a == 0:
        return INT32_MAX
    return result


def one_over_one_plus_x(a):
    """`one_over_one_plus_x_for_x_in_0_1`: Newton-Raphson from the 48/17 and -32/17 constants."""
    half_denominator = rounding_half_sum(a, INT32_MAX)
    x = 1515870810 + srdhm(half_denominator, -1010580540)
    for _ in range(3):
        one_minus = (1 << 29) - srdhm(half_denominator, x)
        x = x + srmpot(srdhm(x, one_minus), 2)
    return srmpot(x, 1)


def get_reciprocal(x, x_integer_digits):
    """`GetReciprocal`: 1/x in F0 and the number of bits the caller still has to shift by."""
    headroom_plus_one = 32 - x.bit_length()
    num_bits_over_unit = x_integer_digits - headroom_plus_one
    shifted = (x << headroom_plus_one) - ONE_Q31
    return one_over_one_plus_x(shifted), num_bits_over_unit


def prepare(scale, scaled_diff_integer_bits=5):
    """`PreprocessSoftmaxScaling` plus `CalculateInputRadius`, with beta = 1."""
    real_multiplier = min(scale * (1 << (31 - scaled_diff_integer_bits)), float(INT32_MAX))
    fraction, shift = math.frexp(real_multiplier)
    fixed = int(fraction * ONE_Q31 + 0.5)
    if fixed == ONE_Q31:
        fixed //= 2
        shift += 1
    diff_min = -int((31.0 * (1 << 26)) / float(1 << shift))
    return fixed, shift, diff_min


def softmax_row(row, scale):
    """One distribution: the reference's integer softmax, byte for byte."""
    multiplier, left_shift, diff_min = prepare(scale)
    peak = max(row)
    total = 0
    for value in row:
        difference = value - peak
        if difference >= diff_min:
            rescaled = srdhm(difference << left_shift, multiplier)
            total += round_divide_pot(exp_negative_q5(rescaled), 12)
    reciprocal, num_bits_over_unit = get_reciprocal(total, 12)
    exponent = num_bits_over_unit + 31 - 8
    out = []
    for value in row:
        difference = value - peak
        if difference >= diff_min:
            rescaled = srdhm(difference << left_shift, multiplier)
            shifted = round_divide_pot(srdhm(reciprocal, exp_negative_q5(rescaled)), exponent) - 128
        else:
            shifted = -128
        out.append(max(-128, min(127, shifted)))
    return out


def _oracle_pairs(header_path):
    text = pathlib.Path(header_path).read_text(encoding="utf-8")
    body = text.split("kat_softmax_i8_oracle_pairs[] = {", 1)[1].split("};", 1)[0]
    values = [int(token) for token in body.replace("\n", " ").replace(",", " ").split()]
    header = {}
    for line in text.splitlines():
        if line.startswith("#define KAT_SOFTMAX_I8_ORACLE_"):
            name, _, value = line.split("#define ", 1)[1].partition(" ")
            header[name] = value
    return header, values


def selftest(header_path):
    """Check this transcription against the bytes TFLite's interpreter answered with."""
    header, values = _oracle_pairs(header_path)
    classes = int(header["KAT_SOFTMAX_I8_ORACLE_CLASSES"])
    rows = int(header["KAT_SOFTMAX_I8_ORACLE_ROWS"])
    scale = float(header["KAT_SOFTMAX_I8_ORACLE_IN_SCALE"].rstrip("f"))
    differing = 0
    for row in range(rows):
        given = values[row * 2 * classes: row * 2 * classes + classes]
        want = values[row * 2 * classes + classes: (row + 1) * 2 * classes]
        got = softmax_row(given, scale)
        differing += sum(1 for x, y in zip(got, want) if x != y)
    if differing:
        raise SystemExit(
            "softmax reference selftest: %d of %d bytes differ from TFLite" % (differing, rows * classes)
        )
    return rows * classes


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parents[4]
    checked = selftest(root / "test_package/test/unit/softmax_i8_oracle.h")
    print("softmax_i8 reference: %d bytes agree with TFLite" % checked)
