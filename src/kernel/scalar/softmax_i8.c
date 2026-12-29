// Conan::ImportStart
#include <string.h>

#include "scalar_internal.h"
// Conan::ImportEnd

#if defined(_MSC_VER)
#include <intrin.h> /* `_BitScanReverse`: the portable-counter fallback below needs it on MSVC */
#endif

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] The int8 softmax, as the **reference implementation** computes it: a fixed-point
 *            exponential, an accumulation in Q19.12 and a reciprocal from the row sum.
 * @brief [zh] int8 softmax，按**参考实现**的算法算：定点指数、Q19.12 的累加，以及由行和求出的倒数。
 * @note [en] `softmax_row.c` already has an int8 softmax built on its own integer `exp` tables. It is
 *            right within one step and it is not the reference's arithmetic: on the detection head's
 *            own records it differs from TFLite on 22 of 232 bytes (all by one), and the DFL softmax
 *            sits upstream of every box coordinate, which is where 294 of 1,024 box bytes part
 *            company. This file reproduces the reference's integers instead -- the same
 *            decision `infr_logistic_i8` makes for the logistic curve.
 * @note [zh] `softmax_row.c` 已经有一个 int8 softmax，建在它自己的整数 `exp` 表上。它差一步之内是对的，
 *            但**不是参考实现的算术**：在检测头自己的记录上，它与 TFLite 在 232 个字节里有 22 个不同
 *            （都差一步），而 DFL 的 softmax 是每个框坐标的上游——1,024 个框字节里那 294 个就分道在这
 *            里。本文件改为复现参考实现的整数，与 `infr_logistic_i8` 对 logistic 曲线做的
 *            是同一个决定。
 * @note [en] A transcription of `tensorflow/lite/micro/kernels/{softmax_common.cc,
 *            internal/reference/softmax.h, internal/fixedpoint.h, internal/common.h}` (Apache-2.0,
 *            vendored reference), constants included. `FixedPoint<int32, N>`
 *            becomes a plain `int32_t` with `N` written in the comment: the arithmetic is what has to
 *            match, and a template layer would only hide which shift is which.
 * @note [zh] `tensorflow/lite/micro/kernels/{softmax_common.cc, internal/reference/softmax.h,
 *            internal/fixedpoint.h, internal/common.h}`（Apache-2.0，随仓在
 *            随仓参考实现）的转写，常数一并照抄。`FixedPoint<int32, N>` 变成裸
 *            `int32_t`、把 `N` 写在注释里：要对上的是算术，而一层模板只会把"哪一次是哪个移位"藏起来。
 * @since 0.1.0
 */

/* --- the reference's integer primitives ------------------------------------------------------ */

/* ARM's VQRDMULH. */
static int32_t srdhm(int32_t a, int32_t b) {
    int64_t ab;
    int32_t nudge;
    if (a == b && a == (-2147483647 - 1)) {
        return 2147483647;
    }
    ab = (int64_t)a * (int64_t)b;
    nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
    return (int32_t)((ab + nudge) / (int64_t)(1ll << 31));
}

/* Correctly-rounded division by a power of two. */
static int32_t round_divide_pot(int32_t x, int exponent) {
    const int32_t mask = (int32_t)((1ll << exponent) - 1);
    const int32_t remainder = x & mask;
    const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + ((remainder > threshold) ? 1 : 0);
}

/* Saturating multiply by a power of two: left shifts saturate, right shifts round. */
static int32_t srmpot(int32_t x, int exponent) {
    if (exponent == 0) {
        return x;
    }
    if (exponent < 0) {
        return round_divide_pot(x, -exponent);
    }
    {
        const int32_t threshold = (int32_t)((1ll << (31 - exponent)) - 1);
        const int64_t wide = (int64_t)x * (int64_t)(1ll << exponent);
        if (x > threshold) {
            return 2147483647;
        }
        if (x < -threshold) {
            return (-2147483647 - 1);
        }
        return (int32_t)wide;
    }
}

static int32_t rounding_half_sum(int32_t a, int32_t b) {
    const int64_t sum = (int64_t)a + (int64_t)b;
    const int64_t sign = sum >= 0 ? 1 : -1;
    return (int32_t)((sum + sign) / 2);
}

/* `exp` on `[-1/4, 0)`, F0 (30 fractional bits): Taylor around -1/8. */
static int32_t exp_interval(int32_t a) {
    const int32_t constant_term = 1895147668;
    const int32_t constant_1_over_3 = 715827883;
    const int32_t x = a + (1 << 28); /* ConstantPOT<-3> in F0: 1/8 x 2^31 */
    const int32_t x2 = srdhm(x, x);
    const int32_t x3 = srdhm(x2, x);
    const int32_t x4 = srdhm(x2, x2);
    const int32_t x4_over_4 = round_divide_pot(x4, 2);
    const int32_t tail = round_divide_pot(srdhm(x4_over_4 + x3, constant_1_over_3) + x2, 1);
    return constant_term + srdhm(constant_term, x + tail);
}

/* `exp(x)` for `x <= 0` with `kIntegerBits = 5` (26 fractional bits), returning F0. */
static int32_t exp_negative_q5(int32_t a) {
    const int32_t one_quarter = 1 << 24; /* ConstantPOT<-2> with 26 fractional bits */
    const int32_t modded = (int32_t)(((uint32_t)a & (uint32_t)(one_quarter - 1)) - (uint32_t)one_quarter);
    /* `Rescale<0>` from F5 is a saturating left shift by five, not a right shift: F0 carries 31
     * fractional bits and F5 carries 26.
     * 从 F5 的 `Rescale<0>` 是饱和左移五位，不是右移：F0 有 31 个小数位，F5 只有 26 个。 */
    int32_t result = exp_interval(srmpot(modded, 5));
    const int32_t remainder = modded - a;
    /* All seven barrel-shifter steps apply, because `kIntegerBits (5) > Exponent` for every one of
     * them; the bit each step tests is `kFractionalBits + Exponent`.
     * 七级桶形移位全部适用（`kIntegerBits = 5 > Exponent` 对每一级都成立）；每级测的位是
     * `kFractionalBits + Exponent`。 */
    static const int32_t multipliers[7] = {1672461947, 1302514674, 790015084, 290630308, 39332535, 720401, 242};
    static const int shifts[7] = {24, 25, 26, 27, 28, 29, 30};
    int step;

    for (step = 0; step < 7; ++step) {
        if ((remainder & (int32_t)(1u << shifts[step])) != 0) {
            result = srdhm(result, multipliers[step]);
        }
    }
    if (a == 0) {
        return 2147483647; /* F0::One() */
    }
    return result;
}

/* `1 / (1 + x)` for `x` in (0, 1), F0: Newton-Raphson on F2 constants. */
static int32_t one_over_one_plus_x(int32_t a) {
    const int32_t half_denominator = rounding_half_sum(a, 2147483647);
    const int32_t c48_17 = 1515870810; /* F2: 29 fractional bits */
    const int32_t cneg32_17 = -1010580540;
    int32_t x = c48_17 + srdhm(half_denominator, cneg32_17);
    int iteration;

    for (iteration = 0; iteration < 3; ++iteration) {
        const int32_t half_times_x = srdhm(half_denominator, x);
        const int32_t one_minus = (1 << 29) - half_times_x;
        /* `x * one_minus` is F2 x F2 = **F4**, so `Rescale<2>` is a saturating left shift by two.
         * `x * one_minus` 是 F2 x F2 = **F4**，所以 `Rescale<2>` 是饱和左移两位。 */
        x = x + srmpot(srdhm(x, one_minus), 2);
    }
    /* `Rescale<0>(ExactMulByPot<-1>(x))`: `ExactMulByPot` only relabels the scale (F2 -> F1), so
     * the rescale to F0 is a single saturating left shift by one.
     * `Rescale<0>(ExactMulByPot<-1>(x))`：`ExactMulByPot` 只改标定（F2 -> F1），所以到 F0 的
     * rescale 是一次饱和左移一位。 */
    return srmpot(x, 1);
}

/* The reference's `GetReciprocal`: `1/x` in F0 plus the exponent of the headroom. */
/**
 * @brief [en] Count the leading zero bits of a non-zero word, on both compilers this library ships
 *            for.
 * @brief [zh] 数一个非零字的前导零位数，两个本库出货的编译器上都可用。
 * @note [en] `__builtin_clz` is a GCC/Clang builtin with no MSVC spelling, and it was used here
 *            unguarded: the Windows leg then failed to **link** the Python bindings with
 *            `unresolved external symbol __builtin_clz` while every other leg stayed green, because
 *            the Windows build only runs on a commit that asks for it (measured 2026-12-08, run
 *            48016850687). `_BitScanReverse` is the MSVC counterpart and reports the index of the
 *            highest set bit from the least significant end, so the count is `31 - index`.
 * @note [zh] `__builtin_clz` 是 GCC/Clang 的内建，MSVC 没有对应拼法，而这里此前是无保护地使用：
 *            于是 Windows 腿在**链接** Python 绑定时报 `unresolved external symbol __builtin_clz`，
 *            而其它腿全绿——因为 Windows 只在要求它的提交上才跑（2026-12-08 实测，run 48016850687）。
 *            `_BitScanReverse` 是 MSVC 的对应物，它报告最高置位位从最低位起的下标，所以位数是
 *            `31 - index`。
 * @since 0.1.0
 */
static int count_leading_zeros(uint32_t value) {
#if defined(_MSC_VER)
    unsigned long highest = 0U;
    if (_BitScanReverse(&highest, value) == 0U) {
        return 32; /* value == 0: the caller's accumulated sum is at least one, so this is a guard */
    }
    return 31 - (int)highest;
#else
    return (int)__builtin_clz(value);
#endif
}

static int32_t get_reciprocal(int32_t x, int x_integer_digits, int *num_bits_over_unit) {
    const int headroom_plus_one = count_leading_zeros((uint32_t)x);
    const int32_t shifted_sum_minus_one = (int32_t)(((uint32_t)x << headroom_plus_one) - ((uint32_t)1 << 31));

    *num_bits_over_unit = x_integer_digits - headroom_plus_one;
    return one_over_one_plus_x(shifted_sum_minus_one);
}

/* --- the operator ---------------------------------------------------------------------------- */

/**
 * @brief [en] Implements the public `infr_softmax_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_softmax_i8` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_softmax_i8(const int8_t *in, int8_t *out, uint32_t rows, uint32_t depth, const infr_quant *in_quant,
                            const infr_quant *out_quant) {
    int32_t multiplier;
    int left_shift;
    int32_t diff_min;
    uint32_t row;

    if (in == NULL || out == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0U || depth == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The reference requires exactly this output convention, and it is the one the converter emits
     * for a softmax: `scale == 1/256`, `zero_point == -128`. The scale is compared with the same
     * whisker of slack the runtime uses, because exporters write 1/256 as a decimal.
     * 参考实现只接受这一种输出约定，而它正是转换器为 softmax 发出的那一种。步长的比较带上了运行时
     * 用的那点余量，因为导出器把 1/256 写成小数。 */
    if (in_quant == NULL || out_quant == NULL || in_quant->kind != INFR_QUANT_PER_TENSOR ||
        out_quant->kind != INFR_QUANT_PER_TENSOR || out_quant->zero_point != -128 || !(in_quant->scale > 0.0F) ||
        !(out_quant->scale * 256.0F > 0.999F) || !(out_quant->scale * 256.0F < 1.001F)) {
        return INFR_ERR_UNSUPPORTED;
    }

    /* `PreprocessSoftmaxScaling` with `beta = 1` followed by `QuantizeMultiplierGreaterThanOne`: the
     * real multiplier is `scale * 2^(31-5)`, split into a Q31 value and a left shift.
     *
     * The reference does that split with `frexp` on a `double`. For a **float** scale the same pair
     * comes out of the float's own bits, exactly: `scale = m * 2^(e-23)` with `m` in `[2^23, 2^24)`,
     * so `scale * 2^26 = m * 2^(e+3)` and the normalising shift `e+27` turns the Q31 value into
     * `m << 7`, an integer in `[2^30, 2^31)` that needs no rounding. Same numbers as the reference,
     * no `libm`, and nothing to round -- which also keeps this file out of a target's soft-float
     * budget (`double` on a single-precision FPU is a library call).
     *
     * 参考实现用 `double` + `frexp` 做这次拆分。对**float** 步长，同一对 (乘子, 移位) 可以直接从 float
     * 自己的位里**精确**得出：`scale = m * 2^(e-23)`，`m` 在 `[2^23, 2^24)`，于是
     * `scale * 2^26 = m * 2^(e+3)`，归一化移位 `e+27` 把 Q31 值变成 `m << 7`——`[2^30, 2^31)` 上的
     * 整数，不需要任何舍入。与参考同样的数字，不用 `libm`，也没有可舍入的东西；这同时把本文件挡在
     * 目标端的软浮点预算之外（单精度 FPU 上的 `double` 是库调用）。 */
    {
        uint32_t bits = 0U;
        uint32_t exponent_field;
        /* Type punning, not a buffer copy: the destination is `bits` and the length is `sizeof bits`,
         * so the length-confusion class DS121708 exists for cannot occur here. The alternative is a
         * `union`, which is undefined behaviour in C99 for this direction; the standard's blessed
         * spelling of "same bytes, different type" is this call. Suppressed with the reason rather
         * than restructured into something that only looks safer.
         *
         * 类型双关，不是缓冲区拷贝：目标是 `bits`、长度是 `sizeof bits`，所以 DS121708 要抓的长度
         * 混淆这一类在这里不可能发生。另一种写法是 `union`，而在 C99 里这个方向是未定义行为；标准
         * 认可的"同一批字节、另一种类型"的拼法就是这次调用。带理由抑制，而不是重构成一个只是**看起来**
         * 更安全的写法。 */
        memcpy(&bits, &in_quant->scale, sizeof bits); /* DevSkim: ignore DS121708 */
        exponent_field = (bits >> 23) & 0xFFU;
        /* A zero, subnormal, infinite or NaN scale has no such split; the caller's record is wrong. */
        if (exponent_field == 0U || exponent_field == 0xFFU) {
            return INFR_ERR_UNSUPPORTED;
        }
        left_shift = ((int)exponent_field - 127) + 27;
        /* `diff_min` and the rescaled difference both shift by `left_shift`, so a scale outside this
         * window cannot be expressed here at all -- the reference asserts the same thing.
         * `diff_min` 与被缩放的差都要移 `left_shift` 位，所以窗口外的步长在这里根本表达不了——
         * 参考实现断言的是同一件事。 */
        if (left_shift < 0 || left_shift > 30) {
            return INFR_ERR_UNSUPPORTED;
        }
        multiplier = (int32_t)((0x800000U | (bits & 0x7FFFFFU)) << 7);
    }
    /* `diff_min = -CalculateInputRadius(5, left_shift)`: past this the exponential is zero. */
    diff_min = -(int32_t)(((int64_t)31 * (int64_t)(1ll << 26)) >> left_shift);

    for (row = 0; row < rows; ++row) {
        const int8_t *src = in + ((size_t)row * depth);
        int8_t *dst = out + ((size_t)row * depth);
        int32_t max_in_row = -128;
        int32_t sum_of_exps = 0; /* FixedPointAccum: Q19.12 */
        int32_t shifted_scale;
        int num_bits_over_unit = 0;
        int exponent;
        uint32_t c;

        for (c = 0; c < depth; ++c) {
            if ((int32_t)src[c] > max_in_row) {
                max_in_row = (int32_t)src[c];
            }
        }
        for (c = 0; c < depth; ++c) {
            const int32_t difference = (int32_t)src[c] - max_in_row;
            if (difference >= diff_min) {
                const int32_t rescaled =
                    srdhm((int32_t)((int64_t)difference * (int64_t)(1ll << left_shift)), multiplier);
                sum_of_exps += round_divide_pot(exp_negative_q5(rescaled), 12); /* Rescale<12> */
            }
        }
        shifted_scale = get_reciprocal(sum_of_exps, 12, &num_bits_over_unit);
        exponent = num_bits_over_unit + 31 - 8;
        /* The reference asserts this range (`TFLITE_CHECK(0 <= exponent && exponent <= 31)`), which
         * in a library has to be a refusal instead of an abort. It is reachable: a row of 1024 equal
         * classes gives an accumulated sum large enough that the final scaling would shift by 32.
         * 参考实现在这里断言（`TFLITE_CHECK(0 <= exponent && exponent <= 31)`），而在库里断言只能
         * 变成拒绝、不能变成 abort。它是可达的：1024 个相同类别的一行，累加值大到收尾缩放要移 32 位。 */
        if (exponent < 0 || exponent > 31) {
            return INFR_ERR_UNSUPPORTED;
        }

        for (c = 0; c < depth; ++c) {
            const int32_t difference = (int32_t)src[c] - max_in_row;
            int32_t unsat;
            int32_t shifted;
            if (difference >= diff_min) {
                const int32_t rescaled =
                    srdhm((int32_t)((int64_t)difference * (int64_t)(1ll << left_shift)), multiplier);
                const int32_t exp_in_f0 = exp_negative_q5(rescaled);
                unsat = round_divide_pot(srdhm(shifted_scale, exp_in_f0), exponent);
                shifted = unsat - 128;
            } else {
                shifted = -128;
            }
            if (shifted < -128) {
                shifted = -128;
            }
            if (shifted > 127) {
                shifted = 127;
            }
            dst[c] = (int8_t)shifted;
        }
    }
    return INFR_OK;
}
