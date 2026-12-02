// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] `infr_quantize_multiplier`: the exact split every reference int8 kernel performs.
 * @brief [zh] `infr_quantize_multiplier`：每个参考 int8 内核执行的那次精确拆分。
 * @note [en] Two kinds of assertion, because they catch different mistakes. The **golden pairs**
 *            pin the rounding at the values a hand calculation can follow (powers of two, a ratio
 *            whose mantissa rounds up to 2^31, both clamps). The **property sweep** pins the
 *            meaning over six orders of magnitude: whatever the pair is, `multiplier * 2^shift`
 *            has to reproduce the ratio to within half an LSB. A transcription of the reference
 *            would pin the code's shape; these pin its answer.
 * @note [zh] 两类断言，各自抓不同的错。**金标准对**钉住手算能跟随的取值上的舍入（2 的幂、尾数
 *            恰好进位到 2^31 的比率、两处夹取）。**性质扫描**跨六个数量级钉住它的含义：无论拆出
 *            什么对，`multiplier * 2^shift` 都必须把比率复现到半个 LSB 以内。转写参考只能钉住
 *            代码的形状；这两类钉住的是它的答案。
 * @since 0.1.0
 */

namespace {

void split(double ratio, std::int32_t* multiplier, std::int32_t* shift) {
    *multiplier = -1;
    *shift = -1;
    infr_quantize_multiplier(ratio, multiplier, shift);
}

} // namespace

TEST(QuantMultiplier, MatchesTheHandComputedPairs) {
    struct Case {
        double ratio;
        std::int32_t multiplier;
        std::int32_t shift;
    };
    // `frexp` splits 2^k into mantissa 0.5 and exponent k, so every power of two lands on 2^30.
    // 2^k 被 `frexp` 拆成尾数 0.5 与指数 k，所以每个 2 的幂都落在 2^30 上。
    const Case cases[] = {
        {0.25, 1073741824, -1},
        {0.5, 1073741824, 0},
        {1.0, 1073741824, 1},
        {2.0, 1073741824, 2},
        // 3.0 -> mantissa 0.75, exponent 2; 0.75 * 2^31 is exactly representable.
        {3.0, 1610612736, 2},
        // 0.1 -> mantissa 0.8, exponent -3; 0.8 * 2^31 = 1717986918.4, rounded half away from zero.
        {0.1, 1717986918, -3},
        // A mantissa that rounds up to 2^31 exactly: the pair has to halve it and bump the shift,
        // because 2^31 does not fit in the Q0.31 multiplier.
        // 尾数恰好进位到 2^31：这一对必须把它减半、指数加一，因为 Q0.31 乘子装不下 2^31。
        {0.99999999999, 1073741824, 1},
        // Both clamps.
        {1e-12, 0, 0},
        {1e12, 2147483647, 30},
    };
    for (const Case& item : cases) {
        std::int32_t multiplier = 0;
        std::int32_t shift = 0;
        split(item.ratio, &multiplier, &shift);
        EXPECT_EQ(item.multiplier, multiplier) << "ratio " << item.ratio;
        EXPECT_EQ(item.shift, shift) << "ratio " << item.ratio;
    }
}

TEST(QuantMultiplier, ZeroNegativeAndNaNResolveToZero) {
    const double inputs[] = {
        0.0, -0.0, -1.0, -1e-9, std::numeric_limits<double>::quiet_NaN(), -std::numeric_limits<double>::infinity()};
    for (const double ratio : inputs) {
        std::int32_t multiplier = -1;
        std::int32_t shift = -1;
        split(ratio, &multiplier, &shift);
        EXPECT_EQ(0, multiplier) << "ratio " << ratio;
        EXPECT_EQ(0, shift) << "ratio " << ratio;
    }
    // A NULL out-pointer is a no-op rather than a crash: the contract says "must not be NULL", and
    // a caller that ignores it should not take the process down.
    // NULL 出参是空操作而不是崩溃：契约说"不得为 NULL"，无视它的调用方不该把进程带走。
    std::int32_t multiplier = 7;
    infr_quantize_multiplier(0.5, &multiplier, nullptr);
    EXPECT_EQ(7, multiplier);
}

TEST(QuantMultiplier, ReproducesEveryRatioToWithinHalfAnLsb) {
    // Six decades, because a requantisation ratio is `input.scale * filter.scale / output.scale`
    // and real models produce everything from ~1e-5 to ~1e5 depending on the layer.
    // 六个数量级，因为再量化比率是 `input.scale * filter.scale / output.scale`，真实模型按层不同会
    // 产生从约 1e-5 到约 1e5 的值。
    // Steps -54..54 stay inside the unclamped band: 10^-9 has `frexp` exponent -29 and 10^9
    // has 30, so both edges of the clamp are exercised by the hand cases above instead.
    // -54..54 落在未夹取的区间内：10^-9 的 `frexp` 指数是 -29、10^9 是 30，所以两处夹取
    // 由上面的金标准用例覆盖。
    for (int step = -54; step <= 54; ++step) {
        const double ratio = std::pow(10.0, step / 6.0);
        std::int32_t multiplier = 0;
        std::int32_t shift = 0;
        split(ratio, &multiplier, &shift);
        ASSERT_GE(multiplier, 1073741824) << "ratio " << ratio; /* 2^30 */
        ASSERT_LE(multiplier, 2147483647) << "ratio " << ratio; /* < 2^31 */
        const double reproduced = static_cast<double>(multiplier) * std::ldexp(1.0, shift) / 2147483648.0;
        /* Half an LSB of the Q0.31 multiplier, expressed relatively. */
        EXPECT_LE(std::fabs(reproduced - ratio), ratio * std::ldexp(1.0, -31))
            << "ratio " << ratio << " multiplier " << multiplier << " shift " << shift;
    }
}

namespace {

// The registered `requant` cell, which is how the library's own int8 tails reach the definition.
const infr_kernel_desc* requant_cell() {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    return infr_kernel_find("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
}


} // namespace

// The exact path, driven through the registry the way the library drives it. The three ratios are
// picked for their branches rather than for realism: `1.7` is above one, so the shift is positive
// and the operand is multiplied *before* the high multiply; the conv ratio is below one, the
// common case; and `1e12` hits the `(2^31 - 1, 30)` clamp, which is the only way to reach the
// saturating branches without inventing a multiplier by hand.
TEST(QuantMultiplier, TheRegisteredCellExecutesTheFixedPointPair) {
    struct Case {
        double ratio;
        std::int32_t accumulator;
        std::int32_t zero_point;
        std::int8_t expected;
    };
    // Values computed by hand against the reference's own two-step arithmetic -- which is *not*
    // ideal rounding, and the `acc 1` case is where that shows: `1 * 0.25` is 0.25, which ideal
    // rounding sends to 0, but the reference rounds the doubled operand first (`round(0.5) = 1`)
    // and then shifts, so its answer is 1. Reproducing that quirk is the point of the exercise;
    // "fixing" it here would put this test back in disagreement with every reference kernel.
    const Case cases[] = {
        {1.7, 100, 0, 127}, {1.7, -100, 0, -128}, {0.25, 3, 0, 1},     {0.25, 3, -7, -6},
        {0.25, 1, 0, 1},    {1e12, 1, 0, 127},    {1e12, -1, 0, -128}, {1e12, 0, 0, 0},
    };
    for (const Case& item : cases) {
        infr_quant quant{};
        quant.kind = INFR_QUANT_PER_TENSOR;
        quant.scale = 1.0F;
        quant.zero_point = item.zero_point;
        infr_quant_set_requant(&quant, item.ratio);
        ASSERT_NE(0, quant.requant_multiplier_q31) << "ratio " << item.ratio;
        const infr_kernel_desc* kernel = requant_cell();
        ASSERT_NE(nullptr, kernel);
        std::int8_t out = 0;
        const void* inputs[2] = {&item.accumulator, nullptr};
        void* outputs[1] = {&out};
        ASSERT_EQ(INFR_OK, kernel->fn(inputs, outputs, 1U, &quant)) << "ratio " << item.ratio;
        EXPECT_EQ(static_cast<int>(item.expected), static_cast<int>(out))
            << "ratio " << item.ratio << " acc " << item.accumulator;
    }
}

// Two rules, one struct: the writer always fills both, and a ratio the pair cannot hold leaves the
// portable field at zero so the int8 cells keep refusing it by name.
TEST(QuantMultiplier, TheWriterKeepsBothEncodingsAndRefusesWhatThePairCannotHold) {
    infr_quant quant{};
    quant.requant_multiplier_q31 = 12345;
    quant.requant_shift = 7;
    infr_quant_set_requant(&quant, 0.25);
    EXPECT_EQ(1073741824, quant.requant_multiplier_q31);
    EXPECT_EQ(-1, quant.requant_shift);
    EXPECT_FLOAT_EQ(0.25F, quant.requant_multiplier);

    // Below 2^-31: no pair, and a zero float rather than a tiny one, because a tiny one would let
    // the cell run with a multiplier that means nothing.
    infr_quant_set_requant(&quant, 1e-12);
    EXPECT_EQ(0, quant.requant_multiplier_q31);
    EXPECT_EQ(0, quant.requant_shift);
    EXPECT_EQ(0.0F, quant.requant_multiplier);

    // NULL is a no-op, not a crash: the contract says "may be NULL".
    infr_quant_set_requant(nullptr, 0.25);
}
