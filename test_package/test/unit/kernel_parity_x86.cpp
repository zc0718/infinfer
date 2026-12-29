// Conan::ImportStart
#include <gtest/gtest.h>

#include <climits>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "kernel_parity_tier.hpp"
#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_x86
 * @file
 * @brief [en] Parity for the whole x86 (SSE2) tier, one case per census cell.
 * @brief [zh] x86（SSE2）整档的 parity，一个 census 格一个用例。
 * @note [en] Unlike the NEON and RVV tiers, these cases actually run in `conan create`:
 *            SSE2 is baseline on x86-64, so the host build carries the tier. That is the point
 *            of adding it -- the two earlier vector tiers are only ever verified by a probe on
 *            another machine, and a tier verified elsewhere is a tier this suite cannot vouch for. The per-kernel criterion still differs
 *            inside the file, and it is stated per case: four cells are bitwise (one IEEE
 *            operation per element, nothing accumulates across elements) and two are judged
 *            with the float window (a reduction carries one running sum in the reference and
 *            one partial sum per lane here).
 * @note [zh] 整档一个文件而不是一内核一个文件：六格是一次增量填的，且共享同一个问题——向量体与
 *            参考实现在同一目标上是否一致。判据在文件内部仍按格分别写明：四格逐位相等（每元素一次
 *            IEEE 运算、没有跨元素的累加），两格用浮点窗口（归约在参考里只有一条流水和，这里每
 *            车道一条部分和）。
 * @since 0.1.0
 */

namespace {

constexpr const char* kNoVector = "no SSE2 in this build: the x86 row is absent by design";
const infr_parity::TierOps kTier = {&infr_kernel_register_x86, INFR_TIER_X86, kNoVector};

} // namespace

TEST(KernelParityX86, AddFp32MatchesScalarBitwise) { infr_parity::add_fp32(kTier); }

TEST(KernelParityX86, MulFp32MatchesScalarBitwise) { infr_parity::mul_fp32(kTier); }

TEST(KernelParityX86, ScaleFp32MatchesScalarBitwise) { infr_parity::scale_fp32(kTier); }

TEST(KernelParityX86, ReluFp32MatchesScalarBitwise) { infr_parity::relu_fp32(kTier); }

TEST(KernelParityX86, MaxFp32MatchesScalarBitwise) { infr_parity::max_fp32(kTier); }

TEST(KernelParityX86, FcFp32MatchesScalarWithinAFloatWindow) { infr_parity::fc_fp32(kTier); }

TEST(KernelParityX86, SumFp32WithinTheFloatWindow) { infr_parity::sum_fp32(kTier); }

TEST(KernelParityX86, ReluInt8MatchesScalarBitwise) { infr_parity::relu_int8(kTier); }

TEST(KernelParityX86, FcInt8MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_x86());
    const infr_kernel_desc* scalar = infr_kernel_find("fc", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    const infr_kernel_desc* row = infr_kernel_find("fc", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_X86);
    ASSERT_NE(nullptr, scalar) << "fc/int8/tensor/scalar is not registered";
    if (row == nullptr) {
        GTEST_SKIP() << kNoVector;
    }

    // Bitwise, and the reason is worth stating because the summation ORDER differs: the
    // reference accumulates in one int32 from left to right, this widens bytes to int16 and
    // folds with _mm_madd_epi16 into four int32 lanes. Integer addition is associative, so the
    // totals are equal exactly rather than approximately -- the same argument the DSP tier
    // rests on. The requantisation tail is not re-implemented either: both call the reference's
    // own clamp, so a rounding drift has nowhere to come from.
    const std::uint32_t lengths[] = {0U, 1U, 3U, 15U, 16U, 17U, 32U, 33U, 64U, 255U};
    std::vector<std::int8_t> x(255);
    std::vector<std::int8_t> w(255);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<std::int8_t>(static_cast<int>((i * 37U) % 255U) - 127);
        w[i] = static_cast<std::int8_t>(static_cast<int>((i * 53U + 11U) % 255U) - 127);
    }
    x[0] = INT8_MIN; /* the value that breaks a widening done with a plain zero-fill */
    w[0] = INT8_MIN;
    x[1] = -1;
    w[1] = 127;
    x[2] = 0;
    w[2] = INT8_MIN;

    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 1.0F;
    quant.zero_point = -7;
    quant.requant_multiplier = 0.0035F; /* non-trivial: exercises the double rounding path */

    const void* inputs[2] = {x.data(), w.data()};
    for (std::uint32_t n : lengths) {
        std::int8_t want = 42;
        std::int8_t got = 42;
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, &quant));
        ASSERT_EQ(INFR_OK, row->fn(inputs, got_out, n, &quant));
        EXPECT_EQ(static_cast<int>(want), static_cast<int>(got)) << "length " << n;
    }

    // Both bodies owe the caller the same refusals: no quant at all, and an unresolved one.
    std::int8_t out = 0;
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(inputs, out_ptr, 4U, nullptr));
    infr_quant unresolved{};
    unresolved.requant_multiplier = 1.0F; /* kind still NONE */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, out_ptr, 4U, &unresolved));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(inputs, out_ptr, 4U, &unresolved));
}

TEST(KernelParityX86, FcInt16MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_x86());
    const infr_kernel_desc* scalar = infr_kernel_find("fc", INFR_DTYPE_I16, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    const infr_kernel_desc* row = infr_kernel_find("fc", INFR_DTYPE_I16, INFR_QUANT_PER_TENSOR, INFR_TIER_X86);
    ASSERT_NE(nullptr, scalar) << "fc/int16/tensor/scalar is not registered";
    if (row == nullptr) {
        GTEST_SKIP() << kNoVector;
    }

    // The corpus exists to hit the one corner the obvious SSE2 form gets wrong: two lanes that
    // are both INT16_MIN squared sum to exactly 2^31, which wraps in `_mm_madd_epi16`'s paired
    // int32 result but not in the reference's int64 accumulator. If a future body switches to the
    // paired form for speed, this case is what fails.
    const std::uint32_t lengths[] = {0U, 1U, 3U, 7U, 8U, 9U, 16U, 17U, 64U, 511U};
    std::vector<std::int16_t> x(511);
    std::vector<std::int16_t> w(511);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<std::int16_t>(static_cast<int>((i * 733U) % 65535U) - 32767);
        w[i] = static_cast<std::int16_t>(static_cast<int>((i * 977U + 13U) % 65535U) - 32767);
    }
    x[0] = INT16_MIN; /* INT16_MIN * INT16_MIN twice is the wrap corner */
    w[0] = INT16_MIN;
    x[1] = INT16_MIN;
    w[1] = INT16_MIN;
    x[2] = INT16_MAX;
    w[2] = INT16_MIN;
    x[3] = -1;
    w[3] = 1;

    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 1.0F;
    quant.zero_point = 5;
    quant.requant_multiplier = 1e-6F; /* keeps the sum inside int16 after requantisation */

    const void* inputs[2] = {x.data(), w.data()};
    for (std::uint32_t n : lengths) {
        std::int16_t want = 42;
        std::int16_t got = 42;
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, &quant));
        ASSERT_EQ(INFR_OK, row->fn(inputs, got_out, n, &quant));
        EXPECT_EQ(static_cast<int>(want), static_cast<int>(got)) << "length " << n;
    }

    std::int16_t out = 0;
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(inputs, out_ptr, 4U, nullptr));
    infr_quant unresolved{};
    unresolved.requant_multiplier = 1.0F;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, out_ptr, 4U, &unresolved));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(inputs, out_ptr, 4U, &unresolved));
}

// Census cell: dot/int8/tensor/x86.
//
// The x86 row of the accumulator cell. Two things are asserted that a "compare against the same
// loop" test would not catch: the vector body must agree with the scalar reference on window
// lengths that are **not** multiples of 16 (a 3x3x3 window is 27, which is the ordinary case and
// the usual place a vector tail stops agreeing), and the accumulator must stay exact against an
// int64 reference, so no int32 wrap can hide inside a plausible-looking total.
TEST(KernelParityX86, DotInt8MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_x86());
    const infr_kernel_desc* scalar = infr_kernel_find("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    const infr_kernel_desc* x86 = infr_kernel_find("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_X86);
    ASSERT_NE(nullptr, scalar);
    if (x86 == nullptr) {
        GTEST_SKIP() << "no SSE2 in this build: the x86 row is absent by design";
    }

    for (std::uint32_t n : {0U, 1U, 9U, 16U, 17U, 27U, 31U, 144U, 576U}) {
        std::vector<std::int8_t> x(n == 0U ? 1U : n, 0);
        std::vector<std::int8_t> w(n == 0U ? 1U : n, 0);
        for (std::uint32_t i = 0; i < n; ++i) {
            x[i] = static_cast<std::int8_t>((i * 37U) % 255U - 127);
            w[i] = static_cast<std::int8_t>((i * 53U) % 255U - 127);
        }
        std::int32_t want = 0;
        std::int32_t got = 0;
        const void* inputs[2] = {x.data(), w.data()};
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, x86->fn(inputs, got_out, n, nullptr));
        EXPECT_EQ(want, got) << "element_count " << n;

        // And the reference is exact, so agreement cannot be agreement about a wrapped value.
        std::int64_t exact = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            exact += static_cast<std::int64_t>(x[i]) * static_cast<std::int64_t>(w[i]);
        }
        ASSERT_GE(exact, INT32_MIN);
        ASSERT_LE(exact, INT32_MAX);
        EXPECT_EQ(static_cast<std::int32_t>(exact), got) << "element_count " << n;
    }
}
