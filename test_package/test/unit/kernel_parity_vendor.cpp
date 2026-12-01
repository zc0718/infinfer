// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] The vendor tier's two cells, judged against the arithmetic they claim to implement.
 * @brief [zh] 厂商档的两个格，对着它们声称实现的算术判定。
 * @note [en] The criterion is bitwise, not a tolerance, and that is deliberate: an elementwise
 *            `a + b` on fp32 has exactly one correct answer per element, so anything that is not
 *            bitwise identical is a different operation (a fused multiply-add, a clamp applied with
 *            the wrong range, a strided read). A tolerance here would hide exactly the mistakes
 *            this row can make.
 * @note [zh] 判据是逐位而不是容差，这是刻意的：fp32 上的逐元素 `a + b` 每个元素只有一个正确答案，
 *            所以不是逐位相同就说明做的是**另一件事**（融合乘加、用错区间做的钳位、带步长读）。
 *            这里放一个容差，恰好会盖住这一行可能犯的错。
 * @since 0.1.0
 */

namespace {

infr_kernel_fn find_vendor(const char* name) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    /* The exact lookup, not "the best one": a vendor tier is opt-in, so the policy does not
     * select it on a host, and asking `find_best` would test the policy instead of the body.
     *
     * 用精确查找而不是"最优的那一个"：厂商档是显式选择的，宿主上策略不会选它，问
     * `find_best` 测到的会是策略而不是主体。 */
    const infr_kernel_desc* cell = infr_kernel_find(name, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_VENDOR);
    return cell == nullptr ? nullptr : cell->fn;
}

const char* kSkipReason = "no vendor library is configured in this build";

} // namespace

TEST(KernelParityVendor, AddFp32MatchesScalarBitwise) {
    const infr_kernel_fn fn = find_vendor("add");
    if (fn == nullptr) {
        GTEST_SKIP() << kSkipReason;
    }
    /* A mix that includes signed zeros and a value whose exact sum needs a wider mantissa: an
     * implementation that reassociated the operands would differ here and nowhere else.
     *
     * 混合了含带符号零、以及一个精确和需要更宽尾数的值：把操作数换序或重结合的实现只会在这种点
     * 上不同。 */
    std::vector<float> left = {0.0F, -0.0F, 1.0F, -1.0F, 1.0e20F, 1.0F, 3.5F, -7.25F};
    std::vector<float> right = {-0.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0e20F, -0.125F, 0.0625F};
    std::vector<float> out(left.size(), 0.0F);
    const void* inputs[2] = {left.data(), right.data()};
    void* outputs[1] = {out.data()};
    ASSERT_EQ(INFR_OK, fn(inputs, outputs, static_cast<uint32_t>(left.size()), nullptr));
    for (size_t i = 0; i < left.size(); ++i) {
        const float expected = left[i] + right[i];
        EXPECT_EQ(expected, out[i]) << "index " << i;
    }
}

TEST(KernelParityVendor, MulFp32MatchesScalarBitwise) {
    const infr_kernel_fn fn = find_vendor("mul");
    if (fn == nullptr) {
        GTEST_SKIP() << kSkipReason;
    }
    std::vector<float> left = {0.0F, -0.0F, -1.0F, 1.0e20F, 3.5F, -7.25F, 1.0F / 3.0F};
    std::vector<float> right = {-0.0F, 5.0F, -1.0F, 1.0e-20F, -0.125F, 0.0625F, 3.0F};
    std::vector<float> out(left.size(), 0.0F);
    const void* inputs[2] = {left.data(), right.data()};
    void* outputs[1] = {out.data()};
    ASSERT_EQ(INFR_OK, fn(inputs, outputs, static_cast<uint32_t>(left.size()), nullptr));
    for (size_t i = 0; i < left.size(); ++i) {
        const float expected = left[i] * right[i];
        EXPECT_EQ(expected, out[i]) << "index " << i;
    }

    /* The rejection path is part of the contract every tier shares, so it is checked here too.
     *
     * 拒绝路径是每一档共享的契约的一部分，所以这里也检查。 */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, fn(nullptr, outputs, 1U, nullptr));
    const void* null_input[2] = {nullptr, right.data()};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, fn(null_input, outputs, 1U, nullptr));
    EXPECT_EQ(INFR_OK, fn(inputs, outputs, 0U, nullptr));
}

TEST(KernelParityVendor, CellsTheVendorDoesNotCarryStillFallBack) {
    /* A vendor tier covers a *few* cells, so the interesting question is not only "does the
     * carried cell match" but "does the policy still find a body for the ones it does not
     * carry". Without the fallback a partial vendor build would turn into a missing kernel.
     *
     * 厂商档只覆盖**少数**格，所以真正要问的不只是"它覆盖的那格对不对"，还有"它不覆盖的那些
     * 格，策略是否仍能找到一个主体"。没有回退，一个只覆盖一部分的厂商构建就会变成"缺内核"。
     */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    if (infr_kernel_find("add", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_VENDOR) == nullptr) {
        GTEST_SKIP() << kSkipReason;
    }
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_VENDOR));
    const infr_kernel_desc* carried = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, carried);
    EXPECT_EQ(INFR_TIER_VENDOR, carried->tier);
    const infr_kernel_desc* absent = infr_kernel_find_best("relu", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, absent) << "a cell the vendor does not carry lost its reference row";
    EXPECT_EQ(INFR_TIER_SCALAR, absent->tier) << "the fallback did not reach the reference tier";
    EXPECT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
}
