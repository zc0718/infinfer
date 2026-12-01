// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file
 * @brief [en] Parity for `rsqrt`: the third primitive layer normalisation is built from.
 * @brief [zh] `rsqrt` 的 parity：layer normalization 所依赖的第三个原语。
 * @note [en] Compared against `1 / sqrt` in double with a relative tolerance, because `sqrtf` and
 *            `std::sqrt` are different implementations of the same function -- that is the accuracy
 *            contract this cell claims.
 * @note [zh] 与 double 的 `1 / sqrt` 比较，用相对容差，因为 `sqrtf` 与 `std::sqrt` 是同一函数的
 *            两种实现——这就是本格主张的精度契约。
 * @since 0.1.0
 */

namespace {

infr_status run_kernel(const char* name, const void* const* inputs, void* const* outputs, uint32_t count) {
    const infr_kernel_desc* row = infr_kernel_find(name, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    if (row == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    return row->fn(inputs, outputs, count, nullptr);
}

} // namespace

TEST(KernelParityRsqrt, ScalarFp32MatchesDoubleReference) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const std::vector<float> in = {0.25F, 1.0F, 2.0F, 4.0F, 1e-5F, 100.0F};
    std::vector<float> out(in.size(), 0.0F);
    const void* inputs[1] = {in.data()};
    void* outputs[1] = {out.data()};
    ASSERT_EQ(INFR_OK, run_kernel("rsqrt", inputs, outputs, static_cast<uint32_t>(in.size())));

    for (size_t i = 0U; i < in.size(); ++i) {
        const double expected = 1.0 / std::sqrt(static_cast<double>(in[i]));
        const double tolerance = std::max(1e-7, std::fabs(expected) * 1e-6);
        EXPECT_NEAR(expected, static_cast<double>(out[i]), tolerance) << "index " << i;
    }
}

TEST(KernelParityRsqrt, RefusesMissingBuffers) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, run_kernel("rsqrt", nullptr, nullptr, 1U));
}
