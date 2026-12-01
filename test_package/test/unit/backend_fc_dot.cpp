// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
#include <infinfer/runtime/backend.h>
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file
 * @brief [en] The backend capability API: it answers honestly in both configurations.
 * @brief [zh] 后端能力接口：两种配置下都给出诚实答案。
 * @note [en] Two facts are worth pinning. First, the capability functions exist whether or not a
 *            vendor library was compiled in -- a caller must not need an `#ifdef` to ask. Second,
 *            when one is present, its numbers have to agree with the scalar reference: a vendor
 *            body that links but computes something else is worse than no vendor body, and this is
 *            the only check that can tell the difference.
 * @note [zh] 两件事值得钉住。第一，能力函数在有没有厂商库时都存在——调用方不该为了问一句而写
 *            `#ifdef`。第二，有后端时它的数值必须与标量参考一致：一个能链接却算错的厂商体比
 *            没有更糟，而这是唯一能分辨两者的检查。
 * @since 0.1.0
 */

namespace {

/* Deterministic, spread out and not symmetric: a vendor call that swapped the operands or stopped
 * halfway would still miss this fixture.
 *
 * 确定、分散、且不对称：调换两个操作数或中途停下的厂商调用都会在这个夹具上露出来。 */
std::vector<float> make_row(std::size_t count, float offset) {
    std::vector<float> row(count);
    for (std::size_t i = 0U; i < count; ++i) {
        row[i] = offset + 0.5F * static_cast<float>(i % 7U) - 1.25F * static_cast<float>(i % 3U);
    }
    return row;
}

} // namespace

TEST(BackendFcDot, AnswersInBothConfigurations) {
    const int present = infr_backend_present();
    EXPECT_TRUE(present == 0 || present == 1) << "present must answer 0 or 1, got " << present;

    if (present == 0) {
        std::vector<float> x = make_row(4U, 1.0F);
        std::vector<float> w = make_row(4U, -2.0F);
        float out = -1.0F;
        EXPECT_EQ(INFR_ERR_NOT_IMPLEMENTED, infr_backend_fc_dot_f32(x.data(), w.data(), 4U, &out))
            << "an absent backend must say so rather than compute";
    }
}

TEST(BackendFcDot, MatchesTheScalarReferenceWhenPresent) {
    if (infr_backend_present() == 0) {
        GTEST_SKIP() << "no vendor backend compiled in";
    }
    ASSERT_EQ(INFR_OK, infr_kernel_init());

    const std::size_t count = 257U; /* deliberately not a multiple of any vector width */
    std::vector<float> x = make_row(count, 0.75F);
    std::vector<float> w = make_row(count, -0.25F);

    float vendor = 0.0F;
    const infr_status vendor_status =
        infr_backend_fc_dot_f32(x.data(), w.data(), static_cast<uint32_t>(count), &vendor);
    if (vendor_status == INFR_ERR_NOT_IMPLEMENTED) {
        /* A backend can be linked in while its float path was not compiled (the vendor package
         * gates it behind its own switch). Skipping with that reason is the honest answer.
         *
         * 后端可以在场、而它的 float 路径没被编出来（厂商包有自己的开关）。带着这个理由跳过
         * 才是诚实的答案。 */
        GTEST_SKIP() << "the vendor package was built without its float path";
    }
    ASSERT_EQ(INFR_OK, vendor_status);

    const infr_kernel_desc* row = infr_kernel_find("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row);
    float reference = 0.0F;
    const void* inputs[2] = {x.data(), w.data()};
    void* outputs[1] = {&reference};
    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, static_cast<uint32_t>(count), nullptr));

    const double tolerance = 1e-5 * std::fabs(static_cast<double>(reference)) + 1e-6;
    EXPECT_NEAR(static_cast<double>(reference), static_cast<double>(vendor), tolerance)
        << "the vendor body must agree with the scalar reference";
}
