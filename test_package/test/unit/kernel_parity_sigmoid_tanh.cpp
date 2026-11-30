// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] `sigmoid` and `tanh` scalar cells against a double reference.
 * @brief [zh] `sigmoid` 与 `tanh` 标量格对着 double 参考比较。
 * @note [en] The reference is computed in `double`: comparing a `float` body against a `float`
 *            formula written in the test would pass even if both were equally wrong.
 * @note [zh] 参考用 `double` 算：拿 float 体去比一个用 float 写的公式，即使两边一样错也会通过。
 * @since 0.2.0
 */

namespace {

infr_kernel_fn find(const char* name) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    const infr_kernel_desc* cell = infr_kernel_find_best(name, INFR_DTYPE_F32, INFR_QUANT_NONE);
    EXPECT_NE(nullptr, cell) << name;
    return cell == nullptr ? nullptr : cell->fn;
}

} // namespace

TEST(KernelParitySigmoidTanh, ScalarFp32MatchesDoubleReference) {
    /* A sweep that includes both saturating tails, the linear region, and zero. The tails are the
     * point: `1 / (1 + exp(-x))` reaches exactly 0 and 1 there, and a body that forgot the sign
     * would still look right near zero.
     *
     * 扫描覆盖两侧饱和区、线性区和零。两侧才是重点：`1 / (1 + exp(-x))` 在那里恰好到达 0 与 1，
     * 而把符号写反的体在零附近依然看着对。 */
    const std::vector<float> samples = {-100.0F, -30.0F, -8.0F, -1.5F, -0.25F, 0.0F, 0.25F, 1.5F, 8.0F, 30.0F, 100.0F};
    std::vector<float> sigmoid_in = samples;
    std::vector<float> sigmoid_out(samples.size(), 0.0F);
    std::vector<float> tanh_in = samples;
    std::vector<float> tanh_out(samples.size(), 0.0F);

    const infr_kernel_fn sigmoid = find("sigmoid");
    const infr_kernel_fn tanh_cell = find("tanh");
    ASSERT_NE(nullptr, sigmoid);
    ASSERT_NE(nullptr, tanh_cell);

    const void* sigmoid_inputs[1] = {sigmoid_in.data()};
    void* sigmoid_outputs[1] = {sigmoid_out.data()};
    const void* tanh_inputs[1] = {tanh_in.data()};
    void* tanh_outputs[1] = {tanh_out.data()};
    const auto count = static_cast<uint32_t>(samples.size());
    ASSERT_EQ(INFR_OK, sigmoid(sigmoid_inputs, sigmoid_outputs, count, nullptr));
    ASSERT_EQ(INFR_OK, tanh_cell(tanh_inputs, tanh_outputs, count, nullptr));

    for (size_t i = 0U; i < samples.size(); ++i) {
        const double x = static_cast<double>(samples[i]);
        const double expected_sigmoid = 1.0 / (1.0 + std::exp(-x));
        const double expected_tanh = std::tanh(x);
        EXPECT_NEAR(expected_sigmoid, static_cast<double>(sigmoid_out[i]), 1e-7) << "sigmoid at " << x;
        EXPECT_NEAR(expected_tanh, static_cast<double>(tanh_out[i]), 1e-7) << "tanh at " << x;
    }
}

TEST(KernelParitySigmoidTanh, InPlaceAndNullArguments) {
    /* In place is what the LSTM does to its gate rows, so it is pinned here rather than discovered
     * later.
     *
     * 就地正是 LSTM 对门行做的事，所以在这里钉住，而不是以后才发现。 */
    const infr_kernel_fn sigmoid = find("sigmoid");
    const infr_kernel_fn tanh_cell = find("tanh");
    ASSERT_NE(nullptr, sigmoid);
    ASSERT_NE(nullptr, tanh_cell);

    std::vector<float> values = {-2.0F, 0.0F, 3.0F};
    std::vector<float> reference = values;
    const void* inputs[1] = {reference.data()};
    void* outputs[1] = {reference.data()};
    ASSERT_EQ(INFR_OK, tanh_cell(inputs, outputs, 3U, nullptr));
    EXPECT_NEAR(std::tanh(-2.0F), reference[0], 1e-7F);

    const void* in_place_inputs[1] = {values.data()};
    void* in_place_outputs[1] = {values.data()};
    ASSERT_EQ(INFR_OK, sigmoid(in_place_inputs, in_place_outputs, 3U, nullptr));
    EXPECT_NEAR(1.0F / (1.0F + std::exp(2.0F)), values[0], 1e-7F);

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, sigmoid(nullptr, in_place_outputs, 1U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, tanh_cell(in_place_inputs, nullptr, 1U, nullptr));
    const void* null_input[1] = {nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, sigmoid(null_input, in_place_outputs, 1U, nullptr));
    void* null_output[1] = {nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, tanh_cell(in_place_inputs, null_output, 1U, nullptr));
}
