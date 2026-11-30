// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] `infr_layer_norm_f32`: the two-pass normalisation, the epsilon, and the optionals.
 * @brief [zh] `infr_layer_norm_f32`：两遍式归一化、epsilon，以及可选的仿射参数。
 * @note [en] The expectations are computed in double from the same definition, so a test cannot
 *            "agree" with the implementation by sharing its rounding. The zero-variance case is the
 *            one that proves epsilon is applied: without it every value in that block is +inf or
 *            NaN, and a fixture with ordinary variance would never notice.
 * @note [zh] 期望值用 double 按同一定义算出，这样测试不可能"与实现共享舍入"而恰好一致。零方差
 *            那个用例是证明 epsilon 真的被加上的那一个：不加的话整块都是 +inf 或 NaN，而普通
 *            方差的夹具永远发现不了。
 * @since 0.2.0
 */

namespace {

infr_tensor make_tensor(float* data, uint32_t rank, const uint32_t* dims) {
    infr_tensor t{};
    t.data = data;
    t.dtype = INFR_DTYPE_F32;
    t.quant.kind = INFR_QUANT_NONE;
    t.shape.rank = static_cast<uint8_t>(rank);
    t.shape.elem_count = 1U;
    for (uint32_t a = 0U; a < rank; ++a) {
        t.shape.dims[a] = dims[a];
        t.shape.elem_count *= dims[a];
    }
    return t;
}

} // namespace

TEST(GraphLayerNormF32, NormalisesTheLastAxisWithoutAffine) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {1U, 3U};
    std::vector<float> in = {1.0F, 2.0F, 3.0F};
    infr_tensor input = make_tensor(in.data(), 2U, dims);
    std::vector<float> out(3U, -1.0F);
    infr_tensor output = make_tensor(out.data(), 2U, dims);
    infr_layer_norm_params params{};
    params.axis = 1U;
    params.epsilon = 1e-5F;

    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&input, nullptr, nullptr, &params, &output));

    const double mean = 2.0;
    const double variance = ((1.0 - mean) * (1.0 - mean) + 0.0 + (3.0 - mean) * (3.0 - mean)) / 3.0;
    const double inverse = 1.0 / std::sqrt(variance + static_cast<double>(params.epsilon));
    const double expected[3] = {(1.0 - mean) * inverse, 0.0, (3.0 - mean) * inverse};
    for (size_t i = 0U; i < 3U; ++i) {
        EXPECT_NEAR(expected[i], static_cast<double>(out[i]), 1e-5) << "index " << i;
    }
}

TEST(GraphLayerNormF32, AppliesScaleAndBiasPerRow) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {2U, 3U};
    /* Two rows with the same shape and different means, so a gamma that was applied to the wrong
     * row shows up as a wrong value rather than as a plausible one. */
    std::vector<float> in = {1.0F, 2.0F, 3.0F, 10.0F, 20.0F, 30.0F};
    infr_tensor input = make_tensor(in.data(), 2U, dims);
    std::vector<float> out(6U, -1.0F);
    infr_tensor output = make_tensor(out.data(), 2U, dims);
    std::vector<float> gamma = {1.0F, 2.0F, 3.0F};
    std::vector<float> beta = {0.5F, -0.5F, 0.0F};
    const uint32_t affine_dims[1] = {3U};
    infr_tensor gamma_tensor = make_tensor(gamma.data(), 1U, affine_dims);
    infr_tensor beta_tensor = make_tensor(beta.data(), 1U, affine_dims);
    infr_layer_norm_params params{};
    params.axis = 1U;
    params.epsilon = 1e-5F;

    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&input, &gamma_tensor, &beta_tensor, &params, &output));

    for (uint32_t row = 0U; row < 2U; ++row) {
        const double base = row == 0U ? 0U : 3U;
        double mean = 0.0;
        for (uint32_t c = 0U; c < 3U; ++c) {
            mean += static_cast<double>(in[base + c]);
        }
        mean /= 3.0;
        double variance = 0.0;
        for (uint32_t c = 0U; c < 3U; ++c) {
            variance += (static_cast<double>(in[base + c]) - mean) * (static_cast<double>(in[base + c]) - mean);
        }
        variance /= 3.0;
        const double inverse = 1.0 / std::sqrt(variance + static_cast<double>(params.epsilon));
        for (uint32_t c = 0U; c < 3U; ++c) {
            const double normalised = (static_cast<double>(in[base + c]) - mean) * inverse;
            const double expected = normalised * static_cast<double>(gamma[c]) + static_cast<double>(beta[c]);
            EXPECT_NEAR(expected, static_cast<double>(out[base + c]), 1e-5) << "row " << row << " column " << c;
        }
    }
}

TEST(GraphLayerNormF32, FlatBlockProducesZerosNotInfinities) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[1] = {4U};
    std::vector<float> in = {5.0F, 5.0F, 5.0F, 5.0F};
    infr_tensor input = make_tensor(in.data(), 1U, dims);
    std::vector<float> out(4U, -1.0F);
    infr_tensor output = make_tensor(out.data(), 1U, dims);
    infr_layer_norm_params params{};
    params.axis = 0U;
    params.epsilon = 1e-5F;

    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&input, nullptr, nullptr, &params, &output));
    for (size_t i = 0U; i < out.size(); ++i) {
        EXPECT_TRUE(std::isfinite(out[i]));
        EXPECT_NEAR(0.0, static_cast<double>(out[i]), 1e-6) << "index " << i;
    }
}

TEST(GraphLayerNormF32, NormalisesAcrossAllAxesWhenTheAxisIsZero) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {2U, 2U};
    std::vector<float> in = {1.0F, 2.0F, 3.0F, 4.0F};
    infr_tensor input = make_tensor(in.data(), 2U, dims);
    std::vector<float> out(4U, -1.0F);
    infr_tensor output = make_tensor(out.data(), 2U, dims);
    infr_layer_norm_params params{};
    params.axis = 0U;
    params.epsilon = 1e-5F;

    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&input, nullptr, nullptr, &params, &output));

    /* One block of four: mean 2.5, variance 1.25. */
    const double inverse = 1.0 / std::sqrt(1.25 + static_cast<double>(params.epsilon));
    for (size_t i = 0U; i < out.size(); ++i) {
        const double expected = (static_cast<double>(in[i]) - 2.5) * inverse;
        EXPECT_NEAR(expected, static_cast<double>(out[i]), 1e-5) << "index " << i;
    }
}

TEST(GraphLayerNormF32, RefusesWhatItCannotHonour) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {1U, 3U};
    std::vector<float> in = {1.0F, 2.0F, 3.0F};
    infr_tensor input = make_tensor(in.data(), 2U, dims);
    std::vector<float> out(3U, 0.0F);
    infr_tensor output = make_tensor(out.data(), 2U, dims);
    infr_layer_norm_params params{};
    params.axis = 1U;
    params.epsilon = 1e-5F;

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_layer_norm_f32(nullptr, nullptr, nullptr, &params, &output));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_layer_norm_f32(&input, nullptr, nullptr, nullptr, &output));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_layer_norm_f32(&input, nullptr, nullptr, &params, nullptr));

    infr_layer_norm_params bad_axis = params;
    bad_axis.axis = 2U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_layer_norm_f32(&input, nullptr, nullptr, &bad_axis, &output));

    const uint32_t wrong[2] = {3U, 1U};
    infr_tensor mismatched = make_tensor(out.data(), 2U, wrong);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_layer_norm_f32(&input, nullptr, nullptr, &params, &mismatched));

    std::vector<float> short_gamma = {1.0F, 2.0F};
    const uint32_t gamma_dims[1] = {2U};
    infr_tensor short_tensor = make_tensor(short_gamma.data(), 1U, gamma_dims);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_layer_norm_f32(&input, &short_tensor, nullptr, &params, &output));

    infr_tensor non_f32 = make_tensor(in.data(), 2U, dims);
    non_f32.dtype = INFR_DTYPE_I8;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_layer_norm_f32(&non_f32, nullptr, nullptr, &params, &output));

    std::vector<float> full_gamma = {1.0F, 1.0F, 1.0F};
    const uint32_t full_dims[1] = {3U};
    infr_tensor gamma_wrong_dtype = make_tensor(full_gamma.data(), 1U, full_dims);
    gamma_wrong_dtype.dtype = INFR_DTYPE_I8;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_layer_norm_f32(&input, &gamma_wrong_dtype, nullptr, &params, &output));
}
