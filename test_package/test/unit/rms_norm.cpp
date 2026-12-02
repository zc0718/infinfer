// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] Root-mean-square normalisation, against the definition written out in `double`.
 * @brief [zh] 均方根归一化，对着用 `double` 写出的定义比。
 * @note [en] The reference deliberately does **not** reuse any part of the operator: it computes
 *            `x / sqrt(mean(x^2) + eps) * w` from the definition, so agreement is evidence about the
 *            composition rather than about a copied loop. The tolerance is `1e-6` because the two
 *            sides round differently -- one through a reciprocal square root, the other through a
 *            square root and a division.
 * @note [zh] 参考实现刻意**不**复用算子的任何部分：它照定义算 `x / sqrt(mean(x^2) + eps) * w`，所以
 *            一致是关于**组合**的证据而不是抄了一遍循环。容差取 `1e-6`，因为两边舍入路径不同——一边
 *            走倒数平方根，另一边走平方根加除法。
 * @since 0.1.0
 */

namespace {

std::vector<double> rms_reference(const std::vector<double>& input, const std::vector<double>& weight,
                                  std::uint32_t rows, std::uint32_t last, double epsilon) {
    std::vector<double> out(input.size(), 0.0);
    for (std::uint32_t row = 0; row < rows; ++row) {
        double total = 0.0;
        for (std::uint32_t i = 0; i < last; ++i) {
            const double value = input[(row * last) + i];
            total += value * value;
        }
        const double reciprocal = 1.0 / std::sqrt((total / static_cast<double>(last)) + epsilon);
        for (std::uint32_t i = 0; i < last; ++i) {
            out[(row * last) + i] = input[(row * last) + i] * reciprocal * weight[i];
        }
    }
    return out;
}

} // namespace

TEST(RmsNorm, NormalisesEachRowAlongTheLastAxis) {
    /* Two rows of four, so a row-major mix-up -- the classic mistake in this operator -- changes the
     * numbers. A square single-row case would not.
     *
     * 两行四列，于是「把行当列」这种本算子的经典错误会改变数字；单行的方形用例不会。 */
    constexpr std::uint32_t kRows = 2;
    constexpr std::uint32_t kLast = 4;
    std::vector<float> input{1.0F, -2.0F, 3.0F, -4.0F, 0.5F, 0.25F, -0.125F, 2.0F};
    std::vector<float> weight{1.0F, 0.5F, -1.0F, 2.0F};

    infr_shape input_shape{};
    infr_shape weight_shape{};
    const std::uint32_t input_dims[2] = {kRows, kLast};
    const std::uint32_t weight_dims[1] = {kLast};
    ASSERT_EQ(INFR_OK, infr_shape_init(&input_shape, 2U, input_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&weight_shape, 1U, weight_dims));

    infr_tensor input_tensor{};
    infr_tensor weight_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&input_tensor, input.data(), INFR_DTYPE_F32, &input_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&weight_tensor, weight.data(), INFR_DTYPE_F32, &weight_shape));

    std::vector<float> out(input.size(), 0.0F);
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out.data(), INFR_DTYPE_F32, &input_shape));

    infr_rms_norm_params params{};
    params.epsilon = 1e-5F;
    alignas(8) std::uint8_t workspace_bytes[128] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_rms_norm_f32(&input_tensor, &weight_tensor, &params, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    std::vector<double> exact_input(input.begin(), input.end());
    std::vector<double> exact_weight(weight.begin(), weight.end());
    const auto reference = rms_reference(exact_input, exact_weight, kRows, kLast, static_cast<double>(params.epsilon));
    for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_NEAR(reference[i], static_cast<double>(out[i]), 1e-6) << "element " << i;
    }

    /* RMS norm keeps the sign, and that is the difference from layer norm worth pinning: subtracting
     * the mean would make every row sum to zero, which this must not do.
     *
     * RMS 归一化保留符号，而这正是它与层归一化值得一提的差别：减均值会让每行求和为零，而本算子不该。
     */
    double row_sum = 0.0;
    for (std::uint32_t i = 0; i < kLast; ++i) {
        row_sum += static_cast<double>(out[i]);
    }
    EXPECT_GT(std::fabs(row_sum), 1e-3) << "the first row looks mean-subtracted";

    /* A weight whose extent disagrees with the last axis is refused rather than read past.
     *
     * 长度与末轴不符的权重被拒绝，而不是读越界。 */
    std::vector<float> short_weight{1.0F, 1.0F};
    const std::uint32_t short_dims[1] = {2U};
    infr_shape short_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&short_shape, 1U, short_dims));
    infr_tensor short_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&short_tensor, short_weight.data(), INFR_DTYPE_F32, &short_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_rms_norm_f32(&input_tensor, &short_tensor, &params, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    /* The three refusals that are cheapest to get wrong: a NULL operand, a tensor of the wrong
     * dtype and a rank the plan cannot use. Each one is a line of the operator's gate that a test
     * has to reach, or the gate is decoration.
     *
     * 三处最容易写歪的拒绝：NULL 操作数、dtype 不对的张量、plan 用不了的秩。每一处都是算子门禁里的
     * 一行，测试必须够得到它——否则那道门禁只是装饰。
     */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_rms_norm_f32(nullptr, &weight_tensor, &params, &out_tensor, &workspace));
    std::vector<std::int8_t> bytes_out(out.size(), 0);
    infr_tensor wrong_dtype{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&wrong_dtype, bytes_out.data(), INFR_DTYPE_I8, &input_shape));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_rms_norm_f32(&input_tensor, &weight_tensor, &params, &wrong_dtype, &workspace));
    const std::uint32_t scalar_dims[1] = {1U};
    infr_shape scalar_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&scalar_shape, 1U, scalar_dims));
    infr_tensor rank_one_input{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&rank_one_input, input.data(), INFR_DTYPE_F32, &scalar_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_rms_norm_f32(&rank_one_input, &weight_tensor, &params, &out_tensor, &workspace));

    /* A weight of the wrong rank, and an output whose extents disagree with the input's: the two
     * remaining ways into the plan's refusals.
     *
     * 秩不对的权重，以及与输入尺寸不吻合的输出：进入 plan 拒绝的另外两条路。 */
    const std::uint32_t rank_two_dims[2] = {1U, kLast};
    infr_shape rank_two_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&rank_two_shape, 2U, rank_two_dims));
    infr_tensor rank_two_weight{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&rank_two_weight, weight.data(), INFR_DTYPE_F32, &rank_two_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_rms_norm_f32(&input_tensor, &rank_two_weight, &params, &out_tensor, &workspace));
    const std::uint32_t narrow_dims[2] = {kRows, kLast - 1U};
    infr_shape narrow_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&narrow_shape, 2U, narrow_dims));
    std::vector<float> narrow(kRows * (kLast - 1U), 0.0F);
    infr_tensor narrow_out{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&narrow_out, narrow.data(), INFR_DTYPE_F32, &narrow_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_rms_norm_f32(&input_tensor, &weight_tensor, &params, &narrow_out, &workspace));

    /* And a workspace too small for one row is refused, not truncated.
     *
     * 放不下一行的临时区是拒绝而不是截断。 */
    alignas(8) std::uint8_t tiny_bytes[2U * sizeof(float)] = {};
    infr_workspace tiny{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&tiny, tiny_bytes, sizeof(tiny_bytes)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_rms_norm_f32(&input_tensor, &weight_tensor, &params, &out_tensor, &tiny));
}
