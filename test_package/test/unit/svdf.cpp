// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] SVDF: the activations, the state advance, and the time mixing -- against a reference
 *            that keeps its own copy of the history.
 * @brief [zh] SVDF：激活值、状态推进与时间混合——对着一个自己保存历史副本的参考实现比。
 * @note [en] This is the one operator whose output depends on a previous call, so the test runs a
 *            **sequence** of two calls and checks the second one against a reference that was fed
 *            the same history. A single-call test would pass on an operator that never shifted the
 *            state at all, which is exactly the bug the second call exists to catch.
 * @note [zh] 这是唯一一个输出依赖上一次调用的算子，所以测试跑**两段**调用序列，第二段对着同样喂了历史
 *            的参考比。只测一次调用的测试会放过"根本不推进状态"的实现，而第二次调用正是为了抓它。
 * @note [en] Values are small integers, so all the products and sums are exact and the comparison is
 *            equality rather than a tolerance.
 * @note [zh] 值都是小整数，所有乘积与和都精确，比较用相等而不是容差。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kInput = 3;
constexpr std::uint32_t kFilters = 2;
constexpr std::uint32_t kUnits = 2;
constexpr std::uint32_t kMemory = 3;

/* The reference keeps `history` as `[memory][filter]`, oldest first, and applies the same rule the
 * header states: append, drop the oldest, then mix with `weights_time`.
 *
 * 参考实现把 `history` 存成 `[步][滤波器]`、最旧在前，并应用头文件写的那条规则：追加、丢掉最旧的、
 * 再与 `weights_time` 混合。 */
std::vector<float> step_reference(std::vector<float>& history, const std::vector<float>& input,
                                  const std::vector<float>& feature, const std::vector<float>& time,
                                  const std::vector<float>& bias) {
    std::vector<float> activation(kFilters, 0.0F);
    for (std::uint32_t f = 0; f < kFilters; ++f) {
        float total = 0.0F;
        for (std::uint32_t i = 0; i < kInput; ++i) {
            total += input[i] * feature[(f * kInput) + i];
        }
        activation[f] = total;
    }
    for (std::uint32_t m = 1; m < kMemory; ++m) {
        for (std::uint32_t f = 0; f < kFilters; ++f) {
            history[((m - 1) * kFilters) + f] = history[(m * kFilters) + f];
        }
    }
    for (std::uint32_t f = 0; f < kFilters; ++f) {
        history[((kMemory - 1) * kFilters) + f] = activation[f];
    }
    std::vector<float> out(kUnits, 0.0F);
    for (std::uint32_t u = 0; u < kUnits; ++u) {
        out[u] = bias[u];
        for (std::uint32_t m = 0; m < kMemory; ++m) {
            for (std::uint32_t f = 0; f < kFilters; ++f) {
                out[u] += history[(m * kFilters) + f] * time[(f * kUnits) + u];
            }
        }
    }
    return out;
}

} // namespace

TEST(Svdf, AdvancesItsStateAcrossTwoCalls) {
    infr_svdf_params params{};
    params.num_filters = kFilters;
    params.num_units = kUnits;
    params.memory_size = kMemory;

    const std::uint32_t input_dims[2] = {1U, kInput};
    const std::uint32_t feature_dims[2] = {kFilters, kInput};
    const std::uint32_t time_dims[2] = {kFilters, kUnits};
    const std::uint32_t state_dims[3] = {1U, kMemory, kFilters};
    const std::uint32_t output_dims[2] = {1U, kUnits};
    infr_shape input_shape{};
    infr_shape feature_shape{};
    infr_shape time_shape{};
    infr_shape state_shape{};
    infr_shape output_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&input_shape, 2U, input_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&feature_shape, 2U, feature_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&time_shape, 2U, time_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&state_shape, 3U, state_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&output_shape, 2U, output_dims));

    std::vector<float> feature{1.0F, 0.0F, -1.0F, 0.5F, 2.0F, 1.0F};
    std::vector<float> time{1.0F, -1.0F, 0.5F, 2.0F};
    std::vector<float> bias{0.0F, 1.0F};
    std::vector<float> state(static_cast<std::size_t>(kMemory) * kFilters, 0.0F);
    std::vector<float> history(state);

    infr_tensor feature_tensor{};
    infr_tensor time_tensor{};
    infr_tensor state_tensor{};
    infr_tensor output_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&feature_tensor, feature.data(), INFR_DTYPE_F32, &feature_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&time_tensor, time.data(), INFR_DTYPE_F32, &time_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&state_tensor, state.data(), INFR_DTYPE_F32, &state_shape));
    std::vector<float> out(kUnits, 0.0F);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&output_tensor, out.data(), INFR_DTYPE_F32, &output_shape));

    alignas(8) std::uint8_t workspace_bytes[128] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    /* Two rows through the same operator and the same state tensor: the second output can only be
     * right if the first call advanced the state, which is what makes this different from every
     * other operator's test in this repository.
     *
     * 两行数据经过同一个算子、同一个状态张量：只有第一次调用推进了状态，第二次输出才可能对——这正是
     * 它与本仓其他算子测试的区别。 */
    const std::vector<std::vector<float>> rows{{1.0F, -2.0F, 3.0F}, {0.0F, 1.0F, -1.0F}};
    for (std::size_t step = 0; step < rows.size(); ++step) {
        infr_tensor input_tensor{};
        ASSERT_EQ(INFR_OK,
                  infr_tensor_init(&input_tensor, const_cast<float*>(rows[step].data()), INFR_DTYPE_F32, &input_shape));
        ASSERT_EQ(INFR_OK, infr_svdf_f32(&input_tensor, &feature_tensor, &time_tensor, bias.data(), &state_tensor,
                                         &params, &output_tensor, &workspace));
        EXPECT_EQ(0U, infr_workspace_used(&workspace));
        const auto expected = step_reference(history, rows[step], feature, time, bias);
        for (std::uint32_t u = 0; u < kUnits; ++u) {
            EXPECT_EQ(expected[u], out[u]) << "step " << step << " unit " << u;
        }
        /* The state is an operand, so the test checks it too: an operator that got the output right
         * by recomputing from scratch would leave it untouched.
         *
         * 状态是操作数，所以测试也查它：一个靠每次从头重算才把输出算对的实现会把它留成原样。 */
        for (std::size_t i = 0; i < state.size(); ++i) {
            EXPECT_EQ(history[i], state[i]) << "state element " << i << " after step " << step;
        }
    }

    /* A single remembered step and no bias: the two degenerate settings the first test never
     * reaches, and both are legal. With `memory_size == 1` the shift is a no-op, which is the one
     * branch the loop above can never take.
     *
     * 只记一步、没有偏置：第一个测试永远到不了的两个退化设置，而它们都是合法的。`memory_size == 1`
     * 时移位是空操作，那正是上面那个循环永远走不到的分支。 */
    {
        infr_svdf_params single = params;
        single.memory_size = 1U;
        const std::uint32_t single_dims[3] = {1U, 1U, kFilters};
        infr_shape single_shape{};
        ASSERT_EQ(INFR_OK, infr_shape_init(&single_shape, 3U, single_dims));
        std::vector<float> single_state(kFilters, 0.5F);
        infr_tensor single_tensor{};
        ASSERT_EQ(INFR_OK, infr_tensor_init(&single_tensor, single_state.data(), INFR_DTYPE_F32, &single_shape));
        /* Its own input tensor: the one further down is declared after this block, and reaching
         * forward for it is what made the first version of this case fail to compile.
         *
         * 它自己的输入张量：下面那个是在本块之后声明的，往前伸手去够它正是这个用例第一版编不过的原因。 */
        float row_data[kInput] = {1.0F, -2.0F, 3.0F};
        infr_tensor single_input{};
        ASSERT_EQ(INFR_OK, infr_tensor_init(&single_input, row_data, INFR_DTYPE_F32, &input_shape));
        ASSERT_EQ(INFR_OK, infr_svdf_f32(&single_input, &feature_tensor, &time_tensor, nullptr, &single_tensor, &single,
                                         &output_tensor, &workspace));
        /* Recomputed here rather than reusing the reference, because the reference carries the
         * three-step history this case does not have.
         *
         * 这里重算而不是复用参考实现，因为那份参考带着本用例没有的三步历史。 */
        float expected_zero = 0.0F;
        float expected_one = 0.0F;
        for (std::uint32_t f = 0; f < kFilters; ++f) {
            expected_zero += single_state[f] * time[(f * kUnits) + 0U];
            expected_one += single_state[f] * time[(f * kUnits) + 1U];
        }
        EXPECT_EQ(expected_zero, out[0]);
        EXPECT_EQ(expected_one, out[1]);
    }

    /* A shape that disagrees with `params` is refused, and a short workspace is refused rather than
     * truncated.
     *
     * 与 `params` 不符的形状被拒绝；workspace 不够是拒绝而不是截断。 */
    infr_svdf_params wrong = params;
    wrong.num_units = kUnits + 1U;
    infr_tensor input_tensor{};
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&input_tensor, const_cast<float*>(rows[0].data()), INFR_DTYPE_F32, &input_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_svdf_f32(&input_tensor, &feature_tensor, &time_tensor, bias.data(),
                                                       &state_tensor, &wrong, &output_tensor, &workspace));
    alignas(8) std::uint8_t tiny_bytes[2U * sizeof(float)] = {};
    infr_workspace tiny{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&tiny, tiny_bytes, sizeof(tiny_bytes)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_svdf_f32(&input_tensor, &feature_tensor, &time_tensor, bias.data(),
                                                       &state_tensor, &params, &output_tensor, &tiny));
}
