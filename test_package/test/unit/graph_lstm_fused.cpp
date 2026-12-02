// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] The fused LSTM against an implementation that never calls the library.
 * @brief [zh] fused LSTM 对照一份从不调用本库的实现。
 * @note [en] The expected numbers come from a Python transcription of the same written rule (the
 *            four TFLite gates, `sigmoid` on `i`/`f`/`o`, `tanh` on the candidate and on `c'`),
 *            evaluated in `double`. The operator computes them through five fp32 kernels, so the
 *            comparison is a tolerance and the tolerance is stated: `1e-6` is twelve times the
 *            largest fp32 rounding a three-step chain of these widths can accumulate, and it is
 *            far below the difference a permuted gate produces (the gate that is `f` read as `o`
 *            moves the first step's output by ~0.006, three orders of magnitude above this bound).
 * @note [zh] 期望值来自同一条书面规则的 Python 实现（TFLite 的四个门、`i`/`f`/`o` 用 `sigmoid`、
 *            候选与 `c'` 用 `tanh`），在 `double` 里求值。算子经五个 fp32 内核算出它们，所以比较是
 *            带容差的，而这个容差写出来：`1e-6` 是这个宽度三步链能累积的最大 fp32 舍入的十二倍，
 *            又远小于门序搞错造成的差异（把 `f` 读成 `o` 会让第一步输出移动约 0.006，比这个界大
 *            三个数量级）。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kHidden = 2U;
constexpr std::uint32_t kInput = 2U;
constexpr std::uint32_t kSteps = 3U;

// Row-major `[hidden][input]` and `[hidden][hidden]`, in the operator's gate order `i, f, c, o`.
// 行主序的 `[hidden][input]` 与 `[hidden][hidden]`，按算子的门序 `i, f, c, o`。
constexpr float kInputToInput[kHidden * kInput] = {0.10F, -0.20F, 0.30F, 0.40F};
constexpr float kInputToForget[kHidden * kInput] = {-0.10F, 0.05F, 0.20F, -0.30F};
constexpr float kInputToCell[kHidden * kInput] = {0.25F, 0.15F, -0.35F, 0.45F};
constexpr float kInputToOutput[kHidden * kInput] = {0.05F, -0.25F, 0.15F, 0.35F};
constexpr float kRecurrentToInput[kHidden * kHidden] = {0.11F, 0.22F, -0.33F, 0.44F};
constexpr float kRecurrentToForget[kHidden * kHidden] = {-0.11F, 0.22F, 0.33F, -0.44F};
constexpr float kRecurrentToCell[kHidden * kHidden] = {0.55F, -0.66F, 0.77F, 0.88F};
constexpr float kRecurrentToOutput[kHidden * kHidden] = {-0.55F, -0.66F, 0.77F, -0.88F};
constexpr float kInputBias[kHidden] = {0.01F, -0.02F};
constexpr float kForgetBias[kHidden] = {0.03F, -0.04F};
constexpr float kCellBias[kHidden] = {0.05F, 0.06F};
constexpr float kOutputBias[kHidden] = {-0.07F, 0.08F};
constexpr float kActivations[kSteps * kInput] = {0.5F, -1.0F, 1.5F, 0.25F, -0.75F, 2.0F};
// Static, not a local of `build()`: the tensor holds the pointer, and a stack array that dies with
// the builder is the kind of dangling read that produces plausible garbage instead of a failure.
// 用静态而不是 `build()` 的局部变量：张量保存的是指针，而随构造器一起消失的栈数组正是那种
// "产出看起来合理的垃圾"而不是报错的悬空读。
constexpr float kZeroState[kHidden] = {0.0F, 0.0F};

// Python, `double`, same rule:
//   step0 h = [0.007776734451761789, -0.09838609638221307]
//   step1 h = [0.12771849304837998, -0.22226776497835085]
//   step2 h = [0.09981687703906073, 0.24882661226409064]
constexpr float kExpected[kSteps * kHidden] = {0.007776734F,  -0.098386096F, 0.127718493F,
                                               -0.222267765F, 0.099816877F,  0.248826612F};

struct Fixture {
    infr_tensor input{};
    infr_tensor hidden{};
    infr_tensor cell{};
    infr_tensor output{};
    infr_tensor weights[12]{};
    infr_lstm_fused_weights bundle{};
    infr_lstm_fused_params params{};
    float output_data[kSteps * kHidden]{};
    const float* input_data = kActivations;
    const float* hidden_data = nullptr;
    const float* cell_data = nullptr;
    bool optional_set = false;
    infr_tensor peephole{};
};

void build(Fixture* fixture) {
    infr_shape input_shape{};
    infr_shape state_shape{};
    infr_shape output_shape{};
    infr_shape matrix_input{};
    infr_shape matrix_hidden{};
    infr_shape bias_shape{};
    const std::uint32_t input_dims[3] = {1U, kSteps, kInput};
    const std::uint32_t state_dims[2] = {1U, kHidden};
    const std::uint32_t output_dims[3] = {1U, kSteps, kHidden};
    const std::uint32_t matrix_input_dims[2] = {kHidden, kInput};
    const std::uint32_t matrix_hidden_dims[2] = {kHidden, kHidden};
    const std::uint32_t bias_dims[1] = {kHidden};
    ASSERT_EQ(INFR_OK, infr_shape_init(&input_shape, 3U, input_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&state_shape, 2U, state_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&output_shape, 3U, output_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&matrix_input, 2U, matrix_input_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&matrix_hidden, 2U, matrix_hidden_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&bias_shape, 1U, bias_dims));

    fixture->hidden_data = kZeroState;
    fixture->cell_data = kZeroState;
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&fixture->input, const_cast<float*>(fixture->input_data), INFR_DTYPE_F32, &input_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&fixture->hidden, const_cast<float*>(fixture->hidden_data), INFR_DTYPE_F32,
                                        &state_shape));
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&fixture->cell, const_cast<float*>(fixture->cell_data), INFR_DTYPE_F32, &state_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&fixture->output, fixture->output_data, INFR_DTYPE_F32, &output_shape));

    const float* input_matrices[4] = {kInputToInput, kInputToForget, kInputToCell, kInputToOutput};
    const float* recurrent_matrices[4] = {kRecurrentToInput, kRecurrentToForget, kRecurrentToCell, kRecurrentToOutput};
    const float* biases[4] = {kInputBias, kForgetBias, kCellBias, kOutputBias};
    for (std::uint32_t gate = 0U; gate < 4U; ++gate) {
        ASSERT_EQ(INFR_OK, infr_tensor_init(&fixture->weights[gate], const_cast<float*>(input_matrices[gate]),
                                            INFR_DTYPE_F32, &matrix_input));
        ASSERT_EQ(INFR_OK, infr_tensor_init(&fixture->weights[4U + gate], const_cast<float*>(recurrent_matrices[gate]),
                                            INFR_DTYPE_F32, &matrix_hidden));
        ASSERT_EQ(INFR_OK, infr_tensor_init(&fixture->weights[8U + gate], const_cast<float*>(biases[gate]),
                                            INFR_DTYPE_F32, &bias_shape));
    }
    fixture->bundle = infr_lstm_fused_weights{};
    fixture->bundle.input_to_input = &fixture->weights[0];
    fixture->bundle.input_to_forget = &fixture->weights[1];
    fixture->bundle.input_to_cell = &fixture->weights[2];
    fixture->bundle.input_to_output = &fixture->weights[3];
    fixture->bundle.recurrent_to_input = &fixture->weights[4];
    fixture->bundle.recurrent_to_forget = &fixture->weights[5];
    fixture->bundle.recurrent_to_cell = &fixture->weights[6];
    fixture->bundle.recurrent_to_output = &fixture->weights[7];
    fixture->bundle.input_gate_bias = &fixture->weights[8];
    fixture->bundle.forget_gate_bias = &fixture->weights[9];
    fixture->bundle.cell_gate_bias = &fixture->weights[10];
    fixture->bundle.output_gate_bias = &fixture->weights[11];
    fixture->params.timesteps = kSteps;
    fixture->params.input_size = kInput;
    fixture->params.hidden_size = kHidden;
}

} // namespace

TEST(LstmFused, ThreeStepsMatchAnIndependentImplementation) {
    Fixture fixture;
    build(&fixture);
    alignas(8) std::uint8_t workspace_bytes[4096] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    ASSERT_EQ(INFR_OK, infr_lstm_fused_f32(&fixture.input, &fixture.hidden, &fixture.cell, &fixture.bundle,
                                           &fixture.params, &fixture.output, &workspace));
    for (std::uint32_t index = 0U; index < kSteps * kHidden; ++index) {
        EXPECT_NEAR(kExpected[index], fixture.output_data[index], 1e-6F)
            << "element " << index << " (step " << (index / kHidden) << ", row " << (index % kHidden) << ")";
    }
    /* The workspace comes back where it started, which is what lets a longer graph run after this
     * one without a second arena.
     *
     * 工作区回到起点，后续更长的图不必再要第二块 arena。 */
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

TEST(LstmFused, RefusesTheOptionalFamiliesThisSubsetDoesNotImplement) {
    Fixture fixture;
    build(&fixture);
    alignas(8) std::uint8_t workspace_bytes[4096] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    const std::uint32_t bias_dims[1] = {kHidden};
    infr_shape bias_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&bias_shape, 1U, bias_dims));
    const float peephole_data[kHidden] = {0.1F, 0.2F};
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&fixture.peephole, const_cast<float*>(peephole_data), INFR_DTYPE_F32, &bias_shape));

    fixture.bundle.cell_to_input = &fixture.peephole;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_lstm_fused_f32(&fixture.input, &fixture.hidden, &fixture.cell, &fixture.bundle,
                                                        &fixture.params, &fixture.output, &workspace));
    fixture.bundle.cell_to_input = nullptr;

    fixture.bundle.projection = &fixture.peephole;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_lstm_fused_f32(&fixture.input, &fixture.hidden, &fixture.cell, &fixture.bundle,
                                                        &fixture.params, &fixture.output, &workspace));
    fixture.bundle.projection = nullptr;

    fixture.bundle.output_layer_norm_coefficient = &fixture.peephole;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_lstm_fused_f32(&fixture.input, &fixture.hidden, &fixture.cell, &fixture.bundle,
                                                        &fixture.params, &fixture.output, &workspace));
    fixture.bundle.output_layer_norm_coefficient = nullptr;

    // And a missing required weight is an argument error, not an unsupported one: the two mean
    // different things to an importer.
    // 缺少必需权重是参数错误而不是"不支持"：两者对导入器的含义不同。
    fixture.bundle.input_to_cell = nullptr;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_fused_f32(&fixture.input, &fixture.hidden, &fixture.cell, &fixture.bundle, &fixture.params,
                                  &fixture.output, &workspace));
}

TEST(LstmFused, RefusesAShapeThatDisagreesOrAWorkspaceThatIsShort) {
    Fixture fixture;
    build(&fixture);
    alignas(8) std::uint8_t warehouse[4096] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, warehouse, sizeof(warehouse)));

    /* Ten rows of `hidden` floats is the whole claim, so a workspace of nine rows must be refused
     * with `BUFFER_TOO_SMALL` rather than reading past it.
     *
     * 十行 `hidden` 个 float 就是全部需求，所以九行的工作区必须以 `BUFFER_TOO_SMALL` 被拒绝，而不是
     * 越界读。
     */
    alignas(8) std::uint8_t narrow[36] = {}; /* 9 * 2 * 4 bytes */
    infr_workspace small{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&small, narrow, sizeof(narrow)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_lstm_fused_f32(&fixture.input, &fixture.hidden, &fixture.cell, &fixture.bundle, &fixture.params,
                                  &fixture.output, &small));
    EXPECT_EQ(0U, infr_workspace_used(&small));

    infr_lstm_fused_params wrong = fixture.params;
    wrong.timesteps = kSteps + 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_fused_f32(&fixture.input, &fixture.hidden, &fixture.cell,
                                                             &fixture.bundle, &wrong, &fixture.output, &workspace));

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_fused_f32(nullptr, &fixture.hidden, &fixture.cell, &fixture.bundle,
                                                             &fixture.params, &fixture.output, &workspace));
}
