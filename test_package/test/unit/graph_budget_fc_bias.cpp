// H-07 C11 budget evidence: a two-row fully connected layer with an optional bias, measured in both train and eval.
//
// H-07 C11 预算证据：带可选偏置的两行全连接层，训练与推理两种模式都给出精确腿尺寸。
//
// The existing budget models cover an adapt chain, a frozen fc, a ReLU MLP and an embedding table, but none carries
// the third `fc` operand. This fifth model pins that operand's state, gradient and step path in the same table: four
// weight floats plus two bias floats persist, the two-row input and output live in the activation/workspace leg,
// and a single backward pass accumulates one bias gradient per output column across rows.
//
// 现有预算模型覆盖适配链、冻结 fc、ReLU MLP 和嵌入表，但都没有带 `fc` 的第三操作数。第五个模型把该操作数的
// 状态、梯度与步进路径钉进同一张表：4 个权重 float 加 2 个偏置 float 进持久腿，两行输入输出进激活/工作区
// 腿，单次反向按行累加每个输出列的偏置梯度。
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include <infinfer/infinfer.h>

namespace {

enum SlotId : uint32_t {
    S_X = 0,
    S_W = 1,
    S_B = 2,
    S_Y = 3,
    S_COUNT = 4,
};

/* X [2,2] (4 f32), W [2,2] (4 parameters), B [2] (2 parameters), Y [2,2] (4 f32).
 *
 * X [2,2]（4 个 f32）、W [2,2]（4 个参数）、B [2]（2 个参数）、Y [2,2]（4 个 f32）。 */
const infr_graph_slot kSlots[S_COUNT] = {
    {.elem_count = 4, .rows = 2, .cols = 2, .is_parameter = 0},
    {.elem_count = 4, .rows = 2, .cols = 2, .is_parameter = 1},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 1},
    {.elem_count = 4, .rows = 2, .cols = 2, .is_parameter = 0},
};

const uint32_t kFcIn[3] = {S_X, S_W, S_B};
const uint32_t kYOut[1] = {S_Y};
const infr_graph_node kNode[1] = {
    {.op = "fc", .inputs = kFcIn, .input_count = 3, .outputs = kYOut, .output_count = 1},
};

/* State: 6 parameters (24 B). Retain: 8 forward values (32 B) + 14 gradients (56 B) + one 4-float scratch (16 B) = 104 B.
 * Eval workspace: the 8 forward values (32 B).
 *
 * 持久腿：6 个参数（24 B）。保留腿：8 个前向值（32 B）+ 14 个梯度（56 B）+ 一块 4 float 临时区
 * （16 B）= 104 B。推理工作区：8 个前向值（32 B）。 */
constexpr size_t kStateBytes = 6U * sizeof(float);
constexpr size_t kActBytes = (8U + 14U + 4U) * sizeof(float);
constexpr size_t kWorkspaceBytes = 8U * sizeof(float);

class BudgetFcBias : public ::testing::Test {
  protected:
    void SetUp() override { ASSERT_EQ(INFR_OK, infr_kernel_init()); }
};

} // namespace

TEST_F(BudgetFcBias, TrainLegsAreExactAndForwardBackwardRun) {
    alignas(8) uint8_t state_storage[kStateBytes] = {};
    alignas(8) uint8_t act_storage[kActBytes] = {};
    infr_state_region state{};
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage, sizeof state_storage));
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, act_storage, sizeof act_storage));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_STEP, kSlots, S_COUNT, kNode, 1U, nullptr, &activation, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));

    auto* x = static_cast<float*>(infr_graph_slot_data(&graph, S_X));
    auto* w = static_cast<float*>(infr_graph_slot_data(&graph, S_W));
    auto* b = static_cast<float*>(infr_graph_slot_data(&graph, S_B));
    x[0] = 1.0F;
    x[1] = 2.0F;
    x[2] = 3.0F;
    x[3] = 4.0F;
    w[0] = 1.0F;
    w[1] = 0.0F;
    w[2] = 0.0F;
    w[3] = 1.0F;
    b[0] = 0.5F;
    b[1] = -0.5F;

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, S_Y));
    EXPECT_FLOAT_EQ(1.5F, y[0]);
    EXPECT_FLOAT_EQ(1.5F, y[1]);
    EXPECT_FLOAT_EQ(3.5F, y[2]);
    EXPECT_FLOAT_EQ(3.5F, y[3]);

    auto* seed = static_cast<float*>(infr_graph_grad_data(&graph, S_Y));
    ASSERT_NE(nullptr, seed);
    seed[0] = 1.0F;
    seed[1] = 2.0F;
    seed[2] = 3.0F;
    seed[3] = 4.0F;
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));

    const auto* gb = static_cast<const float*>(infr_graph_grad_data(&graph, S_B));
    ASSERT_NE(nullptr, gb);
    EXPECT_FLOAT_EQ(4.0F, gb[0]);
    EXPECT_FLOAT_EQ(6.0F, gb[1]);
    ASSERT_EQ(INFR_OK, infr_graph_step(&graph, 0.1F));
    EXPECT_NEAR(0.1F, b[0], 1.0e-5F);
    EXPECT_NEAR(-1.1F, b[1], 1.0e-5F);

    EXPECT_EQ(kStateBytes, infr_state_used(&state));
    EXPECT_EQ(kActBytes, infr_activation_used(&activation));
}

TEST_F(BudgetFcBias, EvalLegsUseWorkspaceWithoutGradients) {
    alignas(8) uint8_t persist[kStateBytes] = {};
    alignas(8) uint8_t workspace_storage[kWorkspaceBytes] = {};
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, persist, sizeof persist));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage, sizeof workspace_storage));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, kSlots, S_COUNT, kNode, 1U, &workspace, nullptr, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));

    auto* x = static_cast<float*>(infr_graph_slot_data(&graph, S_X));
    x[0] = 1.0F;
    x[1] = 2.0F;
    x[2] = 3.0F;
    x[3] = 4.0F;
    auto* w = static_cast<float*>(infr_graph_slot_data(&graph, S_W));
    w[0] = 1.0F;
    w[1] = 0.0F;
    w[2] = 0.0F;
    w[3] = 1.0F;
    auto* b = static_cast<float*>(infr_graph_slot_data(&graph, S_B));
    b[0] = 0.5F;
    b[1] = -0.5F;

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, S_Y));
    EXPECT_FLOAT_EQ(1.5F, y[0]);
    EXPECT_FLOAT_EQ(1.5F, y[1]);
    EXPECT_FLOAT_EQ(3.5F, y[2]);
    EXPECT_FLOAT_EQ(3.5F, y[3]);

    EXPECT_EQ(kStateBytes, infr_state_used(&state));
    EXPECT_EQ(kWorkspaceBytes, infr_workspace_used(&workspace));
    EXPECT_EQ(nullptr, infr_graph_grad_data(&graph, S_Y));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_backward(&graph));
}
