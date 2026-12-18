// H-07 C11 budget evidence: a small two-layer ReLU MLP (3 -> 4 -> 2), measured in both train and eval modes.
//
// H-07 C11 预算证据：一个小型两层 ReLU MLP（3 -> 4 -> 2），训练与推理两种模式都给出精确腿尺寸。
//
// The two existing budget models are a 4 -> 6 -> 6 -> 2 MLP with a squared loss and a
// single-fc freeze fixture. This third model is a smaller board-facing MLP: 20 parameters,
// no parameter bias, and a ReLU between two fc layers. The legs are asserted against the
// bytes the allocator actually uses, so the table cannot drift from the graph implementation.
//
// 现有两个预算模型是带平方损失的 4 -> 6 -> 6 -> 2 MLP 和单层 fc 冻结夹具。第三个模型是更小的
// 板级 MLP：20 个参数、无参数偏置、两层 fc 之间一个 ReLU。腿尺寸直接与分配器实际使用的字节
// 断言，预算表因此不能与图实现漂移。
#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>

namespace {

enum SlotId : uint32_t {
    S_X = 0,
    S_W1 = 1,
    S_Z1 = 2,
    S_A1 = 3,
    S_W2 = 4,
    S_Y = 5,
    S_COUNT = 6,
};

/* 3 -> 4 -> 2: 12 + 8 = 20 parameters, 3 + 4 + 4 + 2 = 13 non-parameter values.
 *
 * 3 -> 4 -> 2：12 + 8 = 20 个参数，3 + 4 + 4 + 2 = 13 个非参数值。 */
const infr_graph_slot kSlots[S_COUNT] = {
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0},
    {.elem_count = 12, .rows = 4, .cols = 3, .is_parameter = 1},
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},
    {.elem_count = 8, .rows = 2, .cols = 4, .is_parameter = 1},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
};

const uint32_t kFc1In[2] = {S_X, S_W1};
const uint32_t kReluIn[1] = {S_Z1};
const uint32_t kFc2In[2] = {S_A1, S_W2};
const uint32_t kZ1Out[1] = {S_Z1};
const uint32_t kA1Out[1] = {S_A1};
const uint32_t kYOut[1] = {S_Y};
const infr_graph_node kNodes[3] = {
    {.op = "fc", .inputs = kFc1In, .input_count = 2, .outputs = kZ1Out, .output_count = 1},
    {.op = "relu", .inputs = kReluIn, .input_count = 1, .outputs = kA1Out, .output_count = 1},
    {.op = "fc", .inputs = kFc2In, .input_count = 2, .outputs = kYOut, .output_count = 1},
};

/* State: 20 parameters (80 B). Retain: 13 forward values (52 B) + 33 gradients (132 B) + one
 * 12-float scratch (48 B) = 232 B. Eval workspace: the 13 forward values (52 B).
 *
 * 持久腿：20 个参数（80 B）。保留腿：13 个前向值（52 B）+ 33 个梯度（132 B）+ 一块 12
 * float 临时区（48 B）= 232 B。推理工作区：13 个前向值（52 B）。 */
constexpr size_t kStateBytes = 20U * sizeof(float);
constexpr size_t kActBytes = (13U + 33U + 12U) * sizeof(float);
constexpr size_t kWorkspaceBytes = 13U * sizeof(float);

class BudgetMlp2 : public ::testing::Test {
  protected:
    void SetUp() override { ASSERT_EQ(INFR_OK, infr_kernel_init()); }
};

} // namespace

TEST_F(BudgetMlp2, TrainLegsAreExactAndForwardBackwardRun) {
    alignas(8) uint8_t state_storage[kStateBytes] = {};
    alignas(8) uint8_t act_storage[kActBytes] = {};
    infr_state_region state{};
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage, sizeof state_storage));
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, act_storage, sizeof act_storage));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_STEP, kSlots, S_COUNT, kNodes, 3, nullptr, &activation, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));

    auto* x = static_cast<float*>(infr_graph_slot_data(&graph, S_X));
    x[0] = 0.5F;
    x[1] = -1.0F;
    x[2] = 0.25F;
    auto* w1 = static_cast<float*>(infr_graph_slot_data(&graph, S_W1));
    auto* w2 = static_cast<float*>(infr_graph_slot_data(&graph, S_W2));
    for (uint32_t i = 0U; i < 12U; ++i) {
        w1[i] = 0.125F * static_cast<float>((i % 5U) + 1U) * ((i % 2U) == 0U ? 1.0F : -1.0F);
    }
    for (uint32_t i = 0U; i < 8U; ++i) {
        w2[i] = 0.0625F * static_cast<float>((i % 4U) + 1U) * ((i % 2U) == 0U ? 1.0F : -1.0F);
    }

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    float* seed = static_cast<float*>(infr_graph_grad_data(&graph, S_Y));
    ASSERT_NE(nullptr, seed);
    seed[0] = 0.5F;
    seed[1] = -0.25F;
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
    ASSERT_EQ(INFR_OK, infr_graph_step(&graph, 0.1F));

    EXPECT_EQ(kStateBytes, infr_state_used(&state));
    EXPECT_EQ(kActBytes, infr_activation_used(&activation));
}

TEST_F(BudgetMlp2, EvalLegsUseWorkspaceWithoutGradients) {
    alignas(8) uint8_t persist[kStateBytes] = {};
    alignas(8) uint8_t workspace_storage[kWorkspaceBytes] = {};
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, persist, sizeof persist));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage, sizeof workspace_storage));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, kSlots, S_COUNT, kNodes, 3, &workspace, nullptr, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));

    auto* x = static_cast<float*>(infr_graph_slot_data(&graph, S_X));
    x[0] = 0.5F;
    x[1] = -1.0F;
    x[2] = 0.25F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    EXPECT_EQ(kStateBytes, infr_state_used(&state));
    EXPECT_EQ(kWorkspaceBytes, infr_workspace_used(&workspace));
    EXPECT_EQ(nullptr, infr_graph_grad_data(&graph, S_Y));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_backward(&graph));
}
