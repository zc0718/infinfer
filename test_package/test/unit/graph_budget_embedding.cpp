// H-07 C11 budget evidence: an embedding lookup (4 x 3 table, two tokens)
// measured in both train and eval modes.
//
// H-07 C11 预算证据：一个嵌入查表（4 x 3 表、两个
// token），训练与推理两种模式都给出精确腿尺寸。
//
// The existing fc-based budget rows do not cover a gather node or an int32
// index slot. This fourth model is an embedding node whose 12-float table is
// the only parameter: the forward output is two rows of three floats, the index
// slot is int32, and the training pass scatters the output gradient back into
// the table. The leg sizes are asserted against the allocator's actual usage.
//
// 现有基于 fc 的预算行没有覆盖 gather 节点或 int32 下标槽。第四个模型是一个
// embedding 节点， 其 12 个 float 的表是唯一参数：前向输出是两行三列
// float，下标槽是 int32，训练趟把输出梯度 scatter
// 回表。腿尺寸直接与分配器实际用量断言。
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include <infinfer/infinfer.h>

namespace {

enum SlotId : uint32_t {
    S_TABLE = 0,
    S_INDEX = 1,
    S_OUT = 2,
    S_COUNT = 3,
};

/* Table [4,3] = 12 parameters (48 B), indices [2] int32 (8 B), output [2,3] = 6
 * f32 (24 B).
 *
 * 表 [4,3] = 12 个参数（48 B），下标 [2] int32（8 B），输出 [2,3] = 6 个
 * f32（24 B）。 */
constexpr uint32_t kVocabulary = 4U;
constexpr uint32_t kDim = 3U;
constexpr uint32_t kTokens = 2U;
constexpr size_t kStateBytes = kVocabulary * kDim * sizeof(float);
constexpr size_t kForwardBytes = (kTokens * sizeof(int32_t)) + (kTokens * kDim * sizeof(float));
constexpr size_t kGradientBytes =
    (kTokens * sizeof(int32_t)) + (kTokens * kDim * sizeof(float)) + (kVocabulary * kDim * sizeof(float));
constexpr size_t kScratchBytes = kVocabulary * kDim * sizeof(float);
constexpr size_t kActBytes = kForwardBytes + kGradientBytes + kScratchBytes;
constexpr size_t kWorkspaceBytes = kForwardBytes;

const uint32_t kEmbeddingIn[2] = {S_TABLE, S_INDEX};
const uint32_t kEmbeddingOut[1] = {S_OUT};

void make_slots(infr_graph_slot* slots, infr_embedding_params* params) {
    slots[S_TABLE].elem_count = kVocabulary * kDim;
    slots[S_TABLE].rows = kVocabulary;
    slots[S_TABLE].cols = kDim;
    slots[S_TABLE].is_parameter = 1U;
    slots[S_TABLE].dtype = INFR_DTYPE_F32;

    slots[S_INDEX].elem_count = kTokens;
    slots[S_INDEX].dtype = INFR_DTYPE_I32;

    slots[S_OUT].elem_count = kTokens * kDim;
    slots[S_OUT].rows = kTokens;
    slots[S_OUT].cols = kDim;
    slots[S_OUT].dtype = INFR_DTYPE_F32;

    params->tokens = kTokens;
}

class BudgetEmbedding : public ::testing::Test {
  protected:
    void SetUp() override { ASSERT_EQ(INFR_OK, infr_kernel_init()); }
};

} // namespace

TEST_F(BudgetEmbedding, TrainLegsAreExactAndForwardBackwardRun) {
    infr_graph_slot slots[S_COUNT] = {};
    infr_embedding_params params{};
    make_slots(slots, &params);
    const infr_graph_node nodes[1] = {
        {.op = "embedding",
         .inputs = kEmbeddingIn,
         .input_count = 2U,
         .outputs = kEmbeddingOut,
         .output_count = 1U,
         .params = &params},
    };

    alignas(8) uint8_t state_storage[kStateBytes] = {};
    alignas(8) uint8_t act_storage[kActBytes] = {};
    infr_state_region state{};
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage, sizeof state_storage));
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, act_storage, sizeof act_storage));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_STEP, slots, S_COUNT, nodes, 1U, nullptr, &activation, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));

    auto* table = static_cast<float*>(infr_graph_slot_data(&graph, S_TABLE));
    auto* indices = static_cast<int32_t*>(infr_graph_slot_data(&graph, S_INDEX));
    for (uint32_t i = 0U; i < kVocabulary * kDim; ++i) {
        table[i] = 0.25F * static_cast<float>(i + 1U);
    }
    indices[0] = 0;
    indices[1] = 2;

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* out = static_cast<const float*>(infr_graph_slot_data(&graph, S_OUT));
    for (uint32_t k = 0U; k < kDim; ++k) {
        EXPECT_FLOAT_EQ(table[k], out[k]);
        EXPECT_FLOAT_EQ(table[(2U * kDim) + k], out[kDim + k]);
    }

    auto* seed = static_cast<float*>(infr_graph_grad_data(&graph, S_OUT));
    ASSERT_NE(nullptr, seed);
    for (uint32_t i = 0U; i < kTokens * kDim; ++i) {
        seed[i] = 0.5F * static_cast<float>(i + 1U);
    }
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
    ASSERT_EQ(INFR_OK, infr_graph_step(&graph, 0.1F));

    EXPECT_EQ(kStateBytes, infr_state_used(&state));
    EXPECT_EQ(kActBytes, infr_activation_used(&activation));
}

TEST_F(BudgetEmbedding, EvalLegsUseWorkspaceWithoutGradients) {
    infr_graph_slot slots[S_COUNT] = {};
    infr_embedding_params params{};
    make_slots(slots, &params);
    const infr_graph_node nodes[1] = {
        {.op = "embedding",
         .inputs = kEmbeddingIn,
         .input_count = 2U,
         .outputs = kEmbeddingOut,
         .output_count = 1U,
         .params = &params},
    };

    alignas(8) uint8_t persist[kStateBytes] = {};
    alignas(8) uint8_t workspace_storage[kWorkspaceBytes] = {};
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, persist, sizeof persist));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage, sizeof workspace_storage));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, S_COUNT, nodes, 1U, &workspace, nullptr, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));

    auto* table = static_cast<float*>(infr_graph_slot_data(&graph, S_TABLE));
    auto* indices = static_cast<int32_t*>(infr_graph_slot_data(&graph, S_INDEX));
    for (uint32_t i = 0U; i < kVocabulary * kDim; ++i) {
        table[i] = 0.125F * static_cast<float>(i + 1U);
    }
    indices[0] = 1;
    indices[1] = 3;

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    EXPECT_EQ(kStateBytes, infr_state_used(&state));
    EXPECT_EQ(kWorkspaceBytes, infr_workspace_used(&workspace));
    EXPECT_EQ(nullptr, infr_graph_grad_data(&graph, S_OUT));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_backward(&graph));
}
