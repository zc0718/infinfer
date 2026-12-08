// `pad` as a graph node -- the second composed operator a node can name, and the cheap case: it
// needs a tensor view and nothing else, where `slice` needed a workspace story.
//
// `pad` 作为图节点——第二个可以被节点点名的组合算子，也是便宜的那个：它只要一个张量视图，而 `slice`
// 需要一整套工作区说法。
//
// The claim is the same one `slice` makes, and it is worth repeating because it is the one that
// actually matters: a node is a way to reach the routine, not a second implementation of it. The
// bytes have to match a direct `infr_pad_f32` call exactly, including the fill value on the border.
//
// 主张与 `slice` 相同，而值得再说一遍，因为那才是真正要紧的那条：节点是到达例程的一条路，不是它的
// 第二份实现。字节必须与直接调 `infr_pad_f32` 完全相同，**包括边界上的填充值**。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kInCount = 24U;  /* [1, 2, 3, 4] */
constexpr uint32_t kOutCount = 60U; /* [1, 2, 6, 5]: axis 2 +1/+2, axis 3 +0/+1 */

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

std::vector<float> counting(uint32_t count) {
    std::vector<float> values(count, 0.0F);
    for (uint32_t i = 0U; i < count; ++i) {
        values[i] = static_cast<float>(i);
    }
    return values;
}

/* A fill value that cannot be mistaken for data: every element of the input is `>= 0`, so a pad
 * that forgot to write the border would leave zeros, and one that wrote the wrong constant is
 * visible in the same comparison.
 *
 * 一个不可能与数据混淆的填充值：输入每个元素都 `>= 0`，所以忘记写边界的实现会留下零，写错常量的实现
 * 也在同一次比较里现形。 */
constexpr float kFill = -7.5F;

} // namespace

TEST(GraphPadNode, MatchesADirectCallIncludingTheBorder) {
    const uint32_t in_dims[4] = {1U, 2U, 3U, 4U};
    const uint32_t out_dims[4] = {1U, 2U, 6U, 5U};

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kInCount;
    slots[1].elem_count = kOutCount;
    slots[0].shape = shape_of(in_dims, 4U);
    slots[1].shape = shape_of(out_dims, 4U);

    infr_pad_params params{};
    params.rank = 4U;
    params.before[2] = 1U;
    params.after[2] = 2U;
    params.after[3] = 1U;
    params.value = kFill;

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "pad";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    const std::vector<float> input = counting(kInCount);
    std::vector<uint8_t> storage((kInCount + kOutCount) * sizeof(float), 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), input.data(), input.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    std::vector<float> expected(kOutCount, 0.0F);
    infr_tensor in{};
    infr_tensor out{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in, const_cast<float *>(input.data()), INFR_DTYPE_F32, &slots[0].shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out, expected.data(), INFR_DTYPE_F32, &slots[1].shape));
    ASSERT_EQ(INFR_OK, infr_pad_f32(&in, &params, &out));

    const auto *from_graph = static_cast<const float *>(infr_graph_slot_data(&graph, 1U));
    EXPECT_EQ(0, std::memcmp(from_graph, expected.data(), kOutCount * sizeof(float)))
        << "the node's values differ from the direct call's";
    /* And the border really is the fill value, asserted separately so a comparison that agrees
     * because both sides forgot the border cannot pass.
     *
     * 而且边界真的是填充值——单独断言，于是"两边都忘了写边界"的一致无法通过。 */
    EXPECT_FLOAT_EQ(kFill, from_graph[0]);
    EXPECT_FLOAT_EQ(kFill, from_graph[kOutCount - 1U]);
}

TEST(GraphPadNode, AnOutputShapeThatTheParamsDoNotProduceIsRefusedBeforeAllocation) {
    const uint32_t in_dims[4] = {1U, 2U, 3U, 4U};
    const uint32_t out_dims[4] = {1U, 2U, 3U, 4U}; /* not what the pad produces */

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kInCount;
    slots[1].elem_count = kInCount;
    slots[0].shape = shape_of(in_dims, 4U);
    slots[1].shape = shape_of(out_dims, 4U);

    infr_pad_params params{};
    params.rank = 4U;
    params.before[2] = 1U;
    params.value = kFill;

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "pad";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(128U * sizeof(float), 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}

TEST(GraphPadNode, APadWithoutParametersIsRefused) {
    const uint32_t dims[2] = {3U, 4U};

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = 12U;
    slots[1].elem_count = 12U;
    slots[0].shape = shape_of(dims, 2U);
    slots[1].shape = shape_of(dims, 2U);

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "pad";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = nullptr;

    std::vector<uint8_t> storage(128U * sizeof(float), 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}
