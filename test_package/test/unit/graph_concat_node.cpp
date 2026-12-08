// `concat` as a graph node -- the first with **variadic** inputs. Nothing about the node model had to
// change (a node has always carried an input array); what this file pins is the agreement between
// two counts that can disagree: the node's operand count and `infr_concat_params.input_count`.
//
// `concat` 作为图节点——第一个带**变长**输入的。节点模型本身一点没改（节点一直带着一个输入数组）；
// 本文件钉住的是两个**可能不一致**的计数之间的关系：节点的操作数个数与 `infr_concat_params.input_count`。
//
// That agreement is the whole risk here. The routine walks `params->input_count` tensors, so a node
// whose array is shorter than the parameters claim makes it read past the end of the graph's own
// array -- not a shape error that surfaces later, an out-of-bounds read now. So the refusal is
// asserted rather than assumed.
//
// 这处一致性就是这里的全部风险。例程按 `params->input_count` 遍历张量，于是数组比参数声称的更短的节点
// 会让它读过图自己的数组末尾——不是稍后才现身的形状错误，是当场就越界读。所以"拒绝"是断言出来的，
// 不是假定的。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kPart = 6U;   /* each input is [2, 3] */
constexpr uint32_t kTotal = 12U; /* joined along axis 1 -> [2, 6] */

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

void fill_slots(infr_graph_slot *slots) {
    const uint32_t part_dims[2] = {2U, 3U};
    const uint32_t out_dims[2] = {2U, 6U};
    slots[0].elem_count = kPart;
    slots[1].elem_count = kPart;
    slots[2].elem_count = kTotal;
    slots[0].shape = shape_of(part_dims, 2U);
    slots[1].shape = shape_of(part_dims, 2U);
    slots[2].shape = shape_of(out_dims, 2U);
}

} // namespace

TEST(GraphConcatNode, TwoInputsMatchADirectCall) {
    infr_graph_slot slots[3] = {};
    fill_slots(slots);

    infr_concat_params params{};
    params.axis = 1U;
    params.input_count = 2U;

    infr_graph_node node{};
    const uint32_t inputs[2] = {0U, 1U};
    const uint32_t outputs[1] = {2U};
    node.op = "concat";
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    /* The two inputs are disjoint sequences, so a concat that wrote one of them twice, or in the
     * wrong order, cannot match.
     *
     * 两个输入是互不相交的序列，于是"把其中一个写两遍"或"顺序写反"的拼接都无法相符。 */
    const std::vector<float> left = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F};
    const std::vector<float> right = {-1.0F, -2.0F, -3.0F, -4.0F, -5.0F, -6.0F};

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), left.data(), left.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), right.data(), right.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    std::vector<float> expected(kTotal, 0.0F);
    infr_tensor in_left{};
    infr_tensor in_right{};
    infr_tensor out{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_left, const_cast<float *>(left.data()), INFR_DTYPE_F32, &slots[0].shape));
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&in_right, const_cast<float *>(right.data()), INFR_DTYPE_F32, &slots[1].shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out, expected.data(), INFR_DTYPE_F32, &slots[2].shape));
    const infr_tensor *views[2] = {&in_left, &in_right};
    std::vector<uint8_t> direct_storage(4096U, 0U);
    infr_workspace direct_workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_workspace, direct_storage.data(), direct_storage.size()));
    ASSERT_EQ(INFR_OK, infr_concat_f32(views, &params, &out, &direct_workspace));

    /* The helper's own answer has to be self-consistent, and this is the assertion that found the
     * defect it now pins: `elem_count` is **derived** from the dims, and the version that copied the
     * input's shape and then overwrote `dims[axis]` left the input's count in place -- `[2,6]` with
     * `elem_count == 6`. Nothing compared it until a graph validated an output slot against it.
     *
     * 这个辅助函数自己的答案必须自相一致，而这条断言正是钉住它所发现的那个缺陷的：`elem_count` 是由
     * dims **推导**出来的，而"拷输入形状、再改写 `dims[axis]`"的那版把输入的元素数留在了原地——
     * `[2,6]` 而 `elem_count == 6`。在图层拿它校验输出槽之前，没有任何东西比较过它。 */
    infr_shape reported{};
    ASSERT_EQ(INFR_OK, infr_concat_output_shape(views, &params, &reported));
    EXPECT_EQ(kTotal, reported.elem_count) << "elem_count has to follow the joined dims";
    EXPECT_EQ(6U, reported.dims[1]);

    const auto *from_graph = static_cast<const float *>(infr_graph_slot_data(&graph, 2U));
    EXPECT_EQ(0, std::memcmp(from_graph, expected.data(), kTotal * sizeof(float)));
    /* And the order is the node's operand order: row 0 is `left`'s first row then `right`'s. */
    EXPECT_FLOAT_EQ(0.0F, from_graph[0]);
    EXPECT_FLOAT_EQ(-1.0F, from_graph[3]);
}

TEST(GraphConcatNode, AnOperandCountThatDisagreesWithTheParamsIsRefused) {
    /* The out-of-bounds read this test exists to prevent: the node says two operands, the
     * parameters say three.
     *
     * 这条测试要挡住的正是那次越界读：节点说两个操作数，参数说三个。 */
    infr_graph_slot slots[3] = {};
    fill_slots(slots);

    infr_concat_params params{};
    params.axis = 1U;
    params.input_count = 3U; /* the graph will build an array of two */

    infr_graph_node node{};
    const uint32_t inputs[2] = {0U, 1U};
    const uint32_t outputs[1] = {2U};
    node.op = "concat";
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr, nullptr));
}

TEST(GraphConcatNode, AnOutputShapeThatTheInputsDoNotProduceIsRefused) {
    infr_graph_slot slots[3] = {};
    fill_slots(slots);
    const uint32_t wrong_dims[2] = {2U, 5U}; /* the join along axis 1 gives 6 */
    slots[2].elem_count = 10U;
    slots[2].shape = shape_of(wrong_dims, 2U);

    infr_concat_params params{};
    params.axis = 1U;
    params.input_count = 2U;

    infr_graph_node node{};
    const uint32_t inputs[2] = {0U, 1U};
    const uint32_t outputs[1] = {2U};
    node.op = "concat";
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr, nullptr));
}
