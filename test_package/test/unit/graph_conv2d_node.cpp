// `conv2d` as a graph node -- the largest composed operator, and the first with an **optional**
// operand: the bias may be absent, which is why `op_row` grew a minimum arity instead of forcing a
// zero-filled bias slot into every model that has none.
//
// `conv2d` 作为图节点——最大的组合算子，也是第一个带**可选**操作数的：偏置可以缺席，这就是 `op_row`
// 长出最小元数、而不是往每个没有偏置的模型里塞一个填零偏置槽的原因。
//
// What is proven here is the wiring, not the arithmetic: the node and the direct call run the same
// routine, so the comparison would pass even if the routine were wrong. The arithmetic is covered by
// the convolution's own parity tests; what these cases add is that the graph hands the routine the
// right tensors, the right optional-bias decision and a workspace it can actually use -- including
// the case where the bias is *present*, which is the branch an arity check gets wrong.
//
// 这里证明的是接线，不是算术：节点与直接调用跑同一个例程，所以即使例程算错，比较也会通过。算术由卷积
// 自己的 parity 测试覆盖；这几条补的是图层交给了例程**正确的张量与正确的"有没有偏置"判断**，以及一块它
// 真能用的工作区——包括偏置**存在**的那一支，而元数校验恰恰容易把它弄错。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

/* [1, 4, 4, 1] convolved with a 3x3 filter, stride 1, no padding -> [1, 2, 2, 1]. Small enough to
 * read in a failure message, large enough that a wrong row stride shows up.
 *
 * [1,4,4,1] 用 3x3 滤波器、步长 1、不补零 → [1,2,2,1]。小到失败信息能读懂，大到行跨距写错会暴露。 */
constexpr uint32_t kInCount = 16U;
constexpr uint32_t kFilterCount = 9U;
constexpr uint32_t kOutCount = 4U;

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

infr_conv2d_params base_params() {
    infr_conv2d_params params{};
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.in_channels = 1U;
    params.out_channels = 1U;
    params.groups = 1U;
    return params;
}

/* Builds the graph node and runs it, returning the output slot's bytes. `with_bias` decides whether
 * a third operand is supplied -- the whole point of the minimum-arity rule.
 *
 * 搭出图节点并跑一次，返回输出槽的字节。`with_bias` 决定是否提供第三个操作数——这正是最小元数规则
 * 的全部意义。 */
std::vector<float> run_node(const infr_graph_slot *slots, const infr_conv2d_params &params, bool with_bias) {
    const uint32_t inputs[3] = {0U, 1U, 2U};
    infr_graph_node node{};
    const uint32_t outputs[1] = {3U};
    node.op = "conv2d";
    node.inputs = inputs;
    node.input_count = with_bias ? 3U : 2U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr));

    for (uint32_t i = 0U; i < kInCount; ++i) {
        static_cast<float *>(infr_graph_slot_data(&graph, 0U))[i] = static_cast<float>(i) - 8.0F;
    }
    for (uint32_t i = 0U; i < kFilterCount; ++i) {
        static_cast<float *>(infr_graph_slot_data(&graph, 1U))[i] = static_cast<float>(i % 3U) + 1.0F;
    }
    static_cast<float *>(infr_graph_slot_data(&graph, 2U))[0] = with_bias ? 2.5F : 0.0F;
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto *y = static_cast<const float *>(infr_graph_slot_data(&graph, 3U));
    return std::vector<float>(y, y + kOutCount);
}

std::vector<float> run_direct(const infr_graph_slot *slots, const infr_conv2d_params &params, bool with_bias) {
    std::vector<float> input(kInCount, 0.0F);
    std::vector<float> filter(kFilterCount, 0.0F);
    for (uint32_t i = 0U; i < kInCount; ++i) {
        input[i] = static_cast<float>(i) - 8.0F;
    }
    for (uint32_t i = 0U; i < kFilterCount; ++i) {
        filter[i] = static_cast<float>(i % 3U) + 1.0F;
    }
    const float bias_value = 2.5F;

    infr_tensor in{};
    infr_tensor weights{};
    infr_tensor out{};
    std::vector<float> result(kOutCount, 0.0F);
    EXPECT_EQ(INFR_OK, infr_tensor_init(&in, input.data(), INFR_DTYPE_F32, &slots[0].shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&weights, filter.data(), INFR_DTYPE_F32, &slots[1].shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&out, result.data(), INFR_DTYPE_F32, &slots[3].shape));

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    EXPECT_EQ(INFR_OK,
              infr_conv2d_f32(&in, &weights, with_bias ? &bias_value : nullptr, &params, &out, &workspace));
    return result;
}

void make_slots(infr_shape *in_shape, infr_shape *filter_shape, infr_shape *out_shape) {
    const uint32_t in_dims[4] = {1U, 4U, 4U, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U}; /* [out_c, kh, kw, in_c] */
    const uint32_t out_dims[4] = {1U, 2U, 2U, 1U};
    *in_shape = shape_of(in_dims, 4U);
    *filter_shape = shape_of(filter_dims, 4U);
    *out_shape = shape_of(out_dims, 4U);
}

} // namespace

TEST(GraphConv2dNode, WithoutBiasMatchesADirectCall) {
    infr_graph_slot slots[4] = {};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    make_slots(&in_shape, &filter_shape, &out_shape);
    slots[0].elem_count = kInCount;
    slots[0].shape = in_shape;
    slots[1].elem_count = kFilterCount;
    slots[1].shape = filter_shape;
    slots[2].elem_count = 1U;
    slots[3].elem_count = kOutCount;
    slots[3].shape = out_shape;

    const infr_conv2d_params params = base_params();
    EXPECT_EQ(run_direct(slots, params, false), run_node(slots, params, false));
}

TEST(GraphConv2dNode, WithBiasIsTheBranchAnArityCheckGetsWrong) {
    infr_graph_slot slots[4] = {};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    make_slots(&in_shape, &filter_shape, &out_shape);
    slots[0].elem_count = kInCount;
    slots[0].shape = in_shape;
    slots[1].elem_count = kFilterCount;
    slots[1].shape = filter_shape;
    /* The bias is a one-element slot: `infr_conv2d_f32` reads `out_channels` floats from it, and
     * this filter has one output channel.
     *
     * 偏置是一个单元素槽：`infr_conv2d_f32` 从它读 `out_channels` 个 float，而这个滤波器只有一个
     * 输出通道。 */
    const uint32_t bias_dims[1] = {1U};
    slots[2].elem_count = 1U;
    slots[2].shape = shape_of(bias_dims, 1U);
    slots[3].elem_count = kOutCount;
    slots[3].shape = out_shape;
    const infr_conv2d_params params = base_params();
    const std::vector<float> from_node = run_node(slots, params, true);
    EXPECT_EQ(run_direct(slots, params, true), from_node);
    /* And the bias actually moved the result: a node that silently dropped its third operand would
     * match the *unbiased* direct call, so the difference is asserted rather than assumed.
     *
     * 而且偏置确实改变了结果：静默丢掉第三个操作数的节点会与**无偏置**的直接调用相符，所以这个差别是
     * 断言出来的、不是假定的。 */
    EXPECT_NE(run_node(slots, params, false), from_node);
}

TEST(GraphConv2dNode, DepthwiseSharesTheDispatchAndIsStillWhatTheParamsSay) {
    /* `dwconv2d` is the same routine with `groups = in_channels`, and the node has to arrive at the
     * same numbers through the **same** branch -- asserted rather than assumed, because the tempting
     * shortcut is a second branch that forgets to leave `groups` alone.
     *
     * `dwconv2d` 就是同一个例程、`groups = in_channels`，节点必须经由**同一个**分支得到同样的数——
     * 这是断言出来的，因为诱人的捷径是另写一个分支、并忘了不动 `groups`。 */
    infr_graph_slot slots[4] = {};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};

    const uint32_t in_dims[4] = {1U, 4U, 4U, 2U};     /* two channels */
    const uint32_t filter_dims[4] = {2U, 3U, 3U, 1U};  /* one filter slice per channel */
    const uint32_t out_dims[4] = {1U, 2U, 2U, 2U};
    in_shape = shape_of(in_dims, 4U);
    filter_shape = shape_of(filter_dims, 4U);
    out_shape = shape_of(out_dims, 4U);

    slots[0].elem_count = 32U;
    slots[0].shape = in_shape;
    slots[1].elem_count = 18U;
    slots[1].shape = filter_shape;
    const uint32_t bias_dims[1] = {2U};
    slots[2].elem_count = 2U;
    slots[2].shape = shape_of(bias_dims, 1U);
    slots[3].elem_count = 8U;
    slots[3].shape = out_shape;

    infr_conv2d_params params = base_params();
    params.in_channels = 2U;
    params.out_channels = 2U;
    params.groups = 2U; /* depthwise */

    const uint32_t inputs[3] = {0U, 1U, 2U};
    infr_graph_node node{};
    const uint32_t outputs[1] = {3U};
    node.op = "dwconv2d";
    node.inputs = inputs;
    node.input_count = 3U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr));
    for (uint32_t i = 0U; i < 32U; ++i) {
        static_cast<float *>(infr_graph_slot_data(&graph, 0U))[i] = static_cast<float>(i) - 16.0F;
    }
    for (uint32_t i = 0U; i < 18U; ++i) {
        static_cast<float *>(infr_graph_slot_data(&graph, 1U))[i] = static_cast<float>(i % 5U) - 2.0F;
    }
    static_cast<float *>(infr_graph_slot_data(&graph, 2U))[0] = 1.5F;
    static_cast<float *>(infr_graph_slot_data(&graph, 2U))[1] = -1.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto *y = static_cast<const float *>(infr_graph_slot_data(&graph, 3U));

    /* The direct call, on the same inputs, through the same routine. */
    std::vector<float> input(32U, 0.0F);
    std::vector<float> filter(18U, 0.0F);
    for (uint32_t i = 0U; i < 32U; ++i) {
        input[i] = static_cast<float>(i) - 16.0F;
    }
    for (uint32_t i = 0U; i < 18U; ++i) {
        filter[i] = static_cast<float>(i % 5U) - 2.0F;
    }
    const float bias[2] = {1.5F, -1.0F};
    std::vector<float> expected(8U, 0.0F);
    infr_tensor in{};
    infr_tensor weights{};
    infr_tensor out{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in, input.data(), INFR_DTYPE_F32, &slots[0].shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&weights, filter.data(), INFR_DTYPE_F32, &slots[1].shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out, expected.data(), INFR_DTYPE_F32, &slots[3].shape));
    std::vector<uint8_t> direct_storage(4096U, 0U);
    infr_workspace direct_workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_workspace, direct_storage.data(), direct_storage.size()));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&in, &weights, bias, &params, &out, &direct_workspace));
    EXPECT_EQ(0, std::memcmp(y, expected.data(), 8U * sizeof(float)));
}

TEST(GraphConv2dNode, AnOutputShapeThatTheParamsDoNotProduceIsRefused) {
    infr_graph_slot slots[4] = {};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    make_slots(&in_shape, &filter_shape, &out_shape);
    slots[0].elem_count = kInCount;
    slots[0].shape = in_shape;
    slots[1].elem_count = kFilterCount;
    slots[1].shape = filter_shape;
    slots[2].elem_count = 1U;
    slots[3].elem_count = kInCount; /* not what the convolution produces */
    slots[3].shape = in_shape;

    const infr_conv2d_params params = base_params();
    const uint32_t inputs[2] = {0U, 1U};
    infr_graph_node node{};
    const uint32_t outputs[1] = {3U};
    node.op = "conv2d";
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
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr));
}
