// `conv2d` as an **int8** graph node. The quantised routine has existed since the quantisation
// work, and every path to it went through the C reader or a direct call -- the executor's `conv2d`
// branch called `infr_conv2d_f32` unconditionally, so an int8 convolution could not be part of a
// graph at all. That is not a missing kernel; it is a missing **node**, and it is the one an int8
// segmentation model cannot do without.
//
// `conv2d` 作为 **int8** 图节点。量化例程从量化那一轮起就存在，而通往它的每一条路都经过 C 读取器或
// 直接调用——执行器的 `conv2d` 分支无条件调用 `infr_conv2d_f32`，于是 int8 卷积根本不能是图的一部分。
// 这不是缺一个内核，是缺一个**节点**，而它正是 int8 分割模型缺不了的那个。
//
// The geometry is chosen so every number is an exact integer: a 1x1 map, a 1x1 filter, one channel,
// unit scales and zero points zero. Then the output byte is `input * filter + bias`, and the
// comparison can be equality -- which is the only kind of comparison that means anything for a
// quantised path, because a tolerance would hide a wrong requantisation multiplier.
//
// 几何选得让每个数都是精确整数：1x1 图、1x1 滤波器、单通道、单位 scale、零零点零。于是输出字节就是
// `input * filter + bias`，比较可以是相等——而对量化路径来说这是唯一有意义的比较，因为容差会把错误的
// 重量化乘数藏起来。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

infr_quant unit() {
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 1.0F;
    quant.zero_point = 0;
    return quant;
}

} // namespace

TEST(GraphConv2dI8Node, DispatchesTheInt8RoutineAndHoldsTheByteToTheArithmetic) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t map_dims[4] = {1U, 1U, 1U, 1U};
    const uint32_t filter_dims[4] = {1U, 1U, 1U, 1U};
    const uint32_t bias_dims[1] = {1U};

    infr_graph_slot slots[4] = {};
    slots[0].elem_count = 1U;
    slots[0].shape = shape_of(map_dims, 4U);
    slots[0].dtype = INFR_DTYPE_I8;
    slots[0].quant = unit();
    slots[1].elem_count = 1U;
    slots[1].shape = shape_of(filter_dims, 4U);
    slots[1].dtype = INFR_DTYPE_I8;
    slots[1].quant = unit();
    slots[2].elem_count = 1U;
    slots[2].shape = shape_of(bias_dims, 1U);
    /* int32 and **no scale**: a bias is an accumulator, not a quantised sample. That is what
     * `op_row.i32_operand` exempts, and without the cell `infr_graph_init` refuses the node for
     * having two dtypes -- which is how this capability stayed invisible.
     *
     * int32 且**没有 scale**：偏置是累加量，不是量化采样。这正是 `op_row.i32_operand` 豁免的东西，
     * 而没有这一格时 `infr_graph_init` 会因为"一个节点两种 dtype"拒掉这个节点——这个能力就是这样
     * 一直看不见的。 */
    slots[2].dtype = INFR_DTYPE_I32;
    slots[3].elem_count = 1U;
    slots[3].shape = shape_of(map_dims, 4U);
    slots[3].dtype = INFR_DTYPE_I8;
    slots[3].quant = unit();

    infr_conv2d_params params{};
    params.kernel_h = 1U;
    params.kernel_w = 1U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.in_channels = 1U;
    params.out_channels = 1U;
    params.groups = 1U;

    infr_graph_node node{};
    const uint32_t inputs[3] = {0U, 1U, 2U};
    const uint32_t outputs[1] = {3U};
    node.op = "conv2d";
    node.inputs = inputs;
    node.input_count = 3U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr));

    const int8_t map_value = 3;
    const int8_t filter_value = -5;
    const int32_t bias_value = 2;
    *static_cast<int8_t *>(infr_graph_slot_data(&graph, 0U)) = map_value;
    *static_cast<int8_t *>(infr_graph_slot_data(&graph, 1U)) = filter_value;
    *static_cast<int32_t *>(infr_graph_slot_data(&graph, 2U)) = bias_value;

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const int8_t expected = static_cast<int8_t>((map_value * filter_value) + bias_value);
    const auto *from_graph = static_cast<const int8_t *>(infr_graph_slot_data(&graph, 3U));
    EXPECT_EQ(expected, from_graph[0]) << "int8 byte out of the graph";
    EXPECT_NE(static_cast<int8_t>(0), expected) << "a zero expectation would pass on a zeroed slot";

    /* And the fp32 routine must not be what ran: the value above is -13, which the fp32 path would
     * have refused outright (an int8 tensor is not fp32) -- so a green test here is also the proof
     * that the dtype branch is real rather than a second call to the same routine.
     *
     * 而且跑的不是 fp32 例程：上面的值是 −13，fp32 那条路会直接拒绝 int8 张量——所以这里绿着本身
     * 就证明了 dtype 分支是真的，而不是又调了一次同一个例程。 */
    EXPECT_EQ(static_cast<int8_t>(-13), from_graph[0]);
}
