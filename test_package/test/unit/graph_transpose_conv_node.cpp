// `transpose_conv` as a graph node. The operator had been implemented for a while -- fp32 and int8,
// with the TFLite importer emitting it -- while the **matrix had no row for it at all**, so the
// census counted its models as blocked on something the library does. This file is about the node;
// the row is what makes the capability visible.
//
// `transpose_conv` 作为图节点。这个算子此前已经实现了一段时间——fp32 与 int8 都有，TFLite 导入器也在
// 发出它——而**矩阵里根本没有它的一行**，于是普查把它那些模型记成"被一个库已经实现了的东西挡住"。
// 本文件关心的是节点；让它被看见的是那一行。
//
// As with the other composed nodes, the comparison proves the wiring rather than the arithmetic: the
// node and the direct call run the same routine.
//
// 与其它组合节点一样，这个比较证明的是接线而不是算术：节点与直接调用跑同一个例程。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

/* [1,2,2,1] spread by a 3x3 filter with stride 2. The output extent is **not** hand-computed here:
 * `(2-1)*2+3` is 5, not 4, and the first version of this file declared 4x4 and spent a build finding
 * out. The fixture asks the library's own helper instead, so it cannot disagree with the formula.
 *
 * [1,2,2,1] 用 3x3 滤波器、步长 2 铺开。输出尺寸**不在这里手算**：`(2-1)*2+3` 是 5 而不是 4，本文件的
 * 第一版声明成 4x4，代价是一次构建。夹具直接问库自己的辅助函数，于是它不可能与公式不一致。 */
constexpr uint32_t kInCount = 4U;
constexpr uint32_t kFilterCount = 9U;

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

infr_conv_transpose_params base_params() {
    infr_conv_transpose_params params{};
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 2U;
    params.stride_w = 2U;
    params.in_channels = 1U;
    params.out_channels = 1U;
    return params;
}

/* Fills the four slots; the output slot's shape comes from `infr_conv_transpose_output_shape`.
 *
 * Slot 2 gets a one-element extent **even when the bias is not an operand**: the graph allocates
 * every slot in the table, and the arena refuses a zero-byte request, so an unused slot still has to
 * have an extent. That is the same rule `infr_shape_init` states for a zero-length axis -- an empty
 * tensor is a graph bug -- and the first version of this file left the slot at zero and was refused
 * by the allocator rather than by the check it was aiming at.
 *
 * 填四个槽；输出槽的形状来自 `infr_conv_transpose_output_shape`。
 *
 * 即使偏置不是操作数，槽 2 也拿到一个单元素的尺寸：图会为表里**每个槽**分配，而 arena 拒绝零字节
 * 请求，所以没被用到的槽同样必须有尺寸。这与 `infr_shape_init` 对零长度轴写下的规则相同——空张量是
 * 图构造错误——本文件的第一版把这个槽留成零，于是被分配器拒绝，而没能走到它想验证的那条检查。 */
void fill_slots(infr_graph_slot *slots, bool with_bias) {
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t bias_dims[1] = {1U};
    slots[0].elem_count = kInCount;
    slots[0].shape = shape_of(in_dims, 4U);
    slots[1].elem_count = kFilterCount;
    slots[1].shape = shape_of(filter_dims, 4U);
    slots[2].elem_count = 1U;
    slots[2].shape = shape_of(bias_dims, 1U);
    (void)with_bias;
    const infr_conv_transpose_params params = base_params();
    infr_shape out_shape{};
    EXPECT_EQ(INFR_OK, infr_conv_transpose_output_shape(&params, &slots[0].shape, &out_shape));
    slots[3].shape = out_shape;
    slots[3].elem_count = out_shape.elem_count;
}

} // namespace

TEST(GraphTransposeConvNode, MatchesADirectCallWithAndWithoutBias) {
    for (const bool with_bias : {false, true}) {
        infr_graph_slot slots[4] = {};
        fill_slots(slots, with_bias);

        const infr_conv_transpose_params params = base_params();
        infr_graph_node node{};
        const uint32_t inputs[3] = {0U, 1U, 2U};
        const uint32_t outputs[1] = {3U};
        node.op = "transpose_conv";
        node.inputs = inputs;
        node.input_count = with_bias ? 3U : 2U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;

        std::vector<uint8_t> storage(4096U, 0U);
        infr_workspace workspace{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
        infr_graph graph{};
        ASSERT_EQ(INFR_OK,
                  infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr));

        std::vector<float> input = {0.5F, -1.0F, 2.0F, 0.25F};
        std::vector<float> filter(kFilterCount, 0.0F);
        for (uint32_t i = 0U; i < kFilterCount; ++i) {
            filter[i] = static_cast<float>(i) * 0.5F - 1.0F;
        }
        const float bias_value = 1.25F;
        std::memcpy(infr_graph_slot_data(&graph, 0U), input.data(), input.size() * sizeof(float));
        std::memcpy(infr_graph_slot_data(&graph, 1U), filter.data(), filter.size() * sizeof(float));
        static_cast<float *>(infr_graph_slot_data(&graph, 2U))[0] = bias_value;
        ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

        std::vector<float> expected(slots[3].elem_count, 0.0F);
        infr_tensor in{};
        infr_tensor weights{};
        infr_tensor out{};
        ASSERT_EQ(INFR_OK, infr_tensor_init(&in, input.data(), INFR_DTYPE_F32, &slots[0].shape));
        ASSERT_EQ(INFR_OK, infr_tensor_init(&weights, filter.data(), INFR_DTYPE_F32, &slots[1].shape));
        ASSERT_EQ(INFR_OK, infr_tensor_init(&out, expected.data(), INFR_DTYPE_F32, &slots[3].shape));
        std::vector<uint8_t> direct_storage(4096U, 0U);
        infr_workspace direct_workspace{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_workspace, direct_storage.data(), direct_storage.size()));
        ASSERT_EQ(INFR_OK, infr_conv_transpose_f32(&in, &weights, with_bias ? &bias_value : nullptr, &params, &out,
                                                   &direct_workspace));

        const auto *from_graph = static_cast<const float *>(infr_graph_slot_data(&graph, 3U));
        EXPECT_EQ(0, std::memcmp(from_graph, expected.data(), slots[3].elem_count * sizeof(float)))
            << (with_bias ? "with bias" : "without bias");
    }
}

TEST(GraphTransposeConvNode, ParamsTheHelperRefusesAreRefusedAtInit) {
    /* `infr_conv_transpose_output_shape` rejects a zero stride, and the graph has to turn that into a
     * refusal rather than into an unvalidated graph: the branch that does so is one line, and a line
     * no test reaches is a line coverage is right to complain about.
     *
     * `infr_conv_transpose_output_shape` 拒绝零步长，而图层必须把它变成一次拒绝、而不是一张没校验过
     * 的图：做这件事的分支只有一行，而没有测试走到的一行正是覆盖率有理由抱怨的一行。 */
    infr_graph_slot slots[4] = {};
    fill_slots(slots, false);

    infr_conv_transpose_params params = base_params();
    params.stride_h = 0U; /* the helper refuses this */

    infr_graph_node node{};
    const uint32_t inputs[2] = {0U, 1U};
    const uint32_t outputs[1] = {3U};
    node.op = "transpose_conv";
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

TEST(GraphTransposeConvNode, AnOutputShapeThatTheParamsDoNotProduceIsRefused) {
    infr_graph_slot slots[4] = {};
    fill_slots(slots, false);
    /* The input's own shape in the output slot: legal-looking, and wrong. */
    slots[3].elem_count = kInCount;
    slots[3].shape = slots[0].shape;

    const infr_conv_transpose_params params = base_params();
    infr_graph_node node{};
    const uint32_t inputs[2] = {0U, 1U};
    const uint32_t outputs[1] = {3U};
    node.op = "transpose_conv";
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

TEST(GraphTransposeConvNode, Int8DispatchesTheInt8RoutineRatherThanTheFp32One) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    /* The node used to call `infr_conv_transpose_f32` unconditionally, so an int8 graph was refused
     * at run time with `INFR_ERR_UNSUPPORTED` -- while `infr_conv_transpose_i8` sat one call away
     * and the TFLite importer was already emitting the quantised form. This case is the judge that
     * the matrix needs before it may claim the `int8/tensor` pair: a declared cell with no judging
     * test is what `census` refuses.
     *
     * 这个节点曾经无条件调用 `infr_conv_transpose_f32`，于是一张 int8 图在运行期被
     * `INFR_ERR_UNSUPPORTED` 拒绝——而 `infr_conv_transpose_i8` 就在一次调用之外，TFLite 导入器也
     * 早已在发出量化形态。本用例正是矩阵认领 `int8/tensor` 这一格所必需的判据：一个没有判据测试的
     * 已声明格子，正是 `census` 拒绝的东西。
     *
     * Geometry chosen so every number is exact: a 1x1 map, a 1x1 filter, one channel, stride 2, no
     * padding -- so the output is the filter's own 2x2 extent, every pixel sees the same single
     * product, and an int8 comparison can be equality rather than a tolerance.
     *
     * 几何选得让每个数都精确：1x1 图、1x1 滤波器、单通道、步长 2、无填充——于是输出就是滤波器自己的
     * 2x2 尺寸，每个像素看到同一个乘积，int8 的比较可以是相等而不是容差。 */
    const infr_quant unit = [] {
        infr_quant quant{};
        quant.kind = INFR_QUANT_PER_TENSOR;
        quant.scale = 1.0F;
        quant.zero_point = 0;
        return quant;
    }();

    const uint32_t in_dims[4] = {1U, 1U, 1U, 1U};
    const uint32_t filter_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t bias_dims[1] = {1U};
    const uint32_t out_dims[4] = {1U, 2U, 2U, 1U};

    infr_graph_slot slots[4] = {};
    slots[0].elem_count = 1U;
    slots[0].shape = shape_of(in_dims, 4U);
    slots[0].dtype = INFR_DTYPE_I8;
    slots[0].quant = unit;
    slots[1].elem_count = 4U;
    slots[1].shape = shape_of(filter_dims, 4U);
    slots[1].dtype = INFR_DTYPE_I8;
    slots[1].quant = unit;
    slots[2].elem_count = 1U;
    slots[2].shape = shape_of(bias_dims, 1U);
    slots[2].dtype = INFR_DTYPE_I32;
    slots[2].quant = unit;
    slots[3].elem_count = 4U;
    slots[3].shape = shape_of(out_dims, 4U);
    slots[3].dtype = INFR_DTYPE_I8;
    slots[3].quant = unit;

    infr_conv_transpose_params params{};
    params.kernel_h = 2U;
    params.kernel_w = 2U;
    params.stride_h = 2U;
    params.stride_w = 2U;
    params.in_channels = 1U;
    params.out_channels = 1U;

    infr_graph_node node{};
    const uint32_t inputs[3] = {0U, 1U, 2U};
    const uint32_t outputs[1] = {3U};
    node.op = "transpose_conv";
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

    const int8_t input_value = 3;
    const int8_t filter_value = 5;
    const int32_t bias_value = 2;
    *static_cast<int8_t *>(infr_graph_slot_data(&graph, 0U)) = input_value;
    int8_t *filter = static_cast<int8_t *>(infr_graph_slot_data(&graph, 1U));
    for (uint32_t i = 0U; i < 4U; ++i) {
        filter[i] = filter_value;
    }
    *static_cast<int32_t *>(infr_graph_slot_data(&graph, 2U)) = bias_value;

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    /* The expected byte, computed from the same three integers the graph was given: one product per
     * output pixel, the bias added in int32, and one requantisation at unit scale with zero point
     * zero. Written out rather than compared against the direct call alone, because two wrong
     * sides agreeing is exactly the failure a comparison cannot see.
     *
     * 期望字节由交给图的同样三个整数算出来：每个输出像素一个乘积、偏置在 int32 里相加、按单位
     * scale 与零零点再量化一次。写成字面量而不是只与直接调用比对，因为两边错得一样正是比较看不见的
     * 那种失败。 */
    const int8_t expected = static_cast<int8_t>((input_value * filter_value) + bias_value);
    const auto *from_graph = static_cast<const int8_t *>(infr_graph_slot_data(&graph, 3U));
    for (uint32_t i = 0U; i < 4U; ++i) {
        EXPECT_EQ(expected, from_graph[i]) << "output byte " << i;
    }
    EXPECT_NE(static_cast<int8_t>(0), expected) << "a zero expectation would pass on a zeroed slot";
}
