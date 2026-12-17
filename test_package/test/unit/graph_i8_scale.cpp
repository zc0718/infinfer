// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] INT8 scalar scaling as a graph node: the one-byte factor is read once and the
 *            three per-tensor records drive the existing requantisation tail.
 * @brief [zh] INT8 标量缩放作为图节点：单字节因子只读一次，三份逐张量记录驱动既有再量化尾部。
 * @since 0.1.0
 */

namespace {

infr_quant per_tensor(float scale, int32_t zero_point) {
    infr_quant q{};
    q.kind = INFR_QUANT_PER_TENSOR;
    q.scale = scale;
    q.zero_point = zero_point;
    return q;
}

} // namespace

TEST(GraphI8Scale, GraphNodeUsesThreeQuantRecords) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t vec_dims[1] = {3U};
    const uint32_t factor_dims[1] = {1U};
    infr_graph_slot slots[3]{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 1U, vec_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 1U, factor_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 1U, vec_dims));
    slots[0].elem_count = 3U;
    slots[1].elem_count = 1U;
    slots[2].elem_count = 3U;
    slots[0].dtype = INFR_DTYPE_I8;
    slots[1].dtype = INFR_DTYPE_I8;
    slots[2].dtype = INFR_DTYPE_I8;
    slots[0].quant = per_tensor(0.5F, -2);
    slots[1].quant = per_tensor(0.25F, 1);
    slots[2].quant = per_tensor(0.125F, 3);
    /* ratio = 0.5 * 0.25 / 0.125 = 1; y = (a + 2) * (5 - 1) + 3. */
    const uint32_t inputs[2] = {0U, 1U};
    const uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    node.op = "scale";
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;
    alignas(8) uint8_t storage[128] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage, sizeof(storage)));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr, nullptr));
    auto* a = static_cast<int8_t*>(infr_graph_slot_data(&graph, 0U));
    auto* factor = static_cast<int8_t*>(infr_graph_slot_data(&graph, 1U));
    a[0] = -2;
    a[1] = 0;
    a[2] = 3;
    *factor = 5;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* y = static_cast<const int8_t*>(infr_graph_slot_data(&graph, 2U));
    EXPECT_EQ(3, static_cast<int>(y[0]));
    EXPECT_EQ(11, static_cast<int>(y[1]));
    EXPECT_EQ(23, static_cast<int>(y[2]));
}
