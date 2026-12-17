// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] INT8 global-average pooling via the composed mean node: per-tensor input step is
 *            preserved and the f32 mean is rounded back once.
 * @brief [zh] 通过 composed mean 节点做 INT8 全局平均池化：保持逐张量输入步长，f32 均值
 *            只舍回一次。
 * @note [en] The mean is computed in f32 from `(q - zp) * scale`, then quantised with the same
 *            `(scale, zp)` and saturated to int8, matching the composition reference.
 * @note [zh] 均值在 f32 中由 `(q - zp) * scale` 算出，再用同一组 `(scale, zp)` 量化并饱和到
 *            int8，与组合参考一致。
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

infr_tensor make_i8_tensor(int8_t *data, const uint32_t *dims, uint32_t rank, const infr_quant &quant) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, INFR_DTYPE_I8, &shape));
    tensor.quant = quant;
    return tensor;
}

} // namespace

TEST(GraphI8Mean, MatchesQuantizedReference) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_quant quant = per_tensor(0.05F, -7);
    const uint32_t in_dims[4] = {1U, 2U, 2U, 2U};
    const uint32_t out_dims[4] = {1U, 1U, 1U, 2U};
    int8_t input_data[8] = {-10, 20, 0, 30, 10, 10, -4, 40};
    int8_t out_data[2] = {};
    infr_tensor input = make_i8_tensor(input_data, in_dims, 4U, quant);
    infr_tensor output = make_i8_tensor(out_data, out_dims, 4U, quant);
    alignas(8) uint8_t workspace_bytes[256] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_mean_hw_f32(&input, &output, &workspace));
    EXPECT_EQ(-1, static_cast<int>(out_data[0]));
    EXPECT_EQ(25, static_cast<int>(out_data[1]));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const infr_quant other = per_tensor(0.05F, 3);
    infr_tensor mismatched = make_i8_tensor(out_data, out_dims, 4U, other);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_mean_hw_f32(&input, &mismatched, &workspace));
}

TEST(GraphI8Mean, GraphNodeDispatchesInt8Mean) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_quant quant = per_tensor(0.05F, -7);
    const uint32_t in_dims[4] = {1U, 2U, 2U, 2U};
    const uint32_t out_dims[4] = {1U, 1U, 1U, 2U};
    infr_graph_slot slots[2]{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 4U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 4U, out_dims));
    slots[0].elem_count = 8U;
    slots[1].elem_count = 2U;
    slots[0].dtype = INFR_DTYPE_I8;
    slots[1].dtype = INFR_DTYPE_I8;
    slots[0].quant = quant;
    slots[1].quant = quant;
    uint32_t inputs[1] = {0U};
    uint32_t outputs[1] = {1U};
    infr_graph_node node{};
    node.op = "mean";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace,
                                       nullptr, nullptr));
    const int8_t input_data[8] = {-10, 20, 0, 30, 10, 10, -4, 40};
    std::memcpy(infr_graph_slot_data(&graph, 0U), input_data, sizeof(input_data));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto *out = static_cast<const int8_t *>(infr_graph_slot_data(&graph, 1U));
    EXPECT_EQ(-1, static_cast<int>(out[0]));
    EXPECT_EQ(25, static_cast<int>(out[1]));
}
