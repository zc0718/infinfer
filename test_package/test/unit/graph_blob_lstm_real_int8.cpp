/*!
 * @ingroup group_test
 * @file
 * @brief [en] Real public INT8 LSTM weights stored as int8 and dequantized at graph boundaries.
 * @brief [zh] 真实公开 INT8 LSTM 权重以 int8 存储并在图边界反量化。
 * @note [en] The weight bytes come from ``trained_lstm_int8.tflite`` and are dequantized by
 *            ``dequantize`` nodes before the F32 fused-LSTM/FC/softmax graph; activations stay F32.
 * @note [zh] 权重字节来自 ``trained_lstm_int8.tflite``，在 F32 融合 LSTM/FC/softmax 图之前由
 *            ``dequantize`` 节点反量化；激活保持 F32。
 * @since 0.1.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr const char* kFixture = "/kat/lstm_real_int8";

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string& path) {
    const std::vector<std::uint8_t> bytes = read_bytes(path);
    std::vector<float> values(bytes.size() / sizeof(float), 0.0F);
    if (!values.empty()) {
        std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
    }
    return values;
}

} // namespace

TEST(GraphBlobLstmRealInt8, RunsTheWeightOnlyInt8TranslatedModel) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const std::vector<std::uint8_t> blob_bytes = read_bytes(dir + "/blob.bin");
    const std::vector<float> input = read_floats(dir + "/input.bin");
    const std::vector<float> expected = read_floats(dir + "/expect.bin");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_EQ(784U, input.size());
    ASSERT_EQ(10U, expected.size());

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(blob_bytes.data(), static_cast<std::uint32_t>(blob_bytes.size()), &blob));

    infr_blob_plan plan{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&blob, &plan));
    std::vector<infr_graph_slot> slots(plan.slot_count);
    std::vector<infr_graph_node> nodes(plan.node_count);
    std::vector<std::uint32_t> edges(plan.edge_count);
    struct alignas(8) ParamWord {
        std::uint8_t bytes[8]{};
    };
    std::vector<ParamWord> params((static_cast<std::size_t>(plan.param_bytes) + 7U) / 8U);
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(), plan.node_count, edges.data(),
                                    plan.edge_count, params.empty() ? nullptr : static_cast<void*>(params.data()),
                                    plan.param_bytes));

    std::vector<std::uint8_t> workspace_bytes(plan.workspace_bytes + (1U << 18U), 0U);
    std::vector<std::uint8_t> state_bytes(plan.state_bytes == 0U ? 64U : plan.state_bytes, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(),
                                       plan.node_count, &workspace, nullptr, &state));
    ASSERT_GE(infr_blob_graph_constants(&blob, &graph), 0);
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));
    const std::size_t workspace_before_forward = infr_workspace_used(&workspace);

    infr_blob_node first{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 0U, &first));
    ASSERT_EQ(1U, first.output_count);
    void* input_data = infr_graph_slot_data(&graph, first.outputs[0]);
    ASSERT_NE(nullptr, input_data);
    std::memcpy(input_data, input.data(), input.size() * sizeof(float));

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_EQ(workspace_before_forward, infr_workspace_used(&workspace));

    infr_blob_node last{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, blob.node_count - 1U, &last));
    ASSERT_EQ(1U, last.output_count);
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&graph, last.outputs[0]));
    ASSERT_NE(nullptr, output);
    double total = 0.0;
    for (std::uint32_t index = 0U; index < expected.size(); ++index) {
        EXPECT_NEAR(static_cast<double>(output[index]), static_cast<double>(expected[index]), 1e-3)
            << "class " << index;
        total += static_cast<double>(output[index]);
    }
    EXPECT_NEAR(1.0, total, 1e-3);
}
