/*!
 * @ingroup group_test
 * @file
 * @brief [en] A complete three-step greedy-style decode loop over INT4-packed MiniMind decoder weights.
 * @brief [zh] 在 INT4 打包的 MiniMind 解码器权重上跑完整的三步解码循环。
 * @note [en] The fixture is emitted by ``emit_minimind_blob.py --decode-steps 3 --int4``; each of the
 *            seven block matrices per layer is two codes per byte with group-32 scales, and every
 *            weight is dequantized by a ``dequantize_i4`` node before the F32 ``fc`` that reads it.
 * @note [zh] 夹具由 ``emit_minimind_blob.py --decode-steps 3 --int4`` 发射；每层七个块矩阵按每字节
 *            两个码、组大小 32 的 scale 打包，每个权重在读取它的 F32 ``fc`` 之前由
 *            ``dequantize_i4`` 节点反量化。
 * @since 0.1.0
 */

#include <gtest/gtest.h>

#include <algorithm>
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

constexpr const char* kFixture = "/kat/minimind_i4_decode";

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

TEST(GraphBlobMinimindI4, DecodeLoopMatchesQuantizedPromptReference) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const std::vector<std::uint8_t> blob_bytes = read_bytes(dir + "/model.blob");
    const std::vector<float> expected = read_floats(dir + "/expect.f32");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_EQ(3U * 64U, expected.size());

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(blob_bytes.data(), static_cast<std::uint32_t>(blob_bytes.size()), &blob));
    EXPECT_EQ(157U, blob.node_count);
    EXPECT_EQ(206U, blob.slot_count);

    std::uint32_t packed_slots = 0U;
    for (std::uint32_t index = 0U; index < blob.slot_count; ++index) {
        infr_blob_slot slot{};
        ASSERT_EQ(INFR_OK, infr_blob_graph_slot(&blob, index, &slot));
        if (slot.quant_kind == INFR_QUANT_PER_GROUP && slot.dtype == INFR_DTYPE_I8) {
            ++packed_slots;
        }
    }
    EXPECT_EQ(14U, packed_slots) << "seven packed block matrices per layer over two layers";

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

    std::vector<std::uint8_t> workspace_bytes(plan.workspace_bytes + (1U << 19U), 0U);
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

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_EQ(workspace_before_forward, infr_workspace_used(&workspace));

    infr_blob_node last{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, blob.node_count - 1U, &last));
    ASSERT_EQ(1U, last.output_count);
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&graph, last.outputs[0]));
    ASSERT_NE(nullptr, output);
    double worst = 0.0;
    for (std::size_t index = 0U; index < expected.size(); ++index) {
        worst = std::max(worst, std::fabs(static_cast<double>(output[index]) - expected[index]));
        EXPECT_NEAR(static_cast<double>(output[index]), static_cast<double>(expected[index]), 0.01)
            << "logit " << index;
    }
    RecordProperty("logits_max_abs_diff", std::to_string(worst));
}
