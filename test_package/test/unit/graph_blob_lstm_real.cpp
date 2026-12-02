// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] A **real** model through the blob reader: `trained_lstm.tflite` translated into four
 *            nodes -- input, fused LSTM, fully connected, softmax -- and run end to end.
 * @brief [zh] **真实**模型经 blob 读取器：`trained_lstm.tflite` 译成四个节点——输入、fused LSTM、
 *            全连接、softmax——并端到端跑通。
 * @note [en] Every fused-LSTM fixture before this one used weights this repository wrote, so it
 *            could only show that the operator agrees with the importer next to it. Here the
 *            weights come from a model trained elsewhere, the fully connected layer consumes a
 *            whole `[1, 28, 20]` sequence through a `[10, 560]` matrix, and the output has to be a
 *            distribution: exactly one mass of ones, no value outside `[0, 1]`. The expectation is
 *            the importer's own interpreter over the blob's slots, so a lost or reordered operand
 *            moves these numbers.
 * @note [zh] 此前每一份 fused LSTM 夹具用的都是本仓自己写的权重，所以它只能说明算子与隔壁的导入
 *            器一致。这里的权重来自别处训练出来的模型，全连接层用 `[10, 560]` 的矩阵吃掉整段
 *            `[1, 28, 20]` 序列，输出必须是一个分布：总质量恰为 1、没有值落在 `[0, 1]` 之外。
 *            期望值来自导入器自带的解释器读 blob 的槽，所以任何丢失或错序的操作数都会让这些数字
 *            变化。
 * @since 0.1.0
 */

namespace {

constexpr const char* kFixture = "/kat/lstm_real";

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string& path) {
    const auto bytes = read_bytes(path);
    std::vector<float> values(bytes.size() / sizeof(float), 0.0F);
    if (!values.empty()) {
        std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
    }
    return values;
}

} // namespace

TEST(GraphBlobLstmReal, RunsATranslatedModelThroughFourOperators) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const auto blob_bytes = read_bytes(dir + "/blob.bin");
    const auto activation = read_floats(dir + "/input.bin");
    const auto expected = read_floats(dir + "/expect.bin");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_FALSE(activation.empty());
    ASSERT_EQ(10U, expected.size()) << "this model answers ten classes";

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;
    /* Four operators in the model's own order. Asserted because the whole point of this fixture is
     * that a translated graph is the *same* graph: an importer that dropped the fully connected
     * layer would still produce a blob the reader accepts.
     *
     * 四个算子按模型自己的顺序。之所以断言，是因为这份夹具的全部意义就在于"译过的图是同一张图"：
     * 丢掉全连接层的导入器仍然会产出一个读取器愿意接受的 blob。 */
    ASSERT_EQ(4U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpInput, blob.nodes[0].op);
    EXPECT_EQ(infrb::kOpLstmFused, blob.nodes[1].op);
    EXPECT_EQ(infrb::kOpFc, blob.nodes[2].op);
    EXPECT_EQ(infrb::kOpSoftmax, blob.nodes[3].op);
    EXPECT_EQ(5U, blob.version);

    /* The states the model leaves uninitialised arrive as zeros, and that is a claim worth stating:
     * a variable tensor with no initial buffer means "starts at zero", so the importer writes the
     * zeros into the blob instead of asking the caller for them.
     *
     * 模型没给初值的状态以全零到达，这一点值得明说：没有初始缓冲的可变张量含义是"从零开始"，所以
     * 导入器把零写进 blob，而不是向调用方要。 */
    const auto& state_slot = blob.slots[blob.nodes[1].refs[13]];
    ASSERT_EQ(20U, infrb::detail::slot_floats(state_slot));
    for (std::size_t i = 0; i < infrb::detail::slot_floats(state_slot); ++i) {
        float value = 1.0F;
        std::memcpy(&value, blob.bytes.data() + state_slot.payload + (i * sizeof(float)), sizeof(float));
        EXPECT_EQ(0.0F, value) << "carried state element " << i;
    }

    std::vector<float> arena(blob.arena_floats, 0.0F);
    const auto& input_slot = blob.slots[infrb::input_slot(blob)];
    ASSERT_EQ(activation.size(), infrb::detail::slot_floats(input_slot));
    std::memcpy(arena.data() + input_slot.arena, activation.data(), activation.size() * sizeof(float));

    /* A workspace sized from the operator's own rule -- ten rows of `hidden` -- rather than a
     * generous constant, so this test also shows the arena plan is enough for the real shapes.
     *
     * workspace 按算子自己的规则给（十行 `hidden`），而不是一个宽裕的常量，于是本测试同时说明
     * arena 规划对真实形状够用。 */
    constexpr std::uint32_t kHidden = 20;
    constexpr std::size_t kWorkspaceBytes = 10U * kHidden * sizeof(float) * 4U;
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const auto& output_slot = blob.slots[infrb::output_slot(blob)];
    const float* out = arena.data() + output_slot.arena;
    double total = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(static_cast<double>(expected[i]), static_cast<double>(out[i]), 1e-5) << "class " << i;
        EXPECT_GE(out[i], 0.0F) << "class " << i;
        EXPECT_LE(out[i], 1.0F) << "class " << i;
        total += static_cast<double>(out[i]);
    }
    EXPECT_NEAR(1.0, total, 1e-5) << "a softmax output has to sum to one";
}
