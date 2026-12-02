// Conan::ImportStart
#include <gtest/gtest.h>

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
 * @brief [en] A fused LSTM through the blob reader: version 5's sixteen references, and the arm
 *            that binds them by the operator's own order.
 * @brief [zh] fused LSTM 经 blob 读取器：v5 的十六个引用，以及按算子自己顺序绑定它们的那个分支。
 * @note [en] What this proves that `graph_lstm_fused.cpp` cannot: fifteen references survive the
 *            round trip through the widened record, `(T, I, H)` arrives from the record rather than
 *            from a second copy of the shapes, and the binding order is the operator's rather than
 *            the ONNX one. The expectation is the same Python rule, computed before either executor
 *            ran.
 * @note [zh] 这份证的是 `graph_lstm_fused.cpp` 证不了的：十五个引用能穿过加宽后的记录、`(T, I, H)`
 *            来自记录而不是第二份形状副本、绑定顺序是该算子的而不是 ONNX 的。期望值还是那条 Python
 *            规则算的，且在任何执行器跑起来之前。
 * @since 0.1.0
 */

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

} // namespace

TEST(GraphBlobLstmFused, RunsThroughTheVersionFiveRecord) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/lstm_fused";
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto expect_bytes = read_bytes(dir + "/expect.f32");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_FALSE(expect_bytes.empty());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;
    /* The version is the claim, so it is asserted rather than assumed: this fixture exists because
     * sixteen references do not fit in v4.
     *
     * 版本本身就是主张，所以断言而不是假设：这份夹具存在，正是因为十六个引用装不进 v4。 */
    EXPECT_EQ(5U, blob.version);
    ASSERT_EQ(2U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpLstmFused, blob.nodes[1].op);
    EXPECT_EQ(15, static_cast<int>(blob.nodes[1].in_count));
    EXPECT_EQ(1, static_cast<int>(blob.nodes[1].out_count));

    /* The fixture's activations, the same six the operator's own test uses. They have to be written
     * into the arena before the run: an `input` slot is a runtime slot, so a reader that forgets
     * this runs the graph on zeros and still gets finite, plausible numbers -- which is exactly how
     * the first version of this test failed.
     *
     * 夹具里的激活值，与算子自己的测试同一组六个。它们必须在跑之前写进 arena：`input` 槽是运行期
     * 槽，忘掉这一步的读取器会用零跑图，而且照样得到有限、看起来合理的数字——本测试的第一版就是
     * 这么红的。 */
    constexpr float kActivations[6] = {0.5F, -1.0F, 1.5F, 0.25F, -0.75F, 2.0F};
    std::vector<float> arena(blob.arena_floats, 0.0F);
    const auto& input_slot = blob.slots[infrb::input_slot(blob)];
    ASSERT_GE(arena.size(), static_cast<std::size_t>(input_slot.arena) + 6U);
    std::memcpy(arena.data() + input_slot.arena, kActivations, sizeof kActivations);
    alignas(8) std::uint8_t workspace_bytes[4096] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const auto& output_slot = blob.slots[infrb::output_slot(blob)];
    const auto* out = arena.data() + output_slot.arena;
    const std::size_t count = expect_bytes.size() / sizeof(float);
    ASSERT_EQ(6U, count);
    for (std::size_t i = 0; i < count; ++i) {
        float expected = 0.0F;
        std::memcpy(&expected, expect_bytes.data() + (i * sizeof(float)), sizeof(float));
        EXPECT_NEAR(static_cast<double>(expected), static_cast<double>(out[i]), 1e-6) << "element " << i;
    }
}
