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
 * @brief [en] A transpose convolution through the blob reader: the packed geometry in a node, and
 *            the arithmetic it decodes back into.
 * @brief [zh] 转置卷积经 blob 读取器：节点里打包的几何，以及它解码回去的那份算术。
 * @note [en] What this proves that the operator's own test cannot: the four packed words survive the
 *            round trip, the channel counts come from the slots rather than from a second copy in
 *            the record, and the output extent the graph declared is the extent the arithmetic
 *            produces. Every weight is a small integer, so the comparison is **equality**.
 * @note [zh] 这份证的是算子自己的测试证不了的：四个打包字能原样往返，通道数来自**槽**而不是记录里的
 *            第二份副本，图声明的输出尺寸就是算术产出的尺寸。所有权重都是小整数，所以比较是**相等**。
 * @since 0.1.0
 */

namespace {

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

TEST(GraphBlobTransposeConv, RunsThroughThePackedGeometry) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/transconv";
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto activation = read_floats(dir + "/input.f32");
    const auto expected = read_floats(dir + "/expect.f32");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_EQ(3U * 4U * 2U, activation.size()) << "the fixture's input is 3x4x2";
    ASSERT_EQ(5U * 7U * 3U, expected.size()) << "the fixture's output is 5x7x3";

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;
    ASSERT_EQ(2U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpInput, blob.nodes[0].op);
    EXPECT_EQ(infrb::kOpTransposeConv, blob.nodes[1].op);
    /* Three operands: input, filter, bias. The packed geometry is asserted rather than trusted -- a
     * decoder that read the pairs in the wrong order would still produce numbers.
     *
     * 三个操作数：输入、滤波器、偏置。打包几何是被断言的而不是被相信的——把两半读反的解码器照样会产出
     * 数字。 */
    ASSERT_EQ(3, static_cast<int>(blob.nodes[1].in_count));
    EXPECT_EQ(1, static_cast<int>(blob.nodes[1].out_count));
    EXPECT_EQ(((3U << 16) | 3U), blob.nodes[1].p[0]);
    EXPECT_EQ(((2U << 16) | 2U), blob.nodes[1].p[1]);
    EXPECT_EQ(((1U << 16) | 1U), blob.nodes[1].p[2]);
    EXPECT_EQ(((1U << 16) | 1U), blob.nodes[1].p[3]);

    std::vector<float> arena(blob.arena_floats, 0.0F);
    const auto& input_slot = blob.slots[infrb::input_slot(blob)];
    ASSERT_EQ(activation.size(), infrb::detail::slot_floats(input_slot));
    std::memcpy(arena.data() + input_slot.arena, activation.data(), activation.size() * sizeof(float));

    /* Five floats: one accumulator per output channel plus one gathered input row.
     *
     * 五个 float：每个输出通道一个累加器，加一行 gather 到的输入。 */
    constexpr std::size_t kWorkspaceBytes = 8U * sizeof(float);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const auto& output_slot = blob.slots[infrb::output_slot(blob)];
    const float* out = arena.data() + output_slot.arena;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], out[i]) << "element " << i;
    }
}
