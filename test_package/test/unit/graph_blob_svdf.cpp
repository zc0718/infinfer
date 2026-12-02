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
 * @brief [en] SVDF through the blob reader, twice: the second call can only be right if the first
 *            one advanced the state that the blob made an operand.
 * @brief [zh] SVDF 经 blob 读取器跑**两次**：只有第一次推进了 blob 把它变成操作数的那个状态，第二次
 *            才可能对。
 * @note [en] The state slot is a runtime slot with no writer, so it reads as a graph input and the
 *            caller brings the memory. The two committed expectations are the first call from a
 *            zeroed state and the second from the state the first call left -- a reader that
 *            cleared the arena between calls would pass the first and fail the second, which is the
 *            only way this test can tell "advances" from "recomputes".
 * @note [zh] 状态槽是没有写者的运行期槽，于是它被读成图输入、由调用方带记忆来。提交的两个期望值是
 *            第一次从全零状态出发、第二次从第一次留下的状态出发——在两次调用之间清掉 arena 的读取器
 *            会过第一次、挂第二次，而这是本测试能区分「推进」与「重算」的唯一办法。
 * @since 0.1.0
 */

namespace {

constexpr const char* kFixture = "/kat/svdf";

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

TEST(GraphBlobSvdf, AdvancesTheStateItCarriesAsAnOperand) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto input0 = read_floats(dir + "/input0.f32");
    const auto input1 = read_floats(dir + "/input1.f32");
    const auto expect0 = read_floats(dir + "/expect0.f32");
    const auto expect1 = read_floats(dir + "/expect1.f32");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_EQ(3U, input0.size());
    ASSERT_EQ(2U, expect0.size());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;
    ASSERT_EQ(2U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpSvdf, blob.nodes[1].op);
    EXPECT_EQ(5, static_cast<int>(blob.nodes[1].in_count)) << "input, feature, time, bias, state";
    /* The state slot is runtime: a constant slot would be a write into the blob's own bytes, and
     * the reader refuses that -- this assertion is the reason the refusal is not the only guard.
     *
     * 状态槽是运行期的：常量槽意味着往 blob 自己的字节里写，而读取器拒绝那样——这条断言正是那道拒绝
     * 不是唯一守卫的原因。 */
    const auto& state_slot = blob.slots[blob.nodes[1].refs[4]];
    EXPECT_EQ(0U, state_slot.byte_len);

    std::vector<float> arena(blob.arena_floats, 0.0F);
    const auto& input_slot = blob.slots[infrb::input_slot(blob)];
    alignas(8) std::uint8_t workspace_bytes[128] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    auto run_once = [&](const std::vector<float>& row, const std::vector<float>& expected, const char* step) {
        std::memcpy(arena.data() + input_slot.arena, row.data(), row.size() * sizeof(float));
        ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
        ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
        const auto& output_slot = blob.slots[infrb::output_slot(blob)];
        const float* out = arena.data() + output_slot.arena;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(expected[i], out[i]) << step << " unit " << i;
        }
    };
    /* The arena is **not** re-zeroed between the calls: that is the memory the layer keeps, and it
     * is the caller's to keep. The state in it is also checked against the committed history, so a
     * reader that shifted something else is caught even if the mixing happened to agree.
     *
     * 两次调用之间**不清空** arena：那是这一层保留的记忆，归调用方保管。里面的状态还与提交的历史比对，
     * 于是即使混合恰好一致，移位移错东西的读取器也会被抓到。 */
    run_once(input0, expect0, "first call");
    run_once(input1, expect1, "second call");

    const auto history = read_floats(dir + "/state.f32");
    ASSERT_EQ(history.size(), infrb::detail::slot_floats(state_slot));
    for (std::size_t i = 0; i < history.size(); ++i) {
        EXPECT_EQ(history[i], arena[state_slot.arena + i]) << "history element " << i;
    }
}
