// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] A prompt pass and three decode steps through the blob path: the graph reads the packed
 *            records, the caches live in persistent slots, and the last decode step must equal the
 *            third row of the prompt pass.
 * @brief [zh] 一次整段与三步解码走 blob 路径：图读取打包的记录、缓存住在持久槽里，最后一步解码必须
 *            等于整段通过的第 3 行。
 * @note [en] Two independent statements, failing for different reasons: the twelve numbers against the
 *            generator's `double` reference, and `out2` against prompt row 2 byte for byte. The second
 *            is the one this library can make about itself -- "a decode step is a full pass that stops
 *            early" -- and it is the statement a wrong cache slot breaks.
 * @note [zh] 两条彼此独立的陈述，失败的理由不同：十二个数字对着生成器的 `double` 参考；以及 `out2`
 *            与整段第 2 行**逐字节**相等。第二条是本库关于自己能下的断言——"解码一步就是提前停下的整段"
 *            ——而写错缓存槽破坏的正是这一条。
 * @since 0.1.0
 */

namespace {

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/kvdecode"; }

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string& path) {
    const std::vector<std::uint8_t> raw = read_bytes(path);
    std::vector<float> values(raw.size() / sizeof(float));
    std::memcpy(values.data(), raw.data(), raw.size());
    return values;
}

const infrb::Slot* by_name(const infrb::Blob& blob, const std::string& name) {
    for (const auto& slot : blob.slots) {
        if (slot.name == name) {
            return &slot;
        }
    }
    return nullptr;
}

} // namespace

TEST(GraphBlobKvDecode, DecodeStepsEqualThePromptRowsTheyShareAPrefixWith) {
    const std::vector<std::uint8_t> blob_bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::vector<float> input = read_floats(fixture_dir() + "/input.f32");
    const std::vector<float> expected = read_floats(fixture_dir() + "/expect.f32");
    ASSERT_FALSE(blob_bytes.empty());
    /* [1, 3, 2]: three positions of two numbers. */
    ASSERT_EQ(6U, input.size());
    /* Three prompt rows and three decode steps of two numbers each. */
    /* 三个整段行与三个解码步，每项两个数。 */
    ASSERT_EQ(12U, expected.size());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;
    ASSERT_EQ(8U, blob.nodes.size()) << "input, prompt pass, three decode steps, three concats";
    EXPECT_EQ(infrb::kOpAttention, blob.nodes[1].op);
    for (std::uint32_t step = 0U; step < 3U; ++step) {
        const auto& node = blob.nodes[2U + step];
        EXPECT_EQ(infrb::kOpAttentionCache, node.op);
        EXPECT_EQ(5, static_cast<int>(node.in_count)) << "query, key, value, key cache, value cache";
        /* The slot index travels in the record, so a decoder that packed it wrong shows up here
         * rather than as a plausible answer over the wrong prefix.
         *
         * 槽位在记录里旅行，所以把它打包错的解码器会在这里现形，而不是产出一个"在错的前缀上看起来
         * 合理"的答案。 */
        EXPECT_EQ(step, node.p[1]) << "decode node " << step << " carries the wrong slot";
    }

    /* The caches are persistent runtime slots: the operator writes them, so a constant slot would be a
     * write into the blob's own bytes, and the flag is what tells the executor they belong to the graph
     * rather than to the caller.
     *
     * 缓存是持久的运行期槽：算子写它们，所以常量槽等于往 blob 自己的字节里写；而那个标志正是执行器
     * 据以知道它们属于图、而不是属于调用方的依据。 */
    const infrb::Slot* key_cache = by_name(blob, "kv_k_cache");
    const infrb::Slot* value_cache = by_name(blob, "kv_v_cache");
    ASSERT_NE(nullptr, key_cache);
    ASSERT_NE(nullptr, value_cache);
    for (const infrb::Slot* slot : {key_cache, value_cache}) {
        EXPECT_EQ(0U, slot->byte_len) << slot->name << " carries a payload";
        EXPECT_NE(0U, slot->flags & 1U) << slot->name << " is not flagged persistent";
    }

    const auto& input_slot = blob.slots[infrb::input_slot(blob)];
    std::vector<float> arena(blob.arena_floats, 0.0F);
    ASSERT_EQ(input.size(), infrb::detail::slot_floats(input_slot));
    std::memcpy(arena.data() + input_slot.arena, input.data(), input.size() * sizeof(float));
    alignas(8) std::uint8_t workspace_bytes[1024] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    /* One leaf, because a blob reports only its last node's outputs: the intermediate slots are live
     * ranges that the planner may reuse, and reading one of them early reads a later step's leftovers.
     * The gathering `concat`s put the prompt rows first and the three decode steps after them, which is
     * the order the generator wrote the expectation in.
     *
     * 一个叶子，因为 blob 只报告最后一个节点的输出：中间那些槽是可能被复用的活跃区间，读早了就是读
     * 后面某步的残留。收拢用的 `concat` 把整段行放前面、三步解码放后面，正是生成器写期望值时的顺序。 */
    const std::vector<std::uint32_t> leaves = infrb::output_slots(blob);
    ASSERT_EQ(1U, leaves.size());
    const auto* produced = arena.data() + blob.slots[leaves[0]].arena;
    ASSERT_EQ(expected.size(), infrb::detail::slot_floats(blob.slots[leaves[0]]));
    for (std::uint32_t row = 0U; row < 3U; ++row) {
        for (std::uint32_t d = 0U; d < 2U; ++d) {
            EXPECT_NEAR(expected[(row * 2U) + d], static_cast<double>(produced[(row * 2U) + d]), 1e-6)
                << "prompt row " << row << " element " << d;
        }
    }
    for (std::uint32_t step = 0U; step < 3U; ++step) {
        for (std::uint32_t d = 0U; d < 2U; ++d) {
            EXPECT_NEAR(expected[((3U + step) * 2U) + d], static_cast<double>(produced[((3U + step) * 2U) + d]), 1e-6)
                << "decode step " << step << " element " << d;
        }
    }

    /* The statement the library makes about itself: step 2 is prompt row 2, exactly. Equality is the
     * right comparison because a decode step reads the same prefix in the same order as the prompt
     * pass does; anything that is merely close means one of the two paths changed.
     *
     * 本库关于自己的那条断言：第 2 步就是整段第 2 行，精确相等。用相等是对的，因为解码一步与整段读取
     * 的前缀与顺序都相同；只是"接近"就说明两条路径之一变了。 */
    EXPECT_EQ(0, std::memcmp(produced + (5U * 2U), produced + (2U * 2U), 2U * sizeof(float)));

    /* And the caches really received the three keys and values, in order -- the append is part of the
     * operator, so a node that attended correctly over a cache it never filled is impossible, but the
     * check is cheap and it says which half broke if one does.
     *
     * 而且缓存里确实是那三组键与值，按顺序——追加是算子的一部分，所以"在没填过的缓存上算对了"不可能
     * 发生，但这条检查很便宜，而且一旦出事它指出是哪一半坏的。 */
    const std::vector<float> keys{1.0F, 0.0F, 0.0F, 1.0F, 1.0F, -1.0F};
    const std::vector<float> values{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    EXPECT_EQ(0, std::memcmp(arena.data() + key_cache->arena, keys.data(), keys.size() * sizeof(float)));
    EXPECT_EQ(0, std::memcmp(arena.data() + value_cache->arena, values.data(), values.size() * sizeof(float)));
}
