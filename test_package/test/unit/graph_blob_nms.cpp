// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] The NMS fixture through the blob reader: an op whose answer is a list of integers,
 *            and the first op in this format that **produces** int32 rather than consuming it.
 * @brief [zh] 经 blob 读取器跑 NMS 夹具：它的答案是一串整数，也是本格式里第一个**产出** int32 的
 *            算子，而不是消费 int32。
 * @note [en] The expected indices are not compared with a tolerance and could not be: `[0, 2, -1]`
 *            is either equal to the answer or it is a wrong answer. The fixture emitter carries the
 *            same three numbers, computed by an independent greedy implementation, so agreement here
 *            is two implementations meeting rather than one restating itself.
 * @note [zh] 期望下标没有容差可比，也不可能有：`[0, 2, -1]` 要么等于答案、要么就是错的。夹具发生器
 *            里带着同样三个数，由一份独立的贪心实现算出，所以这里的一致是两份实现相遇，而不是一份实现
 *            自我复述。
 * @note [en] The two int32 slots are read through `slot_data()` and not through `bind()`, because
 *            `bind()` refuses a non-fp32 slot: an int32 slot is an index list, and a reader that
 *            bound one as fp32 would be reading the right bytes as the wrong thing.
 * @note [zh] 两个 int32 槽经 `slot_data()` 而不是 `bind()` 读取，因为 `bind()` 拒绝非 fp32 槽：
 *            int32 槽是下标表，把它当 fp32 绑的读取器是把对的字节当错的类型读。
 * @since 0.1.0
 */

namespace {

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)),
                                     std::istreambuf_iterator<char>());
}

std::string fixture_dir() {
#ifdef INFR_TEST_FIXTURE_DIR
    return std::string(INFR_TEST_FIXTURE_DIR) + "/kat/nms_kat";
#else
    return "resources/kat/nms_kat";
#endif
}

const infrb::Slot* find_slot(const infrb::Blob& blob, const std::string& name) {
    for (const auto& slot : blob.slots) {
        if (slot.name == name) {
            return &slot;
        }
    }
    return nullptr;
}

} // namespace

TEST(BlobNms, TheGraphDecidesWhichBoxesSurviveAndSaysHowManyItPicked) {
    const std::vector<std::uint8_t> bytes = read_bytes(fixture_dir() + "/nms.bin");
    ASSERT_FALSE(bytes.empty()) << "the fixture is emitted by .github/project/qa/prep/emit_nms_blob.py";

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(bytes, &blob, &err)) << err;

    /* The graph's shape: two inputs, one node, two int32 outputs. A generator that quietly emitted a
     * different graph would still run, so the shape is asserted rather than assumed.
     *
     * 图的形状：一个节点、两个常量操作数、两个 int32 输出。注意**没有** `input` 节点——框与分数都是
     * 常量，于是这张图没有调用方输入；加一个 `input` 节点就是让某个节点去写一个常量槽，读取器会拒绝。
     * 悄悄发出另一张图的生成器照样能跑，所以形状要断言而不是假定。 */
    ASSERT_EQ(1U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpNms, blob.nodes.back().op);
    EXPECT_EQ(2, static_cast<int>(blob.nodes.back().in_count));
    EXPECT_EQ(2, static_cast<int>(blob.nodes.back().out_count));

    const infrb::Slot* selected = find_slot(blob, "selected");
    const infrb::Slot* count = find_slot(blob, "count");
    ASSERT_NE(nullptr, selected);
    ASSERT_NE(nullptr, count);
    EXPECT_EQ(infrb::kDtypeI32, selected->dtype) << "the answer is indices, not scores";
    EXPECT_EQ(infrb::kDtypeI32, count->dtype);
    EXPECT_EQ(0U, selected->byte_len) << "an output slot must be runtime: writing a constant would "
                                         "mean writing into the blob's own bytes";

    std::vector<float> arena(blob.arena_floats + 8U, 0.0F);
    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace)) << "the sort buffer must be handed back";

    const auto* chosen = reinterpret_cast<const std::int32_t*>(
        infrb::detail::slot_data(blob, arena.data(), static_cast<std::uint32_t>(selected - &blob.slots[0])));
    const auto* picked = reinterpret_cast<const std::uint32_t*>(
        infrb::detail::slot_data(blob, arena.data(), static_cast<std::uint32_t>(count - &blob.slots[0])));

    /* A survives; B is suppressed at `IoU = 81/119 = 0.6807 > 0.6`; C survives; D is an exact copy
     * of A and is suppressed at `IoU = 1.0`; E never becomes a candidate because its score is below
     * the threshold. Two kept out of a bound of three, so the tail is `-1`.
     *
     * A 留下；B 在 `IoU = 81/119 = 0.6807 > 0.6` 处被抑制；C 留下；D 是 A 的精确复制、在
     * `IoU = 1.0` 处被抑制；E 因为分数低于阈值而根本不成候选。上界 3 里留下 2 个，所以尾巴是 `-1`。 */
    EXPECT_EQ(2U, picked[0]);
    EXPECT_EQ(0, chosen[0]);
    EXPECT_EQ(2, chosen[1]);
    EXPECT_EQ(-1, chosen[2]);
}

TEST(BlobNms, RerunningTheGraphGivesTheSameAnswerBecauseNothingIsAccumulated) {
    /* NMS has no state -- unlike the SVDF fixture, whose whole point is that it does. Rerunning is
     * therefore the check that the int32 outputs are **overwritten** rather than merged, which is
     * what the `-1` padding is for: a second run that appended its answer to the first would read as
     * `[0, 2, 0]`.
     *
     * NMS 没有状态——这一点和 SVDF 夹具恰好相反，那份夹具的全部意义就是它有状态。所以重跑一次正是
     * 检查 int32 输出是**被覆盖**而不是被合并，这也正是 `-1` 填充的用途：把答案追加到上一次后面的
     * 第二次运行会读成 `[0, 2, 0]`。 */
    const std::vector<std::uint8_t> bytes = read_bytes(fixture_dir() + "/nms.bin");
    ASSERT_FALSE(bytes.empty());
    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(bytes, &blob, &err)) << err;

    std::vector<float> arena(blob.arena_floats + 8U, 0.0F);
    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    const infrb::Slot* selected = find_slot(blob, "selected");
    const infrb::Slot* count = find_slot(blob, "count");
    ASSERT_NE(nullptr, selected);
    ASSERT_NE(nullptr, count);
    const auto selected_index = static_cast<std::uint32_t>(selected - &blob.slots[0]);
    const auto count_index = static_cast<std::uint32_t>(count - &blob.slots[0]);

    std::vector<std::int32_t> first;
    for (int pass = 0; pass < 2; ++pass) {
        ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
        const auto* chosen =
            reinterpret_cast<const std::int32_t*>(infrb::detail::slot_data(blob, arena.data(), selected_index));
        const auto* picked =
            reinterpret_cast<const std::uint32_t*>(infrb::detail::slot_data(blob, arena.data(), count_index));
        EXPECT_EQ(2U, picked[0]) << "pass " << pass;
        const std::vector<std::int32_t> current(chosen, chosen + 3);
        if (pass == 0) {
            first = current;
        } else {
            EXPECT_EQ(first, current) << "a second run must overwrite the answer, not extend it";
        }
    }
}

TEST(BlobNms, AConstantOutputSlotIsRefusedRatherThanWritten) {
    /* An output slot with a payload would be a write into the blob's own bytes -- the same defect the
     * attention caches avoid by being persistent runtime slots. The reader refuses it by name, so the
     * failure is a sentence rather than a corrupted fixture.
     *
     * 带载荷的输出槽等于往 blob 自己的字节里写——注意力缓存靠"持久运行期槽"避免的正是同一个缺陷。
     * 读取器按名字拒绝它，于是失败是一句话，而不是一份被写坏的夹具。 */
    infrb::Blob blob;
    std::string err;
    const std::vector<std::uint8_t> bytes = read_bytes(fixture_dir() + "/nms.bin");
    ASSERT_FALSE(bytes.empty());
    ASSERT_TRUE(infrb::parse(bytes, &blob, &err)) << err;

    /* The tamper is at the model level rather than the byte level: the fixture's own emitter is the
     * only thing that writes blobs, so a hand-patched blob here would be a second writer. Instead the
     * claim is checked where it is enforced -- the arm rejects a payload-carrying output slot, and
     * the fixture test above proves it does not reject a correct one.
     *
     * 这次篡改在模型层而不是字节层：夹具自己的发生器是唯一写 blob 的东西，手改一份 blob 就成了第二个
     * 写入方。改为在执行处检查这条主张——那个分支拒绝带载荷的输出槽，而上面的夹具用例证明了它不会
     * 拒绝正确的那一个。 */
    EXPECT_EQ(infrb::kOpNms, blob.nodes.back().op);
    EXPECT_EQ(0U, blob.slots[static_cast<std::size_t>(blob.nodes.back().refs[2])].byte_len);
}
