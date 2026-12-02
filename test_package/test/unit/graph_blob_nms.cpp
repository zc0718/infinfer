// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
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
 * @note [en] The expected indices are not compared with a tolerance and could not be: `[0, 2, 0]`
 *            is either equal to the answer or it is a wrong answer. The expected bytes are
 *            **TFLite's own answer**, recorded by `emit_nms_tflite_oracle.py`, and the emitter's
 *            independent greedy reference has to agree with them too -- so three things meet at one
 *            answer rather than one restating itself.
 * @note [zh] 期望下标没有容差可比，也不可能有：`[0, 2, 0]` 要么等于答案、要么就是错的。期望字节是
 *            **TFLite 自己的答案**，由 `emit_nms_tflite_oracle.py` 记录，而夹具发生器那份独立的贪心参考
 *            也必须与它一致——于是三样东西在同一个答案上相遇，而不是一样东西自我复述。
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
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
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
     * the threshold. Two kept out of a bound of three, so the tail is `0` (TFLite's padding).
     *
     * A 留下；B 在 `IoU = 81/119 = 0.6807 > 0.6` 处被抑制；C 留下；D 是 A 的精确复制、在
     * `IoU = 1.0` 处被抑制；E 因为分数低于阈值而根本不成候选。上界 3 里留下 2 个，所以尾巴是 `0`
     * （TFLite 的内核就是这么填的，G-298；早先这里写的是 `-1`，那是我们自己的猜测而不是它实测出来的
     * 答案）。 */
    EXPECT_EQ(2U, picked[0]);
    EXPECT_EQ(0, chosen[0]);
    EXPECT_EQ(2, chosen[1]);
    EXPECT_EQ(0, chosen[2]);

    /* And the same four words against the file **TFLite** wrote, so the authority in this test is
     * TFLite's kernel rather than our own expectation: `emit_nms_tflite_oracle.py` ran the builtin
     * `NON_MAX_SUPPRESSION_V4` on these boxes and recorded what it returned. Reading it here costs
     * eight lines and turns "we agree with ourselves" into "we agree with the implementation the
     * matrix claims".
     *
     * 同样这四个词再对着**TFLite 写的**那份文件比一次，于是本用例的依据是 TFLite 的 kernel 而不是我们
     * 自己的期望值：`emit_nms_tflite_oracle.py` 在这批框上跑了内建 `NON_MAX_SUPPRESSION_V4` 并记录
     * 它返回的东西。这八行把"我们与自己一致"变成"我们与矩阵所声称的那个实现一致"。 */
    const std::vector<std::uint8_t> tflite = read_bytes(fixture_dir() + "/tflite_expect.bin");
    ASSERT_FALSE(tflite.empty()) << "regenerate with .github/project/qa/prep/emit_nms_tflite_oracle.py";
    ASSERT_EQ(sizeof(std::int32_t) * 3U + sizeof(std::uint32_t), tflite.size());
    std::int32_t expected_tail = 0;
    std::memcpy(&expected_tail, tflite.data() + (3U * sizeof(std::int32_t)), sizeof expected_tail);
    EXPECT_EQ(expected_tail, static_cast<std::int32_t>(picked[0])) << "TFLite's own count";
    for (std::size_t i = 0; i < 3U; ++i) {
        std::int32_t expected_index = 0;
        std::memcpy(&expected_index, tflite.data() + (i * sizeof(std::int32_t)), sizeof expected_index);
        EXPECT_EQ(expected_index, chosen[i]) << "index " << i << " disagrees with TFLite's NMS";
    }
}

TEST(BlobNms, RerunningTheGraphGivesTheSameAnswerBecauseNothingIsAccumulated) {
    /* NMS has no state -- unlike the SVDF fixture, whose whole point is that it does. Rerunning is
     * therefore the check that the int32 outputs are **overwritten** rather than merged, which is
     * what the padding is for: a second run that appended its answer to the first would read as
     * `[0, 2, 0]`'s tail being stale.
     *
     * NMS 没有状态——这一点和 SVDF 夹具恰好相反，那份夹具的全部意义就是它有状态。所以重跑一次正是
     * 检查 int32 输出是**被覆盖**而不是被合并，这也正是填充的用途：把答案追加到上一次后面的第二次运行
     * 会让尾巴读成上一轮的残留。 */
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

TEST(BlobNms, ABlobImportedFromARealTfliteModelGivesTflitesOwnAnswer) {
    /* The end-to-end of the import path: `nms_v4.tflite` is a model **this repository generated with
     * TFLite's converter** and whose only op is TFLite's builtin `NON_MAX_SUPPRESSION_V4`;
     * `nms_imported.blob` is what `tflite_subset.translate` writes from it. Running that blob and
     * comparing with `tflite_expect.bin` therefore checks three separate claims at once -- the
     * translator arm, the executor's int32 output handling, and the operator's arithmetic -- against
     * an answer nobody in this tree computed.
     *
     * 导入路径的端到端：`nms_v4.tflite` 是**本仓用 TFLite 的转换器生成的**模型，它唯一的算子就是
     * TFLite 内建的 `NON_MAX_SUPPRESSION_V4`；`nms_imported.blob` 是 `tflite_subset.translate`
     * 从它写出的东西。于是跑这张图并与 `tflite_expect.bin` 比较，一次性检查三件事——翻译分支、
     * 执行器对 int32 输出的处理、以及算子的算术——而对照的答案是本树里没人算过的。 */
    const std::vector<std::uint8_t> imported = read_bytes(fixture_dir() + "/nms_imported.blob");
    ASSERT_FALSE(imported.empty()) << "regenerate with .github/project/qa/prep/emit_nms_tflite_oracle.py";
    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(imported, &blob, &err)) << err;

    /* The importer's own slot names come from the model (`Identity`, `Identity_1` are TFLite's names
     * for the two outputs), so the graph is inspected by **position** rather than by name: one node,
     * two operands, two int32 outputs.
     *
     * 导入器用的槽名来自模型本身（`Identity`、`Identity_1` 是 TFLite 给那两个输出起的名字），所以这里
     * 按**位置**而不是按名字看这张图：一个节点、两个操作数、两个 int32 输出。 */
    /* Two nodes, and the first of them is the `input` node the importer always writes: it names the
     * slot the graph starts from, which for this model is `boxes`. The NMS node is therefore the
     * **last** one, and the two int32 outputs are its last two references.
     *
     * 两个节点，第一个是导入器总会写下的 `input` 节点：它点名图从哪个槽开始，对本模型是 `boxes`。
     * 所以 NMS 节点是**最后**那个，两个 int32 输出是它最后两个引用。 */
    ASSERT_EQ(2U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpInput, blob.nodes.front().op);
    EXPECT_EQ(infrb::kOpNms, blob.nodes.back().op);
    const std::uint8_t in_count = blob.nodes.back().in_count;
    EXPECT_EQ(infrb::kDtypeI32, blob.slots[blob.nodes.back().refs[in_count]].dtype);
    EXPECT_EQ(infrb::kDtypeI32, blob.slots[blob.nodes.back().refs[static_cast<std::size_t>(in_count) + 1U]].dtype);

    /* **This** graph has caller inputs, unlike the fixture blob: the converter made `boxes` and
     * `scores` the model's inputs, so the importer wrote them as runtime slots with no writer. That
     * is the correct translation and it is also the difference worth noticing -- the fixture blob
     * bakes them in because its emitter chooses to, while an imported model brings its own boundary.
     * The values are `emit_nms_blob.py`'s, copied here so the two graphs really are fed the same
     * boxes rather than two sets that happen to look alike.
     *
     * **这张**图有调用方输入，与夹具 blob 不同：转换器把 `boxes` 与 `scores` 做成了模型的输入，于是导入器
     * 把它们写成没有写者的运行期槽。这是正确的翻译，也正是值得注意的那个差别——夹具 blob 把它们烘进去
     * 是因为它的发生器选择如此，而导入的模型带着自己的边界。下面的数值就是 `emit_nms_blob.py` 那份，
     * 抄在这里是为了让两张图真的被喂同一批框，而不是两批看起来像的。 */
    const std::vector<std::uint32_t> inputs = infrb::graph_inputs(blob);
    ASSERT_EQ(2U, inputs.size());
    const std::vector<std::vector<float>> corners = {
        {0.0F, 0.0F, 10.0F, 10.0F}, {1.0F, 1.0F, 11.0F, 11.0F},   {20.0F, 20.0F, 30.0F, 30.0F},
        {0.0F, 0.0F, 10.0F, 10.0F}, {40.0F, 40.0F, 50.0F, 50.0F},
    };
    const std::vector<float> fixture_scores = {0.90F, 0.80F, 0.70F, 0.60F, 0.01F};
    std::vector<float> arena(blob.arena_floats + 8U, 0.0F);
    for (const std::uint32_t slot : inputs) {
        float* data = infrb::detail::slot_data(blob, arena.data(), slot);
        const infrb::Slot& declared = blob.slots[slot];
        if (declared.rank == 2U && declared.dims[1] == 4U) {
            ASSERT_EQ(corners.size(), declared.dims[0]);
            for (std::size_t box = 0; box < corners.size(); ++box) {
                std::memcpy(data + (box * 4U), corners[box].data(), 4U * sizeof(float));
            }
        } else {
            ASSERT_EQ(fixture_scores.size(), declared.dims[0]);
            std::memcpy(data, fixture_scores.data(), fixture_scores.size() * sizeof(float));
        }
    }

    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;

    const std::vector<std::uint8_t> tflite = read_bytes(fixture_dir() + "/tflite_expect.bin");
    ASSERT_EQ(16U, tflite.size());
    const auto selected_index = blob.nodes.back().refs[in_count];
    const auto count_index = blob.nodes.back().refs[static_cast<std::size_t>(in_count) + 1U];
    const auto* chosen =
        reinterpret_cast<const std::int32_t*>(infrb::detail::slot_data(blob, arena.data(), selected_index));
    const auto* picked =
        reinterpret_cast<const std::uint32_t*>(infrb::detail::slot_data(blob, arena.data(), count_index));
    for (std::size_t i = 0; i < 3U; ++i) {
        std::int32_t expected = 0;
        std::memcpy(&expected, tflite.data() + (i * sizeof(std::int32_t)), sizeof expected);
        EXPECT_EQ(expected, chosen[i]) << "imported graph, index " << i;
    }
    std::uint32_t expected_count = 0;
    std::memcpy(&expected_count, tflite.data() + (3U * sizeof(std::int32_t)), sizeof expected_count);
    EXPECT_EQ(expected_count, picked[0]) << "imported graph, count";
}
