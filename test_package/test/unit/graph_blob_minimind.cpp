// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] A whole decoder -- embedding, two transformer blocks, RMSNorm, RoPE, attention and
 *            the head projection -- decoded out of **one** blob, and its logits compared against
 *            the model that produced the weights.
 * @brief [zh] 一整个解码器——嵌入、两个 transformer 块、RMSNorm、RoPE、注意力与输出投影——从
 *            **一张** blob 里解出来，其 logits 对着产出这些权重的那个模型比。
 * @note [en] What this adds to `Minimind.OneForwardMatchesTheModelThatProducedIt`. That test drives
 *            `src/runtime/` from C++ with the shapes written by hand, so it proves the operators.
 *            This one hands the same arithmetic to the **blob reader**, which derives every shape
 *            from the slot records and every operand from a reference index -- so it proves the
 *            *vocabulary*: that a decoder can be said in it at all, and that the words mean the
 *            same thing to a reader as they do here.
 * @note [zh] 它比 `Minimind.OneForwardMatchesTheModelThatProducedIt` 多证明什么。那条用例用 C++
 *            手写形状去驱动 `src/runtime/`，于是它证明的是**算子**。这一条把同样的算术交给
 *            **blob 读取器**，它的形状全部由槽记录推出、操作数全部由引用下标取出——所以它证明
 *            的是**词汇表**：一个解码器能不能被它说出来，以及这些词对一个读取器是否与在这里
 *            同义。
 * @note [en] The tolerance is the same `1e-6` the hand-written harness measured, and it is not a
 *            wider one on purpose: the two paths differ only in who computes `rows` and where the
 *            operands come from, so the numbers should land inside the same fp32 rounding that
 *            6e-8 measurement described.
 * @note [zh] 容差与手写台架量出来的 `1e-6` 相同，而刻意没有放宽：两条路径的差别只在"谁算
 *            `rows`"和"操作数从哪来"，所以数字应当落在 6e-8 那次测量所描述的同一段 fp32 舍入
 *            里。
 * @since 0.1.0
 */

namespace {

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/minimind_blob"; }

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

/* Three significant digits: six decimals prints `0.000000` for everything under half a
 * micro-unit, which reads like "exact" and hides whether the margin is 6e-8 or 4e-7.
 *
 * 三位有效数字：六位小数会把半个微单位以下的一切都印成 `0.000000`，读起来像"精确相等"，看不出余量
 * 是 6e-8 还是 4e-7。 */
std::string brief(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.3g", value);
    return std::string(buffer);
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

TEST(GraphBlobMinimind, OneBlobDecodesTheWholeDecoderToTheModelsOwnLogits) {
    const std::vector<std::uint8_t> blob_bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::vector<float> expected = read_floats(fixture_dir() + "/expect.f32");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_FALSE(expected.empty());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;

    /* The shape of the graph, so that a generator that quietly dropped a block fails here rather
     * than producing a smaller model that still runs: one embedding, twenty-two nodes per block,
     * and two at the end.
     *
     * 图的形状，于是悄悄漏掉一个块的生成器在这里失败，而不是产出一个照样能跑的更小的模型：
     * 一个嵌入、每块二十二个节点、末尾两个。 */
    EXPECT_EQ(47U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpEmbedding, blob.nodes.front().op);
    EXPECT_EQ(infrb::kOpFc, blob.nodes.back().op);
    EXPECT_EQ(1, static_cast<int>(blob.nodes.back().out_count)) << "the leaf is one tensor";

    /* Nothing comes from the caller: every operand is a constant, tokens included. That is the
     * claim this fixture is built on, and `input_slot` returning "none" is how it is stated.
     *
     * 没有任何东西来自调用方：每个操作数都是常量，词也是。这就是这份夹具赖以成立的主张，而
     * `input_slot` 返回"没有"正是它的说法。 */
    EXPECT_EQ(infrb::kNoSlot, infrb::input_slot(blob));

    /* Exactly one int32 slot, and it is the token list: the index channel is the only place this
     * format relaxes away from fp32, and a second one would mean something else got widened.
     *
     * 恰好一个 int32 槽，而且就是那张词表：下标通道是这套格式唯一离开 fp32 的地方，出现第二
     * 个就说明别的东西也被放宽了。 */
    std::uint32_t int32_slots = 0U;
    for (const auto& slot : blob.slots) {
        if (slot.dtype == infrb::kDtypeI32) {
            ++int32_slots;
            EXPECT_EQ("tok", slot.name) << "only the token list may be int32";
        }
    }
    EXPECT_EQ(1U, int32_slots);

    /* G-280, stated as a check that reads the record: the query projection's output is declared
     * rank-3, so the head-dimension normalisation reads it directly and no reshape operator was
     * needed. If a future change made the operators rank-strict, this declaration is what would
     * stop being legal, and the failure would point at it.
     *
     * G-280，写成一条读记录的检查：查询投影的输出声明成 rank-3，于是头维归一化直接读它、不必
     * 新增 reshape 算子。若将来有改动让算子开始校验 rank，这个声明会第一个变得不合法，而失败
     * 会指向它。 */
    const infrb::Slot* q0 = by_name(blob, "q0");
    ASSERT_NE(nullptr, q0);
    EXPECT_EQ(3U, q0->rank) << "the projection is declared in the orientation rms_norm reads";
    EXPECT_EQ(8U, q0->dims[2]) << "the last axis is the head dimension";

    std::vector<float> arena(blob.arena_floats, 0.0F);
    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const std::vector<std::uint32_t> leaves = infrb::output_slots(blob);
    ASSERT_EQ(1U, leaves.size());
    const infrb::Slot& leaf = blob.slots[leaves[0]];
    ASSERT_EQ(expected.size(), infrb::detail::slot_floats(leaf));
    const float* produced = arena.data() + leaf.arena;

    double worst = 0.0;
    for (std::size_t i = 0U; i < expected.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(expected[i]) - produced[i]));
        ASSERT_NEAR(expected[i], produced[i], 1e-6) << "logit " << i;
    }
    /* The margin is recorded rather than just asserted: a number that stays at 6e-8 says the two
     * paths agree to fp32 rounding, while a number that drifts up to 9e-7 says something changed
     * and the tolerance is now hiding it.
     *
     * 余量是被记录下来的，而不只是被断言的：一直停在 6e-8 说明两条路径的差别只是 fp32 舍入，
     * 而漂到 9e-7 说明有东西变了、现在是容差在遮它。 */
    RecordProperty("logits_max_abs_diff", brief(worst));
}

TEST(GraphBlobMinimind, EveryBlockIntermediateNamesWhereTheBlobPathDisagrees) {
    /* The whole-net test above says "the logits are wrong"; this one says **where they start to
     * be wrong**. The fixture dumped what each block produced, and every one of those tensors has
     * a runtime slot of the same name in the blob, so comparing them is a bisection that costs one
     * run instead of twenty.
     *
     * 上面那条整网用例说"logits 错了"；这一条说**从哪里开始错的**。夹具转储了每个块产出的
     * 东西，而其中每一个张量在 blob 里都有一个同名运行期槽，于是把它们逐个比一遍，就是一次
     * 运行替代二十次的二分。
     *
     * It lives in the test rather than in the generator because the generator has no operators: the
     * blob's own bytes can be checked in Python, but "does this graph compute the model" can only
     * be answered by running it.
     *
     * 它长在用例里而不是生成器里，因为生成器没有算子：blob 的字节可以在 Python 里检查，但
     * "这张图算不算得出这个模型"只有跑一遍才能回答。 */
    const std::vector<std::uint8_t> blob_bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::string source_dir = std::string(RESOURCES_PATH) + "/kat/minimind_tiny";
    std::vector<std::uint8_t> source_bytes = read_bytes(source_dir + "/fixture.bin");
    ASSERT_FALSE(source_bytes.empty());

    struct entry {
        std::string slot;
        std::string array;
    };
    const std::vector<entry> pairs = {
        {"h_in", "embedded"},          {"nrm0", "layer0_normed"},  {"q0", "layer0_q_raw"},   {"qn0", "layer0_q_normed"},
        {"qh0", "layer0_sdpa_q"},      {"at0", "layer0_sdpa_out"}, {"ctx0", "layer0_o_in"},  {"prj0", "layer0_attn"},
        {"pn0", "layer0_post_normed"}, {"mlp0", "layer0_mlp"},     {"h0", "layer0_out"},     {"nrm1", "layer1_normed"},
        {"q1", "layer1_q_raw"},        {"qn1", "layer1_q_normed"}, {"qh1", "layer1_sdpa_q"}, {"at1", "layer1_sdpa_out"},
        {"ctx1", "layer1_o_in"},       {"prj1", "layer1_attn"},    {"mlp1", "layer1_mlp"},   {"h1", "layer1_out"},
        {"fin", "final_norm"},         {"logits", "logits"},
    };

    /* The manifest is the index into `fixture.bin`; only `f32` entries with a slot name are read.
     *
     * 清单是 `fixture.bin` 的索引；只读有同名槽的 `f32` 条目。 */
    std::ifstream manifest(source_dir + "/manifest.tsv");
    ASSERT_TRUE(manifest.good());
    std::map<std::string, std::pair<std::size_t, std::size_t>> where;
    std::string line;
    while (std::getline(manifest, line)) {
        std::istringstream row(line);
        std::string name;
        std::string kind;
        std::string dtype;
        std::size_t rows = 0U;
        std::size_t cols = 0U;
        std::size_t offset = 0U;
        if (!(row >> name >> kind >> rows >> cols >> offset >> dtype)) {
            continue;
        }
        if (dtype == "f32") {
            where[name] = {offset, rows * cols};
        }
    }

    /* Every runtime slot is made **persistent** in a copy of the bytes before parsing. The
     * planner recycles dead lanes -- that is what makes the arena small enough for a
     * microcontroller -- so after a normal run only the leaf still holds its own value. The first
     * version of this test compared the intermediates anyway and reported all twenty-one pairs as
     * wrong, which is a statement about the instrument, not about the graph.
     *
     * 解析前把一份字节副本里每个运行期槽都改成**持久**。规划器会复用死掉的通道——正是这一点让
     * arena 小到能进单片机——所以正常跑完之后只有叶子还留着自己的值。本用例的第一版照原样比较
     * 中间量，报出二十一对全错，那是关于仪器的陈述，不是关于图的。
     *
     * With the flag set, no lane is ever handed to a later buffer, so every slot still holds what
     * its own node wrote and a disagreement names the node.
     *
     * 打上这个标志后，没有任何通道会被交给后面的缓冲区，于是每个槽都还留着它自己那个节点写下的
     * 东西，而不一致就能点名到节点。 */
    std::vector<std::uint8_t> padded = blob_bytes;
    {
        const std::size_t node_count =
            static_cast<std::size_t>(padded[12]) | (static_cast<std::size_t>(padded[13]) << 8U) |
            (static_cast<std::size_t>(padded[14]) << 16U) | (static_cast<std::size_t>(padded[15]) << 24U);
        const std::size_t slot_count =
            static_cast<std::size_t>(padded[16]) | (static_cast<std::size_t>(padded[17]) << 8U) |
            (static_cast<std::size_t>(padded[18]) << 16U) | (static_cast<std::size_t>(padded[19]) << 24U);
        std::size_t offset = 24U + (84U * node_count);
        for (std::size_t i = 0U; i < slot_count; ++i) {
            ASSERT_LE(offset + 60U, padded.size());
            const std::uint32_t byte_len = static_cast<std::uint32_t>(padded[offset + 40U]) |
                                           (static_cast<std::uint32_t>(padded[offset + 41U]) << 8U) |
                                           (static_cast<std::uint32_t>(padded[offset + 42U]) << 16U) |
                                           (static_cast<std::uint32_t>(padded[offset + 43U]) << 24U);
            const std::uint32_t scales = static_cast<std::uint32_t>(padded[offset + 56U]) |
                                         (static_cast<std::uint32_t>(padded[offset + 57U]) << 8U) |
                                         (static_cast<std::uint32_t>(padded[offset + 58U]) << 16U) |
                                         (static_cast<std::uint32_t>(padded[offset + 59U]) << 24U);
            padded[offset + 45U] = static_cast<std::uint8_t>(padded[offset + 45U] | 1U);
            offset += 60U + byte_len + (4U * scales);
        }
        ASSERT_EQ(padded.size(), offset) << "the slot walk did not land on the end of the blob";
    }

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(padded, &blob, &err)) << err;
    std::vector<float> arena(blob.arena_floats, 0.0F);
    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;

    std::string first_offender;
    double first_worst = 0.0;
    for (const entry& pair : pairs) {
        const infrb::Slot* slot = by_name(blob, pair.slot);
        ASSERT_NE(nullptr, slot) << pair.slot;
        const auto at = where.find(pair.array);
        ASSERT_NE(where.end(), at) << pair.array;
        const std::size_t count = at->second.second;
        ASSERT_EQ(count, infrb::detail::slot_floats(*slot)) << pair.slot << " vs " << pair.array;
        double worst = 0.0;
        for (std::size_t i = 0U; i < count; ++i) {
            float expected = 0.0F;
            std::memcpy(&expected, source_bytes.data() + at->second.first + (i * sizeof(float)), sizeof(float));
            const float produced = arena.data()[slot->arena + i];
            worst = std::max(worst, std::fabs(static_cast<double>(expected) - produced));
        }
        RecordProperty(pair.slot + "_vs_" + pair.array, brief(worst));
        if (first_offender.empty() && worst > 1e-6) {
            first_offender = pair.slot;
            first_worst = worst;
        }
        EXPECT_LE(worst, 1e-6) << pair.slot << " vs " << pair.array;
    }
    /* Named once, at the end, so the failure message says which tensor is the first one that
     * disagrees -- the property names alone are easy to skim past.
     *
     * 最后统一报一次，于是失败信息直接说"第一个不一致的张量是哪个"——只靠属性名容易被一眼
     * 扫过去。 */
    EXPECT_TRUE(first_offender.empty()) << "the first tensor that disagrees is " << first_offender << " (worst "
                                        << first_worst << ")";
}

TEST(GraphBlobMinimind, DecodeStepsOverACacheEqualThePassTheyPrefix) {
    /* The second shape a decoder runs in: one token per step, each rotating from its own row of the
     * RoPE tables and appending to a persistent key/value cache. Three steps, and every row must
     * equal the prompt pass's row for the same position -- which is the statement `kvdecode` makes
     * about one attention op, made here about two whole transformer blocks.
     *
     * 解码器实际运行的第二种形状：每步一个词，各自从 RoPE 表的那一行开始旋转并追加进一份持久的
     * 键/值缓存。三步，而每一行都必须等于整段在同一位置上的那一行——这正是 `kvdecode` 关于一个
     * 注意力算子下的断言，在这里落成关于两个完整 transformer 块的断言。
     *
     * Two fixtures, one model: the expectation in `minimind_decode` is the prompt pass's first three
     * rows, and this test also reads the prompt pass's own expectation to say so *between* the two
     * blobs rather than only against the model.
     *
     * 两份夹具、一个模型：`minimind_decode` 的期望值就是整段的前三行，而这条用例还读整段自己的
     * 期望值，于是那句话是在**两张 blob 之间**说的，而不只是对着模型说。 */
    const std::vector<std::uint8_t> blob_bytes = read_bytes(fixture_dir() + "/../minimind_decode/model.blob");
    const std::vector<float> expected = read_floats(fixture_dir() + "/../minimind_decode/expect.f32");
    const std::vector<float> pass = read_floats(fixture_dir() + "/expect.f32");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_EQ(3U * 64U, expected.size());
    ASSERT_EQ(6U * 64U, pass.size());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;
    /* Three steps of a block each, plus the gathering concats. Asserted rather than described: a
     * generator that emitted two steps would still produce a blob that runs and a leaf whose size
     * disagrees, which is a worse failure message than this one.
     *
     * 每步一个块的三步，加上收拢用的 concat。这是断言而不是描述：只发两步的生成器照样产出一张能跑
     * 的 blob，只是叶子尺寸对不上——那个失败信息比这一条差。 */
    EXPECT_EQ(143U, blob.nodes.size());
    std::uint32_t cache_nodes = 0U;
    std::set<std::uint32_t> positions;
    for (const auto& node : blob.nodes) {
        if (node.op == infrb::kOpAttentionCache) {
            ++cache_nodes;
            positions.insert(node.p[1]);
        }
    }
    EXPECT_EQ(6U, cache_nodes) << "two blocks times three steps";
    EXPECT_EQ(3U, positions.size()) << "each step must carry its own position";
    EXPECT_EQ(0U, *positions.begin());
    EXPECT_EQ(2U, *positions.rbegin());

    /* The caches belong to the graph, not to the caller, and a constant one is refused by both
     * readers -- the reason is in `kvdecode`: an operator writes them.
     *
     * 缓存属于图而不属于调用方，而常量缓存被两个读取器都拒绝——理由在 `kvdecode` 里：算子写它们。 */
    for (const char* name : {"ck0", "cv0", "ck1", "cv1"}) {
        const infrb::Slot* slot = by_name(blob, name);
        ASSERT_NE(nullptr, slot) << name;
        EXPECT_EQ(0U, slot->byte_len) << name << " carries a payload";
        EXPECT_NE(0U, slot->flags & 1U) << name << " is not flagged persistent";
        /* Three rows for three steps: the tightest cache a decoder can run with, so the last step
         * appends to the last row. A longer cache would leave the boundary -- the one place an
         * off-by-one in the append hides -- outside the test.
         *
         * 三行配三步：解码器能跑的最紧的缓存，于是最后一步追加到最后一行。缓存长一行，就把边界
         * ——追加里差一错误唯一藏身的地方——留在测试之外。 */
        EXPECT_EQ(3U, slot->dims[1]) << name << " is not the tight capacity";
    }
    EXPECT_EQ(infrb::kNoSlot, infrb::input_slot(blob)) << "the decode blob is closed too";

    std::vector<float> arena(blob.arena_floats, 0.0F);
    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const std::vector<std::uint32_t> leaves = infrb::output_slots(blob);
    ASSERT_EQ(1U, leaves.size());
    const float* produced = arena.data() + blob.slots[leaves[0]].arena;
    ASSERT_EQ(expected.size(), infrb::detail::slot_floats(blob.slots[leaves[0]]));
    for (std::size_t i = 0U; i < expected.size(); ++i) {
        ASSERT_NEAR(expected[i], produced[i], 1e-6) << "decode logit " << i;
    }

    /* The statement the library makes about itself, and it is **exact**: run the prompt blob here and
     * require the decode blob's three rows to equal its first three rows byte for byte. Both are this
     * library's own arithmetic on the same weights; a tolerance here would hide exactly the defect it
     * exists to catch (a cache row written at the wrong offset, a RoPE row off by one).
     *
     * Measured before it was asserted: with every slot pinned in both blobs, `nrm`/`q`/`qn`/`qr`/
     * `ctx`/`prj`/`pn`/`ga`/`mlp`/`h` are bit-identical between the two paths, and the attention
     * output is too once it is compared in the layout both shapes share. So the claim below is not a
     * hope -- it is what the arithmetic does.
     *
     * 本库关于自己的那条断言，而且是**精确**的：在这里把整段 blob 也跑一遍，要求解码 blob 的三行与
     * 它的前三行**逐字节**相等。两者都是本库自己的算术、同一份权重；在这里用容差，恰好会掩盖它专门
     * 要抓的缺陷（缓存行写错位置、RoPE 行差一）。
     *
     * 先量再断言：两张 blob 的所有槽都钉住后，`nrm`/`q`/`qn`/`qr`/`ctx`/`prj`/`pn`/`ga`/`mlp`/`h`
     * 两条路径逐位相同，注意力输出在两种形状共有的布局下也相同。所以下面这句话不是希望，是算术。 */
    std::vector<std::uint8_t> prompt_bytes = read_bytes(fixture_dir() + "/model.blob");
    infrb::Blob prompt_blob;
    ASSERT_TRUE(infrb::parse(prompt_bytes, &prompt_blob, &err)) << err;
    std::vector<float> prompt_arena(prompt_blob.arena_floats, 0.0F);
    alignas(8) std::uint8_t prompt_workspace_bytes[8192] = {};
    infr_workspace prompt_workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&prompt_workspace, prompt_workspace_bytes, sizeof(prompt_workspace_bytes)));
    ASSERT_TRUE(infrb::run(prompt_blob, prompt_arena.data(), prompt_arena.size(), &prompt_workspace, &err)) << err;
    const std::vector<std::uint32_t> prompt_leaves = infrb::output_slots(prompt_blob);
    ASSERT_EQ(1U, prompt_leaves.size());
    const float* prompt_rows = prompt_arena.data() + prompt_blob.slots[prompt_leaves[0]].arena;
    /* One ulp-level difference would mean the two paths order their arithmetic differently; zero is
     * what eight rounds of `kvdecode` said to expect, and it is what happens.
     *
     * 差一个 ulp 就说明两条路径的算术顺序不同；而零才是 `kvdecode` 八轮下来该期待的数，也确实如此。 */
    EXPECT_EQ(0, std::memcmp(prompt_rows, produced, expected.size() * sizeof(float)))
        << "a decode step is not bit-identical to the prompt row it repeats";
    double worst = 0.0;
    for (std::size_t i = 0U; i < expected.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(pass[i]) - produced[i]));
    }
    RecordProperty("decode_vs_torch", brief(worst));
    EXPECT_LE(worst, 1e-6) << "decode rows vs the model's own logits";
}

TEST(BlobMinimind, TheBlobAgreesWithLlamacppToWithinTheCriterionOfP64) {
    /* P6.4's criterion, executed: the same tiny model run twice -- once through this library's blob
     * path and once through **llama.cpp** -- with every one of the `6 x 64` logits inside `1e-5`.
     *
     * P6.4 的判据，被执行：同一个 tiny 模型跑两遍——一遍走本库的 blob 路径、一遍走 **llama.cpp**——
     * `6 x 64` 个 logits 全部落在 `1e-5` 之内。
     *
     * `llama_logits.f32` is llama.cpp's answer, produced by `.github/project/qa/prep/probe_gguf_logits.cpp`
     * against the GGUF that `emit_minimind_gguf.py` writes from this same fixture. CI needs no
     * llama.cpp: it reads the recorded bytes, which is the same arrangement the TFLite oracle uses.
     * Re-generate with `python3 .github/project/qa/prep/p64_oracle.py` on a machine that has one.
     *
     * `llama_logits.f32` 是 llama.cpp 的答案，由 `probe_gguf_logits.cpp` 对着 `emit_minimind_gguf.py`
     * 从同一份夹具写出的 GGUF 产生。CI 不需要 llama.cpp：它读入库的字节，与 TFLite 那个 oracle 是同一
     * 套安排。在有 llama.cpp 的机器上用 `p64_oracle.py` 重新生成。
     *
     * **Every row** is compared and not just the last: a decoder that gets the final position right
     * and the others wrong has a causal-mask defect, and the last row alone cannot see it.
     *
     * **每一行**都比，不只是最后一行：一个最后位置对、其余位置错的解码器，是因果掩码有缺陷，而只看最后
     * 一行看不见它。 */
    const std::vector<std::uint8_t> blob_bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::vector<float> llama = read_floats(fixture_dir() + "/../minimind_tiny/llama_logits.f32");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_FALSE(llama.empty()) << "the llama.cpp logits are committed next to the tiny fixture";

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;

    std::vector<float> arena(blob.arena_floats, 0.0F);
    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;

    const std::vector<std::uint32_t> leaves = infrb::output_slots(blob);
    ASSERT_EQ(1U, leaves.size());
    const infrb::Slot& leaf = blob.slots[leaves[0]];
    const float* produced = arena.data() + leaf.arena;
    const std::size_t count = infrb::detail::slot_floats(leaf);
    ASSERT_EQ(count, llama.size()) << "the two engines disagree about the shape of the answer";

    double worst = 0.0;
    std::size_t worst_at = 0U;
    for (std::size_t i = 0U; i < count; ++i) {
        const double gap = std::fabs(static_cast<double>(produced[i]) - llama[i]);
        if (gap > worst) {
            worst = gap;
            worst_at = i;
        }
    }
    /* `1e-5` is the criterion, and the measured number is printed so a value that creeps up toward
     * it is visible before it becomes a failure. P6.4 has no interest in a passing test that no
     * longer says anything about the margin.
     *
     * `1e-5` 是判据，而量到的数字会打印出来，于是朝它爬升的过程在变成失败之前就看得见。P6.4 不关心
     * 一个通过了、却不再说明任何余量的用例。 */
    std::printf("p6.4: max |blob - llama.cpp| = %.3e at index %zu of %zu\n", worst, worst_at, count);
    EXPECT_LT(worst, 1e-5) << "P6.4's criterion is 1e-5 on every row";
}
