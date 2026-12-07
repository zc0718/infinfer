// Conan::ImportStart
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] The same decoder as `graph_blob_minimind.cpp`, with its seven in-block matrices
 *            stored as **per-channel int8** and dequantised by a boundary node before each `fc`.
 * @brief [zh] 与 `graph_blob_minimind.cpp` 同一个解码器，但块内 7 个矩阵以 **per-channel
 *            int8** 存储，并在每个 `fc` 之前由一个边界节点反量化。
 * @note [en] What this file is for (P4.10 A2, ruling §4.3):
 *            1. the blob vocabulary can **say** "these weights are per-channel int8, the
 *               activations are fp32", through the two boundary operators ADR-011 added;
 *            2. the reader resolves the per-channel table row by row -- a record read with one
 *               scale for the whole matrix still produces plausible logits, so only a reference
 *               computed from the very bytes in the blob can catch it;
 *            3. the quantisation gap of this fixture is inside the cap measured **before** the
 *               implementation existed, and the danger zone (margin < 2x noise) stays empty.
 * @note [zh] 本文件的三个用途（P4.10 A2，裁定包 §4.3）：① blob 词汇表能否**说出**"这些权重是
 *            per-channel int8、激活是 fp32"，经由 ADR-011 加的两个边界算子；② 读取器是否逐行
 *            解析逐通道表——整张矩阵用一个 scale 去读仍然产出看起来合理的 logits，所以只有
 *            "从 blob 里那些字节算出来的参考"才抓得住它；③ 本夹具的量化差距是否落在**实现存在
 *            之前**量出的上限内，且危险区（margin < 2x noise）保持为空。
 * @note [en] **Not** a claim about accuracy, and not a claim about speed: the arithmetic after the
 *            boundary node is still fp32. What is smaller is the bytes at rest (`13,468 B` against
 *            the fp32 fixture's `18,860 B`). See ruling §4.4 for what may be said publicly.
 * @note [zh] **不是**精度主张，也不是速度主张：边界节点之后的算术仍是 fp32。变小的是**静态**字节
 *            （`13,468 B`，fp32 夹具是 `18,860 B`）。对外能说什么见裁定包 §4.4。
 * @since 0.1.0
 */

namespace {

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/minimind_q8"; }

std::string fp32_fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/minimind_blob_nano"; }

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

/* The seven matrices the fixture quantises, by the slot names the emitter gave them.
 *
 * 夹具量化的 7 个矩阵，按发射器给它们的槽名。 */
const char* const kQuantisedSlots[] = {"w_q_q", "w_k_q", "w_v_q", "w_o_q", "w_g_q", "w_u_q", "w_d_q"};

/* The gap this fixture's own quantisation produces, measured **before** the implementation
 * existed (`emit_minimind_q8_blob.py --measure`, 2026-12-07):
 *
 *   max|d| 3.244e-4   rel L2 (centred) 1.326e-3   top-1 3/3   最小 margin/noise 351.7x
 *
 * The two caps below are that measurement with ~50% headroom, and they are regression caps
 * rather than a quality claim: a fixture whose quantisation got worse still passes "the reader
 * agrees with its reference" while failing this, which is exactly the distinction worth keeping.
 *
 * 本夹具自身量化产生的差距，在实现存在**之前**量得（`emit_minimind_q8_blob.py --measure`，
 * 2026-12-07）：max|d| 3.244e-4、rel L2（去心）1.326e-3、top-1 3/3、最小 margin/noise
 * 351.7x。下面两个上限就是那次测量加约 50% 余量，它们是**回归上限**而不是质量主张：一个量化
 * 变差了的夹具仍然能通过"读取器与自己的参考一致"，却会在这里失败——这正是值得保留的区分。
 */
constexpr double kQuantisedMaxAbs = 5e-4;
constexpr double kQuantisedRelL2 = 2e-3;

} // namespace

TEST(GraphBlobMinimindQ8, TheReaderReproducesTheBlobOwnQuantisedWeights) {
    const std::vector<std::uint8_t> blob_bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::vector<float> expected = read_floats(fixture_dir() + "/expect.f32");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_FALSE(expected.empty());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;

    /* The shape: the fp32 fixture's 25 nodes plus one `dequantize` per quantised matrix.
     *
     * 形状：fp32 夹具的 25 个节点，加上每个量化矩阵一个 `dequantize`。 */
    EXPECT_EQ(32U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpEmbedding, blob.nodes.front().op);
    EXPECT_EQ(infrb::kOpFc, blob.nodes.back().op);

    std::uint32_t dequantising = 0U;
    for (const auto& node : blob.nodes) {
        if (node.op == infrb::kOpDequantize) {
            ++dequantising;
        }
    }
    EXPECT_EQ(7U, dequantising) << "one boundary node per quantised matrix, no more";

    std::vector<float> arena(blob.arena_floats, 0.0F);
    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const std::vector<std::uint32_t> leaves = infrb::output_slots(blob);
    ASSERT_EQ(1U, leaves.size());
    const std::vector<float> produced(arena.data() + blob.slots[leaves[0]].arena,
                                      arena.data() + blob.slots[leaves[0]].arena + expected.size());

    double worst = 0.0;
    for (std::size_t i = 0U; i < expected.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(expected[i]) - produced[i]));
        ASSERT_NEAR(expected[i], produced[i], 1e-6) << "logit " << i;
    }
    RecordProperty("logits_max_abs_diff", brief(worst));
}

TEST(GraphBlobMinimindQ8, OnlyTheSevenInBlockMatricesAreQuantised) {
    /* The scope lock, as a check that reads the records: `embed_tokens` and `lm_head` are the same
     * tensor in this model (`tie_word_embeddings`), so quantising them would move both ends of the
     * network at once and the fixture would stop being an experiment about weights.
     *
     * 范围锁，写成一条读记录的检查：本模型里 `embed_tokens` 与 `lm_head` 是同一个张量
     * （`tie_word_embeddings`），量化它们等于同时挪动网络两端，夹具也就不再是关于权重的实验。 */
    const std::vector<std::uint8_t> blob_bytes = read_bytes(fixture_dir() + "/model.blob");
    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;

    for (const char* name : kQuantisedSlots) {
        const infrb::Slot* slot = by_name(blob, name);
        ASSERT_NE(nullptr, slot) << name;
        EXPECT_EQ(infrb::kDtypeI8, slot->dtype) << name << " must be stored as int8";
        EXPECT_EQ(2U, static_cast<unsigned>(slot->quant_kind)) << name << " must be per-channel";
        EXPECT_EQ(slot->dims[0], slot->scale_count)
            << name << " needs one scale per output row, not one per element";
    }

    const infrb::Slot* embedded = by_name(blob, "emb_tok");
    const infrb::Slot* head = by_name(blob, "lm_head");
    ASSERT_NE(nullptr, embedded);
    ASSERT_NE(nullptr, head);
    EXPECT_EQ(infrb::kDtypeF32, embedded->dtype) << "the tied embedding stays fp32";
    EXPECT_EQ(infrb::kDtypeF32, head->dtype) << "the tied head stays fp32";
    EXPECT_EQ(0U, static_cast<unsigned>(embedded->quant_kind));
    EXPECT_EQ(0U, static_cast<unsigned>(head->quant_kind));

    /* The scales are the fixture's, not a placeholder: a table of ones would make every `fc` read
     * the raw codes as if they were the weights, which is the failure mode a "does it run" test
     * would happily call a pass.
     *
     * 这些 scale 是夹具自己的，不是占位值：一张全 1 的表会让每个 `fc` 把裸码当成权重读，而这正是
     * "能跑就算过"的测试会欣然判为通过的那种失败。 */
    const infrb::Slot* weight = by_name(blob, "w_d_q");
    ASSERT_NE(nullptr, weight);
    ASSERT_NE(0U, weight->scale_count);
    double maximum = 0.0;
    double minimum = 1e30;
    for (std::uint32_t i = 0U; i < weight->scale_count; ++i) {
        float scale = 0.0F;
        std::memcpy(&scale, blob.bytes.data() + weight->scales_at + (sizeof(float) * i), sizeof(scale));
        maximum = std::max(maximum, static_cast<double>(scale));
        minimum = std::min(minimum, static_cast<double>(scale));
    }
    EXPECT_GT(minimum, 0.0) << "a non-positive scale is refused by the body";
    EXPECT_LT(maximum, 1e-3) << "the fixture's weights are not unit-scaled";
}

TEST(GraphBlobMinimindQ8, TheQuantisedDecoderStaysInsideTheMeasuredGapAndOutOfTheDangerZone) {
    /* P4.10 A2's first criterion, and it is judged the way the ruling says: the **danger zone** is
     * the primary quantity (a position whose argmax margin is smaller than twice the quantisation
     * noise is a position whose answer the quantisation could have decided), top-1 agreement is
     * the auxiliary one, and the two numeric caps are regression bounds measured beforehand.
     *
     * P4.10 A2 的第一条判据，按裁定包规定的方式判：**危险区**是主量（argmax 余量小于量化噪声
     * 两倍的位置，就是量化可能决定了答案的位置），top-1 是辅量，两个数值上限是事先量出的回归
     * 边界。
     */
    const std::vector<float> exact = read_floats(fp32_fixture_dir() + "/expect.f32");
    const std::vector<float> quantised = read_floats(fixture_dir() + "/expect.f32");
    ASSERT_EQ(exact.size(), quantised.size());
    ASSERT_FALSE(exact.empty());

    const std::size_t vocabulary = 32U;
    ASSERT_EQ(0U, exact.size() % vocabulary);
    const std::size_t positions = exact.size() / vocabulary;

    double worst = 0.0;
    double centred = 0.0;
    double mean = 0.0;
    for (float value : exact) {
        mean += static_cast<double>(value);
    }
    mean /= static_cast<double>(exact.size());
    for (std::size_t i = 0U; i < exact.size(); ++i) {
        const double delta = static_cast<double>(quantised[i]) - exact[i];
        worst = std::max(worst, std::fabs(delta));
        centred += delta * delta;
    }
    double spread = 0.0;
    for (float value : exact) {
        const double delta = static_cast<double>(value) - mean;
        spread += delta * delta;
    }
    const double relative = std::sqrt(centred / spread);
    EXPECT_LT(worst, kQuantisedMaxAbs) << "max|d| moved past the measured cap";
    EXPECT_LT(relative, kQuantisedRelL2) << "rel L2 moved past the measured cap";

    std::size_t agreed = 0U;
    std::size_t dangerous = 0U;
    double tightest = 1e30;
    for (std::size_t row = 0U; row < positions; ++row) {
        const float* base = exact.data() + (row * vocabulary);
        const float* shifted = quantised.data() + (row * vocabulary);
        const auto best = static_cast<std::size_t>(std::max_element(base, base + vocabulary) - base);
        const auto other = static_cast<std::size_t>(std::max_element(shifted, shifted + vocabulary) - shifted);
        agreed += (best == other) ? 1U : 0U;
        std::vector<float> ordered(base, base + vocabulary);
        std::sort(ordered.begin(), ordered.end());
        const double margin = static_cast<double>(ordered[vocabulary - 1U]) - ordered[vocabulary - 2U];
        double noise = 0.0;
        for (std::size_t i = 0U; i < vocabulary; ++i) {
            noise = std::max(noise, std::fabs(static_cast<double>(shifted[i]) - base[i]));
        }
        const double ratio = margin / std::max(noise, 1e-12);
        tightest = std::min(tightest, ratio);
        EXPECT_GE(ratio, 2.0) << "position " << row << " is inside the danger zone: margin " << brief(margin)
                              << " against noise " << brief(noise);
        dangerous += (ratio < 2.0) ? 1U : 0U;
    }
    EXPECT_EQ(0U, dangerous);
    EXPECT_EQ(positions, agreed) << "top-1 agreement, the auxiliary criterion";
    RecordProperty("quantised_max_abs_diff", brief(worst));
    RecordProperty("quantised_rel_l2", brief(relative));
    RecordProperty("tightest_margin_over_noise", brief(tightest));
}
