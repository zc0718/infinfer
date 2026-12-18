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
 * @ingroup group_runtime
 * @file graph_blob_minimind_executor.cpp
 *
 * @brief [en] Whole decoder blobs run twice -- once through the test-side interpreter (`infrb`),
 *            once through the **library** decoder plus the graph executor -- and the two answers
 *            must be bit-identical.
 * @brief [zh] 整张解码器 blob 跑两遍——一遍过测试侧解释器（`infrb`），一遍过**库**解码器加图执行器
 *            ——两份答案必须逐位相同。
 * @note [en] This is P1-7's acceptance. §3.5 of `PLAN-IE-ABSORB-2026-12-11` found that
 *            `attention`, `attention_cache` and `rms_norm` were C APIs with matrix rows and no
 *            node, so a decoder could only run through the interpreter the customer does not
 *            have. The interpreter stays one of the two referees on purpose: if both paths went
 *            through the library there would be one implementation and nothing to compare.
 * @note [zh] 这是 P1-7 的验收。`PLAN-IE-ABSORB-2026-12-11` §3.5 发现 `attention`、
 *            `attention_cache`、`rms_norm` 一直是带矩阵行的 C API、却没有节点，于是解码器只能靠
 *            客户手里没有的解释器跑。解释器刻意留作两个裁判之一：两条路若都走库，就只剩一份实现、
 *            没有东西可比。
 * @note [en] The executor path goes through the public bridge `infr_blob_graph_plan` /
 *            `infr_blob_graph_build`: typed parameters, fused-activation lowering and the `fc`
 *            `(rows, cols)` view all come from the library, not from a test-side translator, so
 *            this comparison judges the path a customer actually calls.
 * @note [zh] 执行器那一路走公开桥 `infr_blob_graph_plan` / `infr_blob_graph_build`：定型参数、
 *            融合激活降级与 `fc` 的 `(rows, cols)` 视图都来自库，而不是测试侧的翻译器，所以这组
 *            对拍判的正是客户真正会调用的那条路。
 * @note [en] Both paths are pinned to the scalar tier **before either runs**: `infrb` looks its own
 *            elementwise rows up at the scalar tier explicitly, but the composed routines it calls
 *            (`infr_attention_f32`, `infr_rms_norm_f32`) dispatch through the tier policy -- a
 *            policy left at the platform default made the interpreter use the x86 rows, and the
 *            first run of this test differed by at most 1.19e-07 on 309 of 384 logits.
 * @note [zh] 两条路在**任何一方运行之前**都钉到 scalar 档：`infrb` 自己的逐元素行本来就显式按
 *            scalar 查，但它调用的组合例程（`infr_attention_f32`、`infr_rms_norm_f32`）按档位策略
 *            分派——策略留在平台默认会让解释器走 x86 行，而本用例第一次运行就有 384 个 logit 里的
 *            309 个相差至多 1.19e-07。
 * @since 0.1.0
 */

namespace {

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

/* The interpreter path: parse, plan, run, and read the declared leaf out of the arena. */
bool run_interpreter(const std::vector<std::uint8_t>& bytes, std::vector<float>* leaf_values, std::string* why) {
    infrb::Blob interpreted;
    if (!infrb::parse(bytes, &interpreted, why)) {
        return false;
    }
    std::vector<float> arena(interpreted.arena_floats, 0.0F);
    std::vector<std::uint8_t> scratch(1U << 20U, 0U);
    infr_workspace workspace{};
    if (infr_workspace_init(&workspace, scratch.data(), scratch.size()) != INFR_OK) {
        *why = "interpreter workspace init failed";
        return false;
    }
    if (!infrb::run(interpreted, arena.data(), arena.size(), &workspace, why)) {
        return false;
    }
    const std::vector<std::uint32_t> leaves = infrb::output_slots(interpreted);
    if (leaves.size() != 1U) {
        *why = "the fixture must declare exactly one leaf";
        return false;
    }
    const infrb::Slot& slot = interpreted.slots[leaves.front()];
    const std::uint32_t count = static_cast<std::uint32_t>(infrb::detail::slot_floats(slot));
    leaf_values->assign(arena.begin() + static_cast<std::ptrdiff_t>(slot.arena),
                        arena.begin() + static_cast<std::ptrdiff_t>(slot.arena + count));
    return true;
}

/* The library path: decode, translate through the public bridge, fill the constants, run. */
bool run_executor(const std::vector<std::uint8_t>& bytes, std::vector<float>* leaf_values, std::string* why) {
    infr_blob_graph blob{};
    if (infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob) != INFR_OK) {
        *why = "infr_blob_graph_open refused the fixture";
        return false;
    }
    infr_blob_plan plan{};
    const infr_status planned = infr_blob_graph_plan(&blob, &plan);
    if (planned != INFR_OK) {
        *why = "infr_blob_graph_plan refused the fixture, status " + std::to_string(static_cast<int>(planned));
        return false;
    }
    std::vector<infr_graph_slot> slots(plan.slot_count);
    std::vector<infr_graph_node> nodes(plan.node_count);
    std::vector<std::uint32_t> edges(plan.edge_count);
    struct alignas(8) ParamWord {
        std::uint8_t bytes[8]{};
    };
    std::vector<ParamWord> params((static_cast<std::size_t>(plan.param_bytes) + 7U) / 8U);
    const infr_status built =
        infr_blob_graph_build(&blob, plan.slot_count != 0U ? slots.data() : nullptr, plan.slot_count,
                              plan.node_count != 0U ? nodes.data() : nullptr, plan.node_count,
                              plan.edge_count != 0U ? edges.data() : nullptr, plan.edge_count,
                              params.empty() ? nullptr : static_cast<void*>(params.data()), plan.param_bytes);
    if (built != INFR_OK) {
        *why = "infr_blob_graph_build refused the fixture, status " + std::to_string(static_cast<int>(built));
        return false;
    }

    std::vector<std::uint8_t> workspace_bytes(plan.workspace_bytes + (1U << 20U), 0U);
    std::vector<std::uint8_t> state_bytes(plan.state_bytes, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    if (infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()) != INFR_OK ||
        infr_state_init(&state, state_bytes.data(), state_bytes.size()) != INFR_OK) {
        *why = "legs failed to initialise";
        return false;
    }
    infr_graph graph{};
    const infr_status initialised =
        infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), static_cast<std::uint32_t>(slots.size()), nodes.data(),
                        static_cast<std::uint32_t>(nodes.size()), &workspace, nullptr, &state);
    if (initialised != INFR_OK) {
        *why = "infr_graph_init refused the translated graph, status " + std::to_string(static_cast<int>(initialised));
        return false;
    }
    const std::int32_t copied = infr_blob_graph_constants(&blob, &graph);
    if (copied < 0 || infr_state_seal(&state) != INFR_OK) {
        *why = "constant slots were not copied";
        return false;
    }
    const infr_status forwarded = infr_graph_forward(&graph);
    if (forwarded != INFR_OK) {
        *why = "infr_graph_forward failed, status " + std::to_string(static_cast<int>(forwarded));
        return false;
    }

    infr_blob_node last{};
    if (infr_blob_graph_node(&blob, blob.node_count - 1U, &last) != INFR_OK || last.output_count != 1U) {
        *why = "the last node does not produce a leaf";
        return false;
    }
    const auto* leaf = static_cast<const float*>(infr_graph_slot_data(&graph, last.outputs[0]));
    infr_blob_slot leaf_slot{};
    if (leaf == nullptr || infr_blob_graph_slot(&blob, last.outputs[0], &leaf_slot) != INFR_OK) {
        *why = "the leaf slot did not decode";
        return false;
    }
    std::uint32_t count = 1U;
    for (std::uint32_t axis = 0U; axis < leaf_slot.rank; ++axis) {
        count *= leaf_slot.dims[axis];
    }
    leaf_values->assign(leaf, leaf + count);
    return true;
}

void expect_both_paths_agree(const std::string& fixture) {
    const std::vector<std::uint8_t> bytes = read_bytes(fixture + "/model.blob");
    ASSERT_FALSE(bytes.empty());

    /* A small build profile deliberately cannot hold the full decoder fixture; the
     * capacity refusal itself is proved by the synthetic preflight test instead. */
    infr_blob_graph probe{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &probe));
    infr_plan_preflight preflight{};
    const infr_status fitted = infr_blob_graph_plan_preflight(&probe, &preflight);
    if (fitted == INFR_ERR_BUFFER_TOO_SMALL) {
        GTEST_SKIP() << "fixture needs " << preflight.plan.slot_count << " slots and " << preflight.plan.node_count
                     << " nodes; compiled profile allows " << preflight.available_slots << " and "
                     << preflight.available_nodes;
    }
    ASSERT_EQ(INFR_OK, fitted);

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));

    std::string why;
    std::vector<float> interpreted;
    ASSERT_TRUE(run_interpreter(bytes, &interpreted, &why)) << why;
    std::vector<float> executed;
    ASSERT_TRUE(run_executor(bytes, &executed, &why)) << why;
    ASSERT_EQ(interpreted.size(), executed.size());
    ASSERT_FALSE(interpreted.empty());

    std::size_t mismatches = 0U;
    for (std::size_t i = 0; i < interpreted.size(); ++i) {
        if (std::memcmp(&interpreted[i], &executed[i], sizeof(float)) != 0) {
            ++mismatches;
            EXPECT_EQ(0, std::memcmp(&interpreted[i], &executed[i], sizeof(float)))
                << "element " << i << " differs between the interpreter and the executor";
        }
    }
    EXPECT_EQ(0U, mismatches);
}

} // namespace

TEST(GraphBlobMinimindExecutor, MatchesTheInterpreterBitForBit) {
    expect_both_paths_agree(std::string(RESOURCES_PATH) + "/kat/minimind_blob");
}

TEST(GraphBlobKvDecodeExecutor, MatchesTheInterpreterBitForBit) {
    /* The cache-attention fixture: three decode steps over a persistent key/value cache plus the
     * prompt pass. It is the only committed blob that drives `attention_cache`, so that node's
     * dispatch is judged here or not at all.
     *
     * 缓存注意力夹具：在持久键/值缓存上走三步解码，外加整段一遍。它是唯一驱动
     * `attention_cache` 的已提交 blob，所以那个节点的分派要么在这里被判，要么没人判。 */
    expect_both_paths_agree(std::string(RESOURCES_PATH) + "/kat/kvdecode");
}
