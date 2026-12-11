// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_lut_probe.cpp
 *
 * @brief [en] The probe the `lut` operator's level depends on: can a 256-entry
 * table ride an **existing** slot, be read by a **dispatched** node, and come
 * back out unchanged?
 * @brief [zh] `lut` 算子的级别取决于的探针：一张 256 项的查表能不能搭在**既有**槽上、被一个
 * **已派发**的节点读、并且原样出来？
 * @note [en] Why this is asked before any code is written: if a table needed a
 * new slot kind, a new leg or a new node field, the operator would stop being
 * "one kernel plus one generator" and become a format change -- and the plan's
 * decision record says that is what decides its level. `embedding` is the
 * honest witness: it already gathers one row out of a table by an integer, so
 * the same machinery a lookup table needs is already load-bearing for a model
 * in the corpus.
 * @note [zh] 为什么在写任何代码之前先问这件事：如果一张表需要新的槽种类、新的腿或新的节点字段，这个
 * 算子就不再是"一个内核加一个生成器"，而是一次格式改动——而计划的裁决记录说，决定的正是这个。
 * `embedding` 是诚实的证人：它本来就是"按整数从表里取一行"，所以查表所需的同一套机制已经在为语料
 * 里的一个模型承重。
 * @note [en] What would have counted as a failure: a table that had to be a
 * different dtype from what a slot allows, a slot whose byte count got rounded
 * or reinterpreted, or a node that could only read the first element. The 256 is
 * checked as a **byte count and as content** (every row distinct, four of them
 * read back by index).
 * @note [zh] 什么算失败：表必须是某个槽不允许的 dtype、槽的字节数被取整或被重新解释、或者节点只能
 * 读第一个元素。这里的 256 既按**字节数**检查、也按**内容**检查（每行都不同，其中四行按索引读回）。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kTableRows = 256U;
constexpr std::uint32_t kTokens = 4U;

} // namespace

TEST(LutProbe, A256EntryTableRidesAnExistingSlot) {
    infr_graph_slot slots[3] = {};
    infr_shape table_shape{};
    infr_shape out_shape{};
    const std::uint32_t table_dims[2] = {kTableRows, 1U};
    const std::uint32_t out_dims[2] = {kTokens, 1U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&table_shape, 2U, table_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 2U, out_dims));

    slots[0].elem_count = kTableRows;
    slots[0].shape = table_shape;
    slots[0].is_parameter = 1U;
    /* The indices are the one slot whose elements are not floats; `embedding`
     * is the row that made that legal.
     *
     * 下标是那个元素不是浮点的槽；让这件事合法的是 `embedding` 行。 */
    slots[1].elem_count = kTokens;
    slots[1].dtype = INFR_DTYPE_I32;
    const std::uint32_t index_dims[1] = {kTokens};
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 1U, index_dims));
    slots[2].elem_count = kTokens;
    slots[2].shape = out_shape;

    infr_embedding_params params{};
    params.tokens = kTokens;

    infr_graph_node node{};
    const std::uint32_t inputs[2] = {0U, 1U};
    const std::uint32_t outputs[1] = {2U};
    node.op = "embedding";
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<std::uint8_t> workspace_storage(4096U, 0U);
    std::vector<std::uint8_t> state_storage(8U * kTableRows, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr, &state));

    /* Every row distinct, so a gather that returned a constant -- or the wrong
     * row -- cannot match.
     *
     * 每行都不同，于是"返回常数"或"取错行"的收集都无法相符。 */
    auto* table = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
    for (std::uint32_t row = 0U; row < kTableRows; ++row) {
        table[row] = static_cast<float>(row);
    }
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));

    const std::int32_t indices[kTokens] = {0, 1, kTableRows - 2U, kTableRows - 1U};
    std::memcpy(infr_graph_slot_data(&graph, 1U), indices, sizeof indices);
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* out = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    EXPECT_FLOAT_EQ(0.0F, out[0]);
    EXPECT_FLOAT_EQ(1.0F, out[1]);
    EXPECT_FLOAT_EQ(static_cast<float>(kTableRows) - 2.0F, out[2]);
    EXPECT_FLOAT_EQ(static_cast<float>(kTableRows) - 1.0F, out[3]);

    /* And the table itself was not touched on the way through: a slot is bytes,
     * and 256 of them arrive intact.
     *
     * 而表在这条路上没有被碰过：槽就是字节，256 个字节原样到达。 */
    for (std::uint32_t row = 0U; row < kTableRows; ++row) {
        EXPECT_FLOAT_EQ(static_cast<float>(row), table[row]);
    }
}
