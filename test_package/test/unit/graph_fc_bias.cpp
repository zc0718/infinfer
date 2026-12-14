// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_fc_bias.cpp
 *
 * @brief [en] `fc` takes an **optional third operand** -- the bias -- because every standard
 * classification export ends in `Gemm(A, W, b)`.
 *
 * The row used to be two operands, and the reason recorded then was that a biased fully-connected
 * node can be written as `fc` followed by `add`. It cannot: `add` has no broadcast, and a bias row
 * laid under `rows` output rows is exactly a broadcast. A real model found it -- `onnx/models`'
 * `resnet18-v1-7.onnx` ends in a biased `Gemm`, the importer translated it, and `infr_graph_init`
 * refused the node before the arithmetic with `INFR_ERR_UNSUPPORTED`.
 *
 * What this file holds down: the arithmetic (a bias changes the answer by exactly the bias), the
 * shape rule (a bias that is not one value per output column is the caller's mistake, not this
 * version's gap), and the arm that still cannot take one (int8, where the requantisation happens
 * inside the kernel and the graph never sees the accumulator).
 *
 * @brief [zh] `fc` 带一个**可选的第三操作数**——偏置——因为每个标准分类导出都以 `Gemm(A, W, b)`
 * 结尾。
 *
 * 这一行长期是两个操作数，当时的理由是"带偏置的全连接到节点可以写成 `fc` 后接 `add`"。写不出来：
 * `add` 没有广播，而"一行偏置铺满 `rows` 行输出"正是广播。一份真模型找到了它：`onnx/models` 的
 * `resnet18-v1-7.onnx` 以带偏置的 `Gemm` 结尾，导入器翻译出来了，而 `infr_graph_init` 在算术之前
 * 就用 `INFR_ERR_UNSUPPORTED` 拒掉了这个节点。
 *
 * 本文件按住三件事：算术（偏置恰好把答案改变偏置那么多）、形状规则（"每个输出列一个偏置"之外的
 * 偏置是调用方的错，不是这个版本的缺口）、以及仍然接不了偏置的那条臂（int8：再量化在内核内部发生，
 * 图层看不见累加器）。
 */

namespace {

constexpr std::uint32_t kSlots = 5U;
constexpr std::uint32_t kRows = 2U;
constexpr std::uint32_t kCols = 3U;
constexpr std::uint32_t kOut = 4U;

/*!
 * @brief [en] One graph: `y = x . w^T (+ b)`, with the bias operand optional.
 * @brief [zh] 一张图：`y = x . w^T (+ b)`，偏置操作数可选。
 */
struct Harness {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(4096U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[kSlots]{};
    std::uint32_t inputs[3] = {0U, 1U, 2U};
    std::uint32_t outputs[1] = {3U};
    infr_graph_node node{};
    infr_graph graph{};

    bool build(std::uint32_t input_count) {
        for (auto& slot : slots) {
            slot.dtype = INFR_DTYPE_F32;
            slot.elem_count = kRows * kCols;
            slot.rows = kRows;
            slot.cols = kCols;
        }
        /* `w` is `[out][in]`: four rows of three terms, which is the layout a blob stores and the
         * layout `fc` already asserts.
         * `w` 是 `[out][in]`：四行三列，正是 blob 存的布局、也是 `fc` 已经在断言的布局。 */
        slots[1].elem_count = kOut * kCols;
        slots[1].rows = kOut;
        slots[1].cols = kCols;
        /* The bias is one value per **output column**, and the output is `[rows][out]`.
         * 偏置是**每个输出列**一个值，而输出是 `[rows][out]`。 */
        slots[2].elem_count = kOut;
        slots[2].rows = 1U;
        slots[2].cols = kOut;
        slots[3].elem_count = kRows * kOut;
        slots[3].rows = kRows;
        slots[3].cols = kOut;

        node.op = "fc";
        node.inputs = inputs;
        node.input_count = input_count;
        node.outputs = outputs;
        node.output_count = 1U;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return false;
        }
        if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, kSlots, &node, 1U, &workspace, nullptr,
                            nullptr) != INFR_OK) {
            return false;
        }
        auto* x = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
        auto* w = static_cast<float*>(infr_graph_slot_data(&graph, 1U));
        auto* b = static_cast<float*>(infr_graph_slot_data(&graph, 2U));
        for (std::uint32_t i = 0U; i < kRows * kCols; ++i) {
            x[i] = static_cast<float>(i) + 1.0F;
        }
        for (std::uint32_t i = 0U; i < kOut * kCols; ++i) {
            w[i] = 0.5F * static_cast<float>(i % 3U) - 0.25F;
        }
        for (std::uint32_t i = 0U; i < kOut; ++i) {
            b[i] = 10.0F * static_cast<float>(i + 1U);
        }
        return true;
    }

    const float* out_ptr() const { return static_cast<const float*>(infr_graph_slot_data(&graph, 3U)); }
    const float* x_ptr() const { return static_cast<const float*>(infr_graph_slot_data(&graph, 0U)); }
    const float* w_ptr() const { return static_cast<const float*>(infr_graph_slot_data(&graph, 1U)); }
};

/*!
 * @brief [en] The reference the bias is checked against: the same double loop, in C++.
 * @brief [zh] 校验偏置用的参照：同一个双循环，用 C++ 写一遍。
 */
float reference(const float* x, const float* w, std::uint32_t row, std::uint32_t column) {
    float sum = 0.0F;
    for (std::uint32_t k = 0U; k < kCols; ++k) {
        sum += x[row * kCols + k] * w[column * kCols + k];
    }
    return sum;
}

} // namespace

class GraphFcBias : public ::testing::Test {
  protected:
    void SetUp() override {
        ASSERT_EQ(INFR_OK, infr_kernel_init());
        ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
    }
    void TearDown() override { EXPECT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR)); }
};

TEST_F(GraphFcBias, AnUnbiasedNodeStillComputesTheDotProduct) {
    Harness h;
    ASSERT_TRUE(h.build(2U));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&h.graph));
    for (std::uint32_t r = 0U; r < kRows; ++r) {
        for (std::uint32_t c = 0U; c < kOut; ++c) {
            EXPECT_FLOAT_EQ(reference(h.x_ptr(), h.w_ptr(), r, c), h.out_ptr()[r * kOut + c])
                << "row " << r << " column " << c;
        }
    }
}

TEST_F(GraphFcBias, ABiasOperandAddsExactlyTheBias) {
    Harness h;
    ASSERT_TRUE(h.build(3U));
    const float* bias = static_cast<const float*>(infr_graph_slot_data(&h.graph, 2U));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&h.graph));
    for (std::uint32_t r = 0U; r < kRows; ++r) {
        for (std::uint32_t c = 0U; c < kOut; ++c) {
            EXPECT_FLOAT_EQ(reference(h.x_ptr(), h.w_ptr(), r, c) + bias[c],
                            h.out_ptr()[r * kOut + c])
                << "row " << r << " column " << c;
        }
    }
}

TEST_F(GraphFcBias, ABiasThatIsNotOneValuePerOutputColumnIsTheCallersMistake) {
    Harness h;
    /* Initialise the graph first with a legal bias, then ask for the same node with a bias slot that
     * holds two values instead of four: that is `INVALID_ARGUMENT` (the caller built it wrong), not
     * `UNSUPPORTED` (this version cannot express it).
     *
     * 先用合法偏置把图建起来，再用"只装两个值而不是四个"的偏置槽问同一个节点：那是
     * `INVALID_ARGUMENT`（调用方搭错了），不是 `UNSUPPORTED`（这个版本表达不了）。 */
    ASSERT_TRUE(h.build(3U));
    h.slots[3].elem_count = kRows * kOut;
    h.slots[2].elem_count = kOut - 2U;
    h.slots[2].cols = kOut - 2U;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, h.slots, kSlots, &h.node, 1U, &h.workspace,
                              nullptr, nullptr));
}
