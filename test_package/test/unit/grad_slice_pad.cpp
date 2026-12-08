// The two geometry reverses a graph can now reach: `slice` scatters `dy` back into the window it cut
// and `pad` drops the region it filled.
//
// 图现在够得到的两个几何反向：`slice` 把 `dy` 摊回它切出的窗口，`pad` 丢掉它填出来的区域。
//
// Both reverses are walks in the **training unit** rather than kernel bodies, for the reason `fc`
// and `sum` already give: a reverse body receives the incoming gradient and one operand, and these
// need the node's geometry as well -- which the kernel contract deliberately does not carry.
//
// 两个反向都是**训练单元**里的走查，而不是内核体，理由 `fc` 与 `sum` 已经给过：反向体收到上游梯度
// 和一个操作数，而这两个还需要节点的几何——那是内核契约刻意不携带的东西。
//
// What a difference cannot see, and is therefore asserted exactly:
//   * slice: everything **outside** the window is exactly zero, not merely small. A scatter that
//     also wrote the window back into the wrong place would still be "close" on average.
//   * pad: the filled region contributes nothing, so the gradient's sum equals the seed's sum over
//     the kept window -- the border of `dy` must not leak in.
//
// 差分**看不见**、因此被精确断言的东西：
//   * slice：窗口**之外**恰好为零，而不只是很小。一个把窗口摊错位置的 scatter 平均下来仍然"差不多"。
//   * pad：填充区什么也不贡献，所以梯度之和等于种子在保留窗口上的和——`dy` 的边界不许漏进来。
//
// The step is `1e-2` scaled by the value for the reason measured in `grad_embedding_rope.cpp`: the
// differentiated quantity is a weighted sum, so at `h = 1e-3` float cancellation in the accumulator
// alone exceeds INV-9's 1e-4. The tolerance is the harness's and is not widened.
//
// 步长取随数值缩放的 `1e-2`，理由与 `grad_embedding_rope.cpp` 里量到的一样：被微分的量是一个加权和，
// 于是 `h = 1e-3` 时仅累加器的浮点相消就超过 INV-9 的 1e-4。容差仍是骨架那一个，没有放宽。
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

constexpr uint32_t kActivationBytes = 8192U;

/* One forward + one seeded reverse. Both operators have exactly one input slot and one output slot,
 * so one pair of helpers serves both cases -- and the difference is always taken against slot 0.
 *
 * 一次前向加一次带种子的反向。两个算子都恰好一个输入槽、一个输出槽，所以一对助手服务两个用例——
 * 差分一律对槽 0 取。
 */
std::vector<float> graph_gradient(const infr_graph_slot* slots, const infr_graph_node& node,
                                  const std::vector<float>& x, const std::vector<float>& seed) {
    std::vector<uint8_t> activation_storage(kActivationBytes, 0U);
    std::vector<uint8_t> workspace_storage(256U, 0U);
    infr_activation_region activation{};
    infr_workspace workspace{};
    EXPECT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
    EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));

    infr_graph graph{};
    EXPECT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, slots, 2U, &node, 1U, &workspace, &activation, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), x.data(), x.size() * sizeof(float));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    auto* seed_slot = static_cast<float*>(infr_graph_grad_data(&graph, 1U));
    for (uint32_t i = 0U; i < seed.size(); ++i) {
        seed_slot[i] = seed[i];
    }
    EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));
    const auto* grad = static_cast<const float*>(infr_graph_grad_data(&graph, 0U));
    return std::vector<float>(grad, grad + x.size());
}

/* `sum(seed * output)` after one forward: the quantity the seeded gradient differentiates.
 *
 * 一次前向之后的 `sum(seed * output)`：被种了梯度的那个量。 */
float graph_value(const infr_graph_slot* slots, const infr_graph_node& node, const std::vector<float>& x,
                  const std::vector<float>& seed) {
    std::vector<uint8_t> activation_storage(kActivationBytes, 0U);
    std::vector<uint8_t> workspace_storage(256U, 0U);
    infr_activation_region activation{};
    infr_workspace workspace{};
    EXPECT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
    EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));

    infr_graph graph{};
    EXPECT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, slots, 2U, &node, 1U, &workspace, &activation, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), x.data(), x.size() * sizeof(float));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* out = static_cast<const float*>(infr_graph_slot_data(&graph, 1U));
    float total = 0.0F;
    for (uint32_t i = 0U; i < seed.size(); ++i) {
        total += seed[i] * out[i];
    }
    return total;
}

void expect_matches_difference(const infr_graph_slot* slots, const infr_graph_node& node, const std::vector<float>& x,
                               const std::vector<float>& seed) {
    const std::vector<float> analytic = graph_gradient(slots, node, x, seed);
    for (uint32_t i = 0U; i < x.size(); ++i) {
        const float magnitude = std::fabs(x[i]) > 1.0F ? std::fabs(x[i]) : 1.0F;
        const float h = 1e-2F * magnitude;
        std::vector<float> up = x;
        std::vector<float> down = x;
        up[i] += h;
        down[i] -= h;
        const float difference =
            (graph_value(slots, node, up, seed) - graph_value(slots, node, down, seed)) / (2.0F * h);
        EXPECT_LE(grad_fd::relative_error(analytic[i], difference), grad_fd::kTolerance) << "input element " << i;
    }
}

/* ------------------------------------------------------------------------------------------------
 * slice: a 3x4 input cut on the column axis, columns 1..2 kept.
 *
 * slice：一个 3x4 输入在列轴上切，保留第 1、2 列。
 */
constexpr uint32_t kRows = 3U;
constexpr uint32_t kCols = 4U;
constexpr uint32_t kKept = 2U;
constexpr uint32_t kInputCount = kRows * kCols;
constexpr uint32_t kOutCount = kRows * kKept;

const std::vector<float> kSliceInput = {1.0F, -2.0F, 3.0F, -0.5F, 2.5F, 1.5F, -1.0F, 0.75F, -1.5F, 0.5F, 2.0F, 3.0F};
/* Distinct everywhere: a seed of ones would make every kept column's gradient identical, so a
 * scatter that landed one column off would still agree with a difference on the sum.
 *
 * 处处不同：全 1 的种子会让每个保留列的梯度完全一样，于是"摊错一列"的 scatter 在总和上也照样对得上。
 */
const std::vector<float> kSliceSeed = {1.0F, -2.5F, 0.5F, 3.0F, -1.5F, 2.0F};

/* ------------------------------------------------------------------------------------------------
 * pad: a 2x3 input grown by one row above and two columns on the right.
 *
 * pad：一个 2x3 输入，上方加一行、右侧加两列。
 */
constexpr uint32_t kPadRows = 2U;
constexpr uint32_t kPadCols = 3U;
constexpr uint32_t kPadInputCount = kPadRows * kPadCols;
constexpr uint32_t kPadOutRows = kPadRows + 1U;
constexpr uint32_t kPadOutCols = kPadCols + 2U;
constexpr uint32_t kPadOutCount = kPadOutRows * kPadOutCols;

const std::vector<float> kPadInput = {1.0F, -2.0F, 3.0F, 2.5F, 1.5F, -1.0F};
/* Small and distinct. Small because the differentiated quantity is a weighted sum of the kept
 * window: with a seed of tens, `h = 1e-2` still leaves the difference fighting an ulp of ~2e-6 and
 * the first version of this fixture measured 1.07e-4 against INV-9's 1e-4 -- the reverse was right
 * and the difference was not. Distinct because a repeated value would let a reverse that landed one
 * element off agree on the sum.
 *
 * 小且互不相同。小，是因为被微分的量是保留窗口的加权和：种子是几十的时候，`h = 1e-2` 之下差分仍要
 * 与约 2e-6 的 ulp 相争，本夹具的第一版量到 1.07e-4，对上 INV-9 的 1e-4——反向是对的，差分不是。
 * 互不相同，是因为重复的取值会让"偏一个元素"的反向在总和上照样对得上。 */
const std::vector<float> kPadSeed = {0.5F,  -0.9F, 0.25F, -0.15F, 0.2F,  -0.3F, 0.1F, 0.4F,
                                     -0.2F, 0.35F, -0.4F, 0.15F,  -0.5F, 0.3F,  -0.6F};

} // namespace

TEST(ComposedGrad, SliceIsDifferentiableAsAScatterIntoItsWindow) {
    const uint32_t in_dims[2] = {kRows, kCols};
    const uint32_t out_dims[2] = {kRows, kKept};
    infr_graph_slot slots[2] = {};
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 2U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 2U, out_dims));
    slots[0].elem_count = kInputCount;
    slots[0].dtype = INFR_DTYPE_F32;
    slots[1].elem_count = kOutCount;
    slots[1].dtype = INFR_DTYPE_F32;

    /* The window names one axis and leaves the other whole, which is the shape real models emit and
     * the shape that exercises the `base` offset rather than a full-tensor copy.
     *
     * 窗口只点名一条轴、另一条整条保留——那既是真实模型发出的形态，也是真正用到 `base` 偏移而不是
     * 整张拷贝的形态。 */
    infr_slice_params params{};
    params.axis_count = 1U;
    params.axis[0] = 1U;
    params.start[0] = 1;
    params.end[0] = 3;
    params.step[0] = 1;

    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    infr_graph_node node{};
    node.op = "slice";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    expect_matches_difference(slots, node, kSliceInput, kSliceSeed);

    /* The exact claim: kept columns carry the seed, cut columns carry nothing at all.
     *
     * 精确主张：保留的列带着种子，切掉的列一无所有。 */
    const std::vector<float> analytic = graph_gradient(slots, node, kSliceInput, kSliceSeed);
    for (uint32_t row = 0U; row < kRows; ++row) {
        for (uint32_t col = 0U; col < kCols; ++col) {
            const uint32_t at = (row * kCols) + col;
            if (col >= 1U && col < 3U) {
                EXPECT_EQ(kSliceSeed[(row * kKept) + (col - 1U)], analytic[at]) << "kept element " << at;
            } else {
                EXPECT_EQ(0.0F, analytic[at]) << "cut element " << at;
            }
        }
    }
}

TEST(ComposedGrad, PadIsDifferentiableAsACropOfDy) {
    const uint32_t in_dims[2] = {kPadRows, kPadCols};
    const uint32_t out_dims[2] = {kPadOutRows, kPadOutCols};
    infr_graph_slot slots[2] = {};
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 2U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 2U, out_dims));
    slots[0].elem_count = kPadInputCount;
    slots[0].dtype = INFR_DTYPE_F32;
    slots[1].elem_count = kPadOutCount;
    slots[1].dtype = INFR_DTYPE_F32;

    infr_pad_params params{};
    params.rank = 2U;
    params.before[0] = 1U; /* one row above */
    params.before[1] = 0U;
    params.after[0] = 0U;
    params.after[1] = 2U; /* two columns right */
    params.value = 5.0F;

    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    infr_graph_node node{};
    node.op = "pad";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    expect_matches_difference(slots, node, kPadInput, kPadSeed);

    /* The fill region contributes nothing, so the gradient's sum is the seed's sum over the kept
     * window. A reverse that let the border leak in -- or that dropped a row because the pad sits
     * *above* the data rather than below -- misses this while still matching a difference taken
     * through `sum(y)`, because the difference would be wrong by the same amount at every element.
     *
     * 填充区什么也不贡献，所以梯度之和就是种子在保留窗口上的和。一个让边界漏进来的、或者因为填充在
     * 数据**上方**而不是下方就少掉一行的反向，会在这里失手；而它对 `sum(y)` 的差分仍然对得上，
     * 因为那个差分在**每个**元素上都错同样的量。
     */
    float expected_sum = 0.0F;
    for (uint32_t row = 0U; row < kPadRows; ++row) {
        for (uint32_t col = 0U; col < kPadCols; ++col) {
            const uint32_t at = ((row + params.before[0]) * kPadOutCols) + col + params.before[1];
            expected_sum += kPadSeed[at];
        }
    }
    float actual_sum = 0.0F;
    for (float value : graph_gradient(slots, node, kPadInput, kPadSeed)) {
        actual_sum += value;
    }
    EXPECT_NEAR(expected_sum, actual_sum, 1e-5F) << "the filled region must contribute nothing";
}
