// `mean` as a graph node and its reverse -- the row that shows what "which dispatchable row are
// models one short of" measures (2 models) versus what `--table` measures (0, because in the matrix
// vocabulary it was already a row).
//
// `mean` 作为图节点与它的反向——这一行正好展示"模型恰好差哪个可派发行"量到的是 2 个模型，而
// `--table` 量到 0（因为在矩阵口径里它早就是一行）。
//
// The node needs **no parameters**: `[1,H,W,C]` in, `[1,1,1,C]` out. That makes it the cheapest
// composed node in the library, and the one whose reverse is the most surprising: every input
// element receives the *same* partial, divided by the count that was divided out on the way in.
//
// 这个节点**不需要参数**：`[1,H,W,C]` 进、`[1,1,1,C]` 出。它因此是本库最便宜的组合节点，而它的反向
// 是最反直觉的那个：每个输入元素收到**同一份**偏导，除以进来时除过的那个计数。
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

constexpr uint32_t kH = 2U;
constexpr uint32_t kW = 3U;
constexpr uint32_t kC = 2U;
constexpr uint32_t kCount = kH * kW * kC;
constexpr uint32_t kOutCount = kC;

struct Fixture {
    infr_graph_slot slots[2] = {};
    infr_graph_node node{};
    uint32_t inputs[1] = {0U};
    uint32_t outputs[1] = {1U};

    Fixture() {
        const uint32_t x_dims[4] = {1U, kH, kW, kC};
        const uint32_t y_dims[4] = {1U, 1U, 1U, kC};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 4U, x_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 4U, y_dims));
        slots[0].elem_count = kCount;
        slots[1].elem_count = kOutCount;
        slots[0].dtype = INFR_DTYPE_F32;
        slots[1].dtype = INFR_DTYPE_F32;

        /* No `params` at all -- and that is the whole point of this operator as a node.
         *
         * 完全没有 `params`——而这正是这个算子作为节点的全部要点。 */
        node.op = "mean";
        node.inputs = inputs;
        node.input_count = 1U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = nullptr;
    }
};

struct Regions {
    std::vector<uint8_t> activation_storage = std::vector<uint8_t>(8192U, 0U);
    std::vector<uint8_t> workspace_storage = std::vector<uint8_t>(1024U, 0U);
    infr_activation_region activation{};
    infr_workspace workspace{};

    Regions() {
        EXPECT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
        EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    }
};

/* Two channels with clearly different averages, and per-pixel values that are not all equal: an
 * operator that averaged the wrong axis would still produce *some* number, so the fixture makes the
 * right one distinguishable from the plausible ones.
 *
 * 两个均值明显不同的通道，且逐像素取值不全相同：把轴求错的算子照样会产出一个数，所以夹具要让"对的
 * 那个数"与"看起来合理的那些"区分得开。
 */
const std::vector<float> kInput = {1.0F, -2.0F, 3.0F, -0.5F, 2.5F, 1.5F, 0.25F, 0.75F, 4.0F, 1.0F, -1.0F, 2.0F};

} // namespace

TEST(GraphMeanNode, TheSpatialAverageOfEachChannelComesOut) {
    Fixture probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U, &regions.workspace,
                                       nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kInput.data(), kInput.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 1U));
    for (uint32_t c = 0U; c < kC; ++c) {
        float expected = 0.0F;
        for (uint32_t i = 0U; i < kH * kW; ++i) {
            expected += kInput[(i * kC) + c];
        }
        expected /= static_cast<float>(kH * kW);
        EXPECT_NEAR(expected, y[c], 1e-6F) << "channel " << c;
    }
    /* And the two channels must not carry the same answer: averaging across the channel axis by
     * mistake would give one number twice.
     *
     * 而且两个通道不能给出同一个数：误把通道轴也平均进去的实现在两处会给同一个值。 */
    EXPECT_GT(std::fabs(y[0] - y[1]), 1e-3F) << "the two channels must be averaged separately";
}

TEST(GraphMeanNode, AnOutputThatIsNotOnePixelIsRefusedAtInit) {
    Fixture probe;
    const uint32_t wide_dims[4] = {1U, 1U, 2U, kC};
    probe.slots[1].shape = infr_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&probe.slots[1].shape, 4U, wide_dims));
    probe.slots[1].elem_count = 2U * kC;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U,
                                                         &regions.workspace, nullptr, nullptr));
}

TEST(ComposedGrad, MeanNodeIsDifferentiableAsAUniformBroadcast) {
    Fixture probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 2U, &probe.node, 1U, &regions.workspace,
                                       &regions.activation, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kInput.data(), kInput.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    /* A per-channel seed, so a reverse that broadcast one channel's partial to both is visible.
     *
     * 逐通道的种子，于是"把一个通道的偏导播给两个"的反向会现形。 */
    auto* seed = static_cast<float*>(infr_graph_grad_data(&graph, 1U));
    seed[0] = 0.6F;
    seed[1] = -1.4F;
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));

    /* Every element of a channel receives the same partial -- exactly, not approximately: the reverse
     * computes `dy[c] * (1/(H*W))` once and adds it, so the value repeats bit for bit.
     *
     * 一个通道的每个元素收到同一份偏导——是相等，不是近似：反向只算一次 `dy[c] * (1/(H*W))` 再相加，
     * 所以那个值逐位重复。 */
    const auto* dx = static_cast<const float*>(infr_graph_grad_data(&graph, 0U));
    for (uint32_t c = 0U; c < kC; ++c) {
        const float scale = 1.0F / static_cast<float>(kH * kW);
        const float expected = seed[c] * scale;
        for (uint32_t i = 0U; i < kH * kW; ++i) {
            EXPECT_EQ(expected, dx[(i * kC) + c]) << "channel " << c << " pixel " << i;
        }
    }

    /* And the invariant that says the divisor is the one that was used on the way in: the gradient's
     * sum equals the seed's sum. A reverse that forgot the `1/(H*W)` would sum `H*W` times too large
     * -- and would still look like a plausible uniform broadcast.
     *
     * 以及一条说明"除数就是进来时用过的那个"的不变量：梯度之和等于种子之和。忘了 `1/(H*W)` 的反向
     * 会大 `H*W` 倍——而它看起来仍然像一次合理的均匀广播。 */
    float sum_seed = 0.0F;
    float sum_grad = 0.0F;
    for (uint32_t c = 0U; c < kC; ++c) {
        sum_seed += seed[c];
    }
    for (uint32_t i = 0U; i < kCount; ++i) {
        sum_grad += dx[i];
    }
    EXPECT_NEAR(sum_seed, sum_grad, 1e-6F) << "sum(dx) must equal sum(dy)";
}

TEST(GraphMeanNode, AWorkspaceLessGraphIsRefusedWithTheTruthfulStatus) {
    /* `infr_mean_hw_f32` needs `in_h*in_w` floats of scratch, and a training graph has no workspace
     * leg to lend. The layer lends a zero-capacity region, so the routine answers
     * BUFFER_TOO_SMALL rather than a null-argument error -- the same claim the rope node's test
     * makes, and the reason the run branch keeps its error return instead of trusting `init`.
     *
     * `infr_mean_hw_f32` 需要 `in_h*in_w` 个 float 的临时空间，而训练图没有工作区腿可借。图层借出
     * 零容量区域，于是例程回答 BUFFER_TOO_SMALL 而不是空参数错误——与 rope 节点那条测试同一个主张，
     * 也正是运行分支保留错误返回、而不去信任 `init` 的原因。
     */
    Fixture probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 2U, &probe.node, 1U, nullptr,
                                       &regions.activation, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kInput.data(), kInput.size() * sizeof(float));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_graph_forward(&graph));
}
