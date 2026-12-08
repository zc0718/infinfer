// `max_pool2d` as a graph node: the row the corpus measured as the last one a model was waiting on.
//
// `max_pool2d` 作为图节点：语料量出它是模型最后等着的那一行。
//
// Before this row a node could name a convolution, a reduction and a dozen layout operators, but a
// graph could not pool: `conv_test_model` has every operator as a matrix row, and every one of them
// dispatchable except this -- which the instrument printed as "needs a routine call, not a graph".
// The test is written against an independent reference rather than against the routine, because a
// node that forwarded the wrong window would still be "a call to the routine".
//
// 在这一行之前，节点能点名卷积、归约和十来个布局算子，但图不会池化：`conv_test_model` 的每个算子
// 都是矩阵里的一行、可派发的也齐了，只差这一个——仪器把它印成"需要一个例程调用而不是一张图"。这条
// 测试对着独立的参考写，而不是对着例程写，因为一个把窗口传错的节点照样算"调用了例程"。
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kChannels = 2U;
constexpr uint32_t kInH = 4U;
constexpr uint32_t kInW = 4U;
constexpr uint32_t kOutH = 2U;
constexpr uint32_t kOutW = 2U;

struct Fixture {
    infr_graph_slot slots[2] = {};
    infr_graph_node node{};
    uint32_t inputs[1] = {0U};
    uint32_t outputs[1] = {1U};
    /* A 2x2 window with stride 2 and no padding: the four windows tile the input, so an operator
     * that slid the window by one or pooled a column twice is visible in the numbers themselves.
     *
     * 2×2 窗口、步长 2、不填充：四个窗口正好铺满输入，于是"窗口挪了一格"或"某列被池化两次"的实现
     * 会直接从数字上看出来。
     */
    infr_pool_params params{2U, 2U, 2U, 2U, 0U, 0U, kChannels};

    Fixture() {
        const uint32_t x_dims[4] = {1U, kInH, kInW, kChannels};
        const uint32_t y_dims[4] = {1U, kOutH, kOutW, kChannels};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 4U, x_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 4U, y_dims));
        slots[0].elem_count = kInH * kInW * kChannels;
        slots[1].elem_count = kOutH * kOutW * kChannels;
        slots[0].dtype = INFR_DTYPE_F32;
        slots[1].dtype = INFR_DTYPE_F32;

        node.op = "max_pool2d";
        node.inputs = inputs;
        node.input_count = 1U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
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

/* Channel 0 is `10*row + col` and channel 1 is `100 + 10*row + col`, so every window's maximum is
 * its own bottom-right sample and the expected tensor can be written down by hand. A pool over the
 * wrong axis, or one that mixed the two channels, produces a different matrix of maxima.
 *
 * 通道 0 是 `10*行 + 列`，通道 1 是 `100 + 10*行 + 列`，于是每个窗口的最大值就是它自己的右下角采样，
 * 期望张量可以手写出来。轴池化错、或把两个通道混在一起的实现会给出另一组最大值。
 */
std::vector<float> Input() {
    std::vector<float> values(kInH * kInW * kChannels, 0.0F);
    for (uint32_t h = 0U; h < kInH; ++h) {
        for (uint32_t w = 0U; w < kInW; ++w) {
            for (uint32_t c = 0U; c < kChannels; ++c) {
                values[((h * kInW) + w) * kChannels + c] =
                    (c == 0U ? 0.0F : 100.0F) + (10.0F * static_cast<float>(h)) + static_cast<float>(w);
            }
        }
    }
    return values;
}

} // namespace

TEST(GraphMaxPool2dNode, TheTiledWindowsPoolThroughTheNode) {
    Fixture probe;
    Regions regions;
    const std::vector<float> input = Input();
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U, &regions.workspace,
                                       nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), input.data(), input.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 1U));
    for (uint32_t oh = 0U; oh < kOutH; ++oh) {
        for (uint32_t ow = 0U; ow < kOutW; ++ow) {
            for (uint32_t c = 0U; c < kChannels; ++c) {
                const float expected = (c == 0U ? 0.0F : 100.0F) + (10.0F * static_cast<float>((2U * oh) + 1U)) +
                                       static_cast<float>((2U * ow) + 1U);
                EXPECT_EQ(expected, y[((oh * kOutW) + ow) * kChannels + c])
                    << "window (" << oh << "," << ow << ") channel " << c;
            }
        }
    }
}

TEST(GraphMaxPool2dNode, AnOutputThatIsNotThePooledShapeIsRefusedAtInit) {
    /* The window would give `[1,2,2,C]`; an output that kept the input's extents is the mistake a
     * hand-built node makes, and it has to be refused here rather than by the routine after the
     * graph was declared well formed.
     *
     * 窗口会给出 `[1,2,2,C]`；保持输入尺寸的输出是手工搭节点时会犯的错，它必须在这里被拒，而不是在
     * 图被宣布良构之后由例程拒。 */
    Fixture probe;
    const uint32_t unpooled[4] = {1U, kInH, kInW, kChannels};
    probe.slots[1].shape = infr_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&probe.slots[1].shape, 4U, unpooled));
    probe.slots[1].elem_count = kInH * kInW * kChannels;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U,
                                                         &regions.workspace, nullptr, nullptr));
}

TEST(GraphMaxPool2dNode, ASecondOperandIsRefused) {
    /* A pool has no weights, so a second operand is a graph this operator cannot describe -- and
     * accepting it would leave the extra slot allocated and never read. The refusal comes from the
     * **table's** `arity` and not from a clause in this operator, which is why the answer is
     * UNSUPPORTED (this build cannot express that graph) and not INVALID_ARGUMENT (the caller built
     * the node wrong): the two are different questions and this operator owns only the second.
     *
     * 池化没有权重，所以第二个操作数是一个本算子描述不了的图——接受它只会留下一个分配了却永远不被读的
     * 槽。拒它的是**表**里的 `arity` 而不是这个算子里的子句，所以答案是 UNSUPPORTED（本构建表达不了
     * 那张图）而不是 INVALID_ARGUMENT（调用方把节点搭错了）：两个是不同的问题，这个算子只拥有第二个。 */
    Fixture probe;
    uint32_t two_inputs[2] = {0U, 1U};
    probe.node.inputs = two_inputs;
    probe.node.input_count = 2U;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U,
                                                    &regions.workspace, nullptr, nullptr));
}
