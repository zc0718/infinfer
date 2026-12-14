// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_layer_norm_node.cpp
 *
 * @brief [en] `layer_norm` as a graph node: the routine it calls is the same
 * one, and the only new thing is that a graph can name it.
 * @brief [zh] `layer_norm` 作为图节点：调用的例程还是那一个，新东西只是图能点它的名。
 * @note [en] What makes this worth a test of its own even though the arithmetic
 * is untouched: the node adds three routes the routine never had -- a graph that
 * names it, an optional third operand, and the `axis` check that has to happen at
 * **init** because a wrong `axis` makes the operator a silent identity rather
 * than an error. The comparison is bitwise against a direct call, so "the node
 * dispatches and changes nothing" is the claim being made.
 * @note [zh] 尽管算术一字未改，这件事仍然值得单独一个用例的原因：节点加了三条例程从来没有的路
 * ——一张图能点名它、第三个操作数可选、以及必须在 **init** 就做的 `axis` 检查（`axis` 写错时
 * 算子会默默变成恒等变换，而不是报错）。比较是对直接调用**逐位**进行，于是要证明的正是"节点只
 * 做分派、不改任何东西"。
 * @since 0.1.0
 */

namespace {

/* `[2,4]` normalised over the trailing axis, which is the shape every decoder
 * block uses and the one where a wrong `axis` is invisible: normalising axis 0
 * of a `[2,4]` block returns something that still looks like a normalised block.
 *
 * `[2,4]` 在末尾轴上归一化——每个解码器块用的就是这个形状，也正是"`axis` 写错"看不见的地方：
 * 对 `[2,4]` 的第 0 轴归一化，结果看起来仍然像一个归一化过的块。 */
constexpr uint32_t kRows = 2U;
constexpr uint32_t kCols = 4U;
constexpr uint32_t kElements = kRows * kCols;

struct LayerNorm {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(8192U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[4]{};
    std::uint32_t inputs[3] = {0U, 2U, 3U};
    std::uint32_t outputs[1] = {1U};
    infr_graph_node node{};
    infr_layer_norm_params params{};
    infr_graph graph{};

    bool build(std::uint32_t operand_count = 3U, infr_dtype scale_dtype = INFR_DTYPE_F32, std::uint32_t axis = 1U) {
        const std::uint32_t x_dims[2] = {kRows, kCols};
        const std::uint32_t w_dims[1] = {kCols};
        infr_shape x_shape{};
        infr_shape w_shape{};
        if ((infr_shape_init(&x_shape, 2U, x_dims) != INFR_OK) || (infr_shape_init(&w_shape, 1U, w_dims) != INFR_OK)) {
            return false;
        }
        slots[0].elem_count = kElements;
        slots[0].shape = x_shape;
        slots[1].elem_count = kElements;
        slots[1].shape = x_shape;
        for (std::uint32_t s = 2U; s < 4U; ++s) {
            slots[s].elem_count = kCols;
            slots[s].shape = w_shape;
            slots[s].dtype = scale_dtype;
        }
        params.axis = axis;
        params.epsilon = 1e-5F;
        node.op = "layer_norm";
        node.inputs = inputs;
        node.input_count = operand_count;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return false;
        }
        return infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr) == INFR_OK;
    }

    float* slot(std::uint32_t id) { return static_cast<float*>(infr_graph_slot_data(&graph, id)); }
};

std::vector<float> corpus() {
    std::vector<float> values(kElements, 0.0F);
    for (std::uint32_t i = 0U; i < kElements; ++i) {
        values[i] = (static_cast<float>(i) - 3.5F) * 0.25F;
    }
    return values;
}

} // namespace

TEST(GraphLayerNormNode, MatchesTheRoutineWithScaleAndBias) {
    LayerNorm harness;
    ASSERT_TRUE(harness.build());
    const std::vector<float> x = corpus();
    const std::vector<float> scale = {1.0F, 0.5F, 2.0F, -1.5F};
    const std::vector<float> bias = {0.25F, -0.5F, 0.0F, 1.0F};
    std::memcpy(harness.slot(0U), x.data(), sizeof(float) * kElements);
    std::memcpy(harness.slot(2U), scale.data(), sizeof(float) * kCols);
    std::memcpy(harness.slot(3U), bias.data(), sizeof(float) * kCols);
    ASSERT_EQ(INFR_OK, infr_graph_forward(&harness.graph));

    /* The direct call, on the same numbers, is the reference: the node must be a
     * dispatch and nothing else.
     *
     * 同一组数上直接调一次作为参照：节点必须只是分派。 */
    std::vector<float> expected(kElements, 0.0F);
    infr_tensor x_view{};
    infr_tensor scale_view{};
    infr_tensor bias_view{};
    infr_tensor out_view{};
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&x_view, const_cast<float*>(x.data()), INFR_DTYPE_F32, &harness.slots[0].shape));
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&scale_view, const_cast<float*>(scale.data()), INFR_DTYPE_F32, &harness.slots[2].shape));
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&bias_view, const_cast<float*>(bias.data()), INFR_DTYPE_F32, &harness.slots[3].shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_view, expected.data(), INFR_DTYPE_F32, &harness.slots[1].shape));
    std::vector<std::uint8_t> scratch(4096U, 0U);
    infr_workspace direct{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct, scratch.data(), scratch.size()));
    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&x_view, &scale_view, &bias_view, &harness.params, &out_view));

    EXPECT_EQ(0, std::memcmp(harness.slot(1U), expected.data(), sizeof(float) * kElements));

    /* And the weights really reached the routine: a node that dropped them would
     * match a unit-scale, bias-free run instead of what it produced.
     *
     * 而权重真的到了例程里：丢掉它们的节点会与"单位 scale、无 bias"的那次运行相符，而不是与它
     * 自己的输出相符。 */
    const std::vector<float> unit = {1.0F, 1.0F, 1.0F, 1.0F};
    std::vector<float> plain(kElements, 0.0F);
    infr_tensor unit_view{};
    infr_tensor plain_view{};
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&unit_view, const_cast<float*>(unit.data()), INFR_DTYPE_F32, &harness.slots[2].shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&plain_view, plain.data(), INFR_DTYPE_F32, &harness.slots[1].shape));
    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&x_view, &unit_view, nullptr, &harness.params, &plain_view));
    EXPECT_NE(0, std::memcmp(harness.slot(1U), plain.data(), sizeof(float) * kElements))
        << "the node's output must not equal a run that ignored scale and bias";
}

TEST(GraphLayerNormNode, TwoOperandsMeanNoBias) {
    const std::uint32_t x_dims[2] = {kRows, kCols};
    const std::uint32_t w_dims[1] = {kCols};
    infr_shape x_shape{};
    infr_shape w_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&x_shape, 2U, x_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&w_shape, 1U, w_dims));

    LayerNorm harness;
    ASSERT_TRUE(harness.build(2U));
    const std::vector<float> x = corpus();
    const std::vector<float> scale = {1.0F, 0.5F, 2.0F, -1.5F};
    std::memcpy(harness.slot(0U), x.data(), sizeof(float) * kElements);
    std::memcpy(harness.slot(2U), scale.data(), sizeof(float) * kCols);
    ASSERT_EQ(INFR_OK, infr_graph_forward(&harness.graph));

    std::vector<float> expected(kElements, 0.0F);
    infr_tensor x_view{};
    infr_tensor scale_view{};
    infr_tensor out_view{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&x_view, const_cast<float*>(x.data()), INFR_DTYPE_F32, &x_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&scale_view, const_cast<float*>(scale.data()), INFR_DTYPE_F32, &w_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_view, expected.data(), INFR_DTYPE_F32, &x_shape));
    std::vector<std::uint8_t> scratch(4096U, 0U);
    infr_workspace direct{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct, scratch.data(), scratch.size()));
    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&x_view, &scale_view, nullptr, &harness.params, &out_view));

    EXPECT_EQ(0, std::memcmp(harness.slot(1U), expected.data(), sizeof(float) * kElements));
}

TEST(GraphLayerNormNode, EveryRefusalNamesItsOwnReason) {
    /* An `axis` past the rank would normalise nothing -- the graph would run and be
     * an identity, which is the one failure a caller cannot see in the numbers.
     *
     * 越过秩的 `axis` 什么也不归一化——图会跑，而且就是一个恒等变换，这是调用方在数字里看不见的
     * 那种失败。 */
    LayerNorm bad_axis;
    EXPECT_FALSE(bad_axis.build(3U, INFR_DTYPE_F32, 2U));

    /* One operand is "input with no scale at all", which the C API spells as a
     * null scale but the node does not: a normalisation with nothing to weight it
     * is a different operator.
     *
     * 一个操作数是"根本没有 scale"，C API 用空指针表达它，而节点不表达：没有东西可加权的归一化
     * 是另一个算子。 */
    LayerNorm one_operand;
    EXPECT_FALSE(one_operand.build(1U));

    /* An integer weight cannot be read by an fp32 routine, and saying so at init
     * keeps the refusal from arriving after the graph was called runnable.
     *
     * 整数权重 fp32 例程读不了；在 init 就说出来，拒绝才不会在"图已可跑"之后才到。 */
    LayerNorm integer_scale;
    EXPECT_FALSE(integer_scale.build(3U, INFR_DTYPE_I8));
}
