// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_relu6_hard_swish.cpp
 *
 * @brief [en] `relu6` and `hard_swish` as graph nodes: the two MobileNetV3 activations a blob can
 *            now name.
 * @brief [zh] 作为图节点的 `relu6` 与 `hard_swish`：blob 现在可以点名的两个 MobileNetV3 激活。
 * @note [en] Before P1-4 the only way to express them was the loader's `mul(x, ones)` plus an
 *            `act` attribute (G-679), which cost a full-size tensor per activation. The composed
 *            rows here are `min(relu(x), 6)` and `x * clip(x/6 + 0.5, 0, 1)`, spelled from kernels
 *            the registry already carries -- so these tests judge the node path (validation,
 *            workspace borrowing, epilogue order), and the arithmetic itself is still the
 *            registered bodies' definition (INV-2).
 * @note [zh] P1-4 之前表达它们只有导入器的 `mul(x, ones)` 加 `act` 属性一条路（G-679），每个激活
 *            吃掉一个全尺寸张量。这里的组合行是 `min(relu(x), 6)` 与 `x * clip(x/6 + 0.5, 0, 1)`，
 *            由注册表已有的内核拼成——所以这些用例判的是**节点路径**（校验、工作区借用、收尾顺序），
 *            算术本身仍是已注册体的定义（INV-2）。
 * @note [en] `relu6` is compared bitwise: every step is a selection or a comparison on values this
 *            corpus represents exactly. `hard_swish` is compared inside the float window, because
 *            `1/6` is not representable and the chain's rounding is the implementation's business
 *            once the definition is right.
 * @note [zh] `relu6` 逐位比较：每一步都是选择或比较，本语料的值都能精确表示。`hard_swish` 用浮点
 *            窗口比较，因为 `1/6` 不可精确表示，链的舍入在定义正确之后属于实现自由。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kElements = 32U;

/* A corpus that exercises both branches and both saturations of each activation: below, inside,
 * and above the [0, 6] window, with exact binary fractions so the `relu6` comparison can be
 * bitwise.
 *
 * 覆盖每个激活两条分支与两端饱和的语料：`[0, 6]` 窗口的下方、内部与上方，全部用精确的二进制小数，
 * 于是 `relu6` 可以逐位比较。 */
void fill_input(std::vector<float>* x) {
    x->resize(kElements);
    const float pattern[] = {-7.5F, -6.0F, -3.25F, -0.5F, 0.0F, 0.5F, 1.0F, 2.75F,
                             3.0F,  4.5F,  5.5F,   6.0F,  6.5F, 7.5F, 12.0F};
    for (std::uint32_t i = 0U; i < kElements; ++i) {
        (*x)[i] = pattern[i % (sizeof(pattern) / sizeof(pattern[0]))] + (0.25F * static_cast<float>(i / 15U));
    }
}

struct Fixture {
    std::vector<infr_graph_slot> slots = std::vector<infr_graph_slot>(2U);
    infr_graph_node node{};
    std::uint32_t inputs[1] = {0U};
    std::uint32_t outputs[1] = {1U};
    std::vector<float> x;
    std::vector<float> y;
    std::vector<unsigned char> workspace_bytes = std::vector<unsigned char>(8192U, 0U);
    infr_workspace workspace{};
    infr_graph graph{};
    /* The cursor after the graph's own slot storage was taken: comparing the forward pass
     * against zero would measure `infr_graph_init`, not the activation's borrow (the same reason
     * `graph_call_count` compares deltas). */
    std::size_t used_before_forward = 0U;

    explicit Fixture(const char* op) {
        fill_input(&x);
        y.assign(kElements, 0.0F);
        const std::uint32_t dims[1] = {kElements};
        for (infr_graph_slot& slot : slots) {
            EXPECT_EQ(INFR_OK, infr_shape_init(&slot.shape, 1U, dims));
            slot.elem_count = kElements;
            slot.dtype = INFR_DTYPE_F32;
        }
        node.op = op;
        node.inputs = inputs;
        node.input_count = 1U;
        node.outputs = outputs;
        node.output_count = 1U;
    }

    infr_status run() {
        EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
        const infr_status status =
            infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), 2U, &node, 1U, &workspace, nullptr, nullptr);
        if (status != INFR_OK) {
            return status;
        }
        void* slot_data = infr_graph_slot_data(&graph, 0U);
        EXPECT_NE(nullptr, slot_data);
        std::memcpy(slot_data, x.data(), x.size() * sizeof(float));
        used_before_forward = infr_workspace_used(&workspace);
        return infr_graph_forward(&graph);
    }

    const float* result() { return static_cast<const float*>(infr_graph_slot_data(&graph, 1U)); }
};

} // namespace

TEST(GraphRelu6, MatchesTheDefinition) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    Fixture probe("relu6");
    ASSERT_EQ(INFR_OK, probe.run());
    const float* y = probe.result();
    ASSERT_NE(nullptr, y);
    for (std::uint32_t i = 0U; i < kElements; ++i) {
        const float x = probe.x[i];
        const float want = x < 0.0F ? 0.0F : (x > 6.0F ? 6.0F : x);
        EXPECT_EQ(0, std::memcmp(&want, &y[i], sizeof(float)))
            << "element " << i << " (x = " << x << ") is not clamp(x, 0, 6)";
    }
    /* Borrowed, not taken: the clamp vector and the epilogue run from workspace and hand it back
     * (INV-8). */
    EXPECT_EQ(probe.used_before_forward, infr_workspace_used(&probe.workspace)) << "relu6 must rewind its scratch";
}

TEST(GraphHardSwish, MatchesTheDefinition) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    Fixture probe("hard_swish");
    ASSERT_EQ(INFR_OK, probe.run());
    const float* y = probe.result();
    ASSERT_NE(nullptr, y);
    std::vector<float> want(kElements);
    for (std::uint32_t i = 0U; i < kElements; ++i) {
        const double x = static_cast<double>(probe.x[i]);
        double clamped = (x / 6.0) + 0.5;
        clamped = clamped < 0.0 ? 0.0 : (clamped > 1.0 ? 1.0 : clamped);
        want[i] = static_cast<float>(x * clamped);
    }
    infr_test::expect_float_buffers_near(want.data(), y, kElements, "hard_swish");
    EXPECT_EQ(probe.used_before_forward, infr_workspace_used(&probe.workspace)) << "hard_swish must rewind its scratch";
}
