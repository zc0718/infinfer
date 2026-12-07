// The boundary operators: the one place a node may have an input and an output of different types.
//
// `graph_exec.cpp` refused every mixed node with a single rule, and that rule was right for every
// ordinary operator -- an int8 kernel body casts its pointers without looking. It was wrong for the
// two operators whose *job* is to change the type, which made a mixed-precision graph (int8 weights,
// fp32 normalisation) inexpressible (ADR-011). These tests pin the exception and, just as
// importantly, pin that the exception did not leak into the rule.
//
// 边界算子：一个节点的输入与输出允许不同类型的唯一地方。
//
// `graph_exec.cpp` 用一条规则拒绝了所有混合节点，而那条规则对每个普通算子都是对的——int8 内核体
// 直接强转指针、不做判断。对两个"职责就是换类型"的算子它却是错的，于是混合精度图（int8 权重、fp32
// 归一化）不可表达（ADR-011）。这几条用例钉住这个例外，也同样钉住"例外没有漏进规则里"。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kN = 4;

/* x(f32) --quantize--> q(i8) --dequantize--> y(f32) */
const uint32_t kIn0[1] = {0};
const uint32_t kIn1[1] = {1};
const uint32_t kOut1[1] = {1};
const uint32_t kOut2[1] = {2};

const infr_graph_node kBoundaryNodes[2] = {
    {.op = "quantize", .inputs = kIn0, .input_count = 1, .outputs = kOut1, .output_count = 1},
    {.op = "dequantize", .inputs = kIn1, .input_count = 1, .outputs = kOut2, .output_count = 1},
};

/* The same slots, but the only node is one that must **not** be allowed to change type. */
const infr_graph_node kReluMixedNodes[1] = {
    {.op = "relu", .inputs = kIn0, .input_count = 1, .outputs = kOut1, .output_count = 1},
};

/* A boundary node that does not change the type. */
const infr_graph_node kSameTypeNodes[1] = {
    {.op = "quantize", .inputs = kIn0, .input_count = 1, .outputs = kOut2, .output_count = 1},
};

constexpr float kScale = 0.25F;
constexpr int32_t kZeroPoint = -3;

infr_graph_slot make_f32_slot(uint32_t count) {
    infr_graph_slot slot{};
    slot.elem_count = count;
    slot.dtype = INFR_DTYPE_F32;
    slot.quant.kind = INFR_QUANT_NONE;
    return slot;
}

infr_graph_slot make_i8_slot(uint32_t count, int32_t zero_point) {
    infr_graph_slot slot{};
    slot.elem_count = count;
    slot.dtype = INFR_DTYPE_I8;
    slot.quant.kind = INFR_QUANT_PER_TENSOR;
    slot.quant.scale = kScale;
    slot.quant.zero_point = zero_point;
    return slot;
}

class GraphBoundary : public ::testing::Test {
  protected:
    void SetUp() override {
        /* The registry is process-wide and empty until `infr_kernel_init`, and the executor looks
         * bodies up by `(name, dtype, quant)` -- without this every node reports UNSUPPORTED for a
         * reason that has nothing to do with the dtype rule under test.
         * 注册表是进程级的、`infr_kernel_init` 之前是空的，而执行器按 `(名字, dtype, quant)` 查体
         * ——不初始化的话每个节点都会报 UNSUPPORTED，而那个原因与这里要测的 dtype 规则无关。 */
        ASSERT_EQ(INFR_OK, infr_kernel_init());
    }

    alignas(8) std::uint8_t workspace_bytes[4096] = {};
    unsigned char arena[4096] = {};
};

TEST_F(GraphBoundary, RoundTripsThroughABoundaryPairAndTheBytesAreTheQuantisedFloats) {
    const infr_graph_slot slots[3] = {make_f32_slot(kN), make_i8_slot(kN, kZeroPoint),
                                      make_f32_slot(kN)};
    const float x[kN] = {-0.5F, 0.0F, 0.25F, 1.0F};

    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, kBoundaryNodes, 2U,
                                      &workspace, nullptr, nullptr));

    auto* x_slot = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
    ASSERT_NE(nullptr, x_slot);
    std::memcpy(x_slot, x, sizeof(x));
    const infr_status ran = infr_graph_forward(&graph);
    ASSERT_EQ(INFR_OK, ran) << infr_status_str(ran);

    /* `quantize` is `round(value / scale) + zero_point`, clamped: the byte is what a real int8
     * tensor would hold, not the float reinterpreted.
     * `quantize` 是 `round(value / scale) + zero_point` 再夹住：这个字节是真实 int8 张量会存的
     * 东西，不是把 float 重新解释一遍。 */
    const int8_t* q = static_cast<const int8_t*>(infr_graph_slot_data(&graph, 1U));
    ASSERT_NE(nullptr, q);
    const int8_t want_bytes[kN] = {-5, -3, -2, 1};
    for (uint32_t i = 0U; i < kN; ++i) {
        EXPECT_EQ(static_cast<int>(want_bytes[i]), static_cast<int>(q[i])) << "byte " << i;
    }

    /* And the way back: `(byte - zero_point) * scale`, so the round trip lands within half a step.
     * 回来的路：`(byte - zero_point) * scale`，于是往返落在半个步长之内。 */
    const float* y = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    ASSERT_NE(nullptr, y);
    for (uint32_t i = 0U; i < kN; ++i) {
        EXPECT_NEAR(x[i], y[i], kScale * 0.5F + 1e-6F) << "element " << i;
    }
    /* The slots stay allocated for as long as the graph object is live (they belong to it, not to
     * the call), so this is not "the workspace went back to zero" -- that is an operator-level
     * property. What matters here is that the graph ran to completion.
     * 槽在 graph 对象存活期间一直占着工作区（它们属于对象、不属于某一次调用），所以这里不是
     * "工作区回到零"——那是算子级的性质。这里要的是"图跑完了"。 */
    EXPECT_GT(infr_workspace_used(&workspace), 0U);
}

TEST_F(GraphBoundary, RefusesAMixedNodeOutsideTheBoundaryTable) {
    /* `relu` reads f32 and would write i8: the exact shape the old blanket rule existed to catch,
     * and it must still be caught. If this test ever passes a graph, the exception leaked.
     * `relu` 读 f32 却要写 i8：正是那条旧的一刀切规则要挡的形状，它必须仍被挡住。这条用例一旦
     * 让图通过，就说明例外漏进了规则里。 */
    const infr_graph_slot slots[2] = {make_f32_slot(kN), make_i8_slot(kN, kZeroPoint)};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, kReluMixedNodes, 1U, &workspace,
                              nullptr, nullptr));
}

TEST_F(GraphBoundary, RefusesABoundaryNodeThatDoesNotChangeTheType) {
    /* f32 -> f32 through `quantize` is a caller who meant `copy`; reinterpreting the bytes silently
     * is exactly the class of bug the rule exists for.
     * f32 -> f32 走 `quantize` 是"调用方要的是 `copy`"；悄悄重新解释字节正是这条规则要防的那类缺陷。 */
    const infr_graph_slot slots[3] = {make_f32_slot(kN), make_i8_slot(kN, kZeroPoint),
                                      make_f32_slot(kN)};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, kSameTypeNodes, 1U, &workspace,
                              nullptr, nullptr));
}

TEST_F(GraphBoundary, RefusesToQuantiseInsideATrainingGraph) {
    /* A quantiser is a step function; a straight-through estimator would be a training-path
     * decision this library has not taken (C3). GRAD mode says so instead of pretending.
     * 量化是阶跃函数；直通估计是本库还没做的训练路径决定（C3）。GRAD 模式把它说出来，而不是假装。 */
    const infr_graph_slot slots[3] = {make_f32_slot(kN), make_i8_slot(kN, kZeroPoint),
                                      make_f32_slot(kN)};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, arena, sizeof(arena)));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, slots, 3U, kBoundaryNodes, 2U, nullptr,
                              &activation, nullptr));
}

TEST_F(GraphBoundary, RefusesAnIntegerSideWithoutAQuantisationRecord) {
    /* `dequantize` reads the integer slot, so the record it needs is on the **input** side -- the
     * check that looks at the output cannot see it. A graph input the caller never described is
     * refused at init, which is the one place that answers "can this graph run".
     * `dequantize` 读的是整数槽，所以它要的记录在**输入**那侧——看输出的那条检查看不到它。调用方
     * 从没描述过的图输入在 init 就被拒，那是回答"这张图能不能跑"的唯一地方。 */
    infr_graph_slot slabs[3] = {make_f32_slot(kN), make_i8_slot(kN, kZeroPoint), make_f32_slot(kN)};
    slabs[1].quant.kind = INFR_QUANT_NONE;
    slabs[1].quant.scale = 0.0F;
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slabs, 3U, kBoundaryNodes, 2U, &workspace,
                              nullptr, nullptr));
}

TEST_F(GraphBoundary, DequantisesOneSlicePerChannelWithThatSlicesOwnScale) {
    /* A **per-channel** record on a boundary operator, which is the shape a decoder needs when its
     * weights are quantised per output row: one scale per outermost-axis entry, resolved by the
     * graph layer rather than by the kernel (no kernel signature carries an axis). The arithmetic
     * under test is only the slicing -- `(code - zero) * scale` is the body's, tested elsewhere.
     *
     * 边界算子上的**逐通道**记录，正是解码器权重按输出行量化时需要的形状：最外层轴每个条目一个
     * scale，由图层解析而不是由内核（内核签名里不带轴）。这里被测的算术只有切片本身——
     * `(码 - 零点) * scale` 属于内核体，在别处已测。 */
    constexpr uint32_t kRows = 2;
    constexpr uint32_t kCols = 2;
    const float row_scales[kRows] = {0.5F, 2.0F};
    infr_graph_slot slabs[2] = {make_i8_slot(kRows * kCols, 0), make_f32_slot(kRows * kCols)};
    slabs[0].quant.kind = INFR_QUANT_PER_CHANNEL;
    slabs[0].quant.channel_scales = row_scales;
    slabs[0].quant.channel_count = kRows;
    slabs[0].quant.axis = 0U;
    /* The per-tensor field stays filled on purpose: it is what a reader that ignored the table
     * would use, and a body reading it instead would produce two rows at the same step.
     *
     * 逐张量那一格刻意仍填着：那正是"无视那张表"的读取器会用的值，而真去读它的体会让两行共用
     * 同一个步长。 */
    slabs[0].quant.scale = 7.0F;
    const uint32_t in0[1] = {0};
    const uint32_t out1[1] = {1};
    const infr_graph_node one_node[1] = {
        {.op = "dequantize", .inputs = in0, .input_count = 1, .outputs = out1, .output_count = 1},
    };

    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slabs, 2U, one_node, 1U, &workspace,
                                       nullptr, nullptr));
    auto* codes = static_cast<int8_t*>(infr_graph_slot_data(&graph, 0U));
    ASSERT_NE(nullptr, codes);
    const int8_t bytes[kRows * kCols] = {1, 2, 3, 4};
    std::memcpy(codes, bytes, sizeof(bytes));

    const infr_status ran = infr_graph_forward(&graph);
    ASSERT_EQ(INFR_OK, ran) << infr_status_str(ran);

    const float* y = static_cast<const float*>(infr_graph_slot_data(&graph, 1U));
    ASSERT_NE(nullptr, y);
    /* 1*0.5, 2*0.5 then 3*2, 4*2 -- and **not** 1*7, which is what the per-tensor field would give.
     * 1*0.5、2*0.5，然后 3*2、4*2——**不是** 1*7，那才是读逐张量那一格会得到的数。 */
    EXPECT_NEAR(0.5F, y[0], 1e-6F);
    EXPECT_NEAR(1.0F, y[1], 1e-6F);
    EXPECT_NEAR(6.0F, y[2], 1e-6F);
    EXPECT_NEAR(8.0F, y[3], 1e-6F);
}

TEST_F(GraphBoundary, RefusesAPerChannelRecordThatDoesNotDivideTheTensor) {
    /* Three scales over four elements is a table whose stride nobody can agree on: refusing it is
     * the alternative to silently reading row 1 with row 0's step, which produces numbers and no
     * error.
     *
     * 四个元素配三个 scale，是一张谁的步长都对不上的表：拒绝它，是"悄悄用第 0 行的步长读第 1
     * 行"的替代——后者会产出数字且不报错。 */
    const float row_scales[3] = {0.5F, 1.0F, 2.0F};
    infr_graph_slot slabs[2] = {make_i8_slot(kN, 0), make_f32_slot(kN)};
    slabs[0].quant.kind = INFR_QUANT_PER_CHANNEL;
    slabs[0].quant.channel_scales = row_scales;
    slabs[0].quant.channel_count = 3U;
    const uint32_t in0[1] = {0};
    const uint32_t out1[1] = {1};
    const infr_graph_node one_node[1] = {
        {.op = "dequantize", .inputs = in0, .input_count = 1, .outputs = out1, .output_count = 1},
    };
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slabs, 2U, one_node, 1U, &workspace,
                                       nullptr, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_forward(&graph));
}

} // namespace
