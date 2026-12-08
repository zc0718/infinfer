// `pack` as a graph node: the operator that gives its result an axis none of
// its operands has.
//
// `pack` 作为图节点：那个给结果一条它任何操作数都没有的轴的算子。
//
// It is the difference between this row and `concat`, stated as a test: a
// concatenation joins along an axis the operands already have, a stack inserts
// one they do not, so the same bytes in the same operand order land at
// different offsets. The forward needs no routine and no new kernel -- every
// run of it is one registered `copy` call -- which is what the matrix row's
// `uses: [copy]` claims.
//
// 它与 `concat`
// 的区别，在这里写成一条测试：拼接沿操作数**已有**的轴合并，堆叠插入一条它们没有的轴，
// 于是同样的字节、同样的操作数顺序落在不同的偏移上。前向不需要例程、也不需要新内核——它的每一段都是
// 一次已注册的 `copy` 调用——那正是矩阵行里 `uses: [copy]` 声称的东西。
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kRows = 2U;
constexpr uint32_t kCols = 3U;
constexpr uint32_t kParts = 2U;

/* Two `[rows, cols]` planes stacked along a **new** axis at position 1: `[rows,
 * parts, cols]`. The axis is deliberately not at either end, so both the outer
 * extent (rows) and the inner run (cols) are larger than one and the run loop
 * cannot pass by walking a single contiguous block.
 *
 * 两个 `[行, 列]` 平面沿位置 1 的**新**轴堆叠：`[行, 个数,
 * 列]`。这条轴刻意不放在两端，于是外层 长度（行）与内层段长（列）都大于
 * 1，循环没法靠"搬一整块连续的"蒙对。
 */
struct Fixture {
    infr_graph_slot slots[3] = {};
    infr_graph_node node{};
    uint32_t inputs[2] = {0U, 1U};
    uint32_t outputs[1] = {2U};
    infr_pack_params params{1U, kParts};

    Fixture() {
        const uint32_t part_dims[2] = {kRows, kCols};
        const uint32_t out_dims[3] = {kRows, kParts, kCols};
        for (uint32_t i = 0U; i < kParts; ++i) {
            EXPECT_EQ(INFR_OK, infr_shape_init(&slots[i].shape, 2U, part_dims));
            slots[i].elem_count = kRows * kCols;
            slots[i].dtype = INFR_DTYPE_F32;
        }
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 3U, out_dims));
        slots[2].elem_count = kRows * kParts * kCols;
        slots[2].dtype = INFR_DTYPE_F32;

        node.op = "pack";
        node.inputs = inputs;
        node.input_count = kParts;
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
        /* `pack` reaches a **kernel** rather than a routine, and registering the rows is the
         * caller's job everywhere else in this library (every routine does it at its own entry
         * because it is the one that needs the rows). Saying it here is what makes "the graph asks
         * the registry for `copy`" testable instead of accidental.
         *
         * `pack` 够到的是**内核**而不是例程，而注册这些行在这库别处都是调用方的事（每个例程在自己入口
         * 做，因为它才是需要那些行的那个）。在这里说出来，才让"图向注册表要 `copy`"成为可测的而不是碰巧
         * 成立的。 */
        EXPECT_EQ(INFR_OK, infr_kernel_init());
    }
};

/* Two planes whose values encode their own coordinates: the first is `10*row +
 * col`, the second `100 + 10*row + col`. A stack that swapped the operands, or
 * that inserted the axis at 0 or 2 instead of 1, produces a different sequence
 * of numbers in the same slot, so every wrong answer here is distinguishable
 * from every other.
 *
 * 两个平面各自的值编码自己的坐标：第一个是 `10*行 + 列`，第二个是 `100 + 10*行
 * + 列`。把操作数顺序 弄反、或把轴插在 0 或 2 而不是 1
 * 的堆叠，会在同一个槽里给出另一串数字，于是这里每个错误答案都与别的
 * 错误答案区分得开。
 */
const std::vector<float> kPlane0 = {0.0F, 1.0F, 2.0F, 10.0F, 11.0F, 12.0F};
const std::vector<float> kPlane1 = {100.0F, 101.0F, 102.0F, 110.0F, 111.0F, 112.0F};

} // namespace

TEST(GraphPackNode, StacksTwoPlanesAlongANewAxis) {
    Fixture probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U, &regions.workspace,
                                       nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kPlane0.data(), kPlane0.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kPlane1.data(), kPlane1.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    for (uint32_t row = 0U; row < kRows; ++row) {
        for (uint32_t part = 0U; part < kParts; ++part) {
            for (uint32_t col = 0U; col < kCols; ++col) {
                const uint32_t at = ((row * kParts) + part) * kCols + col;
                const float expected = (part == 0U ? kPlane0 : kPlane1)[(row * kCols) + col];
                EXPECT_EQ(expected, y[at]) << "row " << row << " part " << part << " col " << col;
            }
        }
    }
    /* The two planes must not have been interleaved **per element**: a run length
   * of 1 would give a plausible-looking tensor whose every other value came
   * from the other operand. Checking the middle of a run rather than its first
   * element is what separates that answer from this one.
   *
   * 两个平面也不能被**逐元素**交错：段长为 1
   * 的实现会给出一个看起来很合理的张量，而它每隔一个值就
   * 来自另一个操作数。检查一段的中间而不是它的第一个元素，正是把那个答案与这个答案分开的东西。
   */
    EXPECT_EQ(1.0F, y[1U]);
    EXPECT_EQ(101.0F, y[4U]);
}

TEST(GraphPackNode, TheAxisMayBeAppendedAfterTheLastOne) {
    /* `axis == rank` is the other end of the same loop: every extent is outside,
   * so each operand becomes one run of its whole element count. It is legal in
   * TFLite and it is the case where a run loop that used the operand's rank
   * instead of the product would write one element.
   *
   * `axis == 秩`
   * 是同一个循环的另一端：所有轴长都在外层，于是每个操作数变成"整个元素数"的一段。
   * 它在 TFLite
   * 里合法，也正是"用秩而不是乘积做段数"的循环只会写一个元素的那种情形。 */
    Fixture probe;
    probe.params.axis = 2U;
    const uint32_t out_dims[3] = {kRows, kCols, kParts};
    probe.slots[2].shape = infr_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&probe.slots[2].shape, 3U, out_dims));
    probe.slots[2].elem_count = kRows * kCols * kParts;

    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U, &regions.workspace,
                                       nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kPlane0.data(), kPlane0.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kPlane1.data(), kPlane1.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    for (uint32_t i = 0U; i < kRows * kCols; ++i) {
        EXPECT_EQ(kPlane0[i], y[(i * kParts) + 0U]);
        EXPECT_EQ(kPlane1[i], y[(i * kParts) + 1U]);
    }
}

TEST(GraphPackNode, Int8BytesAreCopiedAndNotConverted) {
    /* An int8 stack is the case that says what this operator is: it moves bytes, so it must produce
     * the operands' own bytes even though their scale is a real number and the two operands are
     * different tensors. A version that went through the float path would round every value to its
     * scale and the result would be plausible and wrong -- which is why the fixture uses values that
     * are far from the scale's grid.
     *
     * int8 堆叠正是说明这个算子是什么的那种情形：它搬字节，所以必须产出操作数自己的字节，尽管它们的
     * scale 是一个实数、尽管两个操作数不是同一个张量。走过浮点路的实现会把每个值按 scale 取整，结果
     * 看起来合理却是错的——夹具因此用了远离 scale 网格的取值。
     */
    Fixture probe;
    for (uint32_t i = 0U; i < 2U; ++i) {
        probe.slots[i].dtype = INFR_DTYPE_I8;
        probe.slots[i].quant.kind = INFR_QUANT_PER_TENSOR;
        probe.slots[i].quant.scale = 0.25F;
    }
    probe.slots[2].dtype = INFR_DTYPE_I8;
    probe.slots[2].quant.kind = INFR_QUANT_PER_TENSOR;
    probe.slots[2].quant.scale = 0.25F;

    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U, &regions.workspace,
                                       nullptr, nullptr));
    const std::vector<int8_t> first = {-128, -1, 0, 1, 127, 42};
    const std::vector<int8_t> second = {7, -7, 11, -11, 13, -13};
    std::memcpy(infr_graph_slot_data(&graph, 0U), first.data(), first.size());
    std::memcpy(infr_graph_slot_data(&graph, 1U), second.data(), second.size());
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const int8_t*>(infr_graph_slot_data(&graph, 2U));
    for (uint32_t row = 0U; row < kRows; ++row) {
        for (uint32_t col = 0U; col < kCols; ++col) {
            const uint32_t run = (row * kParts) * kCols;
            EXPECT_EQ(first[(row * kCols) + col], y[run + col]) << "row " << row << " col " << col;
            EXPECT_EQ(second[(row * kCols) + col], y[run + kCols + col]) << "row " << row << " col " << col;
        }
    }
}

TEST(GraphPackNode, AnOutputThatIsNotTheStackedShapeIsRefusedAtInit) {
    /* Three ways to be wrong, each refused by a different clause: an output whose
   * axis extent is not the operand count, an output that kept the operand's
   * rank (so there is no new axis), and parameters that disagree with the
   * operand list. The third is the one that would read past the array if it
   * were accepted, which is why it is checked rather than trusted.
   *
   * 三种错法，各自被不同的子句拒绝：轴长不是操作数个数的输出、保持操作数秩的输出（于是没有新轴）、
   * 以及与操作数列表不一致的参数。第三种正是若被接受就会读过数组末尾的那种，所以它被检查而不是被信任。
   */
    {
        Fixture probe;
        const uint32_t wrong_axis[3] = {kRows, kParts + 1U, kCols};
        probe.slots[2].shape = infr_shape{};
        ASSERT_EQ(INFR_OK, infr_shape_init(&probe.slots[2].shape, 3U, wrong_axis));
        probe.slots[2].elem_count = kRows * (kParts + 1U) * kCols;
        Regions regions;
        infr_graph graph{};
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U,
                                                             &regions.workspace, nullptr, nullptr));
    }
    {
        Fixture probe;
        const uint32_t no_new_axis[2] = {kRows, kCols};
        probe.slots[2].shape = infr_shape{};
        ASSERT_EQ(INFR_OK, infr_shape_init(&probe.slots[2].shape, 2U, no_new_axis));
        probe.slots[2].elem_count = kRows * kCols;
        Regions regions;
        infr_graph graph{};
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U,
                                                             &regions.workspace, nullptr, nullptr));
    }
    {
        Fixture probe;
        probe.params.values_count = kParts + 1U;
        Regions regions;
        infr_graph graph{};
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U,
                                                             &regions.workspace, nullptr, nullptr));
    }
}
