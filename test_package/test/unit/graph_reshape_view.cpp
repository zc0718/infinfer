// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_reshape_view.cpp
 *
 * @brief [en] `reshape` is a **view**: the output slot is the input's own
 * buffer, so a forward pass moves nothing and the budget does not grow.
 * @brief [zh] `reshape` 是一个**视图**：输出槽就是输入自己的缓冲，所以前向不搬任何东西、
 * 预算也不涨。
 * @note [en] Two things are being bought here, and they fail differently.
 * **Zero copy** is a claim about the pointer: if init ever allocated a second
 * buffer and the forward copied into it, every number would still be right --
 * the only observable would be the address and the bytes used. So the assertion
 * is `data(out) == data(in)`, both read before and after a forward, plus the
 * workspace's own `used_bytes` being exactly one slot wide. **The shape policy**
 * is a claim about which shapes are accepted, and it cannot be derived from
 * memory: on a contiguous buffer **every** same-count reshape keeps the flat
 * element order, so `[2,3] -> [3,2]` would "work" as a view and mean a
 * transpose to nobody. The rule the plan asked for is a policy -- a new axis
 * boundary may only fall where an old one already fell -- and a refusal is what
 * a caller who wanted a transpose gets, instead of a silent reinterpretation.
 * @note [zh] 这里买的是两件事，而它们的失败方式不同。**零拷贝**是关于指针的主张：如果 init
 * 分配了第二块缓冲、前向再拷进去，每个数字都仍然是对的——唯一能观察到差别的只有地址和用掉的
 * 字节数。所以断言是 `data(out) == data(in)`（前向之前与之后各读一次），外加工作区自己的
 * `used_bytes` 恰好只有一个槽那么宽。**形状策略**是关于"接受哪些形状"的主张，而它推导不出内存
 * 里的事实：在连续缓冲上**任何**等元素个数的 reshape 都保持扁平元素序，所以 `[2,3] -> [3,2]`
 * 作为视图"能跑"，只是对任何人都不是转置。计划要的是一条**策略**——新轴的边界只能落在旧边界
 * 已经落过的位置——而想要转置的调用方拿到的是拒绝，不是一个静默的重解释。
 * @since 0.1.0
 */

namespace {

struct View {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(4096U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[2]{};
    infr_shape in_shape{};
    infr_shape out_shape{};
    std::uint32_t inputs[1] = {0U};
    std::uint32_t outputs[1] = {1U};
    infr_graph_node node{};
    infr_graph graph{};

    bool build(std::uint32_t in_rank, const std::uint32_t* in_dims, std::uint32_t out_rank,
               const std::uint32_t* out_dims, infr_graph_mode mode = INFR_GRAPH_EVAL,
               infr_dtype out_dtype = INFR_DTYPE_F32, std::uint32_t operand_count = 1U, uint8_t out_is_parameter = 0U) {
        if ((infr_shape_init(&in_shape, static_cast<std::uint8_t>(in_rank), in_dims) != INFR_OK) ||
            (infr_shape_init(&out_shape, static_cast<std::uint8_t>(out_rank), out_dims) != INFR_OK)) {
            return false;
        }
        slots[0].elem_count = in_shape.elem_count;
        slots[0].shape = in_shape;
        slots[1].elem_count = out_shape.elem_count;
        slots[1].shape = out_shape;
        slots[1].dtype = out_dtype;
        slots[1].is_parameter = out_is_parameter;
        node.op = "reshape";
        node.inputs = inputs;
        node.input_count = operand_count;
        node.outputs = outputs;
        node.output_count = 1U;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return false;
        }
        return infr_graph_init(&graph, mode, slots, 2U, &node, 1U, &workspace, nullptr, nullptr) == INFR_OK;
    }
};

} // namespace

TEST(GraphReshapeView, MatchesTheDefinition) {
    /* `[2,3]` read as `[1,6]`: the same six floats, one row instead of two, and
     * no second buffer anywhere.
     *
     * `[2,3]` 按 `[1,6]` 读：同样的六个 float，两行变一行，而任何地方都没有第二块缓冲。 */
    const std::uint32_t in_dims[2] = {2U, 3U};
    const std::uint32_t out_dims[2] = {1U, 6U};
    View view;
    ASSERT_TRUE(view.build(2U, in_dims, 2U, out_dims));

    /* Init already aliased the slots, and it did not pay for the second one:
     * exactly one slot's worth of workspace is in use.
     *
     * init 已经把两个槽别名起来了，而且没有为第二个槽付钱：用掉的工作区恰好只有一个槽那么多。 */
    EXPECT_EQ(infr_graph_slot_data(&view.graph, 0U), infr_graph_slot_data(&view.graph, 1U));
    EXPECT_EQ(6U * sizeof(float), infr_workspace_used(&view.workspace));

    auto* data = static_cast<float*>(infr_graph_slot_data(&view.graph, 0U));
    for (std::uint32_t i = 0U; i < 6U; ++i) {
        data[i] = static_cast<float>(i) + 0.5F;
    }
    const void* base_before = infr_graph_slot_data(&view.graph, 1U);
    ASSERT_EQ(INFR_OK, infr_graph_forward(&view.graph));

    /* A forward pass changed nothing -- not the pointer, not the bytes -- because
     * a view has nothing to compute. Writing through the input is visible through
     * the output, which is the same statement from the other side.
     *
     * 一次前向什么也没改——指针没改、字节没改——因为视图没有东西要算。从输入写进去的值在输出里
     * 看得见，同一句话反过来讲。 */
    EXPECT_EQ(base_before, infr_graph_slot_data(&view.graph, 1U));
    const auto* through_view = static_cast<const float*>(infr_graph_slot_data(&view.graph, 1U));
    for (std::uint32_t i = 0U; i < 6U; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(i) + 0.5F, through_view[i]);
    }
    data[3] = -7.0F;
    EXPECT_FLOAT_EQ(-7.0F, through_view[3]);
    EXPECT_EQ(6U * sizeof(float), infr_workspace_used(&view.workspace)) << "a forward pass must not allocate";

    /* And the shape the view reports is the one that was declared for it, with the
     * input's element count: that is the only thing the view changes, which is why
     * the shape lives in the slot table and not in the bytes.
     *
     * 而视图报出的形状就是为它声明的那个，元素个数与输入相同：这是视图唯一改掉的东西，也正是
     * 形状住在槽表里、不在字节里的原因。 */
    EXPECT_EQ(2U, view.out_shape.rank);
    EXPECT_EQ(1U, view.out_shape.dims[0]);
    EXPECT_EQ(6U, view.out_shape.dims[1]);
    EXPECT_EQ(view.in_shape.elem_count, view.out_shape.elem_count);
}

TEST(GraphReshapeView, AShapeThatWouldHaveToReorderIsRefused) {
    const std::uint32_t row_dims[2] = {2U, 3U};

    /* `[2,3] -> [3,2]`: the flat bytes are the same six floats, so this would
     * "work" as a view -- and every caller who wrote it wanted a transpose. It is
     * refused by name instead.
     *
     * `[2,3] -> [3,2]`：扁平的字节同样是那六个 float，所以它作为视图"能跑"——而写下它的
     * 每个调用方想要的是转置。它被具名拒绝。 */
    const std::uint32_t swapped[2] = {3U, 2U};
    View transposed;
    EXPECT_FALSE(transposed.build(2U, row_dims, 2U, swapped));

    /* A split is refused by the same rule, deliberately: what this row accepts is
     * "group the axes, do not cut them". Widening it waits for a decoder that
     * needs a head split as a node.
     *
     * 拆分被同一条规则拒掉，且是有意的：本行接受的是"把轴分组、不去切开"。放宽它要等一个
     * 需要把按头拆分做成节点的解码器。 */
    const std::uint32_t flat[1] = {6U};
    const std::uint32_t split[2] = {2U, 3U};
    View splitted;
    EXPECT_FALSE(splitted.build(1U, flat, 2U, split));

    /* A merge is the accepted direction, so the refusal above is about the
     * boundary and not about rank.
     *
     * 合并是可接受的方向，所以上面的拒绝是关于边界、不是关于秩。 */
    View merged;
    EXPECT_TRUE(merged.build(2U, row_dims, 1U, flat));

    /* Element count is not a free axis: six floats do not become five.
     *
     * 元素个数不是自由轴：六个 float 不会变成五个。 */
    const std::uint32_t short_dims[1] = {5U};
    View truncated;
    EXPECT_FALSE(truncated.build(2U, row_dims, 1U, short_dims));
}

TEST(GraphReshapeView, EveryRefusalHasItsOwnReason) {
    const std::uint32_t row_dims[2] = {2U, 3U};
    const std::uint32_t out_dims[2] = {1U, 6U};

    /* Two operands: a view of two tensors is not a view.
     *
     * 两个操作数：两个张量的视图不是视图。 */
    View two_operands;
    EXPECT_FALSE(two_operands.build(2U, row_dims, 2U, out_dims, INFR_GRAPH_EVAL, INFR_DTYPE_F32, 2U));

    /* An int8 slot cannot view an fp32 buffer: the shapes would agree and the bytes
     * would not.
     *
     * int8 槽看不了 fp32 的缓冲：形状会相符，字节不会。 */
    View wrong_dtype;
    EXPECT_FALSE(wrong_dtype.build(2U, row_dims, 2U, out_dims, INFR_GRAPH_EVAL, INFR_DTYPE_I8));

    /* A view cannot own persist bytes: the parameter flag says "these bytes are
     * mine", and the whole point of a view is that they are not.
     *
     * 视图不能拥有持久字节：参数标志说的是"这些字节是我的"，而视图的要点恰恰是它们不是。 */
    View parameter_view;
    EXPECT_FALSE(parameter_view.build(2U, row_dims, 2U, out_dims, INFR_GRAPH_EVAL, INFR_DTYPE_F32, 1U, 1U));

    /* And the other direction of the boundary rule: a leading 1 on the **input**
     * is skipped, so `[1,6] -> [6]` is the merge it looks like.
     *
     * 而边界规则的另一个方向：**输入**上的前导 1 被跳过，所以 `[1,6] -> [6]` 就是它看上去的那个
     * 合并。 */
    const std::uint32_t padded[2] = {1U, 6U};
    const std::uint32_t flat[1] = {6U};
    View unpadded;
    EXPECT_TRUE(unpadded.build(2U, padded, 1U, flat));
}

TEST(GraphReshapeView, ATrainingGraphCannotCarryAView) {
    /* The reverse pass would have to write the output's gradient into the input's
     * buffer, and no reverse row says it does. Refusing keeps `reshape` one
     * operator instead of two under one name.
     *
     * 反向趟得把输出的梯度写进输入的缓冲，而没有任何反向行说它这么做。拒绝让 `reshape`
     * 继续是一个算子，而不是一个名字底下住两个。 */
    const std::uint32_t in_dims[2] = {2U, 3U};
    const std::uint32_t out_dims[2] = {1U, 6U};
    View grad;
    EXPECT_FALSE(grad.build(2U, in_dims, 2U, out_dims, INFR_GRAPH_GRAD));
}
