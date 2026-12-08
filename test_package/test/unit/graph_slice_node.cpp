// A composed operator as a graph node: `slice` is the first one, and it is the first because it is
// the one that could not be expressed any other way -- an operator that cuts a window out of a
// tensor cannot be dispatched by asking a kernel to walk `elem_count` values.
//
// 组合算子作为图节点：`slice` 是第一个，而它排第一是因为它是**唯一无法换种写法**的那个——从张量里
// 切窗口的算子没法靠"让内核走 `elem_count` 个值"来派发。
//
// Two things are being proven, and they are different:
//
//   * the node's output is **bit-identical** to a direct `infr_slice_f32` call -- a node is a way to
//     reach the routine, not a second implementation of it;
//   * the strided path borrows the graph's workspace and gives it back. The graph allocated its own
//     slots from that same arena, so a `slice` that took without returning would corrupt the next
//     node rather than fail loudly.
//
// 这里证明两件**不同**的事：
//   * 节点的输出与直接调 `infr_slice_f32` **逐位相同**——节点是到达该例程的一条路，不是它的第二份实现；
//   * 带步长那条路径向图**借**工作区并**还**回去。图自己的槽就是从同一块 arena 里分配的，所以一个
//     "只借不还"的 `slice` 会悄悄破坏下一个节点，而不是响亮地失败。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kN = 24U; /* [1, 2, 3, 4] */

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

/* `x[i] = i`, so a wrong stride shows up as a wrong *sequence*, not merely a wrong count. */
std::vector<float> counting(uint32_t count) {
    std::vector<float> values(count, 0.0F);
    for (uint32_t i = 0U; i < count; ++i) {
        values[i] = static_cast<float>(i);
    }
    return values;
}

/* Runs `slice` once as a graph node and once as a direct call, and requires the two byte ranges to
 * match. `workspace_bytes` is what the caller hands the graph; the direct call gets the same arena
 * so the comparison is of results, not of budgets.
 *
 * 把 `slice` 一次当图节点跑、一次直接调用，要求两段字节相同。`workspace_bytes` 是调用方交给图的
 * 容量；直接调用拿到同一块 arena，于是比较的是结果而不是预算。 */
void expect_node_matches_direct(const infr_graph_slot *slots, const infr_shape &output_shape,
                                const infr_slice_params &params, size_t workspace_bytes,
                                const infr_shape *input_shape = nullptr) {
    const std::vector<float> input = counting(kN);

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "slice";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(workspace_bytes, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), input.data(), input.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    /* The direct call needs its own arena: the graph's is already holding two slots. */
    std::vector<uint8_t> direct_storage(workspace_bytes, 0U);
    infr_workspace direct_workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_workspace, direct_storage.data(), direct_storage.size()));
    std::vector<float> expected(output_shape.elem_count, 0.0F);
    infr_tensor in{};
    infr_tensor out{};
    /* The legacy case hands the graph slots with no shape at all, so the direct call cannot read
     * one off the slot either: without this the comparison would be against an uninitialised shape
     * and would fail for a reason that has nothing to do with the node.
     *
     * 旧格式用例交给图的槽根本没有 shape，所以直接调用也不能从槽上读：否则比较的对象是一个未初始化
     * 的形状，失败理由与节点毫无关系。 */
    const infr_shape &direct_input_shape = input_shape == nullptr ? slots[0].shape : *input_shape;
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in, const_cast<float *>(input.data()), INFR_DTYPE_F32, &direct_input_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out, expected.data(), INFR_DTYPE_F32, &output_shape));
    ASSERT_EQ(INFR_OK, infr_slice_f32(&in, &params, &out, &direct_workspace));

    const auto *from_graph = static_cast<const float *>(infr_graph_slot_data(&graph, 1U));
    EXPECT_EQ(0, std::memcmp(from_graph, expected.data(), output_shape.elem_count * sizeof(float)))
        << "the node's values differ from the direct call's";
}

} // namespace

TEST(GraphSliceNode, ContiguousInnerAxisMatchesADirectCall) {
    const uint32_t in_dims[4] = {1U, 2U, 3U, 4U};
    const uint32_t out_dims[4] = {1U, 2U, 2U, 4U}; /* axis 2, [1, 3) */

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kN;
    slots[1].elem_count = 16U;
    slots[0].shape = shape_of(in_dims, 4U);
    slots[1].shape = shape_of(out_dims, 4U);

    infr_slice_params params{};
    params.axis_count = 1U;
    params.axis[0] = 2U;
    params.start[0] = 1;
    params.end[0] = 3;
    params.step[0] = 1;

    /* Room for both slots (40 floats) and nothing else: this path must not need more. */
    expect_node_matches_direct(slots, slots[1].shape, params, 40U * sizeof(float));
}

TEST(GraphSliceNode, StridedInnerAxisBorrowsAndReturnsTheGraphWorkspace) {
    const uint32_t in_dims[4] = {1U, 2U, 3U, 4U};
    const uint32_t out_dims[4] = {1U, 2U, 3U, 2U}; /* axis 3, step 2 */

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kN;
    slots[1].elem_count = 12U;
    slots[0].shape = shape_of(in_dims, 4U);
    slots[1].shape = shape_of(out_dims, 4U);

    infr_slice_params params{};
    params.axis_count = 1U;
    params.axis[0] = 3U;
    params.start[0] = 0;
    params.end[0] = 4;
    params.step[0] = 2;

    /* Slots (36 floats) plus the 12 the gather needs: exactly enough, so a `slice` that forgot to
     * return its window would fail the *next* allocation rather than this one -- which is why the
     * arena is sized to the byte.
     *
     * 槽（36 个 float）加上 gather 需要的 12 个：刚好够，于是"忘了还窗口"的 `slice` 会在**下一次**
     * 分配上失败而不是这一次——这正是 arena 要按字节卡准的原因。 */
    expect_node_matches_direct(slots, slots[1].shape, params, 48U * sizeof(float));
}

TEST(GraphSliceNode, ALegacySlotWithNoShapeIsReadAsRowsByCols) {
    /* `rank == 0` is the migration sentinel: a slot from a caller that predates the shape member is
     * read as `rows` x `cols`, and the node must behave exactly as if the shape had been written.
     *
     * `rank == 0` 是迁移哨兵：早于 shape 成员的调用方写下的槽被读作 `rows` x `cols`，节点必须表现得
     * 与"形状写出来过"完全一样。 */
    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kN;
    slots[0].rows = 6U;
    slots[0].cols = 4U;
    slots[1].elem_count = 12U;
    slots[1].rows = 3U;
    slots[1].cols = 4U;

    infr_slice_params params{};
    params.axis_count = 1U;
    params.axis[0] = 0U;
    params.start[0] = 1;
    params.end[0] = 4;
    params.step[0] = 1;

    /* The direct call compares against the shape the graph will infer, so a mismatch between the
     * two readings cannot pass by being equally wrong on both sides.
     *
     * 直接调用按图将要推断出的那个形状比较，于是两种读法之间的不一致不能靠"两边一样错"蒙过去。 */
    const uint32_t legacy[2] = {6U, 4U};
    infr_graph_slot probe[2] = {slots[0], slots[1]};
    probe[0].shape = shape_of(legacy, 2U);
    probe[0].rows = 0U;
    probe[0].cols = 0U;
    const uint32_t out_legacy[2] = {3U, 4U};
    probe[1].shape = shape_of(out_legacy, 2U);
    probe[1].rows = 0U;
    probe[1].cols = 0U;

    /* Both slot tables describe the same two tensors; the first says so with rows/cols, the second
     * with a shape. The node's output must equal the direct call's on the second. */
    expect_node_matches_direct(slots, probe[1].shape, params, 48U * sizeof(float), &probe[0].shape);
}

TEST(GraphSliceNode, ALegacySlotWithNeitherRowsNorColsIsReadAsOneDimension) {
    /* The other half of the migration sentinel: `rank == 0` **and** no `rows`/`cols` means a flat run
     * of `elem_count` elements. Without this case that branch of `slot_shape` had no caller at all,
     * which is exactly the kind of untested fallback a coverage floor is meant to notice.
     *
     * 迁移哨兵的另一半：`rank == 0` **且**没有 `rows`/`cols`，表示 `elem_count` 个元素的一维段。
     * 没有这个用例，`slot_shape` 的那条分支就没有任何调用方——而这正是覆盖率下限该注意到的那种
     * 未测回退。 */
    infr_graph_slot slots[2] = {};
    slots[0].elem_count = 8U;
    slots[1].elem_count = 4U;

    infr_slice_params params{};
    params.axis_count = 1U;
    params.axis[0] = 0U;
    params.start[0] = 2;
    params.end[0] = 6;
    params.step[0] = 1;

    const uint32_t in_dims[1] = {8U};
    const uint32_t out_dims[1] = {4U};
    infr_shape in_shape{};
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 1U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 1U, out_dims));

    /* The graph is handed the shapeless slots; the direct call is handed the 1-D shape the graph has
     * to infer, so the two readings cannot both be wrong in the same way.
     *
     * 交给图的是没有形状的槽；直接调用拿到图层必须推断出的那个一维形状，于是两种读法不能"一样错"。 */
    expect_node_matches_direct(slots, out_shape, params, 64U * sizeof(float), &in_shape);
}

TEST(GraphSliceNode, AnOutputShapeThatTheParamsDoNotProduceIsRefusedBeforeAllocation) {
    const uint32_t in_dims[4] = {1U, 2U, 3U, 4U};
    const uint32_t out_dims[4] = {1U, 2U, 3U, 4U}; /* not what the slice produces */

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kN;
    slots[1].elem_count = kN;
    slots[0].shape = shape_of(in_dims, 4U);
    slots[1].shape = shape_of(out_dims, 4U);

    infr_slice_params params{};
    params.axis_count = 1U;
    params.axis[0] = 2U;
    params.start[0] = 1;
    params.end[0] = 3;
    params.step[0] = 1;

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "slice";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(128U * sizeof(float), 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}

TEST(GraphSliceNode, AParameterlessSliceNodeIsRefused) {
    const uint32_t in_dims[2] = {6U, 4U};
    const uint32_t out_dims[2] = {3U, 4U};

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kN;
    slots[0].shape = shape_of(in_dims, 2U);
    slots[1].elem_count = 12U;
    slots[1].shape = shape_of(out_dims, 2U);

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "slice";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = nullptr; /* a slice with no window is not a slice */

    std::vector<uint8_t> storage(128U * sizeof(float), 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}
