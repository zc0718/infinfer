// `softmax` as a graph node -- the third composed operator a node can name, and the cheapest to
// validate: it preserves the shape, so the graph only has to compare extents and bounds-check one
// axis.
//
// `softmax` 作为图节点——第三个可被节点点名的组合算子，也是最好校验的一个：它保持形状，所以图层只需比较
// 尺寸、给一条轴查界。
//
// "The node equals a direct call" is necessary but not sufficient here, and the difference matters:
// the two paths run the **same routine**, so that comparison proves the wiring and says nothing
// about the arithmetic. The arithmetic is asserted independently -- every slice of the chosen axis
// sums to one, and a non-uniform input stays non-uniform (a body that returned a constant would sum
// to one too, which is why the second assertion exists).
//
// "节点等于直接调用"在这里必要但不充分，而这个区别很重要：两条路跑的是**同一个例程**，所以那个比较
// 证明的是接线，对算术什么也没说。算术单独断言——所选轴的每一片和为 1，且非均匀输入保持非均匀（一个
// 返回常量的体会让和也为 1，这就是第二条断言存在的理由）。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kRows = 2U;
constexpr uint32_t kCols = 4U;
constexpr uint32_t kCount = kRows * kCols;

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

} // namespace

TEST(GraphSoftmaxNode, EachRowSumsToOneAndIsNotConstant) {
    const uint32_t dims[2] = {kRows, kCols};

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kCount;
    slots[1].elem_count = kCount;
    slots[0].shape = shape_of(dims, 2U);
    slots[1].shape = shape_of(dims, 2U);

    infr_softmax_params params{};
    params.axis = 1U; /* the row axis: one slice per row */

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "softmax";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    /* Rows far apart, so a softmax that ignored the axis (or that copied one row into both) cannot
     * match both rows.
     *
     * 两行相差很远，于是忽略轴的、或把一行抄进两行的 softmax 无法同时对上两行。 */
    const std::vector<float> input = {0.0F, 1.0F, 2.0F, 3.0F, -3.0F, -2.0F, -1.0F, 0.0F};

    std::vector<uint8_t> storage((kCount * 2U + kCols + 2U) * sizeof(float), 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), input.data(), input.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto *y = static_cast<const float *>(infr_graph_slot_data(&graph, 1U));
    for (uint32_t row = 0U; row < kRows; ++row) {
        float total = 0.0F;
        for (uint32_t col = 0U; col < kCols; ++col) {
            total += y[(row * kCols) + col];
        }
        EXPECT_NEAR(1.0F, total, 1e-6F) << "row " << row;
        /* Not uniform: the first row's inputs are `0,1,2,3`, so its outputs must be increasing. A
         * body that returned `1/cols` everywhere would satisfy the sum and fail here.
         *
         * 非均匀：第一行输入是 `0,1,2,3`，所以它的输出必须递增。到处返回 `1/cols` 的体会满足求和、
         * 在这里失败。 */
        EXPECT_LT(y[(row * kCols) + 0U], y[(row * kCols) + (kCols - 1U)]) << "row " << row;
    }

    /* And the wiring claim, weaker by construction but still worth asserting: the same routine
     * called directly gives the same bytes.
     *
     * 以及接线主张——按构造更弱，但仍值得断言：直接调用同一个例程得到同样的字节。 */
    std::vector<float> expected(kCount, 0.0F);
    infr_tensor in{};
    infr_tensor out{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in, const_cast<float *>(input.data()), INFR_DTYPE_F32, &slots[0].shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out, expected.data(), INFR_DTYPE_F32, &slots[1].shape));
    std::vector<uint8_t> direct_storage((kCols + 2U) * sizeof(float), 0U);
    infr_workspace direct_workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_workspace, direct_storage.data(), direct_storage.size()));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&in, &params, &out, &direct_workspace));
    EXPECT_EQ(0, std::memcmp(y, expected.data(), kCount * sizeof(float)));
}

TEST(GraphSoftmaxNode, AnAxisOutsideTheRankIsRefusedBeforeAllocation) {
    const uint32_t dims[2] = {kRows, kCols};

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kCount;
    slots[1].elem_count = kCount;
    slots[0].shape = shape_of(dims, 2U);
    slots[1].shape = shape_of(dims, 2U);

    infr_softmax_params params{};
    params.axis = 2U; /* rank is 2 */

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "softmax";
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

TEST(GraphSoftmaxNode, AnOutputShapeThatDiffersFromTheInputIsRefused) {
    const uint32_t in_dims[2] = {kRows, kCols};
    const uint32_t out_dims[2] = {kCols, kRows}; /* transposed, not softened */

    infr_graph_slot slots[2] = {};
    slots[0].elem_count = kCount;
    slots[1].elem_count = kCount;
    slots[0].shape = shape_of(in_dims, 2U);
    slots[1].shape = shape_of(out_dims, 2U);

    infr_softmax_params params{};
    params.axis = 1U;

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "softmax";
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
