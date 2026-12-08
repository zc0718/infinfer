// `shape` as a graph node: the operator that returns data **about** a tensor rather than from it.
//
// `shape` 作为图节点：那个返回**关于**张量的数据、而不是从张量算出的值的算子。
//
// It is the only row whose output slot is int32 while its operand is f32. That is not a mixed
// precision node -- it is a dims vector -- which is why the graph's "one dtype per node" rule has a
// table cell (`index_output`) rather than a name comparison, and why the "an integer slot needs a
// scale" rule has the same single exception.
//
// 它是唯一一个输出槽是 int32、操作数是 f32 的行。那不是混合精度节点——那是一条各轴长度向量——这正
// 是图层的"一节点一 dtype"规则用一格表单元（`index_output`）而不是一次名字比较的原因，也是"整数槽
// 需要 scale"那条规则只有同一处例外的原因。
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kA = 2U;
constexpr uint32_t kB = 3U;
constexpr uint32_t kC = 4U;
constexpr uint32_t kCount = kA * kB * kC;

struct Fixture {
    infr_graph_slot slots[2] = {};
    infr_graph_node node{};
    uint32_t inputs[1] = {0U};
    uint32_t outputs[1] = {1U};

    Fixture() {
        const uint32_t x_dims[3] = {kA, kB, kC};
        const uint32_t y_dims[1] = {3U};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 3U, x_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 1U, y_dims));
        slots[0].elem_count = kCount;
        slots[0].dtype = INFR_DTYPE_F32;
        /* The **only** output in the tree that is int32 with an f32 operand.
         *
         * 全树唯一一个"操作数 f32、输出 int32"的槽。 */
        slots[1].elem_count = 3U;
        slots[1].dtype = INFR_DTYPE_I32;

        node.op = "shape";
        node.inputs = inputs;
        node.input_count = 1U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = nullptr;
    }
};

} // namespace

TEST(GraphShapeNode, TheExtentsComeOutAsInt32) {
    Fixture probe;
    std::vector<uint8_t> storage(256U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U, &workspace, nullptr, nullptr));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* dims = static_cast<const int32_t*>(infr_graph_slot_data(&graph, 1U));
    EXPECT_EQ(static_cast<int32_t>(kA), dims[0]);
    EXPECT_EQ(static_cast<int32_t>(kB), dims[1]);
    EXPECT_EQ(static_cast<int32_t>(kC), dims[2]);
}

TEST(GraphShapeNode, AnOutputThatIsNotADimsVectorIsRefused) {
    /* Two ways to be wrong, and they fail for different reasons: an output that is not int32 would
     * be a computed tensor (so the cell does not apply), and an output whose extent is not the
     * input's rank would write the wrong number of dims.
     *
     * 两种错法，失败的原因不同：不是 int32 的输出等于一个算出来的张量（那一格就不适用），而长度不是
     * 输入秩的输出会写错个数的轴长。 */
    Fixture probe;
    probe.slots[1].dtype = INFR_DTYPE_F32;
    std::vector<uint8_t> storage(256U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U, &workspace, nullptr, nullptr));

    Fixture short_probe;
    const uint32_t two_dims[1] = {2U};
    short_probe.slots[1].shape = infr_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&short_probe.slots[1].shape, 1U, two_dims));
    short_probe.slots[1].elem_count = 2U;
    infr_graph second{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&second, INFR_GRAPH_EVAL, short_probe.slots, 2U,
                                                         &short_probe.node, 1U, &workspace, nullptr, nullptr));
}
