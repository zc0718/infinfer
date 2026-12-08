// `embedding` as a graph node -- the only node whose second operand is an **index** rather than a
// tensor, and therefore the only validation in the graph layer that looks at an input's dtype.
//
// `embedding` 作为图节点——唯一一个第二操作数是**下标**而不是张量的节点，因此也是图层里唯一一处
// 要看输入 dtype 的校验。
//
// The refusal cases are the reason this file exists. A gather is a copy, so "the rows come back"
// is a claim the routine's own test already makes; what only a graph test can say is that the
// graph **refuses** the three ways a caller can build it wrong (a float index slot, an output
// extent that does not match the table's width, and an index count that disagrees with the
// parameters) -- each of them refused at `infr_graph_init`, before a single byte is allocated.
//
// 拒绝用例才是这个文件存在的理由。汇聚就是复制，所以"行原样返回"是例程自己的测试已经作出的主张；
// 只有图测试能说的是图层**拒绝**了三类搭错的图（浮点的下标槽、与表宽不一致的输出尺寸、与参数
// 不一致的下标个数）——而且都在 `infr_graph_init` 里、在一个字节被分配之前就拒掉。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kVocabulary = 4U;
constexpr uint32_t kDim = 3U;
constexpr uint32_t kTokens = 3U;
constexpr uint32_t kTableCount = kVocabulary * kDim;
constexpr uint32_t kOutCount = kTokens * kDim;

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

/* Three slots -- table, indices, output -- with the indices slot declared `INFR_DTYPE_I32`, which
 * is the whole point: `0` would be f32 (the migration sentinel), so declaring the type is what
 * makes this a well-formed embedding graph.
 *
 * 三个槽——表、下标、输出——其中下标槽声明为 `INFR_DTYPE_I32`，而这正是要点：`0` 会是 f32（迁移
 * 哨兵），所以"声明类型"这件事本身就是这张图成立的条件。 */
/* Two regions, not one: in `INFR_GRAPH_EVAL` the graph allocates a **parameter** slot from the state
 * leg and everything else from the workspace, so a table declared `is_parameter` needs a state region
 * to live in. Supplying the regions instead of declaring the table an activation keeps the fixture
 * saying what the operator means -- an embedding's table is a weight.
 *
 * 两块区域，而不是一块：在 `INFR_GRAPH_EVAL` 里，图把**参数**槽从状态腿分配、别的从工作区分配，所以
 * 声明为 `is_parameter` 的表需要一块状态区域来安放。把两块区域都提供出来、而不是把表改声明成激活，
 * 是为了让夹具说的是算子的含义——嵌入表是一个权重。
 */
struct Regions {
    std::vector<uint8_t> state_storage = std::vector<uint8_t>(512U, 0U);
    std::vector<uint8_t> workspace_storage = std::vector<uint8_t>(512U, 0U);
    infr_state_region state{};
    infr_workspace workspace{};

    Regions() {
        EXPECT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
        EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    }
};

struct Fixture {
    infr_graph_slot slots[3] = {};
    infr_graph_node node{};
    infr_embedding_params params{};
    uint32_t inputs[2] = {0U, 1U};
    uint32_t outputs[1] = {2U};

    Fixture() {
        const uint32_t table_dims[2] = {kVocabulary, kDim};
        const uint32_t index_dims[1] = {kTokens};
        const uint32_t out_dims[2] = {kTokens, kDim};
        slots[0].elem_count = kTableCount;
        slots[0].shape = shape_of(table_dims, 2U);
        slots[0].dtype = INFR_DTYPE_F32;
        slots[0].is_parameter = 1U;
        slots[1].elem_count = kTokens;
        slots[1].shape = shape_of(index_dims, 1U);
        slots[1].dtype = INFR_DTYPE_I32;
        slots[2].elem_count = kOutCount;
        slots[2].shape = shape_of(out_dims, 2U);
        slots[2].dtype = INFR_DTYPE_F32;

        params.tokens = kTokens;
        node.op = "embedding";
        node.inputs = inputs;
        node.input_count = 2U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
    }
};

/* A table whose rows are distinguishable by their first element alone, so a gather that read the
 * wrong row cannot pass by coincidence. The indices include a repeat, so a gather that walked the
 * table in order instead of by index fails on the last token.
 *
 * 一张仅凭首元素就能分辨各行的表，于是"读错行"的汇聚无法靠巧合通过。下标里有一个重复，于是
 * "按顺序走表而不是按下标"的汇聚在最后一个 token 上就错。
 */
const std::vector<float> kTable = {0.0F,  1.0F,  2.0F,  10.0F, 11.0F, 12.0F,
                                   20.0F, 21.0F, 22.0F, 30.0F, 31.0F, 32.0F};
const std::vector<int32_t> kIndices = {2, 0, 2};

} // namespace

TEST(GraphEmbeddingNode, TheNamedRowsComeBackAndMatchADirectCall) {
    Fixture probe;
    /* No workspace and no activation region: a gather accumulates nothing, so there is no scratch to
     * lend and no gradient leg to carry.
     *
     * 没有工作区、也没有激活区：汇聚不累加任何东西，所以既没有临时空间可借，也没有梯度腿要背。 */
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U, &regions.workspace,
                                       nullptr, &regions.state));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kTable.data(), kTable.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kIndices.data(), kIndices.size() * sizeof(int32_t));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto *y = static_cast<const float *>(infr_graph_slot_data(&graph, 2U));
    for (uint32_t token = 0U; token < kTokens; ++token) {
        const auto row = static_cast<size_t>(kIndices[token]) * kDim;
        for (uint32_t d = 0U; d < kDim; ++d) {
            EXPECT_EQ(kTable[row + d], y[(static_cast<size_t>(token) * kDim) + d])
                << "token " << token << " element " << d;
        }
    }

    /* The wiring claim, weaker by construction: the same routine called directly produces the same
     * bytes. The arithmetic claim is above, and the two are different statements -- this one says
     * "the graph passed the right operands", not "the gather is right".
     *
     * 接线主张，按构造更弱：直接调用同一个例程得到同样的字节。算术主张在上面，两者是不同的
     * 陈述——这一条说的是"图传对了操作数"，不是"汇聚是对的"。 */
    std::vector<float> expected(kOutCount, 0.0F);
    const uint32_t table_dims[2] = {kVocabulary, kDim};
    const uint32_t out_dims[2] = {kTokens, kDim};
    infr_shape table_shape = shape_of(table_dims, 2U);
    infr_shape out_shape = shape_of(out_dims, 2U);
    infr_tensor table_tensor{};
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&table_tensor, const_cast<float *>(kTable.data()), INFR_DTYPE_F32,
                                        &table_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, expected.data(), INFR_DTYPE_F32, &out_shape));
    ASSERT_EQ(INFR_OK, infr_embedding_f32(&table_tensor, kIndices.data(), &probe.params, &out_tensor));
    EXPECT_EQ(0, std::memcmp(y, expected.data(), kOutCount * sizeof(float)));
}

TEST(GraphEmbeddingNode, AnIndexSlotThatIsNotInt32IsRefusedBeforeAllocation) {
    Fixture probe;
    /* The one field a caller is most likely to leave out: `dtype` defaults to `0`, which is the
     * f32 migration sentinel. Left alone, the gather would read 12 bytes of "floats" that are
     * really three int32s and index the table with numbers nobody wrote.
     *
     * 调用方最容易漏掉的一个字段：`dtype` 默认是 `0`，也就是 f32 的迁移哨兵。放着不管，汇聚会
     * 把 12 字节"浮点"（其实是三个 int32）当读出来，用没人写过的数去索引表。 */
    probe.slots[1].dtype = INFR_DTYPE_F32;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U, &regions.workspace, nullptr,
                              &regions.state));
}

TEST(GraphEmbeddingNode, AnOutputWidthThatIsNotTheTablesWidthIsRefused) {
    Fixture probe;
    const uint32_t wide_dims[2] = {kTokens, kDim + 1U};
    probe.slots[2].elem_count = kTokens * (kDim + 1U);
    probe.slots[2].shape = shape_of(wide_dims, 2U);
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U, &regions.workspace, nullptr,
                              &regions.state));
}

TEST(GraphEmbeddingNode, AnIndexSlotWhoseLengthDisagreesWithTheParametersIsRefused) {
    Fixture probe;
    /* `params->tokens` is what the routine walks; the slot is what the graph allocated. Letting
     * them disagree means either reading past the slot or ignoring part of it, and neither is a
     * shape error that surfaces in the numbers.
     *
     * `params->tokens` 是例程走的长度，槽是图层分配的容量。让两者不一致，要么读越界、要么
     * 部分被忽略，而两者都不会在数字上现身。 */
    probe.params.tokens = kTokens - 1U;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U, &regions.workspace, nullptr,
                              &regions.state));
}

TEST(GraphEmbeddingNode, ANodeWithoutParametersIsRefused) {
    /* `params->tokens` is what makes the index slot's length checkable at all, so a node without
     * parameters cannot be validated -- and a gather run without a token count would have to guess
     * one. Refused where every other geometry is refused: before allocation.
     *
     * `params->tokens` 是让下标槽长度可校验的东西，所以没有参数的节点无法被校验——而一次没有 token
     * 计数的汇聚只能去猜。在别的几何被拒绝的地方拒绝它：分配之前。
     */
    Fixture probe;
    probe.node.params = nullptr;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 3U, &probe.node, 1U, &regions.workspace, nullptr,
                              &regions.state));
}
