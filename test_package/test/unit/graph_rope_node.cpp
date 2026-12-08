// `rope` as a graph node -- and the reason the "no permute node" note that stood in the matrix was
// wrong. The operator takes three tensors (input, `cos`, `sin`) and does the rotation of element
// pairs inside its own routine, so nothing about it needs a permutation of slots.
//
// `rope` 作为图节点——也是矩阵里那句"没有 permute 节点"写错的原因。该算子吃三个张量（输入、
// `cos`、`sin`），成对旋转在自己的例程内部完成，所以它没有任何地方需要槽的重排。
//
// Three claims, and only the second one needs a graph at all:
//   1. the graph's output matches a direct call -- the wiring;
//   2. a graph **without** a workspace is refused with BUFFER_TOO_SMALL rather than a null-argument
//      error, because `infr_rope_f32` needs `dim` floats of scratch and a training graph has no
//      workspace leg to lend;
//   3. an output whose shape is not the input's is refused at init.
//
// 三条主张，其中只有第二条必须要有图：
//   1. 图的输出与直接调用一致——接线；
//   2. **没有**工作区的图得到 BUFFER_TOO_SMALL 而不是空参数错误，因为 `infr_rope_f32` 需要 `dim`
//      个 float 的临时空间，而训练图没有工作区腿可借；
//   3. 输出形状不是输入形状的图在初始化时被拒。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kPositions = 2U;
constexpr uint32_t kHeads = 2U;
constexpr uint32_t kDim = 4U;
constexpr uint32_t kCount = kPositions * kHeads * kDim;
constexpr uint32_t kTableRows = kPositions + 1U; /* one unused row at `start` > 0 */
constexpr uint32_t kTableCount = kTableRows * kDim;

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

struct Fixture {
    infr_graph_slot slots[4] = {};
    infr_graph_node node{};
    infr_rope_params params{};
    uint32_t inputs[3] = {0U, 1U, 2U};
    uint32_t outputs[1] = {3U};

    explicit Fixture(uint32_t start = 0U) {
        const uint32_t x_dims[3] = {kPositions, kHeads, kDim};
        const uint32_t table_dims[2] = {kTableRows, kDim};
        slots[0].elem_count = kCount;
        slots[0].shape = shape_of(x_dims, 3U);
        slots[0].dtype = INFR_DTYPE_F32;
        slots[1].elem_count = kTableCount;
        slots[1].shape = shape_of(table_dims, 2U);
        slots[1].dtype = INFR_DTYPE_F32;
        slots[2].elem_count = kTableCount;
        slots[2].shape = shape_of(table_dims, 2U);
        slots[2].dtype = INFR_DTYPE_F32;
        slots[3].elem_count = kCount;
        slots[3].shape = shape_of(x_dims, 3U);
        slots[3].dtype = INFR_DTYPE_F32;

        params.positions = kPositions;
        params.start = start;
        node.op = "rope";
        node.inputs = inputs;
        node.input_count = 3U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
    }
};

/* A rotation is only visible if the input is not symmetric, so the input mixes signs and the two
 * halves of each pair differ in magnitude. The tables are **proper** rotations (`cos^2 + sin^2 = 1`
 * in each column, and the two halves of a row hold the same angle), because that is what makes
 * "the pair's length is preserved" a true invariant of this operator rather than a property of one
 * fixture.
 *
 * A table whose two halves hold *different* angles is legal here -- nothing validates the identity
 * -- but it is not a rotation, and the invariant below would be false. That case belongs to the
 * gradient test, where a reverse that read the other column has to be caught, and where a
 * difference can see it.
 *
 * 只有输入不对称时旋转才看得见，所以输入混了正负、每对的两个半区大小也不同。表是**正规**旋转
 * （每一列 `cos^2 + sin^2 = 1`，且一行的两个半区存同一个角），因为"保持每对的长度"是**这个算子**
 * 的不变量，不是某一份夹具的性质。
 *
 * 两个半区存**不同**角的表在这里也是合法的——没有任何东西校验那个恒等式——但它不是旋转，下面
 * 的不变量就会是假的。那种情况属于梯度测试：在那里"反向读错了列"必须被抓到，而差分看得见它。
 */
const std::vector<float> kInput = {1.0F, 2.0F, 3.0F, 4.0F, -1.0F, -2.0F, -3.0F, -4.0F,
                                   0.5F, 1.5F, 2.5F, 3.5F, 4.0F,  3.0F,  2.0F,  1.0F};
const std::vector<float> kCos = {0.6F, 0.0F, 0.6F, 0.0F, 0.0F, 1.0F, 0.0F, 1.0F,
                                 -0.8F, 0.6F, -0.8F, 0.6F, 0.0F, 1.0F, 0.0F, 1.0F};
const std::vector<float> kSin = {0.8F, 1.0F, 0.8F, 1.0F, 1.0F, 0.0F, 1.0F, 0.0F,
                                 0.6F, 0.8F, 0.6F, 0.8F, 1.0F, 0.0F, 1.0F, 0.0F};

} // namespace

TEST(GraphRopeNode, TheGraphRotatesTheSameNumbersAsTheRoutine) {
    Fixture probe;
    const uint32_t x_dims[3] = {kPositions, kHeads, kDim};
    const uint32_t table_dims[2] = {kTableRows, kDim};

    /* In `INFR_GRAPH_EVAL` the workspace holds every non-parameter slot as well as the routine's
     * scratch, so the size here is `kCount + kTableCount * 2 + kCount` floats plus the `kDim` of
     * scratch -- one region, and the graph hands itself what the operator asks for.
     *
     * 在 `INFR_GRAPH_EVAL` 里，工作区除了例程的临时空间外还装着每一个非参数槽，所以这里的尺寸是
     * `kCount + kTableCount * 2 + kCount` 个 float 再加 `kDim` 的临时空间——一块区域，图自己给自己
     * 算子要的东西。 */
    std::vector<uint8_t> storage(1024U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 4U, &probe.node, 1U, &workspace, nullptr,
                                       nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kInput.data(), kInput.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kCos.data(), kCos.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), kSin.data(), kSin.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    std::vector<float> expected(kCount, 0.0F);
    infr_tensor x{};
    infr_tensor cos_table{};
    infr_tensor sin_table{};
    infr_tensor out{};
    infr_shape x_shape = shape_of(x_dims, 3U);
    infr_shape table_shape = shape_of(table_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&x, const_cast<float *>(kInput.data()), INFR_DTYPE_F32, &x_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&cos_table, const_cast<float *>(kCos.data()), INFR_DTYPE_F32, &table_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&sin_table, const_cast<float *>(kSin.data()), INFR_DTYPE_F32, &table_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out, expected.data(), INFR_DTYPE_F32, &x_shape));
    std::vector<uint8_t> direct_storage((kDim + 2U) * sizeof(float), 0U);
    infr_workspace direct_workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_workspace, direct_storage.data(), direct_storage.size()));
    ASSERT_EQ(INFR_OK, infr_rope_f32(&x, &cos_table, &sin_table, &probe.params, &out, &direct_workspace));

    const auto *y = static_cast<const float *>(infr_graph_slot_data(&graph, 3U));
    EXPECT_EQ(0, std::memcmp(y, expected.data(), kCount * sizeof(float)));

    /* And the arithmetic is asserted where a difference cannot see it: the rotation preserves the
     * pair's length, and it is not the identity on this input.
     *
     * 以及一条差分看不见的算术断言：旋转保持每一对的长度，并且在这份输入上它不是恒等。 */
    for (uint32_t p = 0U; p < kPositions; ++p) {
        for (uint32_t h = 0U; h < kHeads; ++h) {
            const auto base = static_cast<size_t>(p * kHeads + h) * kDim;
            const float in_norm = std::sqrt((kInput[base] * kInput[base]) + (kInput[base + 2U] * kInput[base + 2U]));
            const float out_norm = std::sqrt((y[base] * y[base]) + (y[base + 2U] * y[base + 2U]));
            EXPECT_NEAR(in_norm, out_norm, 1e-5F) << "pair " << p << "/" << h;
            EXPECT_NE(std::fabs(kInput[base]), std::fabs(y[base])) << "the rotation did nothing at " << p << "/" << h;
        }
    }
}

TEST(GraphRopeNode, AWorkspaceLessGraphIsRefusedWithTheTruthfulStatus) {
    Fixture probe;
    /* This has to be a **grad** graph, and saying why is the point of the test. In eval mode a null
     * workspace fails at `infr_graph_init` because every activation slot is allocated there -- a
     * different refusal. A training graph is the shape that actually reaches the run branch with no
     * workspace: its slots live on the activation leg, so the layer lends a zero-capacity region and
     * the routine answers BUFFER_TOO_SMALL. Reporting a null argument instead would blame the caller
     * for something the graph knows and did not lend.
     *
     * 这条用例必须是 **grad** 图，而说清理由正是它的要点。在 eval 模式下空工作区在
     * `infr_graph_init` 就失败，因为每个激活槽都分配在那里——那是另一种拒绝。训练图才是真正
     * 带着"没有工作区"走到运行分支的形状：它的槽在激活腿上，于是图层借出一个零容量区域，例程回答
     * BUFFER_TOO_SMALL。报成空参数错误等于为一件图自己知道却没借的东西去责怪调用方。 */
    std::vector<uint8_t> activation_storage(4096U, 0U);
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 4U, &probe.node, 1U, nullptr, &activation,
                                       nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kInput.data(), kInput.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kCos.data(), kCos.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), kSin.data(), kSin.size() * sizeof(float));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_graph_forward(&graph));
}

TEST(GraphRopeNode, AnOutputThatIsNotTheInputsShapeIsRefusedAtInit) {
    Fixture probe;
    const uint32_t short_dims[3] = {kPositions - 1U, kHeads, kDim};
    probe.slots[3].elem_count = (kPositions - 1U) * kHeads * kDim;
    probe.slots[3].shape = shape_of(short_dims, 3U);
    std::vector<uint8_t> storage(1024U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 4U, &probe.node, 1U, &workspace, nullptr, nullptr));
}

TEST(GraphRopeNode, AStartPastTheEndOfTheTablesIsRefusedAtRunTime) {
    /* `params->start` is what a decode step uses to name its own row, so the tables must cover
     * `start + positions`. The graph layer deliberately does not re-check that -- it is the same
     * check the routine runs first -- which makes this the test that proves the refusal actually
     * reaches the caller instead of being swallowed: the graph is well formed, and the run says no.
     *
     * `params->start` 是解码一步用来点名自己那一行的东西，所以表必须覆盖 `start + positions`。
     * 图层故意不重查这条——那是例程第一步就做的同一个检查——于是这条测试的作用是证明拒绝真的
     * 传到了调用方而不是被吞掉：图是良构的，说不的是运行。
     */
    Fixture probe;
    probe.params.start = kTableRows; /* one row past the end */
    std::vector<uint8_t> storage(1024U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 4U, &probe.node, 1U, &workspace, nullptr,
                                       nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kInput.data(), kInput.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kCos.data(), kCos.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), kSin.data(), kSin.size() * sizeof(float));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_forward(&graph));
}

TEST(GraphRopeNode, ANodeWithoutParametersIsRefused) {
    /* The angle tables and the `start` offset arrive through `params`, so a rope node without them has
     * no geometry at all -- there is no default position and no default pair of tables to fall back
     * on. Refusing it at init keeps the alternative out: a run-time null dereference inside the
     * routine, which would be reported as if the caller had passed a bad tensor.
     *
     * 角度表与 `start` 偏移都经由 `params` 到来，所以一个没有它们的 rope 节点没有任何几何——既没有
     * 默认位置、也没有默认的两张表可退。在初始化时拒绝它，才排除了另一种结局：例程内部的运行期
     * 空指针解引用，而那会被报成"调用方传了个坏张量"。
     */
    Fixture probe;
    probe.node.params = nullptr;
    std::vector<uint8_t> storage(1024U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 4U, &probe.node, 1U, &workspace, nullptr, nullptr));
}
