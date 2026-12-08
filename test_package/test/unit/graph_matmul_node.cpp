// `matmul` as a composed operator and as a graph node. It exists because the
// segmentation head multiplies mask coefficients by a prototype matrix that is
// *another node's output* -- so the second operand is dynamic, and `fc` (which
// owns no shape and always reads a static `[out][in]` weight) cannot express
// it.
//
// `matmul` 既是组合算子也是图节点。它存在的原因是分割头把 mask
// 系数乘上一个**另一个节点的输出**的 原型矩阵——于是第二操作数是动态的，而
// `fc`（没有 shape、且总是读静态 `[out][in]` 权重）表达不了它。
//
// The expectations are **literal**. Comparing the operator against the direct
// `fc` calls it composes would prove the wiring and prove nothing about the
// arithmetic: if the addressing were wrong, both sides would be wrong in the
// same way. A 2x3 by 3x2 product is small enough to write out in full, so it is
// written out.
//
// 期望是**字面量**。拿算子去和它组合的那些 `fc`
// 调用比，只能证明接线，证明不了算术：假如寻址就是
// 错的，两边会以同样的方式错。一个 2×3 乘 3×2
// 的乘积小到可以整张写出来，所以就整张写出来。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

/* A = [[1, 2, 3], [4, 5, 6]]           (2 x 3)
 * B = [[1, 0], [0, 1], [1, 1]]         (3 x 2, the `MatMul` layout)
 * A * B = [[4, 5], [10, 11]]           (2 x 2)
 *
 * 手算：第 0 行 (1,2,3)·(1,0,1)=4、(1,2,3)·(0,1,1)=5；
 * 第 1 行 (4,5,6)·(1,0,1)=10、(4,5,6)·(0,1,1)=11。 */
constexpr float kA[] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
constexpr float kBReductionFirst[] = {1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F};
/* The same matrix stored `[N, K]`: rows are (1,0,1) and (0,1,1).
 *
 * 同一个矩阵按 `[N, K]` 存放：两行分别是 (1,0,1) 与 (0,1,1)。 */
constexpr float kBReductionLast[] = {1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 1.0F};
constexpr float kExpected[] = {4.0F, 5.0F, 10.0F, 11.0F};

infr_shape rank2(uint32_t rows, uint32_t cols) {
    infr_shape shape{};
    const uint32_t dims[2] = {rows, cols};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, 2U, dims));
    return shape;
}

/* A workspace holding exactly `floats` floats. The extra storage behind it is
 * padding for alignment only -- it is deliberately **not** handed to the
 * workspace, because the small-buffer case has to be able to fail.
 *
 * 恰好装 `floats` 个 float
 * 的工作区。它后面的额外存储只为对齐而留——刻意**不**交给工作区，
 * 因为"缓冲太小"那一条必须有可能失败。 */
struct Scratch {
    explicit Scratch(size_t floats) : storage(floats + 4U, 0.0F) {
        EXPECT_EQ(INFR_OK, infr_workspace_init(&ws, storage.data(), floats * sizeof(float)));
    }
    std::vector<float> storage;
    infr_workspace ws{};
};

TEST(Matmul, TransposeBZeroMatchesTheHandComputedProduct) {
    Scratch scratch(64U);
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(3U, 2U);
    infr_tensor a{};
    infr_tensor b{};
    std::vector<float> out(4U, 0.0F);
    infr_tensor y{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&a, const_cast<float*>(kA), INFR_DTYPE_F32, &a_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&b, const_cast<float*>(kBReductionFirst), INFR_DTYPE_F32, &b_shape));
    const infr_shape y_shape = rank2(2U, 2U);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&y, out.data(), INFR_DTYPE_F32, &y_shape));

    infr_matmul_params params{};
    params.transpose_b = 0U;
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&a, &b, &params, &y, &scratch.ws));
    for (size_t i = 0; i < 4U; ++i) {
        EXPECT_FLOAT_EQ(kExpected[i], out[i]) << "element " << i;
    }
    /* The cursor must be back where it started, or `EVAL` grows with the number
   * of calls.
   *
   * 游标必须回到原处，否则 `EVAL` 会随调用次数变胖。 */
    EXPECT_EQ(0U, infr_workspace_used(&scratch.ws));
}

TEST(Matmul, TransposeBOneGivesTheSameNumbersFromTheTransposedLayout) {
    Scratch scratch(64U);
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(2U, 3U);
    infr_tensor a{};
    infr_tensor b{};
    std::vector<float> out(4U, 0.0F);
    infr_tensor y{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&a, const_cast<float*>(kA), INFR_DTYPE_F32, &a_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&b, const_cast<float*>(kBReductionLast), INFR_DTYPE_F32, &b_shape));
    const infr_shape y_shape = rank2(2U, 2U);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&y, out.data(), INFR_DTYPE_F32, &y_shape));

    infr_matmul_params params{};
    params.transpose_b = 1U;
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&a, &b, &params, &y, &scratch.ws));
    for (size_t i = 0; i < 4U; ++i) {
        EXPECT_FLOAT_EQ(kExpected[i], out[i]) << "element " << i;
    }
    /* Nothing was taken: the `[N, K]` layout already has the rows a dot product
   * reads.
   *
   * 什么都没取：`[N, K]` 布局的行本来就是点积要读的样子。 */
    EXPECT_EQ(0U, infr_workspace_used(&scratch.ws));
}

TEST(Matmul, ExplicitGeometryNeedsAllThreeExtents) {
    /* The explicit form exists for an operand whose slot still carries its producer's rank, and it
     * is only safe when all three extents are given: "two of three" is a shape the caller would be
     * asking the operator to guess. The refusal is the point, so it is asserted.
     *
     * 显式形式是为"槽里还带着生产者秩"的操作数存在的，而它只有三个尺寸全给时才安全："三个给了两个"
     * 是调用方在要求算子去猜。拒绝本身就是重点，所以断言它。 */
    infr_shape out_shape{};
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(3U, 2U);
    infr_matmul_params params{};
    params.m = 2U; /* k and n left at 0 */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_output_shape(&a_shape, &b_shape, &params, &out_shape));
}

TEST(Matmul, ExplicitGeometryIsCheckedAgainstTheElementCounts) {
    /* With the geometry declared, the operands' **extents** are no longer read -- their element
     * counts are, because that is the only thing that can catch a node whose parameters disagree
     * with the bytes it was handed. A wrong `k` here would otherwise read past the end of `b`.
     *
     * 声明了几何之后，就不再读操作数的**尺寸**，而是读它们的元素个数——因为那是唯一能抓住"节点参数与
     * 交给它的字节不一致"的东西。否则一个错的 `k` 会读越 `b` 的末尾。 */
    infr_shape out_shape{};
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(3U, 2U);
    infr_matmul_params params{};
    params.m = 2U;
    params.k = 4U; /* the operands hold 2x3 and 3x2, so k = 4 cannot be right */
    params.n = 2U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_output_shape(&a_shape, &b_shape, &params, &out_shape));
    /* The same geometry against operands that *do* hold it must pass, or the check above is
     * asserting a refusal that any input would produce.
     *
     * 同一组几何作用在**装得下**它的操作数上必须通过，否则上面那条断言的是一个任何输入都会得到的拒绝。 */
    params.k = 3U;
    EXPECT_EQ(INFR_OK, infr_matmul_output_shape(&a_shape, &b_shape, &params, &out_shape));
    EXPECT_EQ(2U, out_shape.dims[0]);
    EXPECT_EQ(2U, out_shape.dims[1]);
}

TEST(Matmul, ReductionExtentMismatchIsRefused) {
    infr_shape out_shape{};
    infr_matmul_params params{};
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(4U, 2U); /* 4 != 3 */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_output_shape(&a_shape, &b_shape, &params, &out_shape));
}

TEST(Matmul, RankOtherThanTwoIsRefused) {
    infr_shape out_shape{};
    infr_matmul_params params{};
    infr_shape a_shape{};
    const uint32_t dims[3] = {1U, 2U, 3U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&a_shape, 3U, dims));
    const infr_shape b_shape = rank2(3U, 2U);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_output_shape(&a_shape, &b_shape, &params, &out_shape));
}

TEST(Matmul, WorkspaceTooSmallForTheTransposeIsRefused) {
    /* 3 * 2 floats are needed and 5 are offered. A refused transpose must be a
   * *refusal*, not a product computed from a buffer that was never filled.
   *
   * 需要 3 * 2 个 float，只给 5
   * 个。被拒绝的转置必须是一次**拒绝**，而不是拿一块从未填过的缓冲
   * 算出来的乘积。 */
    Scratch scratch(5U);
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(3U, 2U);
    infr_tensor a{};
    infr_tensor b{};
    std::vector<float> out(4U, 0.0F);
    infr_tensor y{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&a, const_cast<float*>(kA), INFR_DTYPE_F32, &a_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&b, const_cast<float*>(kBReductionFirst), INFR_DTYPE_F32, &b_shape));
    const infr_shape y_shape = rank2(2U, 2U);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&y, out.data(), INFR_DTYPE_F32, &y_shape));

    infr_matmul_params params{};
    params.transpose_b = 0U;
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_matmul_f32(&a, &b, &params, &y, &scratch.ws));
    EXPECT_EQ(0U, infr_workspace_used(&scratch.ws));
    for (float value : out) {
        EXPECT_FLOAT_EQ(0.0F, value);
    }
}

TEST(Matmul, AliasedOutputIsRefused) { /* `out` overlapping an operand would let the loop
                               * read values it already overwrote: the answer
                               * would look like a product and not be one. Loud
                               * refusal is the only honest option.
                               *
                               * 与操作数重叠的 `out`
                               * 会让循环读到它自己已经覆盖过的值：答案会看起来像乘积，却不是。
                               * 响亮的拒绝是唯一诚实的选项。 */
    Scratch scratch(64U);
    std::vector<float> shared(kA, kA + 6U);
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(3U, 2U);
    infr_tensor a{};
    infr_tensor b{};
    infr_tensor y{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&a, shared.data(), INFR_DTYPE_F32, &a_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&b, const_cast<float*>(kBReductionFirst), INFR_DTYPE_F32, &b_shape));
    const infr_shape y_shape = rank2(2U, 2U);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&y, shared.data(), INFR_DTYPE_F32, &y_shape));

    infr_matmul_params params{};
    params.transpose_b = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_f32(&a, &b, &params, &y, &scratch.ws));
}

TEST(Matmul, NodeMultipliesThroughTheGraph) {
    /* The node path is what the segmentation head uses, so it is judged on its
   * own: two input slots, one output slot, and a literal answer. A `[K, N]`
   * second operand also proves the planner ran the transpose, because the
   * numbers only come out right if it did.
   *
   * 节点这条路才是分割头用的，所以单独判定：两个输入槽、一个输出槽、一个字面答案。第二操作数取
   * `[K, N]` 还顺带证明规划器确实做了转置——因为只有做了，数字才对。
   */
    infr_graph_slot slots[3] = {};
    slots[0].elem_count = 6U;
    slots[0].rows = 2U;
    slots[0].cols = 3U;
    slots[0].dtype = INFR_DTYPE_F32;
    slots[1].elem_count = 6U;
    slots[1].rows = 3U;
    slots[1].cols = 2U;
    slots[1].dtype = INFR_DTYPE_F32;
    slots[2].elem_count = 4U;
    slots[2].rows = 2U;
    slots[2].cols = 2U;
    slots[2].dtype = INFR_DTYPE_F32;

    infr_matmul_params params{};
    params.transpose_b = 0U;
    const uint32_t inputs[2] = {0U, 1U};
    const uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    node.op = "matmul";
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<float> arena(256U, 0.0F);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, arena.data(), arena.size() * sizeof(float)));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr, nullptr));

    auto* a_data = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
    auto* b_data = static_cast<float*>(infr_graph_slot_data(&graph, 1U));
    ASSERT_NE(nullptr, a_data);
    ASSERT_NE(nullptr, b_data);
    std::memcpy(a_data, kA, sizeof(kA));
    std::memcpy(b_data, kBReductionFirst, sizeof(kBReductionFirst));

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* y_data = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    ASSERT_NE(nullptr, y_data);
    for (size_t i = 0; i < 4U; ++i) {
        EXPECT_FLOAT_EQ(kExpected[i], y_data[i]) << "element " << i;
    }
}

TEST(Matmul, NullArgumentsAreRefused) {
    /* Every entry point refuses a null rather than dereferencing it, and the
   * output-shape helper refuses one too: a caller that has not built its shapes
   * yet gets an answer, not a crash.
   *
   * 每个入口都拒绝空指针而不是解引用它，输出形状助手同样如此：还没搭好形状的调用方得到一个
   * 答复，而不是一次崩溃。 */
    infr_shape out_shape{};
    infr_matmul_params params{};
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(3U, 2U);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_output_shape(nullptr, &b_shape, &params, &out_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_output_shape(&a_shape, nullptr, &params, &out_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_output_shape(&a_shape, &b_shape, nullptr, &out_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_output_shape(&a_shape, &b_shape, &params, nullptr));

    Scratch scratch(64U);
    infr_tensor a{};
    infr_tensor b{};
    std::vector<float> out(4U, 0.0F);
    infr_tensor y{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&a, const_cast<float*>(kA), INFR_DTYPE_F32, &a_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&b, const_cast<float*>(kBReductionFirst), INFR_DTYPE_F32, &b_shape));
    const infr_shape y_shape = rank2(2U, 2U);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&y, out.data(), INFR_DTYPE_F32, &y_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_f32(nullptr, &b, &params, &y, &scratch.ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_f32(&a, nullptr, &params, &y, &scratch.ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_f32(&a, &b, nullptr, &y, &scratch.ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_f32(&a, &b, &params, nullptr, &scratch.ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_f32(&a, &b, &params, &y, nullptr));
}

TEST(Matmul, NonFloatOperandsAreRefused) {
    /* The row declares `fp32/none` only, so an int8 operand is `UNSUPPORTED`
   * rather than silently reinterpreted as floats -- the failure mode ADR-011's
   * table cell exists to prevent.
   *
   * 这一行只声明 `fp32/none`，所以 int8 操作数是
   * `UNSUPPORTED`，而不是被悄悄当成 float 重新 解释——那正是 ADR-011
   * 那个表格单元要防的失败模式。 */
    Scratch scratch(64U);
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(3U, 2U);
    std::vector<std::int8_t> a_bytes(6U, 1);
    infr_tensor a{};
    infr_tensor b{};
    std::vector<float> out(4U, 0.0F);
    infr_tensor y{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&a, a_bytes.data(), INFR_DTYPE_I8, &a_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&b, const_cast<float*>(kBReductionFirst), INFR_DTYPE_F32, &b_shape));
    const infr_shape y_shape = rank2(2U, 2U);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&y, out.data(), INFR_DTYPE_F32, &y_shape));
    infr_matmul_params params{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_matmul_f32(&a, &b, &params, &y, &scratch.ws));
}

TEST(Matmul, OutputShapeThatTheParamsDoNotProduceIsRefused) {
    /* The product is right and the caller's output slot is the wrong shape:
   * refused, because writing
   * `[2, 2]` worth of numbers into a `[1, 4]` slot would be a plausible-looking
   * layout bug that nothing downstream could detect.
   *
   * 乘积是对的，而调用方的输出槽形状不对：拒绝，因为把 `[2, 2]` 那么多个数写进
   * `[1, 4]` 的槽 会是一个看起来合理、下游无从发现的布局错误。 */
    Scratch scratch(64U);
    const infr_shape a_shape = rank2(2U, 3U);
    const infr_shape b_shape = rank2(3U, 2U);
    infr_tensor a{};
    infr_tensor b{};
    std::vector<float> out(4U, 0.0F);
    infr_tensor y{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&a, const_cast<float*>(kA), INFR_DTYPE_F32, &a_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&b, const_cast<float*>(kBReductionFirst), INFR_DTYPE_F32, &b_shape));
    const infr_shape wrong_shape = rank2(1U, 4U);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&y, out.data(), INFR_DTYPE_F32, &wrong_shape));
    infr_matmul_params params{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_matmul_f32(&a, &b, &params, &y, &scratch.ws));
    for (float value : out) {
        EXPECT_FLOAT_EQ(0.0F, value);
    }
}

} // namespace
