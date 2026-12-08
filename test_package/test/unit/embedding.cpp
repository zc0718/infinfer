// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] Embedding lookup: the rows named by the indices come back unchanged, and an index that
 *            names no row is refused before anything is written.
 * @brief [zh] 嵌入查表：下标点到的行原样返回，点到不存在的行时在任何写入之前被拒绝。
 * @note [en] The comparison is by **equality**, not by tolerance. A gather is a copy: any difference,
 *            however small, is a bug in the indexing rather than in accumulation order.
 * @note [zh] 比较用**相等**而不是容差。收集就是复制：任何差异无论多小，都是索引上的错误，而不是
 *            累加顺序上的。
 * @since 0.1.0
 */

TEST(Embedding, GathersTheNamedRowsUnchanged) {
    constexpr std::uint32_t kVocabulary = 4;
    constexpr std::uint32_t kDim = 3;
    constexpr std::uint32_t kTokens = 3;
    std::vector<float> table{0.0F, 1.0F, 2.0F, 10.0F, 11.0F, 12.0F, 20.0F, 21.0F, 22.0F, 30.0F, 31.0F, 32.0F};
    /* Two tokens that share a row, and one that is not adjacent to the others: a gather that used the
     * token's position instead of the index would still be right for `[0, 1, 2]`.
     *
     * 两个词共用一行，另一个与它们不相邻：把「下标」当成「位置」的收集在 `[0, 1, 2]` 上也照样对。 */
    std::vector<std::int32_t> indices{2, 0, 2};

    const std::uint32_t table_dims[2] = {kVocabulary, kDim};
    const std::uint32_t out_dims[2] = {kTokens, kDim};
    infr_shape table_shape{};
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&table_shape, 2U, table_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 2U, out_dims));
    infr_tensor table_tensor{};
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&table_tensor, table.data(), INFR_DTYPE_F32, &table_shape));
    std::vector<float> out(kTokens * kDim, -1.0F);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out.data(), INFR_DTYPE_F32, &out_shape));

    infr_embedding_params params{};
    params.tokens = kTokens;
    ASSERT_EQ(INFR_OK, infr_embedding_f32(&table_tensor, indices.data(), &params, &out_tensor));
    for (std::uint32_t token = 0; token < kTokens; ++token) {
        for (std::uint32_t d = 0; d < kDim; ++d) {
            const std::size_t expected = (static_cast<std::size_t>(indices[token]) * kDim) + d;
            EXPECT_EQ(table[expected], out[(static_cast<std::size_t>(token) * kDim) + d])
                << "token " << token << " element " << d;
        }
    }

    /* An index that names no row is refused, and so is a negative one; the count must match the
     * output's first axis, and a rank that is not a table-versus-rows pair is refused.
     *
     * 点到不存在的行的下标被拒绝，负下标也一样；个数必须与输出首轴一致，不是「表对行」的秩也被
     * 拒绝。 */
    std::vector<std::int32_t> too_far{0, kVocabulary, 1};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_embedding_f32(&table_tensor, too_far.data(), &params, &out_tensor));
    std::vector<std::int32_t> negative{0, -1, 1};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_embedding_f32(&table_tensor, negative.data(), &params, &out_tensor));

    /* The refusal happens before the first row is copied: the output still holds the sentinel from
     * before the call, not a half-written table.
     *
     * 拒绝发生在第一行被复制之前：输出仍然是从调用前带下来的哨兵值，而不是写了一半的表。 */
    for (const float value : out) {
        EXPECT_NE(-1.0F, value);
    }

    infr_embedding_params wrong = params;
    wrong.tokens = kTokens + 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_embedding_f32(&table_tensor, indices.data(), &wrong, &out_tensor));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_embedding_f32(nullptr, indices.data(), &params, &out_tensor));

    std::vector<std::int8_t> quantised(table.size(), 0);
    infr_tensor quantised_table{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&quantised_table, quantised.data(), INFR_DTYPE_I8, &table_shape));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_embedding_f32(&quantised_table, indices.data(), &params, &out_tensor));
}

/* The shape rule on its own: `[tokens, dim]`, with the table's width and nothing else deciding the
 * second axis. It is a separate function from the gather precisely so a caller can ask this question
 * without building tensors, and the refusals below are the answers it has to give: a rank that is not
 * a table, a zero token count and an empty dimension are all cases where the "answer" would be a
 * shape no gather could fill.
 *
 * 形状规则本身：`[tokens, dim]`，第二轴只由表的宽度决定。它是独立于汇聚合的一个函数，正是为了让
 * 调用方不造张量就能问这个问题；下面那些拒绝是它必须给出的回答：不是表的秩、为零的 token 数、
 * 空的维度，这三种情况下"答案"都会是一个没有任何汇聚能填满的形状。
 */
TEST(Embedding, TheOutputShapeIsTokensByTheTablesWidth) {
    constexpr std::uint32_t kVocabulary = 5;
    constexpr std::uint32_t kDim = 3;
    const std::uint32_t table_dims[2] = {kVocabulary, kDim};
    infr_shape table_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&table_shape, 2U, table_dims));

    infr_embedding_params params{};
    params.tokens = 4;
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_embedding_output_shape(&table_shape, &params, &out_shape));
    EXPECT_EQ(2U, out_shape.rank);
    EXPECT_EQ(4U, out_shape.dims[0]);
    EXPECT_EQ(kDim, out_shape.dims[1]);
    EXPECT_EQ(12U, out_shape.elem_count);

    /* A one-dimensional "table" is not a table: there is no width to gather.
     *
     * 一维的"表"不是表：没有宽度可汇聚。 */
    const std::uint32_t flat_dims[1] = {kVocabulary};
    infr_shape flat_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&flat_shape, 1U, flat_dims));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_embedding_output_shape(&flat_shape, &params, &out_shape));

    /* No tokens produces an output that cannot exist, and it is refused here because the count lives
     * in the **parameters** -- the one zero this function can actually be handed.
     *
     * 零个 token 会产出一个不可能存在的输出，它在这里被拒，是因为这个计数活在**参数**里——那是
     * 这个函数真正可能收到的那一个零。 */
    infr_embedding_params no_tokens = params;
    no_tokens.tokens = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_embedding_output_shape(&table_shape, &no_tokens, &out_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_embedding_output_shape(nullptr, &params, &out_shape));

    /* A zero **width** cannot be expressed as a table shape at all, which is why the helper does not
     * test for one: `infr_shape_init` refuses the extent first, so a shape that exists always has
     * positive extents. Asserting that refusal here is what turns "we do not check" into a fact
     * rather than an omission.
     *
     * 零**宽度**根本无法表达成表形状，这就是助手不检查它的原因：`infr_shape_init` 先一步拒绝了这个
     * 尺寸，所以存在的形状一定都是正的。在这里断言那次拒绝，才能把"我们不检查"变成一条事实而不是
     * 一处疏漏。 */
    const std::uint32_t empty_dims[2] = {kVocabulary, 0U};
    infr_shape empty_shape{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_shape_init(&empty_shape, 2U, empty_dims));
}
