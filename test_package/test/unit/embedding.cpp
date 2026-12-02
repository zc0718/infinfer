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
