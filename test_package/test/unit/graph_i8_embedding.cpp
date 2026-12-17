// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] INT8 embedding lookup: raw row gather preserving the table bytes and requiring the
 *            table/output quantisation mapping to agree.
 * @brief [zh] INT8 嵌入查表：原样收集行字节，并要求表与输出的量化映射一致。
 * @since 0.1.0
 */

namespace {

infr_quant per_tensor(float scale, int32_t zero_point) {
    infr_quant q{};
    q.kind = INFR_QUANT_PER_TENSOR;
    q.scale = scale;
    q.zero_point = zero_point;
    return q;
}

infr_tensor make_tensor(int8_t *data, const uint32_t *dims, const infr_quant &quant) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, 2U, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, INFR_DTYPE_I8, &shape));
    tensor.quant = quant;
    return tensor;
}

} // namespace

TEST(GraphI8Embedding, GathersRowsAndRequiresMatchingMapping) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_quant quant = per_tensor(0.05F, -7);
    const uint32_t table_dims[2] = {4U, 3U};
    const uint32_t out_dims[2] = {3U, 3U};
    int8_t table_data[12] = {-10, 0, 20, 30, -40, 50, 60, 70, -80, 12, 34, -56};
    int8_t out_data[9] = {};
    infr_tensor table = make_tensor(table_data, table_dims, quant);
    infr_tensor output = make_tensor(out_data, out_dims, quant);
    const int32_t indices[3] = {2, 0, 3};
    infr_embedding_params params{};
    params.tokens = 3U;
    ASSERT_EQ(INFR_OK, infr_embedding_f32(&table, indices, &params, &output));
    const int32_t want_rows[3] = {2, 0, 3};
    for (uint32_t token = 0U; token < 3U; ++token) {
        for (uint32_t c = 0U; c < 3U; ++c) {
            EXPECT_EQ(table_data[(want_rows[token] * 3) + c], out_data[(token * 3U) + c]);
        }
    }

    const infr_quant other = per_tensor(0.05F, 3);
    infr_tensor mismatched = make_tensor(out_data, out_dims, other);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_embedding_f32(&table, indices, &params, &mismatched));

    const int32_t bad_indices[3] = {1, 9, 0};
    int8_t untouched[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    infr_tensor guarded = make_tensor(untouched, out_dims, quant);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_embedding_f32(&table, bad_indices, &params, &guarded));
    for (std::size_t i = 0U; i < 9U; ++i) {
        EXPECT_EQ(static_cast<int8_t>(i + 1), untouched[i]);
    }
}
