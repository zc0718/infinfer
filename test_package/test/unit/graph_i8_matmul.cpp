// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] INT8 rank-2 matrix product: symmetric per-tensor inputs, one requantisation per
 *            output element through the registered INT8 `fc` cell, and byte transpose support.
 * @brief [zh] INT8 秩 2 矩阵乘：对称逐张量输入，每个输出元素经已注册的 INT8 `fc` 格再量化一次，
 *            并支持字节转置。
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

infr_tensor make_i8_tensor(int8_t *data, const uint32_t *dims, const infr_quant &quant) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, 2U, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, INFR_DTYPE_I8, &shape));
    tensor.quant = quant;
    return tensor;
}

int8_t expected_byte(int32_t acc) {
    const int32_t raw = acc - 5;
    if (raw < -128) {
        return static_cast<int8_t>(-128);
    }
    if (raw > 127) {
        return static_cast<int8_t>(127);
    }
    return static_cast<int8_t>(raw);
}

} // namespace

TEST(GraphI8Matmul, SymmetricPerTensorMatchesIntegerReferenceBothLayouts) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    /* scale_a * scale_b / scale_out == 1, so the expected result is `clamp(acc + zp_out)`. */
    const infr_quant qa = per_tensor(0.5F, 0);
    const infr_quant qb = per_tensor(0.5F, 0);
    const infr_quant qy = per_tensor(0.25F, -5);
    const uint32_t a_dims[2] = {2U, 2U};
    const uint32_t b_dims[2] = {2U, 3U};
    const uint32_t bt_dims[2] = {3U, 2U};
    const uint32_t out_dims[2] = {2U, 3U};
    int8_t a_data[4] = {1, -2, 3, 4};
    int8_t b_data[6] = {1, 0, -1, 2, 1, 3};
    int8_t bt_data[6] = {1, 2, 0, 1, -1, 3};
    int8_t out_data[6] = {};
    infr_tensor a = make_i8_tensor(a_data, a_dims, qa);
    infr_tensor b = make_i8_tensor(b_data, b_dims, qb);
    infr_tensor bt = make_i8_tensor(bt_data, bt_dims, qb);
    infr_tensor out = make_i8_tensor(out_data, out_dims, qy);
    infr_matmul_params params{};
    alignas(8) uint8_t ws_bytes[256] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, ws_bytes, sizeof(ws_bytes)));
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&a, &b, &params, &out, &workspace));
    const int32_t expected_acc[6] = {-3, -2, -7, 11, 4, 9};
    for (std::size_t i = 0U; i < 6U; ++i) {
        EXPECT_EQ(expected_byte(expected_acc[i]), out_data[i]) << "element " << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    int8_t out_bt_data[6] = {};
    infr_tensor out_bt = make_i8_tensor(out_bt_data, out_dims, qy);
    params.transpose_b = 1U;
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&a, &bt, &params, &out_bt, &workspace));
    for (std::size_t i = 0U; i < 6U; ++i) {
        EXPECT_EQ(out_data[i], out_bt_data[i]) << "transposed element " << i;
    }

    infr_quant asymmetric = qa;
    asymmetric.zero_point = 2;
    infr_tensor bad_a = make_i8_tensor(a_data, a_dims, asymmetric);
    params.transpose_b = 0U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_matmul_f32(&bad_a, &b, &params, &out, &workspace));
}
