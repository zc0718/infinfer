// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] FP16 transpose convolution: binary16 is storage/IO only, the registered f32 cells
 *            accumulate every tap and each output pixel rounds once.
 * @brief [zh] FP16 转置卷积：binary16 仅作存储/IO，已注册的 f32 格累加每个抽头，每个输出像素
 *            只舍入一次。
 * @since 0.1.0
 */

namespace {

infr_tensor make_tensor(void *data, infr_dtype dtype, const uint32_t *dims, uint32_t rank) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, dtype, &shape));
    tensor.quant.kind = INFR_QUANT_NONE;
    return tensor;
}

} // namespace

TEST(GraphFp16TransposeConv, MatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t filter_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t out_dims[4] = {1U, 3U, 3U, 1U};
    const float in_values[4] = {1.0F, -2.0F, 0.5F, 3.0F};
    const float filter_values[4] = {0.5F, -1.0F, 2.0F, 0.25F};
    const float bias_values[1] = {0.25F};
    uint16_t in16_data[4] = {};
    uint16_t filter16_data[4] = {};
    float in32_data[4] = {};
    float filter32_data[4] = {};
    for (std::size_t i = 0U; i < 4U; ++i) {
        in16_data[i] = infr_f16_from_f32(in_values[i]);
        filter16_data[i] = infr_f16_from_f32(filter_values[i]);
        in32_data[i] = infr_f16_to_f32(in16_data[i]);
        filter32_data[i] = infr_f16_to_f32(filter16_data[i]);
    }
    uint16_t out16_data[9] = {};
    float out32_data[9] = {};
    infr_tensor input16 = make_tensor(in16_data, INFR_DTYPE_F16, in_dims, 4U);
    infr_tensor filter16 = make_tensor(filter16_data, INFR_DTYPE_F16, filter_dims, 4U);
    infr_tensor output16 = make_tensor(out16_data, INFR_DTYPE_F16, out_dims, 4U);
    infr_tensor input32 = make_tensor(in32_data, INFR_DTYPE_F32, in_dims, 4U);
    infr_tensor filter32 = make_tensor(filter32_data, INFR_DTYPE_F32, filter_dims, 4U);
    infr_tensor output32 = make_tensor(out32_data, INFR_DTYPE_F32, out_dims, 4U);
    infr_conv_transpose_params params{};
    params.kernel_h = 2U;
    params.kernel_w = 2U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.in_channels = 1U;
    params.out_channels = 1U;
    alignas(8) uint8_t ws32_bytes[256] = {};
    alignas(8) uint8_t ws16_bytes[256] = {};
    infr_workspace ws32{};
    infr_workspace ws16{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws16, ws16_bytes, sizeof(ws16_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv_transpose_f32(&input32, &filter32, bias_values, &params, &output32, &ws32));
    ASSERT_EQ(INFR_OK,
              infr_conv_transpose_f32(&input16, &filter16, bias_values, &params, &output16, &ws16));
    for (std::size_t i = 0U; i < 9U; ++i) {
        EXPECT_EQ(infr_f16_from_f32(out32_data[i]), out16_data[i]) << "element " << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&ws16));
}
