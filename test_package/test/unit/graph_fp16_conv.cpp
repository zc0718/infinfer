// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] FP16 dense and depthwise convolution: binary16 is storage/IO only, windows/filter
 *            rows are widened to f32, the registered f32 `fc`/`add` cells accumulate, and each
 *            output element rounds once.
 * @brief [zh] FP16 稠密与逐通道卷积：binary16 仅作存储/IO，窗口/滤波器行扩成 f32，已注册的
 *            f32 `fc`/`add` 格累加，每个输出元素只舍入一次。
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

void make_pair(const std::vector<float> &values, std::vector<uint16_t> *bits, std::vector<float> *decoded) {
    bits->resize(values.size());
    decoded->resize(values.size());
    for (std::size_t i = 0U; i < values.size(); ++i) {
        (*bits)[i] = infr_f16_from_f32(values[i]);
        (*decoded)[i] = infr_f16_to_f32((*bits)[i]);
    }
}

} // namespace

TEST(GraphFp16Conv, DenseMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 2U, 2U, 2U};
    const uint32_t filter_dims[4] = {2U, 2U, 2U, 2U};
    const uint32_t out_dims[4] = {1U, 4U, 3U, 2U};
    std::vector<float> in_values = {0.5F,  -1.0F, 1.25F, 0.25F, -0.75F, 2.0F, 0.125F, -0.5F};
    std::vector<float> filter_values = {0.25F, -0.5F, 1.0F, 0.75F, -1.25F, 0.5F, 0.125F, 1.5F,
                                        -0.75F, 1.0F, 0.5F, -0.25F, 2.0F, 0.125F, -0.5F, 0.75F};
    const float bias_values[2] = {0.25F, -0.5F};
    std::vector<uint16_t> in16;
    std::vector<uint16_t> filter16;
    std::vector<float> in32;
    std::vector<float> filter32;
    make_pair(in_values, &in16, &in32);
    make_pair(filter_values, &filter16, &filter32);
    std::vector<uint16_t> out16(24U, 0U);
    std::vector<float> out32(24U, 0.0F);
    infr_tensor input16 = make_tensor(in16.data(), INFR_DTYPE_F16, in_dims, 4U);
    infr_tensor filter16_t = make_tensor(filter16.data(), INFR_DTYPE_F16, filter_dims, 4U);
    infr_tensor output16 = make_tensor(out16.data(), INFR_DTYPE_F16, out_dims, 4U);
    infr_tensor input32 = make_tensor(in32.data(), INFR_DTYPE_F32, in_dims, 4U);
    infr_tensor filter32_t = make_tensor(filter32.data(), INFR_DTYPE_F32, filter_dims, 4U);
    infr_tensor output32 = make_tensor(out32.data(), INFR_DTYPE_F32, out_dims, 4U);
    infr_conv2d_params params{};
    params.kernel_h = 2U;
    params.kernel_w = 2U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = 1U;
    params.pad_bottom = 2U;
    params.pad_w = 1U;
    params.in_channels = 2U;
    params.out_channels = 2U;
    params.groups = 1U;
    alignas(8) uint8_t ws32_bytes[4096] = {};
    alignas(8) uint8_t ws16_bytes[4096] = {};
    infr_workspace ws32{};
    infr_workspace ws16{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws16, ws16_bytes, sizeof(ws16_bytes)));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&input32, &filter32_t, bias_values, &params, &output32, &ws32));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&input16, &filter16_t, bias_values, &params, &output16, &ws16));
    for (std::size_t i = 0U; i < out16.size(); ++i) {
        EXPECT_EQ(infr_f16_from_f32(out32[i]), out16[i]) << "element " << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&ws16));
}

TEST(GraphFp16Conv, DepthwiseMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 2U, 2U, 2U};
    const uint32_t filter_dims[4] = {2U, 2U, 2U, 1U};
    const uint32_t out_dims[4] = {1U, 4U, 1U, 2U};
    const std::vector<float> in_values = {0.5F, -1.0F, 1.25F, 0.25F, -0.75F, 2.0F, 0.125F, -0.5F};
    const std::vector<float> filter_values = {0.25F, -0.5F, 1.0F, 0.75F, -1.25F, 0.5F, 0.125F, 1.5F};
    const float bias_values[2] = {0.125F, -0.25F};
    std::vector<uint16_t> in16;
    std::vector<uint16_t> filter16;
    std::vector<float> in32;
    std::vector<float> filter32;
    make_pair(in_values, &in16, &in32);
    make_pair(filter_values, &filter16, &filter32);
    std::vector<uint16_t> out16(8U, 0U);
    std::vector<float> out32(8U, 0.0F);
    infr_tensor input16 = make_tensor(in16.data(), INFR_DTYPE_F16, in_dims, 4U);
    infr_tensor filter16_t = make_tensor(filter16.data(), INFR_DTYPE_F16, filter_dims, 4U);
    infr_tensor output16 = make_tensor(out16.data(), INFR_DTYPE_F16, out_dims, 4U);
    infr_tensor input32 = make_tensor(in32.data(), INFR_DTYPE_F32, in_dims, 4U);
    infr_tensor filter32_t = make_tensor(filter32.data(), INFR_DTYPE_F32, filter_dims, 4U);
    infr_tensor output32 = make_tensor(out32.data(), INFR_DTYPE_F32, out_dims, 4U);
    infr_conv2d_params params{};
    params.kernel_h = 2U;
    params.kernel_w = 2U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = 1U;
    params.pad_bottom = 2U;
    params.pad_w = 0U;
    params.in_channels = 2U;
    params.out_channels = 2U;
    params.groups = 2U;
    alignas(8) uint8_t ws32_bytes[4096] = {};
    alignas(8) uint8_t ws16_bytes[4096] = {};
    infr_workspace ws32{};
    infr_workspace ws16{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws16, ws16_bytes, sizeof(ws16_bytes)));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&input32, &filter32_t, bias_values, &params, &output32, &ws32));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&input16, &filter16_t, bias_values, &params, &output16, &ws16));
    for (std::size_t i = 0U; i < out16.size(); ++i) {
        EXPECT_EQ(infr_f16_from_f32(out32[i]), out16[i]) << "element " << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&ws16));
}
