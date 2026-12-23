// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] Convolution execution traces expose opportunistic-path fallbacks.
 * @brief [zh] 卷积执行轨迹暴露机会性路径的回退原因。
 * @note [en] The fallback paths must still produce bit-identical output to the
 * large-workspace path; a missing halo-staging allocation is the portable case
 * that exercises the public trace without needing a vendor build.
 * @note [zh] 回退路径必须仍与大工作区路径逐位相同；边框暂存分配失败是无需厂商构建
 * 即可验证公开轨迹的可移植用例。
 * @since 0.1.0
 */

namespace {

constexpr uint32_t kInH = 3U;
constexpr uint32_t kInW = 3U;
constexpr uint32_t kOutH = 4U; /* (3 + pad_h 1 + pad_bottom 2 - 3) + 1 */
constexpr uint32_t kOutW = 3U;

struct f32_conv_case {
    std::vector<float> input;
    std::vector<float> filter;
    std::vector<float> output;
    infr_tensor input_tensor{};
    infr_tensor filter_tensor{};
    infr_tensor output_tensor{};
    infr_conv2d_params params{};
};

f32_conv_case make_f32_case() {
    f32_conv_case c;
    c.input = {0.5F, -1.0F, 2.0F, 1.5F, 0.25F, -0.75F, 3.0F, 1.0F, -0.5F};
    c.filter = {0.5F, -0.25F, 0.75F, 1.0F, -1.0F, 0.5F, -0.5F, 0.25F, 1.0F};
    c.output.assign(static_cast<size_t>(kOutH) * kOutW, 0.0F);
    const uint32_t in_dims[4] = {1U, kInH, kInW, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, kOutH, kOutW, 1U};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.input_tensor, c.input.data(), INFR_DTYPE_F32, &in_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.filter_tensor, c.filter.data(), INFR_DTYPE_F32, &filter_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.output_tensor, c.output.data(), INFR_DTYPE_F32, &out_shape));
    c.params.kernel_h = 3U;
    c.params.kernel_w = 3U;
    c.params.stride_h = 1U;
    c.params.stride_w = 1U;
    c.params.pad_h = 1U;
    c.params.pad_w = 1U;
    c.params.pad_bottom = 2U;
    c.params.pad_right = 1U;
    c.params.in_channels = 1U;
    c.params.out_channels = 1U;
    c.params.groups = 1U;
    return c;
}

struct i8_conv_case {
    std::vector<int8_t> input;
    std::vector<int8_t> filter;
    std::vector<int8_t> output;
    infr_tensor input_tensor{};
    infr_tensor filter_tensor{};
    infr_tensor output_tensor{};
    infr_conv2d_params params{};
};

i8_conv_case make_i8_vendor_case() {
    i8_conv_case c;
    c.input = {1, -2, 3, -4, 5, -6, 7, -8, 9};
    c.filter = {1, 2, -1, 3, -2, 1, 1, -1, 2};
    c.output.assign(9U, 0);
    const uint32_t in_dims[4] = {1U, kInH, kInW, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, kInH, kInW, 1U};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.input_tensor, c.input.data(), INFR_DTYPE_I8, &in_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.filter_tensor, c.filter.data(), INFR_DTYPE_I8, &filter_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.output_tensor, c.output.data(), INFR_DTYPE_I8, &out_shape));
    c.input_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    c.input_tensor.quant.scale = 1.0F;
    c.input_tensor.quant.zero_point = 0;
    c.filter_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    c.filter_tensor.quant.scale = 1.0F;
    c.filter_tensor.quant.zero_point = 0;
    c.output_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    c.output_tensor.quant.scale = 1.0F;
    c.output_tensor.quant.zero_point = 0;
    c.params = make_f32_case().params;
    c.params.pad_bottom = 0U;
    c.params.pad_right = 0U;
    return c;
}

i8_conv_case make_i8_case() {
    i8_conv_case c;
    c.input = {1, -2, 3, -4, 5, -6, 7, -8, 9};
    c.filter = {1, 2, -1, 3, -2, 1, 1, -1, 2};
    c.output.assign(static_cast<size_t>(kOutH) * kOutW, 0);
    const uint32_t in_dims[4] = {1U, kInH, kInW, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, kOutH, kOutW, 1U};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.input_tensor, c.input.data(), INFR_DTYPE_I8, &in_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.filter_tensor, c.filter.data(), INFR_DTYPE_I8, &filter_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&c.output_tensor, c.output.data(), INFR_DTYPE_I8, &out_shape));
    c.input_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    c.input_tensor.quant.scale = 1.0F;
    c.input_tensor.quant.zero_point = 0;
    c.filter_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    c.filter_tensor.quant.scale = 1.0F;
    c.filter_tensor.quant.zero_point = 0;
    c.output_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    c.output_tensor.quant.scale = 1.0F;
    c.output_tensor.quant.zero_point = 0;
    c.params = make_f32_case().params;
    return c;
}

} // namespace

TEST(Conv2dFallback, F32TraceReportsScalarPathAndHaloFallback) {
    f32_conv_case direct = make_f32_case();
    alignas(16) uint8_t direct_buffer[2048] = {};
    infr_workspace direct_ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_ws, direct_buffer, sizeof(direct_buffer)));
    infr_conv2d_trace direct_trace{};
    ASSERT_EQ(INFR_OK, infr_conv2d_f32_trace(&direct.input_tensor, &direct.filter_tensor, nullptr, &direct.params,
                                             &direct.output_tensor, &direct_ws, &direct_trace));
    EXPECT_EQ(sizeof(infr_conv2d_trace), direct_trace.struct_size);
    EXPECT_EQ(INFR_CONV2D_TRACE_VERSION, direct_trace.version);
    EXPECT_NE(static_cast<uint32_t>(INFR_CONV2D_PATH_F16), direct_trace.path);
    EXPECT_EQ(0U, direct_trace.fallback_mask);

    f32_conv_case tight = make_f32_case();
    alignas(16) uint8_t tight_buffer[48] = {};
    infr_workspace tight_ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&tight_ws, tight_buffer, sizeof(tight_buffer)));
    infr_conv2d_trace tight_trace{};
    ASSERT_EQ(INFR_OK, infr_conv2d_f32_trace(&tight.input_tensor, &tight.filter_tensor, nullptr, &tight.params,
                                             &tight.output_tensor, &tight_ws, &tight_trace));
    EXPECT_EQ(static_cast<uint32_t>(INFR_CONV2D_PATH_SCALAR), tight_trace.path);
    EXPECT_NE(0U, tight_trace.fallback_mask & INFR_CONV2D_FALLBACK_HALO_WORKSPACE);
    EXPECT_EQ(0, std::memcmp(direct.output.data(), tight.output.data(), direct.output.size() * sizeof(float)));
    EXPECT_EQ(0U, infr_workspace_used(&tight_ws));
}

TEST(Conv2dFallback, I8TraceReportsScalarPathAndHaloFallback) {
    i8_conv_case direct = make_i8_case();
    alignas(16) uint8_t direct_buffer[2048] = {};
    infr_workspace direct_ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_ws, direct_buffer, sizeof(direct_buffer)));
    infr_conv2d_trace direct_trace{};
    ASSERT_EQ(INFR_OK, infr_conv2d_i8_trace(&direct.input_tensor, &direct.filter_tensor, nullptr, &direct.params,
                                            &direct.output_tensor, &direct_ws, &direct_trace));
    EXPECT_EQ(sizeof(infr_conv2d_trace), direct_trace.struct_size);
    EXPECT_EQ(INFR_CONV2D_TRACE_VERSION, direct_trace.version);
    EXPECT_NE(static_cast<uint32_t>(INFR_CONV2D_PATH_F16), direct_trace.path);
    EXPECT_EQ(0U, direct_trace.fallback_mask);

    i8_conv_case tight = make_i8_case();
    alignas(16) uint8_t tight_buffer[32] = {};
    infr_workspace tight_ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&tight_ws, tight_buffer, sizeof(tight_buffer)));
    infr_conv2d_trace tight_trace{};
    ASSERT_EQ(INFR_OK, infr_conv2d_i8_trace(&tight.input_tensor, &tight.filter_tensor, nullptr, &tight.params,
                                            &tight.output_tensor, &tight_ws, &tight_trace));
    EXPECT_EQ(static_cast<uint32_t>(INFR_CONV2D_PATH_SCALAR), tight_trace.path);
    EXPECT_NE(0U, tight_trace.fallback_mask & INFR_CONV2D_FALLBACK_HALO_WORKSPACE);
    EXPECT_EQ(0, std::memcmp(direct.output.data(), tight.output.data(), direct.output.size() * sizeof(int8_t)));
    EXPECT_EQ(0U, infr_workspace_used(&tight_ws));
}

TEST(Conv2dFallback, F32VendorTraceReportsVendorAndRefusal) {
    if (infr_backend_conv2d_f32_present() == 0) {
        GTEST_SKIP() << "this build has no f32 vendor backend";
    }

    /* A 1x1, zero-padding square convolution is accepted by the vendor seam and
     * has an arithmetic result simple enough to check without a second path. */
    f32_conv_case vendor = make_f32_case();
    vendor.input = {1.0F, -2.0F, 3.0F, -4.0F};
    vendor.filter = {0.5F};
    vendor.output.assign(4U, 0.0F);
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t filter_dims[4] = {1U, 1U, 1U, 1U};
    const uint32_t out_dims[4] = {1U, 2U, 2U, 1U};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&vendor.input_tensor, vendor.input.data(), INFR_DTYPE_F32, &in_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&vendor.filter_tensor, vendor.filter.data(), INFR_DTYPE_F32, &filter_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&vendor.output_tensor, vendor.output.data(), INFR_DTYPE_F32, &out_shape));
    vendor.params.kernel_h = 1U;
    vendor.params.kernel_w = 1U;
    vendor.params.pad_h = 0U;
    vendor.params.pad_w = 0U;
    vendor.params.pad_bottom = 0U;
    vendor.params.pad_right = 0U;
    alignas(16) uint8_t buffer[2048] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, buffer, sizeof(buffer)));
    infr_conv2d_trace trace{};
    ASSERT_EQ(INFR_OK, infr_conv2d_f32_trace(&vendor.input_tensor, &vendor.filter_tensor, nullptr, &vendor.params,
                                             &vendor.output_tensor, &ws, &trace));
    EXPECT_EQ(static_cast<uint32_t>(INFR_CONV2D_PATH_VENDOR), trace.path);
    EXPECT_EQ(0U, trace.fallback_mask);
    EXPECT_EQ(0U, infr_workspace_used(&ws));
    EXPECT_FLOAT_EQ(0.5F, vendor.output[0]);
    EXPECT_FLOAT_EQ(-1.0F, vendor.output[1]);
    EXPECT_FLOAT_EQ(1.5F, vendor.output[2]);
    EXPECT_FLOAT_EQ(-2.0F, vendor.output[3]);

    /* Dilation changes the effective kernel reach; the float vendor seam has no
     * dilation argument and its reshape output therefore disagrees with the
     * caller's shape. The refusal must fall through to the portable composition. */
    f32_conv_case refused = make_f32_case();
    refused.input = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F};
    refused.filter = {1.0F, 0.0F, 0.0F, 1.0F};
    refused.output.assign(1U, 0.0F);
    const uint32_t refused_in_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t refused_filter_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t refused_out_dims[4] = {1U, 1U, 1U, 1U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, refused_in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, refused_filter_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, refused_out_dims));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&refused.input_tensor, refused.input.data(), INFR_DTYPE_F32, &in_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&refused.filter_tensor, refused.filter.data(), INFR_DTYPE_F32, &filter_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&refused.output_tensor, refused.output.data(), INFR_DTYPE_F32, &out_shape));
    refused.params.kernel_h = 2U;
    refused.params.kernel_w = 2U;
    refused.params.dilation_h = 2U;
    refused.params.dilation_w = 2U;
    refused.params.pad_h = 0U;
    refused.params.pad_w = 0U;
    refused.params.pad_bottom = 0U;
    refused.params.pad_right = 0U;
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, buffer, sizeof(buffer)));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32_trace(&refused.input_tensor, &refused.filter_tensor, nullptr, &refused.params,
                                             &refused.output_tensor, &ws, &trace));
    EXPECT_EQ(static_cast<uint32_t>(INFR_CONV2D_PATH_SCALAR), trace.path);
    EXPECT_NE(0U, trace.fallback_mask & INFR_CONV2D_FALLBACK_VENDOR_REFUSED);
    EXPECT_EQ(0U, infr_workspace_used(&ws));
    EXPECT_FLOAT_EQ(10.0F, refused.output[0]);
}

TEST(Conv2dFallback, I8VendorTraceReportsVendorScratchAndRefusal) {
    if (infr_backend_conv2d_i8_scratch_bytes(kInH, kInW, 1U, 1U, 3U, 3U, 1U) == 0U) {
        GTEST_SKIP() << "this build has no int8 vendor backend";
    }
    alignas(16) uint8_t buffer[2048] = {};
    infr_workspace ws{};
    int32_t bias[1] = {0};

    i8_conv_case vendor = make_i8_vendor_case();
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, buffer, sizeof(buffer)));
    infr_conv2d_trace trace{};
    ASSERT_EQ(INFR_OK, infr_conv2d_i8_trace(&vendor.input_tensor, &vendor.filter_tensor, bias, &vendor.params,
                                            &vendor.output_tensor, &ws, &trace));
    EXPECT_EQ(static_cast<uint32_t>(INFR_CONV2D_PATH_VENDOR), trace.path);
    EXPECT_EQ(0U, trace.fallback_mask);
    EXPECT_EQ(0U, infr_workspace_used(&ws));

    i8_conv_case scalar = make_i8_vendor_case();
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, buffer, sizeof(buffer)));
    ASSERT_EQ(INFR_OK, infr_conv2d_i8_trace(&scalar.input_tensor, &scalar.filter_tensor, nullptr, &scalar.params,
                                            &scalar.output_tensor, &ws, &trace));
    EXPECT_EQ(static_cast<uint32_t>(INFR_CONV2D_PATH_SCALAR), trace.path);
    EXPECT_EQ(0, std::memcmp(vendor.output.data(), scalar.output.data(), vendor.output.size() * sizeof(int8_t)));

    /* A one-byte workspace cannot hold the vendor's scratch; the trace must name
     * that fallback and leave the reservation released. */
    i8_conv_case scratch = make_i8_vendor_case();
    alignas(16) uint8_t tiny[1] = {};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, tiny, sizeof(tiny)));
    const infr_status scratch_status = infr_conv2d_i8_trace(
        &scratch.input_tensor, &scratch.filter_tensor, bias, &scratch.params, &scratch.output_tensor, &ws, &trace);
    EXPECT_NE(INFR_OK, scratch_status);
    EXPECT_NE(0U, trace.fallback_mask & INFR_CONV2D_FALLBACK_VENDOR_SCRATCH);
    EXPECT_EQ(0U, infr_workspace_used(&ws));

    /* A zero per-channel weight scale makes both vendor backends refuse before
     * the scalar fallback; the trace must still name VENDOR_REFUSED. */
    i8_conv_case refused = make_i8_vendor_case();
    float zero_scale[1] = {0.0F};
    refused.filter_tensor.quant.kind = INFR_QUANT_PER_CHANNEL;
    refused.filter_tensor.quant.channel_scales = zero_scale;
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, buffer, sizeof(buffer)));
    const infr_status refused_status = infr_conv2d_i8_trace(
        &refused.input_tensor, &refused.filter_tensor, bias, &refused.params, &refused.output_tensor, &ws, &trace);
    EXPECT_NE(INFR_OK, refused_status);
    EXPECT_EQ(static_cast<uint32_t>(INFR_CONV2D_PATH_SCALAR), trace.path);
    EXPECT_NE(0U, trace.fallback_mask & INFR_CONV2D_FALLBACK_VENDOR_REFUSED);
    EXPECT_EQ(0U, infr_workspace_used(&ws));
}

TEST(Conv2dFallback, TraceValidationAndLegacyNullPath) {
    f32_conv_case c = make_f32_case();
    alignas(16) uint8_t buffer[2048] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, buffer, sizeof(buffer)));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32_trace(&c.input_tensor, &c.filter_tensor, nullptr, &c.params, &c.output_tensor,
                                             &ws, nullptr));

    infr_conv2d_trace short_trace{};
    short_trace.struct_size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_conv2d_f32_trace(&c.input_tensor, &c.filter_tensor, nullptr, &c.params,
                                                               &c.output_tensor, &ws, &short_trace));
    infr_conv2d_trace bad_version{};
    bad_version.struct_size = static_cast<uint32_t>(sizeof(bad_version));
    bad_version.version = 99U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_conv2d_i8_trace(&c.input_tensor, &c.filter_tensor, nullptr, &c.params,
                                                              &c.output_tensor, &ws, &bad_version));
}
