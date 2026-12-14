// Conan::ImportEnd
//
// `dilation_h` / `dilation_w` are in the parameter struct and in the geometry, but **not** in the
// gather: the tap loop steps, and the comparison against a definition written out independently
// below still disagrees -- which is why the operator answers UNSUPPORTED instead of a plausible
// number. These cases pin exactly that state, so the day the gather is fixed this file goes red and
// has to be rewritten, rather than the fix landing silently.
//
// `dilation_h` / `dilation_w` 已经在参数结构体与几何里，但**不在**采集路径里：抽头循环会跳步，
// 而与下面独立写出的定义对比仍然不一致——所以算子答 `UNSUPPORTED` 而不是一个看起来正常的数。
// 这些用例钉住的正是这个状态：等采集路径修好，本文件会变红、必须重写，而不是让修复悄悄落地。
#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>

namespace {

infr_conv2d_params make_params(uint32_t dilation) {
    infr_conv2d_params params{};
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = 2U;
    params.pad_w = 2U;
    params.in_channels = 1U;
    params.out_channels = 1U;
    params.groups = 1U;
    params.dilation_h = dilation;
    params.dilation_w = dilation;
    return params;
}

TEST(ConvDilation, GeometryUsesTheEffectiveKernel) {
    /* 8 + 2 * 2 - ((3 - 1) * 2 + 1) + 1 = 8. A helper that still read `kernel` would answer 12.
     *
     * 8 + 2 * 2 - ((3 - 1) * 2 + 1) + 1 = 8。仍按 `kernel` 推的辅助函数会答 12。 */
    infr_conv2d_params params = make_params(2U);
    infr_shape in_shape{};
    infr_shape out_shape{};
    const uint32_t dims[4] = {1U, 8U, 8U, 1U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, dims));
    ASSERT_EQ(INFR_OK, infr_conv2d_output_shape(&params, &in_shape, &out_shape));
    EXPECT_EQ(8U, out_shape.dims[1]);
    EXPECT_EQ(8U, out_shape.dims[2]);
    EXPECT_EQ(1U, out_shape.dims[3]);
}

TEST(ConvDilation, ADilatedWindowIsRefusedNotGuessed) {
    /* The gather does not match the definition yet, so the operator must say so. A number here
     * would be the defect, not the feature.
     *
     * 采集路径与定义还不一致，所以算子必须说出来。这里给出一个数才是缺陷，不是功能。 */
    infr_conv2d_params params = make_params(2U);
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    const uint32_t in_dims[4] = {1U, 8U, 8U, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, 8U, 8U, 1U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));

    float in_data[64] = {};
    float filter_data[9] = {};
    float out_data[64] = {};
    infr_tensor in_t{};
    infr_tensor filter_t{};
    infr_tensor out_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_t, in_data, INFR_DTYPE_F32, &in_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&filter_t, filter_data, INFR_DTYPE_F32, &filter_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_t, out_data, INFR_DTYPE_F32, &out_shape));

    static uint8_t workspace_bytes[1U << 16U];
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_conv2d_f32(&in_t, &filter_t, nullptr, &params, &out_t, &workspace));
}

TEST(ConvDilation, ADenseWindowIsStillAccepted) {
    /* The guard must not catch the ordinary case: dilation 0 is "dense", the meaning every caller
     * before this field existed relied on.
     *
     * 这条守卫不能误伤普通情形：dilation 为 0 就是"稠密"，是这个字段存在之前所有调用者依赖的
     * 语义。 */
    infr_conv2d_params params = make_params(0U);
    params.pad_h = 1U;
    params.pad_w = 1U;
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    const uint32_t in_dims[4] = {1U, 4U, 4U, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, 4U, 4U, 1U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));

    float in_data[16] = {};
    float filter_data[9] = {};
    float out_data[16] = {};
    infr_tensor in_t{};
    infr_tensor filter_t{};
    infr_tensor out_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_t, in_data, INFR_DTYPE_F32, &in_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&filter_t, filter_data, INFR_DTYPE_F32, &filter_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_t, out_data, INFR_DTYPE_F32, &out_shape));

    static uint8_t workspace_bytes[1U << 16U];
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    EXPECT_EQ(INFR_OK, infr_conv2d_f32(&in_t, &filter_t, nullptr, &params, &out_t, &workspace));
}

} // namespace
// Conan::ImportEnd
