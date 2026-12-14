// Conan::ImportEnd
//
// `dilation_h` / `dilation_w` change the geometry to the **effective** kernel `(k - 1) * d + 1` and
// the frame gather to one tap per `d` pixels. Three cases, each failing for its own reason:
//
//   1. d = 2 over an 8x8 input with pad 2 matches a definition written out independently below;
//   2. d = 4 across a 9x9 input does the same at a spacing wide enough to read the whole image;
//   3. d = 2 and d = 1 disagree on the same weights -- the guard that makes case 1 impossible to
//      pass by ignoring the parameter.
//
// The first version of this file was red for a reason worth keeping in view: the fused 3x3 path is
// chosen by `in_per_group == 1`, which a *one-channel dense* layer satisfies too, so it answered a
// dense window over a dilated extent. Right extent, wrong pixels -- caught here and nowhere else.
//
// `dilation_h` / `dilation_w` 把几何换成**有效核** `(k - 1) * d + 1`，并把采集改成每 `d` 个
// 像素取一个抽头。三个用例各自会因不同理由变红：
//
//   1. d = 2、8x8 输入、pad 2，与下面独立写出的定义一致；
//   2. d = 4、9x9 输入，在足够宽的间隔上同样一致；
//   3. 同一组权重下 d = 2 与 d = 1 不相等——这条守卫让用例 1 无法靠"忽略参数"通过。
//
// 本文件第一版是红的，而那个原因值得留在视野里：3x3 融合路径的判据是 `in_per_group == 1`，
// **单通道的稠密层也满足它**，于是它在扩张范围上答出了一个稠密窗口。范围对、像素错——只有这里
// 抓到过。
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr size_t kWorkspaceBytes = 1U << 16U;

/* The definition, written out here so this file and the operator share no code.
 *
 * 定义独立写在这里，与算子不共享任何代码。 */
std::vector<double> reference(const std::vector<float>& input, uint32_t in_h, uint32_t in_w,
                              const std::vector<float>& filter, uint32_t out_c, uint32_t k, uint32_t pad,
                              uint32_t dilation) {
    const uint32_t reach = ((k - 1U) * dilation) + 1U;
    const uint32_t out_h = in_h + (2U * pad) - reach + 1U;
    const uint32_t out_w = in_w + (2U * pad) - reach + 1U;
    std::vector<double> out(static_cast<size_t>(out_c) * out_h * out_w, 0.0);
    for (uint32_t oc = 0U; oc < out_c; ++oc) {
        for (uint32_t oy = 0U; oy < out_h; ++oy) {
            for (uint32_t ox = 0U; ox < out_w; ++ox) {
                double sum = 0.0;
                for (uint32_t ky = 0U; ky < k; ++ky) {
                    for (uint32_t kx = 0U; kx < k; ++kx) {
                        const int64_t iy =
                            static_cast<int64_t>(oy) + static_cast<int64_t>(ky * dilation) - static_cast<int64_t>(pad);
                        const int64_t ix =
                            static_cast<int64_t>(ox) + static_cast<int64_t>(kx * dilation) - static_cast<int64_t>(pad);
                        if (iy < 0 || ix < 0 || iy >= static_cast<int64_t>(in_h) || ix >= static_cast<int64_t>(in_w)) {
                            continue;
                        }
                        sum += static_cast<double>(filter[(static_cast<size_t>(oc) * k + ky) * k + kx]) *
                               static_cast<double>(input[(static_cast<size_t>(iy) * in_w) + ix]);
                    }
                }
                out[((static_cast<size_t>(oc) * out_h) + oy) * out_w + ox] = sum;
            }
        }
    }
    return out;
}

std::vector<float> run(const std::vector<float>& input, uint32_t in_h, uint32_t in_w, const std::vector<float>& filter,
                       uint32_t out_c, uint32_t k, uint32_t pad, uint32_t dilation, uint32_t* out_h, uint32_t* out_w) {
    infr_conv2d_params params{};
    params.kernel_h = k;
    params.kernel_w = k;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = pad;
    params.pad_w = pad;
    params.in_channels = 1U;
    params.out_channels = out_c;
    params.groups = 1U;
    params.dilation_h = dilation;
    params.dilation_w = dilation;

    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    const uint32_t in_dims[4] = {1U, in_h, in_w, 1U};
    const uint32_t filter_dims[4] = {out_c, k, k, 1U};
    EXPECT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    /* The extent is asked of the operator, never hard-coded here: a test that writes the expected
     * output size by hand cannot notice a geometry error.
     *
     * 范围是向算子**问**出来的，绝不在这里硬编码：手写期望尺寸的测试看不出几何错误。 */
    if (infr_conv2d_output_shape(&params, &in_shape, &out_shape) != INFR_OK) {
        return {};
    }
    *out_h = out_shape.dims[1];
    *out_w = out_shape.dims[2];

    std::vector<float> in_copy(input);
    std::vector<float> filter_copy(filter);
    std::vector<float> output(static_cast<size_t>(out_c) * (*out_h) * (*out_w), 0.0F);
    infr_tensor in_t{};
    infr_tensor filter_t{};
    infr_tensor out_t{};
    EXPECT_EQ(INFR_OK, infr_tensor_init(&in_t, in_copy.data(), INFR_DTYPE_F32, &in_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&filter_t, filter_copy.data(), INFR_DTYPE_F32, &filter_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&out_t, output.data(), INFR_DTYPE_F32, &out_shape));

    static std::vector<uint8_t> workspace_bytes;
    workspace_bytes.assign(kWorkspaceBytes, 0U);
    infr_workspace workspace{};
    EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    EXPECT_EQ(INFR_OK, infr_conv2d_f32(&in_t, &filter_t, nullptr, &params, &out_t, &workspace));
    return output;
}

void expect_close(const std::vector<float>& got, const std::vector<double>& want) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0U; i < got.size(); ++i) {
        const double scale = std::fabs(want[i]) > 1.0 ? std::fabs(want[i]) : 1.0;
        EXPECT_NEAR(want[i], static_cast<double>(got[i]), 1e-5 * scale) << "element " << i;
    }
}

TEST(ConvDilation, GeometryUsesTheEffectiveKernel) {
    /* 8 + 2 * 2 - ((3 - 1) * 2 + 1) + 1 = 8. A helper that still read `kernel` would answer 12.
     *
     * 8 + 2 * 2 - ((3 - 1) * 2 + 1) + 1 = 8。仍按 `kernel` 推的辅助函数会答 12。 */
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
    params.dilation_h = 2U;
    params.dilation_w = 2U;
    infr_shape in_shape{};
    infr_shape out_shape{};
    const uint32_t dims[4] = {1U, 8U, 8U, 1U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, dims));
    ASSERT_EQ(INFR_OK, infr_conv2d_output_shape(&params, &in_shape, &out_shape));
    EXPECT_EQ(8U, out_shape.dims[1]);
    EXPECT_EQ(8U, out_shape.dims[2]);
}

TEST(ConvDilation, MatchesTheDefinitionAtTwo) {
    std::vector<float> ramp(64U);
    for (size_t i = 0U; i < ramp.size(); ++i) {
        ramp[i] = (static_cast<float>(i % 7U) * 0.25F) - 0.5F;
    }
    const std::vector<float> filter = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F};
    uint32_t out_h = 0U;
    uint32_t out_w = 0U;
    const std::vector<float> got = run(ramp, 8U, 8U, filter, 1U, 3U, 2U, 2U, &out_h, &out_w);
    ASSERT_EQ(8U, out_h);
    ASSERT_EQ(8U, out_w);
    expect_close(got, reference(ramp, 8U, 8U, filter, 1U, 3U, 2U, 2U));
}

TEST(ConvDilation, MatchesTheDefinitionAtFour) {
    std::vector<float> ramp(81U);
    for (size_t i = 0U; i < ramp.size(); ++i) {
        ramp[i] = static_cast<float>((i * 5U) % 11U) * 0.125F;
    }
    const std::vector<float> filter = {0.5F, -1.0F, 2.0F, 1.5F, 0.25F, -0.75F, 3.0F, 1.0F, -2.0F};
    uint32_t out_h = 0U;
    uint32_t out_w = 0U;
    const std::vector<float> got = run(ramp, 9U, 9U, filter, 1U, 3U, 4U, 4U, &out_h, &out_w);
    ASSERT_EQ(9U, out_h);
    ASSERT_EQ(9U, out_w);
    expect_close(got, reference(ramp, 9U, 9U, filter, 1U, 3U, 4U, 4U));
}

TEST(ConvDilation, TwoIsNotOneOnTheSameWeights) {
    std::vector<float> ramp(49U);
    for (size_t i = 0U; i < ramp.size(); ++i) {
        ramp[i] = static_cast<float>(i);
    }
    const std::vector<float> filter = {1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    uint32_t dense_h = 0U;
    uint32_t dense_w = 0U;
    uint32_t dilated_h = 0U;
    uint32_t dilated_w = 0U;
    const std::vector<float> dense = run(ramp, 7U, 7U, filter, 1U, 3U, 1U, 1U, &dense_h, &dense_w);
    const std::vector<float> dilated = run(ramp, 7U, 7U, filter, 1U, 3U, 1U, 2U, &dilated_h, &dilated_w);
    /* 7 + 2 * 1 - 3 + 1 = 7 dense; 7 + 2 * 1 - 5 + 1 = 5 dilated.
     *
     * 稠密 7 + 2 * 1 - 3 + 1 = 7；扩张 7 + 2 * 1 - 5 + 1 = 5。 */
    ASSERT_EQ(7U, dense_h);
    ASSERT_EQ(5U, dilated_h);
    expect_close(dense, reference(ramp, 7U, 7U, filter, 1U, 3U, 1U, 1U));
    expect_close(dilated, reference(ramp, 7U, 7U, filter, 1U, 3U, 1U, 2U));
    EXPECT_NE(dense[0], dilated[0]);
}

} // namespace
// Conan::ImportEnd
