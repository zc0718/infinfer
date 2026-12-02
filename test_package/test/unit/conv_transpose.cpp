// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] Transpose convolution: the shape arithmetic, and the arithmetic itself against a
 *            reference written the other way round.
 * @brief [zh] 转置卷积：尺寸算术，以及算术本身对着一个**反过来写**的参考实现比对。
 * @note [en] The operator walks the output and asks which input pixels reach it; the reference below
 *            walks the input and scatters into the output. Those are the same definition written in
 *            two directions, so agreeing on them is evidence about the mapping and not about a
 *            copied loop. Every value here is a small integer, so all the products and sums are
 *            exact in fp32 and the comparison is **equality** rather than a tolerance choice.
 * @note [zh] 算子走输出、问哪些输入像素能到达它；下面的参考实现走输入、把贡献撒进输出。同一个定义
 *            的两个方向，所以两者一致是关于**映射**的证据，而不是抄了一遍循环。这里每个值都是小整数，
 *            于是所有乘积与和都在 fp32 里精确，比较用**相等**而不是挑一个容差。
 * @since 0.1.0
 */

namespace {

/* A deterministic fill: no random source, so a failure is reproducible from the source alone.
 *
 * 确定性填充：不用随机源，于是失败可以只凭源码复现。 */
std::vector<float> integer_field(std::size_t count, std::uint32_t seed, int low, int high) {
    std::vector<float> values(count, 0.0F);
    std::uint32_t state = seed;
    const int span = (high - low) + 1;
    for (std::size_t i = 0; i < count; ++i) {
        state = (state * 1664525U) + 1013904223U;
        values[i] = static_cast<float>(low + static_cast<int>((state >> 16) % static_cast<std::uint32_t>(span)));
    }
    return values;
}

/* The definition, written from the input's side: every input pixel contributes to the output
 * positions its filter taps reach, and positions that fall outside the map are dropped.
 *
 * 定义，从输入侧写：每个输入像素向它的滤波器抽头所及的输出位置贡献，落到图外的位置被丢弃。 */
std::vector<float> scatter_reference(const std::vector<float>& input, const std::vector<float>& filter,
                                     const std::vector<float>& bias, std::uint32_t in_h, std::uint32_t in_w,
                                     std::uint32_t in_c, std::uint32_t kh, std::uint32_t kw, std::uint32_t out_c,
                                     std::uint32_t stride_h, std::uint32_t stride_w, std::uint32_t pad_top,
                                     std::uint32_t pad_left, std::uint32_t out_h, std::uint32_t out_w) {
    std::vector<float> out(static_cast<std::size_t>(out_h) * out_w * out_c, 0.0F);
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
        for (std::uint32_t ow = 0; ow < out_w; ++ow) {
            for (std::uint32_t oc = 0; oc < out_c; ++oc) {
                out[((static_cast<std::size_t>(oh) * out_w) + ow) * out_c + oc] = bias[oc];
            }
        }
    }
    for (std::uint32_t ih = 0; ih < in_h; ++ih) {
        for (std::uint32_t iw = 0; iw < in_w; ++iw) {
            for (std::uint32_t kh_i = 0; kh_i < kh; ++kh_i) {
                const long long oh = (static_cast<long long>(ih) * stride_h) - pad_top + kh_i;
                if (oh < 0 || oh >= static_cast<long long>(out_h)) {
                    continue;
                }
                for (std::uint32_t kw_i = 0; kw_i < kw; ++kw_i) {
                    const long long ow = (static_cast<long long>(iw) * stride_w) - pad_left + kw_i;
                    if (ow < 0 || ow >= static_cast<long long>(out_w)) {
                        continue;
                    }
                    for (std::uint32_t oc = 0; oc < out_c; ++oc) {
                        float accumulator = 0.0F;
                        for (std::uint32_t ic = 0; ic < in_c; ++ic) {
                            const float x = input[((static_cast<std::size_t>(ih) * in_w) + iw) * in_c + ic];
                            /* OHWI, the same layout the operator reads. */
                            const float w =
                                filter[((((static_cast<std::size_t>(oc) * kh) + kh_i) * kw) + kw_i) * in_c + ic];
                            accumulator += x * w;
                        }
                        out[((static_cast<std::size_t>(oh) * out_w) + ow) * out_c + oc] += accumulator;
                    }
                }
            }
        }
    }
    return out;
}

struct geometry {
    std::uint32_t in_h;
    std::uint32_t in_w;
    std::uint32_t in_c;
    std::uint32_t kh;
    std::uint32_t kw;
    std::uint32_t out_c;
    std::uint32_t stride_h;
    std::uint32_t stride_w;
    std::uint32_t pad_top;
    std::uint32_t pad_bottom;
    std::uint32_t pad_left;
    std::uint32_t pad_right;
};

/* One shape through both halves: the declared output extent is checked against the shape helper,
 * the operator is run, and the result is compared with the scatter reference.
 *
 * 一个形状走两半：声明的输出尺寸先与形状辅助函数核对，再跑算子，最后与撒点参考比较。 */
void run_case(const geometry& g, std::uint32_t expected_out_h, std::uint32_t expected_out_w) {
    infr_conv_transpose_params params{};
    params.kernel_h = g.kh;
    params.kernel_w = g.kw;
    params.stride_h = g.stride_h;
    params.stride_w = g.stride_w;
    params.in_channels = g.in_c;
    params.out_channels = g.out_c;
    params.pad_top = g.pad_top;
    params.pad_bottom = g.pad_bottom;
    params.pad_left = g.pad_left;
    params.pad_right = g.pad_right;

    infr_shape in_shape{};
    const std::uint32_t in_dims[4] = {1U, g.in_h, g.in_w, g.in_c};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    infr_shape derived{};
    ASSERT_EQ(INFR_OK, infr_conv_transpose_output_shape(&params, &in_shape, &derived));
    /* The helper is the one place the extent is computed, so the test pins it rather than
     * recomputing the formula a second time and agreeing with itself.
     *
     * 尺寸只由辅助函数算一处，所以测试**钉住**它，而不是把公式再写一遍然后自己同意自己。 */
    EXPECT_EQ(1U, derived.dims[0]);
    EXPECT_EQ(expected_out_h, derived.dims[1]);
    EXPECT_EQ(expected_out_w, derived.dims[2]);
    EXPECT_EQ(g.out_c, derived.dims[3]);

    auto input = integer_field(static_cast<std::size_t>(g.in_h) * g.in_w * g.in_c, 12345U, -4, 4);
    auto filter = integer_field(static_cast<std::size_t>(g.kh) * g.kw * g.out_c * g.in_c, 777U, -3, 3);
    auto bias = integer_field(g.out_c, 99U, -2, 2);

    infr_tensor in_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_tensor, input.data(), INFR_DTYPE_F32, &in_shape));
    /* `[out_channels, kernel_h, kernel_w, in_channels]`: the layout a model stores. */
    const std::uint32_t filter_dims[4] = {g.out_c, g.kh, g.kw, g.in_c};
    infr_shape filter_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    infr_tensor filter_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&filter_tensor, filter.data(), INFR_DTYPE_F32, &filter_shape));

    std::vector<float> out(static_cast<std::size_t>(expected_out_h) * expected_out_w * g.out_c, 0.0F);
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out.data(), INFR_DTYPE_F32, &derived));

    alignas(8) std::uint8_t workspace_bytes[512] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv_transpose_f32(&in_tensor, &filter_tensor, bias.data(), &params, &out_tensor, &workspace));
    /* Borrowed scratch is handed back: `EVAL` must not grow with the number of operators run.
     *
     * 借来的临时空间要还回去：`EVAL` 不随算子调用次数增长。 */
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const auto reference =
        scatter_reference(input, filter, bias, g.in_h, g.in_w, g.in_c, g.kh, g.kw, g.out_c, g.stride_h, g.stride_w,
                          g.pad_top, g.pad_left, expected_out_h, expected_out_w);
    ASSERT_EQ(reference.size(), out.size());
    for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_EQ(reference[i], out[i]) << "element " << i;
    }
}

} // namespace

TEST(ConvTranspose, DoublesTheResolutionWithStrideTwo) {
    /* The case a decoder actually uses: 3x4 in, 3x3 filter, stride 2, one pixel of padding on every
     * side, so the map grows to 5x7.
     *
     * 解码器真正用的情形：3×4 输入、3×3 滤波器、步长 2、四周各一个像素填充，图长到 5×7。 */
    run_case(geometry{3U, 4U, 2U, 3U, 3U, 3U, 2U, 2U, 1U, 1U, 1U, 1U}, 5U, 7U);
}

TEST(ConvTranspose, KeepsTheExtentWithStrideOneAndSamePadding) {
    /* Stride one with a symmetric pad reproduces the input's extent -- the "same" case, whose
     * padding is the kernel's half-width.
     *
     * 步长为一、对称填充时输出与输入同尺寸——即 "same" 情形，其填充是核宽的一半。 */
    run_case(geometry{4U, 5U, 3U, 3U, 3U, 2U, 1U, 1U, 1U, 1U, 1U, 1U}, 4U, 5U);
}

TEST(ConvTranspose, AcceptsAnAsymmetricPaddingThatMakesTheExtentOdd) {
    /* An odd total is split unevenly, and that is exactly why the padding arrives as four numbers:
     * a SAME/VALID enum could not express this case without guessing which side loses the extra
     * pixel.
     *
     * 总数为奇数时两半不相等，而这正是填充以四个数到达的原因：SAME/VALID 枚举表达不了这一情形，
     * 除非去猜多出来的那一像素归哪一侧。 */
    /* 2x2 in, 3x3 filter, stride 2: the raw span is 5x5; dropping one row on top and two rows at the
     * bottom, one column on each side, leaves 3x3 -- and the vertical halves (0 and 2) are what an
     * even split could never express.
     *
     * 2×2 输入、3×3 滤波器、步长 2：原始跨度 5×5；上方丢一行、下方丢两行、左右各丢一列，剩 3×3
     * ——垂直两半（0 与 2）正是"平分"永远表达不出来的。 */
    run_case(geometry{2U, 2U, 1U, 3U, 3U, 1U, 2U, 2U, 0U, 2U, 1U, 1U}, 3U, 3U);
}

TEST(ConvTranspose, RefusesAGeometryThatDisagreesWithItsOwnOutput) {
    infr_conv_transpose_params params{};
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 2U;
    params.stride_w = 2U;
    params.in_channels = 2U;
    params.out_channels = 2U;
    params.pad_top = 1U;
    params.pad_bottom = 1U;
    params.pad_left = 1U;
    params.pad_right = 1U;

    infr_shape in_shape{};
    const std::uint32_t in_dims[4] = {1U, 3U, 4U, 2U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    std::vector<float> input(24U, 1.0F);
    std::vector<float> filter(54U, 1.0F);
    infr_tensor in_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_tensor, input.data(), INFR_DTYPE_F32, &in_shape));
    const std::uint32_t filter_dims[4] = {2U, 3U, 3U, 2U};
    infr_shape filter_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    infr_tensor filter_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&filter_tensor, filter.data(), INFR_DTYPE_F32, &filter_shape));

    /* The true extent is 5x7; hand it a 5x6 buffer and the operator refuses instead of writing a
     * shifted map into it.
     *
     * 真实尺寸是 5×7；递一个 5×6 的缓冲区，算子拒绝而不是把一张错位的图写进去。 */
    std::vector<float> out(static_cast<std::size_t>(5 * 6 * 2), 0.0F);
    const std::uint32_t out_dims[4] = {1U, 5U, 6U, 2U};
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out.data(), INFR_DTYPE_F32, &out_shape));

    alignas(8) std::uint8_t workspace_bytes[512] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_conv_transpose_f32(&in_tensor, &filter_tensor, nullptr, &params, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace)) << "a refusal must not keep the scratch it borrowed";

    /* A stride of zero is not a geometry at all.
     *
     * 步长为零根本不是几何。 */
    infr_conv_transpose_params bad = params;
    bad.stride_h = 0U;
    infr_shape ignored{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_conv_transpose_output_shape(&bad, &in_shape, &ignored));
}

TEST(ConvTranspose, RefusesAWorkspaceTooSmallForOneInputRow) {
    infr_conv_transpose_params params{};
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.in_channels = 8U;
    params.out_channels = 4U;
    params.pad_top = 1U;
    params.pad_bottom = 1U;
    params.pad_left = 1U;
    params.pad_right = 1U;

    infr_shape in_shape{};
    const std::uint32_t in_dims[4] = {1U, 3U, 3U, 8U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    std::vector<float> input(72U, 1.0F);
    std::vector<float> filter(3U * 3U * 4U * 8U, 1.0F);
    infr_tensor in_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_tensor, input.data(), INFR_DTYPE_F32, &in_shape));
    const std::uint32_t filter_dims[4] = {4U, 3U, 3U, 8U};
    infr_shape filter_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    infr_tensor filter_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&filter_tensor, filter.data(), INFR_DTYPE_F32, &filter_shape));

    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_conv_transpose_output_shape(&params, &in_shape, &out_shape));
    std::vector<float> out(static_cast<std::size_t>(out_shape.dims[1]) * out_shape.dims[2] * out_shape.dims[3], 0.0F);
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out.data(), INFR_DTYPE_F32, &out_shape));

    /* Twelve floats are needed; eight are lent. The refusal is a status, not a truncated run.
     *
     * 需要十二个 float，只借出八个。拒绝是一个状态码，不是跑到一半截断。 */
    alignas(8) std::uint8_t workspace_bytes[8U * sizeof(float)] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_conv_transpose_f32(&in_tensor, &filter_tensor, nullptr, &params, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

namespace {

/* The integer definition, written from the input's side, with the same saturation the requantisation
 * applies. Scales are 1.0 throughout this case, so the requantisation is an exact copy with a clamp
 * and the comparison can be equality rather than a rounding discussion.
 *
 * 整数定义，从输入侧写，饱和规则与再量化相同。本用例全程 scale=1.0，所以再量化就是带截断的精确
 * 复制，比较可以是相等而不必讨论舍入。 */
std::vector<std::int8_t> scatter_reference_i8(const std::vector<std::int8_t>& input,
                                              const std::vector<std::int8_t>& filter, const std::int32_t* bias,
                                              std::uint32_t in_h, std::uint32_t in_w, std::uint32_t in_c,
                                              std::uint32_t kh, std::uint32_t kw, std::uint32_t out_c,
                                              std::uint32_t stride_h, std::uint32_t stride_w, std::uint32_t pad_top,
                                              std::uint32_t pad_left, std::uint32_t out_h, std::uint32_t out_w) {
    std::vector<std::int32_t> accum(static_cast<std::size_t>(out_h) * out_w * out_c, 0);
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
        for (std::uint32_t ow = 0; ow < out_w; ++ow) {
            for (std::uint32_t oc = 0; oc < out_c; ++oc) {
                accum[((static_cast<std::size_t>(oh) * out_w) + ow) * out_c + oc] = bias[oc];
            }
        }
    }
    for (std::uint32_t ih = 0; ih < in_h; ++ih) {
        for (std::uint32_t iw = 0; iw < in_w; ++iw) {
            for (std::uint32_t kh_i = 0; kh_i < kh; ++kh_i) {
                const long long oh = (static_cast<long long>(ih) * stride_h) - pad_top + kh_i;
                if (oh < 0 || oh >= static_cast<long long>(out_h)) {
                    continue;
                }
                for (std::uint32_t kw_i = 0; kw_i < kw; ++kw_i) {
                    const long long ow = (static_cast<long long>(iw) * stride_w) - pad_left + kw_i;
                    if (ow < 0 || ow >= static_cast<long long>(out_w)) {
                        continue;
                    }
                    for (std::uint32_t oc = 0; oc < out_c; ++oc) {
                        std::int32_t sum = 0;
                        for (std::uint32_t ic = 0; ic < in_c; ++ic) {
                            sum +=
                                static_cast<std::int32_t>(
                                    input[((static_cast<std::size_t>(ih) * in_w) + iw) * in_c + ic]) *
                                static_cast<std::int32_t>(
                                    filter[((((static_cast<std::size_t>(oc) * kh) + kh_i) * kw) + kw_i) * in_c + ic]);
                        }
                        accum[((static_cast<std::size_t>(oh) * out_w) + ow) * out_c + oc] += sum;
                    }
                }
            }
        }
    }
    std::vector<std::int8_t> out(accum.size(), 0);
    for (std::size_t i = 0; i < accum.size(); ++i) {
        std::int32_t value = accum[i];
        if (value > 127) {
            value = 127;
        }
        if (value < -128) {
            value = -128;
        }
        out[i] = static_cast<std::int8_t>(value);
    }
    return out;
}

} // namespace

TEST(ConvTranspose, RunsTheInt8PathWithTheSameGeometry) {
    infr_conv_transpose_params params{};
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 2U;
    params.stride_w = 2U;
    params.in_channels = 2U;
    params.out_channels = 2U;
    params.pad_top = 1U;
    params.pad_bottom = 1U;
    params.pad_left = 1U;
    params.pad_right = 1U;

    const std::uint32_t in_dims[4] = {1U, 2U, 2U, 2U};
    const std::uint32_t filter_dims[4] = {2U, 3U, 3U, 2U};
    const std::uint32_t out_dims[4] = {1U, 3U, 3U, 2U};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));

    std::vector<std::int8_t> input{1, -2, 3, 4, -5, 6, 7, -8};
    std::vector<std::int8_t> filter{1,  0,  -1, 2, 0, 1,  1, -1, 2, 0,  -2, 1,  1, 1, -1, -1, 2, 2,
                                    -2, -2, 0,  1, 0, -1, 1, 2,  3, -1, -2, -3, 1, 0, -1, 1,  0, -1};
    std::vector<std::int32_t> bias{7, -9};

    infr_tensor in_tensor{};
    infr_tensor filter_tensor{};
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_tensor, input.data(), INFR_DTYPE_I8, &in_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&filter_tensor, filter.data(), INFR_DTYPE_I8, &filter_shape));
    std::vector<std::int8_t> out(static_cast<std::size_t>(3 * 3 * 2), 0);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out.data(), INFR_DTYPE_I8, &out_shape));
    /* Scale one everywhere: the requantisation becomes a copy with a clamp, so the reference below
     * does not have to re-derive a rounding rule to be comparable.
     *
     * 处处 scale 为 1：再量化变成带截断的复制，于是下面的参考不必再推导一遍舍入规则才可比。 */
    in_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    in_tensor.quant.scale = 1.0F;
    filter_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    filter_tensor.quant.scale = 1.0F;
    out_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    out_tensor.quant.scale = 1.0F;

    alignas(8) std::uint8_t workspace_bytes[512] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv_transpose_i8(&in_tensor, &filter_tensor, bias.data(), &params, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const auto reference =
        scatter_reference_i8(input, filter, bias.data(), 2U, 2U, 2U, 3U, 3U, 2U, 2U, 2U, 1U, 1U, 3U, 3U);
    ASSERT_EQ(reference.size(), out.size());
    for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_EQ(static_cast<int>(reference[i]), static_cast<int>(out[i])) << "element " << i;
    }

    /* An asymmetric input is refused *by contract*, not approximated: the gathered window uses zeros
     * where no pixel lands, so a non-zero zero point would need a per-pixel weight-sum correction
     * that nothing in the output would reveal if it were wrong.
     *
     * 非对称输入按**契约**拒绝，而不是近似：gather 出来的窗口在没有像素落进来的位置是零，所以非零零点
     * 需要一个逐像素的权重和校正——而它做错了，输出里没有任何东西会显出来。 */
    infr_tensor asymmetric{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&asymmetric, input.data(), INFR_DTYPE_I8, &in_shape));
    asymmetric.quant.kind = INFR_QUANT_PER_TENSOR;
    asymmetric.quant.scale = 1.0F;
    asymmetric.quant.zero_point = -3;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_conv_transpose_i8(&asymmetric, &filter_tensor, bias.data(), &params, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    /* And a float tensor as the destination is a dtype the int8 entry point does not serve. The
     * first version of this assertion handed it the *input* tensor, which is int8 and therefore
     * passed the dtype gate -- so the operator answered INVALID_ARGUMENT about the shape instead,
     * and the test failed for a reason that had nothing to do with what it meant to check.
     *
     * 而把一个浮点张量当目标，是 int8 入口不服务的 dtype。这条断言的第一版递进去的是**输入**张量，
     * 它本来就是 int8、于是通过了 dtype 检查——所以算子改为对形状回答 INVALID_ARGUMENT，测试为了一个
     * 与它想检查的东西无关的理由红了。 */
    std::vector<float> float_out(static_cast<std::size_t>(3 * 3 * 2), 0.0F);
    infr_tensor float_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&float_tensor, float_out.data(), INFR_DTYPE_F32, &out_shape));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_conv_transpose_i8(&in_tensor, &filter_tensor, bias.data(), &params, &float_tensor, &workspace));
}

TEST(ConvTranspose, RunsThePerChannelInt8PathAndWithoutABias) {
    infr_conv_transpose_params params{};
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 2U;
    params.stride_w = 2U;
    params.in_channels = 2U;
    params.out_channels = 2U;
    params.pad_top = 1U;
    params.pad_bottom = 1U;
    params.pad_left = 1U;
    params.pad_right = 1U;

    const std::uint32_t in_dims[4] = {1U, 2U, 2U, 2U};
    const std::uint32_t filter_dims[4] = {2U, 3U, 3U, 2U};
    const std::uint32_t out_dims[4] = {1U, 3U, 3U, 2U};
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));

    std::vector<std::int8_t> input{1, -2, 3, 4, -5, 6, 7, -8};
    std::vector<std::int8_t> filter{1,  0,  -1, 2, 0, 1,  1, -1, 2, 0,  -2, 1,  1, 1, -1, -1, 2, 2,
                                    -2, -2, 0,  1, 0, -1, 1, 2,  3, -1, -2, -3, 1, 0, -1, 1,  0, -1};
    std::vector<std::int32_t> no_bias{0, 0};
    /* One scale per output channel, both one: the per-channel path is exercised with the same
     * numbers as the per-tensor one, so this case is about *which branch runs*, not about rounding.
     *
     * 每个输出通道一个 scale、都取 1：逐通道分支用与逐张量分支相同的一组数字被跑到，所以这个用例关心的
     * 是**哪条分支在跑**，而不是舍入。 */
    std::vector<float> channel_scales{1.0F, 1.0F};

    infr_tensor in_tensor{};
    infr_tensor filter_tensor{};
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_tensor, input.data(), INFR_DTYPE_I8, &in_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&filter_tensor, filter.data(), INFR_DTYPE_I8, &filter_shape));
    std::vector<std::int8_t> out(static_cast<std::size_t>(3 * 3 * 2), 0);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out.data(), INFR_DTYPE_I8, &out_shape));
    in_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    in_tensor.quant.scale = 1.0F;
    filter_tensor.quant.kind = INFR_QUANT_PER_CHANNEL;
    filter_tensor.quant.channel_scales = channel_scales.data();
    filter_tensor.quant.scale = 1.0F;
    out_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    out_tensor.quant.scale = 1.0F;

    alignas(8) std::uint8_t workspace_bytes[512] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    /* A NULL bias is a legal operand, and the per-channel branch has to honour it the same way.
     *
     * NULL 偏置是合法操作数，逐通道分支也必须同样尊重它。 */
    ASSERT_EQ(INFR_OK, infr_conv_transpose_i8(&in_tensor, &filter_tensor, nullptr, &params, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const auto reference =
        scatter_reference_i8(input, filter, no_bias.data(), 2U, 2U, 2U, 3U, 3U, 2U, 2U, 2U, 1U, 1U, 3U, 3U);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_EQ(static_cast<int>(reference[i]), static_cast<int>(out[i])) << "element " << i;
    }
}
