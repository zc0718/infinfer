// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
#include <infinfer/runtime/backend.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @brief [en] `infr_conv2d_f32`: the L2 composition judged against the mathematical definition.
 * @brief [zh] `infr_conv2d_f32`：按数学定义判定的 L2 组合。
 * @since 0.1.0
 */

namespace {

/* The reference below is written straight from the definition of a 2-D convolution
 * (sum over kernel position and input channel, zero outside the padding), in double
 * precision, and it is handed the output extents as literals. It deliberately does
 * NOT call `infr_conv2d_output_shape`, so a wrong extent formula shows up as a failed
 * EXPECT on the shape instead of being reproduced by the reference.
 *
 * 下面的参考实现直接照二维卷积的定义写（对核位置与输入通道求和，填充区取零），用
 * double 精度，且输出尺寸由字面量传入。它**不**调用 `infr_conv2d_output_shape`，
 * 所以尺寸公式写错会表现为 shape 断言失败，而不是被参考实现一起复现。 */
std::vector<double> reference_conv(const std::vector<float>& in, uint32_t in_h, uint32_t in_w, uint32_t in_c,
                                   const std::vector<float>& weights, uint32_t out_h, uint32_t out_w, uint32_t out_c,
                                   uint32_t kh, uint32_t kw, uint32_t stride_h, uint32_t stride_w, uint32_t pad_h,
                                   uint32_t pad_w, uint32_t groups, const std::vector<float>* bias) {
    const uint32_t in_per_group = in_c / groups;
    const uint32_t out_per_group = out_c / groups;
    std::vector<double> out(static_cast<size_t>(out_h) * out_w * out_c, 0.0);

    for (uint32_t oy = 0; oy < out_h; ++oy) {
        for (uint32_t ox = 0; ox < out_w; ++ox) {
            for (uint32_t oc = 0; oc < out_c; ++oc) {
                const uint32_t group = oc / out_per_group;
                double acc = 0.0;
                for (uint32_t ky = 0; ky < kh; ++ky) {
                    for (uint32_t kx = 0; kx < kw; ++kx) {
                        for (uint32_t ci = 0; ci < in_per_group; ++ci) {
                            const int64_t iy = static_cast<int64_t>(oy) * stride_h + ky - pad_h;
                            const int64_t ix = static_cast<int64_t>(ox) * stride_w + kx - pad_w;
                            if (iy < 0 || ix < 0 || iy >= static_cast<int64_t>(in_h) ||
                                ix >= static_cast<int64_t>(in_w)) {
                                continue;
                            }
                            const size_t in_index = ((static_cast<size_t>(iy) * in_w + static_cast<size_t>(ix)) * in_c +
                                                     (static_cast<size_t>(group) * in_per_group) + ci);
                            const size_t w_index = ((static_cast<size_t>(oc) * kh + ky) * kw + kx) * in_per_group + ci;
                            acc += static_cast<double>(in[in_index]) * static_cast<double>(weights[w_index]);
                        }
                    }
                }
                if (bias != nullptr) {
                    acc += static_cast<double>((*bias)[oc]);
                }
                out[(static_cast<size_t>(oy) * out_w + ox) * out_c + oc] = acc;
            }
        }
    }
    return out;
}

std::vector<float> ramp(size_t count, float step, float origin) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = origin + (step * static_cast<float>(i));
    }
    return values;
}

struct conv_fixture {
    infr_tensor input{};
    infr_tensor filter{};
    infr_tensor output{};
    infr_conv2d_params params{};
};

/* Build the tensors for one case and return the shapes it used, so the assertions
 * can talk about literals instead of indices. */
void bind(conv_fixture* fixture, std::vector<float>* input_data, std::vector<float>* filter_data,
          std::vector<float>* output_data, const uint32_t in_dims[4], const uint32_t filter_dims[4],
          const uint32_t out_dims[4]) {
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&fixture->input, input_data->data(), INFR_DTYPE_F32, &in_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&fixture->filter, filter_data->data(), INFR_DTYPE_F32, &filter_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&fixture->output, output_data->data(), INFR_DTYPE_F32, &out_shape));
}

constexpr size_t kWorkspaceBytes = 4096U;

} // namespace

TEST(GraphConv2d, OutputShapeMatchesHandComputedExtents) {
    const uint32_t in_dims[4] = {1U, 5U, 5U, 3U};
    infr_shape in_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));

    infr_conv2d_params params{};
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = 1U;
    params.pad_w = 1U;
    params.in_channels = 3U;
    params.out_channels = 4U;
    params.groups = 1U;

    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_conv2d_output_shape(&params, &in_shape, &out_shape));
    EXPECT_EQ(4U, out_shape.rank);
    EXPECT_EQ(1U, out_shape.dims[0]);
    EXPECT_EQ(5U, out_shape.dims[1]); /* (5 + 2 - 3)/1 + 1 */
    EXPECT_EQ(5U, out_shape.dims[2]);
    EXPECT_EQ(4U, out_shape.dims[3]);

    params.pad_h = 0U;
    params.pad_w = 0U;
    params.stride_h = 2U;
    params.stride_w = 2U;
    ASSERT_EQ(INFR_OK, infr_conv2d_output_shape(&params, &in_shape, &out_shape));
    EXPECT_EQ(2U, out_shape.dims[1]); /* (5 - 3)/2 + 1 */

    params.kernel_h = 7U; /* larger than the padded input */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_conv2d_output_shape(&params, &in_shape, &out_shape));
    params.kernel_h = 3U;
    params.stride_h = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_conv2d_output_shape(&params, &in_shape, &out_shape));
}

TEST(GraphConv2d, DenseMatchesDoubleReference) {
    const uint32_t in_dims[4] = {1U, 4U, 4U, 1U};
    const uint32_t filter_dims[4] = {2U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, 2U, 2U, 2U}; /* (4-3)/1+1 = 2 */

    auto input_data = ramp(16U, 0.25F, -1.5F);
    auto filter_data = ramp(18U, 0.125F, -0.5F);
    std::vector<float> output_data(8U, 0.0F);

    conv_fixture fixture{};
    bind(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.params = infr_conv2d_params{3U, 3U, 1U, 1U, 0U, 0U, 1U, 2U, 1U};

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    ASSERT_EQ(INFR_OK,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));

    const auto want =
        reference_conv(input_data, 4U, 4U, 1U, filter_data, 2U, 2U, 2U, 3U, 3U, 1U, 1U, 0U, 0U, 1U, nullptr);
    const std::vector<float> want_f(want.begin(), want.end());
    infr_test::expect_float_buffers_near(want_f.data(), output_data.data(), want_f.size(), "conv2d dense");

    /* The scratch is given back: a graph that runs N convolutions must not need N
     * times the workspace. */
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

TEST(GraphConv2d, SamePaddingKeepsSpatialExtent) {
    const uint32_t in_dims[4] = {1U, 3U, 3U, 2U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 2U};
    const uint32_t out_dims[4] = {1U, 3U, 3U, 1U};

    auto input_data = ramp(18U, 0.5F, -4.0F);
    auto filter_data = ramp(18U, -0.25F, 1.0F);
    std::vector<float> output_data(9U, 0.0F);

    conv_fixture fixture{};
    bind(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.params = infr_conv2d_params{3U, 3U, 1U, 1U, 1U, 1U, 2U, 1U, 1U};

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));

    const auto want =
        reference_conv(input_data, 3U, 3U, 2U, filter_data, 3U, 3U, 1U, 3U, 3U, 1U, 1U, 1U, 1U, 1U, nullptr);
    const std::vector<float> want_f(want.begin(), want.end());
    infr_test::expect_float_buffers_near(want_f.data(), output_data.data(), want_f.size(), "conv2d same-pad");
}

TEST(GraphConv2d, InteriorAndFramePixelsReadTheSameWindow) {
    /* A 3x3 pad-1 convolution splits its output in two: the frame pixels need the per-tap bounds
     * test, the interior pixels skip it. Those are two different gather loops in the operator, so
     * this case names **one pixel of each** and asks for exact equality. The ramp and the filter
     * are dyadic, so every sum here is exactly representable in fp32 and a wrong window cannot
     * hide behind a tolerance -- which is the whole point: the two paths must agree bit for bit,
     * not approximately.
     *
     * 一个 3×3、pad 1 的卷积把输出分成两半：边框像素要做逐抽头的越界判断，内部像素完全跳过。
     * 那在本算子里是两条不同的 gather 循环，所以这个用例**各点名一个像素**并要求精确相等。斜坡
     * 与滤波器都是二进分数，这里每个和都能在 fp32 里精确表示，于是错窗口藏不进容差里——这正是
     * 要说的事：两条路径必须逐位一致，而不是大致一致。 */
    const uint32_t in_dims[4] = {1U, 5U, 5U, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, 5U, 5U, 1U}; /* pad 1 keeps the extent */

    auto input_data = ramp(25U, 0.25F, -1.5F);
    auto filter_data = ramp(9U, 0.125F, -0.5F);
    std::vector<float> output_data(25U, 0.0F);

    conv_fixture fixture{};
    bind(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.params = infr_conv2d_params{3U, 3U, 1U, 1U, 1U, 1U, 1U, 1U, 1U};

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));

    const auto want =
        reference_conv(input_data, 5U, 5U, 1U, filter_data, 5U, 5U, 1U, 3U, 3U, 1U, 1U, 1U, 1U, 1U, nullptr);
    const std::vector<float> want_f(want.begin(), want.end());
    infr_test::expect_float_buffers_near(want_f.data(), output_data.data(), want_f.size(), "conv2d 5x5 same-pad");

    const std::size_t frame = 0U;              /* oy = 0, ox = 0: the checked gather */
    const std::size_t inside = (2U * 5U) + 2U; /* oy = 2, ox = 2: the unchecked gather */
    EXPECT_EQ(want_f[frame], output_data[frame]) << "frame pixel, checked gather";
    EXPECT_EQ(want_f[inside], output_data[inside]) << "interior pixel, unchecked gather";
}

TEST(GraphConv2d, StridedMatchesDoubleReference) {
    const uint32_t in_dims[4] = {1U, 5U, 5U, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, 2U, 2U, 1U}; /* (5-3)/2+1 = 2 */

    auto input_data = ramp(25U, 0.1F, -1.0F);
    auto filter_data = ramp(9U, 0.2F, -0.5F);
    std::vector<float> output_data(4U, 0.0F);

    conv_fixture fixture{};
    bind(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.params = infr_conv2d_params{3U, 3U, 2U, 2U, 0U, 0U, 1U, 1U, 1U};

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));

    const auto want =
        reference_conv(input_data, 5U, 5U, 1U, filter_data, 2U, 2U, 1U, 3U, 3U, 2U, 2U, 0U, 0U, 1U, nullptr);
    const std::vector<float> want_f(want.begin(), want.end());
    infr_test::expect_float_buffers_near(want_f.data(), output_data.data(), want_f.size(), "conv2d stride 2");
}

TEST(GraphConv2d, DepthwiseUsesOneFilterRowPerChannel) {
    const uint32_t in_dims[4] = {1U, 4U, 4U, 3U};
    const uint32_t filter_dims[4] = {3U, 3U, 3U, 1U}; /* groups == in_channels */
    const uint32_t out_dims[4] = {1U, 4U, 4U, 3U};    /* pad 1 keeps the extent */

    auto input_data = ramp(48U, 0.05F, -0.7F);
    auto filter_data = ramp(27U, 0.1F, -0.9F);
    std::vector<float> output_data(48U, 0.0F);

    conv_fixture fixture{};
    bind(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.params = infr_conv2d_params{3U, 3U, 1U, 1U, 1U, 1U, 3U, 3U, 3U};

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));

    const auto want =
        reference_conv(input_data, 4U, 4U, 3U, filter_data, 4U, 4U, 3U, 3U, 3U, 1U, 1U, 1U, 1U, 3U, nullptr);
    const std::vector<float> want_f(want.begin(), want.end());
    infr_test::expect_float_buffers_near(want_f.data(), output_data.data(), want_f.size(), "conv2d depthwise");
}

TEST(GraphConv2d, BiasIsAddedPerOutputChannel) {
    const uint32_t in_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t filter_dims[4] = {2U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, 1U, 1U, 2U};

    auto input_data = ramp(9U, 0.3F, 0.5F);
    auto filter_data = ramp(18U, -0.1F, 0.25F);
    const std::vector<float> bias = {0.75F, -1.25F};

    conv_fixture with_bias{};
    std::vector<float> out_with_bias(2U, 0.0F);
    bind(&with_bias, &input_data, &filter_data, &out_with_bias, in_dims, filter_dims, out_dims);
    with_bias.params = infr_conv2d_params{3U, 3U, 1U, 1U, 0U, 0U, 1U, 2U, 1U};

    conv_fixture without_bias{};
    std::vector<float> out_plain(2U, 0.0F);
    bind(&without_bias, &input_data, &filter_data, &out_plain, in_dims, filter_dims, out_dims);
    without_bias.params = with_bias.params;

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&with_bias.input, &with_bias.filter, bias.data(), &with_bias.params,
                                       &with_bias.output, &workspace));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&without_bias.input, &without_bias.filter, nullptr, &without_bias.params,
                                       &without_bias.output, &workspace));

    for (size_t oc = 0; oc < bias.size(); ++oc) {
        EXPECT_NEAR(out_plain[oc] + bias[oc], out_with_bias[oc], 1e-6F) << "channel " << oc;
    }

    const auto want =
        reference_conv(input_data, 3U, 3U, 1U, filter_data, 1U, 1U, 2U, 3U, 3U, 1U, 1U, 0U, 0U, 1U, &bias);
    const std::vector<float> want_f(want.begin(), want.end());
    infr_test::expect_float_buffers_near(want_f.data(), out_with_bias.data(), want_f.size(), "conv2d bias");
}

TEST(GraphConv2d, SmallWorkspaceIsReportedAndLeavesTheCursorAlone) {
    const uint32_t in_dims[4] = {1U, 8U, 8U, 4U};
    const uint32_t filter_dims[4] = {2U, 3U, 3U, 4U};
    const uint32_t out_dims[4] = {1U, 6U, 6U, 2U};

    auto input_data = ramp(256U, 0.01F, 0.0F);
    auto filter_data = ramp(72U, 0.01F, 0.0F);
    std::vector<float> output_data(72U, 0.0F);

    conv_fixture fixture{};
    bind(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.params = infr_conv2d_params{3U, 3U, 1U, 1U, 0U, 0U, 4U, 2U, 1U};

    /* 3*3*4 + 2 = 38 floats are needed; 16 bytes cannot hold them. A build with a float convolution
     * backend needs no caller workspace at all, so "too small" stops being an error there -- and the
     * cursor still must not move on either path.
     *
     * 需要 3*3*4 + 2 = 38 个 float；16 字节装不下。带 float 卷积后端的构建根本不需要调用方的工作区，
     * 于是那里"太小"不再是错误——但两条路径都不得移动游标。 */
    alignas(8) uint8_t workspace_bytes[16] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    const infr_status status =
        infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace);
    if (infr_backend_conv2d_f32_present() == 0) {
        EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, status);
    } else {
        EXPECT_EQ(INFR_OK, status) << "the vendor path owns its own buffers";
    }
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

TEST(GraphConv2d, RejectsArgumentsOutsideTheStatedSubset) {
    const uint32_t in_dims[4] = {1U, 4U, 4U, 4U};
    const uint32_t filter_dims[4] = {4U, 3U, 3U, 2U};
    const uint32_t out_dims[4] = {1U, 2U, 2U, 4U};

    auto input_data = ramp(64U, 0.01F, 0.0F);
    auto filter_data = ramp(72U, 0.01F, 0.0F);
    std::vector<float> output_data(16U, 0.0F);

    conv_fixture fixture{};
    bind(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.params = infr_conv2d_params{3U, 3U, 1U, 1U, 0U, 0U, 4U, 4U, 2U};

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    /* General grouped convolution is expressible but not promised. */
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));

    /* NULL anywhere is an argument error, not a crash. */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_conv2d_f32(nullptr, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, nullptr, &fixture.output, &workspace));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, nullptr));

    /* A quantized tensor is outside the subset this operator declares. */
    infr_tensor quantized = fixture.input;
    quantized.quant.kind = INFR_QUANT_PER_TENSOR;
    quantized.quant.scale = 0.5F;
    fixture.params.groups = 1U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_conv2d_f32(&quantized, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));
}

TEST(GraphConv2d, PretiledFilterIsRefusedWithoutPackedConsumer) {
#if defined(__aarch64__) || (defined(__ARM_NEON) && !defined(__aarch64__))
    GTEST_SKIP() << "ARM NEON builds have a packed consumer for compatible shapes";
#else
    const uint32_t in_dims[4] = {1U, 2U, 4U, 1U};
    const uint32_t filter_dims[4] = {8U, 1U, 4U, 1U};
    const uint32_t out_dims[4] = {1U, 2U, 1U, 8U};

    auto input_data = ramp(8U, 0.25F, -1.0F);
    auto filter_data = ramp(32U, 0.125F, -0.5F);
    std::vector<float> output_data(16U, 0.0F);

    conv_fixture fixture{};
    bind(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.params = infr_conv2d_params{1U, 4U, 1U, 1U, 0U, 0U, 1U, 8U, 1U};

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));
    const auto want =
        reference_conv(input_data, 2U, 4U, 1U, filter_data, 2U, 1U, 8U, 1U, 4U, 1U, 1U, 0U, 0U, 1U, nullptr);
    const std::vector<float> want_f(want.begin(), want.end());
    infr_test::expect_float_buffers_near(want_f.data(), output_data.data(), want_f.size(), "conv2d row-major");

    /* Same tensors with the tile4 layout: without a packed consumer the operator must refuse
     * rather than read tiles as rows. The output buffer and workspace stay untouched.
     *
     * 同一组张量改标 tile4：没有打包消费体时必须拒绝，而不是把小块当行读。输出缓冲与工作区
     * 保持不变。 */
    fixture.filter.quant.weight_layout = INFR_WEIGHT_K_MAJOR_TILE4;
    std::vector<float> refused_output(16U, -9.0F);
    fixture.output.data = refused_output.data();
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_conv2d_f32(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
    for (float value : refused_output) {
        EXPECT_FLOAT_EQ(-9.0F, value);
    }
#endif
}
