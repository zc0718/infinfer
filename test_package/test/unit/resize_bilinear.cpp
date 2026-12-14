// Conan::ImportStart
#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file resize_bilinear.cpp
 *
 * @brief [en] Linear resize with ONNX's `half_pixel` coordinates: the source position of output `x`
 * is `(x + 0.5) * in / out - 0.5`, clamped to the tensor, and the value is the weighted sum of the
 * four neighbours around it.
 *
 * The rule is pinned rather than configurable on purpose. `nearest` is `asymmetric` + `floor`
 * (`src = (dst * in) / out`, integer); `linear` is `half_pixel`. Accepting either mode under the
 * other rule is how a graph looks right and computes other numbers, which is the mistake the
 * `HardSigmoid` translation already made once.
 *
 * The reference below is written from the definition, in `double`, independently of the arm it
 * judges -- so a shared rounding mistake in both would still show up as a difference, and the
 * control case (an axis whose extent does not change) pins down that identity is exact.
 *
 * @brief [zh] 带 ONNX `half_pixel` 坐标的线性缩放：输出 `x` 的源位置是
 * `(x + 0.5) * in / out - 0.5`（夹到张量内），值是它周围四个邻居的加权和。
 *
 * 规则是钉死的、不做成可配置的。`nearest` 是 `asymmetric` + `floor`（整数 `src = (dst * in) /
 * out`），`linear` 是 `half_pixel`。把任一模式放到另一条规则下接受，正是“图看着对、算出来是别的
 * 数”的来源——`HardSigmoid` 的翻译已经犯过一次。
 *
 * 下面的参照是按定义、用 `double` 独立写的，不与它判的那条臂共用代码——于是两边共有的舍入错误仍会
 * 表现为差值；而“长度不变的那条轴”这个对照例则把恒等性钉死。
 */

namespace {

struct Ref {
    std::uint32_t lo;
    std::uint32_t hi;
    double frac;
};

Ref taps(std::uint32_t out_index, std::uint32_t in_extent, std::uint32_t out_extent) {
    const double scale = static_cast<double>(out_extent) / static_cast<double>(in_extent);
    double position = ((static_cast<double>(out_index) + 0.5) / scale) - 0.5;
    position = position < 0.0 ? 0.0 : position;
    const double last = static_cast<double>(in_extent) - 1.0;
    position = position > last ? last : position;
    Ref tap{};
    tap.lo = static_cast<std::uint32_t>(position);
    tap.hi = tap.lo + 1U < in_extent ? tap.lo + 1U : in_extent - 1U;
    tap.frac = position - static_cast<double>(tap.lo);
    return tap;
}

/*!
 * @brief [en] The same resize, written from the definition: for every output element, the four
 *        neighbours and their weights.
 * @brief [zh] 同一个缩放，按定义写：每个输出元素取四个邻居与它们的权重。
 */
std::vector<float> reference(const std::vector<float>& in, std::uint32_t height, std::uint32_t width,
                             std::uint32_t channels, std::uint32_t out_height,
                             std::uint32_t out_width) {
    std::vector<float> out(static_cast<std::size_t>(out_height) * out_width * channels, 0.0F);
    for (std::uint32_t y = 0; y < out_height; ++y) {
        const Ref ty = taps(y, height, out_height);
        for (std::uint32_t x = 0; x < out_width; ++x) {
            const Ref tx = taps(x, width, out_width);
            for (std::uint32_t c = 0; c < channels; ++c) {
                const auto at = [&](std::uint32_t row, std::uint32_t column) {
                    return static_cast<double>(
                        in[((static_cast<std::size_t>(row) * width) + column) * channels + c]);
                };
                const double value = ((1.0 - ty.frac) * (1.0 - tx.frac) * at(ty.lo, tx.lo)) +
                                     ((1.0 - ty.frac) * tx.frac * at(ty.lo, tx.hi)) +
                                     (ty.frac * (1.0 - tx.frac) * at(ty.hi, tx.lo)) +
                                     (ty.frac * tx.frac * at(ty.hi, tx.hi));
                out[((static_cast<std::size_t>(y) * out_width) + x) * channels + c] =
                    static_cast<float>(value);
            }
        }
    }
    return out;
}

struct Image {
    std::vector<float> data;
    infr_shape shape{};
    infr_tensor tensor{};

    Image(std::uint32_t height, std::uint32_t width, std::uint32_t channels)
        : data(static_cast<std::size_t>(height) * width * channels, 0.0F) {
        shape.rank = 4;
        shape.dims[0] = 1;
        shape.dims[1] = height;
        shape.dims[2] = width;
        shape.dims[3] = channels;
        shape.elem_count = static_cast<std::uint32_t>(data.size());
    }

    bool init(infr_dtype dtype = INFR_DTYPE_F32) {
        return infr_tensor_init(&tensor, data.data(), dtype, &shape) == INFR_OK;
    }
};

infr_resize_params params_for(const Image& output, infr_resize_mode mode) {
    infr_resize_params params{};
    params.rank = 4;
    for (std::uint32_t axis = 0; axis < 4; ++axis) {
        params.out_dims[axis] = static_cast<std::int64_t>(output.shape.dims[axis]);
    }
    params.mode = mode;
    return params;
}

} // namespace

TEST(ResizeBilinear, MatchesTheDefinitionOnBothAxes) {
    constexpr std::uint32_t kHeight = 4;
    constexpr std::uint32_t kWidth = 4;
    constexpr std::uint32_t kChannels = 3;
    constexpr std::uint32_t kOutHeight = 7;
    constexpr std::uint32_t kOutWidth = 5;

    Image input(kHeight, kWidth, kChannels);
    for (std::uint32_t i = 0; i < input.data.size(); ++i) {
        input.data[i] = (static_cast<float>(i % 7U) * 0.5F) - 1.25F;
    }
    Image output(kOutHeight, kOutWidth, kChannels);
    ASSERT_TRUE(input.init());
    ASSERT_TRUE(output.init());

    const infr_resize_params params = params_for(output, INFR_RESIZE_BILINEAR);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input.tensor, &params, &output.tensor));

    const std::vector<float> want = reference(input.data, kHeight, kWidth, kChannels, kOutHeight, kOutWidth);
    float worst = 0.0F;
    for (std::size_t i = 0; i < want.size(); ++i) {
        worst = std::fmax(worst, std::fabs(want[i] - output.data[i]));
    }
    EXPECT_LE(worst, 1e-6F) << "largest difference " << worst;
}

TEST(ResizeBilinear, AnAxisThatDoesNotChangeIsAnIdentityOnThatAxis) {
    /* The control: a 4-wide axis resized to 4 is `frac == 0` everywhere, so the two middle weights
     * vanish and the value is exactly the input. If the tap rule were off by half a pixel, this is
     * the case that would show it as a blend of neighbours instead of a copy.
     *
     * 对照例：4 宽的轴缩放到 4 时处处 `frac == 0`，中间两个权重为零，值就是输入本身。若抽头规则
     * 差半个像素，正是这个用例会把它暴露成“邻居的混合”，而不是拷贝。 */
    Image input(3, 4, 2);
    for (std::uint32_t i = 0; i < input.data.size(); ++i) {
        input.data[i] = static_cast<float>(i);
    }
    Image output(6, 4, 2);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&input.tensor, input.data.data(), INFR_DTYPE_F32, &input.shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&output.tensor, output.data.data(), INFR_DTYPE_F32, &output.shape));

    const infr_resize_params params = params_for(output, INFR_RESIZE_BILINEAR);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input.tensor, &params, &output.tensor));

    const std::vector<float> want = reference(input.data, 3, 4, 2, 6, 4);
    for (std::size_t i = 0; i < want.size(); ++i) {
        EXPECT_FLOAT_EQ(want[i], output.data[i]) << "element " << i;
    }
}

TEST(ResizeBilinear, InterpolatingTheChannelAxisIsRefusedRatherThanApproximated) {
    /* A resize that quietly blended the channel axis would change a model's numbers in a way no
     * shape check later in the graph would catch. Batch and channel extents therefore have to be
     * unchanged, and an int8 tensor has no interpolation rule here at all.
     *
     * 一个悄悄在通道轴上混合的缩放，会用图后面任何形状检查都抓不到的方式改变模型数字。所以批次与
     * 通道长度必须不变；而 int8 张量在这里根本没有插值规则。 */
    Image input(4, 4, 3);
    Image wider(4, 4, 6);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&input.tensor, input.data.data(), INFR_DTYPE_F32, &input.shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&wider.tensor, wider.data.data(), INFR_DTYPE_F32, &wider.shape));
    const infr_resize_params channels = params_for(wider, INFR_RESIZE_BILINEAR);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_resize_f32(&input.tensor, &channels, &wider.tensor));

    Image quantised(4, 4, 3);
    Image quantised_out(8, 8, 3);
    ASSERT_EQ(INFR_OK, infr_tensor_init(&quantised.tensor, quantised.data.data(), INFR_DTYPE_I8, &quantised.shape));
    ASSERT_EQ(INFR_OK,
              infr_tensor_init(&quantised_out.tensor, quantised_out.data.data(), INFR_DTYPE_I8, &quantised_out.shape));
    const infr_resize_params int8 = params_for(quantised_out, INFR_RESIZE_BILINEAR);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_resize_f32(&quantised.tensor, &int8, &quantised_out.tensor));
}
