// Conan::ImportEnd
//
// `infr_conv2d_i8`: the quantised L2 composition judged the same way `infr_conv2d_f32` is -- against
// the definition, written out independently -- but the definition now has three parts that a float
// version does not have, and each one gets a case that fails if it is wrong:
//
//   1. the multiplier is `(input.scale * weight.scale[oc]) / output.scale`, resolved per channel
//   2. the int32 bias is added to the accumulator *before* the single rounding step
//   3. the output zero point is an offset applied after that rounding
//
// The reference accumulates in int64 and applies the written rounding rule in double, so it shares
// no code with the operator or with the kernels it calls.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr size_t kWorkspaceBytes = 4096U;

struct i8_fixture {
    infr_tensor input{};
    infr_tensor filter{};
    infr_tensor output{};
    infr_conv2d_params params{};
};

void bind_i8(i8_fixture* fixture, std::vector<std::int8_t>* input_data, std::vector<std::int8_t>* filter_data,
             std::vector<std::int8_t>* output_data, const uint32_t in_dims[4], const uint32_t filter_dims[4],
             const uint32_t out_dims[4]) {
    infr_shape in_shape{};
    infr_shape filter_shape{};
    infr_shape out_shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&filter_shape, 4U, filter_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&fixture->input, input_data->data(), INFR_DTYPE_I8, &in_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&fixture->filter, filter_data->data(), INFR_DTYPE_I8, &filter_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&fixture->output, output_data->data(), INFR_DTYPE_I8, &out_shape));
}

// The written rule, transcribed twice on purpose: once as the fixed-point pair the reference
// int8 kernels execute, once as the same ratio kept in `double`.
//
// Two transcriptions rather than one, because the two encodings are **not** equal: the float path
// re-rounds a product the fixed-point path already rounded, so they differ by one LSB wherever a
// product lands on a boundary. Naming both makes the difference a measured fact
// (`ExactAndPortableEncodingsDifferByAtMostOneLsb` below) instead of a surprise the next time a
// fixture is re-derived by hand.
struct ReferencePair {
    std::int32_t multiplier;
    std::int32_t shift;
};

// The reference `QuantizeMultiplier`: `frexp`, round half away from zero into Q0.31, halve on
// overflow, clamp at both ends. Written from the definition, never from the library.
ReferencePair reference_pair(double ratio) {
    ReferencePair pair{0, 0};
    if (!(ratio > 0.0)) {
        return pair;
    }
    int exponent = 0;
    const double mantissa = std::frexp(ratio, &exponent);
    const auto scaled = static_cast<std::int64_t>((mantissa * 2147483648.0) + 0.5);
    std::int64_t multiplier = scaled;
    if (multiplier == 2147483648LL) {
        multiplier /= 2;
        exponent += 1;
    }
    if (exponent < -31) {
        return pair;
    }
    if (exponent > 30) {
        pair.multiplier = std::numeric_limits<std::int32_t>::max();
        pair.shift = 30;
        return pair;
    }
    pair.multiplier = static_cast<std::int32_t>(multiplier);
    pair.shift = exponent;
    return pair;
}

// `RoundingDivideByPOT` plus `SaturatingRoundingDoublingHighMul`: the two primitives, with the
// rounding expressed as an integer comparison so a boundary value is decided by arithmetic rather
// than by a float's tie-breaking.
std::int32_t reference_multiply_by_q31(std::int64_t acc, ReferencePair pair) {
    const std::int64_t left_shifted = (pair.shift > 0) ? acc * (static_cast<std::int64_t>(1) << pair.shift) : acc;
    const std::int64_t product = left_shifted * static_cast<std::int64_t>(pair.multiplier);
    const std::int64_t nudge =
        product >= 0 ? (static_cast<std::int64_t>(1) << 30) : (1 - (static_cast<std::int64_t>(1) << 30));
    std::int64_t high = (product + nudge) / (static_cast<std::int64_t>(1) << 31);
    const int shift = pair.shift > 0 ? 0 : -pair.shift;
    if (shift > 0) {
        const std::int64_t mask = (static_cast<std::int64_t>(1) << shift) - 1;
        const std::int64_t remainder = high & mask;
        const std::int64_t threshold = (mask >> 1) + (high < 0 ? 1 : 0);
        high = (high >> shift) + (remainder > threshold ? 1 : 0);
    }
    return static_cast<std::int32_t>(high);
}

std::int8_t reference_requant(std::int64_t accumulator, std::int32_t bias, ReferencePair pair,
                              std::int32_t zero_point) {
    const std::int32_t scaled = reference_multiply_by_q31(accumulator + bias, pair) + zero_point;
    if (scaled < std::numeric_limits<std::int8_t>::min()) {
        return std::numeric_limits<std::int8_t>::min();
    }
    if (scaled > std::numeric_limits<std::int8_t>::max()) {
        return std::numeric_limits<std::int8_t>::max();
    }
    return static_cast<std::int8_t>(scaled);
}

// The portable encoding of the same ratio: `* multiplier + zero_point`, saturated in the double
// domain, rounded half away from zero.
std::int8_t reference_requant_portable(std::int64_t accumulator, std::int32_t bias, double multiplier,
                                       std::int32_t zero_point) {
    const double scaled = (static_cast<double>(accumulator + bias) * multiplier) + static_cast<double>(zero_point);
    if (scaled <= static_cast<double>(std::numeric_limits<std::int8_t>::min())) {
        return std::numeric_limits<std::int8_t>::min();
    }
    if (scaled >= static_cast<double>(std::numeric_limits<std::int8_t>::max())) {
        return std::numeric_limits<std::int8_t>::max();
    }
    return static_cast<std::int8_t>(scaled >= 0.0 ? scaled + 0.5 : scaled - 0.5);
}

std::vector<std::int8_t>
reference_conv_i8(const std::vector<std::int8_t>& in, uint32_t in_h, uint32_t in_w, uint32_t in_c,
                  const std::vector<std::int8_t>& weights, uint32_t out_h, uint32_t out_w, uint32_t out_c, uint32_t kh,
                  uint32_t kw, uint32_t stride_h, uint32_t stride_w, uint32_t pad_h, uint32_t pad_w, uint32_t groups,
                  const std::vector<std::int32_t>* bias, const std::vector<float>& weight_scales, float input_scale,
                  float output_scale, std::int32_t output_zero_point, std::int32_t input_zero_point = 0) {
    const uint32_t in_per_group = in_c / groups;
    const uint32_t out_per_group = out_c / groups;
    std::vector<std::int8_t> out(static_cast<size_t>(out_h) * out_w * out_c, 0);

    for (uint32_t oy = 0; oy < out_h; ++oy) {
        for (uint32_t ox = 0; ox < out_w; ++ox) {
            for (uint32_t oc = 0; oc < out_c; ++oc) {
                const uint32_t group = oc / out_per_group;
                std::int64_t acc = 0;
                for (uint32_t ky = 0; ky < kh; ++ky) {
                    for (uint32_t kx = 0; kx < kw; ++kx) {
                        for (uint32_t ci = 0; ci < in_per_group; ++ci) {
                            const std::int64_t iy = static_cast<std::int64_t>(oy) * stride_h + ky - pad_h;
                            const std::int64_t ix = static_cast<std::int64_t>(ox) * stride_w + kx - pad_w;
                            if (iy < 0 || ix < 0 || iy >= static_cast<std::int64_t>(in_h) ||
                                ix >= static_cast<std::int64_t>(in_w)) {
                                continue;
                            }
                            const size_t in_index = ((static_cast<size_t>(iy) * in_w + static_cast<size_t>(ix)) * in_c +
                                                     (static_cast<size_t>(group) * in_per_group) + ci);
                            const size_t w_index = ((static_cast<size_t>(oc) * kh + ky) * kw + kx) * in_per_group + ci;
                            // The zero point is subtracted before the multiply: that is the
                            // definition. The operator instead corrects once per output channel
                            // (`-zero_point * sum(weights)`), which is the same number computed a
                            // cheaper way -- the two agreeing element by element is the point of
                            // this reference.
                            //
                            // 零点在乘法之前减掉，这是定义。算子改成每个输出通道校正一次
                            // （`-零点 * 权重之和`），是同一个数的更省算法——两者逐元素一致，正是
                            // 这份参考实现的意义。
                            acc += (static_cast<std::int64_t>(in[in_index]) -
                                    static_cast<std::int64_t>(input_zero_point)) *
                                   static_cast<std::int64_t>(weights[w_index]);
                        }
                    }
                }
                const std::int32_t channel_bias = bias != nullptr ? (*bias)[oc] : 0;
                const double multiplier = (static_cast<double>(input_scale) * weight_scales[oc]) / output_scale;
                out[(static_cast<size_t>(oy) * out_w + ox) * out_c + oc] =
                    reference_requant(acc, channel_bias, reference_pair(multiplier), output_zero_point);
            }
        }
    }
    return out;
}

// A deterministic int8 pattern in [-64, 63]: wide enough that a wrong sign or a dropped term shows
// up, narrow enough that a 3x3 window cannot overflow anything.
std::vector<std::int8_t> pattern(size_t count, int step) {
    std::vector<std::int8_t> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = static_cast<std::int8_t>(((static_cast<int>(i) * step) % 128) - 64);
    }
    return values;
}

/* One case, run end to end: build the tensors, quantise the descriptions, call the operator, and
 * compare against the reference byte by byte. `weight_scales` has one entry per output channel. */
void expect_conv_i8(uint32_t in_h, uint32_t in_w, uint32_t in_c, uint32_t out_c, uint32_t kh, uint32_t kw,
                    uint32_t stride, uint32_t pad, uint32_t groups, float input_scale, float output_scale,
                    std::int32_t output_zero_point, bool with_bias, bool per_channel,
                    std::int32_t input_zero_point = 0) {
    const uint32_t out_h = ((in_h + (2U * pad) - kh) / stride) + 1U;
    const uint32_t out_w = ((in_w + (2U * pad) - kw) / stride) + 1U;
    const uint32_t in_dims[4] = {1U, in_h, in_w, in_c};
    const uint32_t filter_dims[4] = {out_c, kh, kw, in_c / groups};
    const uint32_t out_dims[4] = {1U, out_h, out_w, out_c};

    auto input_data = pattern(static_cast<size_t>(in_h) * in_w * in_c, 7);
    auto filter_data = pattern(static_cast<size_t>(out_c) * kh * kw * (in_c / groups), 11);
    std::vector<std::int8_t> output_data(static_cast<size_t>(out_h) * out_w * out_c, 0);
    std::vector<std::int32_t> bias_data;
    if (with_bias) {
        for (uint32_t oc = 0; oc < out_c; ++oc) {
            bias_data.push_back(static_cast<std::int32_t>(oc) * 17 - 9);
        }
    }

    std::vector<float> weight_scales(out_c, 0.0F);
    for (uint32_t oc = 0; oc < out_c; ++oc) {
        // Per-channel: a different scale per channel, all positive and distinct, so reading the
        // wrong channel's scale cannot pass.
        weight_scales[oc] = per_channel ? (0.010F + (0.002F * static_cast<float>(oc))) : 0.010F;
    }

    i8_fixture fixture{};
    bind_i8(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.input.quant.kind = INFR_QUANT_PER_TENSOR;
    fixture.input.quant.scale = input_scale;
    fixture.input.quant.zero_point = input_zero_point;
    if (per_channel) {
        fixture.filter.quant.kind = INFR_QUANT_PER_CHANNEL;
        fixture.filter.quant.channel_scales = weight_scales.data();
    } else {
        fixture.filter.quant.kind = INFR_QUANT_PER_TENSOR;
        fixture.filter.quant.scale = weight_scales[0];
    }
    fixture.output.quant.kind = INFR_QUANT_PER_TENSOR;
    fixture.output.quant.scale = output_scale;
    fixture.output.quant.zero_point = output_zero_point;

    fixture.params.kernel_h = kh;
    fixture.params.kernel_w = kw;
    fixture.params.stride_h = stride;
    fixture.params.stride_w = stride;
    fixture.params.pad_h = pad;
    fixture.params.pad_w = pad;
    fixture.params.in_channels = in_c;
    fixture.params.out_channels = out_c;
    fixture.params.groups = groups;

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_conv2d_i8(&fixture.input, &fixture.filter, with_bias ? bias_data.data() : nullptr,
                                      &fixture.params, &fixture.output, &workspace));
    // The operator promises the scratch is handed back on every path, including success.
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const auto want = reference_conv_i8(input_data, in_h, in_w, in_c, filter_data, out_h, out_w, out_c, kh, kw, stride,
                                        stride, pad, pad, groups, with_bias ? &bias_data : nullptr, weight_scales,
                                        input_scale, output_scale, output_zero_point, input_zero_point);
    for (size_t i = 0; i < want.size(); ++i) {
        EXPECT_EQ(static_cast<int>(want[i]), static_cast<int>(output_data[i])) << "element " << i;
    }
}

// The asymmetric case, which is the one real exported models actually use: TFLite picks
// activation ranges that land the zero point near -128. Dense 3x3 with padding, so the
// correction has to hold at the padded positions too -- that is where an implementation that only
// corrected the pixels that exist would drift.
//
// 非对称这一格才是真实导出的模型在用的：TFLite 选的激活区间会把零点放在 -128 附近。这里用带填充
// 的 3x3 稠密卷积，所以校正必须在**被填充的位置**也成立——只校正真实像素的实现会在那里漂移。
TEST(GraphConv2dI8, AsymmetricInputZeroPointMatchesTheDefinition) {
    expect_conv_i8(5U, 5U, 2U, 3U, 3U, 3U, 1U, 1U, 1U, 0.021F, 0.037F, 13, true, true, -128);
    expect_conv_i8(5U, 5U, 2U, 3U, 3U, 3U, 1U, 1U, 1U, 0.021F, 0.037F, -17, false, false, -128);
}

} // namespace

TEST(GraphConv2dI8, DenseMatchesIntegerReference) {
    expect_conv_i8(4U, 4U, 1U, 2U, 3U, 3U, 1U, 0U, 1U, 0.02F, 0.05F, 0, true, false);
}

TEST(GraphConv2dI8, DepthwiseWithPaddingMatchesIntegerReference) {
    expect_conv_i8(5U, 5U, 4U, 4U, 3U, 3U, 1U, 1U, 4U, 0.02F, 0.05F, 0, true, false);
}

TEST(GraphConv2dI8, StrideTwoMatchesIntegerReference) {
    expect_conv_i8(6U, 6U, 3U, 4U, 3U, 3U, 2U, 1U, 1U, 0.015F, 0.04F, 0, false, false);
}

TEST(GraphConv2dI8, PerChannelScalesAndZeroPointAreBothApplied) {
    // A non-zero output zero point on purpose: an offset applied before the multiply would answer a
    // different vector, so this case pins the order as well as the per-channel scales.
    expect_conv_i8(4U, 4U, 2U, 3U, 3U, 3U, 1U, 1U, 1U, 0.02F, 0.05F, 40, true, true);
}

TEST(GraphConv2dI8, SaturatesAtBothEnds) {
    // A multiplier large enough that every accumulator leaves the 8-bit range: the result has to be
    // ±127, not a wrapped byte.
    expect_conv_i8(3U, 3U, 1U, 2U, 3U, 3U, 1U, 0U, 1U, 0.02F, 0.0005F, 0, true, false);
}

TEST(GraphConv2dI8, ZeroInputGivesTheOutputZeroPoint) {
    const uint32_t in_dims[4] = {1U, 3U, 3U, 2U};
    const uint32_t filter_dims[4] = {2U, 3U, 3U, 2U};
    const uint32_t out_dims[4] = {1U, 1U, 1U, 2U};
    std::vector<std::int8_t> input_data(18U, 0);
    auto filter_data = pattern(36U, 5);
    std::vector<std::int8_t> output_data(2U, 0);
    const float scales[2] = {0.01F, 0.01F};

    i8_fixture fixture{};
    bind_i8(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.input.quant.kind = INFR_QUANT_PER_TENSOR;
    fixture.input.quant.scale = 0.02F;
    fixture.input.quant.zero_point = 0;
    fixture.filter.quant.kind = INFR_QUANT_PER_CHANNEL;
    fixture.filter.quant.channel_scales = scales;
    fixture.output.quant.kind = INFR_QUANT_PER_TENSOR;
    fixture.output.quant.scale = 0.05F;
    fixture.output.quant.zero_point = -12;
    fixture.params.kernel_h = 3U;
    fixture.params.kernel_w = 3U;
    fixture.params.stride_h = 3U;
    fixture.params.stride_w = 3U;
    fixture.params.in_channels = 2U;
    fixture.params.out_channels = 2U;
    fixture.params.groups = 1U;

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_conv2d_i8(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));
    // A zero accumulator must land exactly on the zero point: that is what "the zero point is the
    // quantised zero" means, and it is the one value a mistake in the offset cannot hide.
    EXPECT_EQ(-12, static_cast<int>(output_data[0]));
    EXPECT_EQ(-12, static_cast<int>(output_data[1]));
}

TEST(GraphConv2dI8, RejectsSubsetsItDoesNotPromise) {
    const uint32_t in_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t filter_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, 1U, 1U, 1U};
    std::vector<std::int8_t> input_data(9U, 1);
    std::vector<std::int8_t> filter_data(9U, 1);
    std::vector<std::int8_t> output_data(1U, 0);
    const float one_scale = 0.01F;

    i8_fixture fixture{};
    bind_i8(&fixture, &input_data, &filter_data, &output_data, in_dims, filter_dims, out_dims);
    fixture.input.quant.kind = INFR_QUANT_PER_TENSOR;
    fixture.input.quant.scale = 0.02F;
    fixture.input.quant.zero_point = 0;
    fixture.filter.quant.kind = INFR_QUANT_PER_CHANNEL;
    fixture.filter.quant.channel_scales = &one_scale;
    fixture.output.quant.kind = INFR_QUANT_PER_TENSOR;
    fixture.output.quant.scale = 0.05F;
    fixture.params.kernel_h = 3U;
    fixture.params.kernel_w = 3U;
    fixture.params.stride_h = 1U;
    fixture.params.stride_w = 1U;
    fixture.params.in_channels = 1U;
    fixture.params.out_channels = 1U;
    fixture.params.groups = 1U;

    alignas(8) uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    // Asymmetric input used to be refused here. It is supported now -- the padding byte is
    // corrected rather than approximated -- so the case moved to
    // `AsymmetricInputZeroPointMatchesTheDefinition`, where it is compared against the definition
    // instead of against an error code.
    //
    // 非对称输入原先在这里被拒绝。现在**支持**了——填充字节被校正而不是被近似——所以那一格搬到了
    // `AsymmetricInputZeroPointMatchesTheDefinition`，在那里与定义比对，而不是与错误码比对。

    // A filter with no scales at all, and an fp32 tensor where an int8 one is promised.
    fixture.filter.quant.channel_scales = nullptr;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_conv2d_i8(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));
    fixture.filter.quant.channel_scales = &one_scale;
    fixture.output.dtype = INFR_DTYPE_F32;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_conv2d_i8(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));

    // Missing arguments, including the workspace, which is easy to forget because the f32 operator
    // needs it for two buffers and this one only for the window.
    fixture.output.dtype = INFR_DTYPE_I8;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_conv2d_i8(nullptr, &fixture.filter, nullptr, &fixture.params, &fixture.output, &workspace));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_conv2d_i8(&fixture.input, &fixture.filter, nullptr, &fixture.params, &fixture.output, nullptr));
}

// Two encodings of one ratio: the fixed-point pair the int8 tail executes, and the float that
// ratio projects to. This test exists because turning the exact path on moved three expectations
// by exactly one LSB -- and "one LSB, on boundary products only" is the entire size of the
// difference between the two rules. Two assertions, because each catches a different mistake: a
// difference of two means the derivation itself is wrong, and a difference of zero everywhere
// means one rule silently replaced the other and this comparison stopped measuring anything.
TEST(GraphConv2dI8, ExactAndPortableEncodingsDifferByAtMostOneLsb) {
    const double ratios[] = {0.0244 * 0.012 / 0.31, 0.0244 * 0.037 / 0.31, 0.5, 1.7, 0.0244 * 0.001 / 0.9};
    const std::int32_t zero_points[] = {0, -7, 5};
    int differing = 0;
    int total = 0;
    int worst = 0;
    for (const double ratio : ratios) {
        const ReferencePair pair = reference_pair(ratio);
        ASSERT_NE(0, pair.multiplier) << "ratio " << ratio;
        for (const std::int32_t zero_point : zero_points) {
            for (std::int32_t acc = -20000; acc <= 20000; acc += 7) {
                const int exact = static_cast<int>(reference_requant(acc, 0, pair, zero_point));
                const int portable = static_cast<int>(reference_requant_portable(acc, 0, ratio, zero_point));
                const int delta = std::abs(exact - portable);
                ++total;
                differing += (delta != 0) ? 1 : 0;
                worst = std::max(worst, delta);
            }
        }
    }
    EXPECT_GT(total, 0);
    EXPECT_GT(differing, 0) << "the two encodings agree on every sampled accumulator, which means one of "
                               "the two references above stopped being the rule it names";
    EXPECT_LE(worst, 1) << "over this grid the two encodings may differ by one LSB and no more; a larger "
                           "gap means the multiplier itself is different, not that rounding went the other way";
}
