/*!
 * @ingroup group_test
 * @file
 * @brief [en] Real micro_speech weights promoted from the public int8 model to F16.
 * @brief [zh] 从公开 int8 micro_speech 模型提升到 F16 的真实权重路径。
 * @note [en] The weights come from the public TFLite Micro example and are dequantized once by
 *            ``emit_micro_speech_f16_case.py``.  The F16 convolution and 1x1 convolution run
 *            through the product runtime and are compared against the float reference computed
 *            from the F16-decoded weights and input.
 * @note [zh] 权重来自公开的 TFLite Micro 示例，由 ``emit_micro_speech_f16_case.py`` 反量化一次。
 *            F16 卷积与 1x1 卷积走产品运行时，并与从 F16 解码后的权重和输入算出的浮点参考比较。
 * @since 0.1.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "micro_speech_f16_case.h"

namespace {

constexpr std::size_t kWorkspaceBytes = 65536U;

infr_status bind_f16(std::uint16_t* memory, infr_tensor* tensor, const std::uint32_t* dims) {
    infr_shape shape{};
    infr_status status = infr_shape_init(&shape, 4U, dims);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_tensor_init(tensor, memory, INFR_DTYPE_F16, &shape);
    tensor->quant.kind = INFR_QUANT_NONE;
    return status;
}

} // namespace

TEST(MicroSpeechFp16, RealWeightsMatchFloatReferenceWithinTolerance) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());

    std::vector<std::uint16_t> input(ms_f16_input, ms_f16_input + (MS_F16_IN_H * MS_F16_IN_W * MS_F16_IN_C));
    std::vector<std::uint16_t> conv_weights(ms_f16_conv_weights_ohwi,
                                            ms_f16_conv_weights_ohwi + (MS_F16_OUT_C * MS_F16_KH * MS_F16_KW));
    std::vector<std::uint16_t> hidden(MS_F16_OUT_H * MS_F16_OUT_W * MS_F16_OUT_C, 0U);

    const std::uint32_t in_dims[4] = {1U, MS_F16_IN_H, MS_F16_IN_W, MS_F16_IN_C};
    const std::uint32_t conv_dims[4] = {MS_F16_OUT_C, MS_F16_KH, MS_F16_KW, MS_F16_IN_C};
    const std::uint32_t hidden_dims[4] = {1U, MS_F16_OUT_H, MS_F16_OUT_W, MS_F16_OUT_C};

    infr_tensor in_tensor{};
    infr_tensor conv_w_tensor{};
    infr_tensor hidden_tensor{};
    ASSERT_EQ(INFR_OK, bind_f16(input.data(), &in_tensor, in_dims));
    ASSERT_EQ(INFR_OK, bind_f16(conv_weights.data(), &conv_w_tensor, conv_dims));
    ASSERT_EQ(INFR_OK, bind_f16(hidden.data(), &hidden_tensor, hidden_dims));

    infr_conv2d_params conv_params{};
    conv_params.kernel_h = MS_F16_KH;
    conv_params.kernel_w = MS_F16_KW;
    conv_params.stride_h = MS_F16_STRIDE;
    conv_params.stride_w = MS_F16_STRIDE;
    conv_params.pad_h = MS_F16_PAD_TOP;
    conv_params.pad_bottom = MS_F16_PAD_BOTTOM;
    conv_params.pad_w = MS_F16_PAD_LEFT;
    conv_params.pad_right = MS_F16_PAD_RIGHT;
    conv_params.in_channels = MS_F16_IN_C;
    conv_params.out_channels = MS_F16_OUT_C;
    conv_params.groups = 1U;

    alignas(8) std::uint8_t scratch_bytes[kWorkspaceBytes] = {};
    infr_workspace scratch{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&scratch, scratch_bytes, sizeof(scratch_bytes)));
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&in_tensor, &conv_w_tensor, ms_f16_conv_bias, &conv_params,
                                       &hidden_tensor, &scratch));
    EXPECT_EQ(0U, infr_workspace_used(&scratch));

    const infr_kernel_desc* relu =
        infr_kernel_find_best("relu", INFR_DTYPE_F16, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, relu);
    const void* relu_in[1] = {hidden.data()};
    void* relu_out[1] = {hidden.data()};
    ASSERT_EQ(INFR_OK, relu->fn(relu_in, relu_out, static_cast<std::uint32_t>(hidden.size()), nullptr));

    const std::uint32_t flat_dims[4] = {1U, 1U, 1U, MS_F16_FC_IN};
    const std::uint32_t fc_dims[4] = {MS_F16_FC_OUT, 1U, 1U, MS_F16_FC_IN};
    const std::uint32_t logits_dims[4] = {1U, 1U, 1U, MS_F16_FC_OUT};
    std::vector<std::uint16_t> fc_weights(ms_f16_fc_weights, ms_f16_fc_weights + (MS_F16_FC_OUT * MS_F16_FC_IN));
    std::vector<std::uint16_t> logits(MS_F16_FC_OUT, 0U);
    infr_tensor flat_tensor{};
    infr_tensor fc_w_tensor{};
    infr_tensor logits_tensor{};
    ASSERT_EQ(INFR_OK, bind_f16(hidden.data(), &flat_tensor, flat_dims));
    ASSERT_EQ(INFR_OK, bind_f16(fc_weights.data(), &fc_w_tensor, fc_dims));
    ASSERT_EQ(INFR_OK, bind_f16(logits.data(), &logits_tensor, logits_dims));

    infr_conv2d_params fc_params{};
    fc_params.kernel_h = 1U;
    fc_params.kernel_w = 1U;
    fc_params.stride_h = 1U;
    fc_params.stride_w = 1U;
    fc_params.in_channels = MS_F16_FC_IN;
    fc_params.out_channels = MS_F16_FC_OUT;
    fc_params.groups = 1U;
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&flat_tensor, &fc_w_tensor, ms_f16_fc_bias, &fc_params,
                                       &logits_tensor, &scratch));
    EXPECT_EQ(0U, infr_workspace_used(&scratch));

    for (std::uint32_t i = 0U; i < MS_F16_FC_OUT; ++i) {
        const double got = static_cast<double>(infr_f16_to_f32(logits[i]));
        const double want = static_cast<double>(ms_f16_expected_logits[i]);
        EXPECT_LE(std::fabs(got - want), static_cast<double>(MS_F16_TOLERANCE_ABS))
            << "logit " << i << " got " << got << " want " << want;
    }
}
