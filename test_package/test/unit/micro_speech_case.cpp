/*!
 * @ingroup group_test
 * @file
 * @brief [en] A real pretrained int8 model (`micro_speech`), run through the composition.
 * @brief [zh] 一个真实的 int8 预训练模型（`micro_speech`），跑过组合层。
 * @since 0.1.0
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "infinfer/infinfer.h"
#include "micro_speech_case.h"

/* Why this case exists, and what it is not: it is a real exported model -- weights, biases and
 * quantisation parameters read out of `micro_speech_quantized.tflite` by
 * `qa/prep/emit_micro_speech_case.py` -- compared against an implementation of the definition
 * written in that generator, which shares no code with the operators below. It is **not** a
 * speech recogniser: the input is a deterministic ramp, so the label would be meaningless. What
 * is being claimed is that the arithmetic agrees, because that is what a wrong operator breaks
 * first.
 *
 * The model needs two things this library did not have until now, and both are exercised here
 * rather than assumed:
 *
 *   1. **Asymmetric padding.** TF's SAME padding over an even kernel and an odd input pads one
 *      row more at the bottom (4 above, 5 below). `pad_bottom`/`pad_right` carry the far side,
 *      with 0 meaning "mirror the near side".
 *   2. **An asymmetric zero point.** Every activation in the model has one near -128, which the
 *      int8 convolution used to refuse.
 *
 * `DEPTHWISE_CONV_2D` with input depth 1 is a dense convolution and `FULLY_CONNECTED` is a 1x1
 * convolution, so the whole network is two calls to the same operator -- no new kernel, and the
 * bias plus the zero point correction travel through the path the int8 tests already pin.
 *
 * 这个案例存在的理由，以及它不是什么：它是一份真实的导出模型——权重、偏置与量化参数由
 * `qa/prep/emit_micro_speech_case.py` 从 `micro_speech_quantized.tflite` 读出——与生成器里
 * 另写的一份定义实现比对，那份实现与下面的算子不共享任何代码。它**不是**语音识别：输入是
 * 确定性的斜坡，标签本身没有意义。主张的是**算术一致**，因为算子写错时最先坏的就是这个。
 *
 * 这个模型需要两件本库此前没有的东西，两件都在这条用例里被真正用到而不是被假设：① **非对称
 * 填充**（SAME + 偶数核 + 奇数输入 ⇒ 上 4 下 5，`pad_bottom`/`pad_right` 承载远端，0 表示
 * 与近端相同）；② **非对称零点**（模型里每个激活的零点都接近 -128，而 int8 卷积原先会拒绝）。
 */

namespace {

constexpr size_t kWorkspaceBytes = 16384U;

infr_status bind_tensor(std::vector<std::int8_t>& memory, infr_tensor* tensor, infr_dtype dtype, const uint32_t* dims) {
    infr_shape shape{};
    infr_status status = infr_shape_init(&shape, 4U, dims);
    if (status != INFR_OK) {
        return status;
    }
    return infr_tensor_init(tensor, memory.data(), dtype, &shape);
}

} // namespace

TEST(MicroSpeechCase, LogitsMatchAnIndependentImplementationOfTheDefinition) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());

    /* Stage one: the depthwise convolution with SAME padding, read as a dense convolution over
     * one input channel. */
    std::vector<std::int8_t> input(ms_input, ms_input + (MS_IN_H * MS_IN_W * MS_IN_C));
    std::vector<std::int8_t> conv_weights(ms_conv_weights_ohwi, ms_conv_weights_ohwi + (MS_OUT_C * MS_KH * MS_KW));
    std::vector<std::int8_t> hidden(MS_OUT_H * MS_OUT_W * MS_OUT_C, 0);
    uint32_t in_dims[4] = {1U, MS_IN_H, MS_IN_W, MS_IN_C};
    uint32_t conv_dims[4] = {MS_OUT_C, MS_KH, MS_KW, MS_IN_C};
    uint32_t out_dims[4] = {1U, MS_OUT_H, MS_OUT_W, MS_OUT_C};

    infr_tensor in_tensor{};
    infr_tensor w_tensor{};
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, bind_tensor(input, &in_tensor, INFR_DTYPE_I8, in_dims));
    ASSERT_EQ(INFR_OK, bind_tensor(conv_weights, &w_tensor, INFR_DTYPE_I8, conv_dims));
    ASSERT_EQ(INFR_OK, bind_tensor(hidden, &out_tensor, INFR_DTYPE_I8, out_dims));

    infr_conv2d_params params{};
    params.kernel_h = MS_KH;
    params.kernel_w = MS_KW;
    params.stride_h = MS_STRIDE;
    params.stride_w = MS_STRIDE;
    params.pad_h = MS_PAD_TOP;
    params.pad_bottom = MS_PAD_BOTTOM;
    params.pad_w = MS_PAD_LEFT;
    params.pad_right = MS_PAD_RIGHT;
    params.in_channels = MS_IN_C;
    params.out_channels = MS_OUT_C;
    params.groups = 1U;

    uint32_t shape_dims[4] = {1U, MS_IN_H, MS_IN_W, MS_IN_C};
    infr_shape in_shape{};
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, shape_dims));
    ASSERT_EQ(INFR_OK, infr_conv2d_output_shape(&params, &in_shape, &out_shape));
    /* The extra row exists because the bottom pad is one larger than the top: with a single
     * `pad_h` this would be 24, and the model would be silently truncated. */
    EXPECT_EQ(MS_OUT_H, out_shape.dims[1]);
    EXPECT_EQ(MS_OUT_W, out_shape.dims[2]);

    in_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    in_tensor.quant.scale = MS_IN_SCALE;
    in_tensor.quant.zero_point = MS_IN_ZP;
    w_tensor.quant.kind = INFR_QUANT_PER_CHANNEL;
    w_tensor.quant.channel_scales = ms_conv_scales;
    out_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    out_tensor.quant.scale = MS_CONV_SCALE;
    out_tensor.quant.zero_point = MS_CONV_ZP;

    alignas(8) uint8_t scratch_bytes[kWorkspaceBytes] = {};
    infr_workspace scratch{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&scratch, scratch_bytes, sizeof(scratch_bytes)));
    ASSERT_EQ(INFR_OK, infr_conv2d_i8(&in_tensor, &w_tensor, ms_conv_bias, &params, &out_tensor, &scratch));
    EXPECT_EQ(0U, infr_workspace_used(&scratch));

    /* Stage two: the fully connected layer as a 1x1 convolution over the 4000 activations. */
    std::vector<std::int8_t> fc_weights(ms_fc_weights, ms_fc_weights + (MS_FC_OUT * MS_FC_IN));
    std::vector<std::int8_t> logits(MS_FC_OUT, 0);
    uint32_t flat_dims[4] = {1U, 1U, 1U, MS_FC_IN};
    uint32_t fc_dims[4] = {MS_FC_OUT, 1U, 1U, MS_FC_IN};
    uint32_t logit_dims[4] = {1U, 1U, 1U, MS_FC_OUT};

    infr_tensor flat{};
    infr_tensor fc_w{};
    infr_tensor fc_out{};
    ASSERT_EQ(INFR_OK, bind_tensor(hidden, &flat, INFR_DTYPE_I8, flat_dims));
    ASSERT_EQ(INFR_OK, bind_tensor(fc_weights, &fc_w, INFR_DTYPE_I8, fc_dims));
    ASSERT_EQ(INFR_OK, bind_tensor(logits, &fc_out, INFR_DTYPE_I8, logit_dims));

    infr_conv2d_params fc_params{};
    fc_params.kernel_h = 1U;
    fc_params.kernel_w = 1U;
    fc_params.stride_h = 1U;
    fc_params.stride_w = 1U;
    fc_params.in_channels = MS_FC_IN;
    fc_params.out_channels = MS_FC_OUT;
    fc_params.groups = 1U;

    flat.quant.kind = INFR_QUANT_PER_TENSOR;
    flat.quant.scale = MS_CONV_SCALE;
    flat.quant.zero_point = MS_CONV_ZP;
    fc_w.quant.kind = INFR_QUANT_PER_TENSOR;
    fc_w.quant.scale = MS_FC_SCALE;
    fc_out.quant.kind = INFR_QUANT_PER_TENSOR;
    fc_out.quant.scale = MS_LOGIT_SCALE;
    fc_out.quant.zero_point = MS_LOGIT_ZP;

    ASSERT_EQ(INFR_OK, infr_conv2d_i8(&flat, &fc_w, ms_fc_bias, &fc_params, &fc_out, &scratch));
    EXPECT_EQ(0U, infr_workspace_used(&scratch));

    for (uint32_t i = 0; i < MS_FC_OUT; ++i) {
        EXPECT_EQ(static_cast<int>(ms_expected_logits[i]), static_cast<int>(logits[i])) << "logit " << i;
    }
}
