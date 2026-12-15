// real-time-audio.cxx -- APP-4: the k8_speech keyword model's two operator calls:
// an int8 convolution (49x40x1 -> 25x20x8) and a fully-connected head (4000 -> 4).
//
// The arrays are the committed micro-speech fixture header used by the host and
// target tests; the program runs the same two calls on the host and prints the
// four logits.
#include <infinfer/infinfer.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "../../../../test_package/test/unit/micro_speech_case.h"

namespace {

int bind_tensor(infr_tensor* tensor, void* memory, const uint32_t* dims)
{
    infr_shape shape;
    infr_status status = infr_shape_init(&shape, 4U, dims);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    return static_cast<int>(infr_tensor_init(tensor, memory, INFR_DTYPE_I8, &shape));
}

} // namespace

int main()
{
    int8_t input[MS_IN_H * MS_IN_W * MS_IN_C];
    int8_t weights[MS_OUT_C * MS_KH * MS_KW * MS_IN_C];
    int8_t hidden[MS_OUT_H * MS_OUT_W * MS_OUT_C];
    int8_t fc_weights[MS_FC_OUT * MS_FC_IN];
    int8_t logits[MS_FC_OUT];
    unsigned char scratch_bytes[16384U];
    std::memcpy(input, ms_input, sizeof input);
    std::memcpy(weights, ms_conv_weights_ohwi, sizeof weights);
    std::memcpy(fc_weights, ms_fc_weights, sizeof fc_weights);
    std::memset(hidden, 0, sizeof hidden);
    std::memset(logits, 0, sizeof logits);

    if (infr_kernel_init() != INFR_OK) {
        std::fprintf(stderr, "infr_kernel_init failed\n");
        return 1;
    }
    infr_workspace scratch{};
    if (infr_workspace_init(&scratch, scratch_bytes, sizeof scratch_bytes) != INFR_OK) {
        std::fprintf(stderr, "infr_workspace_init failed\n");
        return 1;
    }

    const uint32_t in_dims[4] = {1U, MS_IN_H, MS_IN_W, MS_IN_C};
    const uint32_t conv_dims[4] = {MS_OUT_C, MS_KH, MS_KW, MS_IN_C};
    const uint32_t out_dims[4] = {1U, MS_OUT_H, MS_OUT_W, MS_OUT_C};
    const uint32_t flat_dims[4] = {1U, 1U, 1U, MS_FC_IN};
    const uint32_t fc_dims[4] = {MS_FC_OUT, 1U, 1U, MS_FC_IN};
    const uint32_t logit_dims[4] = {1U, 1U, 1U, MS_FC_OUT};
    infr_tensor in_tensor{}, w_tensor{}, out_tensor{}, flat_tensor{}, fc_w_tensor{}, logit_tensor{};
    if (bind_tensor(&in_tensor, input, in_dims) != 0 || bind_tensor(&w_tensor, weights, conv_dims) != 0 ||
        bind_tensor(&out_tensor, hidden, out_dims) != 0 ||
        bind_tensor(&flat_tensor, hidden, flat_dims) != 0 ||
        bind_tensor(&fc_w_tensor, fc_weights, fc_dims) != 0 ||
        bind_tensor(&logit_tensor, logits, logit_dims) != 0) {
        std::fprintf(stderr, "tensor setup failed\n");
        return 1;
    }

    in_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    in_tensor.quant.scale = MS_IN_SCALE;
    in_tensor.quant.zero_point = MS_IN_ZP;
    w_tensor.quant.kind = INFR_QUANT_PER_CHANNEL;
    w_tensor.quant.channel_scales = ms_conv_scales;
    out_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    out_tensor.quant.scale = MS_CONV_SCALE;
    out_tensor.quant.zero_point = MS_CONV_ZP;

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
    if (infr_conv2d_i8(&in_tensor, &w_tensor, ms_conv_bias, &params, &out_tensor, &scratch) != INFR_OK) {
        std::fprintf(stderr, "conv2d_i8 failed\n");
        return 1;
    }

    // FULLY_CONNECTED is a 1x1 convolution over the 4000 flattened activations.
    flat_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    flat_tensor.quant.scale = MS_CONV_SCALE;
    flat_tensor.quant.zero_point = MS_CONV_ZP;
    fc_w_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    fc_w_tensor.quant.scale = MS_FC_SCALE;
    fc_w_tensor.quant.zero_point = 0;
    logit_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    logit_tensor.quant.scale = MS_LOGIT_SCALE;
    logit_tensor.quant.zero_point = MS_LOGIT_ZP;

    infr_conv2d_params fc_params{};
    fc_params.kernel_h = 1U;
    fc_params.kernel_w = 1U;
    fc_params.stride_h = 1U;
    fc_params.stride_w = 1U;
    fc_params.in_channels = MS_FC_IN;
    fc_params.out_channels = MS_FC_OUT;
    fc_params.groups = 1U;
    if (infr_conv2d_i8(&flat_tensor, &fc_w_tensor, ms_fc_bias, &fc_params, &logit_tensor, &scratch) != INFR_OK) {
        std::fprintf(stderr, "fc_i8 failed\n");
        return 1;
    }

    std::printf("k8_speech: 49x40x1 int8 -> 25x20x8 -> 4 logits\n");
    std::printf("logits: %d, %d, %d, %d\n", static_cast<int>(logits[0]), static_cast<int>(logits[1]),
                static_cast<int>(logits[2]), static_cast<int>(logits[3]));
    const int expected[4] = {-128, 81, 99, 110};
    for (int i = 0; i < 4; ++i) {
        if (static_cast<int>(logits[i]) != expected[i]) {
            std::fprintf(stderr, "logit %d differs from the committed expectation\n", i);
            return 1;
        }
    }
    return 0;
}
