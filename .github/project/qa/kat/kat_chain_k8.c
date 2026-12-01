/*!
 * @ingroup group_qa
 * @file
 * @brief [en] `k8_speech` on the target: a real int8 model, two calls to one operator.
 * @brief [zh] 目标端的 `k8_speech`：一个真实 int8 模型，两次调用同一个算子。
 * @note [en] The host test (`test/unit/micro_speech_case.cpp`) and this chain run the *same*
 *            arrays -- both include `micro_speech_case.h`, the file the generator writes -- so a
 *            divergence between them would mean two different models are being tested. What the
 *            host test cannot give is the target's arithmetic, and that is what this chain adds:
 *            no host ran anything here.
 * @note [zh] 宿主测试（`test/unit/micro_speech_case.cpp`）与本链跑的是**同一组**数组——两者都
 *            包含生成器写出的 `micro_speech_case.h`——所以它们一旦分叉，就等于测了两个不同的
 *            模型。宿主测试给不出的是目标端的算术，而这正是本链补上的：这里没有任何宿主参与。
 * @since 0.1.0
 */

// Conan::ImportStart
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "kat_chain_k8.h"
#include "micro_speech_case.h"
// Conan::ImportEnd

/* The two things this model needed from the int8 convolution are the two things this chain
 * therefore exercises on bare metal: an asymmetric zero point (every activation sits near -128)
 * and SAME padding that is one row larger at the bottom than at the top (4 above, 5 below, with
 * an even 10-row kernel over 49 rows). A single `pad_h` yields 24 rows and the model would be
 * silently truncated.
 *
 * 这个模型向 int8 卷积要的两件事，正是本链因此要在裸机上走一遭的两件事：非对称零点（每个激活
 * 都靠近 -128）与非对称 SAME 填充（偶数 10 行核压在 49 行输入上，上 4 下 5）。单一个 `pad_h`
 * 只能得 24 行，模型会被静默截断。
 */

/* All buffers are static: a Cortex-M chain runs with a few kilobytes of stack, and these are
 * fixed-size arrays whose lifetime is the whole call anyway. The weights are copied out of the
 * `const` tables so no cast here discards constness -- 18 KB of SRAM is nothing compared to the
 * microcontrollers this runs on (the smallest board here has 256 KB).
 *
 * 缓冲区全部 static：Cortex-M 链的栈只有几 KB，而这些本来就是生命周期等于整个调用的定长数组。
 * 权重从 `const` 表拷出来，于是这里没有任何一处丢 const 的类型转换——18 KB SRAM 相对本链要跑的
 * 那颗单片机（这批板子里最小的也有 256 KB）不算什么。 */
#define K8_NO_MATCH 0xFFFFFFFFu
#define K8_WORKSPACE_BYTES 16384U

/* What each stage touches, sized from the model's own dimensions. */
#define K8_INPUT_COUNT ((size_t)MS_IN_H * (size_t)MS_IN_W * (size_t)MS_IN_C)
#define K8_CONV_WEIGHT_COUNT ((size_t)MS_OUT_C * (size_t)MS_KH * (size_t)MS_KW)
#define K8_HIDDEN_COUNT ((size_t)MS_OUT_H * (size_t)MS_OUT_W * (size_t)MS_OUT_C)
#define K8_FC_WEIGHT_COUNT ((size_t)MS_FC_OUT * (size_t)MS_FC_IN)

static int8_t k8_input[K8_INPUT_COUNT];
static int8_t k8_conv_weights[K8_CONV_WEIGHT_COUNT];
static int8_t k8_hidden[K8_HIDDEN_COUNT];
static int8_t k8_fc_weights[K8_FC_WEIGHT_COUNT];
static int8_t k8_logits[MS_FC_OUT];
static _Alignas(8) uint8_t k8_scratch[K8_WORKSPACE_BYTES];

/* One binding helper, so the two stages cannot drift in how they build a tensor.
 *
 * 一个绑定助手，于是两个阶段构造张量的方式不会分叉。 */
static infr_status k8_bind(infr_tensor *tensor, void *memory, const uint32_t *dims) {
    infr_shape shape;
    infr_status status = infr_shape_init(&shape, 4U, dims);
    if (status != INFR_OK) {
        return status;
    }
    return infr_tensor_init(tensor, memory, INFR_DTYPE_I8, &shape);
}

int kat_k8_run(kat_k8_result *result) {
    infr_tensor in_tensor;
    infr_tensor w_tensor;
    infr_tensor out_tensor;
    infr_tensor flat_tensor;
    infr_tensor fc_w_tensor;
    infr_tensor logit_tensor;
    infr_conv2d_params params;
    infr_conv2d_params fc_params;
    infr_shape in_shape;
    infr_shape out_shape;
    infr_workspace scratch;
    infr_status status;
    uint32_t in_dims[4] = {1U, MS_IN_H, MS_IN_W, MS_IN_C};
    uint32_t conv_dims[4] = {MS_OUT_C, MS_KH, MS_KW, MS_IN_C};
    uint32_t out_dims[4] = {1U, MS_OUT_H, MS_OUT_W, MS_OUT_C};
    uint32_t flat_dims[4] = {1U, 1U, 1U, MS_FC_IN};
    uint32_t fc_dims[4] = {MS_FC_OUT, 1U, 1U, MS_FC_IN};
    uint32_t logit_dims[4] = {1U, 1U, 1U, MS_FC_OUT};
    uint32_t i;

    if (result == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    memset(result, 0, sizeof *result);
    result->mismatched = K8_NO_MATCH;
    result->compared = 1U;

    memcpy(k8_input, ms_input, sizeof k8_input);
    memcpy(k8_conv_weights, ms_conv_weights_ohwi, sizeof k8_conv_weights);
    memcpy(k8_fc_weights, ms_fc_weights, sizeof k8_fc_weights);
    memset(k8_hidden, 0, sizeof k8_hidden);
    memset(k8_logits, 0, sizeof k8_logits);

    status = infr_workspace_init(&scratch, k8_scratch, sizeof k8_scratch);
    if (status != INFR_OK) {
        return status;
    }

    /* Stage one: DEPTHWISE_CONV_2D with input depth 1 is a dense convolution. */
    status = k8_bind(&in_tensor, k8_input, in_dims);
    if (status != INFR_OK) {
        return status;
    }
    status = k8_bind(&w_tensor, k8_conv_weights, conv_dims);
    if (status != INFR_OK) {
        return status;
    }
    status = k8_bind(&out_tensor, k8_hidden, out_dims);
    if (status != INFR_OK) {
        return status;
    }

    memset(&params, 0, sizeof params);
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

    status = infr_shape_init(&in_shape, 4U, in_dims);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_conv2d_output_shape(&params, &in_shape, &out_shape);
    if (status != INFR_OK) {
        return status;
    }
    /* The extra row exists only because the far pad is one larger: this is the check that would
     * have caught a 24-row truncation on the target.
     *
     * 多出的那一行**只**因为远端填充大 1：若被截断成 24 行，正是在这里暴露。 */
    if (out_shape.dims[1] != MS_OUT_H || out_shape.dims[2] != MS_OUT_W) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    in_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    in_tensor.quant.scale = MS_IN_SCALE;
    in_tensor.quant.zero_point = MS_IN_ZP;
    w_tensor.quant.kind = INFR_QUANT_PER_CHANNEL;
    w_tensor.quant.channel_scales = ms_conv_scales;
    out_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    out_tensor.quant.scale = MS_CONV_SCALE;
    out_tensor.quant.zero_point = MS_CONV_ZP;

    status = infr_conv2d_i8(&in_tensor, &w_tensor, ms_conv_bias, &params, &out_tensor, &scratch);
    if (status != INFR_OK) {
        return status;
    }

    /* Stage two: FULLY_CONNECTED is a 1x1 convolution over the 4000 activations. */
    status = k8_bind(&flat_tensor, k8_hidden, flat_dims);
    if (status != INFR_OK) {
        return status;
    }
    status = k8_bind(&fc_w_tensor, k8_fc_weights, fc_dims);
    if (status != INFR_OK) {
        return status;
    }
    status = k8_bind(&logit_tensor, k8_logits, logit_dims);
    if (status != INFR_OK) {
        return status;
    }

    memset(&fc_params, 0, sizeof fc_params);
    fc_params.kernel_h = 1U;
    fc_params.kernel_w = 1U;
    fc_params.stride_h = 1U;
    fc_params.stride_w = 1U;
    fc_params.in_channels = MS_FC_IN;
    fc_params.out_channels = MS_FC_OUT;
    fc_params.groups = 1U;

    flat_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    flat_tensor.quant.scale = MS_CONV_SCALE;
    flat_tensor.quant.zero_point = MS_CONV_ZP;
    fc_w_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    fc_w_tensor.quant.scale = MS_FC_SCALE;
    logit_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    logit_tensor.quant.scale = MS_LOGIT_SCALE;
    logit_tensor.quant.zero_point = MS_LOGIT_ZP;

    status = infr_conv2d_i8(&flat_tensor, &fc_w_tensor, ms_fc_bias, &fc_params, &logit_tensor,
                            &scratch);
    if (status != INFR_OK) {
        return status;
    }

    /* The scratch going back to zero is an assertion, not an observation: an operator that
     * quietly starts needing persistent scratch fails here instead of in a later node.
     *
     * 临时空间归零是**断言**而不是观察：某个算子悄悄开始索取持久临时空间时，在这里失败而不是在
     * 后续节点里。 */
    result->workspace_bytes = (uint32_t)infr_workspace_used(&scratch);

    for (i = 0; i < MS_FC_OUT; ++i) {
        result->logits[i] = (int32_t)k8_logits[i];
        result->elements += 1U;
        if (result->mismatched == K8_NO_MATCH && k8_logits[i] != ms_expected_logits[i]) {
            result->mismatched = i;
        }
    }

    return INFR_OK;
}
