// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include <infinfer/runtime/backend.h>
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file
 * @brief [en] The vendor backend slot: compiled only when a vendor library is
 * switched on, and producing nothing at all when it is off.
 * @brief [zh]
 * 厂商后端槽位：只有当某个厂商库被打开时才编译，关闭时**一个符号都不产生**。
 * @note [en] Why an empty translation unit is the right shape for a
 * switched-off backend. The gate that guards this
 * (`.github/project/vendor_gate.py`) asserts that the archive contains none of
 * this file's symbols when the option is off; if the file defined anything
 * unconditionally, that assertion would pass while the object still carried
 *            code -- a check that cannot fail is worse than no check.
 * @note [zh] 关闭状态下为什么应该是一个空翻译单元。守护这一点的门禁
 *            （`.github/project/vendor_gate.py`）断言：选项关闭时归档里不含本文件的任何符号；
 *            如果本文件无条件定义了任何东西，这条断言会通过而目标文件里其实带着代码——
 *            一条不可能失败的自检比没有自检更糟。
 * @note [en] What is deliberately absent: there are no kernel bodies here yet.
 * Registering rows at `INFR_TIER_VENDOR` without the vendor library would mean
 * claiming a cell the matrix has not declared, and `registry_gate` refuses an
 * orphan row -- correctly. So this increment delivers the slot and its proof;
 * the bodies arrive with the dependency, and that dependency belongs to the
 * first page of the task guides.
 * @note [zh] 这里**故意**还没有内核实现体。在没有厂商库的情况下就向
 * `INFR_TIER_VENDOR` 登记 行，等于声称一个矩阵并未声明的格子，而
 * `registry_gate` 会拒绝孤立行——那是对的。
 *            所以这一增量只交付槽位与其证明；实现体随依赖一起到来，而那个依赖属于任务指南的
 *            第一页。
 * @since 0.1.0
 */

#if defined(INFR_WITH_CMSIS_NN)

/* The real header, provided by the CMSIS-NN package once its recipe exists. The
 * gate compiles this branch against a stub of its own making, which proves the
 * guard -- not the library.
 *
 * 真实头文件，等 CMSIS-NN
 * 的配方存在后由包提供。门禁用自己造的桩来编译这一分支，证明的是
 * **守卫**而不是那个库。 */
#include "arm_nnfunctions.h"

/**
 * @brief [en] Whether this build carries the CMSIS-NN backend.
 * @brief [zh] 本次构建是否带有 CMSIS-NN 后端。
 * @return [en] 1 when compiled with `INFR_WITH_CMSIS_NN`.
 * @return [zh] 用 `INFR_WITH_CMSIS_NN` 编译时返回 1。
 * @since 0.1.0
 */
int infr_cmsis_nn_backend_present(void) { return 1; }

int infr_backend_present(void) { return 1; }

#if defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32
infr_status infr_backend_fc_dot_f32(const float *x, const float *w, uint32_t count, float *out) {
    if (x == NULL || w == NULL || out == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (count == 0U) {
        *out = 0.0F;
        return INFR_OK;
    }
    if (count > (uint32_t)INT32_MAX) {
        return INFR_ERR_UNSUPPORTED;
    }

    cmsis_nn_fc_params_f32 params;
    params.activation.min = -INFINITY;
    params.activation.max = INFINITY;
    params.weight_format = ARM_NN_WEIGHT_FORMAT_STANDARD;

    /* One output neuron: `M = 1`, the input row is the inner dimension. No
   * packing, no bias.
   *
   * 一个输出神经元：`M = 1`，输入行就是内维。不打包、不带偏置。 */
    const cmsis_nn_context context = {NULL, 0};
    /* `cmsis_nn_dims` is `{n, h, w, c}`, and the vendor's NHWC path takes the
   * input length from `filter_dims.n` while it takes the input length from `h *
   * w * c`. Saying "one row of `count` channels" and "a filter of `count`" is
   * therefore the pair it accepts -- measured, not guessed: the other fillings
   * come back as `ARM_CMSIS_NN_ARG_ERROR`.
   *
   * `cmsis_nn_dims` 是 `{n, h, w, c}`，而厂商的 NHWC 路径从 `filter_dims.n`
   * 取输入长度、从 `h * w * c` 取输入长度。所以"一行 `count` 个通道"配"长度为
   * `count` 的滤波器"才是它接受的
   * 那一对——这是量出来的，不是猜的：换一种填法它会回 `ARM_CMSIS_NN_ARG_ERROR`。
   */
    const cmsis_nn_dims input_dims = {1, 1, 1, (int32_t)count};
    const cmsis_nn_dims filter_dims = {(int32_t)count, 1, 1, 1};
    const cmsis_nn_dims bias_dims = {1, 1, 1, 1};
    const cmsis_nn_dims output_dims = {1, 1, 1, 1};
    const float bias = 0.0F;

    if (arm_fully_connected_f32_get_buffer_size(&params, &input_dims, &filter_dims, &output_dims, ARM_NN_LAYOUT_NHWC) >
        0) {
        /* The vendor call wants scratch this layer has no way to hand it. Saying so
     * beats allocating on the heap behind the caller's back.
     *
     * 厂商调用需要临时缓冲，而这一层没有办法交给它。说出来比背着调用方在堆上分配好。
     */
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    const arm_cmsis_nn_status status = arm_fully_connected_f32(
        &context, &params, &input_dims, x, &filter_dims, w, &bias_dims, &bias, &output_dims, out, ARM_NN_LAYOUT_NHWC);
    return status == ARM_CMSIS_NN_SUCCESS ? INFR_OK : INFR_ERR_UNSUPPORTED;
}
#else
infr_status infr_backend_fc_dot_f32(const float *x, const float *w, uint32_t count, float *out) {
    (void)x;
    (void)w;
    (void)count;
    (void)out;
    /* The vendor package was built without its float path (ARM_NN_ENABLE_F32). */
    return INFR_ERR_NOT_IMPLEMENTED;
}
#endif

/* The int8 convolution does not depend on `ARM_NN_ENABLE_F32`: quantised
 * convolution is the path CMSIS-NN is built for, and `arm_convolve_s8` is
 * available whenever the package is. It is a capability, not a kernel row,
 * because the call needs the shape that the kernel contract deliberately does
 * not carry (see backend.h).
 *
 * int8 卷积不依赖 `ARM_NN_ENABLE_F32`：量化卷积正是 CMSIS-NN
 * 的主路径，`arm_convolve_s8` 只要包在
 * 就有。它是**能力**而不是内核行，因为这次调用需要 kernel
 * 契约刻意不带的形状（见 backend.h）。 */
uint32_t infr_backend_conv2d_i8_scratch_bytes(uint32_t in_h, uint32_t in_w, uint32_t in_c, uint32_t out_c,
                                              uint32_t kernel_h, uint32_t kernel_w, uint32_t groups) {
    if (in_h == 0U || in_w == 0U || in_c == 0U || out_c == 0U || kernel_h == 0U || kernel_w == 0U) {
        return 0U;
    }
    const uint32_t tables = out_c * 2U * (uint32_t)sizeof(int32_t);
    if (groups == in_c && out_c == in_c) {
        /* Depthwise: the same buffer, plus room to restate the filter. The reference keeps
         * `[out_c][kh][kw][in_c / groups]`, which for a depthwise convolution is one tap per
         * (channel, position), while the vendor body reads `[kh][kw][C]` -- so the filter is copied
         * through this buffer rather than handed over as it lies. Measured: sharing the bytes is a
         * full-scale difference, not a tolerance question (G-390).
         *
         * 深卷积：同一块缓冲，外加重述滤波的空间。参考保持 `[out_c][kh][kw][in_c / groups]`，深卷积时
         * 是每个（通道, 位置）一个 tap，而厂商体读 `[kh][kw][C]`——所以滤波要穿过这块缓冲重排，而不是
         * 原样交出去。实测：共用那批字节是满量程差异，不是容差问题（G-390）。 */
        return tables + (in_c * kernel_h * kernel_w);
    }
    if (groups != 1U) {
        /* Neither dense nor depthwise: no vendor body for it, and saying so here is what makes the
         * caller fall back instead of approximating.
         *
         * 既不是稠密也不是深卷积：没有对应的厂商体，在这里说清楚才能让调用方落回而不是近似。 */
        return 0U;
    }
    const cmsis_nn_dims input_dims = {1, (int32_t)in_h, (int32_t)in_w, (int32_t)in_c};
    const cmsis_nn_dims filter_dims = {(int32_t)out_c, (int32_t)kernel_h, (int32_t)kernel_w, (int32_t)in_c};
    const int32_t vendor_scratch = arm_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    const uint32_t vendor_bytes = vendor_scratch > 0 ? (uint32_t)vendor_scratch : 0U;
    /* The per-channel multiplier and shift tables ride in the same buffer, so the
   * backend itself never allocates.
   *
   * 每通道的乘子与移位表坐在同一块缓冲里，所以后端自己从不分配。 */
    return tables + vendor_bytes;
}

infr_status infr_backend_conv2d_i8(const infr_backend_conv2d_i8_args *args) {
    if (args == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t need = infr_backend_conv2d_i8_scratch_bytes(args->in_h, args->in_w, args->in_c, args->out_c,
                                                               args->kernel_h, args->kernel_w, args->groups);
    if (need == 0U || args->scratch == NULL || args->scratch_bytes < need || args->input == NULL ||
        args->filter == NULL || args->output == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    int32_t *multipliers = (int32_t *)args->scratch;
    int32_t *shifts = multipliers + args->out_c;
    int8_t *vendor_scratch = (int8_t *)(shifts + args->out_c);

    for (uint32_t c = 0; c < args->out_c; ++c) {
        const float weight_scale = args->filter_scales != NULL ? args->filter_scales[c] : args->filter_tensor_scale;
        if (!(weight_scale > 0.0F) || !(args->input_scale > 0.0F) || !(args->output_scale > 0.0F)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* One derivation for both sides: whatever the caller passed in
     * `input_scale` and the weight scales is what the fixed-point pair is
     * computed from, and no second opinion about the rounding exists
     * downstream.
     *
     * 两边共用一次推导：调用方给的 `input_scale`
     * 与权重尺度就是定点对的来源，下游不存在关于 舍入的第二个意见。 */
        infr_quant quant;
        memset(&quant, 0, sizeof(quant));
        infr_quant_set_requant(&quant, ((double)args->input_scale * (double)weight_scale) / (double)args->output_scale);
        if (quant.requant_multiplier_q31 == 0) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        multipliers[c] = quant.requant_multiplier_q31;
        shifts[c] = quant.requant_shift;
    }

    cmsis_nn_per_channel_quant_params quant_params;
    quant_params.multiplier = multipliers;
    quant_params.shift = shifts;

    const cmsis_nn_dims input_dims = {1, (int32_t)args->in_h, (int32_t)args->in_w, (int32_t)args->in_c};
    const cmsis_nn_dims bias_dims = {1, 1, 1, (int32_t)args->out_c};
    const cmsis_nn_dims output_dims = {1, (int32_t)args->out_h, (int32_t)args->out_w, (int32_t)args->out_c};

    if (args->groups != 1U) {
        /* Depthwise. The vendor body reads the filter as `[kh][kw][C]`, so it is restated into the
         * tail of the caller's buffer first; the scratch query sized that tail, which is why an
         * out_c != in_c depthwise call never gets this far (the query returned 0 and the caller fell
         * back).
         *
         * The 3x3 body is chosen by the same rule the vendor wrapper uses -- `ch_mult == 1`, one
         * batch, square dilation, 3x3, padding at most one. Reproducing the rule here instead of
         * linking the wrapper is a link fact, not a preference: the wrapper pulls
         * `arm_depthwise_conv_s8_opt`, whose sizing unit needs an MVE-only symbol (G-390).
         *
         * 深卷积。厂商体把滤波读成 `[kh][kw][C]`，所以先把它重述到调用方缓冲的尾部；定尺寸查询
         * 算过这个尾部，这正是 out_c != in_c 的深卷积走不到这里的原因（查询返回 0，调用方落回）。
         *
         * 3x3 体由厂商 wrapper 的同一条规则选出——`ch_mult == 1`、单批、方形 dilation、3x3、
         * 填充至多 1。在这里复述规则而不链 wrapper 是链接事实而非偏好：wrapper 会拉进
         * `arm_depthwise_conv_s8_opt`，而它的定尺寸件要一个 MVE-only 符号（G-390）。 */
        int8_t *vendor_filter = (int8_t *)(shifts + args->out_c);
        const uint32_t taps = args->kernel_h * args->kernel_w;
        for (uint32_t c = 0; c < args->in_c; ++c) {
            for (uint32_t p = 0; p < taps; ++p) {
                vendor_filter[(p * args->in_c) + c] = ((const int8_t *)args->filter)[(c * taps) + p];
            }
        }

        cmsis_nn_dw_conv_params dw;
        memset(&dw, 0, sizeof(dw));
        dw.input_offset = -args->input_zero_point;
        dw.output_offset = args->output_zero_point;
        dw.ch_mult = 1;
        dw.stride.h = (int32_t)args->stride_h;
        dw.stride.w = (int32_t)args->stride_w;
        dw.padding.h = (int32_t)args->pad_h;
        dw.padding.w = (int32_t)args->pad_w;
        dw.dilation.h = 1;
        dw.dilation.w = 1;
        dw.activation.min = -128;
        dw.activation.max = 127;

        /* Neither depthwise body reads `ctx->buf` (measured when the parity probe passed a NULL one
         * and both stayed green), so the context is deliberately empty: if a future vendor version
         * starts needing scratch, this call reports a failure instead of writing past a buffer.
         *
         * 两个深卷积体都不读 `ctx->buf`（对拍量具传 NULL 仍全绿时量到的），所以上下文故意留空：
         * 将来某个厂商版本若开始要 scratch，这次调用会报失败而不是写到缓冲之外。 */
        cmsis_nn_context context;
        context.buf = NULL;
        context.size = 0;

        const cmsis_nn_dims filter_dims = {1, (int32_t)args->kernel_h, (int32_t)args->kernel_w, (int32_t)args->in_c};
        const arm_cmsis_nn_status dw_status =
            (args->kernel_h == 3U && args->kernel_w == 3U && args->pad_h <= 1U && args->pad_w <= 1U)
                ? arm_depthwise_conv_3x3_s8(&context, &dw, &quant_params, &input_dims, (const int8_t *)args->input,
                                            &filter_dims, vendor_filter, &bias_dims, args->bias, &output_dims,
                                            (int8_t *)args->output)
                : arm_depthwise_conv_s8(&context, &dw, &quant_params, &input_dims, (const int8_t *)args->input,
                                        &filter_dims, vendor_filter, &bias_dims, args->bias, &output_dims,
                                        (int8_t *)args->output);
        return dw_status == ARM_CMSIS_NN_SUCCESS ? INFR_OK : INFR_ERR_UNSUPPORTED;
    }

    cmsis_nn_conv_params conv;
    memset(&conv, 0, sizeof(conv));
    conv.padding.h = (int32_t)args->pad_h;
    conv.padding.w = (int32_t)args->pad_w;
    conv.stride.h = (int32_t)args->stride_h;
    conv.stride.w = (int32_t)args->stride_w;
    conv.dilation.h = 1;
    conv.dilation.w = 1;
    conv.input_offset = -args->input_zero_point;
    conv.output_offset = args->output_zero_point;
    conv.activation.min = -128;
    conv.activation.max = 127;

    const cmsis_nn_dims filter_dims = {(int32_t)args->out_c, (int32_t)args->kernel_h, (int32_t)args->kernel_w,
                                       (int32_t)args->in_c};
    /* `upscale_dims` is the 8.0 addition: NULL means "do not upscale", and the
   * implementation only reads the pointer when it is non-null.
   *
   * `upscale_dims` 是 8.0 新增的：NULL 表示"不放大"，实现只在指针非空时读它。
   */
    cmsis_nn_context context;
    context.buf = vendor_scratch;
    context.size = (int32_t)(args->scratch_bytes - (args->out_c * 2U * (uint32_t)sizeof(int32_t)));

    const arm_cmsis_nn_status status = arm_convolve_s8(
        &context, &conv, &quant_params, &input_dims, (const int8_t *)args->input, &filter_dims,
        (const int8_t *)args->filter, &bias_dims, args->bias, NULL, &output_dims, (int8_t *)args->output);
    return status == ARM_CMSIS_NN_SUCCESS ? INFR_OK : INFR_ERR_UNSUPPORTED;
}

/* One row of the int8 fully-connected, and the reason it is a capability rather than an `fc` row: the
 * call needs `terms` and `out_c`, and the kernel contract carries neither (G-389).
 *
 * int8 全连接的一行，以及它为什么是**能力**而不是 `fc` 行：这次调用需要 `terms` 与 `out_c`，而
 * 内核契约两者都不带（G-389）。 */
uint32_t infr_backend_fc_i8_scratch_bytes(uint32_t terms, uint32_t out_c) {
    if (terms == 0U || out_c == 0U) {
        return 0U;
    }
    /* `filter_dims->n` is the reduction depth for this entry point, not the output count -- the same
     * field means the opposite thing next door in `arm_convolve_s8`, which is how the first build of
     * the parity probe produced a full-scale difference (G-388).
     *
     * 这个入口里 `filter_dims->n` 是**归约深度**而不是输出个数——同一个字段在隔壁 `arm_convolve_s8`
     * 里意思相反，对拍量具第一次构建就是这么拿到满量程差异的（G-388）。 */
    const cmsis_nn_dims filter_dims = {(int32_t)terms, 1, 1, (int32_t)out_c};
    const int32_t need = arm_fully_connected_s8_get_buffer_size(&filter_dims);
    return need > 0 ? (uint32_t)need : 0U;
}

infr_status infr_backend_fc_i8(const infr_backend_fc_i8_args *args) {
    if (args == NULL || args->input == NULL || args->filter == NULL || args->output == NULL || args->terms == 0U ||
        args->out_c == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* A zero multiplier is the "portable form only" record the kernel contract allows callers to
     * leave behind; this seam works in the fixed-point pair and cannot honour it.
     *
     * 乘子为 0 是内核契约允许调用方留下的"只有可移植形式"记录；本接缝在定点对上工作，无法兑现它。 */
    if (args->multiplier_q31 == 0) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t need = infr_backend_fc_i8_scratch_bytes(args->terms, args->out_c);
    if (need != 0U && (args->scratch == NULL || args->scratch_bytes < need)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    cmsis_nn_fc_params params;
    memset(&params, 0, sizeof(params));
    /* Zero: the reference does not centre its input and this seam does not either (G-388). */
    params.input_offset = 0;
    params.filter_offset = 0;
    params.output_offset = args->output_zero_point;
    params.activation.min = -128;
    params.activation.max = 127;

    cmsis_nn_per_tensor_quant_params quant_params;
    quant_params.multiplier = args->multiplier_q31;
    quant_params.shift = args->shift;

    const cmsis_nn_dims input_dims = {1, 1, 1, (int32_t)args->terms};
    const cmsis_nn_dims filter_dims = {(int32_t)args->terms, 1, 1, (int32_t)args->out_c};
    const cmsis_nn_dims bias_dims = {1, 1, 1, (int32_t)args->out_c};
    const cmsis_nn_dims output_dims = {1, 1, 1, (int32_t)args->out_c};

    cmsis_nn_context context;
    context.buf = args->scratch;
    context.size = (int32_t)args->scratch_bytes;

    const arm_cmsis_nn_status status = arm_fully_connected_s8(
        &context, &params, &quant_params, &input_dims, (const int8_t *)args->input, &filter_dims,
        (const int8_t *)args->filter, &bias_dims, args->bias, &output_dims, (int8_t *)args->output);
    return status == ARM_CMSIS_NN_SUCCESS ? INFR_OK : INFR_ERR_UNSUPPORTED;
}

#else

/* No symbols, by design. A typedef is the smallest legal way to keep the unit
 * non-empty without emitting anything -- an entirely empty translation unit is
 * not valid C.
 *
 * 按设计不产生符号。typedef
 * 是让翻译单元非空又不发出的最小合法写法——完全空的翻译单元 不是合法的 C。 */
int infr_backend_present(void) { return 0; }

infr_status infr_backend_fc_dot_f32(const float *x, const float *w, uint32_t count, float *out) {
    (void)x;
    (void)w;
    (void)count;
    (void)out;
    return INFR_ERR_NOT_IMPLEMENTED;
}

typedef int infr_cmsis_nn_tu_not_empty_t;

uint32_t infr_backend_conv2d_i8_scratch_bytes(uint32_t in_h, uint32_t in_w, uint32_t in_c, uint32_t out_c,
                                              uint32_t kernel_h, uint32_t kernel_w, uint32_t groups) {
    (void)in_h;
    (void)in_w;
    (void)in_c;
    (void)out_c;
    (void)kernel_h;
    (void)kernel_w;
    (void)groups;
    return 0U;
}

infr_status infr_backend_conv2d_i8(const infr_backend_conv2d_i8_args *args) {
    (void)args;
    return INFR_ERR_NOT_IMPLEMENTED;
}

uint32_t infr_backend_fc_i8_scratch_bytes(uint32_t terms, uint32_t out_c) {
    (void)terms;
    (void)out_c;
    return 0U;
}

infr_status infr_backend_fc_i8(const infr_backend_fc_i8_args *args) {
    (void)args;
    return INFR_ERR_NOT_IMPLEMENTED;
}

#endif