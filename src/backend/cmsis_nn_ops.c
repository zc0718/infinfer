// Conan::ImportStart
#include <infinfer/runtime/backend.h>
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] The vendor backend's int8 capabilities: one convolution entry point that serves both
 * the dense and the depthwise form, plus the fully-connected row.
 * @brief [zh] 厂商后端的 int8 能力：一个同时服务稠密与深卷积的入口，加上全连接的一行。
 * @note [en] A separate translation unit from `cmsis_nn.c` on purpose. These bodies call vendor
 * functions and therefore need the vendor's declarations to compile; the marker unit needs none, so
 * keeping them apart is what lets the vendor gate check "the option switches the backend on" on a
 * machine without the package (S2.4). The cost is honest: this unit is only compiled where the
 * headers exist, and the build that has the package is what proves it (S2.5).
 * @note [zh] 与 `cmsis_nn.c` 分开的翻译单元，理由是刻意的。这些主体会调厂商函数、因此编译需要厂商
 * 声明；标记单元一条都不需要，所以把它们分开，才能让厂商门禁在没有那个包的机器上检查"选项把后端
 * 打开了"（S2.4）。代价是诚实的：本单元只在有头文件的地方编译，而真正带包的构建才是对它的证明
 * （S2.5）。
 * @since 0.1.0
 */

#if defined(INFR_WITH_CMSIS_NN)
#include <math.h>
#include <string.h>

#include <arm_nnfunctions.h>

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
/**
 * @brief [en] Implements the public `infr_backend_conv2d_i8_scratch_bytes` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_i8_scratch_bytes` API。
 * @since 0.1.0
 * @attacher
 */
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
         * full-scale difference, not a tolerance question.
         *
         * 深卷积：同一块缓冲，外加重述滤波的空间。参考保持 `[out_c][kh][kw][in_c / groups]`，深卷积时
         * 是每个（通道, 位置）一个 tap，而厂商体读 `[kh][kw][C]`——所以滤波要穿过这块缓冲重排，而不是
         * 原样交出去。实测：共用那批字节是满量程差异，不是容差问题。 */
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

/**
 * @brief [en] Implements the public `infr_backend_conv2d_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_i8` API。
 * @since 0.1.0
 * @attacher
 */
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
         * `arm_depthwise_conv_s8_opt`, whose sizing unit needs an MVE-only symbol.
         *
         * 深卷积。厂商体把滤波读成 `[kh][kw][C]`，所以先把它重述到调用方缓冲的尾部；定尺寸查询
         * 算过这个尾部，这正是 out_c != in_c 的深卷积走不到这里的原因（查询返回 0，调用方落回）。
         *
         * 3x3 体由厂商 wrapper 的同一条规则选出——`ch_mult == 1`、单批、方形 dilation、3x3、
         * 填充至多 1。在这里复述规则而不链 wrapper 是链接事实而非偏好：wrapper 会拉进
         * `arm_depthwise_conv_s8_opt`，而它的定尺寸件要一个 MVE-only 符号。 */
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
 * call needs `terms` and `out_c`, and the kernel contract carries neither.
 *
 * int8 全连接的一行，以及它为什么是**能力**而不是 `fc` 行：这次调用需要 `terms` 与 `out_c`，而
 * 内核契约两者都不带。 */
/**
 * @brief [en] Implements the public `infr_backend_fc_i8_scratch_bytes` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_i8_scratch_bytes` API。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_backend_fc_i8_scratch_bytes(uint32_t terms, uint32_t out_c) {
    if (terms == 0U || out_c == 0U) {
        return 0U;
    }
    /* `filter_dims->n` is the reduction depth for this entry point, not the output count -- the same
     * field means the opposite thing next door in `arm_convolve_s8`, which is how the first build of
     * the parity probe produced a full-scale difference.
     *
     * 这个入口里 `filter_dims->n` 是**归约深度**而不是输出个数——同一个字段在隔壁 `arm_convolve_s8`
     * 里意思相反，对拍量具第一次构建就是这么拿到满量程差异的。 */
    const cmsis_nn_dims filter_dims = {(int32_t)terms, 1, 1, (int32_t)out_c};
    const int32_t need = arm_fully_connected_s8_get_buffer_size(&filter_dims);
    return need > 0 ? (uint32_t)need : 0U;
}

/**
 * @brief [en] Implements the public `infr_backend_fc_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_i8` API。
 * @since 0.1.0
 * @attacher
 */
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
    /* Zero: the reference does not centre its input and this seam does not either. */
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

/* Without the package the capabilities report "not implemented" instead of vanishing: the runtime
 * calls them unconditionally and a missing symbol is a link error, not a fallback.
 *
 * 没有包时能力报"未实现"而不是消失：运行时无条件调用它们，缺符号是链接错误，不是回落。 */

/* The int8 seam has one owner, and when XNNPACK is compiled in it is XNNPACK's: `xnnpack_ops.c`
 * defines the convolution and the fully-connected for the SoC side, so defining them here as well
 * would be a duplicate at link time. Everything float stays here unconditionally because XNNPACK
 * never defines it.
 *
 * int8 接缝只有一个主人，而编进 XNNPACK 时主人是 XNNPACK：`xnnpack_ops.c` 为 SoC 一侧定义了卷积与
 * 全连接，这里再定义一遍就是链接期的重复。float 的一切都不在此列，因为 XNNPACK 从不定义它。 */
#if !defined(INFR_WITH_XNNPACK)
/**
 * @brief [en] Implements the public `infr_backend_conv2d_i8_scratch_bytes` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_i8_scratch_bytes` API。
 * @since 0.1.0
 * @attacher
 */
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

/**
 * @brief [en] Implements the public `infr_backend_conv2d_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_i8` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_conv2d_i8(const infr_backend_conv2d_i8_args *args) {
    (void)args;
    return INFR_ERR_NOT_IMPLEMENTED;
}

/**
 * @brief [en] Implements the public `infr_backend_fc_i8_scratch_bytes` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_i8_scratch_bytes` API。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_backend_fc_i8_scratch_bytes(uint32_t terms, uint32_t out_c) {
    (void)terms;
    (void)out_c;
    return 0U;
}

/**
 * @brief [en] Implements the public `infr_backend_fc_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_i8` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_fc_i8(const infr_backend_fc_i8_args *args) {
    (void)args;
    return INFR_ERR_NOT_IMPLEMENTED;
}
#endif


#endif
