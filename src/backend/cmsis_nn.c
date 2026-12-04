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
                                              uint32_t kernel_h, uint32_t kernel_w) {
    if (in_h == 0U || in_w == 0U || in_c == 0U || out_c == 0U || kernel_h == 0U || kernel_w == 0U) {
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
    return (out_c * 2U * (uint32_t)sizeof(int32_t)) + vendor_bytes;
}

infr_status infr_backend_conv2d_i8(const infr_backend_conv2d_i8_args *args) {
    if (args == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t need = infr_backend_conv2d_i8_scratch_bytes(args->in_h, args->in_w, args->in_c, args->out_c,
                                                               args->kernel_h, args->kernel_w);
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

    cmsis_nn_per_channel_quant_params quant_params;
    quant_params.multiplier = multipliers;
    quant_params.shift = shifts;

    const cmsis_nn_dims input_dims = {1, (int32_t)args->in_h, (int32_t)args->in_w, (int32_t)args->in_c};
    const cmsis_nn_dims filter_dims = {(int32_t)args->out_c, (int32_t)args->kernel_h, (int32_t)args->kernel_w,
                                       (int32_t)args->in_c};
    const cmsis_nn_dims bias_dims = {1, 1, 1, (int32_t)args->out_c};
    /* `upscale_dims` is the 8.0 addition: NULL means "do not upscale", and the
   * implementation only reads the pointer when it is non-null.
   *
   * `upscale_dims` 是 8.0 新增的：NULL 表示"不放大"，实现只在指针非空时读它。
   */
    const cmsis_nn_dims output_dims = {1, (int32_t)args->out_h, (int32_t)args->out_w, (int32_t)args->out_c};
    cmsis_nn_context context;
    context.buf = vendor_scratch;
    context.size = (int32_t)(args->scratch_bytes - (args->out_c * 2U * (uint32_t)sizeof(int32_t)));

    const arm_cmsis_nn_status status = arm_convolve_s8(
        &context, &conv, &quant_params, &input_dims, (const int8_t *)args->input, &filter_dims,
        (const int8_t *)args->filter, &bias_dims, args->bias, NULL, &output_dims, (int8_t *)args->output);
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
                                              uint32_t kernel_h, uint32_t kernel_w) {
    (void)in_h;
    (void)in_w;
    (void)in_c;
    (void)out_c;
    (void)kernel_h;
    (void)kernel_w;
    return 0U;
}

infr_status infr_backend_conv2d_i8(const infr_backend_conv2d_i8_args *args) {
    (void)args;
    return INFR_ERR_NOT_IMPLEMENTED;
}

#endif