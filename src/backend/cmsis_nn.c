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
 * switched-off backend. The vendor check asserts that the archive contains none of
 * this file's symbols when the option is off; if the file defined anything
 * unconditionally, that assertion would pass while the object still carried
 *            code -- a check that cannot fail is worse than no check.
 * @note [zh] 关闭状态下为什么应该是一个空翻译单元。厂商检查断言：选项关闭时归档里不含本文件的任何符号；
 *            如果本文件无条件定义了任何东西，这条断言会通过而目标文件里其实带着代码——
 *            一条不可能失败的自检比没有自检更糟。
 * @note [en] What is deliberately absent: there are no kernel bodies here yet.
 * Registering rows at `INFR_TIER_VENDOR` without the vendor library would mean
 * claiming a cell the matrix has not declared, and the registry check refuses an
 * orphan row -- correctly. So this increment delivers the slot and its proof;
 * the bodies arrive with the dependency, and that dependency belongs to the
 * first page of the task guides.
 * @note [zh] 这里**故意**还没有内核实现体。在没有厂商库的情况下就向
 * `INFR_TIER_VENDOR` 登记 行，等于声称一个矩阵并未声明的格子，而
 * 注册表检查会拒绝孤立行——那是对的。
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

/**
 * @brief [en] Implements the public `infr_backend_present` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_present` API。
 * @since 0.1.0
 * @attacher
 */
int infr_backend_present(void) { return 1; }

#if defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32
/**
 * @brief [en] Implements the public `infr_backend_fc_dot_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_dot_f32` API。
 * @since 0.1.0
 * @attacher
 */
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
/**
 * @brief [en] Implements the public `infr_backend_fc_dot_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_dot_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_fc_dot_f32(const float *x, const float *w, uint32_t count, float *out) {
    (void)x;
    (void)w;
    (void)count;
    (void)out;
    /* The vendor package was built without its float path (ARM_NN_ENABLE_F32). */
    return INFR_ERR_NOT_IMPLEMENTED;
}
#endif

#else

/* No vendor symbols, by design: the marker reports "no backend" and the float capability says so
 * in its status. The int8 capabilities live in `cmsis_nn_ops.c`, a separate translation unit, so
 * that this one compiles with nothing but a stub header -- which is what lets the vendor gate prove
 * "the option is on and the marker exists" on a machine that does not have the package.
 *
 * 按设计不产生厂商符号：标记如实报告"没有后端"，浮点能力在状态里说清楚。int8 的能力住在
 * `cmsis_nn_ops.c` 这个**独立翻译单元**里，于是本单元只要一个桩头文件就能编译——这正是厂商门禁
 * 能在没有那个包的机器上证明"选项打开、标记存在"的原因。 */
/**
 * @brief [en] Implements the public `infr_backend_present` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_present` API。
 * @since 0.1.0
 * @attacher
 */
int infr_backend_present(void) { return 0; }

/**
 * @brief [en] Implements the public `infr_backend_fc_dot_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_dot_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_fc_dot_f32(const float *x, const float *w, uint32_t count, float *out) {
    (void)x;
    (void)w;
    (void)count;
    (void)out;
    return INFR_ERR_NOT_IMPLEMENTED;
}

#endif
