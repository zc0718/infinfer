// Conan::ImportStart
#if defined(INFR_WITH_CMSIS_NN)
#include <math.h>

#include <arm_nnfunctions.h>

#include <infinfer/kernel/kernel.h>

#include "vendor_internal.h"
#endif
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] CMSIS-NN rows: only the cells whose signature is a plain element count.
 * @brief [zh] CMSIS-NN 的行：只收签名是纯元素计数的那些格。
 * @since 0.1.0
 */

/* Which CMSIS-NN functions can be a kernel row at all, and why the answer is so few.
 *
 * A kernel body here is `(inputs, outputs, element_count, quant)` -- **no shape** -- while most of
 * the vendor library is shape-driven (`arm_convolve_f32` wants `cmsis_nn_dims`, padding, stride,
 * dilation). A shape-driven function cannot be a row: it would have to be handed a shape the
 * contract deliberately does not carry, and inventing one inside the adapter is how a library ends
 * up with two truths about the same tensor. Those cells are reached through the capability API in
 * `<infinfer/runtime/backend.h>` instead.
 *
 * What survives the filter is the elementwise family, whose signature really is a count:
 * `arm_elementwise_add_f32` / `arm_elementwise_mul_f32` take two pointers, an output pointer, an
 * activation clamp and `block_size`. Those two are registered here, and nothing else is.
 *
 * The rows exist only while the vendor package was built **with its float path**: the declarations
 * live behind `ARM_NN_ENABLE_F32`, so registering without it would mean describing a body the
 * binary does not carry -- and a caller would get "not implemented" from a tier the matrix says is
 * done.
 *
 * 哪些 CMSIS-NN 函数有可能成为内核行，以及为什么答案这么少。
 *
 * 这里的核主体是 `(inputs, outputs, element_count, quant)`——**没有形状**——而厂商库的大部分是
 * 形状驱动的（`arm_convolve_f32` 要 `cmsis_nn_dims`、填充、步长、膨胀）。形状驱动的函数不能成为
 * 一行：它得被交给一个契约**故意不带**的形状，而在适配器里编一个出来，正是"同一个张量有两份
 * 真相"的来路。那些格改由 `<infinfer/runtime/backend.h>` 的能力接口回答。
 *
 * 通过筛选的是逐元素家族，它的签名真的就是一个计数：`arm_elementwise_add_f32` /
 * `arm_elementwise_mul_f32` 收两个指针、一个输出指针、一个激活钳位和 `block_size`。这里只登记
 * 这两个，别的都不登记。
 *
 * 只有当厂商包**带着 float 路径**构建时这些行才存在：声明藏在 `ARM_NN_ENABLE_F32` 后面，不带它
 * 就登记，等于描述一个二进制里没有的主体——而调用方会从矩阵声称 `done` 的那一档得到"未实现"。
 */

#if defined(INFR_WITH_CMSIS_NN) && defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32

/* The clamp is the identity. An FP32 elementwise add on this library's path has no activation of
 * its own -- `relu`/`relu6` are separate cells that a graph calls explicitly -- so the vendor's
 * saturating form is used with an infinite range rather than being told to skip clamping (it has
 * no such flag). That keeps the body identical to the scalar reference for every finite input.
 *
 * 钳位是恒等。本库路径上的 fp32 逐元素加法没有自己的激活——`relu`/`relu6` 是图层显式调用的独立
 * 格——所以厂商那个会饱和的形式用无穷区间调用，而不是让它跳过钳位（它没有这个标志）。于是对任何
 * 有限输入，这个主体与标量参考完全一致。
 */
infr_status infr_vendor_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_OK;
    }
    if (element_count > (uint32_t)INT32_MAX) {
        return INFR_ERR_UNSUPPORTED;
    }
    const arm_cmsis_nn_status status =
        arm_elementwise_add_f32((const float32_t *)inputs[0], (const float32_t *)inputs[1], (float32_t *)outputs[0],
                                -INFINITY, INFINITY, (int32_t)element_count);
    return status == ARM_CMSIS_NN_SUCCESS ? INFR_OK : INFR_ERR_UNSUPPORTED;
}

infr_status infr_vendor_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_OK;
    }
    if (element_count > (uint32_t)INT32_MAX) {
        return INFR_ERR_UNSUPPORTED;
    }
    const arm_cmsis_nn_status status =
        arm_elementwise_mul_f32((const float32_t *)inputs[0], (const float32_t *)inputs[1], (float32_t *)outputs[0],
                                -INFINITY, INFINITY, (int32_t)element_count);
    return status == ARM_CMSIS_NN_SUCCESS ? INFR_OK : INFR_ERR_UNSUPPORTED;
}

#endif
