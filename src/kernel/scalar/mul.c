// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar elementwise multiply: the reference for the `mul` cell.
 * @brief [zh] 标量逐元素乘法：`mul` 格的参考实现。
 * @since 0.1.0
 */

/* Two inputs, one output, `element_count` elements; input and output may alias.
 * `mul` is the first kernel MobileNetV3's squeeze-and-excite block cannot be built
 * without, and it is a kernel rather than a graph trick for the same reason `add` is:
 * the tier rows get to speed it up without the graph knowing.
 *
 * 两个输入、一个输出、`element_count` 个元素；输入输出可同一缓冲区。`mul` 是
 * MobileNetV3 的 squeeze-and-excite 块**绕不过去**的第一个内核，而它做成 kernel 而不是
 * 图层的小把戏，理由与 `add` 相同：各档可以各自加速，图层不必知道。 */

/**
 * @brief [en] y[i] = a[i] * b[i] over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 计算 y[i] = a[i] * b[i]。
 * @since 0.1.0
 */
infr_status infr_scalar_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const float *a;
    const float *b;
    float *y;
    uint32_t i;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const float *)inputs[0];
    b = (const float *)inputs[1];
    y = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        y[i] = a[i] * b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] Shared-record int8 multiply: `y[i] = requant((a[i] - z) * (b[i] - z))`.
 * @brief [zh] 共用记录的 int8 乘法：`y[i] = requant((a[i] - z) * (b[i] - z))`。
 * @note [en] The single `infr_quant` is the shared `(scale, zero_point)` of `a`, `b` and `y`, the
 *            same precondition `add`/`sub` state. The multiplier is the shared output step itself:
 *            `(s*(a-z)) * (s*(b-z)) / s = s*(a-z)*(b-z)`. A general three-record multiply is
 *            `infr_mul_i8_requant`, which the graph layer uses when the input steps differ.
 * @note [zh] 单份 `infr_quant` 是 `a`、`b`、`y` 共用的 `(scale, zero_point)`，与 `add`/`sub`
 *            同一条前提。乘子就是共用的输出步长本身：`(s*(a-z)) * (s*(b-z)) / s = s*(a-z)*(b-z)`。
 *            三份记录的通例是 `infr_mul_i8_requant`，输入步长不同时由图层调用它。
 * @since 0.1.0
 */
infr_status infr_scalar_mul_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    infr_quant ratio;
    int32_t zero_point;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR || !(quant->scale > 0.0F)) {
        return INFR_ERR_UNSUPPORTED;
    }
    ratio = *quant;
    infr_quant_set_requant(&ratio, (double)quant->scale);
    if (ratio.requant_multiplier_q31 == 0 && ratio.requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    zero_point = quant->zero_point;
    for (i = 0; i < element_count; ++i) {
        const int32_t product = ((int32_t)a[i] - zero_point) * ((int32_t)b[i] - zero_point);
        y[i] = infr_scalar_requantize_i32(product, &ratio);
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_mul_i8_requant` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_mul_i8_requant` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_mul_i8_requant(const int8_t *a, const int8_t *b, int8_t *y, uint32_t element_count,
                                const infr_quant *a_quant, const infr_quant *b_quant, const infr_quant *y_quant) {
    infr_quant out_quant;
    int32_t zero_a;
    int32_t zero_b;
    uint32_t i;

    if (a == NULL || b == NULL || y == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (a_quant == NULL || b_quant == NULL || y_quant == NULL) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (a_quant->kind != INFR_QUANT_PER_TENSOR || b_quant->kind != INFR_QUANT_PER_TENSOR ||
        y_quant->kind != INFR_QUANT_PER_TENSOR || !(y_quant->scale > 0.0F)) {
        /* A per-channel multiply needs one multiplier per channel, which is a different loop
         * over a different layout; refusing by name beats running the scalar arm and silently
         * using the first channel's step for all of them.
         *
         * 逐通道乘法需要每通道一个乘子，那是另一个布局上的另一个循环；按名字拒绝，好过跑标量分支
         * 却悄悄拿第一个通道的步长用于全部通道。 */
        return INFR_ERR_UNSUPPORTED;
    }
    out_quant = *y_quant;
    infr_quant_set_requant(&out_quant, ((double)a_quant->scale * (double)b_quant->scale) / (double)y_quant->scale);
    if (out_quant.requant_multiplier_q31 == 0 && out_quant.requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    zero_a = a_quant->zero_point;
    zero_b = b_quant->zero_point;
    for (i = 0; i < element_count; ++i) {
        const int32_t product = ((int32_t)a[i] - zero_a) * ((int32_t)b[i] - zero_b);
        y[i] = infr_scalar_requantize_i32(product, &out_quant);
    }
    return INFR_OK;
}
