// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar scaling: multiply a vector by one factor carried in a 1-element buffer.
 * @brief [zh] 标量缩放：把向量乘以一个由单元素缓冲区承载的因子。
 * @since 0.1.0
 */

/* Why the factor rides in `inputs[1][0]` instead of a function parameter: the kernel
 * contract is (inputs, outputs, length, quant) with no room for a scalar, and widening
 * it for one operator would change every tier's signature. A one-element input tensor
 * is the smallest thing that fits the existing contract, and it composes with the same
 * pointer-length rule everything else uses.
 *
 * 为什么因子放在 `inputs[1][0]` 而不是函数参数：kernel 契约是
 * （inputs, outputs, length, quant），没有标量的位置；为了一个算子去拓宽它，等于改
 * 所有档位的签名。单元素的输入张量是能塞进既有契约的最小表示，且与其它 kernel 一样
 * 遵守"指针 + 长度"这条规则。 */

/**
 * @brief [en] y[i] = a[i] * factor, where factor is `inputs[1][0]`.
 * @brief [zh] y[i] = a[i] * factor，其中 factor 取自 `inputs[1][0]`。
 * @note [en] The factor is read once, before the loop: a caller that aliases
 *            `inputs[1]` with part of `outputs[0]` still gets the value it passed in,
 *            not a value already overwritten by this call.
 * @note [zh] 因子在循环外只读一次：调用方即使让 `inputs[1]` 与 `outputs[0]` 部分重叠，
 *            读到的也是传入那一刻的值，而不是被本次调用覆盖后的值。
 * @since 0.1.0
 */
infr_status infr_scalar_scale_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const float *in;
    float *out;
    float factor;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const float *)inputs[0];
    out = (float *)outputs[0];
    factor = ((const float *)inputs[1])[0];

    for (i = 0; i < element_count; ++i) {
        out[i] = in[i] * factor;
    }
    return INFR_OK;
}

/**
 * @brief [en] Shared-record int8 scale: `y[i] = requant((a[i] - z) * (factor - z))`,
 *        where factor is `inputs[1][0]`.
 * @brief [zh] 共用记录的 int8 缩放：`y[i] = requant((a[i] - z) * (factor - z))`，
 *        其中 factor 取自 `inputs[1][0]`。
 * @note [en] Same shared `(scale, zero_point)` precondition and requantisation tail as
 *            `infr_scalar_mul_i8`. The factor byte is read once before the loop, so aliasing the
 *            factor with the vector or output is safe.
 * @note [zh] 与 `infr_scalar_mul_i8` 相同的前置条件（三张量共用一组 `(scale, zero_point)`）
 *            和同一条再量化尾部。因子字节在循环外只读一次，因此与向量或输出同区是安全的。
 * @since 0.1.0
 */
infr_status infr_scalar_scale_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const int8_t *in;
    int8_t *out;
    int8_t factor;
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
    in = (const int8_t *)inputs[0];
    factor = ((const int8_t *)inputs[1])[0];
    out = (int8_t *)outputs[0];
    zero_point = quant->zero_point;
    for (i = 0; i < element_count; ++i) {
        const int32_t product = ((int32_t)in[i] - zero_point) * ((int32_t)factor - zero_point);
        out[i] = infr_scalar_requantize_i32(product, &ratio);
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_scale_i8_requant` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_scale_i8_requant` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_scale_i8_requant(const int8_t *a, int8_t factor, int8_t *y, uint32_t element_count,
                                  const infr_quant *a_quant, const infr_quant *factor_quant,
                                  const infr_quant *y_quant) {
    infr_quant out_quant;
    int32_t zero_a;
    int32_t zero_factor;
    uint32_t i;

    if (a == NULL || y == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (a_quant == NULL || factor_quant == NULL || y_quant == NULL) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (a_quant->kind != INFR_QUANT_PER_TENSOR || factor_quant->kind != INFR_QUANT_PER_TENSOR ||
        y_quant->kind != INFR_QUANT_PER_TENSOR || !(y_quant->scale > 0.0F)) {
        return INFR_ERR_UNSUPPORTED;
    }
    out_quant = *y_quant;
    infr_quant_set_requant(&out_quant, ((double)a_quant->scale * (double)factor_quant->scale) / (double)y_quant->scale);
    if (out_quant.requant_multiplier_q31 == 0 && out_quant.requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    zero_a = a_quant->zero_point;
    zero_factor = factor_quant->zero_point;
    for (i = 0; i < element_count; ++i) {
        const int32_t product = ((int32_t)a[i] - zero_a) * ((int32_t)factor - zero_factor);
        y[i] = infr_scalar_requantize_i32(product, &out_quant);
    }
    return INFR_OK;
}
