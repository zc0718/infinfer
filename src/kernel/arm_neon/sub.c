// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 elementwise difference.
 * @brief [zh] fp32 逐元素减法的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] `a - b` over four lanes.
 * @brief [zh] 四车道的 `a - b`。
 * @note [en] Bitwise equal to the scalar row, tail included: IEEE subtraction is exact per lane,
 *            so there is no window to argue about -- the parity test compares bits.
 * @note [zh] 与 scalar 行逐位相同，尾巴也算：IEEE 减法逐车道精确，没有窗口可争——parity 测试
 *            比的是位。
 * @since 0.1.0
 */
infr_status infr_arm_neon_sub_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const float *a;
    const float *b;
    float *y;
    uint32_t i = 0U;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const float *)inputs[0];
    b = (const float *)inputs[1];
    y = (float *)outputs[0];

    for (; i + 4U <= element_count; i += 4U) {
        vst1q_f32(y + i, vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < element_count; ++i) {
        y[i] = a[i] - b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 subtract with shared zero point, saturating at both ends.
 * @brief [zh] int8 减法，带共用零点，两端饱和。
 * @since 0.1.0
 */
infr_status infr_arm_neon_sub_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    int16x8_t zero_point;
    uint32_t i = 0U;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    zero_point = vdupq_n_s16((int16_t)quant->zero_point);
    {
        const int8_t *ap = a;
        const int8_t *bp = b;
        int8_t *yp = y;
        for (; i + 8U <= element_count; i += 8U, ap += 8, bp += 8, yp += 8) {
            vst1_s8(yp, vqmovn_s16(vaddq_s16(vsubl_s8(vld1_s8(ap), vld1_s8(bp)), zero_point)));
        }
        for (; i < element_count; ++i, ++ap, ++bp, ++yp) {
            int32_t difference = (int32_t)*ap - (int32_t)*bp + quant->zero_point;
            if (difference > 127) {
                difference = 127;
            } else if (difference < -128) {
                difference = -128;
            }
            *yp = (int8_t)difference;
        }
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
