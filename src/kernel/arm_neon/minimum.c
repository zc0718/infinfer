// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 elementwise minimum.
 * @brief [zh] fp32 逐元素取小的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] `min(a, b)` over four lanes, NaN-propagating like the scalar row.
 * @brief [zh] 四车道的 `min(a, b)`，NaN 传播与 scalar 行一致。
 * @note [en] Same shape as the `maximum` body: `vminq_f32` answers the non-NaN operand, and the
 *            reference has to answer the NaN.
 * @note [zh] 与 `maximum` 体同形：`vminq_f32` 会返回非 NaN 的那个操作数，而参考要的是 NaN。
 * @since 0.1.0
 */
infr_status infr_arm_neon_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        const float32x4_t va = vld1q_f32(a + i);
        const float32x4_t vb = vld1q_f32(b + i);
        float32x4_t r = vminq_f32(va, vb);
        r = vbslq_f32(vmvnq_u32(vceqq_f32(va, va)), va, r);
        r = vbslq_f32(vmvnq_u32(vceqq_f32(vb, vb)), vb, r);
        vst1q_f32(y + i, r);
    }
    for (; i < element_count; ++i) {
        const float x = a[i];
        const float z = b[i];
        y[i] = x != x ? x : (z != z ? z : (x <= z ? x : z));
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
