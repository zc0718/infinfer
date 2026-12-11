// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 elementwise maximum.
 * @brief [zh] fp32 逐元素取大的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] `max(a, b)` over four lanes, NaN-propagating like the scalar row.
 * @brief [zh] 四车道的 `max(a, b)`，NaN 传播与 scalar 行一致。
 * @note [en] `vmaxq_f32` answers the non-NaN operand, but the reference propagates: a NaN in
 *            either input must come out as that NaN. The two selects below are what the scalar
 *            row writes out longhand for the same reason.
 * @note [zh] `vmaxq_f32` 会返回非 NaN 的那个操作数，而参考是**传播**：任一侧是 NaN，结果就是
 *            那个 NaN。下面两次 select 正是 scalar 行把同一件事写开的样子。
 * @since 0.1.0
 */
infr_status infr_arm_neon_maximum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        float32x4_t r = vmaxq_f32(va, vb);
        r = vbslq_f32(vmvnq_u32(vceqq_f32(va, va)), va, r);
        r = vbslq_f32(vmvnq_u32(vceqq_f32(vb, vb)), vb, r);
        vst1q_f32(y + i, r);
    }
    for (; i < element_count; ++i) {
        const float x = a[i];
        const float z = b[i];
        y[i] = x != x ? x : (z != z ? z : (x >= z ? x : z));
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
