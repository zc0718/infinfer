// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 elementwise quotient.
 * @brief [zh] fp32 逐元素除法的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] `a / b` over four lanes, IEEE semantics on both ISAs.
 * @brief [zh] 四车道的 `a / b`，两条 ISA 上都是 IEEE 语义。
 * @note [en] aarch64 has `vdivq_f32` and uses it: it is correctly rounded, so the parity test can
 *            compare bits. **32-bit NEON has no vector divide**, and the reciprocal-plus-Newton
 *            spelling is not an option here the way it is for `sigmoid`: IEEE division has to
 *            answer `a/0 = ±inf` and `0/0 = NaN`, and a reciprocal estimate answers `inf * 0` =
 *            NaN for the first case. Patching those lanes costs more than the loop it replaces, so
 *            the 32-bit path stays scalar. That is a measured decision, not an oversight: the
 *            ARMv7 row is `sigmoid`'s shape (never divides) while this one does.
 * @note [zh] aarch64 有 `vdivq_f32`，用它：它是正确舍入的，parity 测试因此可以比位。
 *            **32 位 NEON 没有向量除法**，而"倒数 + 牛顿"在这里不像 `sigmoid` 那样可用：
 *            IEEE 除法必须回答 `a/0 = ±inf` 与 `0/0 = NaN`，而倒数估计对被除数为 0 的情形
 *            给出 `inf * 0` = NaN。补这些车道比它替换掉的循环还贵，所以 32 位路径保持标量。
 *            这是量过的决定，不是遗漏：ARMv7 那行的形状属于 `sigmoid`（从不做除法），
 *            这一行做。
 * @since 0.1.0
 */
infr_status infr_arm_neon_div_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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

#if defined(__aarch64__)
    for (; i + 4U <= element_count; i += 4U) {
        vst1q_f32(y + i, vdivq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
#endif
    for (; i < element_count; ++i) {
        y[i] = a[i] / b[i];
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
