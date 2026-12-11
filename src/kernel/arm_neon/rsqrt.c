// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 reciprocal square root.
 * @brief [zh] fp32 倒数平方根的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] `1 / sqrt(x)` over four lanes by estimate plus two Newton steps.
 * @brief [zh] 四车道的 `1 / sqrt(x)`，用估计值 + 两步牛顿迭代。
 * @note [en] `vrsqrteq_f32` seeds with about eight correct bits and each `vrsqrtsq_f32` step
 *            doubles them, so two steps land within a couple of ulp -- the parity test judges this
 *            row at a relative gate rather than bitwise, and the gate is chosen from that number,
 *            not the other way round.
 * @note [zh] `vrsqrteq_f32` 给约八位正确位，每步 `vrsqrtsq_f32` 把它翻倍，所以两步后落在
 *            几个 ulp 之内——parity 测试对这条用相对门限而不是逐位，门限是按这个数定的，
 *            不是反过来。
 * @note [en] `x == 0` is special-cased: the estimate is already `+inf`, and `vrsqrts(0 * inf, inf)`
 *            is NaN, so the Newton steps would turn the correct answer into a NaN. The reference
 *            is `1 / sqrtf(0)` = `+inf`.
 * @note [zh] `x == 0` 单独处理：估计值本身就是 `+inf`，而 `vrsqrts(0 * inf, inf)` 是 NaN，牛顿
 *            步会把正确答案变成 NaN。参考是 `1 / sqrtf(0)` = `+inf`。
 * @since 0.1.0
 */
infr_status infr_arm_neon_rsqrt_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const float *in;
    float *out;
    uint32_t i = 0U;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const float *)inputs[0];
    out = (float *)outputs[0];

    {
        const float32x4_t zero = vdupq_n_f32(0.0F);
        const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000U);
        for (; i + 4U <= element_count; i += 4U) {
            const float32x4_t v = vld1q_f32(in + i);
            float32x4_t est = vrsqrteq_f32(v);
            est = vmulq_f32(vrsqrtsq_f32(vmulq_f32(v, est), est), est);
            est = vmulq_f32(vrsqrtsq_f32(vmulq_f32(v, est), est), est);
            /* The two corrections above are what turns the 8-bit estimate into full precision;
             * the zero lanes are restored afterwards instead of being branched around. The
             * infinity carries the **sign of the zero**: `1 / sqrtf(-0.0)` is `-inf` in the
             * reference, and a bare `+inf` select answers `+inf` (measured 2026-12-11, the only
             * value in the corpus where the two rows disagreed).
             * 上面两次修正是把 8 位估计提到满精度的部分；零车道在之后恢复，而不是用分支绕开。
             * 这个无穷带上**零的符号**：参考里 `1 / sqrtf(-0.0)` 是 `-inf`，而只选 `+inf` 会答
             * `+inf`（2026-12-11 实测，是语料里唯一两行不一致的值）。 */
            const uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(v), vdupq_n_u32(0x80000000U));
            vst1q_f32(out + i, vbslq_f32(vceqq_f32(v, zero), vreinterpretq_f32_u32(vorrq_u32(sign, inf_bits)), est));
        }
    }
    for (; i < element_count; ++i) {
        out[i] = 1.0F / sqrtf(in[i]);
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
