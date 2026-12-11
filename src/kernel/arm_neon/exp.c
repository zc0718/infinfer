// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 natural exponential.
 * @brief [zh] fp32 自然指数的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

#define INFR_EXP_LOG2E 1.44269504088896341F
/* log2(e) as a pair: the float nearest to it plus the remainder. A single float cannot be more
 * accurate than its own rounding, and at |y| ~ 127 that rounding is 1.7e-6 relative in the result
 * (measured 2026-12-11), so the core takes both halves.
 *
 * log2(e) 用一对值：最接近它的 float 加上余量。单个 float 不可能比它自己的舍入更准，而在
 * |y| ~ 127 处那个舍入是结果上的 1.7e-6 相对误差（2026-12-11 实测），所以核收两半。 */
#define INFR_EXP_LOG2E_LO 1.92596298909109e-08F
/* The clamp is the range where `2^n` is a normal float: `exp(-87.3365)` is `FLT_MIN` and
 * `exp(88.7228)` is `FLT_MAX`. Below the low end the reference goes subnormal (down to 1e-45) and
 * this row stops at the smallest normal -- the difference is at most 1.2e-38 **absolute**, which
 * is under one step of any consumer's resolution; above the high end both are `+inf`.
 *
 * 夹取的范围是 `2^n` 仍是规格化 float 的区间：`exp(-87.3365)` 是 `FLT_MIN`，`exp(88.7228)`
 * 是 `FLT_MAX`。低于下界时参考走次正规（直到 1e-45），本行停在最小规格化数——差别**绝对**不
 * 超过 1.2e-38，比任何使用方的分辨率都小；高于上界时两边都是 `+inf`。 */
#define INFR_EXP_MIN (-87.3365478515625F)
#define INFR_EXP_MAX (88.72283935546875F)


infr_status infr_arm_neon_exp_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        const float *ip = in;
        float *op = out;
        const float32x4_t lo = vdupq_n_f32(INFR_EXP_MIN);
        const float32x4_t hi = vdupq_n_f32(INFR_EXP_MAX);
        const float32x4_t log2e = vdupq_n_f32(INFR_EXP_LOG2E);
        const float32x4_t log2e_lo = vdupq_n_f32(INFR_EXP_LOG2E_LO);

        for (; i + 4U <= element_count; i += 4U, ip += 4, op += 4) {
            const float32x4_t raw = vld1q_f32(ip);
            const float32x4_t x = vminq_f32(vmaxq_f32(raw, lo), hi);
            /* `vmaxq_f32` answers the non-NaN operand, so the clamp would turn a NaN into
             * `INFR_EXP_MIN` and hand back 0. The reference propagates the NaN (`expf(NaN)` is
             * NaN), so the lanes that are not equal to themselves get the input back.
             * `vmaxq_f32` 对 NaN 返回另一个操作数，所以夹取会把 NaN 变成 `INFR_EXP_MIN` 并
             * 返回 0。参考传播 NaN（`expf(NaN)` 是 NaN），所以"不等于自己"的车道换回输入。 */
            const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(raw, raw));
            vst1q_f32(op, vbslq_f32(is_nan, raw, infr_arm_neon_exp2_core(x, log2e, log2e_lo)));
        }
    }
    /* The tail is scalar and calls `expf`, so with `element_count < 4` this row is the reference.
     * 尾巴是标量且直接调 `expf`，所以 `element_count < 4` 时这一行就是参考实现本身。 */
    for (; i < element_count; ++i) {
        out[i] = expf(in[i]);
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
