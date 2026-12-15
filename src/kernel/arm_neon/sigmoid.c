// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 logistic sigmoid.
 * @brief [zh] fp32 logistic sigmoid 的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] `1 / (1 + exp(-x))` over four lanes, with a scalar tail.
 * @brief [zh] 四车道的 `1 / (1 + exp(-x))`，末端余数走标量。
 * @note [en] This row is an **approximation** rather than a rearrangement: `scalar/sigmoid.c` calls
 *            `expf`, and no NEON instruction computes a transcendental. The shared `exp2` core
 *            (degree nine with compensated range reduction) supplies `exp(-|x|)`; AArch64 finishes
 *            with a correctly rounded vector divide, while 32-bit NEON refines a reciprocal estimate
 *            with two Newton steps. The parity harness judges this row at **1e-7 absolute**;
 *            measured against the scalar row over its 577-value sweep the worst difference is
 *            2.98e-8, one ULP of a value in [0.25, 0.5).
 * @note [zh] 这一行是**近似**而不是等价改写：`scalar/sigmoid.c` 调 `expf`，而没有哪条 NEON
 *            指令能算超越函数。共享的 `exp2` 核（九次多项式 + 补偿式区间归约）给出 `exp(-|x|)`；
 *            AArch64 用正确舍入的向量除法收尾，32 位 NEON 用两次牛顿迭代精化倒数估计。parity
 *            骨架用 **绝对 1e-7** 判这一行；在它 577 个值的扫描上对标量行实测最差差 2.98e-8，
 *            即 [0.25, 0.5) 上一个 ULP。
 * @note [en] The input is clamped to [-40, 40] before the reduction. Beyond that the true sigmoid
 *            is within 4.3e-18 of 0 or 1 -- so the clamp costs nothing measurable -- and inside it
 *            the exponent reconstruction stays in the normal range (2^-58 is still normal float),
 *            which a denormal `2^n` would not.
 * @note [zh] 归约前先把输入夹到 [-40, 40]：超出这个范围真值与 0 或 1 相差不到 4.3e-18，夹住它不
 *            损失任何可测的精度；而在这个范围内指数重建始终落在规格化区（2^-58 仍是规格化 float），
 *            非规格化的 `2^n` 则不是。
 * @note [en] The tail is scalar and calls `expf`, so with `element_count < 4` this row is the
 *            reference. That is deliberate: a masked load would need a scratch buffer and would
 *            trade a branch for a copy.
 * @note [zh] 尾巴是标量且直接调 `expf`，所以 `element_count < 4` 时这一行就是参考实现本身。这是
 *            刻意的：掩码加载需要临时缓冲，用一个拷贝换掉一个分支。
 * @since 0.1.0
 */
infr_status infr_arm_neon_sigmoid_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        const float32x4_t one = vdupq_n_f32(1.0F);
        const float32x4_t lo = vdupq_n_f32(-40.0F);
        const float32x4_t hi = vdupq_n_f32(40.0F);
        /* `-log2(e)` as a pair, matching `exp` and `tanh`: the low half recovers the part of the
         * constant that the float high half rounds away.
         * `-log2(e)` 用一对值，与 `exp`、`tanh` 一致：低半找回 float 高半舍掉的常数余量。 */
        const float32x4_t neg_log2e = vdupq_n_f32(-1.44269504088896341F);
        const float32x4_t neg_log2e_lo = vdupq_n_f32(-1.92596298909109e-08F);
        const float32x4_t zero = vdupq_n_f32(0.0F);
        for (; i + 4U <= element_count; i += 4U, ip += 4, op += 4) {
            const float32x4_t raw = vld1q_f32(ip);
            const float32x4_t x = vminq_f32(vmaxq_f32(raw, lo), hi);
            /* The magnitude, so the exponential is always a decay and the denominator stays in
             * [1, 2]. Feeding a large positive exponent instead would put the *whole* result on
             * the accuracy of one near-2^n multiply.
             * 取绝对值，于是指数永远是衰减、分母落在 [1, 2]。若喂一个大的正指数，
             * 结果会整个压在 "接近 2^n 的一次乘法" 的精度上。 */
            const float32x4_t mag = vabsq_f32(x);
            /* The shared degree-nine core with compensated reduction, rather than a private
             * degree-six copy: the rounded product in the range reduction was the dominant error.
             * 共享的九次核带补偿式归约，而不是私有的六次拷贝：区间归约里的乘积舍入曾是主要误差。 */
            const float32x4_t decay = infr_arm_neon_exp2_core(mag, neg_log2e, neg_log2e_lo);
            const float32x4_t den = vaddq_f32(one, decay);
            const uint32x4_t nonneg = vcgeq_f32(x, zero);
            /* x >= 0 -> 1 / (1 + e^-x); x < 0 -> e^x / (1 + e^x). Select the numerator before the
             * divide, not `decay * inv` afterwards: the extra multiply would introduce a second
             * rounding, and `vdivq_f32` is correctly rounded on AArch64.
             * x >= 0 用 1 / (1 + e^-x)；x < 0 用 e^x / (1 + e^x)。在除法前选分子，
             * 而不是之后写 `decay * inv`：多一次乘法会引入第二次舍入，而 AArch64 的
             * `vdivq_f32` 是正确舍入的。 */
            const float32x4_t numerator = vbslq_f32(nonneg, one, decay);
#if defined(__aarch64__)
            const float32x4_t polite = vdivq_f32(numerator, den);
#else
            /* 32-bit NEON has no vector divide: refine the reciprocal estimate twice. */
            float32x4_t inv = vrecpeq_f32(den);
            inv = vmulq_f32(vrecpsq_f32(den, inv), inv);
            inv = vmulq_f32(vrecpsq_f32(den, inv), inv);
            const float32x4_t polite = vmulq_f32(numerator, inv);
#endif
            /* `vmaxq_f32`/`vminq_f32` answer the non-NaN operand for a NaN input, so the clamp
             * would turn a NaN into 20 and hand back a number. The reference propagates the NaN
             * (`1 / (1 + expf(NaN))` is NaN), so the lanes that are not equal to themselves get
             * the input back. NaN 的语义与参考一致：参考传播 NaN，所以把"不等于自己"的车道换回输入。 */
            const uint32x4_t ordered = vceqq_f32(raw, raw);
            vst1q_f32(op, vbslq_f32(ordered, polite, raw));
        }
        for (; i < element_count; ++i, ++ip, ++op) {
            *op = 1.0F / (1.0F + expf(-*ip));
        }
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
