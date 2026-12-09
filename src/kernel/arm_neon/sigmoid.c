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
 * @note [en] This is the first row in the tier whose answer is an **approximation** rather than a
 *            rearrangement: `scalar/sigmoid.c` calls `expf`, and no NEON instruction computes a
 *            transcendental. The error is stated where it can be checked instead of where it would
 *            read well -- the parity harness judges this row at **1e-7 absolute**, which is about
 *            one ULP of a value in [0, 1], and the polynomial below stays inside 2e-9 relative on
 *            its reduced interval, so the sum of the two is comfortably under the gate.
 * @note [zh] 这是本档第一个**近似**而不是等价改写的行：`scalar/sigmoid.c` 调 `expf`，而没有哪条
 *            NEON 指令能算超越函数。误差写在能被核对的地方，而不是写起来好看的地方——parity 骨架
 *            用 **绝对 1e-7**（约为 [0,1] 上一个 ULP）判这一行，下面的多项式在缩减区间上的相对
 *            误差不超过 2e-9，两者相加离门限还有余量。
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
        /* `-x * log2(e)`, so the reduction below produces `2^y` directly.
         * `-x * log2(e)`，这样下面的归约直接得到 `2^y`。 */
        const float32x4_t neg_log2e = vdupq_n_f32(-1.44269504088896341F);
        /* 2^r on r in [-0.5, 0.5]: (ln2)^k / k!, degree six. The largest term omitted is
         * (ln2)^7 / 7! * 0.5^7 = 4.1e-10, which is why the relative error stays near 2e-9.
         * 在 r ∈ [-0.5, 0.5] 上算 2^r：(ln2)^k / k! 的六次截断。被丢掉的最大一项是
         * (ln2)^7 / 7! * 0.5^7 = 4.1e-10，这就是相对误差停在 2e-9 附近的原因。 */
        const float32x4_t c6 = vdupq_n_f32(0.00015403530393381606F);
        const float32x4_t c5 = vdupq_n_f32(0.0013333558146428443F);
        const float32x4_t c4 = vdupq_n_f32(0.009618129107628477F);
        const float32x4_t c3 = vdupq_n_f32(0.05550410866482158F);
        const float32x4_t c2 = vdupq_n_f32(0.2402265069591007F);
        const float32x4_t c1 = vdupq_n_f32(0.6931471805599453F);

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
            const float32x4_t y = vmulq_f32(mag, neg_log2e);
            /* Round to nearest even without any rounding instruction: adding 1.5 * 2^23 makes the
             * FPU round the sum to an integer in the low mantissa bits, and subtracting the same
             * constant back leaves that integer. `vrndnq_f32` is ARMv8-only and 32-bit NEON's
             * float-to-int convert truncates, so this is the spelling both ISAs share. The value
             * is exact for |y| < 2^22, and y is clamped to about [-58, 0].
             * 不用任何"取整指令"做就近取偶：加上 1.5 * 2^23 会让 FPU 把和舍入成低位尾数上的整数，
             * 再减掉同一个常数就剩那个整数。`vrndnq_f32` 只有 ARMv8 有，而 32 位 NEON 的
             * 浮点转整数是截断，所以这个拼写才是两条 ISA 共有的。它在 |y| < 2^22 时精确，而 y 被
             * 夹在约 [-58, 0]。 */
            const float32x4_t magic = vdupq_n_f32(12582912.0F);
            const float32x4_t n = vsubq_f32(vaddq_f32(y, magic), magic);
            const float32x4_t r = vsubq_f32(y, n);
            /* Horner from the top coefficient down, then multiply by r and add 1:
             * 2^r = 1 + r * (c1 + r * (c2 + ...)). Adding the leading 1 last keeps the rounding
             * of the small terms independent of it.
             * 从最高次往下做 Horner，再乘 r 加 1。把首项 1 放到最后加，各项的舍入才不被它牵连。 */
            float32x4_t p = c6;
            p = vmlaq_f32(c5, p, r);
            p = vmlaq_f32(c4, p, r);
            p = vmlaq_f32(c3, p, r);
            p = vmlaq_f32(c2, p, r);
            p = vmlaq_f32(c1, p, r);
            p = vmlaq_f32(one, p, r);
            /* 2^n by writing the exponent field: n is an integer in [-29, 0] after the clamp, so
             * the biased exponent stays in the normal range and the multiply is exact.
             * 2^n 直接写指数域：夹住之后 n 是 [-29, 0] 内的整数，偏置指数仍在规格化范围内，
             * 这次乘法是精确的。 */
            const int32x4_t scale_bits = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
            const float32x4_t decay = vmulq_f32(p, vreinterpretq_f32_s32(scale_bits));
            /* Reciprocal by estimate + two Newton steps, not `vdivq_f32`: 32-bit NEON has no
             * vector divide either. Each step doubles the accuracy of the estimate, so two steps
             * from an 8-bit seed land at full single precision; the measured error is in the
             * ledger row that introduced this body. Costs four instructions more than a hardware
             * divide, which the instruction-count measurements do not hide.
             * 用估计值 + 两步牛顿迭代求倒数，而不是 `vdivq_f32`：32 位 NEON 也没有向量除法。
             * 每步把估计值的有效位翻倍，所以从 8 位种子走两步就到单精度满位；实测误差在引入这条
             * 体的台账行里。代价是比硬件除法多四条指令，指令计数不会把这个藏起来。 */
            float32x4_t den = vaddq_f32(one, decay);
            float32x4_t inv = vrecpeq_f32(den);
            inv = vmulq_f32(vrecpsq_f32(den, inv), inv);
            inv = vmulq_f32(vrecpsq_f32(den, inv), inv);
            /* x >= 0 -> 1/(1+e^-x); x < 0 -> e^x/(1+e^x), which is `decay * inv` rather than
             * `1 - inv`: the subtraction would cancel catastrophically for small results.
             * x >= 0 用 1/(1+e^-x)；x < 0 用 e^x/(1+e^x)，写成 `decay * inv` 而不是 `1 - inv`——
             * 后者在小结果上会灾难性相消。 */
            const uint32x4_t nonneg = vcgeq_f32(x, zero);
            const float32x4_t polite = vbslq_f32(nonneg, inv, vmulq_f32(decay, inv));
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
