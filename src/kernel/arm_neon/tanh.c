// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 hyperbolic tangent.
 * @brief [zh] fp32 双曲正切的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/* `tanh(x) = sign(x) * (1 - e) / (1 + e)` with `e = exp(-2|x|)`, so the exponent is always a
 * decay in [0, 1] and the division never sees a value that could overflow. The division is the
 * same estimate-plus-Newton pair the sigmoid row uses: 32-bit NEON has no vector divide, and
 * keeping one spelling means both ISAs compile the same source.
 *
 * `tanh(x) = sign(x) * (1 - e) / (1 + e)`，其中 `e = exp(-2|x|)`：指数永远是 [0, 1] 内的衰减，
 * 除法因此见不到会溢出的值。除法用与 sigmoid 行相同的一对"估计 + 牛顿"：32 位 NEON 没有向量
 * 除法，保持一种拼写意味着两条 ISA 编同一份源码。
 */
infr_status infr_arm_neon_tanh_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        /* `|x|` is clamped at 10.4, i.e. `2|x| * log2(e) = 30`: there `e < 1e-9`, so `tanh` is 1
         * to within 2e-9 -- two orders under the 1e-7 gate -- and `round(y)` stays inside
         * [-126, 0]. The first spelling clamped the exponent at -18, which leaves `e = 3.8e-6`
         * and a **7.6e-6** error at the saturation point (measured 2026-12-11; it is the one
         * number the parity test would have caught). Clamping the input rather than the exponent
         * keeps the product's error compensation inside the core working on the clamped value.
         *
         * `|x|` 夹在 10.4，即 `2|x| * log2(e) = 30`：那里 `e < 1e-9`，`tanh` 与 1 的差在
         * 2e-9 以内——比 1e-7 的门限小两个数量级——同时 `round(y)` 留在 [-126, 0]。最初的写法
         * 把指数夹在 -18，那里 `e = 3.8e-6`、饱和点上的误差是 **7.6e-6**（2026-12-11 实测；
         * 正是 parity 测试会抓到的那个数）。夹输入而不是夹指数，是为了让核里的乘积误差补偿
         * 作用在夹过之后的值上。 */
        const float32x4_t mag_hi = vdupq_n_f32(10.4F);
        const float32x4_t neg_two_log2e = vdupq_n_f32(-2.88539008177792677F);
        /* The same pair, doubled and negated: `-2 * log2(e)` split at its float rounding.
         * 同一对值取负加倍：按 float 舍入点切开的 `-2 * log2(e)`。 */
        const float32x4_t neg_two_log2e_lo = vdupq_n_f32(-3.85192597818218e-08F);
        const float32x4_t zero = vdupq_n_f32(0.0F);

        for (; i + 4U <= element_count; i += 4U, ip += 4, op += 4) {
            const float32x4_t raw = vld1q_f32(ip);
            const float32x4_t mag = vabsq_f32(raw);
            const float32x4_t e = infr_arm_neon_exp2_core(vminq_f32(mag, mag_hi), neg_two_log2e, neg_two_log2e_lo);
            const float32x4_t num = vsubq_f32(one, e);
            const float32x4_t den = vaddq_f32(one, e);
            /* aarch64 divides; 32-bit NEON multiplies by a reciprocal refined twice, because it
             * has no `vdivq_f32`.
             * aarch64 直接除；32 位 NEON 乘以经两次精化的倒数，因为它没有 `vdivq_f32`。 */
#if defined(__aarch64__)
            float32x4_t mag_out = vdivq_f32(num, den);
#else
            float32x4_t inv = vrecpeq_f32(den);
            inv = vmulq_f32(vrecpsq_f32(den, inv), inv);
            inv = vmulq_f32(vrecpsq_f32(den, inv), inv);
            float32x4_t mag_out = vmulq_f32(num, inv);
#endif
            /* The sign comes from the input, and the zero lanes keep it: `tanh(-0.0)` is -0.0.
             * 符号取自输入，零车道也保留它：`tanh(-0.0)` 是 -0.0。 */
            const uint32x4_t negative = vcltq_f32(raw, zero);
            mag_out = vbslq_f32(negative, vnegq_f32(mag_out), mag_out);
            /* NaN in, NaN out: `vabsq_f32` would otherwise hand the clamp a number.
             * NaN 进 NaN 出：否则 `vabsq_f32` 交给夹取的是一个数。 */
            const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(raw, raw));
            vst1q_f32(op, vbslq_f32(is_nan, raw, mag_out));
        }
    }
    for (; i < element_count; ++i) {
        out[i] = tanhf(in[i]);
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
