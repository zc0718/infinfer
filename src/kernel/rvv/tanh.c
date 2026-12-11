// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of fp32 hyperbolic tangent.
 * @brief [zh] fp32 双曲正切 的 RVV 实现。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>


/**
 * @brief [en] `2^(x*k)` on one vector block, the ported ARM core.
 * @brief [zh] 一个向量块上的 `2^(x*k)`，从 ARM 体搬过来的核。
 * @note [en] The polynomial is the ARM row's degree-nine Maclaurin series in (ln2)^k/k!, and the
 *            reduction carries the same two corrections: `fma(x, k_hi, -y)` for what the product
 *            rounded away, and `x * k_lo` for what the float constant dropped. Those two are why
 *            the ARM row reaches 1.07e-7 relative instead of 1.2e-6, and the same arithmetic is
 *            repeated here rather than simplified -- a second spelling of the reduction is a
 *            second error budget.
 * @note [zh] 多项式是 ARM 行的九次 Maclaurin 级数（(ln2)^k/k!），归约带同样两次修正：
 *            `fma(x, k_hi, -y)` 找回乘积舍掉的部分，`x * k_lo` 找回 float 常数丢掉的那截。正
 *            是这两处让 ARM 行做到 1.07e-7 相对而不是 1.2e-6；这里原样重复而不是化简——归约的
 *            第二种写法就是第二份误差预算。
 * @since 0.1.0
 */
static vfloat32m8_t exp2_core(vfloat32m8_t x, float k_hi, float k_lo, size_t vl) {
    const vfloat32m8_t one = __riscv_vfmv_v_f_f32m8(1.0F, vl);
    const vfloat32m8_t y = __riscv_vfmul_vf_f32m8(x, k_hi, vl);
    /* `vfnmsac(y, k_hi, x)` is `y - k_hi*x` with the product taken at full width, i.e. minus the
     * product's own rounding error; `x * k_lo` then adds back the part of the constant the float
     * dropped. Two corrections, exactly as on ARM.
     * `vfnmsac(y, k_hi, x)` 就是"全宽乘积意义下的 `y - k_hi*x`"，即乘积误差的相反数；
     * `x * k_lo` 再补回 float 常数丢掉的那截。两次修正，与 ARM 完全一致。 */
    const vfloat32m8_t err =
        __riscv_vfmacc_vf_f32m8(__riscv_vfneg_v_f32m8(__riscv_vfnmsac_vf_f32m8(y, k_hi, x, vl), vl), k_lo, x, vl);
    const vfloat32m8_t n = __riscv_vfcvt_f_x_v_f32m8(__riscv_vfcvt_x_f_v_i32m8(y, vl), vl);
    const vfloat32m8_t r = __riscv_vfadd_vv_f32m8(__riscv_vfsub_vv_f32m8(y, n, vl), err, vl);
    vfloat32m8_t p = __riscv_vfmv_v_f_f32m8(9.106921646765584e-07F, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(1.3215486790144309e-06F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(1.5252733804059841e-05F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.00015403530393381606F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.0013333558146428443F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.009618129107628477F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.05550410866482158F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.2402265069591007F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.6931471805599453F, vl), r, p, vl);
    /* Every Horner step is `p = c_k + p*r`, so each coefficient enters as the **accumulator** and
     * the multiply is `r*p`: `vfmacc_vv(c_vec, r, p)`. Writing it as `vfmacc_vf(p, c, r)` -- acc =
     * `p`, addend `c*r` -- is a different polynomial and answered 9.998 instead of 5.658 at
     * x=1.733 (found by the k3 chain as cell 15, 2026-12-11).
     * 每一步 Horner 都是 `p = c_k + p*r`，所以每个系数都要当**累加器**、乘法是 `r*p`：
     * `vfmacc_vv(c_vec, r, p)`。写成 `vfmacc_vf(p, c, r)`（累加器是 `p`、加的是 `c*r`）是
     * 另一个多项式，在 x=1.733 上答 9.998 而不是 5.658（2026-12-11 由 k3 第 15 格抓到）。 */
    p = __riscv_vfmacc_vv_f32m8(one, p, r, vl);
    {
        const vint32m8_t biased = __riscv_vadd_vx_i32m8(__riscv_vfcvt_x_f_v_i32m8(n, vl), 127, vl);
        const vfloat32m8_t scale = __riscv_vreinterpret_v_i32m8_f32m8(__riscv_vsll_vx_i32m8(biased, 23, vl));
        return __riscv_vfmul_vv_f32m8(p, scale, vl);
    }
}

/**
 * @brief [en] `tanh(x)` over vector blocks by `sign(x) * (1 - e) / (1 + e)`.
 * @brief [zh] 按向量块用 `sign(x) * (1 - e) / (1 + e)` 算 `tanh(x)`。
 * @note [en] `e = exp(-2|x|)` stays in [0, 1], so the division never sees a value that could
 *            overflow. `|x|` is clamped at 10.4 (`2|x|log2e = 30`), where the true `tanh` is 1 to
 *            within 2e-9 -- the same clamp the ARM row measured its way to.
 * @note [zh] `e = exp(-2|x|)` 落在 [0, 1]，除法因此见不到会溢出的值。`|x|` 夹在 10.4
 *            （`2|x|log2e = 30`），那里真 `tanh` 与 1 的差在 2e-9 以内——与 ARM 行量出来的是
 *            同一个夹取值。
 * @since 0.1.0
 */
infr_status infr_rvv_tanh_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant) {
    const float *in;
    float *out;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_OK;
    }
    in = (const float *)inputs[0];
    out = (float *)outputs[0];

    {
        size_t remaining = (size_t)element_count;
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        while (remaining >= vl) {
            const vfloat32m8_t raw = __riscv_vle32_v_f32m8(&in[i], vl);
            const vfloat32m8_t mag = __riscv_vfmin_vf_f32m8(__riscv_vfabs_v_f32m8(raw, vl), 10.4F, vl);
            const vfloat32m8_t e = exp2_core(mag, -2.88539008177792677F, -3.85192597818218e-08F, vl);
            const vfloat32m8_t num = __riscv_vfrsub_vf_f32m8(e, 1.0F, vl);
            const vfloat32m8_t den = __riscv_vfadd_vf_f32m8(e, 1.0F, vl);
            const vfloat32m8_t quotient = __riscv_vfdiv_vv_f32m8(num, den, vl);
            /* The sign of the input is restored with `vfsgnj`, which copies the sign bit without
             * touching the magnitudes -- so `tanh(-0.0)` stays `-0.0`.
             * 符号用 `vfsgnj` 还原：它只搬符号位、不动幅值，于是 `tanh(-0.0)` 仍是 `-0.0`。 */
            __riscv_vse32_v_f32m8(&out[i], __riscv_vfsgnj_vv_f32m8(quotient, raw, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e32m8(remaining);
            const vfloat32m8_t raw = __riscv_vle32_v_f32m8(&in[i], vl);
            const vfloat32m8_t mag = __riscv_vfmin_vf_f32m8(__riscv_vfabs_v_f32m8(raw, vl), 10.4F, vl);
            const vfloat32m8_t e = exp2_core(mag, -2.88539008177792677F, -3.85192597818218e-08F, vl);
            const vfloat32m8_t num = __riscv_vfrsub_vf_f32m8(e, 1.0F, vl);
            const vfloat32m8_t den = __riscv_vfadd_vf_f32m8(e, 1.0F, vl);
            const vfloat32m8_t quotient = __riscv_vfdiv_vv_f32m8(num, den, vl);
            __riscv_vse32_v_f32m8(&out[i], __riscv_vfsgnj_vv_f32m8(quotient, raw, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
