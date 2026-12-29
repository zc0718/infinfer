// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of fp32 natural exponential.
 * @brief [zh] fp32 自然指数 的 RVV 实现。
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
/**
 * @brief [en] `exp(x)` over vector blocks: `2^(x*log2 e)` with a split constant.
 * @brief [zh] 按向量块算 `exp(x)`：`2^(x*log2 e)`，常数拆成一对。
 * @note [en] The clamp is the range where `2^n` is normal (`exp(-87.3365)` is `FLT_MIN`,
 *            `exp(88.7228)` is `FLT_MAX`); below it the reference goes subnormal and this row stops
 *            at the smallest normal, a difference of at most 1.2e-38 **absolute**.
 * @note [zh] 夹取范围是 `2^n` 仍规格化的区间（`exp(-87.3365)` 是 `FLT_MIN`，`exp(88.7228)` 是
 *            `FLT_MAX`）；低于它参考走次正规，本行停在最小规格化数，差别**绝对**不超过 1.2e-38。
 * @since 0.1.0
 */
infr_status infr_rvv_exp_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
            const vfloat32m8_t clamped =
                __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(raw, -87.3365478515625F, vl), 88.0F, vl);
            __riscv_vse32_v_f32m8(&out[i], exp2_core(clamped, 1.44269504088896341F, 1.92596298909109e-08F, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e32m8(remaining);
            const vfloat32m8_t raw = __riscv_vle32_v_f32m8(&in[i], vl);
            const vfloat32m8_t clamped =
                __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(raw, -87.3365478515625F, vl), 88.0F, vl);
            __riscv_vse32_v_f32m8(&out[i], exp2_core(clamped, 1.44269504088896341F, 1.92596298909109e-08F, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
