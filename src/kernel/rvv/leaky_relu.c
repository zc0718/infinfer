// Conan::ImportStart
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of fp32 leaky rectifier.
 * @brief [zh] fp32 leaky 整流 的 RVV 实现。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>

/**
 * @brief [en] `x >= 0 ? x : alpha * x` over vector blocks.
 * @brief [zh] 按向量块做 `x >= 0 ? x : alpha * x`。
 * @note [en] The multiply runs on every lane and `vmerge` picks one, rather than masking the
 *            multiply: one extra multiply is cheaper than a predicated form, and it keeps NaN
 *            lanes on the `alpha * NaN` branch, which is the NaN the reference returns.
 * @note [zh] 乘法对每个车道都做、由 `vmerge` 挑一个，而不是把乘法挂上掩码：多一次乘法比谓词
 *            形式便宜，而且 NaN 车道落在 `alpha * NaN` 分支上，正是参考返回的那个 NaN。
 * @since 0.1.0
 */
infr_status infr_rvv_leaky_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    uint32_t i = 0U;
    const float *x;
    float *y;
    float alpha;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        /* A zero-length call is a legal no-op, and it has to be answered before the loop: with
         * `element_count == 0` the `vsetvl` below returns 0, `remaining >= vl` is `0 >= 0`, and the
         * steady-state loop never terminates (found as a 20 s KAT timeout on rv64/rv32, 2026-12-11).
         * 零长度是合法的空操作，而且必须在循环前回答：`element_count == 0` 时下面的 `vsetvl`
         * 返回 0，`remaining >= vl` 就是 `0 >= 0`，稳态循环永不结束（2026-12-11 以 rv64/rv32 的
         * 20 秒 KAT 超时的形式被发现）。 */
        return INFR_OK;
    }
    x = (const float *)inputs[0];
    y = (float *)outputs[0];
    alpha = ((const float *)inputs[1])[0];

    {
        /* `m8` is 32 lanes at VLEN=128, and the steady state keeps `vl` constant instead of asking
         * `vsetvl` every iteration: on rv64 the `m1` spelling of `sub` cost 3.76 instructions per
         * element, of which 2 were that `vsetvl` (measured 2026-12-11).
         * VLEN=128 时 `m8` 是 32 个车道，稳态用常量 `vl` 而不是每次迭代都问 `vsetvl`：rv64 上
         * `m1` 版的 `sub` 是 3.76 条/元素，其中 2 条就是这个 `vsetvl`（2026-12-11 实测）。 */
        size_t remaining = (size_t)element_count;
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        while (remaining >= vl) {
            const vfloat32m8_t v = __riscv_vle32_v_f32m8(&x[i], vl);
            const vbool4_t nonneg = __riscv_vmfge_vv_f32m8_b4(v, __riscv_vfmv_v_f_f32m8(0.0F, vl), vl);
            const vfloat32m8_t scaled = __riscv_vfmul_vf_f32m8(v, alpha, vl);
            __riscv_vse32_v_f32m8(&y[i], __riscv_vmerge_vvm_f32m8(scaled, v, nonneg, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e32m8(remaining);
            const vfloat32m8_t v = __riscv_vle32_v_f32m8(&x[i], vl);
            const vbool4_t nonneg = __riscv_vmfge_vv_f32m8_b4(v, __riscv_vfmv_v_f_f32m8(0.0F, vl), vl);
            const vfloat32m8_t scaled = __riscv_vfmul_vf_f32m8(v, alpha, vl);
            __riscv_vse32_v_f32m8(&y[i], __riscv_vmerge_vvm_f32m8(scaled, v, nonneg, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
