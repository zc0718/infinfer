// Conan::ImportStart
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of fp32 elementwise minimum.
 * @brief [zh] fp32 逐元素取小 的 RVV 实现。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>

/**
 * @brief [en] `min(a, b)` over vector blocks, NaN-propagating like the scalar row.
 * @brief [zh] 按向量块做 `min(a, b)`，NaN 传播与 scalar 行一致。
 * @note [en] Same shape as `maximum`: `vfmin` answers the non-NaN operand, and the two masks put
 *            the NaN back.
 * @note [zh] 与 `maximum` 同形：`vfmin` 返回非 NaN 的操作数，两次掩码把它放回去。
 * @since 0.1.0
 */
infr_status infr_rvv_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    uint32_t i = 0U;
    const float *a;
    const float *b;
    float *y;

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
    a = (const float *)inputs[0];
    b = (const float *)inputs[1];
    y = (float *)outputs[0];

    {
        /* `m8` is 32 lanes at VLEN=128, and the steady state keeps `vl` constant instead of asking
         * `vsetvl` every iteration: on rv64 the `m1` spelling of `sub` cost 3.76 instructions per
         * element, of which 2 were that `vsetvl` (measured 2026-12-11).
         * VLEN=128 时 `m8` 是 32 个车道，稳态用常量 `vl` 而不是每次迭代都问 `vsetvl`：rv64 上
         * `m1` 版的 `sub` 是 3.76 条/元素，其中 2 条就是这个 `vsetvl`（2026-12-11 实测）。 */
        size_t remaining = (size_t)element_count;
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        while (remaining >= vl) {
            const vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            const vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            const vbool4_t a_nan = __riscv_vmfne_vv_f32m8_b4(va, va, vl);
            const vbool4_t b_nan = __riscv_vmfne_vv_f32m8_b4(vb, vb, vl);
            vfloat32m8_t r = __riscv_vfmin_vv_f32m8(va, vb, vl);
            r = __riscv_vmerge_vvm_f32m8(r, va, a_nan, vl);
            r = __riscv_vmerge_vvm_f32m8(r, vb, b_nan, vl);
            __riscv_vse32_v_f32m8(&y[i], r, vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e32m8(remaining);
            const vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            const vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            const vbool4_t a_nan = __riscv_vmfne_vv_f32m8_b4(va, va, vl);
            const vbool4_t b_nan = __riscv_vmfne_vv_f32m8_b4(vb, vb, vl);
            vfloat32m8_t r = __riscv_vfmin_vv_f32m8(va, vb, vl);
            r = __riscv_vmerge_vvm_f32m8(r, va, a_nan, vl);
            r = __riscv_vmerge_vvm_f32m8(r, vb, b_nan, vl);
            __riscv_vse32_v_f32m8(&y[i], r, vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
