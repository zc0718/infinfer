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
 * @brief [en] `min(a, b)` over vector blocks, NaN-propagating like the scalar
 * row.
 * @brief [zh] 按向量块做 `min(a, b)`，NaN 传播与 scalar 行一致。
 * @note [en] Same shape as `maximum`: `vfmin` answers the non-NaN operand, and
 * the two masks put the NaN back.
 * @note [zh] 与 `maximum` 同形：`vfmin` 返回非 NaN
 * 的操作数，两次掩码把它放回去。
 * @since 0.1.0
 */
infr_status infr_rvv_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    uint32_t i = 0U;
    const float *a;
    const float *b;
    float *y;

    (void)quant;
    int empty = 0;
    if (infr_rvv_binary_f32_args(inputs, outputs, element_count, &a, &b, &y, &empty) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (empty != 0) {
        return INFR_OK;
    }

    {
        /* `m8` is 32 lanes at VLEN=128, and the steady state keeps `vl` constant
     * instead of asking `vsetvl` every iteration: on rv64 the `m1` spelling of
     * `sub` cost 3.76 instructions per element, of which 2 were that `vsetvl`
     * (measured 2026-12-11). VLEN=128 时 `m8` 是 32 个车道，稳态用常量 `vl`
     * 而不是每次迭代都问 `vsetvl`：rv64 上 `m1` 版的 `sub` 是 3.76
     * 条/元素，其中 2 条就是这个 `vsetvl`（2026-12-11 实测）。 */
        size_t remaining = (size_t)element_count;
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        while (remaining >= vl) {
            const vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            const vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            __riscv_vse32_v_f32m8(&y[i], rvv_maxmin_f32m8(va, vb, vl, 0), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e32m8(remaining);
            const vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            const vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            __riscv_vse32_v_f32m8(&y[i], rvv_maxmin_f32m8(va, vb, vl, 0), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
