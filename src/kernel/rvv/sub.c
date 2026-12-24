// Conan::ImportStart
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of fp32 elementwise difference.
 * @brief [zh] fp32 逐元素减法 的 RVV 实现。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>

/**
 * @brief [en] `a - b` over vector blocks, bitwise identical to the reference.
 * @brief [zh] 按向量块做 `a - b`，与参考实现逐位相同。
 * @note [en] One IEEE subtraction per element with no accumulator crossing elements, so the lane
 *            width cannot change the answer: the verdict is bit equality, as for `mul`.
 * @note [zh] 每元素一次 IEEE 减法、没有跨元素的累加器，车道宽度改变不了结果：判据与 `mul` 一样
 *            是逐位相等。
 * @since 0.1.0
 */
infr_status infr_rvv_sub_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
            __riscv_vse32_v_f32m8(&y[i], __riscv_vfsub_vv_f32m8(va, vb, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e32m8(remaining);
            const vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            const vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            __riscv_vse32_v_f32m8(&y[i], __riscv_vfsub_vv_f32m8(va, vb, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 subtract with shared zero point, widening to int16 before saturation.
 * @brief [zh] int8 减法，带共用零点，先扩到 int16 再饱和。
 * @since 0.1.0
 */
infr_status infr_rvv_sub_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    uint32_t i = 0U;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    while (i < element_count) {
        const size_t vl = __riscv_vsetvl_e8m1((size_t)(element_count - i));
        const vint16m2_t va = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(&a[i], vl), vl);
        const vint16m2_t vb = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(&b[i], vl), vl);
        const vint16m2_t zp = __riscv_vmv_v_x_i16m2((int16_t)quant->zero_point, vl);
        const vint16m2_t difference = __riscv_vadd_vv_i16m2(__riscv_vsub_vv_i16m2(va, vb, vl), zp, vl);
        const vint16m2_t clamped =
            __riscv_vmin_vx_i16m2(__riscv_vmax_vx_i16m2(difference, (int16_t)-128, vl), (int16_t)127, vl);
        __riscv_vse8_v_i8m1(&y[i], __riscv_vncvt_x_x_w_i8m1(clamped, vl), vl);
        i += (uint32_t)vl;
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
