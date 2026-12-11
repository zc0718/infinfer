// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of fp32 reciprocal square root.
 * @brief [zh] fp32 倒数平方根 的 RVV 实现。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>


/**
 * @brief [en] `1 / sqrt(x)` over vector blocks.
 * @brief [zh] 按向量块算 `1 / sqrt(x)`。
 * @note [en] `vfsqrt` and `vfrdiv` are both correctly rounded, so this row is **bitwise** equal to
 *            the scalar `1.0F / sqrtf(x)` -- unlike the ARM row, which needs an estimate plus two
 *            Newton steps because 32-bit NEON has neither instruction. That is a property of the
 *            ISA, not a better algorithm.
 * @note [zh] `vfsqrt` 与 `vfrdiv` 都是正确舍入的，所以本行与 scalar 的 `1.0F / sqrtf(x)`
 *            **逐位相同**——与 ARM 行不同，那里要靠估计值加两步牛顿，因为 32 位 NEON 两条指令
 *            都没有。这是 ISA 的性质，不是更好的算法。
 * @since 0.1.0
 */
infr_status infr_rvv_rsqrt_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
            const vfloat32m8_t v = __riscv_vle32_v_f32m8(&in[i], vl);
            __riscv_vse32_v_f32m8(&out[i], __riscv_vfrdiv_vf_f32m8(__riscv_vfsqrt_v_f32m8(v, vl), 1.0F, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e32m8(remaining);
            const vfloat32m8_t v = __riscv_vle32_v_f32m8(&in[i], vl);
            __riscv_vse32_v_f32m8(&out[i], __riscv_vfrdiv_vf_f32m8(__riscv_vfsqrt_v_f32m8(v, vl), 1.0F, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
