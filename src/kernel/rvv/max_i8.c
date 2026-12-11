// Conan::ImportStart
#include <math.h>
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of int8 row maximum.
 * @brief [zh] int8 行最大值 的 RVV 实现。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>


/**
 * @brief [en] Largest int8 in a row, thirty-two lanes at a time.
 * @brief [zh] 一行里最大的 int8，一次三十二个车道。
 * @note [en] Signed compare, because the quantised value's order is the byte's order only when the
 *            byte is read as signed; `vredmax` reduces the vector register without leaving it.
 * @note [zh] 用有符号比较：只有当字节按有符号读时，量化值的序才是字节的序；`vredmax` 不出向量
 *            寄存器就完成归约。
 * @since 0.1.0
 */
infr_status infr_rvv_max_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const int8_t *in;
    int8_t best;
    uint32_t i = 0U;

    (void)quant; /* Order-preserving: the byte comparison is the real-value comparison. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const int8_t *)inputs[0];
    best = in[0];
    i = 1U;

    if (element_count > 1U) {
        const size_t vlmax = __riscv_vsetvl_e8m8((size_t)(element_count - 1U));
        vint8m1_t acc = __riscv_vmv_v_x_i8m1(best, vlmax);
        size_t remaining = (size_t)(element_count - 1U);
        size_t vl = vlmax;
        while (remaining >= vl) {
            acc = __riscv_vredmax_vs_i8m8_i8m1(__riscv_vle8_v_i8m8(&in[i], vl), acc, vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e8m8(remaining);
            acc = __riscv_vredmax_vs_i8m8_i8m1(__riscv_vle8_v_i8m8(&in[i], vl), acc, vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        best = __riscv_vmv_x_s_i8m1_i8(acc);
    }
    ((int8_t *)outputs[0])[0] = best;
    return INFR_OK;
}

#endif /* __riscv_vector */
