// Conan::ImportStart
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of fp32 running shift (add a scalar).
 * @brief [zh] fp32 平移（加一个标量） 的 RVV 实现。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>

/**
 * @brief [en] `x + offset` over vector blocks, with the offset read once.
 * @brief [zh] 按向量块做 `x + offset`，offset 只读一次。
 * @note [en] The offset is read before the loop, for `scale`'s aliasing reason: a caller that
 *            passes part of the output as `inputs[1]` still gets the value it passed in.
 * @note [zh] offset 在循环前读一次，理由同 `scale` 的别名：调用方把输出的一部分当作
 *            `inputs[1]` 传进来时，读到的仍是传入那一刻的值。
 * @note [en] `vfadd_vf` takes the scalar directly -- RVV has a vector-scalar form, so there is no
 *            splat to hoist.
 * @note [zh] `vfadd_vf` 直接吃标量——RVV 有向量-标量形式，所以没有需要提到循环外的 splat。
 * @since 0.1.0
 */
infr_status infr_rvv_shift_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    uint32_t i = 0U;
    const float *in;
    float *out;
    float offset;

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
    in = (const float *)inputs[0];
    out = (float *)outputs[0];
    offset = ((const float *)inputs[1])[0];

    {
        /* `m8` is 32 lanes at VLEN=128, and the steady state keeps `vl` constant instead of asking
         * `vsetvl` every iteration: on rv64 the `m1` spelling of `sub` cost 3.76 instructions per
         * element, of which 2 were that `vsetvl` (measured 2026-12-11).
         * VLEN=128 时 `m8` 是 32 个车道，稳态用常量 `vl` 而不是每次迭代都问 `vsetvl`：rv64 上
         * `m1` 版的 `sub` 是 3.76 条/元素，其中 2 条就是这个 `vsetvl`（2026-12-11 实测）。 */
        size_t remaining = (size_t)element_count;
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        while (remaining >= vl) {
            const vfloat32m8_t v = __riscv_vle32_v_f32m8(&in[i], vl);
            __riscv_vse32_v_f32m8(&out[i], __riscv_vfadd_vf_f32m8(v, offset, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
        while (remaining != 0U) {
            vl = __riscv_vsetvl_e32m8(remaining);
            const vfloat32m8_t v = __riscv_vle32_v_f32m8(&in[i], vl);
            __riscv_vse32_v_f32m8(&out[i], __riscv_vfadd_vf_f32m8(v, offset, vl), vl);
            i += (uint32_t)vl;
            remaining -= vl;
        }
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
