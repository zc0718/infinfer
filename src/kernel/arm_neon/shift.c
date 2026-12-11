// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 running shift (add a scalar).
 * @brief [zh] fp32 平移（加一个标量）的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] `x + offset` over four lanes.
 * @brief [zh] 四车道的 `x + offset`。
 * @note [en] The offset is read once, before the loop, for `scale`'s aliasing reason: a caller
 *            that passes part of the output as `inputs[1]` still gets the value it passed in.
 * @note [zh] offset 在循环外只读一次，理由同 `scale` 的别名：调用方把输出的一部分当作
 *            `inputs[1]` 传进来时，读到的仍是传入那一刻的值。
 * @note [en] Bitwise equal to the scalar row: IEEE addition is exact per lane.
 * @note [zh] 与 scalar 行逐位相同：IEEE 加法逐车道精确。
 * @since 0.1.0
 */
infr_status infr_arm_neon_shift_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const float *in;
    float *out;
    uint32_t i = 0U;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const float *)inputs[0];
    out = (float *)outputs[0];

    {
        const float32x4_t off = vdupq_n_f32(((const float *)inputs[1])[0]);
        for (; i + 4U <= element_count; i += 4U) {
            vst1q_f32(out + i, vaddq_f32(vld1q_f32(in + i), off));
        }
    }
    for (; i < element_count; ++i) {
        out[i] = in[i] + ((const float *)inputs[1])[0];
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
