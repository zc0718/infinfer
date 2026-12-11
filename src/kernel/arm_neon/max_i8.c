// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the int8 row maximum.
 * @brief [zh] int8 行最大值的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] Largest int8 in a row, sixteen lanes at a time.
 * @brief [zh] 一行里最大的 int8，一次十六个车道。
 * @note [en] Signed compare, because the quantised value's order is the byte's order only when
 *            the byte is read as signed: `vmaxq_s8` is the whole point of this body over a
 *            `vmaxq_u8` one, and the corpus in the parity test carries `INT8_MIN` to make that
 *            visible.
 * @note [zh] 用有符号比较：只有当字节按有符号读时，量化值的序才是字节的序——这就是本行用
 *            `vmaxq_s8` 而不是 `vmaxq_u8` 的全部理由，parity 语料带着 `INT8_MIN` 让这件事
 *            可见。
 * @note [en] The fold uses `vpmax_s8`, not `vmaxvq_s8`: the latter is ARMv8-only, and one
 *            spelling keeps both NEON legs on the same source.
 * @note [zh] 折约用 `vpmax_s8` 而不是 `vmaxvq_s8`：后者只有 ARMv8 有，一种拼写让两条 NEON
 *            腿编同一份源码。
 * @since 0.1.0
 */
infr_status infr_arm_neon_max_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const int8_t *in;
    int8_t best;
    uint32_t i;

    (void)quant; /* Order-preserving: the byte comparison is the real-value comparison. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const int8_t *)inputs[0];

    {
        /* The accumulator starts at the first element, so the row never needs a "neutral element"
         * that the type does not have: every lane's starting value is a real candidate.
         * 累加器从第一个元素起，于是这一行不需要一个该类型并不存在的"单位元"：每个车道的起
         * 点都是一个真实候选。 */
        int8x16_t acc = vdupq_n_s8(in[0]);
        int8x8_t half;
        int8x8_t folded;

        for (i = 1U; i + 16U <= element_count; i += 16U) {
            acc = vmaxq_s8(acc, vld1q_s8(in + i));
        }
        half = vpmax_s8(vget_low_s8(acc), vget_high_s8(acc));
        folded = vpmax_s8(half, half);
        folded = vpmax_s8(folded, folded);
        folded = vpmax_s8(folded, folded);
        best = vget_lane_s8(folded, 0);
    }
    for (; i < element_count; ++i) {
        if (in[i] > best) {
            best = in[i];
        }
    }
    ((int8_t *)outputs[0])[0] = best;
    return INFR_OK;
}

#endif /* __ARM_NEON */
