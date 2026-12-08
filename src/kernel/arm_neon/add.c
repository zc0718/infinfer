// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 elementwise add.
 * @brief [zh] fp32 逐元素加法的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] fp32 add over four lanes with a scalar tail: `y[i] = a[i] +
 * b[i]`, bitwise.
 * @brief [zh] 四车道 fp32 加法 + 标量尾：`y[i] = a[i] + b[i]`，逐位相同。
 * @note [en] Bitwise because each element is one IEEE addition and there is
 * nothing to reorder: no accumulator crosses elements, so the lane width cannot
 * change the result. That is the opposite of the dot product in this same tier
 * (gaps G-57), and the two cases together are the reason the parity harness
 * carries both an exact comparison and a ULP window.
 * @note [zh] 逐位相同，因为每个元素只是一次 IEEE
 * 加法、没有任何可重排的东西：没有跨元素的累加器，
 *            车道宽度改变不了结果。这与同一档位里的点积正好相反（gaps
 * G-57）；两个用例合起来， 正是 parity 骨架同时带"精确比较"与"ULP
 * 窗口"两种判据的原因。
 * @since 0.1.0
 */
infr_status infr_arm_neon_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const float *a;
    const float *b;
    float *y;
    uint32_t i = 0U;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const float *)inputs[0];
    b = (const float *)inputs[1];
    y = (float *)outputs[0];

    for (; i + 4U <= element_count; i += 4U) {
        vst1q_f32(&y[i], vaddq_f32(vld1q_f32(&a[i]), vld1q_f32(&b[i])));
    }
    for (; i < element_count; ++i) {
        y[i] = a[i] + b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 elementwise add against the row's shared zero point, saturating at both ends.
 * @brief [zh] int8 逐元素加法，对着该行共用的零点，两端饱和。
 * @note [en] `vaddl_s8` **is** the widening add: it sign-extends both halves into eight int16
 *            lanes, so `a + b` is formed exactly and only the final `vqmovn_s16` saturates. Two
 *            saturating steps (`vqaddq_s8` then a saturating subtract) would disagree with the
 *            reference exactly where `a + b` saturates before the zero point is removed.
 * @note [zh] `vaddl_s8` **就是**加宽加法：它把两半符号扩展成八个 int16 车道，于是 `a + b`
 *            精确成立、只有最后的 `vqmovn_s16` 才饱和。分成两步饱和（`vqaddq_s8` 再饱和减）会在
 *            `a + b` 于去掉零点之前就饱和的地方与参考实现分歧。
 * @since 0.1.0
 */
infr_status infr_arm_neon_add_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    int16x8_t zero_point;
    uint32_t i = 0U;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The zero point is an operand of this arithmetic, so its absence is a refusal rather than a
     * silent zero -- the contract the reference body states.
     *
     * 零点是这条算术的操作数，所以缺了它是拒绝而不是默默取零——参考体写下的契约。 */
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    zero_point = vdupq_n_s16((int16_t)quant->zero_point);

    for (; i + 8U <= element_count; i += 8U) {
        vst1_s8(&y[i], vqmovn_s16(vsubq_s16(vaddl_s8(vld1_s8(&a[i]), vld1_s8(&b[i])), zero_point)));
    }
    for (; i < element_count; ++i) {
        int32_t sum = (int32_t)a[i] + (int32_t)b[i] - quant->zero_point;
        if (sum > 127) {
            sum = 127;
        } else if (sum < -128) {
            sum = -128;
        }
        y[i] = (int8_t)sum;
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
