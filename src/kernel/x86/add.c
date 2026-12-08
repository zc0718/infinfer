// Conan::ImportStart
#include <stdint.h>

#include "x86_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_x86
 * @file
 * @brief [en] x86 implementation of fp32 elementwise add.
 * @brief [zh] fp32 逐元素加法的 x86 实现。
 * @since 0.1.0
 */

#if defined(__SSE2__)
#include <emmintrin.h>

/**
 * @brief [en] fp32 elementwise add, bitwise identical to the reference.
 * @brief [zh] fp32 逐元素加法，与参考实现逐位相同。
 * @note [en] One IEEE addition per element and nothing accumulates across elements, so the lane
 *            width cannot change the answer: the verdict is bit equality, not a window.
 * @note [zh] 每元素一次 IEEE 加法、没有跨元素的累加，车道宽度改变不了结果：判据是位相等，不是窗口。
 * @since 0.1.0
 */
infr_status infr_x86_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant) {
    const float *a;
    const float *b;
    float *y;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const float *)inputs[0];
    b = (const float *)inputs[1];
    y = (float *)outputs[0];

    for (; i + 4U <= element_count; i += 4U) {
        _mm_storeu_ps(&y[i], _mm_add_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i])));
    }
    for (; i < element_count; ++i) {
        y[i] = a[i] + b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 elementwise add with the row's shared zero point, saturating at both ends.
 * @brief [zh] int8 逐元素加法，用该行共用的零点，两端饱和。
 * @note [en] The sum is formed in **int16**, not by `_mm_adds_epi8` followed by a saturating
 *            subtract: the reference computes `clamp(a + b - z)` on the full integer sum, and the
 *            two-step saturated version disagrees wherever `a + b` saturates before `z` is
 *            removed -- `127 + 127 - 100` is 127 in the reference and 27 in the two-step form.
 *            Widening costs one unpack pair per half and buys exactness.
 * @note [zh] 和在 **int16** 里算，而不是 `_mm_adds_epi8` 再饱和减：参考实现是对完整整数和做
 *            `clamp(a + b - z)`，而"先饱和再加"的写法在 `a + b` 于减 `z` 之前就饱和的地方会分歧
 *            ——`127 + 127 - 100` 在参考里是 127、在两步写法里是 27。扩宽只多一对 unpack，换来精确。
 * @note [en] The sign extension is `_mm_unpacklo_epi8(v, _mm_cmpgt_epi8(zero, v))`: SSE2 has no
 *            `_mm_cvtepi8_epi16` (that is SSE4.1), and the comparison gives 0xFF exactly for the
 *            negative bytes.
 * @note [zh] 符号扩展用 `_mm_unpacklo_epi8(v, _mm_cmpgt_epi8(zero, v))`：SSE2 没有
 *            `_mm_cvtepi8_epi16`（那是 SSE4.1），而那个比较恰好对负字节给出 0xFF。
 * @since 0.1.0
 */
infr_status infr_x86_add_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    __m128i zero;
    __m128i shift;
    uint32_t i = 0U;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The zero point is the operand of the arithmetic, so its absence is a refusal rather than a
     * silent zero -- the same contract the reference body in `scalar/add.c` states.
     *
     * 零点是这条算术的操作数，所以缺了它是拒绝而不是默默取零——与 `scalar/add.c` 里参考体写下的
     * 同一条契约。
     */
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    zero = _mm_setzero_si128();
    shift = _mm_set1_epi16((short)quant->zero_point);

    for (; i + 16U <= element_count; i += 16U) {
        const __m128i va = _mm_loadu_si128((const __m128i *)&a[i]);
        const __m128i vb = _mm_loadu_si128((const __m128i *)&b[i]);
        const __m128i alo = _mm_unpacklo_epi8(va, _mm_cmpgt_epi8(zero, va));
        const __m128i ahi = _mm_unpackhi_epi8(va, _mm_cmpgt_epi8(zero, va));
        const __m128i blo = _mm_unpacklo_epi8(vb, _mm_cmpgt_epi8(zero, vb));
        const __m128i bhi = _mm_unpackhi_epi8(vb, _mm_cmpgt_epi8(zero, vb));
        const __m128i slo = _mm_sub_epi16(_mm_add_epi16(alo, blo), shift);
        const __m128i shi = _mm_sub_epi16(_mm_add_epi16(ahi, bhi), shift);
        _mm_storeu_si128((__m128i *)&y[i], _mm_packs_epi16(slo, shi));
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

#endif /* __SSE2__ */
