// Conan::ImportStart
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "x86_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_x86
 * @file
 * @brief [en] x86 (SSE2) bodies for the M2 remainder: sub, maximum, minimum, div,
 *            leaky_relu, fp16 max/min/leaky and the int8 max reduction.
 * @brief [zh] M2 剩余的 x86（SSE2）实现体：sub、maximum、minimum、div、leaky_relu、
 *            fp16 max/min/leaky 与 int8 最大值归约。
 * @since 0.1.0
 */

#if defined(__SSE2__)
#include <emmintrin.h>

static float m2_x86_f16_load(uint16_t bits) { return infr_f16_to_f32(bits); }

static uint16_t m2_x86_f16_store(float value) { return infr_f16_from_f32(value); }

static void m2_x86_f16_load4(const uint16_t *source, float *dest) {
    dest[0] = m2_x86_f16_load(source[0]);
    dest[1] = m2_x86_f16_load(source[1]);
    dest[2] = m2_x86_f16_load(source[2]);
    dest[3] = m2_x86_f16_load(source[3]);
}

static void m2_x86_f16_store4(const float *source, uint16_t *dest) {
    dest[0] = m2_x86_f16_store(source[0]);
    dest[1] = m2_x86_f16_store(source[1]);
    dest[2] = m2_x86_f16_store(source[2]);
    dest[3] = m2_x86_f16_store(source[3]);
}

static __m128 m2_max_ps(__m128 a, __m128 b) {
    const __m128 ge = _mm_cmpge_ps(a, b);
    __m128 r = _mm_or_ps(_mm_and_ps(ge, a), _mm_andnot_ps(ge, b));
    const __m128 a_nan = _mm_cmpneq_ps(a, a);
    return _mm_or_ps(_mm_and_ps(a_nan, a), _mm_andnot_ps(a_nan, r));
}

static __m128 m2_min_ps(__m128 a, __m128 b) {
    const __m128 le = _mm_cmple_ps(a, b);
    __m128 r = _mm_or_ps(_mm_and_ps(le, a), _mm_andnot_ps(le, b));
    const __m128 a_nan = _mm_cmpneq_ps(a, a);
    return _mm_or_ps(_mm_and_ps(a_nan, a), _mm_andnot_ps(a_nan, r));
}

static float m2_max_scalar(float a, float b) {
    if (isnan(a)) {
        return a;
    }
    if (isnan(b)) {
        return b;
    }
    return (a >= b) ? a : b;
}

static float m2_min_scalar(float a, float b) {
    if (isnan(a)) {
        return a;
    }
    if (isnan(b)) {
        return b;
    }
    return (a <= b) ? a : b;
}

/**
 * @brief [en] fp32 elementwise subtract, bitwise identical to the reference.
 * @brief [zh] fp32 逐元素减法，与参考实现逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_sub_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        _mm_storeu_ps(&y[i], _mm_sub_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i])));
    }
    for (; i < element_count; ++i) {
        y[i] = a[i] - b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 subtract with shared zero point, saturating at both ends.
 * @brief [zh] int8 减法，带共用零点，两端饱和。
 * @since 0.1.0
 */
infr_status infr_x86_sub_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    __m128i zero;
    __m128i zero_point;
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
    zero = _mm_setzero_si128();
    zero_point = _mm_set1_epi16((short)quant->zero_point);
    for (; i + 16U <= element_count; i += 16U) {
        const __m128i va = _mm_loadu_si128((const __m128i *)&a[i]);
        const __m128i vb = _mm_loadu_si128((const __m128i *)&b[i]);
        const __m128i alo = _mm_unpacklo_epi8(va, _mm_cmpgt_epi8(zero, va));
        const __m128i ahi = _mm_unpackhi_epi8(va, _mm_cmpgt_epi8(zero, va));
        const __m128i blo = _mm_unpacklo_epi8(vb, _mm_cmpgt_epi8(zero, vb));
        const __m128i bhi = _mm_unpackhi_epi8(vb, _mm_cmpgt_epi8(zero, vb));
        const __m128i dlo = _mm_add_epi16(_mm_sub_epi16(alo, blo), zero_point);
        const __m128i dhi = _mm_add_epi16(_mm_sub_epi16(ahi, bhi), zero_point);
        _mm_storeu_si128((__m128i *)&y[i], _mm_packs_epi16(dlo, dhi));
    }
    for (; i < element_count; ++i) {
        int32_t difference = (int32_t)a[i] - (int32_t)b[i] + quant->zero_point;
        if (difference > 127) {
            difference = 127;
        } else if (difference < -128) {
            difference = -128;
        }
        y[i] = (int8_t)difference;
    }
    return INFR_OK;
}

/**
 * @brief [en] fp32 elementwise maximum, NaN-propagating in the scalar row's order.
 * @brief [zh] fp32 逐元素取大，按 scalar 行顺序传播 NaN。
 * @since 0.1.0
 */
infr_status infr_x86_maximum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        _mm_storeu_ps(&y[i], m2_max_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i])));
    }
    for (; i < element_count; ++i) {
        y[i] = m2_max_scalar(a[i], b[i]);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 maximum, NaN-propagating like the scalar body.
 * @brief [zh] binary16 取大，与标量体一样传播 NaN。
 * @since 0.1.0
 */
infr_status infr_x86_maximum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (; i + 4U <= element_count; i += 4U) {
        float av[4];
        float bv[4];
        float yv[4];
        m2_x86_f16_load4(&a[i], av);
        m2_x86_f16_load4(&b[i], bv);
        _mm_storeu_ps(yv, m2_max_ps(_mm_loadu_ps(av), _mm_loadu_ps(bv)));
        m2_x86_f16_store4(yv, &y[i]);
    }
    for (; i < element_count; ++i) {
        y[i] = m2_x86_f16_store(m2_max_scalar(m2_x86_f16_load(a[i]), m2_x86_f16_load(b[i])));
    }
    return INFR_OK;
}

/**
 * @brief [en] fp32 elementwise minimum, NaN-propagating in the scalar row's order.
 * @brief [zh] fp32 逐元素取小，按 scalar 行顺序传播 NaN。
 * @since 0.1.0
 */
infr_status infr_x86_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        _mm_storeu_ps(&y[i], m2_min_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i])));
    }
    for (; i < element_count; ++i) {
        y[i] = m2_min_scalar(a[i], b[i]);
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 minimum under a shared order-preserving quantisation.
 * @brief [zh] 共用保序量化下的 int8 取小。
 * @since 0.1.0
 */
infr_status infr_x86_minimum_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    __m128i zero;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    zero = _mm_setzero_si128();
    for (; i + 16U <= element_count; i += 16U) {
        const __m128i va = _mm_loadu_si128((const __m128i *)&a[i]);
        const __m128i vb = _mm_loadu_si128((const __m128i *)&b[i]);
        const __m128i alo = _mm_unpacklo_epi8(va, _mm_cmpgt_epi8(zero, va));
        const __m128i ahi = _mm_unpackhi_epi8(va, _mm_cmpgt_epi8(zero, va));
        const __m128i blo = _mm_unpacklo_epi8(vb, _mm_cmpgt_epi8(zero, vb));
        const __m128i bhi = _mm_unpackhi_epi8(vb, _mm_cmpgt_epi8(zero, vb));
        _mm_storeu_si128((__m128i *)&y[i], _mm_packs_epi16(_mm_min_epi16(alo, blo), _mm_min_epi16(ahi, bhi)));
    }
    for (; i < element_count; ++i) {
        y[i] = (a[i] <= b[i]) ? a[i] : b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 minimum, NaN-propagating like the scalar body.
 * @brief [zh] binary16 取小，与标量体一样传播 NaN。
 * @since 0.1.0
 */
infr_status infr_x86_minimum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (; i + 4U <= element_count; i += 4U) {
        float av[4];
        float bv[4];
        float yv[4];
        m2_x86_f16_load4(&a[i], av);
        m2_x86_f16_load4(&b[i], bv);
        _mm_storeu_ps(yv, m2_min_ps(_mm_loadu_ps(av), _mm_loadu_ps(bv)));
        m2_x86_f16_store4(yv, &y[i]);
    }
    for (; i < element_count; ++i) {
        y[i] = m2_x86_f16_store(m2_min_scalar(m2_x86_f16_load(a[i]), m2_x86_f16_load(b[i])));
    }
    return INFR_OK;
}

/**
 * @brief [en] fp32 elementwise quotient, IEEE semantics, bitwise identical to scalar.
 * @brief [zh] fp32 逐元素除法，IEEE 语义，与标量逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_div_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        _mm_storeu_ps(&y[i], _mm_div_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i])));
    }
    for (; i < element_count; ++i) {
        y[i] = a[i] / b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 elementwise quotient, IEEE f32 division then one RNE store.
 * @brief [zh] binary16 逐元素除法，在 f32 中做 IEEE 除法再用一次 RNE 存储。
 * @since 0.1.0
 */
infr_status infr_x86_div_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (; i + 4U <= element_count; i += 4U) {
        float av[4];
        float bv[4];
        float yv[4];
        m2_x86_f16_load4(&a[i], av);
        m2_x86_f16_load4(&b[i], bv);
        _mm_storeu_ps(yv, _mm_div_ps(_mm_loadu_ps(av), _mm_loadu_ps(bv)));
        m2_x86_f16_store4(yv, &y[i]);
    }
    for (; i < element_count; ++i) {
        y[i] = m2_x86_f16_store(m2_x86_f16_load(a[i]) / m2_x86_f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] fp32 leaky rectifier over four lanes, bitwise identical to scalar.
 * @brief [zh] 四车道 fp32 leaky 整流，与标量逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_leaky_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const float *in;
    float *out;
    float alpha;
    __m128 alpha4;
    const __m128 zero = _mm_setzero_ps();
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const float *)inputs[0];
    out = (float *)outputs[0];
    alpha = ((const float *)inputs[1])[0];
    alpha4 = _mm_set1_ps(alpha);
    for (; i + 4U <= element_count; i += 4U) {
        const __m128 v = _mm_loadu_ps(&in[i]);
        const __m128 nonneg = _mm_cmpge_ps(v, zero);
        const __m128 scaled = _mm_mul_ps(alpha4, v);
        _mm_storeu_ps(&out[i], _mm_or_ps(_mm_and_ps(nonneg, v), _mm_andnot_ps(nonneg, scaled)));
    }
    for (; i < element_count; ++i) {
        out[i] = in[i] >= 0.0F ? in[i] : alpha * in[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 leaky rectifier, bitwise identical to the scalar body.
 * @brief [zh] binary16 leaky 整流，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_leaky_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    float alpha;
    __m128 alpha4;
    const __m128 zero = _mm_setzero_ps();
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    alpha = m2_x86_f16_load(((const uint16_t *)inputs[1])[0]);
    alpha4 = _mm_set1_ps(alpha);
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        m2_x86_f16_load4(&in[i], lane);
        const __m128 v = _mm_loadu_ps(lane);
        const __m128 nonneg = _mm_cmpge_ps(v, zero);
        const __m128 scaled = _mm_mul_ps(alpha4, v);
        _mm_storeu_ps(lane, _mm_or_ps(_mm_and_ps(nonneg, v), _mm_andnot_ps(nonneg, scaled)));
        m2_x86_f16_store4(lane, &out[i]);
    }
    for (; i < element_count; ++i) {
        const float value = m2_x86_f16_load(in[i]);
        out[i] = m2_x86_f16_store(value >= 0.0F ? value : alpha * value);
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 maximum reduction, first occurrence wins.
 * @brief [zh] int8 最大值归约，首次出现者胜。
 * @since 0.1.0
 */
infr_status infr_x86_max_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const int8_t *in;
    __m128i lo;
    __m128i hi;
    uint32_t i = 0U;
    uint32_t k;
    int8_t best;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const int8_t *)inputs[0];
    best = in[0];
    if (element_count >= 16U) {
        const __m128i zero = _mm_setzero_si128();
        lo = _mm_set1_epi16(-128);
        hi = _mm_set1_epi16(-128);
        for (; i + 16U <= element_count; i += 16U) {
            const __m128i v = _mm_loadu_si128((const __m128i *)&in[i]);
            const __m128i vlo = _mm_unpacklo_epi8(v, _mm_cmpgt_epi8(zero, v));
            const __m128i vhi = _mm_unpackhi_epi8(v, _mm_cmpgt_epi8(zero, v));
            lo = _mm_max_epi16(lo, vlo);
            hi = _mm_max_epi16(hi, vhi);
        }
        {
            int16_t lanes[16];
            _mm_storeu_si128((__m128i *)&lanes[0], lo);
            _mm_storeu_si128((__m128i *)&lanes[8], hi);
            for (k = 0U; k < 16U; ++k) {
                if ((int)lanes[k] > (int)best) {
                    best = (int8_t)lanes[k];
                }
            }
        }
    }
    for (; i < element_count; ++i) {
        if (in[i] > best) {
            best = in[i];
        }
    }
    ((int8_t *)outputs[0])[0] = best;
    return INFR_OK;
}

#endif /* __SSE2__ */
