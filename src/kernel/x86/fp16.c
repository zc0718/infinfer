// Conan::ImportStart
#include <stdint.h>

#include "x86_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_x86
 * @file
 * @brief [en] x86 (SSE2) binary16 cells: widen to fp32 in blocks of four, run the SSE2
 *            arithmetic, and round the result back once with the shared `infr_f16_from_f32`.
 * @brief [zh] x86（SSE2）binary16 格：按四个元素扩成 fp32、做 SSE2 运算，再用共享的
 *            `infr_f16_from_f32` 把结果舍回一次。
 * @note [en] Storage is an IO format, not a second arithmetic contract: add, mul, relu, scale,
 *            max and fc match the scalar binary16 bodies bit for bit. `sum` keeps four lane
 *            partial sums and is therefore judged with the same float window as the fp32 row.
 * @note [zh] 窄存储是 IO 格式，不是第二套算术契约：add、mul、relu、scale、max 与 fc 与标量
 *            binary16 体逐位相同。`sum` 保留四条车道部分和，因此与 fp32 行一样用浮点窗口判定。
 * @since 0.1.0
 */

#if defined(__SSE2__)
#include <emmintrin.h>

static float x86_f16_load(uint16_t bits) { return infr_f16_to_f32(bits); }

static uint16_t x86_f16_store(float value) { return infr_f16_from_f32(value); }

static void x86_f16_load4(const uint16_t *source, float *dest) {
    dest[0] = x86_f16_load(source[0]);
    dest[1] = x86_f16_load(source[1]);
    dest[2] = x86_f16_load(source[2]);
    dest[3] = x86_f16_load(source[3]);
}

static void x86_f16_store4(const float *source, uint16_t *dest) {
    dest[0] = x86_f16_store(source[0]);
    dest[1] = x86_f16_store(source[1]);
    dest[2] = x86_f16_store(source[2]);
    dest[3] = x86_f16_store(source[3]);
}

/**
 * @brief [en] binary16 relu as compare-then-select, bitwise identical to the scalar body.
 * @brief [zh] binary16 relu，用比较再选择，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    const __m128 zero = _mm_setzero_ps();
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        x86_f16_load4(&in[i], lane);
        const __m128 v = _mm_loadu_ps(lane);
        _mm_storeu_ps(lane, _mm_and_ps(_mm_cmpgt_ps(v, zero), v));
        x86_f16_store4(lane, &out[i]);
    }
    for (; i < element_count; ++i) {
        const float value = x86_f16_load(in[i]);
        out[i] = x86_f16_store(value > 0.0F ? value : 0.0F);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 add over four lanes, bitwise identical to the scalar body.
 * @brief [zh] 四车道的 binary16 加法，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_add_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        x86_f16_load4(&a[i], av);
        x86_f16_load4(&b[i], bv);
        _mm_storeu_ps(yv, _mm_add_ps(_mm_loadu_ps(av), _mm_loadu_ps(bv)));
        x86_f16_store4(yv, &y[i]);
    }
    for (; i < element_count; ++i) {
        y[i] = x86_f16_store(x86_f16_load(a[i]) + x86_f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 multiply over four lanes, bitwise identical to the scalar body.
 * @brief [zh] 四车道的 binary16 乘法，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_mul_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        x86_f16_load4(&a[i], av);
        x86_f16_load4(&b[i], bv);
        _mm_storeu_ps(yv, _mm_mul_ps(_mm_loadu_ps(av), _mm_loadu_ps(bv)));
        x86_f16_store4(yv, &y[i]);
    }
    for (; i < element_count; ++i) {
        y[i] = x86_f16_store(x86_f16_load(a[i]) * x86_f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 broadcast multiply over four lanes, bitwise identical to the scalar body.
 * @brief [zh] 四车道的 binary16 广播乘法，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_scale_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    float factor;
    __m128 factor4;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    factor = x86_f16_load(((const uint16_t *)inputs[1])[0]);
    factor4 = _mm_set1_ps(factor);
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        x86_f16_load4(&in[i], lane);
        _mm_storeu_ps(lane, _mm_mul_ps(_mm_loadu_ps(lane), factor4));
        x86_f16_store4(lane, &out[i]);
    }
    for (; i < element_count; ++i) {
        out[i] = x86_f16_store(x86_f16_load(in[i]) * factor);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 maximum reduction, first occurrence wins, bitwise identical to scalar.
 * @brief [zh] binary16 最大值归约，首次出现者胜，与标量逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_max_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant) {
    const uint16_t *in;
    float best;
    __m128 acc;
    uint32_t i;
    uint32_t k;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    best = x86_f16_load(in[0]);
    i = 1U;
    acc = _mm_set1_ps(best);
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        x86_f16_load4(&in[i], lane);
        const __m128 v = _mm_loadu_ps(lane);
        const __m128 take = _mm_cmpgt_ps(v, acc);
        acc = _mm_or_ps(_mm_and_ps(take, v), _mm_andnot_ps(take, acc));
    }
    {
        float lane[4];
        _mm_storeu_ps(lane, acc);
        for (k = 0U; k < 4U; ++k) {
            if (lane[k] > best) {
                best = lane[k];
            }
        }
    }
    for (; i < element_count; ++i) {
        const float value = x86_f16_load(in[i]);
        if (value > best) {
            best = value;
        }
    }
    ((uint16_t *)outputs[0])[0] = x86_f16_store(best);
    return INFR_OK;
}

/**
 * @brief [en] binary16 sum into one value: four running lanes, ordered fold, scalar tail.
 * @brief [zh] binary16 求和到单值：四条流水车道、有序折叠、标量尾。
 * @note [en] Not bitwise: the reference has one running float, this has four.
 * @note [zh] 非逐位：参考只有一条流水 float，这里有四条。
 * @since 0.1.0
 */
infr_status infr_x86_sum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant) {
    const uint16_t *in;
    __m128 acc;
    float total;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    acc = _mm_setzero_ps();
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        x86_f16_load4(&in[i], lane);
        acc = _mm_add_ps(acc, _mm_loadu_ps(lane));
    }
    {
        float lane[4];
        _mm_storeu_ps(lane, acc);
        total = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    }
    for (; i < element_count; ++i) {
        total += x86_f16_load(in[i]);
    }
    ((uint16_t *)outputs[0])[0] = x86_f16_store(total);
    return INFR_OK;
}

/**
 * @brief [en] binary16 fc: four output rows accumulated in ascending order, then rounded once.
 * @brief [zh] binary16 fc：四行输出按升序累加，再舍入一次。
 * @note [en] Lane `k` is output row `r + k`; each lane still adds its products in index order, so
 *            the result matches the scalar dot product bit for bit.
 * @note [zh] 第 `k` 条车道就是输出行 `r + k`；每条车道仍按下标顺序加乘积，所以结果与标量
 *            点积逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_fc_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const uint16_t *x;
    const uint16_t *w;
    uint16_t *out;
    uint32_t rows;
    uint32_t r = 0U;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    rows = (quant != NULL && quant->channel_count > 1U) ? quant->channel_count : 1U;
    x = (const uint16_t *)inputs[0];
    w = (const uint16_t *)inputs[1];
    out = (uint16_t *)outputs[0];
    for (; r + 4U <= rows; r += 4U) {
        __m128 acc = _mm_setzero_ps();
        uint32_t i;
        for (i = 0U; i < element_count; ++i) {
            float weight_lane[4];
            weight_lane[0] = x86_f16_load(w[(size_t)0U * element_count + i]);
            weight_lane[1] = x86_f16_load(w[(size_t)1U * element_count + i]);
            weight_lane[2] = x86_f16_load(w[(size_t)2U * element_count + i]);
            weight_lane[3] = x86_f16_load(w[(size_t)3U * element_count + i]);
            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(x86_f16_load(x[i])), _mm_loadu_ps(weight_lane)));
        }
        {
            float lane[4];
            _mm_storeu_ps(lane, acc);
            out[r + 0U] = x86_f16_store(lane[0]);
            out[r + 1U] = x86_f16_store(lane[1]);
            out[r + 2U] = x86_f16_store(lane[2]);
            out[r + 3U] = x86_f16_store(lane[3]);
        }
        w += (size_t)4U * element_count;
    }
    for (; r < rows; ++r) {
        float acc = 0.0F;
        uint32_t i;
        for (i = 0U; i < element_count; ++i) {
            acc += x86_f16_load(x[i]) * x86_f16_load(w[i]);
        }
        out[r] = x86_f16_store(acc);
        w += element_count;
    }
    return INFR_OK;
}

#endif /* __SSE2__ */
