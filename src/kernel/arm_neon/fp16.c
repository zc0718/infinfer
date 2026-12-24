// Conan::ImportStart
#include <stddef.h>
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON binary16 cells: widen four elements to fp32, run the NEON arithmetic, and
 *            round the result back once with the shared `infr_f16_from_f32`.
 * @brief [zh] NEON binary16 格：把四个元素扩成 fp32、做 NEON 运算，再用共享的
 *            `infr_f16_from_f32` 把结果舍回一次。
 * @note [en] add, mul, relu, scale, max and fc match the scalar binary16 bodies bit for bit;
 *            `sum` keeps four lane partial sums and therefore uses the float window.
 * @note [zh] add、mul、relu、scale、max 与 fc 与标量 binary16 体逐位相同；`sum` 保留四条车道
 *            部分和，因此使用浮点窗口。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

static float neon_f16_load(uint16_t bits) { return infr_f16_to_f32(bits); }

static uint16_t neon_f16_store(float value) { return infr_f16_from_f32(value); }

static void neon_f16_load4(const uint16_t *source, float *dest) {
    dest[0] = neon_f16_load(source[0]);
    dest[1] = neon_f16_load(source[1]);
    dest[2] = neon_f16_load(source[2]);
    dest[3] = neon_f16_load(source[3]);
}

static void neon_f16_store4(const float *source, uint16_t *dest) {
    dest[0] = neon_f16_store(source[0]);
    dest[1] = neon_f16_store(source[1]);
    dest[2] = neon_f16_store(source[2]);
    dest[3] = neon_f16_store(source[3]);
}

/**
 * @brief [en] binary16 relu over four lanes, bitwise identical to the scalar body.
 * @brief [zh] 四车道的 binary16 relu，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    const float32x4_t zero = vdupq_n_f32(0.0F);
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        neon_f16_load4(&in[i], lane);
        const float32x4_t v = vld1q_f32(lane);
        vst1q_f32(lane, vbslq_f32(vcgtq_f32(v, zero), v, zero));
        neon_f16_store4(lane, &out[i]);
    }
    for (; i < element_count; ++i) {
        const float value = neon_f16_load(in[i]);
        out[i] = neon_f16_store(value > 0.0F ? value : 0.0F);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 add over four lanes, bitwise identical to the scalar body.
 * @brief [zh] 四车道的 binary16 加法，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_add_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        neon_f16_load4(&a[i], av);
        neon_f16_load4(&b[i], bv);
        vst1q_f32(yv, vaddq_f32(vld1q_f32(av), vld1q_f32(bv)));
        neon_f16_store4(yv, &y[i]);
    }
    for (; i < element_count; ++i) {
        y[i] = neon_f16_store(neon_f16_load(a[i]) + neon_f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 multiply over four lanes, bitwise identical to the scalar body.
 * @brief [zh] 四车道的 binary16 乘法，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_mul_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        neon_f16_load4(&a[i], av);
        neon_f16_load4(&b[i], bv);
        vst1q_f32(yv, vmulq_f32(vld1q_f32(av), vld1q_f32(bv)));
        neon_f16_store4(yv, &y[i]);
    }
    for (; i < element_count; ++i) {
        y[i] = neon_f16_store(neon_f16_load(a[i]) * neon_f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 broadcast multiply over four lanes, bitwise identical to the scalar body.
 * @brief [zh] 四车道的 binary16 广播乘法，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_scale_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    float factor;
    float32x4_t factor4;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    factor = neon_f16_load(((const uint16_t *)inputs[1])[0]);
    factor4 = vdupq_n_f32(factor);
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        neon_f16_load4(&in[i], lane);
        vst1q_f32(lane, vmulq_f32(vld1q_f32(lane), factor4));
        neon_f16_store4(lane, &out[i]);
    }
    for (; i < element_count; ++i) {
        out[i] = neon_f16_store(neon_f16_load(in[i]) * factor);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 maximum reduction, first occurrence wins, bitwise identical to scalar.
 * @brief [zh] binary16 最大值归约，首次出现者胜，与标量逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_max_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const uint16_t *in;
    float best;
    float32x4_t acc;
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
    best = neon_f16_load(in[0]);
    i = 1U;
    acc = vdupq_n_f32(best);
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        neon_f16_load4(&in[i], lane);
        const float32x4_t v = vld1q_f32(lane);
        acc = vbslq_f32(vcgtq_f32(v, acc), v, acc);
    }
    {
        float lane[4];
        vst1q_f32(lane, acc);
        for (k = 0U; k < 4U; ++k) {
            if (lane[k] > best) {
                best = lane[k];
            }
        }
    }
    for (; i < element_count; ++i) {
        const float value = neon_f16_load(in[i]);
        if (value > best) {
            best = value;
        }
    }
    ((uint16_t *)outputs[0])[0] = neon_f16_store(best);
    return INFR_OK;
}

/**
 * @brief [en] binary16 sum into one value: four running lanes, ordered fold, scalar tail.
 * @brief [zh] binary16 求和到单值：四条流水车道、有序折叠、标量尾。
 * @note [en] Not bitwise: the reference has one running float, this has four.
 * @note [zh] 非逐位：参考只有一条流水 float，这里有四条。
 * @since 0.1.0
 */
infr_status infr_arm_neon_sum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const uint16_t *in;
    float32x4_t acc;
    float total;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    acc = vdupq_n_f32(0.0F);
    for (; i + 4U <= element_count; i += 4U) {
        float lane[4];
        neon_f16_load4(&in[i], lane);
        acc = vaddq_f32(acc, vld1q_f32(lane));
    }
    {
        float lane[4];
        vst1q_f32(lane, acc);
        total = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    }
    for (; i < element_count; ++i) {
        total += neon_f16_load(in[i]);
    }
    ((uint16_t *)outputs[0])[0] = neon_f16_store(total);
    return INFR_OK;
}

/**
 * @brief [en] binary16 fc: four output rows accumulated in ascending order, then rounded once.
 * @brief [zh] binary16 fc：四行输出按升序累加，再舍入一次。
 * @note [en] Lane `k` is output row `r + k`; each lane adds its products in index order, so the
 *            result matches the scalar dot product bit for bit.
 * @note [zh] 第 `k` 条车道就是输出行 `r + k`；每条车道按下标顺序加乘积，所以结果与标量点积
 *            逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_fc_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        float32x4_t acc = vdupq_n_f32(0.0F);
        uint32_t i;
        for (i = 0U; i < element_count; ++i) {
            float weight_lane[4];
            weight_lane[0] = neon_f16_load(w[(size_t)0U * element_count + i]);
            weight_lane[1] = neon_f16_load(w[(size_t)1U * element_count + i]);
            weight_lane[2] = neon_f16_load(w[(size_t)2U * element_count + i]);
            weight_lane[3] = neon_f16_load(w[(size_t)3U * element_count + i]);
            acc = vaddq_f32(acc, vmulq_f32(vdupq_n_f32(neon_f16_load(x[i])), vld1q_f32(weight_lane)));
        }
        {
            float lane[4];
            vst1q_f32(lane, acc);
            out[r + 0U] = neon_f16_store(lane[0]);
            out[r + 1U] = neon_f16_store(lane[1]);
            out[r + 2U] = neon_f16_store(lane[2]);
            out[r + 3U] = neon_f16_store(lane[3]);
        }
        w += (size_t)4U * element_count;
    }
    for (; r < rows; ++r) {
        float acc = 0.0F;
        uint32_t i;
        for (i = 0U; i < element_count; ++i) {
            acc += neon_f16_load(x[i]) * neon_f16_load(w[i]);
        }
        out[r] = neon_f16_store(acc);
        w += element_count;
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
