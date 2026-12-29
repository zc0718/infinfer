// Conan::ImportStart
#include <math.h>
#include <string.h>

#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar binary16 reference bodies: compute in fp32, round each result back with
 *            RNE. The narrow storage is an IO format, not a second arithmetic contract.
 * @brief [zh] 标量 binary16 参考体：在 fp32 中计算、用 RNE 把每个结果舍回窄类型。窄存储是
 *            IO 格式，不是第二套算术契约。
 * @note [en] These bodies cover the phase-1 classic-vision and decoder shared elementwise/reduction
 *            chain. They deliberately delegate conversion to the one shared `infr_f16_from_f32()` /
 *            `infr_f16_to_f32()` pair, so rounding and subnormal handling cannot drift from the
 *            container and tensor helpers.
 * @note [zh] 这些体覆盖 phase-1 经典视觉与解码器共享的逐元素/归约链。转换刻意委托给唯一的
 *            `infr_f16_from_f32()` / `infr_f16_to_f32()`，因此舍入与次正规数处理不会和容器、
 *            张量 helper 漂移。
 * @since 0.1.0
 */

static float f16_load(uint16_t bits) { return infr_f16_to_f32(bits); }

static uint16_t f16_store(float value) { return infr_f16_from_f32(value); }

/**
 * @brief [en] Copy `element_count` binary16 elements bit-for-bit.
 * @brief [zh] 逐位拷贝 `element_count` 个 binary16 元素。
 * @since 0.1.0
 */
infr_status infr_scalar_copy_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_OK;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    memcpy(out, in, (size_t)element_count * sizeof(uint16_t)); /* DevSkim: ignore DS121708 */
    return INFR_OK;
}

/**
 * @brief [en] binary16 relu computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 relu。
 * @since 0.1.0
 */
infr_status infr_scalar_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        const float value = f16_load(in[i]);
        out[i] = f16_store(value > 0.0F ? value : 0.0F);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 exp computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 exp。
 * @since 0.1.0
 */
infr_status infr_scalar_exp_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        out[i] = f16_store(expf(f16_load(in[i])));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 rsqrt computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 rsqrt。
 * @since 0.1.0
 */
infr_status infr_scalar_rsqrt_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        out[i] = f16_store(1.0F / sqrtf(f16_load(in[i])));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 sigmoid computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 sigmoid。
 * @since 0.1.0
 */
infr_status infr_scalar_sigmoid_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        const float value = f16_load(in[i]);
        out[i] = f16_store(1.0F / (1.0F + expf(-value)));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 tanh computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 tanh。
 * @since 0.1.0
 */
infr_status infr_scalar_tanh_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        out[i] = f16_store(tanhf(f16_load(in[i])));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 add computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 add。
 * @since 0.1.0
 */
infr_status infr_scalar_add_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        y[i] = f16_store(f16_load(a[i]) + f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 subtract computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 sub。
 * @since 0.1.0
 */
infr_status infr_scalar_sub_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        y[i] = f16_store(f16_load(a[i]) - f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 multiply computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 mul。
 * @since 0.1.0
 */
infr_status infr_scalar_mul_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        y[i] = f16_store(f16_load(a[i]) * f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 divide computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 div。
 * @since 0.1.0
 */
infr_status infr_scalar_div_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        y[i] = f16_store(f16_load(a[i]) / f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 maximum with the fp32 body's NaN-propagation rule.
 * @brief [zh] 沿用 fp32 体 NaN 传播规则的 binary16 maximum。
 * @since 0.1.0
 */
infr_status infr_scalar_maximum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        const float x = f16_load(a[i]);
        const float z = f16_load(b[i]);
        float result;
        if (isnan(x)) {
            result = x;
        } else if (isnan(z)) {
            result = z;
        } else {
            result = (x >= z) ? x : z;
        }
        y[i] = f16_store(result);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 minimum with the fp32 body's NaN-propagation rule.
 * @brief [zh] 沿用 fp32 体 NaN 传播规则的 binary16 minimum。
 * @since 0.1.0
 */
infr_status infr_scalar_minimum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *y;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const uint16_t *)inputs[0];
    b = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        const float x = f16_load(a[i]);
        const float z = f16_load(b[i]);
        float result;
        if (isnan(x)) {
            result = x;
        } else if (isnan(z)) {
            result = z;
        } else {
            result = (x <= z) ? x : z;
        }
        y[i] = f16_store(result);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 leaky relu computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 leaky relu。
 * @since 0.1.0
 */
infr_status infr_scalar_leaky_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant) {
    const uint16_t *x;
    uint16_t *y;
    float alpha;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    x = (const uint16_t *)inputs[0];
    y = (uint16_t *)outputs[0];
    alpha = f16_load(((const uint16_t *)inputs[1])[0]);
    for (i = 0U; i < element_count; ++i) {
        const float value = f16_load(x[i]);
        y[i] = f16_store(value >= 0.0F ? value : alpha * value);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 scale computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 scale。
 * @since 0.1.0
 */
infr_status infr_scalar_scale_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    float factor;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    factor = f16_load(((const uint16_t *)inputs[1])[0]);
    for (i = 0U; i < element_count; ++i) {
        out[i] = f16_store(f16_load(in[i]) * factor);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 shift computed in fp32 and rounded back to binary16.
 * @brief [zh] 在 fp32 中计算并舍回 binary16 的 shift。
 * @since 0.1.0
 */
infr_status infr_scalar_shift_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    float offset;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    offset = f16_load(((const uint16_t *)inputs[1])[0]);
    for (i = 0U; i < element_count; ++i) {
        out[i] = f16_store(f16_load(in[i]) + offset);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 sum with fp32 accumulation in ascending order, then RNE store.
 * @brief [zh] 按升序做 fp32 累加、再以 RNE 存储的 binary16 求和。
 * @since 0.1.0
 */
infr_status infr_scalar_sum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const uint16_t *in;
    float acc = 0.0F;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    for (i = 0U; i < element_count; ++i) {
        acc += f16_load(in[i]);
    }
    ((uint16_t *)outputs[0])[0] = f16_store(acc);
    return INFR_OK;
}

/**
 * @brief [en] binary16 max with the fp32 body's first-wins rule, then RNE store.
 * @brief [zh] 沿用 fp32 体“先出现者胜出”规则的 binary16 max，再以 RNE 存储。
 * @since 0.1.0
 */
infr_status infr_scalar_max_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const uint16_t *in;
    float best;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    best = f16_load(in[0]);
    for (i = 1U; i < element_count; ++i) {
        const float value = f16_load(in[i]);
        if (value > best) {
            best = value;
        }
    }
    ((uint16_t *)outputs[0])[0] = f16_store(best);
    return INFR_OK;
}

/**
 * @brief [en] binary16 fc: fp32 dot products in ascending order, rounded to binary16.
 * @brief [zh] binary16 fc：按升序做 fp32 点积，再舍回 binary16。
 * @note [en] The row count still travels in `quant->channel_count`, matching the fp32 body's
 *            contract; a null record means one row.
 * @note [zh] 行数仍走 `quant->channel_count`，与 fp32 体的契约一致；记录为空表示一行。
 * @since 0.1.0
 */
infr_status infr_scalar_fc_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const uint16_t *x;
    const uint16_t *w;
    uint16_t *out;
    uint32_t rows;
    uint32_t r;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    rows = (quant != NULL && quant->channel_count > 1U) ? quant->channel_count : 1U;
    x = (const uint16_t *)inputs[0];
    w = (const uint16_t *)inputs[1];
    out = (uint16_t *)outputs[0];
    for (r = 0U; r < rows; ++r) {
        float acc = 0.0F;
        for (i = 0U; i < element_count; ++i) {
            acc += f16_load(x[i]) * f16_load(w[i]);
        }
        out[r] = f16_store(acc);
        w += element_count;
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 fused 3x3 depthwise window: fp32 accumulation in the fp32 body's order,
 *            then RNE store.
 * @brief [zh] binary16 融合 3×3 深卷积窗口：按 fp32 体的顺序做 fp32 累加，再用 RNE 存储。
 * @since 0.1.0
 */
infr_status infr_scalar_dwconv3x3_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant) {
    const uint16_t *window;
    const uint16_t *weights;
    uint16_t *y;
    uint32_t r;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    window = (const uint16_t *)inputs[0];
    weights = (const uint16_t *)inputs[1];
    y = (uint16_t *)outputs[0];
    for (r = 0U; r < element_count; ++r) {
        const uint16_t *w9 = window + ((size_t)r * 9U);
        const uint16_t *k9 = weights + ((size_t)r * 9U);
        const float acc = ((((((((f16_load(w9[0]) * f16_load(k9[0])) + (f16_load(w9[1]) * f16_load(k9[1]))) +
                                (f16_load(w9[2]) * f16_load(k9[2]))) +
                               (f16_load(w9[3]) * f16_load(k9[3]))) +
                              (f16_load(w9[4]) * f16_load(k9[4]))) +
                             (f16_load(w9[5]) * f16_load(k9[5]))) +
                            (f16_load(w9[6]) * f16_load(k9[6]))) +
                           (f16_load(w9[7]) * f16_load(k9[7]))) +
                          (f16_load(w9[8]) * f16_load(k9[8]));
        y[r] = f16_store(acc);
    }
    return INFR_OK;
}
