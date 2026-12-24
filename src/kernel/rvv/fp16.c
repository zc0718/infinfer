// Conan::ImportStart
#include <stddef.h>
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV binary16 cells: widen four elements to fp32, run the RVV arithmetic, and round
 *            the result back once with the shared `infr_f16_from_f32`.
 * @brief [zh] RVV binary16 格：把四个元素扩成 fp32、做 RVV 运算，再用共享的
 *            `infr_f16_from_f32` 把结果舍回一次。
 * @note [en] add, mul, relu and scale match the scalar binary16 bodies bit for bit. The
 *            reductions and dot products keep vector lane partial sums, so they are judged with
 *            the float window like the fp32 RVV rows.
 * @note [zh] add、mul、relu 与 scale 与标量 binary16 体逐位相同。归约与点积保留向量车道部分和，
 *            因此与 fp32 RVV 行一样用浮点窗口判定。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>

static float rvv_f16_load(uint16_t bits) { return infr_f16_to_f32(bits); }

static uint16_t rvv_f16_store(float value) { return infr_f16_from_f32(value); }

static void rvv_f16_load4(const uint16_t *source, float *dest) {
    dest[0] = rvv_f16_load(source[0]);
    dest[1] = rvv_f16_load(source[1]);
    dest[2] = rvv_f16_load(source[2]);
    dest[3] = rvv_f16_load(source[3]);
}

static void rvv_f16_store4(const float *source, uint16_t *dest) {
    dest[0] = rvv_f16_store(source[0]);
    dest[1] = rvv_f16_store(source[1]);
    dest[2] = rvv_f16_store(source[2]);
    dest[3] = rvv_f16_store(source[3]);
}

/**
 * @brief [en] binary16 relu over four-lane blocks, bitwise identical to the scalar body.
 * @brief [zh] 四车道块的 binary16 relu，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_rvv_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    while (i + 4U <= element_count) {
        float lane[4];
        rvv_f16_load4(&in[i], lane);
        const size_t vl = __riscv_vsetvl_e32m1(4U);
        const vfloat32m1_t v = __riscv_vle32_v_f32m1(lane, vl);
        __riscv_vse32_v_f32m1(lane, __riscv_vfmax_vf_f32m1(v, 0.0F, vl), vl);
        rvv_f16_store4(lane, &out[i]);
        i += 4U;
    }
    for (; i < element_count; ++i) {
        const float value = rvv_f16_load(in[i]);
        out[i] = rvv_f16_store(value > 0.0F ? value : 0.0F);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 add over four-lane blocks, bitwise identical to the scalar body.
 * @brief [zh] 四车道块的 binary16 加法，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_rvv_add_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
    while (i + 4U <= element_count) {
        float av[4];
        float bv[4];
        rvv_f16_load4(&a[i], av);
        rvv_f16_load4(&b[i], bv);
        const size_t vl = __riscv_vsetvl_e32m1(4U);
        const vfloat32m1_t va = __riscv_vle32_v_f32m1(av, vl);
        const vfloat32m1_t vb = __riscv_vle32_v_f32m1(bv, vl);
        __riscv_vse32_v_f32m1(av, __riscv_vfadd_vv_f32m1(va, vb, vl), vl);
        rvv_f16_store4(av, &y[i]);
        i += 4U;
    }
    for (; i < element_count; ++i) {
        y[i] = rvv_f16_store(rvv_f16_load(a[i]) + rvv_f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 multiply over four-lane blocks, bitwise identical to the scalar body.
 * @brief [zh] 四车道块的 binary16 乘法，与标量体逐位相同。
 * @since 0.1.0
 */
infr_status infr_rvv_mul_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
    while (i + 4U <= element_count) {
        float av[4];
        float bv[4];
        rvv_f16_load4(&a[i], av);
        rvv_f16_load4(&b[i], bv);
        const size_t vl = __riscv_vsetvl_e32m1(4U);
        const vfloat32m1_t va = __riscv_vle32_v_f32m1(av, vl);
        const vfloat32m1_t vb = __riscv_vle32_v_f32m1(bv, vl);
        __riscv_vse32_v_f32m1(av, __riscv_vfmul_vv_f32m1(va, vb, vl), vl);
        rvv_f16_store4(av, &y[i]);
        i += 4U;
    }
    for (; i < element_count; ++i) {
        y[i] = rvv_f16_store(rvv_f16_load(a[i]) * rvv_f16_load(b[i]));
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 broadcast multiply over four-lane blocks, bitwise identical to scalar.
 * @brief [zh] 四车道块的 binary16 广播乘法，与标量逐位相同。
 * @since 0.1.0
 */
infr_status infr_rvv_scale_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const uint16_t *in;
    uint16_t *out;
    float factor;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    out = (uint16_t *)outputs[0];
    factor = rvv_f16_load(((const uint16_t *)inputs[1])[0]);
    while (i + 4U <= element_count) {
        float lane[4];
        rvv_f16_load4(&in[i], lane);
        const size_t vl = __riscv_vsetvl_e32m1(4U);
        const vfloat32m1_t v = __riscv_vle32_v_f32m1(lane, vl);
        __riscv_vse32_v_f32m1(lane, __riscv_vfmul_vf_f32m1(v, factor, vl), vl);
        rvv_f16_store4(lane, &out[i]);
        i += 4U;
    }
    for (; i < element_count; ++i) {
        out[i] = rvv_f16_store(rvv_f16_load(in[i]) * factor);
    }
    return INFR_OK;
}

/**
 * @brief [en] binary16 maximum reduction: lane-wise maximum, ordered fold, scalar tail.
 * @brief [zh] binary16 最大值归约：逐车道取最大、有序折叠、标量尾。
 * @since 0.1.0
 */
infr_status infr_rvv_max_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
    best = rvv_f16_load(in[0]);
    i = 1U;
    if (i + 4U <= element_count) {
        const size_t vlmax = __riscv_vsetvl_e32m1(4U);
        vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(best, vlmax);
        while (i + 4U <= element_count) {
            float lane[4];
            rvv_f16_load4(&in[i], lane);
            const size_t vl = __riscv_vsetvl_e32m1(4U);
            const vfloat32m1_t v = __riscv_vle32_v_f32m1(lane, vl);
            acc = __riscv_vfmax_vv_f32m1(acc, v, vl);
            i += 4U;
        }
        const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(best, 1U);
        const vfloat32m1_t folded = __riscv_vfredmax_vs_f32m1_f32m1(acc, seed, vlmax);
        best = __riscv_vfmv_f_s_f32m1_f32(folded);
    }
    for (; i < element_count; ++i) {
        const float value = rvv_f16_load(in[i]);
        if (value > best) {
            best = value;
        }
    }
    ((uint16_t *)outputs[0])[0] = rvv_f16_store(best);
    return INFR_OK;
}

/**
 * @brief [en] binary16 sum into one value: four lane partial sums, ordered fold, scalar tail.
 * @brief [zh] binary16 求和到单值：四条车道部分和、有序折叠、标量尾。
 * @since 0.1.0
 */
infr_status infr_rvv_sum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant) {
    const uint16_t *in;
    float total = 0.0F;
    uint32_t i = 0U;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const uint16_t *)inputs[0];
    if (element_count >= 4U) {
        const size_t vlmax = __riscv_vsetvl_e32m1(4U);
        vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0F, vlmax);
        while (i + 4U <= element_count) {
            float lane[4];
            rvv_f16_load4(&in[i], lane);
            const size_t vl = __riscv_vsetvl_e32m1(4U);
            const vfloat32m1_t v = __riscv_vle32_v_f32m1(lane, vl);
            acc = __riscv_vfadd_vv_f32m1(acc, v, vl);
            i += 4U;
        }
        const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0F, 1U);
        const vfloat32m1_t folded = __riscv_vfredosum_vs_f32m1_f32m1(acc, seed, vlmax);
        total = __riscv_vfmv_f_s_f32m1_f32(folded);
    }
    for (; i < element_count; ++i) {
        total += rvv_f16_load(in[i]);
    }
    ((uint16_t *)outputs[0])[0] = rvv_f16_store(total);
    return INFR_OK;
}

/**
 * @brief [en] binary16 fc: one output row at a time with four lane partial sums, rounded once.
 * @brief [zh] binary16 fc：逐输出行、四条车道部分和，最后舍入一次。
 * @since 0.1.0
 */
infr_status infr_rvv_fc_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const uint16_t *x;
    const uint16_t *w;
    uint16_t *out;
    uint32_t rows;
    uint32_t r;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    rows = (quant != NULL && quant->channel_count > 1U) ? quant->channel_count : 1U;
    x = (const uint16_t *)inputs[0];
    w = (const uint16_t *)inputs[1];
    out = (uint16_t *)outputs[0];
    for (r = 0U; r < rows; ++r) {
        float total = 0.0F;
        uint32_t i = 0U;
        if (element_count >= 4U) {
            const size_t vlmax = __riscv_vsetvl_e32m1(4U);
            vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0F, vlmax);
            while (i + 4U <= element_count) {
                float xv[4];
                float wv[4];
                rvv_f16_load4(&x[i], xv);
                rvv_f16_load4(&w[i], wv);
                const size_t vl = __riscv_vsetvl_e32m1(4U);
                const vfloat32m1_t vx = __riscv_vle32_v_f32m1(xv, vl);
                const vfloat32m1_t vw = __riscv_vle32_v_f32m1(wv, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vfmul_vv_f32m1(vx, vw, vl), vl);
                i += 4U;
            }
            const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0F, 1U);
            const vfloat32m1_t folded = __riscv_vfredosum_vs_f32m1_f32m1(acc, seed, vlmax);
            total = __riscv_vfmv_f_s_f32m1_f32(folded);
        }
        for (; i < element_count; ++i) {
            total += rvv_f16_load(x[i]) * rvv_f16_load(w[i]);
        }
        out[r] = rvv_f16_store(total);
        w += element_count;
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
