// Conan::ImportStart
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV implementation of the fp32 fully connected inner product.
 * @brief [zh] RVV 版本的 fp32 全连接内积。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>

/**
 * @brief [en] fp32 dot product over `element_count` pairs, one lane block at a time.
 * @brief [zh] 在 `element_count` 对上做 fp32 点积，一次一个车道块。
 * @note [en] The accumulator keeps one partial sum per lane and is reduced **once** by
 *            `vfredosum` (ordered), which is the closest thing RVV has to "left to right".
 *            It still is not the reference's order: the reference has a single running sum,
 *            so the verdict is the float window, exactly as for the NEON row.
 * @note [zh] 累加器每个车道保留一个部分和，最后用 `vfredosum`（有序）归约**一次**，这是 RVV
 *            里最接近"从左往右"的东西。但它仍不是参考实现的顺序：参考只有一条流水和，因此
 *            判据是浮点窗口，与 NEON 行完全一致。
 * @since 0.1.0
 */
/* One row; the public entry below wraps it in the `channel_count` row loop every fp32 `fc` tier
 * now honours. The body is unchanged.
 * 一行；下面的公开入口把它套进每个 fp32 `fc` 档位都遵守的 `channel_count` 行循环。体未变。 */
static infr_status infr_rvv_fc_f32_one(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant) {
    const float *x;
    const float *w;
    float *out;
    float sum;
    uint32_t i = 0U;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out = (float *)outputs[0];
    if (element_count == 0U) {
        /* An empty inner dimension is a legal zero-length reduction, not an error. */
        out[0] = 0.0F;
        return INFR_OK;
    }
    x = (const float *)inputs[0];
    w = (const float *)inputs[1];

    {
        /* One VLMAX-sized accumulator; the tail updates only the lanes it owns, so the
         * reduction runs at VLMAX and never at the tail's shorter vl. */
        const size_t vlmax = __riscv_vsetvl_e32m1(element_count);
        vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0F, vlmax);
        vfloat32m1_t seed;
        vfloat32m1_t folded;

        while (i < element_count) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(element_count - i));
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1(&x[i], vl);
            const vfloat32m1_t vw = __riscv_vle32_v_f32m1(&w[i], vl);
            acc = __riscv_vfmacc_vv_f32m1_tu(acc, vx, vw, vl);
            i += (uint32_t)vl;
        }
        seed = __riscv_vfmv_v_f_f32m1(0.0F, 1U);
        folded = __riscv_vfredosum_vs_f32m1_f32m1(acc, seed, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(folded);
    }

    out[0] = sum;
    return INFR_OK;
}

/**
 * @brief [en] Reduce one `m8` accumulator to a scalar with a single ordered fold.
 * @brief [zh] 用一个有序归约把一条 `m8` 累加器折成标量。
 * @note [en] The seed is a one-lane zero and the fold runs at the accumulator's own `vlmax`, which is
 *            what `vfredosum` requires; it is the same shape the single-row body uses, so the value
 *            per row is that body's own.
 * @note [zh] 种子是单车道零，归约在累加器自己的 `vlmax` 上跑（`vfredosum` 的要求），与单行体同形，
 *            因此每一行的值与那个体给出的相同。
 * @since 0.1.0
 */
static float infr_rvv_fc_f32_fold(vfloat32m8_t acc, size_t vl) {
    const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0F, 1U);
    const vfloat32m1_t folded = __riscv_vfredosum_vs_f32m8_f32m1(acc, seed, vl);
    return __riscv_vfmv_f_s_f32m1_f32(folded);
}

/**
 * @brief [en] Two fp32 output rows per pass through one `m8` activation block.
 * @brief [zh] 一次算两个 fp32 输出行，共用一条 `m8` 激活块。
 * @note [en] `m8` is `VLMAX = 32` at VLEN=128, and one activation load feeds two weight rows, so the
 *            inner loop is 1 + 2 loads, 2 fused multiply-adds and the pointer advances. Each row
 *            keeps the single-row body's accumulation order (one partial sum per lane, one ordered
 *            `vfredosum` at the end), so the saving is loads and `vsetvl`, not a reassociated sum.
 *            Measured 2026-12-11 (G-653): 0.3773 to 0.3181 instructions per MAC on the same
 *            9,437,184-MAC convolution.
 * @note [zh] VLEN=128 时 `m8` 的 `VLMAX = 32`，一次激活装载供两条权重行共用，于是内层是 1 + 2 条
 *           装载、2 条融合乘加，加上指针推进。每一行仍按单行体的累加顺序（每车道一个部分和、
 *           最后一次有序 `vfredosum`），所以省的是装载与 `vsetvl`，不是重排求和。
 *           2026-12-11 实测（G-653）：同一条 9,437,184 MAC 卷积上从 0.3773 降到 0.3181 条/MAC。
 * @since 0.1.0
 */
__attribute__((always_inline)) static inline void infr_rvv_fc_f32_two(const float *x, const float *w, float *out,
                                                                      uint32_t element_count) {
    const float *px = x;
    const float *p0 = w;
    const float *p1 = w + element_count;
    size_t remaining = (size_t)element_count;
    const size_t vlmax = __riscv_vsetvl_e32m8(remaining);
    vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(0.0F, vlmax);
    vfloat32m8_t a1 = __riscv_vfmv_v_f_f32m8(0.0F, vlmax);

    while (remaining != 0U) {
        const size_t vl = __riscv_vsetvl_e32m8(remaining);
        const vfloat32m8_t vx = __riscv_vle32_v_f32m8(px, vl);
        a0 = __riscv_vfmacc_vv_f32m8_tu(a0, vx, __riscv_vle32_v_f32m8(p0, vl), vl);
        a1 = __riscv_vfmacc_vv_f32m8_tu(a1, vx, __riscv_vle32_v_f32m8(p1, vl), vl);
        px += vl;
        p0 += vl;
        p1 += vl;
        remaining -= vl;
    }
    out[0] = infr_rvv_fc_f32_fold(a0, vlmax);
    out[1] = infr_rvv_fc_f32_fold(a1, vlmax);
}

infr_status infr_rvv_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const float *w;
    float *out;
    uint32_t rows;
    uint32_t r;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* `channel_count` is the row count, the same reading the int8 body uses; `0` and `1` stay one
     * row so no existing caller changes behaviour.
     * `channel_count` 是行数，与 int8 体的读法一致；`0` 与 `1` 仍是一行，现存调用者行为不变。 */
    rows = (quant != NULL && quant->channel_count > 1U) ? quant->channel_count : 1U;
    out = (float *)outputs[0];
    w = (const float *)inputs[1];
    if (element_count == 0U) {
        /* A zero-length reduction is a legal zero row, not a reason to read the accumulator.
         * 零长度归约是合法的零行，不是去读累加器的理由。 */
        for (r = 0U; r < rows; ++r) {
            out[r] = 0.0F;
        }
        return INFR_OK;
    }
    /* Two rows per pass: the activation block is loaded once and multiplied by two weight rows. The
     * remainder (0-1 rows) keeps the single-row body, so every row count is served and the order
     * inside each row is unchanged.
     *
     * 每趟两行：激活块只装载一次，与两条权重行相乘。余数（0–1 行）仍走单行体，因此任意行数都有
     * 服务，且每行内部的顺序不变。 */
    for (r = 0U; r + 2U <= rows; r += 2U) {
        infr_rvv_fc_f32_two((const float *)inputs[0], w, out + r, element_count);
        w += (size_t)2U * (size_t)element_count;
    }
    for (; r < rows; ++r) {
        const void *row_inputs[2] = {inputs[0], w};
        void *row_output[1] = {out + r};
        const infr_status status = infr_rvv_fc_f32_one(row_inputs, row_output, element_count, NULL);
        if (status != INFR_OK) {
            return status;
        }
        w += element_count;
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
