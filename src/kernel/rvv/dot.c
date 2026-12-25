// Conan::ImportStart
#include <stdint.h>

#include "../scalar/scalar_internal.h"
#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] RVV int8 dot product that stops at the int32 accumulator.
 * @brief [zh] 停在 int32 累加器上的 RVV int8 点积。
 * @since 0.1.0
 */

#if defined(__riscv_vector)
#include <riscv_vector.h>

/**
 * @brief [en] int8 dot product into an int32 accumulator, bitwise equal to the scalar body.
 * @brief [zh] int8 点积写进 int32 累加器，与 scalar 体逐位相同。
 * @note [en] Same chain as `infr_rvv_fc_i8`: widening first, because multiplying in int8 lanes turns
 *            over almost immediately (two int8 values already reach 2^14) -- e8m1 to e16m2 for both
 *            operands, whose product is exact in int16, then `vwmacc` into int32 lanes, the
 *            reference's own accumulator width.
 * @note [zh] 与 `infr_rvv_fc_i8` 同一条链路：先加宽，因为在 int8 车道上相乘几乎立刻回绕（两个 int8
 *            相乘已达 2^14）——两个操作数都 e8m1 到 e16m2，其乘积在 int16 里精确，再用 `vwmacc`
 *            累加进 int32 车道，正是参考自己的累加器宽度。
 * @since 0.1.0
 */
static int32_t infr_rvv_dot_row(const int8_t *x, const int8_t *w, uint32_t element_count) {
    int32_t total = 0;
    uint32_t i = 0U;

    if (element_count != 0U) {
        /* Tail undisturbed: `vsetvl` may return a shorter `vl` than `vlmax`, and the accumulator
         * lanes beyond it were initialized to zero, so the tail cannot be read as garbage.
         *
         * 尾部不受扰动：`vsetvl` 可能返回比 `vlmax` 更短的 `vl`，而它之外的车道已初始化为零，
         * 因此尾部不会被当作垃圾读进来。 */
        const size_t vlmax = __riscv_vsetvl_e32m4((size_t)element_count);
        vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vlmax);

        while (i < element_count) {
            const size_t vl = __riscv_vsetvl_e8m1((size_t)(element_count - i));
            const vint16m2_t wx = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(&x[i], vl), vl);
            const vint16m2_t ww = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(&w[i], vl), vl);
            acc = __riscv_vwmacc_vv_i32m4_tu(acc, wx, ww, vl);
            i += (uint32_t)vl;
        }
        {
            const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
            const vint32m1_t folded = __riscv_vredsum_vs_i32m4_i32m1(acc, zero, vlmax);
            total = (int32_t)__riscv_vmv_x_s_i32m1_i32(folded);
        }
    }
    return total;
}

/**
 * @brief [en] Reduce one `m8` int32 accumulator to a scalar by an ordered sum.
 * @brief [zh] 用一次性求和把一条 `m8` int32 累加器折成标量。
 * @note [en] Integer lanes do not reassociate, so this is the same value the single-row body's `m4`
 *            fold produces; only the lane width differs.
 * @note [zh] 整数车道不存在重排问题，所以这就是单行体 `m4` 归约给出的同一个值，差的只是车道宽度。
 * @since 0.1.0
 */
static int32_t infr_rvv_dot_fold_m8(vint32m8_t acc, size_t vl) {
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t folded = __riscv_vredsum_vs_i32m8_i32m1(acc, zero, vl);
    return (int32_t)__riscv_vmv_x_s_i32m1_i32(folded);
}

/**
 * @brief [en] Two int8 output rows per pass through one `m2` activation block.
 * @brief [zh] 一次算两个 int8 输出行，共用一条 `m2` 激活块。
 * @note [en] The activation block is loaded and widened once per pass and reused by two weight rows;
 *            `vwmacc`'s destination caps at `m8`, so the int8 inputs stay at `m2`. Each row keeps the
 *            single-row body's accumulation order (lane block by lane block, same widening into
 *            int32), so the integer result is bit-for-bit what that body produces.
 *            Measured 2026-12-11 (G-653): 0.4219 to 0.3592 instructions per MAC on the same
 *            9,437,184-MAC convolution.
 * @note [zh] 激活块每趟只装载、加宽一次，供两条权重行共用；`vwmacc` 的目的寄存器最大到 `m8`，
 *           所以 int8 输入停在 `m2`。每一行仍用单行体的累加顺序（逐车道块、同样加宽进 int32），
 *           因此整数结果与那个体逐位相同。2026-12-11 实测（G-653）：同一条 9,437,184 MAC 卷积上
 *           从 0.4219 降到 0.3592 条/MAC。
 * @since 0.1.0
 */
__attribute__((always_inline)) static inline void infr_rvv_dot_two(const int8_t *x, const int8_t *w,
                                                                   uint32_t element_count, int32_t *out) {
    const int8_t *px = x;
    const int8_t *p0 = w;
    const int8_t *p1 = w + element_count;
    size_t remaining = (size_t)element_count;
    const size_t vlmax = __riscv_vsetvl_e32m8(remaining);
    vint32m8_t a0 = __riscv_vmv_v_x_i32m8(0, vlmax);
    vint32m8_t a1 = __riscv_vmv_v_x_i32m8(0, vlmax);

    /* Steady state at a constant `vl`; the tail keeps the dynamic `vsetvl`.
     * 稳态用常量 `vl`；尾巴保留动态 `vsetvl`。 */
    size_t vl = vlmax;
    while (remaining >= vl) {
        const vint16m4_t vx = __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(px, vl), vl);
        a0 = __riscv_vwmacc_vv_i32m8_tu(a0, vx, __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(p0, vl), vl), vl);
        a1 = __riscv_vwmacc_vv_i32m8_tu(a1, vx, __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(p1, vl), vl), vl);
        px += vl;
        p0 += vl;
        p1 += vl;
        remaining -= vl;
    }
    while (remaining != 0U) {
        vl = __riscv_vsetvl_e8m2(remaining);
        const vint16m4_t vx = __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(px, vl), vl);
        a0 = __riscv_vwmacc_vv_i32m8_tu(a0, vx, __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(p0, vl), vl), vl);
        a1 = __riscv_vwmacc_vv_i32m8_tu(a1, vx, __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(p1, vl), vl), vl);
        px += vl;
        p0 += vl;
        p1 += vl;
        remaining -= vl;
    }
    out[0] = infr_rvv_dot_fold_m8(a0, vlmax);
    out[1] = infr_rvv_dot_fold_m8(a1, vlmax);
}

infr_status infr_rvv_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant) {
    const int8_t *x;
    const int8_t *w;
    int32_t *out;
    uint32_t rows;
    uint32_t r;
    uint32_t pixels;
    uint32_t p;

    /* `quant->channel_count` rows in one call, the reading the scalar body defines: the row loop sits
     * outside the vector path, so `vsetvl` and the fold are untouched.
     *
     * `quant->channel_count` 指定一次调用算几行，读法由 scalar 体定义：行循环在向量路径
     * **外面**，所以 `vsetvl` 和归约都没动。 */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    x = (const int8_t *)inputs[0];
    w = (const int8_t *)inputs[1];
    out = (int32_t *)outputs[0];
    rows = (quant != NULL && quant->channel_count != 0U) ? quant->channel_count : 1U;
    pixels = (quant != NULL && quant->pixel_count > 1U) ? quant->pixel_count : 1U;
    for (p = 0U; p < pixels; ++p) {
        const int8_t *wp = w;
        /* Blocks of two rows: one load and one widening of `x` now answer two output channels; the
         * remainder (0-1 rows) keeps the single-row body. Per-row order is unchanged.
         *
         * 每两行一块：`x` 只装载、加宽一次就回答两个输出通道；余数（0–1 行）仍走单行体。
         * 每行内部的顺序不变。 */
        r = 0U;
        for (; r + 2U <= rows; r += 2U) {
            infr_rvv_dot_two(x, wp, element_count, out + r);
            wp += (size_t)2U * (size_t)element_count;
        }
        for (; r < rows; ++r) {
            out[r] = infr_rvv_dot_row(x, wp, element_count);
            wp += element_count;
        }
        out += rows;
        x += element_count;
    }
    return INFR_OK;
}

#endif /* __riscv_vector */
