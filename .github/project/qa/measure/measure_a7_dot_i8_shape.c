/* Candidate shapes for the ARMv7 **int8** dot body, priced before any of them
 * is written into `src/kernel/arm_neon/dot.c`.
 *
 * Why this file exists. G-642 gave the ARMv7 leg its opponent column and G-643
 * closed the fp32 half of it (packed weights, 0.9153 -> 0.6991 per MAC). The
 * int8 half is still the widest row in the table: 0.6017 against XNNPACK's
 * 0.37349 on `cortex-a7`. 96.0% of it sits in `infr_arm_neon_dot_i8`, whose
 * hot loop is **35 instructions for 64 MACs** -- four rows, sixteen elements,
 * eight `vmull` + eight `vpadal` + five loads + the high-half extraction + the
 * loop's own bookkeeping.
 *
 * The question this file answers: how much of that 35 is per-pass overhead that
 * a wider row block amortises? Eight rows per pass answers twice as many MACs
 * for one activation load, one counter bump and one branch instead of two.
 *
 *   0.547 = 35/64  today's compiled loop
 *   0.406 = 52/128 the same arithmetic with eight rows per pass (estimated)
 *
 * Every body here sums in the same order -- `vpadalq` folds the same int16
 * products into the same accumulator in the same sequence -- so the checksums
 * must agree exactly; a body that changes one is not a candidate.
 *
 * 这个文件给 ARMv7 的 **int8** 点积体先定价：G-643 收掉了 fp32 那一半，int8
 * 仍是全表最宽的一行（0.6017 对 0.37349），而其中 96.0% 在
 * `infr_arm_neon_dot_i8` 里——热循环 **35 条答 64 次乘加**。本文件问的是：这 35
 * 条里有多少是"每 64 次乘加付一次"的固定项，八行一轮能不能把它摊薄。
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <arm_neon.h>

#define PIXELS 256U
#define ROWS 64U
#define K 576U
#define MACS ((size_t)PIXELS * ROWS * K) /* 9,437,184 */

static int8_t g_x[PIXELS * K];
static int8_t g_w[ROWS * K];
static int32_t g_out[ROWS];
static int8_t g_wb[ROWS * K]; /* the same weights, block-major: per 16-element block the eight
                                 rows of a row-block sit contiguously */

static void fill(void) {
    uint32_t i;
    for (i = 0U; i < PIXELS * K; ++i) {
        g_x[i] = (int8_t)((int32_t)(i % 11U) - 5);
    }
    for (i = 0U; i < ROWS * K; ++i) {
        g_w[i] = (int8_t)((int32_t)(i % 7U) - 3);
    }
    {
        uint32_t rb, b, r, j;
        const uint32_t blocks = K / 16U;
        for (rb = 0U; rb < ROWS; rb += 8U) {
            for (b = 0U; b < blocks; ++b) {
                for (r = 0U; r < 8U; ++r) {
                    for (j = 0U; j < 16U; ++j) {
                        g_wb[(size_t)(rb / 8U) * blocks * 128U + (size_t)b * 128U + r * 16U + j] =
                            g_w[(size_t)(rb + r) * K + b * 16U + j];
                    }
                }
            }
        }
    }
}

/* D0 -- the shipped shape: four rows, sixteen elements per pass. Copied from
 * `infr_arm_neon_dot_four`'s 32-bit arm with nothing added, so the baseline is
 * this build's own number. */
static void body_d0(const int8_t *x, const int8_t *w, uint32_t k, int32_t *out) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    const int8_t *w1 = w + k;
    const int8_t *w2 = w1 + k;
    const int8_t *w3 = w2 + k;
    uint32_t i = 0U;
    for (; i + 16U <= k; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        const int8x16_t b0 = vld1q_s8(w + i);
        const int8x16_t b1 = vld1q_s8(w1 + i);
        const int8x16_t b2 = vld1q_s8(w2 + i);
        const int8x16_t b3 = vld1q_s8(w3 + i);
        const int8x8_t lo = vget_low_s8(vx);
        const int8x8_t hi = vget_high_s8(vx);
        acc0 = vpadalq_s16(acc0, vmull_s8(lo, vget_low_s8(b0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(hi, vget_high_s8(b0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(lo, vget_low_s8(b1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(hi, vget_high_s8(b1)));
        acc2 = vpadalq_s16(acc2, vmull_s8(lo, vget_low_s8(b2)));
        acc2 = vpadalq_s16(acc2, vmull_s8(hi, vget_high_s8(b2)));
        acc3 = vpadalq_s16(acc3, vmull_s8(lo, vget_low_s8(b3)));
        acc3 = vpadalq_s16(acc3, vmull_s8(hi, vget_high_s8(b3)));
    }
    out[0] = (vgetq_lane_s32(acc0, 0) + vgetq_lane_s32(acc0, 1)) +
             (vgetq_lane_s32(acc0, 2) + vgetq_lane_s32(acc0, 3));
    out[1] = (vgetq_lane_s32(acc1, 0) + vgetq_lane_s32(acc1, 1)) +
             (vgetq_lane_s32(acc1, 2) + vgetq_lane_s32(acc1, 3));
    out[2] = (vgetq_lane_s32(acc2, 0) + vgetq_lane_s32(acc2, 1)) +
             (vgetq_lane_s32(acc2, 2) + vgetq_lane_s32(acc2, 3));
    out[3] = (vgetq_lane_s32(acc3, 0) + vgetq_lane_s32(acc3, 1)) +
             (vgetq_lane_s32(acc3, 2) + vgetq_lane_s32(acc3, 3));
}

/* D1 -- eight rows per pass: the same arithmetic, twice the rows, so one
 * activation load and one round of bookkeeping answer 128 MACs instead of 64.
 * Accumulator 0 still sees exactly the products accumulator 0 saw before. */
static void body_d1(const int8_t *x, const int8_t *w, uint32_t k, int32_t *out) {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
    int32x4_t acc4 = vdupq_n_s32(0), acc5 = vdupq_n_s32(0);
    int32x4_t acc6 = vdupq_n_s32(0), acc7 = vdupq_n_s32(0);
    const int8_t *w1 = w + k, *w2 = w1 + k, *w3 = w2 + k;
    const int8_t *w4 = w3 + k, *w5 = w4 + k, *w6 = w5 + k, *w7 = w6 + k;
    uint32_t i = 0U;
    for (; i + 16U <= k; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        const int8x16_t b0 = vld1q_s8(w + i);
        const int8x16_t b1 = vld1q_s8(w1 + i);
        const int8x16_t b2 = vld1q_s8(w2 + i);
        const int8x16_t b3 = vld1q_s8(w3 + i);
        const int8x16_t b4 = vld1q_s8(w4 + i);
        const int8x16_t b5 = vld1q_s8(w5 + i);
        const int8x16_t b6 = vld1q_s8(w6 + i);
        const int8x16_t b7 = vld1q_s8(w7 + i);
        const int8x8_t lo = vget_low_s8(vx);
        const int8x8_t hi = vget_high_s8(vx);
        acc0 = vpadalq_s16(acc0, vmull_s8(lo, vget_low_s8(b0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(hi, vget_high_s8(b0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(lo, vget_low_s8(b1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(hi, vget_high_s8(b1)));
        acc2 = vpadalq_s16(acc2, vmull_s8(lo, vget_low_s8(b2)));
        acc2 = vpadalq_s16(acc2, vmull_s8(hi, vget_high_s8(b2)));
        acc3 = vpadalq_s16(acc3, vmull_s8(lo, vget_low_s8(b3)));
        acc3 = vpadalq_s16(acc3, vmull_s8(hi, vget_high_s8(b3)));
        acc4 = vpadalq_s16(acc4, vmull_s8(lo, vget_low_s8(b4)));
        acc4 = vpadalq_s16(acc4, vmull_s8(hi, vget_high_s8(b4)));
        acc5 = vpadalq_s16(acc5, vmull_s8(lo, vget_low_s8(b5)));
        acc5 = vpadalq_s16(acc5, vmull_s8(hi, vget_high_s8(b5)));
        acc6 = vpadalq_s16(acc6, vmull_s8(lo, vget_low_s8(b6)));
        acc6 = vpadalq_s16(acc6, vmull_s8(hi, vget_high_s8(b6)));
        acc7 = vpadalq_s16(acc7, vmull_s8(lo, vget_low_s8(b7)));
        acc7 = vpadalq_s16(acc7, vmull_s8(hi, vget_high_s8(b7)));
    }
    out[0] = (vgetq_lane_s32(acc0, 0) + vgetq_lane_s32(acc0, 1)) +
             (vgetq_lane_s32(acc0, 2) + vgetq_lane_s32(acc0, 3));
    out[1] = (vgetq_lane_s32(acc1, 0) + vgetq_lane_s32(acc1, 1)) +
             (vgetq_lane_s32(acc1, 2) + vgetq_lane_s32(acc1, 3));
    out[2] = (vgetq_lane_s32(acc2, 0) + vgetq_lane_s32(acc2, 1)) +
             (vgetq_lane_s32(acc2, 2) + vgetq_lane_s32(acc2, 3));
    out[3] = (vgetq_lane_s32(acc3, 0) + vgetq_lane_s32(acc3, 1)) +
             (vgetq_lane_s32(acc3, 2) + vgetq_lane_s32(acc3, 3));
    out[4] = (vgetq_lane_s32(acc4, 0) + vgetq_lane_s32(acc4, 1)) +
             (vgetq_lane_s32(acc4, 2) + vgetq_lane_s32(acc4, 3));
    out[5] = (vgetq_lane_s32(acc5, 0) + vgetq_lane_s32(acc5, 1)) +
             (vgetq_lane_s32(acc5, 2) + vgetq_lane_s32(acc5, 3));
    out[6] = (vgetq_lane_s32(acc6, 0) + vgetq_lane_s32(acc6, 1)) +
             (vgetq_lane_s32(acc6, 2) + vgetq_lane_s32(acc6, 3));
    out[7] = (vgetq_lane_s32(acc7, 0) + vgetq_lane_s32(acc7, 1)) +
             (vgetq_lane_s32(acc7, 2) + vgetq_lane_s32(acc7, 3));
}

/* D2 -- eight rows again, but each weight vector is consumed as soon as it is
 * loaded instead of being brought in eight at a time: on a 32-bit build the
 * eight loads of D1 stay live and push the accumulators out of the register
 * bank, which is the failure G-594 recorded for the fp32 block once already. */
static void body_d2(const int8_t *x, const int8_t *w, uint32_t k, int32_t *out) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0);
    int32x4_t a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
    const int8_t *w1 = w + k, *w2 = w1 + k, *w3 = w2 + k;
    const int8_t *w4 = w3 + k, *w5 = w4 + k, *w6 = w5 + k, *w7 = w6 + k;
    uint32_t i = 0U;
#define ROW(ACC, WP)                                                                               \
    do {                                                                                            \
        const int8x16_t b = vld1q_s8((WP) + i);                                                     \
        ACC = vpadalq_s16(ACC, vmull_s8(lo, vget_low_s8(b)));                                       \
        ACC = vpadalq_s16(ACC, vmull_s8(hi, vget_high_s8(b)));                                      \
    } while (0)
    for (; i + 16U <= k; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        const int8x8_t lo = vget_low_s8(vx);
        const int8x8_t hi = vget_high_s8(vx);
        ROW(a0, w);
        ROW(a1, w1);
        ROW(a2, w2);
        ROW(a3, w3);
        ROW(a4, w4);
        ROW(a5, w5);
        ROW(a6, w6);
        ROW(a7, w7);
    }
#undef ROW
    out[0] = (vgetq_lane_s32(a0, 0) + vgetq_lane_s32(a0, 1)) +
             (vgetq_lane_s32(a0, 2) + vgetq_lane_s32(a0, 3));
    out[1] = (vgetq_lane_s32(a1, 0) + vgetq_lane_s32(a1, 1)) +
             (vgetq_lane_s32(a1, 2) + vgetq_lane_s32(a1, 3));
    out[2] = (vgetq_lane_s32(a2, 0) + vgetq_lane_s32(a2, 1)) +
             (vgetq_lane_s32(a2, 2) + vgetq_lane_s32(a2, 3));
    out[3] = (vgetq_lane_s32(a3, 0) + vgetq_lane_s32(a3, 1)) +
             (vgetq_lane_s32(a3, 2) + vgetq_lane_s32(a3, 3));
    out[4] = (vgetq_lane_s32(a4, 0) + vgetq_lane_s32(a4, 1)) +
             (vgetq_lane_s32(a4, 2) + vgetq_lane_s32(a4, 3));
    out[5] = (vgetq_lane_s32(a5, 0) + vgetq_lane_s32(a5, 1)) +
             (vgetq_lane_s32(a5, 2) + vgetq_lane_s32(a5, 3));
    out[6] = (vgetq_lane_s32(a6, 0) + vgetq_lane_s32(a6, 1)) +
             (vgetq_lane_s32(a6, 2) + vgetq_lane_s32(a6, 3));
    out[7] = (vgetq_lane_s32(a7, 0) + vgetq_lane_s32(a7, 1)) +
             (vgetq_lane_s32(a7, 2) + vgetq_lane_s32(a7, 3));
}

/* D3 -- the shipped four rows, but the k loop unrolled twice: the same 21
 * instructions of arithmetic and loads answer 128 MACs for two counter bumps
 * and two branches instead of four. */
static void body_d3(const int8_t *x, const int8_t *w, uint32_t k, int32_t *out) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0);
    const int8_t *w1 = w + k, *w2 = w1 + k, *w3 = w2 + k;
    uint32_t i = 0U;
    for (; i + 32U <= k; i += 32U) {
        int u;
        for (u = 0; u < 32; u += 16) {
            const int8x16_t vx = vld1q_s8(x + i + u);
            const int8x16_t b0 = vld1q_s8(w + i + u);
            const int8x16_t b1 = vld1q_s8(w1 + i + u);
            const int8x16_t b2 = vld1q_s8(w2 + i + u);
            const int8x16_t b3 = vld1q_s8(w3 + i + u);
            const int8x8_t lo = vget_low_s8(vx);
            const int8x8_t hi = vget_high_s8(vx);
            a0 = vpadalq_s16(a0, vmull_s8(lo, vget_low_s8(b0)));
            a0 = vpadalq_s16(a0, vmull_s8(hi, vget_high_s8(b0)));
            a1 = vpadalq_s16(a1, vmull_s8(lo, vget_low_s8(b1)));
            a1 = vpadalq_s16(a1, vmull_s8(hi, vget_high_s8(b1)));
            a2 = vpadalq_s16(a2, vmull_s8(lo, vget_low_s8(b2)));
            a2 = vpadalq_s16(a2, vmull_s8(hi, vget_high_s8(b2)));
            a3 = vpadalq_s16(a3, vmull_s8(lo, vget_low_s8(b3)));
            a3 = vpadalq_s16(a3, vmull_s8(hi, vget_high_s8(b3)));
        }
    }
    out[0] = (vgetq_lane_s32(a0, 0) + vgetq_lane_s32(a0, 1)) +
             (vgetq_lane_s32(a0, 2) + vgetq_lane_s32(a0, 3));
    out[1] = (vgetq_lane_s32(a1, 0) + vgetq_lane_s32(a1, 1)) +
             (vgetq_lane_s32(a1, 2) + vgetq_lane_s32(a1, 3));
    out[2] = (vgetq_lane_s32(a2, 0) + vgetq_lane_s32(a2, 1)) +
             (vgetq_lane_s32(a2, 2) + vgetq_lane_s32(a2, 3));
    out[3] = (vgetq_lane_s32(a3, 0) + vgetq_lane_s32(a3, 1)) +
             (vgetq_lane_s32(a3, 2) + vgetq_lane_s32(a3, 3));
}

/* D4 -- eight rows with the weight pointers advanced instead of recomputed:
 * `(WP) + i` makes the compiler redo eight address calculations per pass,
 * which is what the trace shows (20 integer instructions in a 60-instruction
 * loop). */
static void body_d4(const int8_t *x, const int8_t *w, uint32_t k, int32_t *out) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0);
    int32x4_t a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
    const int8_t *p0 = w;
    const int8_t *p1 = p0 + k, *p2 = p1 + k, *p3 = p2 + k;
    const int8_t *p4 = p3 + k, *p5 = p4 + k, *p6 = p5 + k, *p7 = p6 + k;
    const int8_t *xp = x;
    uint32_t n = k;
#define ROWADV(ACC, P)                                                                             \
    do {                                                                                            \
        ACC = vpadalq_s16(ACC, vmull_s8(lo, vget_low_s8(vld1q_s8(P))));                             \
        ACC = vpadalq_s16(ACC, vmull_s8(hi, vget_high_s8(vld1q_s8(P))));                            \
        (P) += 16;                                                                                  \
    } while (0)
    while (n >= 16U) {
        const int8x16_t vx = vld1q_s8(xp);
        const int8x8_t lo = vget_low_s8(vx);
        const int8x8_t hi = vget_high_s8(vx);
        xp += 16;
        n -= 16U;
        ROWADV(a0, p0);
        ROWADV(a1, p1);
        ROWADV(a2, p2);
        ROWADV(a3, p3);
        ROWADV(a4, p4);
        ROWADV(a5, p5);
        ROWADV(a6, p6);
        ROWADV(a7, p7);
    }
#undef ROWADV
    out[0] = (vgetq_lane_s32(a0, 0) + vgetq_lane_s32(a0, 1)) +
             (vgetq_lane_s32(a0, 2) + vgetq_lane_s32(a0, 3));
    out[1] = (vgetq_lane_s32(a1, 0) + vgetq_lane_s32(a1, 1)) +
             (vgetq_lane_s32(a1, 2) + vgetq_lane_s32(a1, 3));
    out[2] = (vgetq_lane_s32(a2, 0) + vgetq_lane_s32(a2, 1)) +
             (vgetq_lane_s32(a2, 2) + vgetq_lane_s32(a2, 3));
    out[3] = (vgetq_lane_s32(a3, 0) + vgetq_lane_s32(a3, 1)) +
             (vgetq_lane_s32(a3, 2) + vgetq_lane_s32(a3, 3));
    out[4] = (vgetq_lane_s32(a4, 0) + vgetq_lane_s32(a4, 1)) +
             (vgetq_lane_s32(a4, 2) + vgetq_lane_s32(a4, 3));
    out[5] = (vgetq_lane_s32(a5, 0) + vgetq_lane_s32(a5, 1)) +
             (vgetq_lane_s32(a5, 2) + vgetq_lane_s32(a5, 3));
    out[6] = (vgetq_lane_s32(a6, 0) + vgetq_lane_s32(a6, 1)) +
             (vgetq_lane_s32(a6, 2) + vgetq_lane_s32(a6, 3));
    out[7] = (vgetq_lane_s32(a7, 0) + vgetq_lane_s32(a7, 1)) +
             (vgetq_lane_s32(a7, 2) + vgetq_lane_s32(a7, 3));
}

/* D5 -- block-major weights: one pointer, eight immediate offsets. The eight
 * loads of D2 each need their own address; here they are `[p]`, `[p+16]`, ...
 * and the loop advances one pointer by 128 bytes. This is the candidate that
 * would need a layout value of its own, so it is priced before it is wanted. */
static void body_d5(const int8_t *x, const int8_t *w, uint32_t k, int32_t *out) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0);
    int32x4_t a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
    const int8_t *p = w;
    const int8_t *xp = x;
    uint32_t n = k;
    while (n >= 16U) {
        const int8x16_t vx = vld1q_s8(xp);
        const int8x8_t lo = vget_low_s8(vx);
        const int8x8_t hi = vget_high_s8(vx);
        const int8x16_t b0 = vld1q_s8(p);
        const int8x16_t b1 = vld1q_s8(p + 16);
        const int8x16_t b2 = vld1q_s8(p + 32);
        const int8x16_t b3 = vld1q_s8(p + 48);
        const int8x16_t b4 = vld1q_s8(p + 64);
        const int8x16_t b5 = vld1q_s8(p + 80);
        const int8x16_t b6 = vld1q_s8(p + 96);
        const int8x16_t b7 = vld1q_s8(p + 112);
        a0 = vpadalq_s16(a0, vmull_s8(lo, vget_low_s8(b0)));
        a0 = vpadalq_s16(a0, vmull_s8(hi, vget_high_s8(b0)));
        a1 = vpadalq_s16(a1, vmull_s8(lo, vget_low_s8(b1)));
        a1 = vpadalq_s16(a1, vmull_s8(hi, vget_high_s8(b1)));
        a2 = vpadalq_s16(a2, vmull_s8(lo, vget_low_s8(b2)));
        a2 = vpadalq_s16(a2, vmull_s8(hi, vget_high_s8(b2)));
        a3 = vpadalq_s16(a3, vmull_s8(lo, vget_low_s8(b3)));
        a3 = vpadalq_s16(a3, vmull_s8(hi, vget_high_s8(b3)));
        a4 = vpadalq_s16(a4, vmull_s8(lo, vget_low_s8(b4)));
        a4 = vpadalq_s16(a4, vmull_s8(hi, vget_high_s8(b4)));
        a5 = vpadalq_s16(a5, vmull_s8(lo, vget_low_s8(b5)));
        a5 = vpadalq_s16(a5, vmull_s8(hi, vget_high_s8(b5)));
        a6 = vpadalq_s16(a6, vmull_s8(lo, vget_low_s8(b6)));
        a6 = vpadalq_s16(a6, vmull_s8(hi, vget_high_s8(b6)));
        a7 = vpadalq_s16(a7, vmull_s8(lo, vget_low_s8(b7)));
        a7 = vpadalq_s16(a7, vmull_s8(hi, vget_high_s8(b7)));
        xp += 16;
        p += 128;
        n -= 16U;
    }
    out[0] = (vgetq_lane_s32(a0, 0) + vgetq_lane_s32(a0, 1)) +
             (vgetq_lane_s32(a0, 2) + vgetq_lane_s32(a0, 3));
    out[1] = (vgetq_lane_s32(a1, 0) + vgetq_lane_s32(a1, 1)) +
             (vgetq_lane_s32(a1, 2) + vgetq_lane_s32(a1, 3));
    out[2] = (vgetq_lane_s32(a2, 0) + vgetq_lane_s32(a2, 1)) +
             (vgetq_lane_s32(a2, 2) + vgetq_lane_s32(a2, 3));
    out[3] = (vgetq_lane_s32(a3, 0) + vgetq_lane_s32(a3, 1)) +
             (vgetq_lane_s32(a3, 2) + vgetq_lane_s32(a3, 3));
    out[4] = (vgetq_lane_s32(a4, 0) + vgetq_lane_s32(a4, 1)) +
             (vgetq_lane_s32(a4, 2) + vgetq_lane_s32(a4, 3));
    out[5] = (vgetq_lane_s32(a5, 0) + vgetq_lane_s32(a5, 1)) +
             (vgetq_lane_s32(a5, 2) + vgetq_lane_s32(a5, 3));
    out[6] = (vgetq_lane_s32(a6, 0) + vgetq_lane_s32(a6, 1)) +
             (vgetq_lane_s32(a6, 2) + vgetq_lane_s32(a6, 3));
    out[7] = (vgetq_lane_s32(a7, 0) + vgetq_lane_s32(a7, 1)) +
             (vgetq_lane_s32(a7, 2) + vgetq_lane_s32(a7, 3));
}

/* D6 -- the eight-row body written as one inline-assembly loop. The trace says
 * the compiled body spends 20 of its 60 instructions moving eight weight
 * pointers; in assembly each load is a post-indexed `vld1.8 {q}, [r]!`, so the
 * pointer arithmetic is part of the load and the pass is 43 instructions:
 * 8x (1 load + 2 vmull + 2 vpadal) + 1 activation load + 2 loop control.
 * Same products, same `vpadal` order, same reduction.
 *
 * 八行体写成一条内联汇编循环：trace 显示编译体 60 条里有 20 条在搬八个权重指针；
 * 汇编里每条装载都是后索引 `vld1.8 {q}, [r]!`，指针算术并进装载本身，一轮 43 条。 */
static void body_d6(const int8_t *x, const int8_t *w, uint32_t k, int32_t *out) {
    int32_t lane[32];
    int32_t *op = lane;
    const int8_t *p0 = w;
    const int8_t *p1 = p0 + k;
    const int8_t *p2 = p1 + k;
    const int8_t *p3 = p2 + k;
    const int8_t *p4 = p3 + k;
    const int8_t *p5 = p4 + k;
    const int8_t *p6 = p5 + k;
    const int8_t *p7 = p6 + k;
    uint32_t n = k;
    if ((k % 16U) != 0U) {
        body_d2(x, w, k, out);
        return;
    }
    __asm__ volatile(
        "veor q0, q0, q0\n\t"
        "veor q1, q1, q1\n\t"
        "veor q2, q2, q2\n\t"
        "veor q3, q3, q3\n\t"
        "veor q4, q4, q4\n\t"
        "veor q5, q5, q5\n\t"
        "veor q6, q6, q6\n\t"
        "veor q7, q7, q7\n\t"
        "1:\n\t"
        "vld1.8 {d16, d17}, [%[xp]]!\n\t"
        "vld1.8 {d18, d19}, [%[p0]]!\n\t"
        "vmull.s8 q10, d16, d18\n\t"
        "vpadal.s16 q0, q10\n\t"
        "vmull.s8 q10, d17, d19\n\t"
        "vpadal.s16 q0, q10\n\t"
        "vld1.8 {d18, d19}, [%[p1]]!\n\t"
        "vmull.s8 q10, d16, d18\n\t"
        "vpadal.s16 q1, q10\n\t"
        "vmull.s8 q10, d17, d19\n\t"
        "vpadal.s16 q1, q10\n\t"
        "vld1.8 {d18, d19}, [%[p2]]!\n\t"
        "vmull.s8 q10, d16, d18\n\t"
        "vpadal.s16 q2, q10\n\t"
        "vmull.s8 q10, d17, d19\n\t"
        "vpadal.s16 q2, q10\n\t"
        "vld1.8 {d18, d19}, [%[p3]]!\n\t"
        "vmull.s8 q10, d16, d18\n\t"
        "vpadal.s16 q3, q10\n\t"
        "vmull.s8 q10, d17, d19\n\t"
        "vpadal.s16 q3, q10\n\t"
        "vld1.8 {d18, d19}, [%[p4]]!\n\t"
        "vmull.s8 q10, d16, d18\n\t"
        "vpadal.s16 q4, q10\n\t"
        "vmull.s8 q10, d17, d19\n\t"
        "vpadal.s16 q4, q10\n\t"
        "vld1.8 {d18, d19}, [%[p5]]!\n\t"
        "vmull.s8 q10, d16, d18\n\t"
        "vpadal.s16 q5, q10\n\t"
        "vmull.s8 q10, d17, d19\n\t"
        "vpadal.s16 q5, q10\n\t"
        "vld1.8 {d18, d19}, [%[p6]]!\n\t"
        "vmull.s8 q10, d16, d18\n\t"
        "vpadal.s16 q6, q10\n\t"
        "vmull.s8 q10, d17, d19\n\t"
        "vpadal.s16 q6, q10\n\t"
        "vld1.8 {d18, d19}, [%[p7]]!\n\t"
        "vmull.s8 q10, d16, d18\n\t"
        "vpadal.s16 q7, q10\n\t"
        "vmull.s8 q10, d17, d19\n\t"
        "vpadal.s16 q7, q10\n\t"
        "subs %[n], %[n], #16\n\t"
        "bne 1b\n\t"
        "vst1.32 {q0, q1}, [%[o]]!\n\t"
        "vst1.32 {q2, q3}, [%[o]]!\n\t"
        "vst1.32 {q4, q5}, [%[o]]!\n\t"
        "vst1.32 {q6, q7}, [%[o]]!\n\t"
        : [xp] "+r"(x), [p0] "+r"(p0), [p1] "+r"(p1), [p2] "+r"(p2), [p3] "+r"(p3),
          [p4] "+r"(p4), [p5] "+r"(p5), [p6] "+r"(p6), [p7] "+r"(p7), [n] "+r"(n),
          [o] "+r"(op)
        :
        : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "cc", "memory");
    out[0] = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    out[1] = (lane[4] + lane[5]) + (lane[6] + lane[7]);
    out[2] = (lane[8] + lane[9]) + (lane[10] + lane[11]);
    out[3] = (lane[12] + lane[13]) + (lane[14] + lane[15]);
    out[4] = (lane[16] + lane[17]) + (lane[18] + lane[19]);
    out[5] = (lane[20] + lane[21]) + (lane[22] + lane[23]);
    out[6] = (lane[24] + lane[25]) + (lane[26] + lane[27]);
    out[7] = (lane[28] + lane[29]) + (lane[30] + lane[31]);
}

static double run(unsigned mode, unsigned reps) {
    double sum = 0.0;
    unsigned rep, p, r;
    for (rep = 0U; rep < reps; ++rep) {
        for (p = 0U; p < PIXELS; ++p) {
            const int8_t *x = g_x + (size_t)p * K;
            if (mode == 8U) {
                int q, rr;
                long ref[8];
                for (rr = 0; rr < 8; ++rr) {
                    long s = 0;
                    for (q = 0; q < 16; ++q) s += (long)x[q] * (long)g_w[(size_t)rr * K + q];
                    ref[rr] = s;
                }
                body_d6(x, g_w, 16U, g_out);
                for (rr = 0; rr < 8; ++rr) {
                    printf("row%d ref=%ld asm=%d %s\n", rr, ref[rr], g_out[rr],
                           ref[rr] == (long)g_out[rr] ? "OK" : "MISMATCH");
                }
                return 0.0;
            }
            if (mode == 7U) {
                int q;
                {
                    int q;
                    long s = 0;
                    for (q = 0; q < 16; ++q) s += (long)g_x[q] * (long)g_w[q];
                    printf("k16 scalar row0: %ld\n", s);
                }
                body_d2(x, g_w, 16U, g_out);
                printf("k16 d2:");
                for (q = 0; q < 8; ++q) printf(" %d", g_out[q]);
                printf("\n");
                body_d6(x, g_w, 16U, g_out);
                printf("k16 d6:");
                for (q = 0; q < 8; ++q) printf(" %d", g_out[q]);
                printf("\n");
                body_d2(x, g_w, K, g_out);
                printf("d2:");
                for (q = 0; q < 8; ++q) printf(" %d", g_out[q]);
                printf("\n");
                body_d6(x, g_w, K, g_out);
                printf("d6:");
                for (q = 0; q < 8; ++q) printf(" %d", g_out[q]);
                printf("\n");
                return 0.0;
            }
            if (mode == 0U) {
                for (r = 0U; r < ROWS; r += 4U) {
                    body_d0(x, g_w + (size_t)r * K, K, g_out + r);
                }
            } else if (mode == 1U) {
                for (r = 0U; r < ROWS; r += 8U) {
                    body_d1(x, g_w + (size_t)r * K, K, g_out + r);
                }
            } else if (mode == 2U) {
                for (r = 0U; r < ROWS; r += 8U) {
                    body_d2(x, g_w + (size_t)r * K, K, g_out + r);
                }
            } else if (mode == 3U) {
                for (r = 0U; r < ROWS; r += 4U) {
                    body_d3(x, g_w + (size_t)r * K, K, g_out + r);
                }
            } else if (mode == 4U) {
                for (r = 0U; r < ROWS; r += 8U) {
                    body_d4(x, g_w + (size_t)r * K, K, g_out + r);
                }
            } else if (mode == 5U) {
                for (r = 0U; r < ROWS; r += 8U) {
                    body_d5(x, g_wb + (size_t)(r / 8U) * (K / 16U) * 128U, K, g_out + r);
                }
            } else {
                for (r = 0U; r < ROWS; r += 8U) {
                    body_d6(x, g_w + (size_t)r * K, K, g_out + r);
                }
            }
            for (r = 0U; r < ROWS; ++r) {
                sum += (double)g_out[r];
            }
        }
    }
    printf("checksum=%.6f\n", sum);
    return sum;
}

int main(int argc, char **argv) {
    const unsigned mode = argc > 1 ? (unsigned)atoi(argv[1]) : 0U;
    const unsigned reps = argc > 2 ? (unsigned)atoi(argv[2]) : 1U;
    fill();
    run(mode, reps);
    return 0;
}
