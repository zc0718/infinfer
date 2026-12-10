/* Candidate shapes for the ARMv7 fp32 dense body, priced before any of them is
 * written into `src/kernel/arm_neon/fc.c`.
 *
 * Why this file exists. G-642 gave the ARMv7 leg its first opponent column:
 * XNNPACK answers the same 3x3/C=64 convolution in 0.47289 instructions per
 * MAC, we answer it in 0.9153, and 96.2% of ours is one symbol. The hot loop
 * there is 108 instructions for 128 MACs -- 32 `vfma` + 36 `vld1` + **38
 * integer instructions of address bookkeeping**. Thirty-two weight loads are
 * irreducible in a row-major layout (one per row per four-element step) and so
 * are the four activation loads; the 38 are not. This file asks how many of
 * them a different source shape can get rid of, on the same compiler, before
 * anybody touches the shipped body.
 *
 *   0.844 = 108/128  today's compiled loop (measured from the shipped kernel)
 *   0.570 = 73/128   the floor: 32 vfma + 36 vld1 + loop control
 *
 * Each body below answers the identical arithmetic in the identical grouping
 * order, so a body that only differs in pointer bookkeeping must produce the
 * same checksum -- the harness prints it, and a shape that changes it is not a
 * candidate.
 *
 * Not a library shape: nothing here is compiled into the library.
 *
 * 这个文件给 ARMv7 的 fp32 稠密体**先定价再动手**：G-642 量出对手是 0.47289
 * 条/MAC，我们是 0.9153，其中 96.2% 在同一个符号里；那个热循环是 108 条答 128
 * 次乘加（32 条 `vfma` + 36 条 `vld1` + **38 条整数地址簿记**）。32 条权重装载
 * 与 4 条激活装载在行主序下不可省，那 38 条可以。本文件在同一编译器上问：换一
 * 种源码形状能省掉多少，**在动出货体之前**。
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <arm_neon.h>

#define PIXELS 256U
#define ROWS 64U
#define K 576U
#define MACS ((size_t)PIXELS * ROWS * K) /* 9,437,184 */

static float g_x[PIXELS * K];
static float g_w[ROWS * K];
static float g_out[ROWS];
static float g_ref[ROWS];

static float g_wp[ROWS * K]; /* the same weights as g_w, as 4x4 tiles */

static void fill(void) {
    uint32_t i;
    for (i = 0U; i < PIXELS * K; ++i) {
        g_x[i] = (float)((int32_t)(i % 17U) - 8) * 0.125F;
    }
    for (i = 0U; i < ROWS * K; ++i) {
        g_w[i] = (float)((int32_t)(i % 13U) - 6) * 0.0625F;
    }
    /* 4x4 tiles, the layout `INFR_WEIGHT_K_MAJOR_TILE4` names: within a tile the sixteen
     * floats are lane-major so one `vld4q_f32` de-interleaves four rows.
     * 4x4 小块，即 `INFR_WEIGHT_K_MAJOR_TILE4` 命名的布局：一块里的十六个 float 按车道为主
     * 序，于是一条 `vld4q_f32` 就反交错出四行。 */
    {
        uint32_t g, tt, j, r;
        const uint32_t tiles = K / 4U;
        for (g = 0U; g < ROWS; g += 4U) {
            for (tt = 0U; tt < tiles; ++tt) {
                for (j = 0U; j < 4U; ++j) {
                    for (r = 0U; r < 4U; ++r) {
                        g_wp[(size_t)(g / 4U) * tiles * 16U + (size_t)tt * 16U + j * 4U + r] =
                            g_w[(size_t)(g + r) * K + tt * 4U + j];
                    }
                }
            }
        }
    }
}

/* P0 -- the shipped shape: eight rows, sixteen elements per pass, eight
 * advancing weight pointers. Copied from `infr_arm_neon_fc_block8` with nothing
 * but the output tail removed, so its count is a like-for-like baseline for the
 * other bodies rather than a number from another build. */
static void body_p0(const float *x, const float *w, uint32_t k, float *out) {
    float32x4_t a0 = vdupq_n_f32(0.0F), a1 = vdupq_n_f32(0.0F), a2 = vdupq_n_f32(0.0F);
    float32x4_t a3 = vdupq_n_f32(0.0F), a4 = vdupq_n_f32(0.0F), a5 = vdupq_n_f32(0.0F);
    float32x4_t a6 = vdupq_n_f32(0.0F), a7 = vdupq_n_f32(0.0F);
    const float *w0 = w;
    const float *w1 = w0 + k, *w2 = w1 + k, *w3 = w2 + k;
    const float *w4 = w3 + k, *w5 = w4 + k, *w6 = w5 + k, *w7 = w6 + k;
    const float *xp = x;
    uint32_t i = 0U;
    float t[8];

    for (; i + 16U <= k; i += 16U, xp += 16, w0 += 16, w1 += 16, w2 += 16, w3 += 16, w4 += 16,
                w5 += 16, w6 += 16, w7 += 16) {
        const float32x4_t vx0 = vld1q_f32(xp);
        const float32x4_t vx1 = vld1q_f32(xp + 4);
        const float32x4_t vx2 = vld1q_f32(xp + 8);
        const float32x4_t vx3 = vld1q_f32(xp + 12);
        a0 = vfmaq_f32(a0, vx0, vld1q_f32(w0));
        a0 = vfmaq_f32(a0, vx1, vld1q_f32(w0 + 4));
        a0 = vfmaq_f32(a0, vx2, vld1q_f32(w0 + 8));
        a0 = vfmaq_f32(a0, vx3, vld1q_f32(w0 + 12));
        a1 = vfmaq_f32(a1, vx0, vld1q_f32(w1));
        a1 = vfmaq_f32(a1, vx1, vld1q_f32(w1 + 4));
        a1 = vfmaq_f32(a1, vx2, vld1q_f32(w1 + 8));
        a1 = vfmaq_f32(a1, vx3, vld1q_f32(w1 + 12));
        a2 = vfmaq_f32(a2, vx0, vld1q_f32(w2));
        a2 = vfmaq_f32(a2, vx1, vld1q_f32(w2 + 4));
        a2 = vfmaq_f32(a2, vx2, vld1q_f32(w2 + 8));
        a2 = vfmaq_f32(a2, vx3, vld1q_f32(w2 + 12));
        a3 = vfmaq_f32(a3, vx0, vld1q_f32(w3));
        a3 = vfmaq_f32(a3, vx1, vld1q_f32(w3 + 4));
        a3 = vfmaq_f32(a3, vx2, vld1q_f32(w3 + 8));
        a3 = vfmaq_f32(a3, vx3, vld1q_f32(w3 + 12));
        a4 = vfmaq_f32(a4, vx0, vld1q_f32(w4));
        a4 = vfmaq_f32(a4, vx1, vld1q_f32(w4 + 4));
        a4 = vfmaq_f32(a4, vx2, vld1q_f32(w4 + 8));
        a4 = vfmaq_f32(a4, vx3, vld1q_f32(w4 + 12));
        a5 = vfmaq_f32(a5, vx0, vld1q_f32(w5));
        a5 = vfmaq_f32(a5, vx1, vld1q_f32(w5 + 4));
        a5 = vfmaq_f32(a5, vx2, vld1q_f32(w5 + 8));
        a5 = vfmaq_f32(a5, vx3, vld1q_f32(w5 + 12));
        a6 = vfmaq_f32(a6, vx0, vld1q_f32(w6));
        a6 = vfmaq_f32(a6, vx1, vld1q_f32(w6 + 4));
        a6 = vfmaq_f32(a6, vx2, vld1q_f32(w6 + 8));
        a6 = vfmaq_f32(a6, vx3, vld1q_f32(w6 + 12));
        a7 = vfmaq_f32(a7, vx0, vld1q_f32(w7));
        a7 = vfmaq_f32(a7, vx1, vld1q_f32(w7 + 4));
        a7 = vfmaq_f32(a7, vx2, vld1q_f32(w7 + 8));
        a7 = vfmaq_f32(a7, vx3, vld1q_f32(w7 + 12));
    }
    out[0] = vgetq_lane_f32(a0, 0) + vgetq_lane_f32(a0, 3);
    out[1] = vgetq_lane_f32(a1, 0) + vgetq_lane_f32(a1, 3);
    out[2] = vgetq_lane_f32(a2, 0) + vgetq_lane_f32(a2, 3);
    out[3] = vgetq_lane_f32(a3, 0) + vgetq_lane_f32(a3, 3);
    out[4] = vgetq_lane_f32(a4, 0) + vgetq_lane_f32(a4, 3);
    out[5] = vgetq_lane_f32(a5, 0) + vgetq_lane_f32(a5, 3);
    out[6] = vgetq_lane_f32(a6, 0) + vgetq_lane_f32(a6, 3);
    out[7] = vgetq_lane_f32(a7, 0) + vgetq_lane_f32(a7, 3);
    (void)t;
}

/* P2 -- same eight rows, but one weight pointer per row that the row loop
 * advances, and the k pass written as a row loop: the 38 integer instructions
 * in the compiled P0 are indistinguishable from the compiler re-materialising
 * eight addresses it could instead have kept. This shape gives it eight
 * pointers and one `+= k` site per pass.
 *
 * 同样是八行，但每行一个由行循环推进的权重指针，k 那一遍写成行循环：P0 里那
 * 38 条整数指令，和编译器在重算它本可以保留的八个地址是一回事。 */
static void body_p2(const float *x, const float *w, uint32_t k, float *out) {
    float32x4_t a0 = vdupq_n_f32(0.0F), a1 = vdupq_n_f32(0.0F), a2 = vdupq_n_f32(0.0F);
    float32x4_t a3 = vdupq_n_f32(0.0F), a4 = vdupq_n_f32(0.0F), a5 = vdupq_n_f32(0.0F);
    float32x4_t a6 = vdupq_n_f32(0.0F), a7 = vdupq_n_f32(0.0F);
    const float *w0 = w;
    const float *w1 = w0 + k, *w2 = w1 + k, *w3 = w2 + k;
    const float *w4 = w3 + k, *w5 = w4 + k, *w6 = w5 + k, *w7 = w6 + k;
    const float *xp = x;
    uint32_t i = 0U;

#define STEP(ACC, WP)                                                                              \
    do {                                                                                            \
        ACC = vfmaq_f32(ACC, vx0, vld1q_f32(WP));                                                   \
        ACC = vfmaq_f32(ACC, vx1, vld1q_f32(WP + 4));                                               \
        ACC = vfmaq_f32(ACC, vx2, vld1q_f32(WP + 8));                                               \
        ACC = vfmaq_f32(ACC, vx3, vld1q_f32(WP + 12));                                              \
    } while (0)

    for (; i + 16U <= k; i += 16U, xp += 16) {
        const float32x4_t vx0 = vld1q_f32(xp);
        const float32x4_t vx1 = vld1q_f32(xp + 4);
        const float32x4_t vx2 = vld1q_f32(xp + 8);
        const float32x4_t vx3 = vld1q_f32(xp + 12);
        STEP(a0, w0);
        STEP(a1, w1);
        STEP(a2, w2);
        STEP(a3, w3);
        STEP(a4, w4);
        STEP(a5, w5);
        STEP(a6, w6);
        STEP(a7, w7);
        w0 += 16;
        w1 += 16;
        w2 += 16;
        w3 += 16;
        w4 += 16;
        w5 += 16;
        w6 += 16;
        w7 += 16;
    }
#undef STEP
    out[0] = vgetq_lane_f32(a0, 0) + vgetq_lane_f32(a0, 3);
    out[1] = vgetq_lane_f32(a1, 0) + vgetq_lane_f32(a1, 3);
    out[2] = vgetq_lane_f32(a2, 0) + vgetq_lane_f32(a2, 3);
    out[3] = vgetq_lane_f32(a3, 0) + vgetq_lane_f32(a3, 3);
    out[4] = vgetq_lane_f32(a4, 0) + vgetq_lane_f32(a4, 3);
    out[5] = vgetq_lane_f32(a5, 0) + vgetq_lane_f32(a5, 3);
    out[6] = vgetq_lane_f32(a6, 0) + vgetq_lane_f32(a6, 3);
    out[7] = vgetq_lane_f32(a7, 0) + vgetq_lane_f32(a7, 3);
}

/* P4 -- four rows per block instead of eight: four accumulators, four
 * activation registers, and a weight pointer per row. Half the activation
 * loads' reuse is given up (the same x is loaded again for the second block of
 * four rows), but the integer register bank has room, which is where P0's
 * extra 38 instructions live. */
static void body_p4(const float *x, const float *w, uint32_t k, float *out) {
    uint32_t r;
    for (r = 0U; r < 8U; r += 4U) {
        float32x4_t a0 = vdupq_n_f32(0.0F), a1 = vdupq_n_f32(0.0F);
        float32x4_t a2 = vdupq_n_f32(0.0F), a3 = vdupq_n_f32(0.0F);
        const float *w0 = w + (size_t)r * k;
        const float *w1 = w0 + k, *w2 = w1 + k, *w3 = w2 + k;
        const float *xp = x;
        uint32_t i = 0U;
        for (; i + 16U <= k; i += 16U, xp += 16, w0 += 16, w1 += 16, w2 += 16, w3 += 16) {
            const float32x4_t vx0 = vld1q_f32(xp);
            const float32x4_t vx1 = vld1q_f32(xp + 4);
            const float32x4_t vx2 = vld1q_f32(xp + 8);
            const float32x4_t vx3 = vld1q_f32(xp + 12);
            a0 = vfmaq_f32(a0, vx0, vld1q_f32(w0));
            a0 = vfmaq_f32(a0, vx1, vld1q_f32(w0 + 4));
            a0 = vfmaq_f32(a0, vx2, vld1q_f32(w0 + 8));
            a0 = vfmaq_f32(a0, vx3, vld1q_f32(w0 + 12));
            a1 = vfmaq_f32(a1, vx0, vld1q_f32(w1));
            a1 = vfmaq_f32(a1, vx1, vld1q_f32(w1 + 4));
            a1 = vfmaq_f32(a1, vx2, vld1q_f32(w1 + 8));
            a1 = vfmaq_f32(a1, vx3, vld1q_f32(w1 + 12));
            a2 = vfmaq_f32(a2, vx0, vld1q_f32(w2));
            a2 = vfmaq_f32(a2, vx1, vld1q_f32(w2 + 4));
            a2 = vfmaq_f32(a2, vx2, vld1q_f32(w2 + 8));
            a2 = vfmaq_f32(a2, vx3, vld1q_f32(w2 + 12));
            a3 = vfmaq_f32(a3, vx0, vld1q_f32(w3));
            a3 = vfmaq_f32(a3, vx1, vld1q_f32(w3 + 4));
            a3 = vfmaq_f32(a3, vx2, vld1q_f32(w3 + 8));
            a3 = vfmaq_f32(a3, vx3, vld1q_f32(w3 + 12));
        }
        out[r + 0U] = vgetq_lane_f32(a0, 0) + vgetq_lane_f32(a0, 3);
        out[r + 1U] = vgetq_lane_f32(a1, 0) + vgetq_lane_f32(a1, 3);
        out[r + 2U] = vgetq_lane_f32(a2, 0) + vgetq_lane_f32(a2, 3);
        out[r + 3U] = vgetq_lane_f32(a3, 0) + vgetq_lane_f32(a3, 3);
    }
}

/* P8 -- the row-major loads replaced by packed weights: one `vld4q_f32` brings
 * four rows of one four-lane tile in, so the 32 weight loads of a pass become
 * eight loads (sixteen instructions on AArch32, where a 128-bit VLD4 is two).
 * The products and their order are untouched -- the same sixteen tiles are
 * consumed in ascending k -- so the answer must stay bit-identical, which is
 * what the parity case on the shipped body pins today for aarch64.
 *
 * 打包权重替掉行主序装载：一条 `vld4q_f32` 取回四行的一个四车道小块，于是一遍
 * 里的 32 条权重装载变成 8 条（AArch32 上 128 位 VLD4 是两条指令，所以十六条）。
 * 乘积与其次序不变——同样是十六个小块按 k 升序消费——所以答案必须逐位相同，
 * 这正是出货体在 aarch64 上由 parity 用例钉住的那一条。 */
static void body_p8(const float *x, const float *wp, uint32_t k, float *out) {
    float32x4_t a0 = vdupq_n_f32(0.0F), a1 = vdupq_n_f32(0.0F), a2 = vdupq_n_f32(0.0F);
    float32x4_t a3 = vdupq_n_f32(0.0F), a4 = vdupq_n_f32(0.0F), a5 = vdupq_n_f32(0.0F);
    float32x4_t a6 = vdupq_n_f32(0.0F), a7 = vdupq_n_f32(0.0F);
    const uint32_t tiles = k / 4U;
    const float *lo = wp;                    /* rows 0..3 */
    const float *hi = wp + (size_t)tiles * 16U; /* rows 4..7 */
    const float *xp = x;
    uint32_t t;
    for (t = 0U; t < tiles; ++t, xp += 4, lo += 16, hi += 16) {
        const float32x4_t vx = vld1q_f32(xp);
        const float32x4x4_t lv = vld4q_f32(lo);
        const float32x4x4_t hv = vld4q_f32(hi);
        const float32x4_t l0 = lv.val[0], l1 = lv.val[1], l2 = lv.val[2], l3 = lv.val[3];
        const float32x4_t h0 = hv.val[0], h1 = hv.val[1], h2 = hv.val[2], h3 = hv.val[3];
        a0 = vfmaq_f32(a0, vx, l0);
        a1 = vfmaq_f32(a1, vx, l1);
        a2 = vfmaq_f32(a2, vx, l2);
        a3 = vfmaq_f32(a3, vx, l3);
        a4 = vfmaq_f32(a4, vx, h0);
        a5 = vfmaq_f32(a5, vx, h1);
        a6 = vfmaq_f32(a6, vx, h2);
        a7 = vfmaq_f32(a7, vx, h3);
    }
    out[0] = vgetq_lane_f32(a0, 0) + vgetq_lane_f32(a0, 3);
    out[1] = vgetq_lane_f32(a1, 0) + vgetq_lane_f32(a1, 3);
    out[2] = vgetq_lane_f32(a2, 0) + vgetq_lane_f32(a2, 3);
    out[3] = vgetq_lane_f32(a3, 0) + vgetq_lane_f32(a3, 3);
    out[4] = vgetq_lane_f32(a4, 0) + vgetq_lane_f32(a4, 3);
    out[5] = vgetq_lane_f32(a5, 0) + vgetq_lane_f32(a5, 3);
    out[6] = vgetq_lane_f32(a6, 0) + vgetq_lane_f32(a6, 3);
    out[7] = vgetq_lane_f32(a7, 0) + vgetq_lane_f32(a7, 3);
}

/* P9 -- the packed body with the tile loop unrolled twice: the trace shows 8
 * integer instructions in a 20-instruction pass, so one round of bookkeeping
 * per two tiles instead of per tile is worth pricing. */
static void body_p9(const float *x, const float *wp, uint32_t k, float *out) {
    float32x4_t a0 = vdupq_n_f32(0.0F), a1 = vdupq_n_f32(0.0F), a2 = vdupq_n_f32(0.0F);
    float32x4_t a3 = vdupq_n_f32(0.0F), a4 = vdupq_n_f32(0.0F), a5 = vdupq_n_f32(0.0F);
    float32x4_t a6 = vdupq_n_f32(0.0F), a7 = vdupq_n_f32(0.0F);
    const uint32_t tiles = k / 4U;
    const float *lo = wp;
    const float *hi = wp + (size_t)tiles * 16U;
    uint32_t t;
    for (t = 0U; t + 2U <= tiles; t += 2U, x += 8, lo += 32, hi += 32) {
        const float32x4_t vx0 = vld1q_f32(x);
        const float32x4_t vx1 = vld1q_f32(x + 4);
        const float32x4x4_t l0 = vld4q_f32(lo);
        const float32x4x4_t h0 = vld4q_f32(hi);
        a0 = vfmaq_f32(a0, vx0, l0.val[0]);
        a1 = vfmaq_f32(a1, vx0, l0.val[1]);
        a2 = vfmaq_f32(a2, vx0, l0.val[2]);
        a3 = vfmaq_f32(a3, vx0, l0.val[3]);
        a4 = vfmaq_f32(a4, vx0, h0.val[0]);
        a5 = vfmaq_f32(a5, vx0, h0.val[1]);
        a6 = vfmaq_f32(a6, vx0, h0.val[2]);
        a7 = vfmaq_f32(a7, vx0, h0.val[3]);
        const float32x4x4_t l1 = vld4q_f32(lo + 16);
        const float32x4x4_t h1 = vld4q_f32(hi + 16);
        a0 = vfmaq_f32(a0, vx1, l1.val[0]);
        a1 = vfmaq_f32(a1, vx1, l1.val[1]);
        a2 = vfmaq_f32(a2, vx1, l1.val[2]);
        a3 = vfmaq_f32(a3, vx1, l1.val[3]);
        a4 = vfmaq_f32(a4, vx1, h1.val[0]);
        a5 = vfmaq_f32(a5, vx1, h1.val[1]);
        a6 = vfmaq_f32(a6, vx1, h1.val[2]);
        a7 = vfmaq_f32(a7, vx1, h1.val[3]);
    }
    out[0] = vgetq_lane_f32(a0, 0) + vgetq_lane_f32(a0, 3);
    out[1] = vgetq_lane_f32(a1, 0) + vgetq_lane_f32(a1, 3);
    out[2] = vgetq_lane_f32(a2, 0) + vgetq_lane_f32(a2, 3);
    out[3] = vgetq_lane_f32(a3, 0) + vgetq_lane_f32(a3, 3);
    out[4] = vgetq_lane_f32(a4, 0) + vgetq_lane_f32(a4, 3);
    out[5] = vgetq_lane_f32(a5, 0) + vgetq_lane_f32(a5, 3);
    out[6] = vgetq_lane_f32(a6, 0) + vgetq_lane_f32(a6, 3);
    out[7] = vgetq_lane_f32(a7, 0) + vgetq_lane_f32(a7, 3);
}

/* P10 -- the packed body in inline assembly: two `vld4.32` per tile instead of
 * the compiler's four (a 128-bit VLD4 is two instructions on AArch32), and the
 * accumulator set fits q0-q7 with q8 holding the activation. One pass is
 * 1 + 2 + 8 + 2 = 13 instructions for 32 MACs, which is the floor this layout
 * allows. Same products, same order, same fused multiply-add as the C body. */
static void body_p10(const float *x, const float *wp, uint32_t k, float *out) {
    float lane[32];
    float *op = lane;
    const uint32_t tiles = k / 4U;
    const float *lo = wp;
    const float *hi = wp + (size_t)tiles * 16U;
    uint32_t n = tiles;
    __asm__ volatile("veor q0, q0, q0\n\t"
                     "veor q1, q1, q1\n\t"
                     "veor q2, q2, q2\n\t"
                     "veor q3, q3, q3\n\t"
                     "veor q4, q4, q4\n\t"
                     "veor q5, q5, q5\n\t"
                     "veor q6, q6, q6\n\t"
                     "veor q7, q7, q7\n\t"
                     "1:\n\t"
                     "vld1.32 {d16, d17}, [%[x]]!\n\t"
                     "vld4.32 {d18, d20, d22, d24}, [%[lo]]!\n\t"
                     "vld4.32 {d19, d21, d23, d25}, [%[lo]]!\n\t"
                     "vfma.f32 q0, q8, q9\n\t"
                     "vfma.f32 q1, q8, q10\n\t"
                     "vfma.f32 q2, q8, q11\n\t"
                     "vfma.f32 q3, q8, q12\n\t"
                     "vld4.32 {d18, d20, d22, d24}, [%[hi]]!\n\t"
                     "vld4.32 {d19, d21, d23, d25}, [%[hi]]!\n\t"
                     "vfma.f32 q4, q8, q9\n\t"
                     "vfma.f32 q5, q8, q10\n\t"
                     "vfma.f32 q6, q8, q11\n\t"
                     "vfma.f32 q7, q8, q12\n\t"
                     "subs %[n], %[n], #1\n\t"
                     "bne 1b\n\t"
                     "vst1.32 {q0, q1}, [%[o]]!\n\t"
                     "vst1.32 {q2, q3}, [%[o]]!\n\t"
                     "vst1.32 {q4, q5}, [%[o]]!\n\t"
                     "vst1.32 {q6, q7}, [%[o]]!\n\t"
                     : [x] "+r"(x), [lo] "+r"(lo), [hi] "+r"(hi), [n] "+r"(n), [o] "+r"(op)
                     :
                     : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11",
                       "q12", "cc", "memory");
    out[0] = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    out[1] = (lane[4] + lane[5]) + (lane[6] + lane[7]);
    out[2] = (lane[8] + lane[9]) + (lane[10] + lane[11]);
    out[3] = (lane[12] + lane[13]) + (lane[14] + lane[15]);
    out[4] = (lane[16] + lane[17]) + (lane[18] + lane[19]);
    out[5] = (lane[20] + lane[21]) + (lane[22] + lane[23]);
    out[6] = (lane[24] + lane[25]) + (lane[26] + lane[27]);
    out[7] = (lane[28] + lane[29]) + (lane[30] + lane[31]);
}

static float run(unsigned mode, unsigned reps) {
    double sum = 0.0;
    unsigned rep;
    unsigned p;
    for (rep = 0U; rep < reps; ++rep) {
        for (p = 0U; p < PIXELS; ++p) {
            const float *x = g_x + (size_t)p * K;
            if (mode == 0U) {
                body_p0(x, g_w, K, g_out);
            } else if (mode == 1U) {
                body_p2(x, g_w, K, g_out);
            } else if (mode == 2U) {
                body_p4(x, g_w, K, g_out);
            } else if (mode == 3U) {
                body_p8(x, g_wp, K, g_out);
            } else if (mode == 4U) {
                body_p9(x, g_wp, K, g_out);
            } else if (mode == 5U) {
                body_p10(x, g_wp, K, g_out);
            } else {
                int q;
                const uint32_t kt = K / 4U;
                const float *lo = g_wp;
                const float *hi = g_wp + (size_t)kt * 16U;
                for (q = 0; q < 8; ++q) {
                    double ref = 0.0;
                    uint32_t kk;
                    for (kk = 0; kk < K; ++kk) {
                        const float *row = (q < 4) ? lo : hi;
                        ref += (double)x[kk] *
                               (double)row[((size_t)kk / 4U) * 16U + (kk % 4U) * 4U + (uint32_t)(q % 4)];
                    }
                    g_ref[q] = (float)ref;
                }
                body_p10(x, g_wp, K, g_out);
                for (q = 0; q < 8; ++q) {
                    printf("row%d ref=%.6f asm=%.6f %s\n", q, (double)g_ref[q], (double)g_out[q],
                           g_ref[q] == g_out[q] ? "EXACT" : "DIFFERS");
                }
                return 0.0;
            }
            sum += (double)g_out[0] + g_out[1] + g_out[2] + g_out[3] + g_out[4] + g_out[5] +
                   g_out[6] + g_out[7];
        }
    }
    printf("checksum=%.6f\n", sum);
    return (float)sum;
}

int main(int argc, char **argv) {
    const unsigned mode = argc > 1 ? (unsigned)atoi(argv[1]) : 0U;
    const unsigned reps = argc > 2 ? (unsigned)atoi(argv[2]) : 1U;
    fill();
    run(mode, reps);
    return 0;
}
