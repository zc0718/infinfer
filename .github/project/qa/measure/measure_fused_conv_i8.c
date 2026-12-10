/* Spike: what a **fused** int8 convolution costs, priced before anyone changes an invariant.
 *
 * Why this file exists. The int8 SoC cell is at 1.14x XNNPACK after every microkernel lever this
 * repository has: `dot` pairs windows, `requant` has a vector body, the epilogues were rewritten
 * (G-626 .. G-631). The measured decomposition (G-639) says the remaining 0.033 instructions per
 * MAC are the *boundaries* between three passes -- halo staging, the dot product, the
 * requantisation -- plus 99 instructions of per-call fixed cost. Removing boundaries means one
 * body that owns the window loop, the dot and the requantisation, which is a convolution kernel
 * rather than a kernel-layer primitive: it needs the geometry (kernel size, channels, strides),
 * and INV-3 / `body_gate` B5 forbid exactly that inside `src/kernel/`.
 *
 * So the decision to change INV-3 is taken on a **number**, not on an argument: this file is the
 * same measurement harness pattern as `measure_instr_ab.c` (`mode 0` builds everything and stops,
 * `mode 1` runs the operator once; the difference is the operator), and it implements the fused
 * body exactly as a library kernel would -- gather, sdot over two windows and eight channels,
 * requantise from the accumulators, store int8. Nothing here is a proposal to ship; it prices one.
 *
 * 为什么有这个文件：int8·SoC 在本仓所有微内核杠杆都用完之后是 1.14×（对 XNNPACK）。实测分解
 * （G-639）说，剩下的 0.033 条/MAC 是**三段式之间的边界**（边框暂存 / 点积 / 再量化）加上每次
 * 调用 99 条固定成本。去掉边界就要一个体同时拥有窗口循环、点积与再量化——那是**卷积核**而不是
 * 内核层的原语：它需要几何（核尺寸、通道、步长），而 INV-3 与 `body_gate` B5 恰恰禁止
 * `src/kernel/` 里出现这些。
 *
 * 所以改不改 INV-3 要由一个**数**决定，不由一段论证决定：本文件沿用 `measure_instr_ab.c` 的
 * 同一套测量形态（`mode 0` 建好一切就停，`mode 1` 把算子跑一次，差值就是算子），并把这个融合体
 * 按库里内核会写的样子实现出来——gather、sdot 吃两窗口八通道、从累加器直接再量化、存 int8。
 * 这里的东西不是要出货的提案，它只是给那个提案定价。
 *
 * Usage / 用法:
 *   measure_fused_conv_i8 <mode> <reps>      0 = setup only, 1 = setup + reps invokes
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <arm_neon.h>

/* The shape every number in the dashboard uses: 16x16x64 in, 3x3, 64 out, pad 1 => 16x16x64 out,
 * 9,437,184 MAC. Spelled once so the prototype and the harness cannot drift.
 *
 * 看板上每个数字用的形状：16×16×64 进、3×3、64 出、pad 1，共 9,437,184 次乘加。只写一次，
 * 原型与 harness 才不会漂开。 */
enum { kOutH = 16, kOutW = 16, kChannels = 64, kInH = 18, kInW = 18 };
enum { kWindow = 3 * 3 * kChannels, kOutCount = kOutH * kOutW * kChannels };

/* The rounding primitive the library uses for requantisation, copied so the prototype pays the
 * same arithmetic: shift left with saturation when the shift is positive, rounding shift right
 * otherwise, then a saturating narrow.
 *
 * 与库内再量化相同的舍入原语，照抄过来让原型付同一份算术：正移位走饱和左移，否则走舍入右移，
 * 最后饱和收窄。 */
static int32x4_t requant_lanes(int32x4_t x, int32x4_t mult, int32x4_t shift) {
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t pre = vqshlq_s32(x, shift);
    const int32x4_t hi_pre = vqrdmulhq_s32(pre, mult);
    const int32x4_t hi_raw = vqrdmulhq_s32(x, mult);
    const int32x4_t right = vrshlq_s32(hi_raw, vminq_s32(shift, zero));
    return vbslq_s32(vcgtq_s32(shift, zero), hi_pre, right);
}

/* The fused operator: one body owns staging, the window loop, the dot and the requantisation.
 *
 * Eight output channels per pass and two windows per call, exactly like the shipped pair, so the
 * difference measured here is the *boundaries* and not a different inner loop.
 *
 * 融合算子：一个体同时拥有暂存、窗口循环、点积与再量化。每轮八个输出通道、每次两个窗口，与出货
 * 的那个成对体完全一致，所以这里量到的差别是**边界**，不是另一条内层循环。 */
static void fused_conv_i8(const int8_t *in, const int8_t *w, const int32_t *bias, int8_t *out,
                          const int32_t *pairs, int32_t zero_point) {
    /* Staging, because a fused body would own it: 18x18x64 with the border filled by the zero
     * point, exactly like the library's halo copy.
     *
     * 暂存也归这个体：18×18×64，边框填零点，与库里的边框副本一致。 */
    static int8_t stage[kInH * kInW * kChannels];
    for (int y = 0; y < kInH; ++y) {
        for (int x = 0; x < kInW; ++x) {
            for (int c = 0; c < kChannels; ++c) {
                const int sy = y - 1;
                const int sx = x - 1;
                const int inside = (sy >= 0) && (sy < kOutH) && (sx >= 0) && (sx < kOutW);
                stage[((y * kInW) + x) * kChannels + c] =
                    inside ? in[((sy * kOutW) + sx) * kChannels + c] : (int8_t)zero_point;
            }
        }
    }

    for (int y = 0; y < kOutH; ++y) {
        for (int x = 0; x < kOutW; x += 2) {
            /* Two windows, gathered once and shared by every channel block -- the same trade the
             * shipped runtime makes.
             *
             * 两个窗口，一次 gather、所有通道块共用——与出货运行期的取舍相同。 */
            int8_t win[2 * kWindow];
            for (int slot = 0; slot < 2; ++slot) {
                const int gx = x + slot;
                for (int ky = 0; ky < 3; ++ky) {
                    const int8_t *row = stage + ((((y + ky) * kInW) + gx) * kChannels);
                    memcpy(win + (slot * kWindow) + (ky * 3 * kChannels), row,
                           3 * kChannels);
                }
            }
            for (int rb = 0; rb < kChannels; rb += 8) {
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0);
                int32x4_t a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0);
                int32x4_t a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
                int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0);
                int32x4_t b3 = vdupq_n_s32(0), b4 = vdupq_n_s32(0), b5 = vdupq_n_s32(0);
                int32x4_t b6 = vdupq_n_s32(0), b7 = vdupq_n_s32(0);
                const int8_t *wa = w + (rb + 0) * kWindow;
                const int8_t *wb = w + (rb + 1) * kWindow;
                const int8_t *wc = w + (rb + 2) * kWindow;
                const int8_t *wd = w + (rb + 3) * kWindow;
                const int8_t *we = w + (rb + 4) * kWindow;
                const int8_t *wf = w + (rb + 5) * kWindow;
                const int8_t *wg = w + (rb + 6) * kWindow;
                const int8_t *wh = w + (rb + 7) * kWindow;
                const int8_t *xa = win;
                const int8_t *xb = win + kWindow;
                uint32_t left = kWindow;
                for (; left >= 16U; left -= 16U) {
                    const int8x16_t va = vld1q_s8(xa);
                    const int8x16_t vb = vld1q_s8(xb);
                    a0 = vdotq_s32(a0, va, vld1q_s8(wa));
                    b0 = vdotq_s32(b0, vb, vld1q_s8(wa));
                    a1 = vdotq_s32(a1, va, vld1q_s8(wb));
                    b1 = vdotq_s32(b1, vb, vld1q_s8(wb));
                    a2 = vdotq_s32(a2, va, vld1q_s8(wc));
                    b2 = vdotq_s32(b2, vb, vld1q_s8(wc));
                    a3 = vdotq_s32(a3, va, vld1q_s8(wd));
                    b3 = vdotq_s32(b3, vb, vld1q_s8(wd));
                    a4 = vdotq_s32(a4, va, vld1q_s8(we));
                    b4 = vdotq_s32(b4, vb, vld1q_s8(we));
                    a5 = vdotq_s32(a5, va, vld1q_s8(wf));
                    b5 = vdotq_s32(b5, vb, vld1q_s8(wf));
                    a6 = vdotq_s32(a6, va, vld1q_s8(wg));
                    b6 = vdotq_s32(b6, vb, vld1q_s8(wg));
                    a7 = vdotq_s32(a7, va, vld1q_s8(wh));
                    b7 = vdotq_s32(b7, vb, vld1q_s8(wh));
                    xa += 16;
                    xb += 16;
                    wa += 16;
                    wb += 16;
                    wc += 16;
                    wd += 16;
                    we += 16;
                    wf += 16;
                    wg += 16;
                    wh += 16;
                }
                /* The requantisation, straight off the accumulators: the eight horizontal sums
                 * of this channel block never touch memory, and nothing is reloaded -- that is
                 * the whole reason a fused body exists.
                 *
                 * 再量化直接从累加器走：这个通道块的八个水平和在内存里不落一次、也不重读——
                 * 融合体存在的全部理由。 */
                {
                    int32_t sa[8];
                    int32_t sb[8];
                    sa[0] = vaddvq_s32(a0);
                    sa[1] = vaddvq_s32(a1);
                    sa[2] = vaddvq_s32(a2);
                    sa[3] = vaddvq_s32(a3);
                    sa[4] = vaddvq_s32(a4);
                    sa[5] = vaddvq_s32(a5);
                    sa[6] = vaddvq_s32(a6);
                    sa[7] = vaddvq_s32(a7);
                    sb[0] = vaddvq_s32(b0);
                    sb[1] = vaddvq_s32(b1);
                    sb[2] = vaddvq_s32(b2);
                    sb[3] = vaddvq_s32(b3);
                    sb[4] = vaddvq_s32(b4);
                    sb[5] = vaddvq_s32(b5);
                    sb[6] = vaddvq_s32(b6);
                    sb[7] = vaddvq_s32(b7);
                    const int32x4_t b_lo = vld1q_s32(bias + rb);
                    const int32x4_t b_hi = vld1q_s32(bias + rb + 4);
                    const int32x4_t m_lo = vld1q_s32(pairs + (2 * rb));
                    const int32x4_t s_lo = vld1q_s32(pairs + (2 * rb) + 4);
                    const int32x4_t m_hi = vld1q_s32(pairs + (2 * rb) + 8);
                    const int32x4_t s_hi = vld1q_s32(pairs + (2 * rb) + 12);
                    const int32x4_t zp = vdupq_n_s32(zero_point);
                    /* Window A then window B: same primitives, same order as the vector
                     * requantisation the library already ships, so the bytes agree with
                     * `dot` + `requant` wherever the two paths overlap.
                     *
                     * 先窗口 A 后窗口 B：与原语、次序都和库里已出货的向量再量化一致，所以凡两条
                     * 路重叠之处，字节与 `dot` + `requant` 相同。 */
                    for (int half = 0; half < 2; ++half) {
                        const int32_t *src = (half == 0) ? sa : sb;
                        int8_t *dst = out + ((y * kOutW) + (x + half)) * kChannels + rb;
                        const int32x4_t a_lo = requant_lanes(vaddq_s32(vld1q_s32(src), b_lo), m_lo, s_lo);
                        const int32x4_t a_hi = requant_lanes(vaddq_s32(vld1q_s32(src + 4), b_hi), m_hi, s_hi);
                        const int16x8_t s16 = vcombine_s16(vqmovn_s32(vaddq_s32(a_lo, zp)),
                                                           vqmovn_s32(vaddq_s32(a_hi, zp)));
                        vst1_s8(dst, vqmovn_s16(s16));
                    }
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    const int mode = argc > 1 ? atoi(argv[1]) : 0;
    const int reps = argc > 2 ? atoi(argv[2]) : 1;
    int8_t *in = (int8_t *)calloc(kOutCount, sizeof(int8_t));
    int8_t *w = (int8_t *)calloc((size_t)kChannels * kWindow, sizeof(int8_t));
    int8_t *out = (int8_t *)calloc(kOutCount, sizeof(int8_t));
    int32_t *bias = (int32_t *)calloc(kChannels, sizeof(int32_t));
    int32_t *pairs = (int32_t *)calloc((size_t)2 * kChannels, sizeof(int32_t));
    if (in == NULL || w == NULL || out == NULL || bias == NULL || pairs == NULL) {
        return 4;
    }
    for (int i = 0; i < kOutCount; ++i) {
        in[i] = (int8_t)(((i * 37) % 251) - 125);
    }
    for (size_t i = 0; i < (size_t)kChannels * kWindow; ++i) {
        w[i] = (int8_t)(((int)(i * 53U) % 199) - 99);
    }
    for (int c = 0; c < kChannels; ++c) {
        bias[c] = ((c * 7) % 17) - 8;
        pairs[(2 * c) + 0] = 1073741824 + (c * 1024);   /* multiplier, Q31 */
        pairs[(2 * c) + 1] = -8;                        /* shift */
    }
    for (int r = 0; r < (mode == 1 ? reps : 0); ++r) {
        fused_conv_i8(in, w, bias, out, pairs, 3);
    }
    /* A checksum over the whole output, so a call the compiler dropped or a body that wrote
     * nothing shows up as a different number instead of as a faster run.
     *
     * 对整个输出做校核：被优化掉或什么都没写的体会变成不同的数，而不是一次更快的运行。 */
    int64_t sum = 0;
    for (int i = 0; i < kOutCount; ++i) {
        sum += (int64_t)out[i] * ((i % 251) + 1);
    }
    printf("rc=0 mode=%d reps=%d macs=%d checksum=%lld\n", mode, reps, 9437184, (long long)sum);
    free(in);
    free(w);
    free(out);
    free(bias);
    free(pairs);
    return 0;
}
