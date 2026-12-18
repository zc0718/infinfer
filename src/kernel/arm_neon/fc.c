// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 dot product.
 * @brief [zh] fp32 点积的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] fp32 dot product over four lanes, then a horizontal sum of the lanes and a scalar tail.
 * @brief [zh] 四车道 fp32 点积，随后对车道做水平求和，末端的余数走标量。
 * @note [en] This is the first tier whose answer is **not bit-identical** to the reference, and the
 *            contract says so rather than leaving it to be discovered: integer tiers match bit for bit
 *            (integer addition is associative), while a float dot product depends on the order the
 *            partial sums are combined in. Four lanes plus a horizontal tail is a different grouping
 *            from the reference's single running sum, and `vmlaq_f32` fuses the multiply into the
 *            accumulate. The parity harness judges fp32 with a ULP/relative window because of exactly
 *            this; a tier that claimed bitwise equality here would be claiming that float addition is
 *            associative.
 * @note [zh] 这是第一个答案**不逐位相同**的档位，契约把这件事写明，而不是留给别人去发现：整数档位逐位
 *            相同（整数加法可结合），而浮点点积取决于部分和的合并顺序。四车道 + 末端水平求和与参考实现的
 *            单条累加和是不同的分组，`vmlaq_f32` 又把乘法融进累加。parity 骨架之所以对 fp32 用 ULP/相对
 *            窗口判定，正是因为这个；在这里声称逐位相等，等于声称浮点加法可结合。
 * @note [en] The tail is scalar on purpose: a masked load would need a scratch buffer and would trade a
 *            branch for a copy, which costs more than the three multiplies it saves.
 * @note [zh] 末端刻意走标量：掩码加载需要临时缓冲区，用一个拷贝换掉一个分支，比它省下的三次乘法更贵。
 * @since 0.1.0
 */
/* One row, four lanes, the accumulation order the reference is defined by. Split out of the entry
 * so the entry can answer several rows per call without a second copy of this loop.
 *
 * 一行、四车道、参考定义的那个累加次序。从入口里拆出来，好让入口用一次调用答多行而不必复制这个
 * 循环。
 */
static float infr_arm_neon_dot_f32_row(const float *x, const float *w, uint32_t element_count) {
    float32x4_t acc = vdupq_n_f32(0.0F);
    float lanes[4];
    float sum;
    uint32_t i = 0U;
    const float *xp = x;
    const float *wp = w;

    /* Pointer walk rather than `&x[i]`: the indexed spelling makes the compiler recompute the
     * address from `i` every iteration (sub, mov, lsl on aarch64 = 2 extra instructions per four
     * products -- measured 10 instructions per iteration, 12.0% of the whole dot at N=576).
     * Pointer walk rather than `&x[i]`：带下标的写法会让编译器每轮重算地址（aarch64 上是
     * sub/mov/lsl，每四个乘积多 2 条；实测每轮 10 条，占 N=576 整个点积的 12.0%）。
     *
     * Four vector iterations per pass. The inner loop was eight instructions per four products and
     * five of them were bookkeeping (measured: `ldr, mov, ldr, add, fmul, fadd, cmp, b.ls`), so
     * unrolling by four amortises the counter and the branch over sixteen products: 72,430 ->
     * 56,430 instructions for 32 rows of 576, -22%. Fusing to `vfmaq` (one rounding per product
     * instead of `vmlaq`'s two) takes it further: 2.189 -> 1.194 instructions per MAC at the
     * operator, -45.5%.
     *
     * 一次跑四个向量迭代。内层每四个乘积八条指令、其中五条是簿记（实测 `ldr, mov, ldr, add,
     * fmul, fadd, cmp, b.ls`），所以按四展开把计数与分支摊到十六个乘积上：32 行 × 576 实测
     * 72,430 → 56,430 条，−22%。再融合成 `vfmaq`（每个乘积一次舍入，`vmlaq` 是两次）后，操作符
     * 上 2.189 → 1.194 条/MAC，−45.5%。 */
    for (; i + 16U <= element_count; i += 16U, xp += 16, wp += 16) {
        acc = vfmaq_f32(acc, vld1q_f32(xp), vld1q_f32(wp));
        acc = vfmaq_f32(acc, vld1q_f32(xp + 4), vld1q_f32(wp + 4));
        acc = vfmaq_f32(acc, vld1q_f32(xp + 8), vld1q_f32(wp + 8));
        acc = vfmaq_f32(acc, vld1q_f32(xp + 12), vld1q_f32(wp + 12));
    }
    for (; i + 4U <= element_count; i += 4U, xp += 4, wp += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(xp), vld1q_f32(wp));
    }
    vst1q_f32(lanes, acc);
    sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    /* The tail advances from the walked pointer. Re-indexing the original variable here would
     * apply the offset twice and read past the end of the row.
     * 尾巴从走出来的指针继续前进：在这里重新下标原变量会把偏移算两遍，读到行外面去。 */
    for (; i < element_count; ++i) {
        sum += *xp * *wp;
        ++xp;
        ++wp;
    }
    return sum;
}

/* Eight output channels per pass, one activation load each four elements.
 *
 * This is the residual priced above: the unblocked row spends two loads for four products, and the
 * activation load is re-paid once per output channel. Eight named accumulators (not an array -- an
 * `acc[8]` array put them in memory and measured 2.12 per MAC, worse than no blocking at all)
 * reuse one activation vector eight times. The per-row accumulation order is the same four-lane
 * ascending one as the single-row body, so results are unchanged lane for lane.
 *
 * 一次吃八个输出通道，每四个元素只装载一次激活。这是上面定价的那个残余：不阻塞的行每四个乘积
 * 两次装载，而激活装载按输出通道重复付。八个**具名**累加器（不是数组——`acc[8]` 会把它们放进内存，
 * 实测 2.12 条/MAC，比完全不阻塞还差）让一条激活向量被复用八次。每行的累加次序与单行体相同的
 * 四车道升序，所以结果逐位不变。
 */
static void infr_arm_neon_fc_block8(const float *x, const float *w, uint32_t element_count, float *out) {
    float32x4_t a0 = vdupq_n_f32(0.0F), a1 = vdupq_n_f32(0.0F), a2 = vdupq_n_f32(0.0F);
    float32x4_t a3 = vdupq_n_f32(0.0F), a4 = vdupq_n_f32(0.0F), a5 = vdupq_n_f32(0.0F);
    float32x4_t a6 = vdupq_n_f32(0.0F), a7 = vdupq_n_f32(0.0F);
    const float *w0 = w;
    const float *w1 = w0 + element_count;
    const float *w2 = w1 + element_count;
    const float *w3 = w2 + element_count;
    const float *w4 = w3 + element_count;
    const float *w5 = w4 + element_count;
    const float *w6 = w5 + element_count;
    const float *w7 = w6 + element_count;
    const float *xp = x;
    uint32_t i = 0U;
    float lanes[4];
    float t[8];

    /* Sixteen elements per pass before the four-wide remainder. With eight accumulators the
     * arithmetic already fills the issue slots, but the pointer bumps, the counter and the branch
     * were still paid once per four products; unrolling the k loop four wide pays them once per
     * sixteen and takes the kernel from the four-wide shape to the density the prepacked
     * microkernels reach.
     *
     * Every accumulator still takes its four products in ascending order inside a step, so the
     * sums are grouped exactly as before: the answer does not move.
     *
     * 先按十六个元素过渡，再用四宽走余数。八个累加器已经把发射槽填满，但指针递增、计数与分支
     * 仍按每四个乘积付一次；把 k 循环按四展开后它们按十六个付一次，内核密度才到得了预打包
     * 微内核的水平。
     * 每个累加器在一步之内仍按升序吃四个乘积，求和分组与之前完全相同：答案不变。 */
    for (; i + 16U <= element_count;
         i += 16U, xp += 16, w0 += 16, w1 += 16, w2 += 16, w3 += 16, w4 += 16, w5 += 16, w6 += 16, w7 += 16) {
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
    for (; i + 4U <= element_count;
         i += 4U, xp += 4, w0 += 4, w1 += 4, w2 += 4, w3 += 4, w4 += 4, w5 += 4, w6 += 4, w7 += 4) {
        const float32x4_t vx = vld1q_f32(xp);
        a0 = vfmaq_f32(a0, vx, vld1q_f32(w0));
        a1 = vfmaq_f32(a1, vx, vld1q_f32(w1));
        a2 = vfmaq_f32(a2, vx, vld1q_f32(w2));
        a3 = vfmaq_f32(a3, vx, vld1q_f32(w3));
        a4 = vfmaq_f32(a4, vx, vld1q_f32(w4));
        a5 = vfmaq_f32(a5, vx, vld1q_f32(w5));
        a6 = vfmaq_f32(a6, vx, vld1q_f32(w6));
        a7 = vfmaq_f32(a7, vx, vld1q_f32(w7));
    }
    vst1q_f32(lanes, a0);
    t[0] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a1);
    t[1] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a2);
    t[2] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a3);
    t[3] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a4);
    t[4] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a5);
    t[5] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a6);
    t[6] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a7);
    t[7] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < element_count; ++i) {
        const float xv = *xp++;
        t[0] += xv * *w0++;
        t[1] += xv * *w1++;
        t[2] += xv * *w2++;
        t[3] += xv * *w3++;
        t[4] += xv * *w4++;
        t[5] += xv * *w5++;
        t[6] += xv * *w6++;
        t[7] += xv * *w7++;
    }
    for (i = 0U; i < 8U; ++i) {
        out[i] = t[i];
    }
}

/* One window: `rows` output channels against `rows` contiguous weight rows. The public entry below
 * decides how many windows a call covers and whether a pair of them can share their weight loads.
 *
 * 一个窗口：`rows` 个输出通道对着 `rows` 行连续权重。下面的公开入口决定一次调用覆盖几个窗口，
 * 以及一对窗口能否共用权重装载。 */
#if !defined(__aarch64__)
/* One window against eight rows of **packed** weights.
 *
 * Same arithmetic as `infr_arm_neon_fc_block8`, different address work. The
 * row-major body spends 32 `vld1` per pass on weights because each row sits
 * `element_count` away from the next; on AArch64 that is answered by pairing
 * two windows, but a 32-bit build has sixteen vector registers and no room for
 * sixteen accumulators, so the pair was measured to lose there. What is
 * left is the load count itself: packed as 4-row x 4-element tiles, one
 * `vld4q_f32` de-interleaves four rows, so the same 32 vectors cost eight loads
 * (sixteen instructions on AArch32, where a 128-bit VLD4 is two).
 *
 * Measured in `qa/measure/measure_a7_fc_shape.c` before it was written here:
 * 0.871 -> 0.583 instructions per MAC for the block. The products
 * and their order are untouched -- every accumulator still takes the same tile
 * in ascending k -- so the answer is bit-identical to the row-major body, which
 * is what the parity case pins.
 *
 * 一个窗口对八行**打包**权重。
 *
 * 与 `infr_arm_neon_fc_block8` 同一份算术，不同的地址工作。行主序体每一轮要为
 * 权重花 32 条 `vld1`，因为相邻两行相差 `element_count`；AArch64 上用「成对」
 * 解决，而 32 位构建只有十六个向量寄存器、放不下十六个累加器，成对在那里实测
 * 是亏的。剩下的是装载次数本身：按 4 行 x 4 元素打成小块后，一条
 * `vld4q_f32` 反交错出四行，同样的 32 个向量只要 8 条装载（AArch32 上 128 位
 * VLD4 是两条指令，所以十六条）。
 *
 * 写进这里之前在 `qa/measure/measure_a7_fc_shape.c` 里量过：块级 0.871 ->
 * 0.583 条/MAC。乘积与次序不变——每个累加器仍按 k 升序吃同样 的
 * 小块——所以答案与行主序体逐位相同，这正是 parity 用例钉住的那一条。 */
static void infr_arm_neon_fc_block8_packed(const float *x, const float *wp, uint32_t k_tiles, float *out) {
    float lanes[32];
    float *op = lanes;
    float t[8];
    const float *lo = wp;
    const float *hi = wp + ((size_t)k_tiles * 16U);
    uint32_t n = k_tiles;

    /* The loop is assembly for the same reason the int8 one is: the C
     * shape leaves the compiler re-deriving addresses every pass. The trace of
     * the C body shows 20 instructions for 32 MACs -- four `vld4.32`, eight
     * `vfma`, one `vld1` and **seven** integer instructions, because the second
     * half of each 128-bit VLD4 needs a scratch base. Here `x`, `lo` and `hi`
     * are post-indexed and the pass is 15 instructions for the same 32 MACs.
     * Measured in `qa/measure/measure_a7_fc_shape.c` before it was written
     * here: **0.49676** per MAC against the C body's 0.58349, with all eight
     * rows checked against a scalar reference.
     *
     * The products, their order and the fused multiply-add are the ones the C
     * body used, so the answers are bit-identical; the lane reduction below is
     * the same `(0+1)+(2+3)` per accumulator.
     *
     * 循环写成汇编的理由与 int8 那个相同：C 形状让编译器每轮重算 地址。
     * C 体的 trace 是 20 条答 32 次乘加——四条 `vld4.32`、八条 `vfma`、一条
     * `vld1`，外加**七条整数**，因为每个 128 位 VLD4 的后半要用一个临时基址。
     * 这里 `x`/`lo`/`hi` 都是后索引，一轮 15 条答同样的 32 次乘加。写进这里之前
     * 在原型里量过：**0.49676** 条/MAC，C 体是 0.58349，且八行都对着标量参考核
     * 过。乘积、次序与融合乘加都与 C 体相同，所以答案逐位相 同。 */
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
        "vld1.32 {d16, d17}, [%[x]]!\n\t"
        "vld4.32 {d18, d20, d22, d24}, [%[lo]]!\n\t"
        "vld4.32 {d19, d21, d23, d25}, [%[lo]]!\n\t" INFR_ARM_NEON_FMA_INSN("q0", "q8", "q9")
            INFR_ARM_NEON_FMA_INSN("q1", "q8", "q10") INFR_ARM_NEON_FMA_INSN("q2", "q8", "q11") INFR_ARM_NEON_FMA_INSN(
                "q3", "q8", "q12") "vld4.32 {d18, d20, d22, d24}, [%[hi]]!\n\t"
                                   "vld4.32 {d19, d21, d23, d25}, [%[hi]]!\n\t" INFR_ARM_NEON_FMA_INSN("q4", "q8", "q9")
                                       INFR_ARM_NEON_FMA_INSN("q5", "q8", "q10")
                                           INFR_ARM_NEON_FMA_INSN("q6", "q8", "q11")
                                               INFR_ARM_NEON_FMA_INSN("q7", "q8", "q12") "subs %[n], %[n], #1\n\t"
                                                                                         "bne 1b\n\t"
                                                                                         "vst1.32 {q0, q1}, [%[l]]!\n\t"
                                                                                         "vst1.32 {q2, q3}, [%[l]]!\n\t"
                                                                                         "vst1.32 {q4, q5}, [%[l]]!\n\t"
                                                                                         "vst1.32 {q6, q7}, [%[l]]!\n\t"
        : [x] "+r"(x), [lo] "+r"(lo), [hi] "+r"(hi), [n] "+r"(n), [l] "+r"(op)
        :
        : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "cc", "memory");
    t[0] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    t[1] = (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    t[2] = (lanes[8] + lanes[9]) + (lanes[10] + lanes[11]);
    t[3] = (lanes[12] + lanes[13]) + (lanes[14] + lanes[15]);
    t[4] = (lanes[16] + lanes[17]) + (lanes[18] + lanes[19]);
    t[5] = (lanes[20] + lanes[21]) + (lanes[22] + lanes[23]);
    t[6] = (lanes[24] + lanes[25]) + (lanes[26] + lanes[27]);
    t[7] = (lanes[28] + lanes[29]) + (lanes[30] + lanes[31]);
    for (n = 0U; n < 8U; ++n) {
        out[n] = t[n];
    }
}
#endif /* !__aarch64__ */

static void infr_arm_neon_fc_one_window(const float *x, const float *w, uint32_t element_count, uint32_t rows,
                                        float *out) {
    uint32_t r;

    for (r = 0U; r + 8U <= rows; r += 8U) {
        infr_arm_neon_fc_block8(x, w, element_count, out + r);
        w += 8U * element_count;
    }
    for (; r < rows; ++r) {
        out[r] = infr_arm_neon_dot_f32_row(x, w, element_count);
        w += element_count;
    }
}

/* Two windows against eight rows of **packed** weights: four rows' vectors per `vld4q_f32`.
 *
 * The row-major body spends 32 of its 104 instructions per pass on weight loads because each row
 * is `element_count` away from the next. Packed as 4x4 tiles, four rows' vectors sit in sixteen
 * consecutive floats and `vld4q_f32` de-interleaves them into four registers with one instruction:
 * the same sixteen `vfmaq` per pass now cost two loads instead of eight, which is 0.406 -> 0.3125
 * instructions per MAC (measured).
 *
 * The layout is data, not a build flag: `infr_quant::weight_layout` names it, the importer writes
 * it, and a body that does not understand the value answers `ROW_MAJOR` only.
 *
 * Each accumulator still takes one product per four-element tile in ascending order, so the answer
 * is bit-identical to the row-major body -- which is what the parity case pins.
 *
 * 两个窗口对八行**打包**权重：一条 `vld4q_f32` 取回四行。
 *
 * 行主序体每一轮 104 条里有 32 条是权重装载，因为相邻两行相差 `element_count`。打成 4x4 小块后，
 * 四行的向量就落在连续十六个 float 里，`vld4q_f32` 用一条指令把它们反交错进四个寄存器：同样的十六
 * 条 `vfmaq`，装载从八条降到两条——0.406 → 0.3125 条/MAC（实测）。
 *
 * 布局是**数据**、不是构建开关：`infr_quant::weight_layout` 命名它、导入器写它，不认识该值的体
 * 只答 `ROW_MAJOR`。
 *
 * 每个累加器仍按四元素小块升序吃一个乘积，所以答案与行主序体逐位相同——parity 用例钉的就是这一条。 */
static void infr_arm_neon_fc_two_x_block8_packed(const float *xa, const float *xb, const float *wlo, const float *whi,
                                                 uint32_t k_tiles, float *oa, float *ob) {
    float32x4_t a0 = vdupq_n_f32(0.0F), a1 = vdupq_n_f32(0.0F), a2 = vdupq_n_f32(0.0F);
    float32x4_t a3 = vdupq_n_f32(0.0F), a4 = vdupq_n_f32(0.0F), a5 = vdupq_n_f32(0.0F);
    float32x4_t a6 = vdupq_n_f32(0.0F), a7 = vdupq_n_f32(0.0F);
    float32x4_t b0 = vdupq_n_f32(0.0F), b1 = vdupq_n_f32(0.0F), b2 = vdupq_n_f32(0.0F);
    float32x4_t b3 = vdupq_n_f32(0.0F), b4 = vdupq_n_f32(0.0F), b5 = vdupq_n_f32(0.0F);
    float32x4_t b6 = vdupq_n_f32(0.0F), b7 = vdupq_n_f32(0.0F);
    uint32_t k;
    float lanes[4];
    float ta[8];
    float tb[8];

    /* Pointers that advance, not addresses recomputed from `k`. The `xv = xa + k * 4` spelling
     * costs four instructions per pass (`ubfiz` plus three `add`s on this build) because the
     * compiler will not assume the base pointers stay in step; advancing them turns every load
     * into a post-indexed one and the pass drops from 27 instructions to 23 of the 64 MAC it
     * answers. The arithmetic is untouched -- same products, same accumulator, same
     * order.
     *
     * 指针推进，而不是每轮用 `k` 重算地址。`xv = xa + k * 4` 这种写法在本构建上每轮要四条
     * 地址指令（一条 `ubfiz` 加三条 `add`），因为编译器不能假设几个基指针同步走；改成推进
     * 之后每个装载都成了后索引寻址，一轮从 27 条降到 23 条（它答的是 64 次乘 加）。
     * 算术一个字没动——同样的乘积、同样的累加器、同样的次序。 */
    const float *pa = xa;
    const float *pb = xb;
    const float *plo = wlo;
    const float *phi = whi;
    for (k = 0U; k < k_tiles; ++k) {
        const float32x4_t xv = vld1q_f32(pa);
        const float32x4_t yv = vld1q_f32(pb);
        const float32x4x4_t lo = vld4q_f32(plo);
        const float32x4x4_t hi = vld4q_f32(phi);
        pa += 4;
        pb += 4;
        plo += 16;
        phi += 16;
        a0 = vfmaq_f32(a0, xv, lo.val[0]);
        b0 = vfmaq_f32(b0, yv, lo.val[0]);
        a1 = vfmaq_f32(a1, xv, lo.val[1]);
        b1 = vfmaq_f32(b1, yv, lo.val[1]);
        a2 = vfmaq_f32(a2, xv, lo.val[2]);
        b2 = vfmaq_f32(b2, yv, lo.val[2]);
        a3 = vfmaq_f32(a3, xv, lo.val[3]);
        b3 = vfmaq_f32(b3, yv, lo.val[3]);
        a4 = vfmaq_f32(a4, xv, hi.val[0]);
        b4 = vfmaq_f32(b4, yv, hi.val[0]);
        a5 = vfmaq_f32(a5, xv, hi.val[1]);
        b5 = vfmaq_f32(b5, yv, hi.val[1]);
        a6 = vfmaq_f32(a6, xv, hi.val[2]);
        b6 = vfmaq_f32(b6, yv, hi.val[2]);
        a7 = vfmaq_f32(a7, xv, hi.val[3]);
        b7 = vfmaq_f32(b7, yv, hi.val[3]);
    }
    vst1q_f32(lanes, a0);
    ta[0] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a1);
    ta[1] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a2);
    ta[2] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a3);
    ta[3] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a4);
    ta[4] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a5);
    ta[5] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a6);
    ta[6] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a7);
    ta[7] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b0);
    tb[0] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b1);
    tb[1] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b2);
    tb[2] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b3);
    tb[3] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b4);
    tb[4] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b5);
    tb[5] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b6);
    tb[6] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b7);
    tb[7] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (k = 0U; k < 8U; ++k) {
        oa[k] = ta[k];
        ob[k] = tb[k];
    }
}

/* Two windows, eight output channels, one weight load per vector for both windows.
 *
 * The single-window body spends 32 of its 68 instructions per pass on weight loads, and those
 * weights are the *same* for both windows of a pair -- that is the whole point of asking for two
 * windows in one call. Ordering is unchanged per accumulator: each of the sixteen accumulators
 * takes its four products in ascending order inside a pass, exactly as the single-window body does,
 * so every window's answer is bit-identical to the one it would get on its own.
 *
 * Registers: sixteen accumulators, eight window vectors (four per window) and one weight vector in
 * hand at a time -- 25 of the thirty-two available, which is why the k loop stays four wide here
 * instead of the eight-wide shape the int8 body uses.
 *
 * `element_count` must be a multiple of sixteen and `rows` a multiple of eight: the caller keeps
 * every other shape on the single-window path, so this body has no remainder and no branch in it.
 *
 * 两个窗口、八个输出通道，一条权重向量供两个窗口共用。
 *
 * 单窗口体每一轮 68 条指令里有 32 条是权重装载，而一对窗口的权重**完全相同**——这正是“一次调用
 * 要两个窗口”的全部理由。每个累加器的次序不变：十六个累加器各自在一轮之内按升序吃四个乘积，与
 * 单窗口体完全一致，所以每个窗口的答案都与它单独算时逐位相同。
 *
 * 寄存器：十六个累加器、八个窗口向量（每窗口四个）、手上一条权重向量——三十二个里占二十五个，
 * 所以这里的 k 循环只展开四宽，而不是 int8 体那种八宽。
 *
 * `element_count` 必须是十六的倍数、`rows` 必须是八的倍数：其余形状由调用方留在单窗口路径上，
 * 于是这个体里既没有余数也没有分支。 */
static void infr_arm_neon_fc_two_x_block8(const float *xa, const float *xb, const float *w, uint32_t element_count,
                                          float *oa, float *ob) {
    float32x4_t a0 = vdupq_n_f32(0.0F), a1 = vdupq_n_f32(0.0F), a2 = vdupq_n_f32(0.0F);
    float32x4_t a3 = vdupq_n_f32(0.0F), a4 = vdupq_n_f32(0.0F), a5 = vdupq_n_f32(0.0F);
    float32x4_t a6 = vdupq_n_f32(0.0F), a7 = vdupq_n_f32(0.0F);
    float32x4_t b0 = vdupq_n_f32(0.0F), b1 = vdupq_n_f32(0.0F), b2 = vdupq_n_f32(0.0F);
    float32x4_t b3 = vdupq_n_f32(0.0F), b4 = vdupq_n_f32(0.0F), b5 = vdupq_n_f32(0.0F);
    float32x4_t b6 = vdupq_n_f32(0.0F), b7 = vdupq_n_f32(0.0F);
    const float *w0 = w;
    const float *w1 = w0 + element_count;
    const float *w2 = w1 + element_count;
    const float *w3 = w2 + element_count;
    const float *w4 = w3 + element_count;
    const float *w5 = w4 + element_count;
    const float *w6 = w5 + element_count;
    const float *w7 = w6 + element_count;
    const float *xp = xa;
    const float *yp = xb;
    uint32_t i = 0U;
    float lanes[4];
    float ta[8];
    float tb[8];

    for (; i + 16U <= element_count;
         i += 16U, xp += 16, yp += 16, w0 += 16, w1 += 16, w2 += 16, w3 += 16, w4 += 16, w5 += 16, w6 += 16, w7 += 16) {
        const float32x4_t x0 = vld1q_f32(xp);
        const float32x4_t x1 = vld1q_f32(xp + 4);
        const float32x4_t x2 = vld1q_f32(xp + 8);
        const float32x4_t x3 = vld1q_f32(xp + 12);
        const float32x4_t y0 = vld1q_f32(yp);
        const float32x4_t y1 = vld1q_f32(yp + 4);
        const float32x4_t y2 = vld1q_f32(yp + 8);
        const float32x4_t y3 = vld1q_f32(yp + 12);
        {
            const float32x4_t c0 = vld1q_f32(w0);
            const float32x4_t c1 = vld1q_f32(w0 + 4);
            const float32x4_t c2 = vld1q_f32(w0 + 8);
            const float32x4_t c3 = vld1q_f32(w0 + 12);
            a0 = vfmaq_f32(a0, x0, c0);
            a0 = vfmaq_f32(a0, x1, c1);
            a0 = vfmaq_f32(a0, x2, c2);
            a0 = vfmaq_f32(a0, x3, c3);
            b0 = vfmaq_f32(b0, y0, c0);
            b0 = vfmaq_f32(b0, y1, c1);
            b0 = vfmaq_f32(b0, y2, c2);
            b0 = vfmaq_f32(b0, y3, c3);
        }
        {
            const float32x4_t c0 = vld1q_f32(w1);
            const float32x4_t c1 = vld1q_f32(w1 + 4);
            const float32x4_t c2 = vld1q_f32(w1 + 8);
            const float32x4_t c3 = vld1q_f32(w1 + 12);
            a1 = vfmaq_f32(a1, x0, c0);
            a1 = vfmaq_f32(a1, x1, c1);
            a1 = vfmaq_f32(a1, x2, c2);
            a1 = vfmaq_f32(a1, x3, c3);
            b1 = vfmaq_f32(b1, y0, c0);
            b1 = vfmaq_f32(b1, y1, c1);
            b1 = vfmaq_f32(b1, y2, c2);
            b1 = vfmaq_f32(b1, y3, c3);
        }
        {
            const float32x4_t c0 = vld1q_f32(w2);
            const float32x4_t c1 = vld1q_f32(w2 + 4);
            const float32x4_t c2 = vld1q_f32(w2 + 8);
            const float32x4_t c3 = vld1q_f32(w2 + 12);
            a2 = vfmaq_f32(a2, x0, c0);
            a2 = vfmaq_f32(a2, x1, c1);
            a2 = vfmaq_f32(a2, x2, c2);
            a2 = vfmaq_f32(a2, x3, c3);
            b2 = vfmaq_f32(b2, y0, c0);
            b2 = vfmaq_f32(b2, y1, c1);
            b2 = vfmaq_f32(b2, y2, c2);
            b2 = vfmaq_f32(b2, y3, c3);
        }
        {
            const float32x4_t c0 = vld1q_f32(w3);
            const float32x4_t c1 = vld1q_f32(w3 + 4);
            const float32x4_t c2 = vld1q_f32(w3 + 8);
            const float32x4_t c3 = vld1q_f32(w3 + 12);
            a3 = vfmaq_f32(a3, x0, c0);
            a3 = vfmaq_f32(a3, x1, c1);
            a3 = vfmaq_f32(a3, x2, c2);
            a3 = vfmaq_f32(a3, x3, c3);
            b3 = vfmaq_f32(b3, y0, c0);
            b3 = vfmaq_f32(b3, y1, c1);
            b3 = vfmaq_f32(b3, y2, c2);
            b3 = vfmaq_f32(b3, y3, c3);
        }
        {
            const float32x4_t c0 = vld1q_f32(w4);
            const float32x4_t c1 = vld1q_f32(w4 + 4);
            const float32x4_t c2 = vld1q_f32(w4 + 8);
            const float32x4_t c3 = vld1q_f32(w4 + 12);
            a4 = vfmaq_f32(a4, x0, c0);
            a4 = vfmaq_f32(a4, x1, c1);
            a4 = vfmaq_f32(a4, x2, c2);
            a4 = vfmaq_f32(a4, x3, c3);
            b4 = vfmaq_f32(b4, y0, c0);
            b4 = vfmaq_f32(b4, y1, c1);
            b4 = vfmaq_f32(b4, y2, c2);
            b4 = vfmaq_f32(b4, y3, c3);
        }
        {
            const float32x4_t c0 = vld1q_f32(w5);
            const float32x4_t c1 = vld1q_f32(w5 + 4);
            const float32x4_t c2 = vld1q_f32(w5 + 8);
            const float32x4_t c3 = vld1q_f32(w5 + 12);
            a5 = vfmaq_f32(a5, x0, c0);
            a5 = vfmaq_f32(a5, x1, c1);
            a5 = vfmaq_f32(a5, x2, c2);
            a5 = vfmaq_f32(a5, x3, c3);
            b5 = vfmaq_f32(b5, y0, c0);
            b5 = vfmaq_f32(b5, y1, c1);
            b5 = vfmaq_f32(b5, y2, c2);
            b5 = vfmaq_f32(b5, y3, c3);
        }
        {
            const float32x4_t c0 = vld1q_f32(w6);
            const float32x4_t c1 = vld1q_f32(w6 + 4);
            const float32x4_t c2 = vld1q_f32(w6 + 8);
            const float32x4_t c3 = vld1q_f32(w6 + 12);
            a6 = vfmaq_f32(a6, x0, c0);
            a6 = vfmaq_f32(a6, x1, c1);
            a6 = vfmaq_f32(a6, x2, c2);
            a6 = vfmaq_f32(a6, x3, c3);
            b6 = vfmaq_f32(b6, y0, c0);
            b6 = vfmaq_f32(b6, y1, c1);
            b6 = vfmaq_f32(b6, y2, c2);
            b6 = vfmaq_f32(b6, y3, c3);
        }
        {
            const float32x4_t c0 = vld1q_f32(w7);
            const float32x4_t c1 = vld1q_f32(w7 + 4);
            const float32x4_t c2 = vld1q_f32(w7 + 8);
            const float32x4_t c3 = vld1q_f32(w7 + 12);
            a7 = vfmaq_f32(a7, x0, c0);
            a7 = vfmaq_f32(a7, x1, c1);
            a7 = vfmaq_f32(a7, x2, c2);
            a7 = vfmaq_f32(a7, x3, c3);
            b7 = vfmaq_f32(b7, y0, c0);
            b7 = vfmaq_f32(b7, y1, c1);
            b7 = vfmaq_f32(b7, y2, c2);
            b7 = vfmaq_f32(b7, y3, c3);
        }
    }
    vst1q_f32(lanes, a0);
    ta[0] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a1);
    ta[1] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a2);
    ta[2] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a3);
    ta[3] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a4);
    ta[4] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a5);
    ta[5] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a6);
    ta[6] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, a7);
    ta[7] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b0);
    tb[0] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b1);
    tb[1] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b2);
    tb[2] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b3);
    tb[3] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b4);
    tb[4] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b5);
    tb[5] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b6);
    tb[6] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_f32(lanes, b7);
    tb[7] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (i = 0U; i < 8U; ++i) {
        oa[i] = ta[i];
        ob[i] = tb[i];
    }
}

infr_status infr_arm_neon_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const float *x;
    const float *w;
    float *out;
    uint32_t rows;
    uint32_t pixels;
    uint32_t p;
    uint32_t r;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Row count travels as `channel_count`, the same reading the int8 body uses: one call answers
     * as many output channels as the caller names, weights are that many contiguous rows. `0` and
     * `1` mean one row, so no existing caller changes behaviour.
     * 行数走 `channel_count`，与 int8 体的读法相同：一次调用答多少输出通道由调用者指定，权重是
     * 同样多的连续行。`0` 与 `1` 都是一行，所以现存调用者的行为不变。 */
    rows = (quant != NULL && quant->channel_count > 1U) ? quant->channel_count : 1U;
    /* `pixel_count` windows in one call, window-major on the output side; one window is the
     * historical reading. A pair goes through the body that loads each weight vector once for both
     * windows, everything else through the one-window path unchanged.
     *
     * 一次调用 `pixel_count` 个窗口，输出按窗口优先；一个窗口就是历史读法。成对时走“一条权重向量
     * 供两个窗口共用”的体，其余情况原样走单窗口路径。 */
    pixels = (quant != NULL && quant->pixel_count > 1U) ? quant->pixel_count : 1U;
    out = (float *)outputs[0];
    x = (const float *)inputs[0];
    w = (const float *)inputs[1];

    if (element_count == 0U) {
        /* Same zero-length reduction as the reference: every requested output is 0. */
        for (r = 0U; r < rows * pixels; ++r) {
            out[r] = 0.0F;
        }
        return INFR_OK;
    }
#if !defined(__aarch64__)
    /* Packed weights on a 32-bit build: one window at a time, eight rows per
     * pass. `rows` and `element_count` have to fit exactly or the call is
     * refused -- reading a tiled buffer as rows would produce numbers, and
     * wrong numbers are worse than a refusal (the same rule the AArch64 branch
     * below states).
     *
     * 32 位构建上的打包权重：一次一个窗口，每轮八行。行数与元素数必须正好合得
     * 上，否则拒答——把分块缓冲当作行来读会算出数字，而错的数字比拒绝更糟
     * （与下面 AArch64 分支同一条规则）。 */
    if (quant != NULL && quant->weight_layout == (uint32_t)INFR_WEIGHT_K_MAJOR_TILE4) {
        if ((rows % 8U) != 0U || (element_count % 4U) != 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const uint32_t k_tiles = element_count / 4U;
        for (p = 0U; p < pixels; ++p) {
            const float *wlo = w;
            for (r = 0U; r < rows; r += 8U) {
                infr_arm_neon_fc_block8_packed(x, wlo, k_tiles, out + r);
                wlo += (size_t)2U * k_tiles * 16U;
            }
            x += element_count;
            out += rows;
        }
        return INFR_OK;
    }
#endif
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    /* The paired body has no remainder: it needs a whole number of sixteen-element passes and of
     * eight-row blocks. Every other caller keeps the single-window path, which is the same body it
     * would have reached before this existed.
     *
     * 成对体没有余数处理：它要整数个十六元素的步长、整数个八行的块。其余调用情形留在单窗口路径上，
     * 也就是这个改动之前它本来就会走到的那个体。 */
    /* Packed weights take their own path and refuse anything they cannot answer exactly: a fallback
     * that read the tiled buffer as rows would produce numbers, and wrong numbers are worse than a
     * refusal.
     *
     * 打包权重走自己的路径，并且**拒绝**它答不准的形状：退回按行读那块分块缓冲会算出数字，而错的
     * 数字比拒绝更糟。 */
    if (quant != NULL && quant->weight_layout == (uint32_t)INFR_WEIGHT_K_MAJOR_TILE4) {
        if (pixels < 2U || (pixels % 2U) != 0U || rows < 8U || (rows % 8U) != 0U || (element_count % 4U) != 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const uint32_t k_tiles = element_count / 4U;
        for (p = 0U; p < pixels; p += 2U) {
            const float *const xb = x + element_count;
            float *const ob = out + rows;
            for (r = 0U; r < rows; r += 8U) {
                const float *const wlo = w + ((size_t)(r / 4U) * k_tiles * 16U);
                infr_arm_neon_fc_two_x_block8_packed(x, xb, wlo, wlo + ((size_t)k_tiles * 16U), k_tiles, out + r,
                                                     ob + r);
            }
            x = xb + element_count;
            out = ob + rows;
        }
        return INFR_OK;
    }
    if (pixels >= 2U && rows >= 8U && (element_count % 16U) == 0U) {
        for (p = 0U; p + 2U <= pixels; p += 2U) {
            const float *const xb = x + element_count;
            const float *wp = w;
            float *const ob = out + rows;
            r = 0U;
            for (; r + 8U <= rows; r += 8U) {
                infr_arm_neon_fc_two_x_block8(x, xb, wp, element_count, out + r, ob + r);
                wp += 8U * element_count;
            }
            if (r < rows) {
                infr_arm_neon_fc_one_window(x, wp, element_count, rows - r, out + r);
                infr_arm_neon_fc_one_window(xb, wp, element_count, rows - r, ob + r);
            }
            x = xb + element_count;
            out = ob + rows;
        }
        for (; p < pixels; ++p) {
            infr_arm_neon_fc_one_window(x, w, element_count, rows, out);
            x += element_count;
            out += rows;
        }
        return INFR_OK;
    }
#endif
    for (p = 0U; p < pixels; ++p) {
        infr_arm_neon_fc_one_window(x, w, element_count, rows, out);
        x += element_count;
        out += rows;
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
