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
 * This is the residual G-594 priced: the unblocked row spends two loads for four products, and the
 * activation load is re-paid once per output channel. Eight named accumulators (not an array -- an
 * `acc[8]` array put them in memory and measured 2.12 per MAC, worse than no blocking at all)
 * reuse one activation vector eight times. The per-row accumulation order is the same four-lane
 * ascending one as the single-row body, so results are unchanged lane for lane.
 *
 * 一次吃八个输出通道，每四个元素只装载一次激活。这是 G-594 定价的那个残余：不阻塞的行每四个乘积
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

infr_status infr_arm_neon_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const float *x;
    const float *w;
    float *out;
    uint32_t rows;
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
    out = (float *)outputs[0];
    x = (const float *)inputs[0];
    w = (const float *)inputs[1];

    if (element_count == 0U) {
        /* Same zero-length reduction as the reference: every requested output is 0. */
        for (r = 0U; r < rows; ++r) {
            out[r] = 0.0F;
        }
        return INFR_OK;
    }
    for (r = 0U; r + 8U <= rows; r += 8U) {
        infr_arm_neon_fc_block8(x, w, element_count, out + r);
        w += 8U * element_count;
    }
    for (; r < rows; ++r) {
        out[r] = infr_arm_neon_dot_f32_row(x, w, element_count);
        w += element_count;
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
