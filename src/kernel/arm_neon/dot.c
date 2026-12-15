// Conan::ImportStart
#include <stdint.h>

#include "../scalar/scalar_internal.h"
#include "arm_neon_internal.h"
// Conan::ImportEnd

#if defined(__ARM_NEON)
#include <arm_neon.h>

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON int8 dot product that stops at the int32 accumulator.
 * @brief [zh] 停在 int32 累加器上的 NEON int8 点积。
 * @since 0.1.0
 */

/**
 * @brief [en] int8 dot product into an int32 accumulator, bitwise equal to the scalar body.
 * @brief [zh] int8 点积写进 int32 累加器，与 scalar 体逐位相同。
 * @note [en] Same two exact int16 products per half as `infr_arm_neon_fc_i8`, pairwise-added into
 *            int32 by `vpadalq`: `vmull_s8` is exact for int8 inputs, and `vpadalq_s16` widens
 *            before adding, so no intermediate can wrap. Sum order differs from the scalar loop,
 *            sum does not.
 * @note [zh] 与 `infr_arm_neon_fc_i8` 一样每半各算两个精确的 int16 乘积，再由 `vpadalq` 成对加进
 *            int32：`vmull_s8` 对 int8 输入精确，`vpadalq_s16` 先加宽再相加，因此中间结果不会回绕。
 *            求和顺序与标量循环不同，和相同。
 * @since 0.1.0
 */
/* Four output channels per pass, sharing one activation load.
 *
 * The row body below is shaped so that one activation vector feeds one weight vector: sixteen
 * products cost two loads. Four rows blocked cost five loads for sixty-four products, so the
 * activation load stops being paid four times over and the arithmetic stays in four independent
 * accumulators (no dependency chain grows). This is the "blocking" XNNPACK does: measured on
 * cortex-a55 it takes the int8 operator from 0.983 to 0.715 instructions per MAC (-27.3%).
 *
 * The per-row accumulation order is unchanged -- same lanes, same sixteen-wide steps, same tail --
 * so the answer stays bitwise equal to the single-row body. Integer addition is exact here, and
 * the parity harness compares int8 tiers bit for bit.
 *
 * 一次吃四个输出通道，共用一条激活向量。下一行的行体是"一条激活向量喂一条权重向量"的形状，
 * 十六个乘积要两次装载；四行阻塞用五次装载换六十四个乘积，激活装载不再付四遍，而算术落在四个
 * 互不依赖的累加器里。这就是 XNNPACK 做的"阻塞"。每行的累加次序完全没变——同样的车道、同样
 * 十六宽的一步、同样的尾巴——所以结果与单行体逐位相同；整数加法在这里是精确的，而档位比对器
 * 对 int8 是逐位比较。
 */
/* Eight rows per pass, for the leg that has to widen every product by hand.
 *
 * Four rows pay five loads for sixty-four products; eight pay nine for a hundred and twenty-eight,
 * so the load share falls from 7.8% of the MACs to 7.0% -- and, more to the point, the sixteen
 * widening multiplies and their sixteen pairwise adds stay exactly the same per product. On
 * cortex-a53, where this body is the whole cost of the operator, the pass is 43 instructions for
 * 128 MAC against the four-row body's 25 for 64.
 *
 * The high half is `smull2` through `vmull_high_s8`; spelling it with two `vget_high_s8` calls
 * makes the compiler move each high half first. Same products into the same accumulators,
 * so the answer is bitwise equal to the four-row body and to the scalar one.
 *
 * 八行一轮，给必须逐个手工加宽乘积的那条腿用。
 *
 * 四行用五次装载换六十四个乘积，八行用九次换一百二十八个，于是装载占比从 7.8% 降到 7.0%；
 * 更关键的是每个乘积仍然是一次加宽乘加配对加，一点没变。在**这条体就是整算子成本**的
 * cortex-a53 上，一轮 43 条答 128 次乘加，而四行体是 25 条答 64 次。
 *
 * 高半走 `vmull_high_s8`（即 `smull2`）；写成两次 `vget_high_s8` 会让编译器先搬高半。
 * 同样的乘积进同样的累加器，所以答案与四行体和标量体逐位相同。 */
#if defined(__aarch64__)
static void infr_arm_neon_dot_eight_block(const int8_t *x, const int8_t *w, uint32_t element_count, int32_t *out) {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0), acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0), acc4 = vdupq_n_s32(0), acc5 = vdupq_n_s32(0);
    int32x4_t acc6 = vdupq_n_s32(0), acc7 = vdupq_n_s32(0);
    const int8_t *w1 = w + element_count;
    const int8_t *w2 = w1 + element_count;
    const int8_t *w3 = w2 + element_count;
    const int8_t *w4 = w3 + element_count;
    const int8_t *w5 = w4 + element_count;
    const int8_t *w6 = w5 + element_count;
    const int8_t *w7 = w6 + element_count;
    uint32_t i = 0U;

    for (; i + 16U <= element_count; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        const int8x16_t b0 = vld1q_s8(w + i);
        const int8x16_t b1 = vld1q_s8(w1 + i);
        const int8x16_t b2 = vld1q_s8(w2 + i);
        const int8x16_t b3 = vld1q_s8(w3 + i);
        const int8x16_t b4 = vld1q_s8(w4 + i);
        const int8x16_t b5 = vld1q_s8(w5 + i);
        const int8x16_t b6 = vld1q_s8(w6 + i);
        const int8x16_t b7 = vld1q_s8(w7 + i);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(vx), vget_low_s8(b0)));
        acc0 = vpadalq_s16(acc0, vmull_high_s8(vx, b0));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(vx), vget_low_s8(b1)));
        acc1 = vpadalq_s16(acc1, vmull_high_s8(vx, b1));
        acc2 = vpadalq_s16(acc2, vmull_s8(vget_low_s8(vx), vget_low_s8(b2)));
        acc2 = vpadalq_s16(acc2, vmull_high_s8(vx, b2));
        acc3 = vpadalq_s16(acc3, vmull_s8(vget_low_s8(vx), vget_low_s8(b3)));
        acc3 = vpadalq_s16(acc3, vmull_high_s8(vx, b3));
        acc4 = vpadalq_s16(acc4, vmull_s8(vget_low_s8(vx), vget_low_s8(b4)));
        acc4 = vpadalq_s16(acc4, vmull_high_s8(vx, b4));
        acc5 = vpadalq_s16(acc5, vmull_s8(vget_low_s8(vx), vget_low_s8(b5)));
        acc5 = vpadalq_s16(acc5, vmull_high_s8(vx, b5));
        acc6 = vpadalq_s16(acc6, vmull_s8(vget_low_s8(vx), vget_low_s8(b6)));
        acc6 = vpadalq_s16(acc6, vmull_high_s8(vx, b6));
        acc7 = vpadalq_s16(acc7, vmull_s8(vget_low_s8(vx), vget_low_s8(b7)));
        acc7 = vpadalq_s16(acc7, vmull_high_s8(vx, b7));
    }
    out[0] = vaddvq_s32(acc0);
    out[1] = vaddvq_s32(acc1);
    out[2] = vaddvq_s32(acc2);
    out[3] = vaddvq_s32(acc3);
    out[4] = vaddvq_s32(acc4);
    out[5] = vaddvq_s32(acc5);
    out[6] = vaddvq_s32(acc6);
    out[7] = vaddvq_s32(acc7);
    for (; i < element_count; ++i) {
        const int32_t xk = (int32_t)x[i];
        out[0] += xk * (int32_t)w[i];
        out[1] += xk * (int32_t)w1[i];
        out[2] += xk * (int32_t)w2[i];
        out[3] += xk * (int32_t)w3[i];
        out[4] += xk * (int32_t)w4[i];
        out[5] += xk * (int32_t)w5[i];
        out[6] += xk * (int32_t)w6[i];
        out[7] += xk * (int32_t)w7[i];
    }
}
#endif /* aarch64 */

static void infr_arm_neon_dot_four(const int8_t *x, const int8_t *w, uint32_t element_count, int32_t *out) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    const int8_t *w1 = w + element_count;
    const int8_t *w2 = w1 + element_count;
    const int8_t *w3 = w2 + element_count;
    uint32_t i = 0U;
    int32_t t0, t1, t2, t3;

    for (; i + 16U <= element_count; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        const int8x16_t b0 = vld1q_s8(w + i);
        const int8x16_t b1 = vld1q_s8(w1 + i);
        const int8x16_t b2 = vld1q_s8(w2 + i);
        const int8x16_t b3 = vld1q_s8(w3 + i);
        /* The high half of a product is `smull2`, one instruction that takes both vectors whole.
         * Spelling it as `vmull_s8(vget_high_s8(a), vget_high_s8(b))` makes the compiler
         * materialise each high half first -- five `mov dN, vN.d[1]` per pass on this build --
         * which is 16% of the pass and produces the same products. ARMv7 NEON has
         * no `smull2`, so the 32-bit build keeps the extraction.
         *
         * 乘积的高半是用一条 `smull2` 就够的，它直接吃两个完整向量的高八位。写成
         * `vmull_s8(vget_high_s8(a), vget_high_s8(b))` 会让编译器先各自取高半——本构建上每轮
         * 五条 `mov dN, vN.d[1]`，占一轮的 16%，而乘积完全相同。ARMv7 NEON 没有
         * `smull2`，所以 32 位构建保留取半写法。 */
#if defined(__aarch64__)
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(vx), vget_low_s8(b0)));
        acc0 = vpadalq_s16(acc0, vmull_high_s8(vx, b0));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(vx), vget_low_s8(b1)));
        acc1 = vpadalq_s16(acc1, vmull_high_s8(vx, b1));
        acc2 = vpadalq_s16(acc2, vmull_s8(vget_low_s8(vx), vget_low_s8(b2)));
        acc2 = vpadalq_s16(acc2, vmull_high_s8(vx, b2));
        acc3 = vpadalq_s16(acc3, vmull_s8(vget_low_s8(vx), vget_low_s8(b3)));
        acc3 = vpadalq_s16(acc3, vmull_high_s8(vx, b3));
#else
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
#endif
    }
    /* Same one-instruction reduction as the dotprod bodies: `addv` exists on every aarch64 core,
     * not just the ones with `sdot`, so the A53 leg -- which runs this body -- collects it too.
     * The 32-bit build keeps the portable spelling because ARMv7 NEON has no horizontal add.
     *
     * 与点积体同一条单指令归约：`addv` 在每个 aarch64 核上都有，不只带 `sdot` 的那些，所以
     * 跑这条体的 A53 腿也能吃到。32 位构建保留可移植写法，因为 ARMv7 NEON 没有水平加法。 */
#if defined(__aarch64__)
    t0 = vaddvq_s32(acc0);
    t1 = vaddvq_s32(acc1);
    t2 = vaddvq_s32(acc2);
    t3 = vaddvq_s32(acc3);
#else
    {
        int32_t lanes0[4], lanes1[4], lanes2[4], lanes3[4];
        vst1q_s32(lanes0, acc0);
        vst1q_s32(lanes1, acc1);
        vst1q_s32(lanes2, acc2);
        vst1q_s32(lanes3, acc3);
        t0 = (lanes0[0] + lanes0[1]) + (lanes0[2] + lanes0[3]);
        t1 = (lanes1[0] + lanes1[1]) + (lanes1[2] + lanes1[3]);
        t2 = (lanes2[0] + lanes2[1]) + (lanes2[2] + lanes2[3]);
        t3 = (lanes3[0] + lanes3[1]) + (lanes3[2] + lanes3[3]);
    }
#endif
    for (; i < element_count; ++i) {
        const int32_t xk = (int32_t)x[i];
        t0 += xk * (int32_t)w[i];
        t1 += xk * (int32_t)w1[i];
        t2 += xk * (int32_t)w2[i];
        t3 += xk * (int32_t)w3[i];
    }
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

#if !defined(__aarch64__)
/* Eight rows per pass on a 32-bit build, each weight vector consumed as soon as
 * it arrives.
 *
 * The four-row body answers 64 MACs per pass with five loads; eight rows answer
 * 128 with nine, so the activation load and the pass's own bookkeeping are paid
 * once instead of twice. The first attempt at this (`measure_a7_dot_i8_shape.c`,
 * body D1) brought all eight weight vectors in first and measured 0.4996 -- the
 * eight live loads push the accumulators out of the register bank, the same
 * failure recorded for the fp32 block. Loading each vector where it is
 * used measures 0.4215 against the four-row body's 0.4470, so this
 * body is the second shape, not the first.
 *
 * Every accumulator still folds the same int16 products in the same sequence, so
 * the sums are bit-identical to eight four-row passes.
 *
 * 32 位构建上八行一轮，每条权重向量取来即用。
 *
 * 四行体一轮五条装载答 64 次乘加；八行是九条答 128 次，于是激活装载与这一轮自
 * 己的簿记从付两次变成付一次。第一版（原型里的 D1）先把八条权重全取进来，实测
 * 0.4996——八条同时活着会把累加器挤出寄存器堆，正是 fp32 块上记过的那一次
 * 的失败。改为"取来即用"后实测 0.4215，四行体是 0.4470，所以这里
 * 写的是第二种形状，不是第一种。
 *
 * 每个累加器仍按同样次序吃同样的 int16 乘积，所以和与"八次四行"逐位相同。 */
static void infr_arm_neon_dot_eight32(const int8_t *x, const int8_t *w, uint32_t element_count, int32_t *out) {
    int32_t lane[32];
    int32_t *op = lane;
    const int8_t *p0 = w;
    const int8_t *p1 = p0 + element_count;
    const int8_t *p2 = p1 + element_count;
    const int8_t *p3 = p2 + element_count;
    const int8_t *p4 = p3 + element_count;
    const int8_t *p5 = p4 + element_count;
    const int8_t *p6 = p5 + element_count;
    const int8_t *p7 = p6 + element_count;
    uint32_t n = element_count;

    /* The loop below is assembly because the C shape of the same arithmetic
     * spends twenty integer instructions per pass on eight pointers the
     * compiler will not keep in registers (the loop measured 60
     * instructions for 128 MACs). Here the eight pointers live in r4-r11, every
     * load is post-indexed, and the pass is 1 + 8 x 5 + 2 = 43 instructions for
     * the same 128 MACs. Measured in `qa/measure/measure_a7_dot_i8_shape.c`
     * before it was written here: **0.36495** per MAC against the four-row
     * body's 0.44421, and every row checked against a scalar reference on a
     * 16-element pass.
     *
     * The multiplication and the accumulation order are the ones the C body
     * used -- `vmull.s8` low half then high half, `vpadal.s16` into the same
     * accumulator -- so the sums are bit-identical, which is what the parity
     * case and the k3 chain check.
     *
     * No scalar tail: the dispatcher above calls this body only for element
     * counts that are a whole number of sixteen-element passes.
     *
     * 这段循环写成汇编，是因为同一份算术的 C 形状每轮要拿二十条整数指令去维护
     * 编译器不肯留在寄存器里的八个指针（量过：60 条答 128 次乘加）。这里
     * 八个指针占 r4-r11、每条装载都是后索引，一轮只要 43 条。写进这里之前在
     * `qa/measure/measure_a7_dot_i8_shape.c` 里量过：**0.36495** 条/MAC，四行
     * 体是 0.44421，且每一行都对着标量参考核过。乘积与累加次序
     * 与 C 体相同，所以和逐位一致——parity 用例与 k3 链钉的就是这一条。
     *
     * 没有标量尾巴：上面的分派只在元素数是十六的整数倍时调用它。 */
    __asm__ volatile("veor q0, q0, q0\n\t"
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
                     : [xp] "+r"(x), [p0] "+r"(p0), [p1] "+r"(p1), [p2] "+r"(p2), [p3] "+r"(p3), [p4] "+r"(p4),
                       [p5] "+r"(p5), [p6] "+r"(p6), [p7] "+r"(p7), [n] "+r"(n), [o] "+r"(op)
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

#endif /* !__aarch64__ */

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
/* The dot-product extension does sixteen multiply-accumulates in ONE instruction (`sdot`), where
 * the body above needs two (`vmull_s8` + `vpadalq_s16`) per sixteen. Four blocked rows therefore
 * cost one activation load, four weight loads and four `sdot` for sixty-four products.
 *
 * The body is compiled into every aarch64 binary and picked at run time (see the pointer below),
 * so one shipped object serves cores with and without the extension. That is the only spelling the
 * project allows -- a `#define` that cuts the operator out of the build is forbidden -- and it also
 * keeps the fast path measurable on the same object the boards get.
 *
 * Accumulation order per row is the same as the portable body (four lanes, sixteen-wide steps), so
 * the answer is bitwise identical either way -- `sdot` is exact for int8 into int32.
 *
 * 点积扩展一条 `sdot` 做十六个乘加，而上面的体要两条（`vmull_s8` + `vpadalq_s16`）。四行阻塞
 * 于是变成一次激活装载、四次权重装载、四条 `sdot` 换六十四个乘积。
 * 这条体编进每个 aarch64 二进制，由下面的指针在运行时挑选，因此一份产物同时服务带扩展和不带
 * 扩展的核。这也是本项目允许的唯一写法——用 `#define` 把算子裁出构建是硬禁止——而且它让快速
 * 路径与上板产物是同一份对象，读数才做数。
 * 每行的累加次序与可移植体相同（四车道、十六宽），因此两种写法逐位相同——`sdot` 对 int8 精确。
 */
__attribute__((target("arch=armv8.2-a+dotprod,tune=cortex-a55"))) static void
infr_arm_neon_dot_four_dp(const int8_t *x, const int8_t *w, uint32_t element_count, int32_t *out) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    const int8_t *w1 = w + element_count;
    const int8_t *w2 = w1 + element_count;
    const int8_t *w3 = w2 + element_count;
    uint32_t i = 0U;
    int32_t t0, t1, t2, t3;

    for (; i + 16U <= element_count; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        acc0 = vdotq_s32(acc0, vx, vld1q_s8(w + i));
        acc1 = vdotq_s32(acc1, vx, vld1q_s8(w1 + i));
        acc2 = vdotq_s32(acc2, vx, vld1q_s8(w2 + i));
        acc3 = vdotq_s32(acc3, vx, vld1q_s8(w3 + i));
    }
    /* `vaddvq_s32` is aarch64's `addv`: one instruction, no memory. The portable spelling it
     * replaces -- store the four lanes into an array and add them as scalars -- costs a
     * stack round trip per accumulator and measures 263 instructions of fixed cost per
     * call in the paired body. Integer addition is associative and exact, so the
     * result is bit-identical whichever order the hardware folds the lanes in.
     *
     * `vaddvq_s32` 是 aarch64 的 `addv`：一条指令、不碰的内存。它替掉的写法——把四个
     * 通道存进数组再按标量相加——每个累加器都要一次栈往返，在成对体里实测每次调用固定
     * 263 条。整数加法可结合且精确，所以硬件怎么折通道，结果都逐 位相同。 */
    t0 = vaddvq_s32(acc0);
    t1 = vaddvq_s32(acc1);
    t2 = vaddvq_s32(acc2);
    t3 = vaddvq_s32(acc3);
    for (; i < element_count; ++i) {
        const int32_t xk = (int32_t)x[i];
        t0 += xk * (int32_t)w[i];
        t1 += xk * (int32_t)w1[i];
        t2 += xk * (int32_t)w2[i];
        t3 += xk * (int32_t)w3[i];
    }
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

/* Eight output channels per pass. The loads are what is left to amortise: four channels cost one
 * activation load, four weight loads and four `sdot` per sixteen elements -- nine instructions for
 * sixty-four products -- while eight channels cost 1 + 8 + 8 = seventeen for a hundred and
 * twenty-eight. Elements are taken in the same ascending sixteen-wide steps as the four-channel
 * body, so every row accumulates in the same order and the answer is bitwise identical to the
 * scalar body.
 *
 * 一次吃八个输出通道。剩下能摊薄的只有装载：四通道每十六个元素是一次激活装载、四次权重装载、
 * 四条 `sdot`，即六十四个乘积九条指令；八通道是 1+8+8=17 条换一百二十八个乘积。元素按与四通道体
 * 相同的升序十六宽步进，所以每一行的累加次序不变，结果与标量体逐位相同。
 */
__attribute__((target("arch=armv8.2-a+dotprod,tune=cortex-a55"))) static void
infr_arm_neon_dot_eight_dp(const int8_t *x, const int8_t *w, uint32_t element_count, int32_t *out) {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0), acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
    int32x4_t acc4 = vdupq_n_s32(0), acc5 = vdupq_n_s32(0), acc6 = vdupq_n_s32(0), acc7 = vdupq_n_s32(0);
    const int8_t *w0 = w;
    const int8_t *w1 = w0 + element_count;
    const int8_t *w2 = w1 + element_count;
    const int8_t *w3 = w2 + element_count;
    const int8_t *w4 = w3 + element_count;
    const int8_t *w5 = w4 + element_count;
    const int8_t *w6 = w5 + element_count;
    const int8_t *w7 = w6 + element_count;
    uint32_t i = 0U;

    for (; i + 32U <= element_count; i += 32U) {
        /* Two sixteen-wide steps per pass, so the counter and the branch are paid once per
         * thirty-two products instead of per sixteen. The rows still take their elements in
         * ascending order into the same accumulators, so nothing about the answer changes.
         * 每轮两个十六宽步进，于是计数与分支按三十二个乘积付一次而不是十六个。各行仍按升序把元素
         * 吃进同一批累加器，答案不变。 */
        const int8x16_t vx0 = vld1q_s8(x + i);
        const int8x16_t vx1 = vld1q_s8(x + i + 16);
        acc0 = vdotq_s32(acc0, vx0, vld1q_s8(w0 + i));
        acc0 = vdotq_s32(acc0, vx1, vld1q_s8(w0 + i + 16));
        acc1 = vdotq_s32(acc1, vx0, vld1q_s8(w1 + i));
        acc1 = vdotq_s32(acc1, vx1, vld1q_s8(w1 + i + 16));
        acc2 = vdotq_s32(acc2, vx0, vld1q_s8(w2 + i));
        acc2 = vdotq_s32(acc2, vx1, vld1q_s8(w2 + i + 16));
        acc3 = vdotq_s32(acc3, vx0, vld1q_s8(w3 + i));
        acc3 = vdotq_s32(acc3, vx1, vld1q_s8(w3 + i + 16));
        acc4 = vdotq_s32(acc4, vx0, vld1q_s8(w4 + i));
        acc4 = vdotq_s32(acc4, vx1, vld1q_s8(w4 + i + 16));
        acc5 = vdotq_s32(acc5, vx0, vld1q_s8(w5 + i));
        acc5 = vdotq_s32(acc5, vx1, vld1q_s8(w5 + i + 16));
        acc6 = vdotq_s32(acc6, vx0, vld1q_s8(w6 + i));
        acc6 = vdotq_s32(acc6, vx1, vld1q_s8(w6 + i + 16));
        acc7 = vdotq_s32(acc7, vx0, vld1q_s8(w7 + i));
        acc7 = vdotq_s32(acc7, vx1, vld1q_s8(w7 + i + 16));
    }
    for (; i + 16U <= element_count; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        acc0 = vdotq_s32(acc0, vx, vld1q_s8(w0 + i));
        acc1 = vdotq_s32(acc1, vx, vld1q_s8(w1 + i));
        acc2 = vdotq_s32(acc2, vx, vld1q_s8(w2 + i));
        acc3 = vdotq_s32(acc3, vx, vld1q_s8(w3 + i));
        acc4 = vdotq_s32(acc4, vx, vld1q_s8(w4 + i));
        acc5 = vdotq_s32(acc5, vx, vld1q_s8(w5 + i));
        acc6 = vdotq_s32(acc6, vx, vld1q_s8(w6 + i));
        acc7 = vdotq_s32(acc7, vx, vld1q_s8(w7 + i));
    }
    out[0] = vaddvq_s32(acc0);
    out[1] = vaddvq_s32(acc1);
    out[2] = vaddvq_s32(acc2);
    out[3] = vaddvq_s32(acc3);
    out[4] = vaddvq_s32(acc4);
    out[5] = vaddvq_s32(acc5);
    out[6] = vaddvq_s32(acc6);
    out[7] = vaddvq_s32(acc7);
    for (; i < element_count; ++i) {
        const int32_t xk = (int32_t)x[i];
        out[0] += xk * (int32_t)w0[i];
        out[1] += xk * (int32_t)w1[i];
        out[2] += xk * (int32_t)w2[i];
        out[3] += xk * (int32_t)w3[i];
        out[4] += xk * (int32_t)w4[i];
        out[5] += xk * (int32_t)w5[i];
        out[6] += xk * (int32_t)w6[i];
        out[7] += xk * (int32_t)w7[i];
    }
}
/* Two windows per weight load: eight weight vectors feed sixteen dot products instead of eight.
 *
 * This is the lever the measurement priced: a window costs eight weight loads whether or not anything else
 * wants them, so a second window rides along for eight more `sdot` and nothing else. Each row of
 * each window still takes its elements in ascending sixteen-wide steps into its own accumulator,
 * and `sdot` is exact for int8 into int32, so the answer is bitwise identical to the one-window
 * body.
 *
 * 一次权重装载服务两个窗口：八条权重向量喂十六个点积而不是八个。这正是上面量到的那一档：
 * 一个窗口无论如何都要付八次权重装载，第二个窗口就只多八条 `sdot`。每个窗口的每一行仍按升序十六宽
 * 步进吃进自己的累加器，而 `sdot` 对 int8 是精确的，所以结果与单窗口体逐位相同。
 */
__attribute__((target("arch=armv8.2-a+dotprod,tune=cortex-a55"))) static void
infr_arm_neon_dot_two_x_eight_dp(const int8_t *xa, const int8_t *xb, const int8_t *w, uint32_t element_count,
                                 int32_t *oa, int32_t *ob) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
    int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
    int32x4_t b4 = vdupq_n_s32(0), b5 = vdupq_n_s32(0), b6 = vdupq_n_s32(0), b7 = vdupq_n_s32(0);
    /* Pointers that advance, not offsets recomputed from a counter. Indexing as `w1 + i` makes
     * the compiler keep a running offset in a register and spend four instructions per pass
     * (`sub`, `mov`, `add`, `cmp`) on it; advancing the pointers turns all ten loads into
     * post-indexed ones and the pass drops from 30 instructions to 27 for the 256 MAC it
     * answers. Same products, same accumulators, same order.
     *
     * 指针推进，而不是用计数重算偏移。写成 `w1 + i` 会让编译器把一个游标寄存器维持着，每轮
     * 花四条指令（`sub`、`mov`、`add`、`cmp`）在它上面；改成推进之后十次装载全变成后索引
     * 寻址，一轮从 30 条降到 27 条（它答的是 256 次乘加）。同样的乘积、同样的累加器、
     * 同样的次序。 */
    const int8_t *px = xa;
    const int8_t *py = xb;
    const int8_t *w1 = w + element_count;
    const int8_t *w2 = w1 + element_count;
    const int8_t *w3 = w2 + element_count;
    const int8_t *w4 = w3 + element_count;
    const int8_t *w5 = w4 + element_count;
    const int8_t *w6 = w5 + element_count;
    const int8_t *w7 = w6 + element_count;
    const int8_t *p0 = w;
    const int8_t *p1 = w1;
    const int8_t *p2 = w2;
    const int8_t *p3 = w3;
    const int8_t *p4 = w4;
    const int8_t *p5 = w5;
    const int8_t *p6 = w6;
    const int8_t *p7 = w7;
    uint32_t i = 0U;

    for (; i + 16U <= element_count; i += 16U) {
        const int8x16_t va = vld1q_s8(px);
        const int8x16_t vb = vld1q_s8(py);
        const int8x16_t v0 = vld1q_s8(p0);
        const int8x16_t v1 = vld1q_s8(p1);
        const int8x16_t v2 = vld1q_s8(p2);
        const int8x16_t v3 = vld1q_s8(p3);
        const int8x16_t v4 = vld1q_s8(p4);
        const int8x16_t v5 = vld1q_s8(p5);
        const int8x16_t v6 = vld1q_s8(p6);
        const int8x16_t v7 = vld1q_s8(p7);
        px += 16;
        py += 16;
        p0 += 16;
        p1 += 16;
        p2 += 16;
        p3 += 16;
        p4 += 16;
        p5 += 16;
        p6 += 16;
        p7 += 16;
        a0 = vdotq_s32(a0, va, v0);
        b0 = vdotq_s32(b0, vb, v0);
        a1 = vdotq_s32(a1, va, v1);
        b1 = vdotq_s32(b1, vb, v1);
        a2 = vdotq_s32(a2, va, v2);
        b2 = vdotq_s32(b2, vb, v2);
        a3 = vdotq_s32(a3, va, v3);
        b3 = vdotq_s32(b3, vb, v3);
        a4 = vdotq_s32(a4, va, v4);
        b4 = vdotq_s32(b4, vb, v4);
        a5 = vdotq_s32(a5, va, v5);
        b5 = vdotq_s32(b5, vb, v5);
        a6 = vdotq_s32(a6, va, v6);
        b6 = vdotq_s32(b6, vb, v6);
        a7 = vdotq_s32(a7, va, v7);
        b7 = vdotq_s32(b7, vb, v7);
    }
    oa[0] = vaddvq_s32(a0);
    oa[1] = vaddvq_s32(a1);
    oa[2] = vaddvq_s32(a2);
    oa[3] = vaddvq_s32(a3);
    oa[4] = vaddvq_s32(a4);
    oa[5] = vaddvq_s32(a5);
    oa[6] = vaddvq_s32(a6);
    oa[7] = vaddvq_s32(a7);
    ob[0] = vaddvq_s32(b0);
    ob[1] = vaddvq_s32(b1);
    ob[2] = vaddvq_s32(b2);
    ob[3] = vaddvq_s32(b3);
    ob[4] = vaddvq_s32(b4);
    ob[5] = vaddvq_s32(b5);
    ob[6] = vaddvq_s32(b6);
    ob[7] = vaddvq_s32(b7);
    /* The vector loop advanced every pointer to the tail; the tail must read where they stopped,
     * not index by `i` again (that read `xa + 2 * i`, past the row, and produced the detector's
     * score blow-up whenever a paired call had a non-multiple-of-sixteen row).
     *
     * 向量循环已经把每个指针推进到尾巴处；尾巴要从停下的位置读，不能再用 `i` 下标（那会读
     * `xa + 2 * i`、越过行尾，正是成对调用遇到非十六倍数的行时检测器分数炸掉的原因）。 */
    for (; i < element_count; ++i) {
        const int32_t xa_k = (int32_t)*px++;
        const int32_t xb_k = (int32_t)*py++;
        const int32_t w0v = (int32_t)*p0++;
        const int32_t w1v = (int32_t)*p1++;
        const int32_t w2v = (int32_t)*p2++;
        const int32_t w3v = (int32_t)*p3++;
        const int32_t w4v = (int32_t)*p4++;
        const int32_t w5v = (int32_t)*p5++;
        const int32_t w6v = (int32_t)*p6++;
        const int32_t w7v = (int32_t)*p7++;
        oa[0] += xa_k * w0v;
        oa[1] += xa_k * w1v;
        oa[2] += xa_k * w2v;
        oa[3] += xa_k * w3v;
        oa[4] += xa_k * w4v;
        oa[5] += xa_k * w5v;
        oa[6] += xa_k * w6v;
        oa[7] += xa_k * w7v;
        ob[0] += xb_k * w0v;
        ob[1] += xb_k * w1v;
        ob[2] += xb_k * w2v;
        ob[3] += xb_k * w3v;
        ob[4] += xb_k * w4v;
        ob[5] += xb_k * w5v;
        ob[6] += xb_k * w6v;
        ob[7] += xb_k * w7v;
    }
}
#endif /* aarch64 + attribute */

/* Which body the blocked path uses.
 *
 * Static when the build already targets a dot-product core; otherwise a constructor asks the
 * auxiliary vector once, before `main`, and only then raises the flag. Linux reports the bit per
 * core -- measured on the emulator: `cortex-a55` and `cortex-a76` set it, `cortex-a53` does not --
 * so a binary built for `armv8-a` still gets `sdot` on the cores that have it, and a core without
 * the extension never executes one. Platforms with no probe keep the portable body.
 *
 * A flag and two loops rather than a function pointer: the pointer measured worse on BOTH paths
 * (0.568 vs 0.433 with `sdot`, 0.818 vs 0.715 without) because an indirect call cannot be inlined.
 * The branch is taken once per kernel call, the loops themselves still call their body directly.
 *
 * 阻塞路径用哪条体：构建本身就指向带点积扩展的核时是静态的；否则由构造器在 `main` 之前问一次
 * 辅助向量再置标志。Linux 按核报告这一位——实测：`cortex-a55`/`cortex-a76` 置位、`cortex-a53`
 * 不置位——所以为 `armv8-a` 构建的二进制在支持的核上仍能吃到 `sdot`，而没有该扩展的核一条 `sdot`
 * 都不会执行到。无探测手段的平台保留可移植体。
 *
 * 用标志 + 两个循环而不是函数指针：指针在**两条**路径上都更慢（带 `sdot` 时 0.568 对 0.433，
 * 不带时 0.818 对 0.715），因为间接调用没法内联。判一次在每个内核调用的开头，两个循环内部仍然
 * 直接调用各自的体。
 */
#if defined(__ARM_FEATURE_DOTPROD)
static int infr_arm_neon_dotprod_ready = 1;
#else
static int infr_arm_neon_dotprod_ready = 0;
#endif

#if !defined(__ARM_FEATURE_DOTPROD) && defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
/* <sys/auxv.h> on older glibc does not carry the aarch64 hwcap list. The value is the ABI's, not
 * ours: bit 20 of AT_HWCAP is "Advanced SIMD dot product". */
#define HWCAP_ASIMDDP (1UL << 20)
#endif
__attribute__((constructor)) static void infr_arm_neon_dot_four_init(void) {
    if ((getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0UL) {
        infr_arm_neon_dotprod_ready = 1;
    }
}
#endif

static int32_t infr_arm_neon_dot_row(const int8_t *x, const int8_t *w, uint32_t element_count) {
    int32_t lanes[4];
    int32_t total;
    int32x4_t acc;
    uint32_t i = 0U;

    acc = vdupq_n_s32(0);
    /* Same pointer walk as the fp32 dot, for the same reason: the indexed spelling costs two
     * address-recomputation instructions per iteration. Sixteen products per iteration amortise
     * them, so the win is 5.1% here rather than the fp32 dot's 12.0% -- measured, not assumed.
     * 与 fp32 点积同一个指针走法，理由同：带下标的写法每轮多两条重算地址的指令。十六个乘积
     * 摊薄了它们，所以这里是 5.1% 而非 fp32 点积的 12.0%——这是实测，不是推断。
     */
    {
        const int8_t *xp = x;
        const int8_t *wp = w;
        for (; i + 16U <= element_count; i += 16U, xp += 16, wp += 16) {
            const int8x16_t vx = vld1q_s8(xp);
            const int8x16_t vw = vld1q_s8(wp);
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(vx), vget_low_s8(vw)));
            acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(vx), vget_high_s8(vw)));
        }
        vst1q_s32(lanes, acc);
        total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        /* Tail advances from the walked pointer; re-indexing the original variable would apply
         * the offset a second time. 尾巴从走出来的指针继续，重新下标原变量会把偏移算两遍。
         */
        for (; i < element_count; ++i) {
            total += (int32_t)*xp * (int32_t)*wp;
            ++xp;
            ++wp;
        }
    }
    return total;
}

/* One window: `rows` output channels against `rows` contiguous weight rows. The public entry below
 * decides how many windows a call covers and whether a pair of them can share their weight loads.
 *
 * 一个窗口：`rows` 个输出通道对着 `rows` 行连续权重。下面的公开入口决定一次调用覆盖几个窗口，
 * 以及一对窗口能否共用权重装载。
 */
static void infr_arm_neon_dot_one_window(const int8_t *x, const int8_t *w, uint32_t element_count, uint32_t rows,
                                         int32_t *out) {
    uint32_t r;

    /* Eight rows per pass, then four, then the single-row body for whatever is left. */
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    if (infr_arm_neon_dotprod_ready != 0) {
        for (r = 0U; r + 8U <= rows; r += 8U) {
            infr_arm_neon_dot_eight_dp(x, w, element_count, out + r);
            w += 8U * element_count;
        }
        for (; r + 4U <= rows; r += 4U) {
            infr_arm_neon_dot_four_dp(x, w, element_count, out + r);
            w += 4U * element_count;
        }
    } else
#endif
    {
#if defined(__aarch64__)
        for (r = 0U; r + 8U <= rows; r += 8U) {
            infr_arm_neon_dot_eight_block(x, w, element_count, out + r);
            w += 8U * element_count;
        }
#else
        /* The 32-bit eight-row body has no scalar tail, so it is used only when
         * the element count is a whole number of sixteen-element passes; every
         * other shape keeps the four-row path unchanged.
         * 32 位的八行体没有标量尾巴，所以只在元素数是十六的整数倍时用它；其它
         * 形状原样走四行路径。`r` 必须在 `if` **之前**归零：条件不成立时那一行
         * `for (r = 0U; ...)` 根本不执行，后面的四行循环就会从一个未初始化的行
         * 号开始（k3 链当场在 `dot/int8` 长度 1 上抓到）。 */
        r = 0U;
        if ((element_count % 16U) == 0U) {
            for (r = 0U; r + 8U <= rows; r += 8U) {
                infr_arm_neon_dot_eight32(x, w, element_count, out + r);
                w += 8U * element_count;
            }
        }
#endif
        for (; r + 4U <= rows; r += 4U) {
            infr_arm_neon_dot_four(x, w, element_count, out + r);
            w += 4U * element_count;
        }
    }
    for (; r < rows; ++r) {
        out[r] = infr_arm_neon_dot_row(x, w, element_count);
        w += element_count;
    }
}

infr_status infr_arm_neon_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const int8_t *x;
    const int8_t *w;
    int32_t *out;
    uint32_t rows;
    uint32_t pixels;
    uint32_t p;
    uint32_t r;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    x = (const int8_t *)inputs[0];
    w = (const int8_t *)inputs[1];
    out = (int32_t *)outputs[0];
    rows = (quant != NULL && quant->channel_count != 0U) ? quant->channel_count : 1U;
    /* `pixel_count` windows in one call, window-major on the output side; one window is the
     * historical reading. A pair goes through the body that shares its weight loads, everything
     * else through the one-window path unchanged.
     *
     * 一次调用 `pixel_count` 个窗口，输出按窗口优先；一个窗口就是历史读法。成对时走共用权重装载
     * 的体，其余情况原样走单窗口路径。 */
    pixels = (quant != NULL && quant->pixel_count > 1U) ? quant->pixel_count : 1U;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    if (infr_arm_neon_dotprod_ready != 0 && pixels >= 2U && rows >= 8U) {
        for (p = 0U; p + 2U <= pixels; p += 2U) {
            const int8_t *const xb = x + element_count;
            const int8_t *wp = w;
            int32_t *const ob = out + rows;
            r = 0U;
            for (; r + 8U <= rows; r += 8U) {
                infr_arm_neon_dot_two_x_eight_dp(x, xb, wp, element_count, out + r, ob + r);
                wp += 8U * element_count;
            }
            if (r < rows) {
                infr_arm_neon_dot_one_window(x, wp, element_count, rows - r, out + r);
                infr_arm_neon_dot_one_window(xb, wp, element_count, rows - r, ob + r);
            }
            x = xb + element_count;
            out = ob + rows;
        }
        for (; p < pixels; ++p) {
            infr_arm_neon_dot_one_window(x, w, element_count, rows, out);
            x += element_count;
            out += rows;
        }
        return INFR_OK;
    }
#endif
    for (p = 0U; p < pixels; ++p) {
        infr_arm_neon_dot_one_window(x, w, element_count, rows, out);
        x += element_count;
        out += rows;
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
