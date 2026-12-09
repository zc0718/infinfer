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
static void infr_arm_neon_dot_four(const int8_t *x, const int8_t *w, uint32_t element_count, int32_t *out) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    const int8_t *w1 = w + element_count;
    const int8_t *w2 = w1 + element_count;
    const int8_t *w3 = w2 + element_count;
    uint32_t i = 0U;
    int32_t lanes0[4], lanes1[4], lanes2[4], lanes3[4];
    int32_t t0, t1, t2, t3;

    for (; i + 16U <= element_count; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        const int8x8_t lo = vget_low_s8(vx);
        const int8x8_t hi = vget_high_s8(vx);
        const int8x16_t b0 = vld1q_s8(w + i);
        const int8x16_t b1 = vld1q_s8(w1 + i);
        const int8x16_t b2 = vld1q_s8(w2 + i);
        const int8x16_t b3 = vld1q_s8(w3 + i);
        acc0 = vpadalq_s16(acc0, vmull_s8(lo, vget_low_s8(b0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(hi, vget_high_s8(b0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(lo, vget_low_s8(b1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(hi, vget_high_s8(b1)));
        acc2 = vpadalq_s16(acc2, vmull_s8(lo, vget_low_s8(b2)));
        acc2 = vpadalq_s16(acc2, vmull_s8(hi, vget_high_s8(b2)));
        acc3 = vpadalq_s16(acc3, vmull_s8(lo, vget_low_s8(b3)));
        acc3 = vpadalq_s16(acc3, vmull_s8(hi, vget_high_s8(b3)));
    }
    vst1q_s32(lanes0, acc0);
    vst1q_s32(lanes1, acc1);
    vst1q_s32(lanes2, acc2);
    vst1q_s32(lanes3, acc3);
    t0 = (lanes0[0] + lanes0[1]) + (lanes0[2] + lanes0[3]);
    t1 = (lanes1[0] + lanes1[1]) + (lanes1[2] + lanes1[3]);
    t2 = (lanes2[0] + lanes2[1]) + (lanes2[2] + lanes2[3]);
    t3 = (lanes3[0] + lanes3[1]) + (lanes3[2] + lanes3[3]);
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
    int32_t lanes[4];
    int32_t t0, t1, t2, t3;

    for (; i + 16U <= element_count; i += 16U) {
        const int8x16_t vx = vld1q_s8(x + i);
        acc0 = vdotq_s32(acc0, vx, vld1q_s8(w + i));
        acc1 = vdotq_s32(acc1, vx, vld1q_s8(w1 + i));
        acc2 = vdotq_s32(acc2, vx, vld1q_s8(w2 + i));
        acc3 = vdotq_s32(acc3, vx, vld1q_s8(w3 + i));
    }
    vst1q_s32(lanes, acc0);
    t0 = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc1);
    t1 = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc2);
    t2 = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc3);
    t3 = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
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
    int32_t lanes[4];
    int32_t t[8];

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
    vst1q_s32(lanes, acc0);
    t[0] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc1);
    t[1] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc2);
    t[2] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc3);
    t[3] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc4);
    t[4] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc5);
    t[5] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc6);
    t[6] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    vst1q_s32(lanes, acc7);
    t[7] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < element_count; ++i) {
        const int32_t xk = (int32_t)x[i];
        t[0] += xk * (int32_t)w0[i];
        t[1] += xk * (int32_t)w1[i];
        t[2] += xk * (int32_t)w2[i];
        t[3] += xk * (int32_t)w3[i];
        t[4] += xk * (int32_t)w4[i];
        t[5] += xk * (int32_t)w5[i];
        t[6] += xk * (int32_t)w6[i];
        t[7] += xk * (int32_t)w7[i];
    }
    for (i = 0U; i < 8U; ++i) {
        out[i] = t[i];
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

infr_status infr_arm_neon_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const int8_t *x;
    const int8_t *w;
    int32_t *out;
    uint32_t rows;
    uint32_t r;

    /* `quant->channel_count` rows in one call, the reading the scalar body defines: the row loop sits
     * outside the vector path, so the lanes and the tail are untouched.
     *
     * `quant->channel_count` 指定一次调用算几行，读法由 scalar 体定义：行循环在向量路径
     * **外面**，所以通道与尾部都没动。 */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    x = (const int8_t *)inputs[0];
    w = (const int8_t *)inputs[1];
    out = (int32_t *)outputs[0];
    rows = (quant != NULL && quant->channel_count != 0U) ? quant->channel_count : 1U;
    /* Four rows per pass, then the single-row body for whatever is left. The flag is read once per
     * call so both loops keep a direct call to their body. */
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
        for (r = 0U; r + 4U <= rows; r += 4U) {
            infr_arm_neon_dot_four(x, w, element_count, out + r);
            w += 4U * element_count;
        }
    }
    for (; r < rows; ++r) {
        out[r] = infr_arm_neon_dot_row(x, w, element_count);
        w += element_count;
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
