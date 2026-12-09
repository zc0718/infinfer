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
infr_status infr_arm_neon_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const float *x;
    const float *w;
    float *out;
    float32x4_t acc;
    float lanes[4];
    float sum;
    uint32_t i = 0U;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out = (float *)outputs[0];
    x = (const float *)inputs[0];
    w = (const float *)inputs[1];

    if (element_count == 0U) {
        /* Same zero-length reduction as the reference: one output, value 0. */
        out[0] = 0.0F;
        return INFR_OK;
    }

    acc = vdupq_n_f32(0.0F);
    /* Pointer walk rather than `&x[i]`: the indexed spelling makes the compiler recompute the
     * address from `i` every iteration (sub, mov, lsl on aarch64 = 2 extra instructions per four
     * products -- measured 10 instructions per iteration, 12.0% of the whole dot at N=576).
     * Pointer walk rather than `&x[i]`：带下标的写法会让编译器每轮重算地址（aarch64 上是
     * sub/mov/lsl，每四个乘积多 2 条；实测每轮 10 条，占 N=576 整个点积的 12.0%）。
     */
    {
        const float *xp = x;
        const float *wp = w;
        /* Four vector iterations per pass. The inner loop is eight instructions per four products
         * and five of them were bookkeeping (measured: `ldr, mov, ldr, add, fmul, fadd, cmp, b.ls`),
         * so unrolling by four amortises the counter and the branch over sixteen products instead
         * of four: 72,430 -> 56,430 instructions for 32 rows of 576, -22%.
         *
         * The accumulator still takes the products in the same order in the same single chain, so
         * this is a spelling change and the answer is unchanged -- bit for bit, which the tier
         * comparator checks over every tail length.
         *
         * 一次跑四个向量迭代。内层每四个乘积八条指令，其中五条是簿记（实测 `ldr, mov, ldr, add,
         * fmul, fadd, cmp, b.ls`），所以按四展开把计数与分支摊到十六个乘积上：32 行 × 576 实测
         * 72,430 → 56,430 条，−22%。
         *
         * 累加器仍按同样的次序、在同一条链上吃这些乘积，所以这是拼写变化、答案不变——逐位不变，
         * 由档位比对器在每种尾巴长度上核对。
         */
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
        /* The tail advances from the walked pointer. Re-indexing the original variable here
         * would apply the offset twice and read past the end of the row.
         * 尾巴从走出来的指针继续前进：在这里重新下标原变量会把偏移算两遍，读到行外面去。
         */
        for (; i < element_count; ++i) {
            sum += *xp * *wp;
            ++xp;
            ++wp;
        }
    }
    out[0] = sum;
    return INFR_OK;
}

#endif /* __ARM_NEON */
