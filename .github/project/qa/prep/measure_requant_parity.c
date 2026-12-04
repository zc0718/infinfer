/* measure_requant_parity.c -- is CMSIS-NN's requantisation the same function as ours?
 *
 * S2.1 asks whether the CMSIS-NN int8 convolution reproduces the scalar int8 reference **bit for
 * bit**. The accumulation cannot be the source of a difference: both sides sum exact int32
 * products, and integer addition is associative, so any order gives the same total. What can
 * differ is the step after it -- turning an int32 accumulator into one int8 -- because that is a
 * rounding decision, and two libraries are allowed to round differently.
 *
 * So this measures the necessary condition first: the same (acc, multiplier, shift) must produce
 * the same code point on both sides, over a sweep wide enough to hit the ties and the saturation
 * ends. If they disagree here, no amount of convolution-level agreement matters; if they agree
 * here, the convolution measurement is about the plumbing (layout, padding, bias) rather than the
 * arithmetic.
 *
 * What this does NOT prove: that `arm_convolve_s8` lays out or pads the window the way the
 * reference does. It says nothing about the convolution; it only removes the requantisation from
 * the list of suspects, which is why it is cheaper to run than the convolution and runs on the
 * host (no board, no QEMU).
 *
 * Build and run: python3 .github/project/qa/prep/measure_requant_parity.py
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <infinfer/kernel/kernel.h>

#include "arm_nnsupportfunctions.h"

/* Declared here rather than included: `scalar_internal.h` is a private header and this harness is
 * deliberately outside the library's build. The symbol is part of the C contract (`requant` is a
 * registered kernel), so linking against it is not reaching into internals.
 *
 * 在这里声明而不是 include：`scalar_internal.h` 是私有头，而本量具故意在库的构建之外。
 * 这个符号是 C 契约的一部分（`requant` 是已注册的内核），链接它不算伸进内部。 */
extern int8_t infr_scalar_requantize_i32(int32_t acc, const infr_quant *quant);

int main(void) {
    /* Multipliers that matter: the largest legal q31, one that is not exactly representable as a
     * power of two, a small one, and the boundary value a real convolution reaches when the input
     * scale is much smaller than the output scale.
     *
     * 有意义的乘子：q31 的最大合法值、一个不是 2 的整数次幂的值、一个小值，以及真实卷积在
     * 输入尺度远小于输出尺度时才会碰到的边界值。 */
    static const int32_t multipliers[] = {0x7FFFFFFF, 0x40000000, 0x5A82799A, 0x08000000, 0x00010000};

    int64_t compared = 0;
    int64_t mismatched = 0;
    int worst = 0;
    int32_t worst_acc = 0;
    int32_t worst_multiplier = 0;
    int worst_shift = 0;

    /* Shifts both ways: CMSIS-NN treats a negative shift as a right shift and a positive one as a
     * left shift, and the reference does the same, so both signs are part of the contract.
     *
     * 两个方向的移位都要扫：CMSIS-NN 把负移位当右移、正移位当左移，参考实现同样如此，所以两个
     * 符号都在契约之内。 */
    for (int shift = -20; shift <= 12; ++shift) {
        for (size_t m = 0; m < sizeof(multipliers) / sizeof(multipliers[0]); ++m) {
            /* Accumulators straddle the interesting magnitudes: tiny (rounding ties), realistic
             * (a 3x3xC convolution of int8), and large enough to saturate on the way in.
             *
             * 累加值要跨过几个量级：很小的（舍入平局）、真实的（3x3xC 的 int8 卷积）、以及
             * 足够大到在入口就饱和的。 */
            for (int32_t acc = -40000; acc <= 40000; acc += 37) {
                infr_quant q;
                memset(&q, 0, sizeof(q));
                q.kind = INFR_QUANT_PER_TENSOR;
                q.requant_multiplier_q31 = multipliers[m];
                q.requant_shift = shift;
                q.zero_point = 0;

                const int got = (int)infr_scalar_requantize_i32(acc, &q);
                /* `--selftest` biases the multiplier on **one** side only. If a biased multiplier
                 * still agreed everywhere, the sweep would be missing the rounding decisions and
                 * the clean result above would mean nothing.
                 *
                 * `--selftest` 只在**一侧**偏置乘子。如果偏了还处处一致，说明扫描没触到舍入决策，
                 * 上面那个干净结果就什么也不证明。 */
#ifdef MEASURE_WRONG_MULTIPLIER
                const int32_t cmsis_multiplier = multipliers[m] + (MEASURE_WRONG_MULTIPLIER);
#else
                const int32_t cmsis_multiplier = multipliers[m];
#endif
                int32_t want = arm_nn_requantize(acc, cmsis_multiplier, shift);
                if (want < INT8_MIN) {
                    want = INT8_MIN;
                }
                if (want > INT8_MAX) {
                    want = INT8_MAX;
                }
                const int diff = got > (int)want ? got - (int)want : (int)want - got;
                ++compared;
                if (diff != 0) {
                    ++mismatched;
                    if (diff > worst) {
                        worst = diff;
                        worst_acc = acc;
                        worst_multiplier = multipliers[m];
                        worst_shift = shift;
                    }
                }
            }
        }
    }

    printf("[requant-parity] compared=%lld mismatched=%lld worst_abs_diff=%d\n", (long long)compared,
           (long long)mismatched, worst);
    if (mismatched != 0) {
        printf("[requant-parity] first/worst case: acc=%d multiplier=0x%08X shift=%d\n", worst_acc,
               (unsigned)worst_multiplier, worst_shift);
        printf("[requant-parity] VERDICT: NOT the same function -- a convolution-level bitwise claim "
               "would be false\n");
        return 1;
    }
    printf("[requant-parity] VERDICT: same function on every sampled point; the convolution "
           "comparison is about plumbing, not rounding\n");
    return 0;
}
