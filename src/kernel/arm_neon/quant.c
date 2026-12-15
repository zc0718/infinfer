// Conan::ImportStart
#include <stdint.h>

#include "../scalar/scalar_internal.h"
#include "arm_neon_internal.h"
// Conan::ImportEnd

/* Outside the generated block on purpose: the requantisation body below is the first thing in this
 * file that names a vector type directly, so the header has to be included here rather than
 * inherited from a sibling.
 *
 * 有意放在生成块之外：本文件里第一个直接写出向量类型的体就是下面的再量化，所以这个头要在这里
 * 包含，而不是靠兄弟文件带进来。 */
#if defined(__ARM_NEON)
#include <arm_neon.h>

/* The reference rounding, lane-parallel. `shift > 0` multiplies **before** the high multiply (the
 * reference keeps the precision of a ratio above one that way), so the left shift is saturating
 * and the high multiply follows; every other shift multiplies first and then rounds a right shift
 * half away from zero. The rounding shift is spelled out in integer lanes rather than handed to
 * `vrshlq_s32`: the instruction adds half and shifts towards negative infinity, so on a negative
 * tie (`-10.5`) it answers `-10` where the reference's `round_shift_right` answers `-11`. The
 * scalar tail below already calls the reference; the lane helper reproduces its exact threshold,
 * including the `+1` for negative values. Both branches are computed and selected so a per-channel
 * record with mixed shifts needs no per-lane branching.
 *
 * 参考舍入的车道并行版本。`shift > 0` 时“先乘后取高位”（参考实现用这种方式保住大于 1 的比率的
 * 精度），所以左移是饱和的、高位乘在后；其余移位先乘、再把右移按“半远离零”舍入。舍入右移写成
 * 整数车道运算而不是交给 `vrshlq_s32`：那条指令加半个后向负无穷舍入，于是负的半值（`-10.5`）它
 * 答 `-10`，而参考的 `round_shift_right` 答 `-11`。下面的标量尾巴本来就调参考实现；车道辅助函数
 * 复现它的精确阈值，包括负数那个 `+1`。两条分支都算出来再选，于是混合移位的逐通道记录不需要按
 * 车道分支。 */
/* Narrow one int32 to int8 the way the vector path does: saturate, do not wrap.
 *
 * `(int8_t)value` is a narrowing conversion, and C leaves the result of an out-of-range narrowing
 * conversion implementation-defined -- GCC wraps. The vector loop never sees that because
 * `vqmovn_s32` and `vqmovn_s16` saturate on the way down, but the scalar tail had nothing between
 * the accumulator and the cast, so a tail element whose scaled value left the int8 range came out
 * wrapped. That is not a rounding difference: on a convolution whose output-channel count is not a
 * multiple of eight the last few channels of every pixel were wrong by 255, and the parity chain
 * caught it at length 1 while the instruction-count harness -- C = 64, a multiple of eight -- could
 * not (gaps G-633).
 *
 * 把一个 int32 收窄成 int8，走与向量路径相同的**饱和**而不是回绕。
 *
 * `(int8_t)value` 是窄化转换，C 把越界窄化的结果留为实现定义——GCC 是回绕。向量循环看不到这件事
 * 是因为 `vqmovn_s32`/`vqmovn_s16` 在往下走时已经饱和；而标量尾巴在累加器与强转之间什么都没有，
 * 于是缩放后越界的那个元素被回绕掉了。这不是舍入差异：在**输出通道数不是 8 的倍数**的卷积上，
 * 每个像素的最后几个通道会差 255；一致性链在长度 1 上抓到了它，而指令计数 harness（C=64，8 的
 * 倍数）抓不到（gaps G-633）。 */
static int8_t infr_arm_neon_saturate_i8(int32_t value) {
    if (value < INT8_MIN) {
        return (int8_t)INT8_MIN;
    }
    if (value > INT8_MAX) {
        return (int8_t)INT8_MAX;
    }
    return (int8_t)value;
}

/* Round `x` right by `exponent` (carried as a non-positive lane) half away from zero, matching
 * `round_shift_right()` in `scalar/quant.c` exactly:
 *   mask = (1 << e) - 1; remainder = x & mask;
 *   threshold = (mask >> 1) + (x < 0);
 *   result = (x >> e) + (remainder > threshold);
 * A zero shift returns `x` untouched. The shift is clamped to [-31, 0] by the quantizer, so
 * `1 << e` stays in the signed range until the subtract wraps to the expected all-ones mask.
 *
 * 把 `x` 右移 `exponent`（以非正车道传入）并按半远离零舍入，与 `scalar/quant.c` 的
 * `round_shift_right()` 逐位一致；零移位原样返回 `x`。量化器把移位夹在 [-31, 0]，所以
 * `1 << e` 留在有符号范围内，减法回绕后得到预期的掩码。 */
static int32x4_t infr_arm_neon_round_shift_right_lanes(int32x4_t x, int32x4_t shift) {
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t one = vdupq_n_s32(1);
    const int32x4_t exponent = vsubq_s32(zero, shift);
    const int32x4_t mask = vsubq_s32(vshlq_s32(one, exponent), one);
    const int32x4_t remainder = vandq_s32(x, mask);
    const int32x4_t half = vshrq_n_s32(mask, 1);
    const uint32x4_t negative = vcltq_s32(x, zero);
    const int32x4_t threshold = vaddq_s32(half, vbslq_s32(negative, one, zero));
    const int32x4_t quotient = vshlq_s32(x, vnegq_s32(exponent));
    const uint32x4_t above = vcgtq_s32(remainder, threshold);
    return vaddq_s32(quotient, vbslq_s32(above, one, zero));
}

static int32x4_t infr_arm_neon_requant_lanes(int32x4_t x, int32x4_t mult, int32x4_t shift) {
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t pre = vqshlq_s32(x, shift);
    const int32x4_t hi_pre = vqrdmulhq_s32(pre, mult);
    const int32x4_t hi_raw = vqrdmulhq_s32(x, mult);
    const int32x4_t right = infr_arm_neon_round_shift_right_lanes(hi_raw, vminq_s32(shift, zero));
    const uint32x4_t positive = vcgtq_s32(shift, zero);
    return vbslq_s32(positive, hi_pre, right);
}
#endif

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] arm_neon implementation of the int8 dequantize.
 * @brief [zh] int8 反量化的 arm_neon 实现。
 * @note [en] `quantize` is deliberately absent from this file. The reference divides
 *            (`in[i] / scale`), and AArch32 NEON has no IEEE float divide: a body built on
 *            `vrecpe`/`vrecps` multiplies by a reciprocal, which is a different function. Claiming
 *            the cell for the whole tier would mean claiming bit equality on the armv7hf build
 *            too, so the cell stays `todo` and this file holds only the direction that is exact.
 *            On AArch64 `vdivq_f32` would make it clean, but the claim is per tier, not per build
 *            (gaps G-77).
 * @note [zh] 本文件**故意不含** `quantize`。参考实现做除法（`in[i] / scale`），而 AArch32 NEON
 *            没有 IEEE 浮点除法：用 `vrecpe`/`vrecps` 写出来的是"乘倒数"，是另一个函数。按档位
 *            声明这一格就意味着 armv7hf 构建也要声称逐位相等，所以该格保持 `todo`，本文件只放
 *            精确的那个方向。AArch64 上 `vdivq_f32` 可以让它成立，但声称是按档位而不是按构建
 *            （gaps G-77）。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] int8 to fp32 dequantize, bitwise identical to the reference.
 * @brief [zh] int8 到 fp32 反量化，与参考实现逐位相同。
 * @note [en] The reference computes `(float)((int32_t)in[i] - zero_point) * scale`: an **integer**
 *            subtraction, then one IEEE multiply. Both steps are exact, so there is no window to
 *            argue about -- the verdict is bit equality, and the lanes are widened to int32 before
 *            the subtraction because `zero_point` is an int32 and a 16-bit difference could clip
 *            it.
 * @note [zh] 参考实现算的是 `(float)((int32_t)in[i] - zero_point) * scale`：先做**整数**减法，
 *            再做一次 IEEE 乘法。两步都精确，所以没有容差可谈——判据是位相等；减法前把车道
 *            扩到 int32，因为 `zero_point` 是 int32，16 位差值可能截断它。
 * @since 0.1.0
 */
infr_status infr_arm_neon_dequantize_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                        const infr_quant *quant) {
    const int8_t *in;
    float *out;
    float scale;
    int32_t zero_point;
    int32x4_t vzero;
    uint32_t i = 0U;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Same order as the reference: pointers first, then the quantisation parameters. A NaN scale
     * fails the comparison too, which is the intent. */
    if (quant == NULL || quant->kind == INFR_QUANT_NONE || !(quant->scale > 0.0F)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const int8_t *)inputs[0];
    out = (float *)outputs[0];
    scale = quant->scale;
    zero_point = quant->zero_point;
    vzero = vdupq_n_s32(zero_point);

    {
        const int8_t *ip = in;
        float *op = out;
        for (; i + 8U <= element_count; i += 8U, ip += 8, op += 8) {
            /* i8 -> i16 -> i32 in two steps: NEON has no direct 8-to-32 widening move, and the
             * intermediate int16 form is what `vmovl_s16` takes. */
            const int16x8_t wide = vmovl_s8(vld1_s8(ip));
            const int32x4_t lo = vsubq_s32(vmovl_s16(vget_low_s16(wide)), vzero);
            const int32x4_t hi = vsubq_s32(vmovl_s16(vget_high_s16(wide)), vzero);
            vst1q_f32(op, vmulq_n_f32(vcvtq_f32_s32(lo), scale));
            vst1q_f32(op + 4, vmulq_n_f32(vcvtq_f32_s32(hi), scale));
        }
        for (; i < element_count; ++i, ++ip, ++op) {
            *op = (float)((int32_t)*ip - zero_point) * scale;
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 requantisation: an optional bias, a Q0.31 multiply, a shift, then narrow to int8.
 * @brief [zh] int8 再量化：可选偏置、一次 Q0.31 乘、一次移位，然后窄化到 int8。
 * @param inputs [en] `inputs[0]` is the int32 accumulator, `inputs[1]` the optional int32 bias.
 * @param inputs [zh] `inputs[0]` 是 int32 累加器，`inputs[1]` 是可选的 int32 偏置。
 * @param outputs [en] `outputs[0]` receives `element_count` int8 values.
 * @param outputs [zh] `outputs[0]` 接收 `element_count` 个 int8。
 * @param element_count [en] Element count, one int8 output each.
 * @param element_count [zh] 元素数，每个元素一个 int8 输出。
 * @param quant [en] The requantisation record; `requant_pairs` selects per-channel multipliers.
 * @param quant [zh] 再量化记录；`requant_pairs` 选择逐通道乘子。
 * @return [en] `INFR_OK`, or `INFR_ERR_INVALID_ARGUMENT` under the same conditions the reference
 *             rejects.
 * @return [zh] `INFR_OK`，或在与参考实现相同的条件下返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] The per-channel record needs no unpacking: `vld2q_s32` hands back lane j of `val[0]` as
 *            the multiplier and lane j of `val[1]` as the shift, which is exactly the layout the
 *            caller wrote.
 * @note [zh] 逐通道记录不需要解包：`vld2q_s32` 返回的 `val[0]` 第 j 条就是乘子、`val[1]` 第 j 条
 *            就是移位，正是调用方写下的布局。
 * @since 0.1.0
 */
infr_status infr_arm_neon_requant_i32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant) {
    const int32_t *src;
    const int32_t *bias;
    int8_t *dst;
    int32_t mult;
    int32_t shift;
    int32x4_t zp;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind == INFR_QUANT_NONE || !(quant->requant_multiplier > 0.0F)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    src = (const int32_t *)inputs[0];
    bias = (const int32_t *)inputs[1];
    dst = (int8_t *)outputs[0];
    zp = vdupq_n_s32(quant->zero_point);

    if (quant->requant_pairs == NULL) {
        mult = quant->requant_multiplier_q31;
        shift = quant->requant_shift;
        i = 0U;
        for (; i + 8U <= element_count; i += 8U) {
            int32x4_t a0 = vld1q_s32(src + i);
            int32x4_t a1 = vld1q_s32(src + i + 4);
            if (bias != NULL) {
                a0 = vaddq_s32(a0, vld1q_s32(bias + i));
                a1 = vaddq_s32(a1, vld1q_s32(bias + i + 4));
            }
            const int32x4_t r0 = infr_arm_neon_requant_lanes(a0, vdupq_n_s32(mult), vdupq_n_s32(shift));
            const int32x4_t r1 = infr_arm_neon_requant_lanes(a1, vdupq_n_s32(mult), vdupq_n_s32(shift));
            const int16x8_t s16 = vcombine_s16(vqmovn_s32(vaddq_s32(r0, zp)), vqmovn_s32(vaddq_s32(r1, zp)));
            vst1_s8(dst + i, vqmovn_s16(s16));
        }
        for (; i < element_count; ++i) {
            const int32_t acc = src[i] + (bias != NULL ? bias[i] : 0);
            const int32x4_t r = infr_arm_neon_requant_lanes(vdupq_n_s32(acc), vdupq_n_s32(mult), vdupq_n_s32(shift));
            dst[i] = infr_arm_neon_saturate_i8(vgetq_lane_s32(vaddq_s32(r, zp), 0));
        }
        return INFR_OK;
    }

    {
        const int32_t *pair = quant->requant_pairs;
        i = 0U;
        for (; i + 8U <= element_count; i += 8U) {
            int32x4_t a0 = vld1q_s32(src + i);
            int32x4_t a1 = vld1q_s32(src + i + 4);
            if (bias != NULL) {
                a0 = vaddq_s32(a0, vld1q_s32(bias + i));
                a1 = vaddq_s32(a1, vld1q_s32(bias + i + 4));
            }
            const int32x4x2_t p0 = vld2q_s32(pair);
            const int32x4x2_t p1 = vld2q_s32(pair + 8);
            const int32x4_t r0 = infr_arm_neon_requant_lanes(a0, p0.val[0], p0.val[1]);
            const int32x4_t r1 = infr_arm_neon_requant_lanes(a1, p1.val[0], p1.val[1]);
            const int16x8_t s16 = vcombine_s16(vqmovn_s32(vaddq_s32(r0, zp)), vqmovn_s32(vaddq_s32(r1, zp)));
            vst1_s8(dst + i, vqmovn_s16(s16));
            pair += 16;
        }
        for (; i < element_count; ++i) {
            const int32_t acc = src[i] + (bias != NULL ? bias[i] : 0);
            const int32x4_t r =
                infr_arm_neon_requant_lanes(vdupq_n_s32(acc), vdupq_n_s32(pair[0]), vdupq_n_s32(pair[1]));
            dst[i] = infr_arm_neon_saturate_i8(vgetq_lane_s32(vaddq_s32(r, zp), 0));
            pair += 2;
        }
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
