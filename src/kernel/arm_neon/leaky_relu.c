// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] NEON implementation of the fp32 leaky rectifier.
 * @brief [zh] fp32 leaky 整流的 NEON 实现。
 * @since 0.1.0
 */

#if defined(__ARM_NEON)
#include <arm_neon.h>

/**
 * @brief [en] `x >= 0 ? x : alpha * x` over four lanes, with a scalar tail.
 * @brief [zh] 四车道的 `x >= 0 ? x : alpha * x`，末端余数走标量。
 * @note [en] The multiply is applied to every lane and the select picks one, rather than branching
 *            per lane: the multiply is one instruction and a branch on a vector mask is not. NaN
 *            lanes compare false and therefore take `alpha * NaN`, which is the NaN the reference
 *            returns.
 * @note [en] **aarch64 only.** With `-mfpu=neon-vfpv4` GCC 11 lowers this mask-plus-select on
 *            32-bit NEON into per-lane `vmov.32 rX, dY[k]` extracts, which measured **10.26**
 *            instructions per element against the scalar row's 7.50 -- a regression shipped as an
 *            optimisation (a7, 2026-12-11). Until a spelling that GCC vectorises on ARMv7 is found
 *            and measured, the 32-bit path keeps the scalar loop.
 * @note [zh] **只在 aarch64 上向量化。** 用 `-mfpu=neon-vfpv4` 时 GCC 11 把 32 位 NEON 上的
 *            "掩码 + 选择"降成逐车道的 `vmov.32 rX, dY[k]` 抽取，实测 **10.26** 条/元素，而
 *            scalar 行是 7.50——把退化当优化发出去（a7，2026-12-11）。在找到并量到一种 GCC
 *            会在 ARMv7 上向量化的写法之前，32 位路径保持标量循环。
 * @note [zh] 乘法对每个车道都做、再由 select 挑一个，而不是逐车道分支：乘法是一条指令，而对
 *            向量掩码分支不是。NaN 车道的比较为假，于是取 `alpha * NaN`，正是参考返回的 NaN。
 * @since 0.1.0
 */
infr_status infr_arm_neon_leaky_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                         const infr_quant *quant) {
    const float *x;
    float *y;
    uint32_t i = 0U;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    x = (const float *)inputs[0];
    y = (float *)outputs[0];

#if defined(__aarch64__)
    {
        /* Read once, before the loop, for `scale`'s aliasing reason.
         * 在循环外只读一次，理由同 `scale` 的别名。 */
        const float alpha = ((const float *)inputs[1])[0];
        const float32x4_t va = vdupq_n_f32(alpha);
        const float32x4_t zero = vdupq_n_f32(0.0F);
        for (; i + 4U <= element_count; i += 4U) {
            const float32x4_t v = vld1q_f32(x + i);
            vst1q_f32(y + i, vbslq_f32(vcgeq_f32(v, zero), v, vmulq_f32(va, v)));
        }
    }
#endif
    {
        const float alpha = ((const float *)inputs[1])[0];
        for (; i < element_count; ++i) {
            y[i] = x[i] >= 0.0F ? x[i] : alpha * x[i];
        }
    }
    return INFR_OK;
}

#endif /* __ARM_NEON */
