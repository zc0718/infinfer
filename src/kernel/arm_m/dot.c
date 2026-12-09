// Conan::ImportStart
#include <stdint.h>

#include "../scalar/scalar_internal.h"
#include "arm_m_internal.h"
// Conan::ImportEnd

#if defined(__ARM_FEATURE_DSP)
#include <arm_acle.h>

/*!
 * @ingroup group_arm_m
 * @file
 * @brief [en] Cortex-M DSP int8 dot product that stops at the int32 accumulator.
 * @brief [zh] 停在 int32 累加器上的 Cortex-M DSP int8 点积。
 * @since 0.1.0
 */

/**
 * @brief [en] int8 dot product into an int32 accumulator, bitwise equal to the scalar body.
 * @brief [zh] int8 点积写进 int32 累加器，与 scalar 体逐位相同。
 * @note [en] Same pairing as `infr_arm_m_fc_i8`: each half of the packed word is a signed 16-bit
 *            value carrying one int8, which is the shape `SMLAD` expects, and it accumulates
 *            `a0*b0 + a1*b1` into one int32 register. Integer addition is associative, so the
 *            result equals the scalar loop's rather than merely approximating it.
 * @note [zh] 与 `infr_arm_m_fc_i8` 同样的打包：打包字的每一半都是承载一个 int8 的有符号 16 位值，
 *            正是 `SMLAD` 期望的形状，它把 `a0*b0 + a1*b1` 累加进一个 int32 寄存器。整数加法可
 *            结合，因此结果与标量循环**相等**而不是接近。
 * @since 0.1.0
 */
static int32_t infr_arm_m_dot_row(const int8_t *x, const int8_t *w, uint32_t element_count) {
    int32_t acc = 0;
    uint32_t i = 0U;

    for (; i + 16U <= element_count; i += 16U) {
        acc = infr_arm_m_mac16(x + i, w + i, acc);
    }
    if (i + 8U <= element_count) {
        acc = infr_arm_m_mac8(x + i, w + i, acc);
        i += 8U;
    }
    if (i + 4U <= element_count) {
        acc = infr_arm_m_mac4(x + i, w + i, acc);
        i += 4U;
    }
    /* Tail of fewer than four lanes: the paired instruction cannot help. */
    for (; i < element_count; ++i) {
        acc += (int32_t)x[i] * (int32_t)w[i];
    }
    return acc;
}

infr_status infr_arm_m_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant) {
    const int8_t *x;
    const int8_t *w;
    int32_t *out;
    uint32_t rows;
    uint32_t r;
    uint32_t pixels;
    uint32_t p;

    /* `quant->channel_count` rows in one call, exactly as the scalar body reads it: the row loop is
     * outside the DSP path, so the packed multiply-accumulate and the tail are untouched and the
     * per-row result stays bitwise equal to the scalar body's.
     *
     * `quant->channel_count` 指定一次调用算几行，读法与 scalar 体完全相同：行循环在 DSP 路径
     * **外面**，所以打包乘加与尾部都没动，逐行结果仍与 scalar 体逐位相同。 */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    x = (const int8_t *)inputs[0];
    w = (const int8_t *)inputs[1];
    out = (int32_t *)outputs[0];
    rows = (quant != NULL && quant->channel_count != 0U) ? quant->channel_count : 1U;
    /* Window-major, one window unless the caller asks for more; `w` is restored per window.
     * 按窗口优先，调用者不要更多时只有一个窗口；每个窗口都要把 `w` 复位。 */
    pixels = (quant != NULL && quant->pixel_count > 1U) ? quant->pixel_count : 1U;
    for (p = 0U; p < pixels; ++p) {
        const int8_t *wp = w;
        for (r = 0; r < rows; ++r) {
            out[r] = infr_arm_m_dot_row(x, wp, element_count);
            wp += element_count;
        }
        out += rows;
        x += element_count;
    }
    return INFR_OK;
}

#endif /* __ARM_FEATURE_DSP */
