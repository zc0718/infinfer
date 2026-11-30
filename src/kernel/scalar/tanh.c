// Conan::ImportStart
#include <math.h>

#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar hyperbolic tangent body: the reference definition of correctness for the cell.
 * @brief [zh] 标量双曲正切体：该格的正确性定义。
 * @since 0.2.0
 */

/* Scalar-only, and deliberately a libm call rather than `2 * sigmoid(2x) - 1`.
 *
 * The composition is available -- `sigmoid` and `scale`/`shift` are cells -- and a caller that
 * wants it can write it. Doing it *here* would cost accuracy near zero, where `2*sigmoid(2x) - 1`
 * cancels two nearly equal numbers, and that is precisely the region an LSTM cell candidate lives
 * in. The library gets the accurate body from libm and states the trade instead of silently
 * taking the cheap one.
 *
 * 只声明 scalar 档，并且刻意用 libm 调用而不是 `2 * sigmoid(2x) - 1`。
 *
 * 那个组合是可行的——`sigmoid` 与 `scale`/`shift` 都是格——需要它的调用方自己写就行。在**这里**
 * 做会损失零点附近的精度：`2*sigmoid(2x) - 1` 在那里做的是两个相近数相减，而 LSTM 的候选值
 * 恰好住在那一段。本库从 libm 取准确体并把这个取舍写出来，而不是悄悄采用便宜的那条。
 */

/**
 * @brief [en] Unquantized fp32 tanh over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 做非量化 fp32 tanh。
 * @note [en] In-place is safe: element `i` is read before it is written and no element depends on
 *            another.
 * @note [zh] 就地安全：第 `i` 个元素先读后写，且元素之间没有依赖。
 * @since 0.2.0
 */
infr_status infr_scalar_tanh_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant) {
    const float *in;
    float *out;
    uint32_t i;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const float *)inputs[0];
    out = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        out[i] = tanhf(in[i]);
    }
    return INFR_OK;
}
