// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar elementwise binary subtract: the reference for the `sub` cell.
 * @brief [zh] 标量逐元素二元减法：`sub` 格的参考实现。
 * @since 0.1.0
 */

/**
 * @brief [en] y[i] = a[i] - b[i] over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 计算 y[i] = a[i] - b[i]。
 * @note [en] The order of the operands is the operator's meaning, so `inputs[0]` is the minuend
 *            and `inputs[1]` the subtrahend -- a front end that swaps them gets a model that
 *            still runs and is wrong everywhere.
 * @note [zh] 操作数顺序就是算子的含义：`inputs[0]` 是被减数、`inputs[1]` 是减数；前端若把它们
 *            对调，得到的模型照样能跑，而且处处都错。
 * @note [en] Output may alias either input: the graph layer subtracts a mean in place.
 * @note [zh] 输出可与任一输入同一缓冲区：图层会就地减去均值。
 * @since 0.1.0
 */
infr_status infr_scalar_sub_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    const float *a;
    const float *b;
    float *y;
    uint32_t i;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const float *)inputs[0];
    b = (const float *)inputs[1];
    y = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        y[i] = a[i] - b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] y[i] = saturate(a[i] - b[i] + zero_point) over `element_count` int8 elements.
 * @brief [zh] 对 `element_count` 个 int8 元素计算 y[i] = saturate(a[i] - b[i] + 零点)。
 * @note [en] See the header for why the zero point is **added**. The rest of the contract is the
 *            add cell's: shared `(scale, zero_point)`, saturation at both ends, refusal when the
 *            quantisation record is absent or not per-tensor.
 * @note [zh] 零点为什么要**加**，见头文件。其余契约与加法格相同：三者共用 `(scale, 零点)`、两端
 *            饱和、缺记录或记录不是 per-tensor 时拒绝。
 * @since 0.1.0
 */
infr_status infr_scalar_sub_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    int32_t zero_point;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    zero_point = quant->zero_point;
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        int32_t difference = (int32_t)a[i] - (int32_t)b[i] + zero_point;
        if (difference > 127) {
            difference = 127;
        } else if (difference < -128) {
            difference = -128;
        }
        y[i] = (int8_t)difference;
    }
    return INFR_OK;
}
