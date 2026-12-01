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
