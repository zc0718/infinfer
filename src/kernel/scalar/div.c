// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar elementwise binary divide: the reference for the `div` cell.
 * @brief [zh] 标量逐元素二元除法：`div` 格的参考实现。
 * @since 0.1.0
 */

/**
 * @brief [en] y[i] = a[i] / b[i] over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 计算 y[i] = a[i] / b[i]。
 * @note [en] IEEE semantics, no guard: `x / 0` is an infinity and `0 / 0` a NaN, and neither
 *            raises anything the caller could catch. That is deliberate -- an operator that
 *            quietly substituted an epsilon would change the model's arithmetic, and the models
 *            that need one carry it as their own node, where it is visible in the graph.
 * @note [zh] 按 IEEE 语义，不加保护：`x / 0` 得无穷、`0 / 0` 得 NaN，两者都不会抛出调用方能接住的
 *            东西。这是故意的——悄悄塞一个 epsilon 的算子会改变模型的算术，而需要 epsilon 的模型
 *            会把它当作自己的节点带进来，在图里看得见。
 * @note [en] Like `sub`, the operand order is the meaning: `inputs[0]` is the dividend.
 * @note [zh] 与 `sub` 一样，操作数顺序即含义：`inputs[0]` 是被除数。
 * @since 0.1.0
 */
infr_status infr_scalar_div_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        y[i] = a[i] / b[i];
    }
    return INFR_OK;
}
