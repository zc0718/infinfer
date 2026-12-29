// Conan::ImportStart
#include <math.h>

#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar elementwise minimum: the reference for the `minimum` cell.
 * @brief [zh] 标量逐元素取小：`minimum` 格的参考实现。
 * @since 0.1.0
 */

/**
 * @brief [en] y[i] = min(a[i], b[i]) over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 计算 y[i] = min(a[i], b[i])。
 * @note [en] The mirror of `maximum`: `a <= b ? a : b`, which propagates NaN the way
 *            `tf.minimum` does instead of dropping it the way `fminf` would.
 * @note [zh] 与 `maximum` 对称：`a <= b ? a : b`，按 `tf.minimum` 的方式传播 NaN，而不是按
 *            `fminf` 的方式把它丢掉。
 * @since 0.1.0
 */
infr_status infr_scalar_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        const float x = a[i];
        const float z = b[i];
        /* `x != x` is the one comparison IEEE 754 guarantees is true only for a NaN, so the
         * propagation is written out instead of being implied by the operand order: a bare
         * `x >= z ? x : z` keeps the NaN only when it is the *second* operand, which is the kind
         * of asymmetry that survives a test suite and then orders a clamp's operands wrong.
         *
         * `x != x` 是 IEEE 754 保证只对 NaN 成立的那一个比较，所以传播是写出来的、而不是靠操作数
         * 顺序隐含：裸的 `x >= z ? x : z` 只在 NaN 是**第二个**操作数时才把它留下，而这种不对称
         * 恰好能挺过测试套件，然后在某处把夹取的两个操作数写反。 */
        if (isnan(x)) {
            y[i] = x;
        } else if (isnan(z)) {
            y[i] = z;
        } else {
            y[i] = (x <= z) ? x : z;
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] y[i] = min(a[i], b[i]) over `element_count` int8 elements.
 * @brief [zh] 对 `element_count` 个 int8 元素计算 y[i] = min(a[i], b[i])。
 * @note [en] Quantisation preserves order, so under a shared `(scale, zero_point)` the byte
 *            comparison is the real-value comparison; the tie goes to `inputs[0]` like the fp32
 *            body. The cell therefore declares `int8/none` and needs no record.
 * @note [zh] 量化保序，所以共用一组 `(scale, zero_point)` 时字节大小关系就是实值大小关系；平局
 *            与 fp32 体一样归 `inputs[0]`。因此该格声明 `int8/none`，不需要量化记录。
 * @since 0.1.0
 */
infr_status infr_scalar_minimum_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    uint32_t i;

    (void)quant; /* Order-preserving: the byte comparison is the real-value comparison. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        y[i] = (a[i] <= b[i]) ? a[i] : b[i];
    }
    return INFR_OK;
}
