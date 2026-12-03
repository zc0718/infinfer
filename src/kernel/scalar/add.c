// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar elementwise binary add: the reference for the `add` cell, used for bias.
 * @brief [zh] 标量逐元素二元加法：`add` 格的参考实现，偏置相加用它。
 * @since 0.1.0
 */

/* Two inputs, one output, `element_count` elements; input and output may alias,
 * because the graph layer reuses the workspace in place for bias adds.
 *
 * 两个输入、一个输出、`element_count` 个元素；输入输出可同一缓冲区，因为图层
 * 做偏置相加时会就地复用工作区。 */

/**
 * @brief [en] y[i] = a[i] + b[i] over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 计算 y[i] = a[i] + b[i]。
 * @since 0.1.0
 */
infr_status infr_scalar_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        y[i] = a[i] + b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] y[i] = saturate(a[i] + b[i] - zero_point) over `element_count` int8 elements.
 * @brief [zh] 对 `element_count` 个 int8 元素计算 y[i] = saturate(a[i] + b[i] - 零点)。
 * @note [en] Why the zero point is subtracted once and not twice: with `a`, `b` and `y` sharing one
 *            `(scale, zero_point)`, the real-valued sum is `(qa - z + qb - z) * s`, so the quantised
 *            result is `qa + qb - 2z + z`. Subtracting `2z` would be the same thing said the long
 *            way, and subtracting `z` twice by mistake is the defect this note exists to prevent.
 * @note [zh] 为什么零点只减一次而不是两次：`a`、`b`、`y` 共用一组 `(scale, 零点)` 时，实值和是
 *            `(qa - z + qb - z) * s`，于是量化结果是 `qa + qb - 2z + z`。写 `qa + qb - 2z` 说的是
 *            同一件事的长版，而"不小心减了两次 z"正是这条注释要防的缺陷。
 * @note [en] Saturation is part of the arithmetic, not an afterthought: an int8 add that wrapped
 *            would turn 100 + 100 into -56, which no tolerance would flag because it is a plausible
 *            value. Both ends are tested.
 * @note [zh] 饱和是算术的一部分，不是事后补丁：会回绕的 int8 加法把 100 + 100 变成 -56，而任何容差
 *            都抓不到它——因为那是个看起来合理的值。两端都有用例。
 * @since 0.1.0
 */
infr_status infr_scalar_add_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    int32_t zero_point;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The quant record is the whole precondition, so its absence is a refusal rather than a silent
     * assumption of zero. An int8 add with the wrong zero point is off by a constant that looks like
     * a rounding error.
     *
     * 量化记录就是全部前提，所以缺了它是拒绝而不是默默假设零点为零。零点错的 int8 加法偏差是个
     * 常数，看起来很像舍入误差。 */
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    zero_point = quant->zero_point;
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        int32_t sum = (int32_t)a[i] + (int32_t)b[i] - zero_point;
        if (sum > 127) {
            sum = 127;
        } else if (sum < -128) {
            sum = -128;
        }
        y[i] = (int8_t)sum;
    }
    return INFR_OK;
}
