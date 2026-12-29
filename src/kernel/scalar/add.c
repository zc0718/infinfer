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

/**
 * @brief [en] y[i] = scale(a[i] - za) + scale(b[i] - zb) + zy: the requantising int8 add.
 * @brief [zh] y[i] = scale(a[i] - za) + scale(b[i] - zb) + zy：需要再量化的 int8 加法。
 * @note [en] The shared record the row's body requires is the *common* case (a residual add whose
 *            operands already share the output's step); a floating-point model quantised by
 *            someone else's converter hands back the general case, where each operand has its own
 *            step and the sum is stored in a third. Two records cannot express that, so it lives
 *            here beside `infr_activation_i8()` and `infr_mul_i8_requant()` rather than in the
 *            registry.
 * @note [zh] 那一行的本体要求的共用记录是**常见**情形（残差加法，两个操作数本来就与输出同一步）；
 *            由别人的转换器量化出来的浮点模型给的是通例——每个操作数各有一步、和存进第三步。两份记录
 *            表达不了它，所以它和 `infr_activation_i8()`、`infr_mul_i8_requant()` 一样住在这里，
 *            而不是注册表里。
 * @note [en] Each term is scaled with **its own** record and only the sum is clamped, which is what
 *            the reference kernels do; see `infr_scalar_scale_i32` for why clamping first is wrong.
 * @note [zh] 每一项用**自己的**记录缩放、只对和截断一次，这正是参考内核的做法；为什么先截断是错的，
 *            见 `infr_scalar_scale_i32`。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_add_i8_requant(const int8_t *a, const int8_t *b, int8_t *y, uint32_t element_count,
                                const infr_quant *a_quant, const infr_quant *b_quant, const infr_quant *y_quant) {
    infr_quant scale_a;
    infr_quant scale_b;
    uint32_t i;

    if (a == NULL || b == NULL || y == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (a_quant == NULL || b_quant == NULL || y_quant == NULL || a_quant->kind != INFR_QUANT_PER_TENSOR ||
        b_quant->kind != INFR_QUANT_PER_TENSOR || y_quant->kind != INFR_QUANT_PER_TENSOR || !(y_quant->scale > 0.0F)) {
        return INFR_ERR_UNSUPPORTED;
    }
    scale_a = *y_quant;
    scale_a.zero_point = 0;
    infr_quant_set_requant(&scale_a, (double)a_quant->scale / (double)y_quant->scale);
    scale_b = scale_a;
    infr_quant_set_requant(&scale_b, (double)b_quant->scale / (double)y_quant->scale);
    if (scale_a.requant_multiplier_q31 == 0 && scale_a.requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (scale_b.requant_multiplier_q31 == 0 && scale_b.requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (i = 0; i < element_count; ++i) {
        const int32_t sum = infr_scalar_scale_i32((int32_t)a[i] - a_quant->zero_point, &scale_a) +
                            infr_scalar_scale_i32((int32_t)b[i] - b_quant->zero_point, &scale_b) + y_quant->zero_point;
        y[i] = infr_scalar_clamp_i8(sum);
    }
    return INFR_OK;
}
