// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar elementwise binary subtract: the reference for the `sub`
 * cell.
 * @brief [zh] 标量逐元素二元减法：`sub` 格的参考实现。
 * @since 0.1.0
 */

/**
 * @brief [en] y[i] = a[i] - b[i] over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 计算 y[i] = a[i] - b[i]。
 * @note [en] The order of the operands is the operator's meaning, so
 * `inputs[0]` is the minuend and `inputs[1]` the subtrahend -- a front end that
 * swaps them gets a model that still runs and is wrong everywhere.
 * @note [zh] 操作数顺序就是算子的含义：`inputs[0]` 是被减数、`inputs[1]`
 * 是减数；前端若把它们 对调，得到的模型照样能跑，而且处处都错。
 * @note [en] Output may alias either input: the graph layer subtracts a mean in
 * place.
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
    if (infr_scalar_binary_f32_args(inputs, outputs, &a, &b, &y) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (i = 0; i < element_count; ++i) {
        y[i] = a[i] - b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] y[i] = saturate(a[i] - b[i] + zero_point) over `element_count`
 * int8 elements.
 * @brief [zh] 对 `element_count` 个 int8 元素计算 y[i] = saturate(a[i] - b[i] +
 * 零点)。
 * @note [en] See the header for why the zero point is **added**. The rest of
 * the contract is the add cell's: shared `(scale, zero_point)`, saturation at
 * both ends, refusal when the quantisation record is absent or not per-tensor.
 * @note [zh] 零点为什么要**加**，见头文件。其余契约与加法格相同：三者共用
 * `(scale, 零点)`、两端 饱和、缺记录或记录不是 per-tensor 时拒绝。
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
    const infr_status args = infr_scalar_binary_i8_args(inputs, outputs, quant, &a, &b, &y, &zero_point);
    if (args != INFR_OK) {
        return args;
    }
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

/**
 * @brief [en] y[i] = scale(a[i] - za) - scale(b[i] - zb) + zy: the requantising
 * int8 subtract.
 * @brief [zh] y[i] = scale(a[i] - za) - scale(b[i] - zb) + zy：需要再量化的
 * int8 减法。
 * @note [en] The same three-record shape as `infr_add_i8_requant()`, with the
 * second term negated. Both are here for the same measured reason: a detector's
 * box decode subtracts two tensors with different steps and stores the
 * difference in a third, and the row's one-record body cannot serve that graph
 * without silently computing the wrong value.
 * @note [zh] 与 `infr_add_i8_requant()`
 * 同一种三记录形状，第二项取负。两者住在这里是同一个
 *            量出来的理由：检测器的框解码要把两个步长不同的张量相减、差存进第三步，而那一行的
 *            单记录本体服务不了这张图——除非它悄悄算出一个错的值。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_sub_i8_requant(const int8_t *a, const int8_t *b, int8_t *y, uint32_t element_count,
                                const infr_quant *a_quant, const infr_quant *b_quant, const infr_quant *y_quant) {
    infr_quant scale_a;
    infr_quant scale_b;
    uint32_t i;

    const infr_status args = infr_scalar_requant_pair(a, b, y, a_quant, b_quant, y_quant, &scale_a, &scale_b);
    if (args != INFR_OK) {
        return args;
    }
    for (i = 0; i < element_count; ++i) {
        const int32_t difference = infr_scalar_scale_i32((int32_t)a[i] - a_quant->zero_point, &scale_a) -
                                   infr_scalar_scale_i32((int32_t)b[i] - b_quant->zero_point, &scale_b) +
                                   y_quant->zero_point;
        y[i] = infr_scalar_clamp_i8(difference);
    }
    return INFR_OK;
}
