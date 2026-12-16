// Conan::ImportStart
#include <math.h>

#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar logistic sigmoid body: the reference definition of correctness for the cell.
 * @brief [zh] 标量 logistic sigmoid 体：该格的正确性定义。
 * @since 0.1.0
 */

/* Declared scalar-only for the same reason as `exp`: the body is a libm call, so a hand-written
 * vector version would either be that call in a loop or a polynomial carrying its own accuracy
 * contract, and the second belongs to a vendor backend (ADR-007).
 *
 * The obvious form `1 / (1 + expf(-x))` needs no special case for large `|x|`: the exponential
 * saturates to +inf at about `x = -88.7` and `1 / inf` is exactly zero, which is the answer. What
 * would need a case is the *algebraically* rearranged form (`expf(x) / (1 + expf(x))` for
 * negative x), and that is why the straightforward one is written here.
 *
 * 与 `exp` 同一个理由只声明 scalar 档：函数体是一次 libm 调用，手写向量体要么是同一个调用套
 * 循环、要么是自带精度契约的多项式，后者属于厂商后端（ADR-007）。
 *
 * 明显的写法 `1 / (1 + expf(-x))` 对大的 `|x|` 不需要特判：指数在 `x = -88.7` 附近饱和成
 * +inf，而 `1 / inf` 恰好就是 0，也就是答案。真正需要特判的是**代数上重排**过的写法（负半轴
 * 用 `expf(x) / (1 + expf(x))`）——这正是这里写直白写法的原因。
 */

/**
 * @brief [en] Unquantized fp32 sigmoid over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 做非量化 fp32 sigmoid。
 * @note [en] In-place is safe: element `i` is read before it is written and no element depends on
 *            another.
 * @note [zh] 就地安全：第 `i` 个元素先读后写，且元素之间没有依赖。
 * @since 0.1.0
 */
infr_status infr_scalar_sigmoid_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        out[i] = 1.0F / (1.0F + expf(-in[i]));
    }
    return INFR_OK;
}

static int8_t sigmoid_i8_from_real(float value, const infr_quant *quant) {
    float scaled = roundf(value / quant->scale) + (float)quant->zero_point;

    if (scaled <= -128.0F) {
        return (int8_t)-128;
    }
    if (scaled >= 127.0F) {
        return (int8_t)127;
    }
    return (int8_t)scaled;
}

/**
 * @brief [en] Quantised sigmoid: the input's `(scale, zero_point)` is preserved by the output.
 * @brief [zh] 量化 sigmoid：输出沿用输入的 `(scale, zero_point)`。
 * @note [en] Same formula as `infr_activation_i8(INFR_ACT_SIGMOID)` but as a registry body so a
 *            `sigmoid` graph node can dispatch on an int8 slot; the record must be per-tensor with
 *            a positive scale because a curve cannot change the tensor's mapping with one record.
 * @note [zh] 与 `infr_activation_i8(INFR_ACT_SIGMOID)` 同一公式，但作为注册表本体，让 `sigmoid`
 *            图节点能在 int8 槽上派发；记录必须是逐张量且 scale 为正，因为一份记录无法让曲线改变
 *            张量映射。
 * @since 0.1.0
 */
infr_status infr_scalar_sigmoid_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant) {
    const int8_t *in;
    int8_t *out;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR || !(quant->scale > 0.0F)) {
        return INFR_ERR_UNSUPPORTED;
    }
    in = (const int8_t *)inputs[0];
    out = (int8_t *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        const float value = ((float)in[i] - (float)quant->zero_point) * quant->scale;
        out[i] = sigmoid_i8_from_real(1.0F / (1.0F + expf(-value)), quant);
    }
    return INFR_OK;
}
