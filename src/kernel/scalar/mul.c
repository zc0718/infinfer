// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar elementwise multiply: the reference for the `mul` cell.
 * @brief [zh] 标量逐元素乘法：`mul` 格的参考实现。
 * @since 0.1.0
 */

/* Two inputs, one output, `element_count` elements; input and output may alias.
 * `mul` is the first kernel MobileNetV3's squeeze-and-excite block cannot be built
 * without, and it is a kernel rather than a graph trick for the same reason `add` is:
 * the tier rows get to speed it up without the graph knowing.
 *
 * 两个输入、一个输出、`element_count` 个元素；输入输出可同一缓冲区。`mul` 是
 * MobileNetV3 的 squeeze-and-excite 块**绕不过去**的第一个内核，而它做成 kernel 而不是
 * 图层的小把戏，理由与 `add` 相同：各档可以各自加速，图层不必知道。 */

/**
 * @brief [en] y[i] = a[i] * b[i] over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 计算 y[i] = a[i] * b[i]。
 * @since 0.1.0
 */
infr_status infr_scalar_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
        y[i] = a[i] * b[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] Shared-record int8 multiply: `y[i] = requant((a[i] - z) * (b[i] - z))`.
 * @brief [zh] 共用记录的 int8 乘法：`y[i] = requant((a[i] - z) * (b[i] - z))`。
 * @note [en] The single `infr_quant` is the shared `(scale, zero_point)` of `a`, `b` and `y`, the
 *            same precondition `add`/`sub` state. The multiplier is the shared output step itself:
 *            `(s*(a-z)) * (s*(b-z)) / s = s*(a-z)*(b-z)`. A general three-record multiply is
 *            `infr_mul_i8_requant`, which the graph layer uses when the input steps differ.
 * @note [zh] 单份 `infr_quant` 是 `a`、`b`、`y` 共用的 `(scale, zero_point)`，与 `add`/`sub`
 *            同一条前提。乘子就是共用的输出步长本身：`(s*(a-z)) * (s*(b-z)) / s = s*(a-z)*(b-z)`。
 *            三份记录的通例是 `infr_mul_i8_requant`，输入步长不同时由图层调用它。
 * @since 0.1.0
 */
infr_status infr_scalar_mul_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const int8_t *a;
    const int8_t *b;
    int8_t *y;
    infr_quant ratio;
    int32_t zero_point;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR || !(quant->scale > 0.0F)) {
        return INFR_ERR_UNSUPPORTED;
    }
    ratio = *quant;
    infr_quant_set_requant(&ratio, (double)quant->scale);
    if (ratio.requant_multiplier_q31 == 0 && ratio.requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    a = (const int8_t *)inputs[0];
    b = (const int8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    zero_point = quant->zero_point;
    for (i = 0; i < element_count; ++i) {
        const int32_t product = ((int32_t)a[i] - zero_point) * ((int32_t)b[i] - zero_point);
        y[i] = infr_scalar_requantize_i32(product, &ratio);
    }
    return INFR_OK;
}

/**
 * @brief [en] y[i] = requant((a[i] - za) * (b[i] - zb)): the int8 multiply, three records wide.
 * @brief [zh] y[i] = requant((a[i] - za) * (b[i] - zb))：int8 乘法，三份记录宽。
 * @note [en] Why this is not a row in `matrix.yml`: an `infr_kernel_fn` sees **one** `infr_quant`,
 *            and a quantised multiply genuinely needs three -- the two operands' steps and the
 *            output's. Declaring it as a kernel row would mean either a body that reads two
 *            records it was never given, or a matrix cell that lies about its signature. It sits
 *            beside `infr_activation_i8()` for the same reason: the registry cannot express the
 *            signature, so the entry point is spelled out.
 * @note [zh] 为什么不进 `matrix.yml` 的行：一个 `infr_kernel_fn` 只看得见**一份** `infr_quant`，
 *            而量化乘法真的要三份——两个操作数的步长与输出的步长。做成内核行，要么得到一个去读
 *            两份它从未收到的记录的本体，要么得到一格在签名上撒谎的矩阵。它与
 *            `infr_activation_i8()` 站在同一处：注册表表达不了这个签名，于是入口单独写出。
 * @note [en] The requantisation tail is the library's **existing** one
 *            (`infr_quant_set_requant` + `infr_scalar_requantize_i32`), not a second rounding
 *            rule: a multiply that rounded differently from every convolution would drift against
 *            the reference by one LSB per layer, and that drift is invisible until the outputs no
 *            longer match.
 * @note [zh] 再量化尾部用的是库**已有**的那一条（`infr_quant_set_requant` +
 *            `infr_scalar_requantize_i32`），不是第二个舍入规则：一次与所有卷积舍入不同的乘法，
 *            会逐层相对参考漂一个 LSB，而这种漂移要到输出对不上时才会显形。
 * @param a [en] First operand; `element_count` bytes. Must not be NULL.
 * @param a [zh] 第一个操作数；`element_count` 字节。不得为 NULL。
 * @param b [en] Second operand; `element_count` bytes. Must not be NULL. May alias `a` or `y`.
 * @param b [zh] 第二个操作数；`element_count` 字节。不得为 NULL。可与 `a` 或 `y` 同区。
 * @param y [en] Output; `element_count` bytes. Must not be NULL.
 * @param y [zh] 输出；`element_count` 字节。不得为 NULL。
 * @param element_count [en] Elements in all three buffers.
 * @param element_count [zh] 三个缓冲的元素数。
 * @param a_quant [en] First operand's per-tensor record; must not be NULL.
 * @param a_quant [zh] 第一个操作数的逐张量记录；不得为 NULL。
 * @param b_quant [en] Second operand's per-tensor record; must not be NULL.
 * @param b_quant [zh] 第二个操作数的逐张量记录；不得为 NULL。
 * @param y_quant [en] Output's per-tensor record; its zero point is the one added back, and its
 *            scale is the denominator of the requantisation ratio.
 * @param y_quant [zh] 输出的逐张量记录；它的零点是被加回去的那个，它的 scale 是再量化比率的
 *            分母。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null pointer; INFR_ERR_UNSUPPORTED when any
 *         record is absent, per-channel, or resolves to a ratio the fixed-point pair cannot hold
 *         (`a_quant->scale * b_quant->scale / y_quant->scale` below `2^-31` or non-positive).
 * @return INFR_OK；空指针时返回 INFR_ERR_INVALID_ARGUMENT；任一份记录缺失、逐通道、或解出的
 *         比率定点对装不下（`a_quant->scale * b_quant->scale / y_quant->scale` 小于 `2^-31`
 *         或非正）时返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 */
infr_status infr_mul_i8_requant(const int8_t *a, const int8_t *b, int8_t *y, uint32_t element_count,
                                const infr_quant *a_quant, const infr_quant *b_quant, const infr_quant *y_quant) {
    infr_quant out_quant;
    int32_t zero_a;
    int32_t zero_b;
    uint32_t i;

    if (a == NULL || b == NULL || y == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (a_quant == NULL || b_quant == NULL || y_quant == NULL) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (a_quant->kind != INFR_QUANT_PER_TENSOR || b_quant->kind != INFR_QUANT_PER_TENSOR ||
        y_quant->kind != INFR_QUANT_PER_TENSOR || !(y_quant->scale > 0.0F)) {
        /* A per-channel multiply needs one multiplier per channel, which is a different loop
         * over a different layout; refusing by name beats running the scalar arm and silently
         * using the first channel's step for all of them.
         *
         * 逐通道乘法需要每通道一个乘子，那是另一个布局上的另一个循环；按名字拒绝，好过跑标量分支
         * 却悄悄拿第一个通道的步长用于全部通道。 */
        return INFR_ERR_UNSUPPORTED;
    }
    out_quant = *y_quant;
    infr_quant_set_requant(&out_quant, ((double)a_quant->scale * (double)b_quant->scale) / (double)y_quant->scale);
    if (out_quant.requant_multiplier_q31 == 0 && out_quant.requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    zero_a = a_quant->zero_point;
    zero_b = b_quant->zero_point;
    for (i = 0; i < element_count; ++i) {
        const int32_t product = ((int32_t)a[i] - zero_a) * ((int32_t)b[i] - zero_b);
        y[i] = infr_scalar_requantize_i32(product, &out_quant);
    }
    return INFR_OK;
}
