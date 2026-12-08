// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar leaky ReLU: `y = x >= 0 ? x : alpha * x`, alpha carried as a single-element
 *            input -- the reference for the `leaky_relu` cell.
 * @brief [zh] 标量 leaky ReLU：`y = x >= 0 ? x : alpha * x`，alpha 由一个单元素输入承载——
 *            `leaky_relu` 格的参考实现。
 * @since 0.1.0
 */

/**
 * @brief [en] y[i] = x[i] >= 0 ? x[i] : alpha * x[i], where alpha is `inputs[1][0]`.
 * @brief [zh] y[i] = x[i] >= 0 ? x[i] : alpha * x[i]，其中 alpha 取自 `inputs[1][0]`。
 * @note [en] **Why this is a kernel and not a fused activation code.** `infr_act_f32_fn` is
 *            `(in, out, n)`: three arguments and no room for a parameter. Every fused activation
 *            so far has been parameter-free, and adding a fourth argument to that typedef would
 *            change the signature of every activation body in every tier to serve one operator.
 *            A single-element input tensor is the smallest representation the existing kernel
 *            contract can hold, and it is the same arrangement `scale` states for its factor.
 * @note [zh] **为什么这是内核而不是一个融合激活码。** `infr_act_f32_fn` 是 `(in, out, n)`：三个
 *            参数，没有放参数的位置。到目前为止每一个融合激活都是无参的，而给那个函数指针类型加第四个
 *            参数，等于为了一个算子改动每一档里每一个激活体的签名。单元素输入张量是既有内核契约能装下的
 *            最小表示，也正是 `scale` 为它的因子写下的同一种安排。
 * @note [en] The comparison is `x >= 0`, and that is **not** cosmetic. By value the two predicates
 *            agree at `x == 0` (`alpha * 0` is zero either way), but a bit-exact comparison against
 *            the lowering -- `maximum(x, alpha * x)`, which is what both front ends emit -- found
 *            the difference: `maximum` returns `x` on a tie, so at `x == 0` with a **negative**
 *            alpha it returns `+0.0` while `alpha * x` is `-0.0`. Same number, different bits. `>=`
 *            makes the two paths agree including the sign, which is what a bit-exact assertion can
 *            see and a tolerance cannot.
 * @note [zh] 判据是 `x >= 0`，而这**不是**修饰。按值两个判据在 `x == 0` 时一致（`alpha * 0` 怎么
 *            算都是零），但与降级——`maximum(x, alpha * x)`，两个前端都这么发——逐位比较时发现了
 *            差别：`maximum` 在平局时返回 `x`，所以在 `x == 0` 且 alpha 为**负**时它返回 `+0.0`，
 *            而 `alpha * x` 是 `-0.0`。同一个数，不同的位。`>=` 让两条路连符号一起一致——这是逐位
 *            断言看得见、而容差看不见的东西。
 * @note [en] A NaN input takes the second branch and stays a NaN, which is what `tf.nn.leaky_relu`
 *            does; `alpha * NaN` is NaN, so nothing is silently replaced by a number.
 * @note [zh] NaN 输入走第二条分支、仍然是 NaN，这与 `tf.nn.leaky_relu` 一致；`alpha * NaN` 是
 *            NaN，所以没有任何东西被悄悄换成一个数字。
 * @since 0.1.0
 */
infr_status infr_scalar_leaky_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant) {
    const float *x;
    float *y;
    float alpha;
    uint32_t i;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    x = (const float *)inputs[0];
    y = (float *)outputs[0];
    /* Read once, before the loop, for `scale`'s reason: a caller that aliases `inputs[1]` with part
     * of `outputs[0]` still gets the value it passed in, not one this call already overwrote.
     *
     * 在循环外只读一次，理由同 `scale`：调用方即使让 `inputs[1]` 与 `outputs[0]` 部分重叠，读到的
     * 也是传入那一刻的值，而不是被本次调用覆盖后的那个。 */
    alpha = ((const float *)inputs[1])[0];

    for (i = 0; i < element_count; ++i) {
        y[i] = x[i] >= 0.0F ? x[i] : alpha * x[i];
    }
    return INFR_OK;
}
