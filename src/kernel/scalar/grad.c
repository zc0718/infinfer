// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar reverse bodies: `dz = dy * f'(z)`, each one derived from the forward scalar
 *            body rather than from a table of derivatives.
 * @brief [zh] 标量反向体：`dz = dy * f'(z)`，每一个都由标量前向体推导，而不是查一张导数表。
 * @since 0.3.0
 */

/* Why the derivative is taken at `z` (the pre-activation) and not at `y` (the output): the two are
 * interchangeable only when `f` is invertible, and relu is not -- half of its output says
 * "somewhere <= 0" without saying where. Reading `z` keeps every reverse body in this file a
 * function of the same argument its forward took, so a caller retains one buffer instead of two,
 * and it is why `relu_grad` takes two inputs while `relu` takes one.
 *
 * Why these bodies live next to the forwards instead of in a separate reverse tier: the rule this
 * repository enforces is that the scalar row *defines* the meaning (every other tier is proven
 * equivalent to it). A derivative computed anywhere else would be a second definition, and the
 * finite-difference test would then be comparing an implementation against itself.
 *
 * 为什么导数取自 `z`（激活前的值）而不是 `y`（输出）：只有在 `f` 可逆时两者才等价，而 relu 不可逆
 * ——输出的那一半 0 只说"某处 <= 0"，没说在哪。读 `z` 让本文件里每个反向体都是它前向同一个入参的
 * 函数，调用方因此只保留一块缓冲、而不是两块；这也是 `relu_grad` 收两个输入、而 `relu` 只收一个
 * 的原因。
 *
 * 为什么反向体与前向放在一起、而不单开一个"反向档位"：本仓执行的规矩是**标量行定义语义**
 * （其它每一档都要被证明与它等价）。导数算在别处就等于第二个定义，而有限差分测试会变成拿一份
 * 实现和它自己比。
 */

/**
 * @brief [en] relu's reverse body: `dz[i] = (z[i] > 0) ? dy[i] : 0`.
 * @brief [zh] relu 的反向体：`dz[i] = (z[i] > 0) ? dy[i] : 0`。
 * @note [en] `inputs[0]` is the pre-activation `z`, `inputs[1]` is the incoming gradient `dy`.
 * @note [zh] `inputs[0]` 是激活前的 `z`，`inputs[1]` 是上游传来的梯度 `dy`。
 * @note [en] The subgradient at exactly `0` is `0`, matching the forward's choice of `0` there;
 *            a central difference at `0` reports `0.5`, so a test has to sample away from it or
 *            it would be pinning a different convention.
 * @note [zh] 恰好落在 `0` 处的次梯度取 `0`，与前向在该点取 `0` 的选择一致；在 `0` 处做中心差分
 *            得到的是 `0.5`，所以测试必须在离开 `0` 的点上取样，否则钉住的是另一套约定。
 * @since 0.3.0
 */
infr_status infr_scalar_relu_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant) {
    const float *z;
    const float *dy;
    float *dz;
    uint32_t i;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    z = (const float *)inputs[0];
    dy = (const float *)inputs[1];
    dz = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        /* The comparison is against the forward's own predicate (`in[i] > 0.0F`), not against
         * `>=`: at `z == 0` the forward outputs `0`, and a derivative that says 1 there would
         * claim the output moves when the input does not.
         *
         * 比较用的是前向自己的判据（`in[i] > 0.0F`），不是 `>=`：`z == 0` 时前向输出 `0`，
         * 一个在该点取 1 的导数等于声称"输入动而输出不动"。 */
        dz[i] = z[i] > 0.0F ? dy[i] : 0.0F;
    }
    return INFR_OK;
}
