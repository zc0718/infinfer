// Conan::ImportStart
#include <math.h>

#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar elementwise maximum: the reference for the `maximum` cell.
 * @brief [zh] 标量逐元素取大：`maximum` 格的参考实现。
 * @since 0.1.0
 */

/**
 * @brief [en] y[i] = max(a[i], b[i]) over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 计算 y[i] = max(a[i], b[i])。
 * @note [en] This is the **propagating** form, `a >= b ? a : b`, not `fmaxf`: with a NaN operand
 *            `fmaxf` returns the other operand and the NaN disappears, while TensorFlow's
 *            `tf.maximum` propagates it. The front end's semantics win here, because a model whose
 *            NaN is silently replaced by a number is a model whose failure is invisible.
 * @note [zh] 这里是**传播**写法 `a >= b ? a : b`，不是 `fmaxf`：遇到 NaN 时 `fmaxf` 返回另一个
 *            操作数、NaN 就此消失，而 TensorFlow 的 `tf.maximum` 会传播它。这里以前端的语义为准
 *            —— NaN 被悄悄换成一个数字的模型，等于失败不可见。
 * @note [en] Written with a comparison rather than a library call on purpose: the scalar tier is
 *            linked into freestanding images with no libm, and this keeps the cell free of that
 *            dependency.
 * @note [zh] 刻意用比较而不是库调用：标量档会被链进没有 libm 的裸机镜像，这样这一格就不带那个
 *            依赖。
 * @since 0.1.0
 */
infr_status infr_scalar_maximum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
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
            y[i] = (x >= z) ? x : z;
        }
    }
    return INFR_OK;
}
