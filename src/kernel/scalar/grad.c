// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar reverse bodies: `dz = dy * f'`, each one derived from the forward scalar body
 *            rather than from a table of derivatives.
 * @brief [zh] 标量反向体：`dz = dy * f'`，每一个都由标量前向体推导，而不是查一张导数表。
 * @since 0.1.0
 */

/* **Which argument a reverse body reads**, one rule with two outcomes: read whatever makes the
 * derivative well-defined and cheapest to obtain.
 *
 *  - `z` (the pre-activation) when the forward is **not** invertible: relu's output says
 *    "somewhere <= 0" without saying where, so `z` is the only argument that carries the answer.
 *  - `y` (the output) when it is: `y` is already in hand, and for `sigmoid`/`tanh`/`exp`/`rsqrt`
 *    their derivatives are closed forms in `y` (`y(1-y)`, `1-y^2`, `y`, `-y^3/2`), so retaining
 *    the pre-activation as well would double the activation bill for nothing.
 *
 * The single exception is `mul`, which reads the *other operand* -- that is what the product rule
 * needs, and the graph holds both operands anyway to run the forward.
 *
 * **每个反向体读哪个入参**：一条规则、两种结果——读那个使导数有定义且最省的东西。
 *
 *  - 前向**不可逆**时读 `z`（激活前的值）：relu 的输出只说"某处 <= 0"，不说在哪，只有 `z` 带着答案。
 *  - 可逆时读 `y`（输出）：`y` 本来就在手上，而 `sigmoid`/`tanh`/`exp`/`rsqrt` 的导数都是 `y` 的
 *    闭式（`y(1-y)`、`1-y^2`、`y`、`-y^3/2`），再留一份激活前值等于把激活预算翻倍、换来零收益。
 *
 * 唯一的例外是 `mul`，它读**另一个乘数**——乘积法则要的就是它，而图为跑前向本来就握着两个操作数。
 *
 * Why these bodies live next to the forwards instead of in a separate reverse tier: the rule this
 * repository enforces is that the scalar row *defines* the meaning (every other tier is proven
 * equivalent to it). A derivative computed anywhere else would be a second definition, and the
 * finite-difference test would then be comparing an implementation against itself.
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
 * @since 0.1.0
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

/**
 * @brief [en] exp's reverse body: `dz[i] = dy[i] * y[i]`, because `d/dz exp(z) = exp(z)`.
 * @brief [zh] exp 的反向体：`dz[i] = dy[i] * y[i]`，因为 `d/dz exp(z) = exp(z)`。
 * @note [en] `inputs[0]` is the forward's **output** `y`; reading it instead of re-evaluating
 *            `exp(z)` is exact, not an approximation -- the forward already computed that number.
 * @note [zh] `inputs[0]` 是前向的**输出** `y`；读它而不是重算 `exp(z)` 是精确的、不是近似——
 *            前向本来就算出了那个数。
 * @since 0.1.0
 */
infr_status infr_scalar_exp_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                     const infr_quant *quant) {
    const float *y;
    const float *dy;
    float *dz;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    y = (const float *)inputs[0];
    dy = (const float *)inputs[1];
    dz = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        dz[i] = dy[i] * y[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] sigmoid's reverse body: `dz[i] = dy[i] * y[i] * (1 - y[i])`.
 * @brief [zh] sigmoid 的反向体：`dz[i] = dy[i] * y[i] * (1 - y[i])`。
 * @note [en] `inputs[0]` is the forward's output `y` (no overflow risk in re-deriving it from
 *            `y`, unlike re-evaluating the exponential).
 * @note [zh] `inputs[0]` 是前向的输出 `y`（用 `y` 反推没有溢出风险，这与重算指数不同）。
 * @since 0.1.0
 */
infr_status infr_scalar_sigmoid_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                         const infr_quant *quant) {
    const float *y;
    const float *dy;
    float *dz;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    y = (const float *)inputs[0];
    dy = (const float *)inputs[1];
    dz = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        dz[i] = dy[i] * y[i] * (1.0F - y[i]);
    }
    return INFR_OK;
}

/**
 * @brief [en] tanh's reverse body: `dz[i] = dy[i] * (1 - y[i] * y[i])`.
 * @brief [zh] tanh 的反向体：`dz[i] = dy[i] * (1 - y[i] * y[i])`。
 * @note [en] `inputs[0]` is the forward's output `y`.
 * @note [zh] `inputs[0]` 是前向的输出 `y`。
 * @since 0.1.0
 */
infr_status infr_scalar_tanh_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant) {
    const float *y;
    const float *dy;
    float *dz;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    y = (const float *)inputs[0];
    dy = (const float *)inputs[1];
    dz = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        dz[i] = dy[i] * (1.0F - y[i] * y[i]);
    }
    return INFR_OK;
}

/**
 * @brief [en] rsqrt's reverse body: `dz[i] = dy[i] * (-0.5) * y[i]^3`.
 * @brief [zh] rsqrt 的反向体：`dz[i] = dy[i] * (-0.5) * y[i]^3`。
 * @note [en] `inputs[0]` is the forward's output `y = 1/sqrt(x)`; `d/dx x^(-1/2) = -x^(-3/2)/2`
 *            and `x^(-3/2) = y^3`, so the cube of the output is the whole derivative -- no
 *            division and no re-rooting.
 * @note [zh] `inputs[0]` 是前向的输出 `y = 1/sqrt(x)`；`d/dx x^(-1/2) = -x^(-3/2)/2`，而
 *            `x^(-3/2) = y^3`，所以输出的立方就是整个导数——不用除法、也不用再开方。
 * @note [en] The forward's domain is `x > 0` and this body inherits it: for `x <= 0` the forward
 *            already produced inf/nan, and a derivative computed from that y is not a new lie.
 * @note [zh] 前向的定义域是 `x > 0`，本反向体继承它：`x <= 0` 时前向已经产出 inf/nan，
 *            由那个 y 算出的导数是同一件事的延续，不是新的谎。
 * @since 0.1.0
 */
infr_status infr_scalar_rsqrt_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant) {
    const float *y;
    const float *dy;
    float *dz;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    y = (const float *)inputs[0];
    dy = (const float *)inputs[1];
    dz = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        dz[i] = dy[i] * -0.5F * y[i] * y[i] * y[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] `mul`'s reverse body for **one** side: `d(other) = dy * other`.
 * @brief [zh] `mul` 一侧的反向体：`d(other) = dy * other`。
 * @note [en] `inputs[0]` is the **other** operand (not this side's input) and `inputs[1]` is `dy`.
 *            A product has two partials and the kernel contract has one output, so the graph
 *            calls this body twice with the operands swapped -- which is also why one row is
 *            enough for both: the arithmetic is identical, only the labelling changes.
 * @note [zh] `inputs[0]` 是**另一个**乘数（不是这一侧的输入），`inputs[1]` 是 `dy`。乘积有两个
 *            偏导而内核契约只有一个输出，所以图层把两个操作数交换后调用它两次——这也是为什么
 *            两侧共用一个行：算术完全相同，只有标签变了。
 * @since 0.1.0
 */
infr_status infr_scalar_mul_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                     const infr_quant *quant) {
    const float *other;
    const float *dy;
    float *dz;
    uint32_t i;

    (void)quant;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    other = (const float *)inputs[0];
    dy = (const float *)inputs[1];
    dz = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        dz[i] = dy[i] * other[i];
    }
    return INFR_OK;
}

/**
 * @brief [en] leaky relu's reverse body: `dz[i] = (z[i] >= 0) ? dy[i] : alpha * dy[i]`.
 * @brief [zh] leaky relu 的反向体：`dz[i] = (z[i] >= 0) ? dy[i] : alpha * dy[i]`。
 * @note [en] `inputs[0]` is the pre-activation `z`, `inputs[1]` the incoming gradient `dy`, and
 *            `inputs[2]` the single-element slope -- the same slot the forward read, so the reverse
 *            cannot disagree with the forward about what `alpha` is.
 * @note [zh] `inputs[0]` 是激活前的 `z`、`inputs[1]` 是上游梯度 `dy`、`inputs[2]` 是单元素斜率——
 *            与前向读的是同一个槽，于是反向不可能与前向对"`alpha` 是什么"各说各话。
 * @note [en] The predicate is the forward's own (`in[i] >= 0.0F`), not `> 0`: at exactly zero the
 *            forward returns `0`, which both branches give, but only `>=` leaves the derivative
 *            agreeing with the branch the forward actually took.
 * @note [zh] 判据用的是前向自己的那一个（`in[i] >= 0.0F`），不是 `> 0`：恰在零点前向返回 `0`、两条
 *            分支都给 0，但只有 `>=` 让导数与前向真正走的分支一致。
 * @since 0.1.0
 */
infr_status infr_scalar_leaky_relu_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                            const infr_quant *quant) {
    const float *z;
    const float *dy;
    float *dz;
    float alpha;
    uint32_t i;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || inputs[2] == NULL ||
        outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    z = (const float *)inputs[0];
    dy = (const float *)inputs[1];
    dz = (float *)outputs[0];
    alpha = ((const float *)inputs[2])[0];
    for (i = 0; i < element_count; ++i) {
        dz[i] = z[i] >= 0.0F ? dy[i] : alpha * dy[i];
    }
    return INFR_OK;
}
