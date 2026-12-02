// Conan::ImportStart
#include <infinfer/kernel/kernel.h>

/* `silu` is the one activation in this file that is a **composition** rather than a body of its own,
 * so it needs the two cells it is made of. Including the tier's own internal header is the smallest
 * way to say that; the alternative -- writing the logistic curve out a third time here -- is exactly
 * the duplication the composition rule exists to prevent.
 *
 * 本文件里 `silu` 是唯一一个**组合**而不是独立体的激活，所以它需要构成它的两个格。引入本档自己的
 * 内部头是把这件事说清楚的最小方式；另一条路——在这里把逻辑曲线再写第三遍——正是组合规则要防的重复。
 */
#include "scalar_internal.h"

/* The fp32 order is part of the contract, so it is pinned in the source rather than in the build:
 * every kernel and every composition accumulates in the order written, never as a fused
 * multiply-add. Clang honours the standard pragma, GCC needs its own spelling, and MSVC does not
 * contract unless asked. Without the pin, Apple clang on arm64 fuses the tail of a dot product and
 * the bitwise comparison against the training reference fails by one ulp (gaps G-231); the build
 * files are the template's surface, which is why this cannot be a compile flag here.
 *
 * fp32 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC 不主动融合。没有这个钉子，
 * Apple clang 在 arm64 上会把点积尾部融成 FMA，与训练参考的逐位比较就差一个 ulp（gaps G-231）；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
// Conan::ImportEnd

#include <math.h>

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar fused activations: the reference definition of correctness.
 * @brief [zh] 标量融合激活：正确性的参考定义。
 * @since 0.1.0
 */

/* Every other tier must be proven equivalent to these bodies by the parity
 * harness; none of them may redefine what an activation means.
 *
 * 其它档位只能由 parity 骨架证明等价，不得重定义激活的语义。 */

static void act_none_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        out[i] = in[i];
    }
}

static void act_relu_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        out[i] = in[i] > 0.0F ? in[i] : 0.0F;
    }
}

static void act_relu_n1_to_1_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        float v = in[i];
        if (v < -1.0F) {
            v = -1.0F;
        } else if (v > 1.0F) {
            v = 1.0F;
        }
        out[i] = v;
    }
}

static void act_relu6_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        float v = in[i];
        if (v < 0.0F) {
            v = 0.0F;
        } else if (v > 6.0F) {
            v = 6.0F;
        }
        out[i] = v;
    }
}

static void act_tanh_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        out[i] = tanhf(in[i]);
    }
}

static void act_sign_bit_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        out[i] = in[i] < 0.0F ? -1.0F : 1.0F;
    }
}

static void act_hard_swish_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        float shifted = in[i] + 3.0F;
        if (shifted < 0.0F) {
            shifted = 0.0F;
        } else if (shifted > 6.0F) {
            shifted = 6.0F;
        }
        out[i] = in[i] * shifted / 6.0F;
    }
}

static void act_hard_sigmoid_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        float shifted = in[i] + 3.0F;
        if (shifted < 0.0F) {
            shifted = 0.0F;
        } else if (shifted > 6.0F) {
            shifted = 6.0F;
        }
        out[i] = shifted / 6.0F;
    }
}

/* Row order is contract: index == infr_activation value (see kernel.h). */

/**
 * @brief [en] `x * sigmoid(x)`: two registered cells, not a third sigmoid.
 * @brief [zh] `x * sigmoid(x)`：两个已注册的格，不是第三个 sigmoid。
 * @note [en] The signature has no way to report a status, so the two cell calls are made and their
 *            results are trusted here. That is sound because both take the same arguments this
 *            function already validated as non-NULL by construction (`in`, `out` and `n` come from
 *            a caller that owns them), and because a NULL-argument status cannot arise from a
 *            pointer this function produced itself. A composed activation with a failure mode would
 *            have needed `infr_activation_f32` to change shape, which is a bigger decision than
 *            this row deserves.
 * @note [zh] 这个签名没有返回状态的余地，所以两次格调用做完就当作成功。这是成立的：两个格的参数都由
 *            本函数自己产生（`in`、`out`、`n` 来自持有它们的调用方），而空参数那种状态不可能来自
 *            这里造出来的指针。一个**有**失败模式的组合激活，就必须改 `infr_activation_f32` 的形状，
 *            而那是比这一行表项大得多的决定。
 * @since 0.1.0
 */
static void act_silu_f32(const float *in, float *out, uint32_t n) {
    if (n == 0U) {
        return;
    }
    /* `out = sigmoid(in)` then `out *= in`. Two calls over the whole block rather than one loop:
     * that is what keeps this a composition of cells instead of a fourth copy of the logistic
     * curve.
     *
     * 先 `out = sigmoid(in)`，再 `out *= in`。整块两次调用而不是写一个循环：这才让这里是格的组合，
     * 而不是第三条逻辑曲线的副本。 */
    const void *sigmoid_in[1] = {(const void *)in};
    void *sigmoid_out[1] = {(void *)out};
    const void *multiply_in[2] = {(const void *)out, (const void *)in};
    void *multiply_out[1] = {(void *)out};
    (void)infr_scalar_sigmoid_f32(sigmoid_in, sigmoid_out, n, NULL);
    (void)infr_scalar_mul_f32(multiply_in, multiply_out, n, NULL);
}

static const infr_act_f32_fn ACT_TABLE[INFR_ACT_COUNT] = {
    act_none_f32,         /* INFR_ACT_NONE */
    act_relu_f32,         /* INFR_ACT_RELU */
    act_relu_n1_to_1_f32, /* INFR_ACT_RELU_N1_TO_1 */
    act_relu6_f32,        /* INFR_ACT_RELU6 */
    act_tanh_f32,         /* INFR_ACT_TANH */
    act_sign_bit_f32,     /* INFR_ACT_SIGN_BIT */
    act_hard_swish_f32,   /* INFR_ACT_HARD_SWISH */
    act_hard_sigmoid_f32, /* INFR_ACT_HARD_SIGMOID */
    act_silu_f32,         /* INFR_ACT_SILU */
};

/* A plain compile-time assertion now: the reference bodies are C11 like every other
 * translation unit here, because the C99 requirement was retracted (gaps G-56). The
 * header keeps its guard -- that one is for consumers; this one is for us.
 *
 * 现在就是一条普通的编译期断言：参考体与项目其它编译单元一样是 C11，因为 C99 要求
 * 已撤回（gaps G-56）。头文件那个守卫保留——那个服务消费方，这个只服务我们自己。 */
_Static_assert(sizeof(ACT_TABLE) / sizeof(ACT_TABLE[0]) == (size_t)INFR_ACT_COUNT,
               "an activation code without a row must fail the build, not the dispatch");

/**
 * @brief [en] Resolve a fused-activation code to its fp32 scalar body, or NULL when the code is unknown.
 * @brief [zh] 把融合激活码解析为对应的 fp32 标量体；未知码返回 NULL。
 * @since 0.1.0
 */
infr_act_f32_fn infr_activation_f32(infr_activation act) {
    unsigned index = (unsigned)act;
    if (index >= (unsigned)INFR_ACT_COUNT) {
        return NULL; /* Out-of-range codes have no body; the caller must handle NULL. */
    }
    return ACT_TABLE[index];
}
