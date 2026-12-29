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
#include <string.h>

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
 * @brief [en] `x * sigmoid(x)`, in place safe.
 * @brief [zh] `x * sigmoid(x)`，就地安全。
 * @note [en] **This row may be called with `out == in`, and the first version
 was wrong because of it.**
 *            It was written as two cell calls over the whole block -- `sigmoid`
 into `out`, then
 *            `out *= in` -- which is right only when the two buffers are distinct. Every executor
 *            in this repository applies an activation to the node's own output, so `out == in` is
 *            the *normal* call, and the second cell then read the sigmoid it had just written: the
 *            block computed `sigmoid(x)**2` and nothing said so. The whole-net decoder blob
 *            found it, because a decoder is the first model in the tree that multiplies an
 *            activation by its own input; on the fixtures that came before, `silu` had never been
 *            applied in place.
 * @note [zh] **这一行会被以 `out == in` 调用，而第一版正是因此写错的。** 它被写成整块两次格调用
 *            ——先把 `sigmoid` 写进 `out`，再 `out *= in`——那只在两个缓冲区不同的时候才对。本仓库
 *            每个执行器都把激活施加在节点自己的输出上，所以 `out == in` 才是**常规**调用，于是第
 *            二次格调用读到的是它刚写进去的 sigmoid：整块算出了 `sigmoid(x)**2`，而且没有任何东西
 *            声张。整网解码器 blob 发现了它，因为解码器是树里第一个把激活乘上它自己输入的模型；
 *            在它之前的夹具里，`silu` 从未被就地施加过。
 * @note [en] The per-element form below keeps the numbers identical to the composition for distinct
 *            buffers (same `1 / (1 + expf(-x))`, same `x * s`), and the reason it must be a loop is
 *            the one above: the input has to be read **before** the output is written. A future
 *            composed activation that needs its input twice owes the same argument.
 * @note [zh] 下面的逐元素写法对不同的缓冲区与那种组合给出**相同**的数（同样的 `1 / (1 + expf(-x))`、
 *            同样的 `x * s`）；而它必须写成循环的理由就是上一条：输入要在输出被写**之前**读。将来任何
 *            需要读两次输入的组合激活，都欠同一条论证。
 * @since 0.1.0
 */
static void act_silu_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        const float value = in[i];
        out[i] = value * (1.0F / (1.0F + expf(-value)));
    }
}

/**
 * @brief [en] `1 / (1 + expf(-x))`, the logistic curve as a *fused activation*.
 * @brief [zh] `1 / (1 + expf(-x))`，作为*融合激活*的逻辑曲线。
 * @note [en] The body is the same expression the `sigmoid` kernel uses, written out rather than
 *            called: an activation body has signature `(in, out, n)` and the kernel takes
 *            `(pointers, count, params)`, so calling it would mean fabricating three arrays per
 *            node. Keeping the two spellings identical is what the contract test pins -- a
 *            detector's class branch goes through this one, so a drift here would show up as a
 *            score that is right to five digits.
 * @note [zh] 本体与 `sigmoid` 内核是同一个表达式，写出来而不是调用：激活体的签名是 `(in, out, n)`，
 *            内核是 `(指针数组, 个数, 参数)`，调用它就等于为每个节点伪造三个数组。两种写法一致由
 *            contract 用例钉住——检测器的类分支走的是这里，所以这里漂移会表现成一个"前五位都对"的
 *            分数。
 * @note [en] In-place is trivially safe here: every element is read before it is written.
 * @note [zh] 就地调用在这里天然安全：每个元素都是先读后写。
 * @since 0.1.0
 */
static void act_sigmoid_f32(const float *in, float *out, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        out[i] = 1.0F / (1.0F + expf(-in[i]));
    }
}

/* The int8 twin of the table above, and the two bodies it actually fills.
 *
 * Why int8 needs its own bodies at all: the fp32 table maps float to float, so a curve needs
 * nothing but the numbers. An int8 tensor carries a step and a zero point, so the same curve is
 * `clamp(round(f((q - zp) * s) / s) + zp)` -- it cannot be expressed without them, and a body that
 * ignored them would compute a different function while returning INFR_OK.
 *
 * What is deliberately **not** here: a body that changes the output scale. `softmax_row_i8` writes
 * 1/256 with zero point -128 because it owns its own output convention; an activation that did the
 * same would need a second `infr_quant` in the call, which is an ABI change. So the rule is: an
 * int8 activation preserves the tensor's record, in and out.
 *
 * 上面那张表的 int8 孪生，以及它真正填上的两个本体。
 *
 * 为什么 int8 需要自己的本体：fp32 表把浮点映射到浮点，曲线只需要数值；而 int8 张量带着步长与零点，
 * 同一条曲线是 `clamp(round(f((q - zp) * s) / s) + zp)`——没有这两个量就表达不出来，而忽略它们的本体
 * 会算另一个函数、却返回 INFR_OK。
 *
 * 故意**没有**的东西：改变输出步长的本体。`softmax_row_i8` 写 1/256、零点 -128，是因为它自带输出约定；
 * 激活若也如此就需要调用里出现第二份 `infr_quant`，那是 ABI 改动。所以规则是：int8 激活进出保持同一份
 * 记录。
 */
static int i8_quant_usable(const infr_quant *quant) {
    return quant != NULL && quant->kind == INFR_QUANT_PER_TENSOR && quant->scale > 0.0F ? 1 : 0;
}

/* `round(y / s) + zp`, held to the full int8 range. Written once because three bodies need it and
 * three copies of a clamp is three places for the range to drift.
 *
 * `round(y / s) + zp`，裁到 int8 全域。写一次是因为三个本体都要它，而三份 clamp 就是三处会让范围漂移的地方。 */
static int8_t i8_from_real(float value, const infr_quant *quant) {
    const float scaled = roundf(value / quant->scale) + (float)quant->zero_point;
    if (scaled <= -128.0F) {
        return (int8_t)-128;
    }
    if (scaled >= 127.0F) {
        return (int8_t)127;
    }
    return (int8_t)scaled;
}

static infr_status act_none_i8(const int8_t *in, int8_t *out, uint32_t n, const infr_quant *quant) {
    (void)quant;
    if (in != out) {
        /* `memmove` and not `memcpy`, and the suppression says which: the identity activation is the
         * one kernel a caller may legitimately run in place, so the two ranges may overlap and
         * `memcpy` would be undefined exactly there. The length is the caller's validated element
         * count, and both bounds are the caller's buffers.
         *
         * 用 `memmove` 而不是 `memcpy`，而抑制注释说的就是这件事：恒等激活是调用方**可以**原地跑的
         * 那一个内核，所以两个区间可能重叠，`memcpy` 恰在那里是未定义行为。长度是调用方校验过的
         * 元素数，两端也都是调用方的缓冲区。 */
        memmove(out, in, (size_t)n); /* DevSkim: ignore DS154189 */
    }
    return INFR_OK;
}

static infr_status act_relu_i8(const int8_t *in, int8_t *out, uint32_t n, const infr_quant *quant) {
    uint32_t i;
    if (i8_quant_usable(quant) == 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (i = 0; i < n; ++i) {
        out[i] = in[i] > quant->zero_point ? in[i] : (int8_t)quant->zero_point;
    }
    return INFR_OK;
}

static infr_status act_sigmoid_i8(const int8_t *in, int8_t *out, uint32_t n, const infr_quant *quant) {
    uint32_t i;
    if (i8_quant_usable(quant) == 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (i = 0; i < n; ++i) {
        const float value = ((float)in[i] - (float)quant->zero_point) * quant->scale;
        out[i] = i8_from_real(1.0F / (1.0F + expf(-value)), quant);
    }
    return INFR_OK;
}

static infr_status act_relu6_i8(const int8_t *in, int8_t *out, uint32_t n, const infr_quant *quant) {
    uint32_t i;
    if (i8_quant_usable(quant) == 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (i = 0; i < n; ++i) {
        float value = ((float)in[i] - (float)quant->zero_point) * quant->scale;
        if (value < 0.0F) {
            value = 0.0F;
        } else if (value > 6.0F) {
            value = 6.0F;
        }
        out[i] = i8_from_real(value, quant);
    }
    return INFR_OK;
}

static infr_status act_hard_swish_i8(const int8_t *in, int8_t *out, uint32_t n, const infr_quant *quant) {
    uint32_t i;
    if (i8_quant_usable(quant) == 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (i = 0; i < n; ++i) {
        const float value = ((float)in[i] - (float)quant->zero_point) * quant->scale;
        float shifted = value + 3.0F;
        if (shifted < 0.0F) {
            shifted = 0.0F;
        } else if (shifted > 6.0F) {
            shifted = 6.0F;
        }
        out[i] = i8_from_real(value * shifted / 6.0F, quant);
    }
    return INFR_OK;
}

static infr_status act_silu_i8(const int8_t *in, int8_t *out, uint32_t n, const infr_quant *quant) {
    uint32_t i;
    if (i8_quant_usable(quant) == 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (i = 0; i < n; ++i) {
        const float value = ((float)in[i] - (float)quant->zero_point) * quant->scale;
        out[i] = i8_from_real(value * (1.0F / (1.0F + expf(-value))), quant);
    }
    return INFR_OK;
}

/* Codes with no int8 body stay NULL. That is the fact the emitter asks about before it writes a
 * file, and the reason this table is not filled with "close enough" approximations: a node whose
 * activation has no body must be refused, not computed as if it had none.
 *
 * 没有 int8 本体的码保持 NULL。这正是发射器写文件之前要问的事实，也是这张表不拿「差不多」的近似去
 * 填满的理由：激活没有本体的节点必须被拒绝，而不是当成没有激活来算。
 */
static const infr_act_i8_fn ACT_TABLE_I8[INFR_ACT_COUNT] = {
    act_none_i8,       /* INFR_ACT_NONE */
    act_relu_i8,       /* INFR_ACT_RELU */
    NULL,              /* INFR_ACT_RELU_N1_TO_1 */
    act_relu6_i8,      /* INFR_ACT_RELU6 */
    NULL,              /* INFR_ACT_TANH */
    NULL,              /* INFR_ACT_SIGN_BIT */
    act_hard_swish_i8, /* INFR_ACT_HARD_SWISH */
    NULL,              /* INFR_ACT_HARD_SIGMOID */
    act_silu_i8,       /* INFR_ACT_SILU */
    act_sigmoid_i8,    /* INFR_ACT_SIGMOID */
};

_Static_assert(sizeof(ACT_TABLE_I8) / sizeof(ACT_TABLE_I8[0]) == (size_t)INFR_ACT_COUNT,
               "an activation code without an int8 row must fail the build, not the dispatch");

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
    act_sigmoid_f32,      /* INFR_ACT_SIGMOID */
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
 * @attacher
 */
infr_act_i8_fn infr_activation_i8(infr_activation act) {
    unsigned index = (unsigned)act;
    if (index >= (unsigned)INFR_ACT_COUNT) {
        return NULL; /* Out-of-range codes have no body; the caller must handle NULL. */
    }
    return ACT_TABLE_I8[index];
}

/**
 * @brief [en] Implements the public `infr_activation_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_activation_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_act_f32_fn infr_activation_f32(infr_activation act) {
    unsigned index = (unsigned)act;
    if (index >= (unsigned)INFR_ACT_COUNT) {
        return NULL; /* Out-of-range codes have no body; the caller must handle NULL. */
    }
    return ACT_TABLE[index];
}
