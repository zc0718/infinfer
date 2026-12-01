// Conan::ImportStart
#include <infinfer/runtime/graph_exec.h>
// Conan::ImportEnd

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

#ifndef INFR_RUNTIME_GRAPH_INTERNAL_HPP
#define INFR_RUNTIME_GRAPH_INTERNAL_HPP

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The parts of the graph object that the forward and the training
 * translation units both need: the operator table and three words of pointer
 * arithmetic.
 * @brief [zh]
 * 前向与训练两个编译单元都要用的那部分图对象：算子表与三行指针换算。
 * @since 0.1.0
 *
 * @note [en] This header exists because `infr_graph_backward` and
 * `infr_graph_step` live in their own translation unit, and the reason they do
 * is link-time trimming: a consumer that only infers pulls `graph_exec.o`, and
 * `graph_train.o` -- with the reverse bodies it registers -- never enters the
 * binary. Keeping the two halves in one object file would make that claim false
 * no matter how the symbols are named.
 * @note [zh] 这个头存在的原因是：`infr_graph_backward` 与 `infr_graph_step`
 * 单独占一个编译单元， 而它们单独占的原因就是链接期裁剪：只做推理的消费者只拉进
 * `graph_exec.o`， `graph_train.o`
 * 连同它注册的反向体根本不进二进制。把两半放回同一个目标文件，
 *            无论符号怎么命名，那个主张都不再成立。
 */

namespace infr_detail {

/**
 * @brief [en] What each operator needs from the graph, in one table.
 * @brief [zh] 每个算子需要图提供什么，集中在一张表里。
 *
 * @note [en] `grad_op == nullptr` marks the ops whose reverse is computed by
 * the training unit itself, because the kernel contract has no shape: `fc`
 * cannot place a partial without
 *            `(M, N, K)`, `sum` cannot broadcast without the input's extent,
 * and `add`/`shift`'s partial with respect to either operand is 1 (their
 * reverse is a copy of `dy`, not a call). Marking them here -- rather than
 * letting `backward` report a missing registration -- is what keeps "how many
 * ops can this object differentiate" honest.
 * @note [zh] `grad_op == nullptr`
 * 标出反向由训练单元自己处理的算子，因为内核契约里没有形状： `fc` 没有 `(M, N,
 * K)` 不知道偏导落在哪，`sum` 不知道输入多大就无从广播，而 `add`/`shift`
 * 对任一操作数的偏导都是 1（它们的反向是把 `dy` 抄过去，不是一次调用）。
 *            在这里标出来——而不是让 `backward`
 * 报"未注册"——是为了让"本对象能对几个算子求导" 这个数字诚实。
 */
struct op_row {
    const char* op;
    const char* grad_op; /* nullptr: computed by the training unit */
    bool reads_output;   /* true: the reverse body reads the node's output (y),
                          false its input (z) */
    uint32_t arity;      /* input slots */
};

inline constexpr op_row kOps[] = {
    {"relu", "relu_grad", false, 1U},
    {"exp", "exp_grad", true, 1U},
    {"sigmoid", "sigmoid_grad", true, 1U},
    {"tanh", "tanh_grad", true, 1U},
    {"rsqrt", "rsqrt_grad", true, 1U},
    /* `copy`'s partial is one and its reverse is `dy` itself, so it is computed by the training
     * unit rather than looked up: the copy *kernel* copies its input, which is the forward, and
     * handing it to the reverse pass made it copy the node's **value** into the gradient. That
     * looked plausible -- a gradient of the right shape with the right magnitude -- and the Python
     * consumer found it on its first run (gaps G-184).
     *
     * `copy` 的偏导是 1、反向就是 `dy` 本身，所以由训练单元自己算而不是查表：copy **内核**拷的是它的
     * 输入（那是前向），把它交给反向趟会让它把节点的**值**拷进梯度。那看起来很像——形状与量级都对的
     * 梯度——而 Python 消费者第一次跑就抓到了它（gaps G-184）。 */
    {"copy", nullptr, false, 1U},
    {"sum", nullptr, false, 1U},
    {"mul", "mul_grad", false, 2U},
    {"add", nullptr, false, 2U},
    {"shift", nullptr, false, 2U},
    {"scale", nullptr, false, 2U},
    {"fc", nullptr, false, 2U},
};

/**
 * @brief [en] Compare two names without falling over a null.
 * @brief [zh] 比较两个名字，遇到空指针也不倒。
 * @return [en] True when both are non-null and equal.
 * @return [zh] 两者非空且相等时为真。
 * @since 0.1.0
 */
inline bool same_name(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    while (*a != '\0' && *a == *b) {
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

/**
 * @brief [en] The row for an operator name, or null when the name is not in the
 * table.
 * @brief [zh] 按算子名取行；名字不在表里时为空。
 * @since 0.1.0
 */
inline const op_row* find_op(const char* op) {
    for (const op_row& row : kOps) {
        if (same_name(row.op, op)) {
            return &row;
        }
    }
    return nullptr;
}

/**
 * @brief [en] A slot buffer read as floats.
 * @brief [zh] 把槽缓冲读成 float。
 * @since 0.1.0
 */
inline float* as_floats(void* p) { return static_cast<float*>(p); }

/**
 * @brief [en] A slot buffer read as read-only floats.
 * @brief [zh] 把槽缓冲读成只读 float。
 * @since 0.1.0
 */
inline const float* as_cfloats(const void* p) { return static_cast<const float*>(p); }

} // namespace infr_detail

#endif /* INFR_RUNTIME_GRAPH_INTERNAL_HPP */
