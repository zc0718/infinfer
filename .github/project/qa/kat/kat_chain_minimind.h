// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `minimind` chain: a whole decoder -- embedding, two transformer blocks, RMSNorm, RoPE,
 *            attention and the head projection -- decoded out of one blob, on the target.
 * @brief [zh] `minimind` 链：一整个解码器——嵌入、两个 transformer 块、RMSNorm、RoPE、注意力与
 *            输出投影——从一张 blob 里解出来，在目标端跑通。
 * @note [en] What the target adds that the host cannot. The host test runs the same blob through the
 *            C++ reader; this runs it through the **C executor**, which is a second implementation of
 *            the same format, and it runs it on a machine with no libm it did not bring, no 64-bit
 *            `double` fast path and 32 KiB of SRAM window. Three things can only fail here: the arena
 *            plan (the C side derives it independently and the driver asserts the two agree), the
 *            per-op switch gating (`KAT_BLOB_WITH_MINIMIND`), and the int32 index channel on a target
 *            whose `int` is 32 bits and whose `float` alignment is not the host's.
 * @note [zh] 目标端能加什么、宿主加不了什么。宿主用例让同一张 blob 走 C++ 读取器；这里让它走 **C
 *            执行器**——同一套格式的第二份实现——而且跑在一台没有自带 libm、没有 64 位 `double`
 *            快路径、只有 32 KiB SRAM 窗口的机器上。有三件事只可能在这里失败：arena 计划（C 侧独立
 *            算一遍，驱动断言两边一致）、逐算子开关门控（`KAT_BLOB_WITH_MINIMIND`）、以及 int32 下标
 *            通道——目标端的 `int` 是 32 位、`float` 的对齐也不是宿主那样。
 * @note [en] The comparison is `1e-5`, not the host's `1e-6`, and the reason is written down rather
 *            than assumed: `silu` and `attention` both call `expf`, newlib and glibc round it
 *            differently in the last place, and a difference in one lane of a 384-way comparison does
 *            not mean the graph is wrong. What the target *can* claim exactly is that it ran the same
 *            47 nodes in the same order and produced 384 numbers that all agree within the written
 *            rule.
 * @note [zh] 比较用 `1e-5` 而不是宿主的 `1e-6`，理由写在这里而不是靠默认：`silu` 与 `attention` 都调
 *            `expf`，newlib 与 glibc 在最后一位上舍入不同，而几百个数里有一个不同并不说明图错了。目标
 *            端**能**精确主张的是：它按同样的顺序跑了同样的 47 个节点，产出的 384 个数全部落在书面规则
 *            之内。
 * @since 0.1.0
 */

/* Two profiles, one chain: `tiny` is the six-token two-layer model, `nano` the same model at a size
 * a 32 KB part can hold (the plan's degradation rule -- when a board cannot hold the model, shrink
 * the model, do not add machinery). Only the sizes differ; every statement the chain makes is the
 * same statement.
 *
 * 两个 profile、一条链：`tiny` 是六词两层模型，`nano` 是同一个模型缩到 32 KB 板装得下（计划的降级
 * 规则——板子装不下就缩模型，不加机制）。只有尺寸不同，链说的每一句话都还是同一句话。 */
/* The third profile is not a size: it is the same nano graph with its seven in-block matrices
 * stored as **per-channel int8** and dequantised by a boundary node (P4.10 A2). It runs the prompt
 * pass only -- the decode path would answer the same question twice with the same two blobs.
 *
 * 第三个 profile 不是尺寸：它就是同一张 nano 图，块内 7 个矩阵以 **per-channel int8** 存放、
 * 由边界节点反量化（P4.10 A2）。它只跑整段——解码路径会用同样两份 blob 把同一个问题答两遍。 */
#if defined(MINIMIND_PROFILE_Q8)
#define MINIMIND_PROMPT_OUT 96U
#define MINIMIND_DECODE_OUT 0U
#elif defined(MINIMIND_PROFILE_NANO)
/**
 * @brief [en] Two graphs' leaves, back to back: the prompt pass's `[3, 32]` logits, then the three
 *            decode steps' `[3, 32]` logits.
 * @brief [zh] 两张图的叶子，前后相接：整段的 `[3, 32]` logits，然后三步解码的 `[3, 32]` logits。
 */
#define MINIMIND_PROMPT_OUT 96U
#define MINIMIND_DECODE_OUT 96U
#else
/**
 * @brief [en] Two graphs' leaves, back to back: the prompt pass's `[6, 64]` logits, then the three
 *            decode steps' `[3, 64]` logits.
 * @brief [zh] 两张图的叶子，前后相接：整段的 `[6, 64]` logits，然后三步解码的 `[3, 64]` logits。
 */
#define MINIMIND_PROMPT_OUT 384U
#define MINIMIND_DECODE_OUT 192U
#endif

/**
 * @brief [en] What the chain produces: the decoder's logits from both shapes.
 * @brief [zh] 链产出的东西：两种形状各自的 logits。
 */
typedef struct kat_minimind_result {
    /**
     * @brief [en] Two graphs' leaves, back to back: the prompt pass's logits, then the three decode
     *            steps'. A mismatch index below `MINIMIND_PROMPT_OUT` is the prompt pass, at or
     *            above it the decode steps -- which is what makes one exit code say which of the two
     *            shapes broke.
     * @brief [zh] 两张图的叶子，前后相接：整段的 logits，然后三步解码的。不一致下标小于
     *            `MINIMIND_PROMPT_OUT` 是整段、大于等于它是解码——于是同一个退出码能说清两种形状是
     *            哪一种坏的。
     */
    float out[MINIMIND_PROMPT_OUT + MINIMIND_DECODE_OUT];
    /**
     * @brief [en] Number of numbers compared; the driver refuses a zero here.
     * @brief [zh] 比较过的数字个数；驱动拒绝零。
     */
    unsigned compared;
    /**
     * @brief [en] Number of numbers the graph produced.
     * @brief [zh] 图产出的数字个数。
     */
    unsigned elements;
    /**
     * @brief [en] Index of the first disagreeing number, or `~0u` when every one agreed.
     * @brief [zh] 第一个不一致数字的下标，全部一致时是 `~0u`。
     */
    unsigned mismatched;
    /**
     * @brief [en] Always zero here: this chain has no matrix-versus-registry question to answer.
     * @brief [zh] 这里恒为零：本链没有"矩阵与注册表"之争要回答。
     */
    unsigned missing;
} kat_minimind_result;

/**
 * @brief [en] Run the graph and return the chain's verdict.
 * @brief [zh] 跑图并返回链的判定。
 * @param result [en] Receives the logits; also receives them when the verdict is a mismatch.
 * @param result [zh] 收到 logits；判定为不一致时也照样收到。
 * @return `KAT_BLOB_OK`, or the first thing that went wrong.
 * @since 0.1.0
 */
int kat_minimind_run(kat_minimind_result *result);

/**
 * @brief [en] How many bytes `kat_minimind_expect` writes.
 * @brief [zh] `kat_minimind_expect` 写多少字节。
 * @since 0.1.0
 */
unsigned kat_minimind_expect_len(void);

/**
 * @brief [en] Copy the result into the driver's buffer.
 * @brief [zh] 把结果拷进驱动的缓冲区。
 * @since 0.1.0
 */
void kat_minimind_expect(const kat_minimind_result *result, unsigned char *out);
