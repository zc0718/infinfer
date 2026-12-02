// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `trained_lstm` chain: a real fused-LSTM model through the C executor, on the target.
 * @brief [zh] `trained_lstm` 链：真实 fused-LSTM 模型经 C 执行器在目标端跑通。
 * @note [en] Four operators -- `input`, the fused LSTM over twenty eight steps of twenty hidden
 *            units, a fully connected layer that consumes the whole sequence through a `[10, 560]`
 *            matrix, and a softmax. It is the first on-target evidence that the **translated** arm
 *            works: version five's sixteen references, the fifteen-operand bind with the carried
 *            states in the last two positions, and the zero states a model leaves uninitialised.
 * @note [zh] 四个算子——`input`、28 步 × 20 隐藏单元的 fused LSTM、用 `[10, 560]` 矩阵吃掉整段序列
 *            的全连接层、一个 softmax。这是**译出来的**那个分支在目标端的第一份证据：v5 的十六个
 *            引用、十五个操作数的绑定（携带状态在最后两位）、以及模型没给初值的那两个零状态。
 * @note [en] The expectation is `emit_lstm_real_blob.py`'s interpreter reading the blob's own
 *            slots, i.e. a separate implementation of the written rule. It is compared with a
 *            tolerance rather than byte for byte, and the reason is stated rather than glossed:
 *            that reference is Python double arithmetic, so equality to the last bit is not a claim
 *            either implementation makes. The host test uses the same `1e-5`, and every target has
 *            to agree with it -- which is what makes the QEMU and Renode lines comparable.
 * @note [zh] 期望值来自 `emit_lstm_real_blob.py` 里读 blob 自己槽的解释器，即那条书面规则的另一个
 *            实现。比较用容差而不是逐字节，理由写出来而不是含糊过去：那份参考是 Python 的双精度
 *            算术，所以"最后一位相等"不是任何一方的主张。宿主测试用的是同一个 `1e-5`，每个目标都
 *            要对上它——QEMU 与 Renode 两条线之所以可比，正在于此。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Buffers the chain fills; the checked tensor is the ten class scores.
 * @brief [zh] 链填写的缓冲区；被校验的张量是十个类别分数。
 * @since 0.1.0
 */
typedef struct kat_lstmreal_result {
    /**
     * @brief [en] One score per class, after the softmax.
     * @brief [zh] softmax 之后每个类别一个分数。
     */
    float out[10];
    /**
     * @brief [en] Number of scores compared; the driver refuses a zero here, because "nothing
     *            compared" would otherwise read as a pass.
     * @brief [zh] 比较过的分数个数；驱动拒绝零，否则"什么都没比"会被读成通过。
     */
    unsigned compared;
    /**
     * @brief [en] Number of scores the graph produced.
     * @brief [zh] 图产出的分数个数。
     */
    unsigned elements;
    /**
     * @brief [en] Index of the first disagreeing score, or `~0u` when every one agreed.
     * @brief [zh] 第一个不一致分数的下标，全部一致时是 `~0u`。
     */
    unsigned mismatched;
    /**
     * @brief [en] Always zero here: this chain has no matrix-versus-registry question to answer.
     * @brief [zh] 这里恒为零：本链没有"矩阵与注册表"之争要回答。
     */
    unsigned missing;
} kat_lstmreal_result;

/**
 * @brief [en] Run the graph once over the whole sequence; the blob executor's status, not a boolean.
 * @brief [zh] 对整段序列跑一遍图；返回 blob 执行器的状态码而不是布尔值。
 * @since 0.1.0
 */
int kat_lstmreal_run(kat_lstmreal_result *result);

/**
 * @brief [en] Length in bytes of the checked tensor.
 * @brief [zh] 被校验张量的字节数。
 * @since 0.1.0
 */
unsigned kat_lstmreal_expect_len(void);

/**
 * @brief [en] Copy the checked tensor as raw bytes, for a comparison downstream.
 * @brief [zh] 把被校验张量按裸字节拷出，供下游比较。
 * @since 0.1.0
 */
void kat_lstmreal_expect(const kat_lstmreal_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
