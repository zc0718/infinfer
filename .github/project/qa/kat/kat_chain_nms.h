// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `nms` chain: non-maximum suppression through the C executor, on the target, with an
 *            integer answer.
 * @brief [zh] `nms` 链：非极大值抑制经 C 执行器在目标端跑一遍，答案是整数。
 * @note [en] This is the only chain whose checked tensor is **int32**, and that is the point: every
 *            other chain compares floats and therefore has to say how close is close enough. Here
 *            there is nothing to say -- `[0, 2, 0]` with a count of `2` is either equal or wrong.
 * @note [zh] 这是唯一一条被校验张量是 **int32** 的链，而这正是重点：其余每条链都比较大浮点、因此都得
 *            说明"多近算近"。这里没有需要说明的——`[0, 2, 0]` 配一个计数 `2`，要么相等、要么就是错。
 * @note [en] Those bytes are **TFLite's answer**, not ours: `emit_nms_tflite_oracle.py` runs
 *            TFLite's own `NON_MAX_SUPPRESSION_V4` on the same boxes and the committed
 *            `tflite_expect.bin` is what it returned (G-298). That is also where the tail value came
 *            from -- our first version padded with `-1`, TFLite pads with `0`, and the oracle found
 *            it.
 * @note [zh] 那几个字节是 **TFLite 的答案**，不是我们的：`emit_nms_tflite_oracle.py` 在同一批框上跑
 *            TFLite 自己的 `NON_MAX_SUPPRESSION_V4`，入库的 `tflite_expect.bin` 就是它返回的东西
 *            （G-298）。尾巴那个值也来自那里——我们的第一版填 `-1`、TFLite 填 `0`，是 oracle 发现的。
 * @note [en] The two int32 slots also make this the first chain where one node writes **two** slots,
 *            which is what exposed an aliasing defect in both executors' arena planners: the second
 *            output was reusing the first one's block, and the symptom was `selected[0]` reading the
 *            count.
 * @note [zh] 两个 int32 槽也让这条链成为第一条"一个节点写**两个**槽"的链，而这正是暴露两份执行器
 *            arena 规划器别名缺陷的原因：第二个输出复用了第一个的块，症状是 `selected[0]` 读到了计数。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Buffers the chain fills: the selected indices and how many there are.
 * @brief [zh] 链填写的缓冲区：选中的下标，以及它们有几个。
 * @since 0.1.0
 */
typedef struct kat_nms_result {
    /**
     * @brief [en] `max_output_size` indices, unused entries `0` (TFLite's padding).
     * @brief [zh] `max_output_size` 个下标，未用的填 `0`（TFLite 的填充值）。
     */
    int32_t selected[3];
    /**
     * @brief [en] How many of the three slots are real.
     * @brief [zh] 三个槽里有几个是真的。
     */
    int32_t count;
} kat_nms_result;

/**
 * @brief [en] Run the graph once; the blob executor's status, not a boolean.
 * @brief [zh] 跑一遍图；返回 blob 执行器的状态码而不是布尔值。
 * @since 0.1.0
 */
int kat_nms_run(kat_nms_result *result);

/**
 * @brief [en] Length in bytes of the checked tensors.
 * @brief [zh] 被校验张量的字节数。
 * @since 0.1.0
 */
unsigned kat_nms_expect_len(void);

/**
 * @brief [en] Copy the checked tensors as raw bytes, for a memcmp downstream.
 * @brief [zh] 把被校验张量按裸字节拷出，供下游 memcmp。
 * @since 0.1.0
 */
void kat_nms_expect(const kat_nms_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
