// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `hello_world_int8` chain: a real quantised model through the C executor, on the
 *            target.
 * @brief [zh] `hello_world_int8` 链：真实量化模型经 C 执行器在目标端跑通。
 * @note [en] The graph is three fully-connected layers with `RELU` after the first two, translated
 *            from TFLite-Micro's sine model. It is the first on-target evidence for three things
 *            the host reader learned this round: an `fc` node in a v3 blob, a node's activation
 *            byte, and the input zero point folding into the bias -- `hello_world_int8` quantises
 *            its activations with `zero_point = -128`, so a target that skipped the fold would be
 *            off by a constant on every output.
 * @note [zh] 图是三层全连接、前两层后接 `RELU`，由 TFLite-Micro 的正弦模型翻译而来。这是三件事
 *            在目标端的第一次证据，而这三件正是宿主读取器这一轮学到的：v3 blob 里的 `fc` 节点、
 *            节点的激活字节、输入零点折进偏置——`hello_world_int8` 的激活零点是 `-128`，跳过折
 *            叠的目标端会在每个输出上差一个常数。
 * @note [en] The expectation is `emit_hello_i8_blob.py`'s integer reference, computed from the
 *            weights the blob carries before any executor ran. Eight samples travel, one byte each,
 *            because the model takes one scalar input; the chain runs the graph once per sample.
 * @note [zh] 期望值是 `emit_hello_i8_blob.py` 里那份整数参考——在任何执行器跑起来之前、从 blob
 *            携带的权重算出的。夹具带八个样本、每样本一字节，因为模型只吃一个标量输入；链对每个
 *            样本跑一遍图。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Buffers the chain fills; the checked tensor is the eight one-byte outputs.
 * @brief [zh] 链填写的缓冲区；被校验的张量是八个一字节的输出。
 * @since 0.1.0
 */
typedef struct kat_helloi8_result {
    /**
     * @brief [en] One int8 prediction per input sample.
     * @brief [zh] 每个输入样本一个 int8 预测值。
     */
    signed char out[8];
} kat_helloi8_result;

/**
 * @brief [en] Run the graph once per sample; the blob executor's status, not a boolean.
 * @brief [zh] 每样本跑一遍图；返回 blob 执行器的状态码而不是布尔值。
 * @since 0.1.0
 */
int kat_helloi8_run(kat_helloi8_result *result);

/**
 * @brief [en] Length in bytes of the checked tensor.
 * @brief [zh] 被校验张量的字节数。
 * @since 0.1.0
 */
unsigned kat_helloi8_expect_len(void);

/**
 * @brief [en] Copy the checked tensor as raw bytes, for a memcmp downstream.
 * @brief [zh] 把被校验张量按裸字节拷出，供下游 memcmp。
 * @since 0.1.0
 */
void kat_helloi8_expect(const kat_helloi8_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
