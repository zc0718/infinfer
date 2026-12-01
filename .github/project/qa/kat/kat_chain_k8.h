/*!
 * @ingroup group_qa
 * @file
 * @brief [en] `k8_speech`: a real pretrained int8 network (`micro_speech`) on the target.
 * @brief [zh] `k8_speech`：一个真实的预训练 int8 网络（`micro_speech`）在目标上跑。
 * @note [en] The expectation is not produced by this library: it is the output of the separate
 *            definition implementation written inside
 *            `qa/prep/emit_micro_speech_case.py`, which reads the weights straight out of
 *            `micro_speech_quantized.tflite` and shares no code with the operators below. The
 *            chain therefore owns its verdict, like `k3`/`k5`/`k6`/`k7`, and the driver bakes
 *            nothing.
 * @note [zh] 期望值不是本库产出的：它是 `qa/prep/emit_micro_speech_case.py` 里另写的那份定义
 *            实现的输出，那份实现直接从 `micro_speech_quantized.tflite` 读权重，与下面的算子不
 *            共享任何代码。因此本链像 `k3`/`k5`/`k6`/`k7` 一样自己持有判定，驱动不烘焙任何东西。
 * @since 0.1.0
 */

#ifndef KAT_CHAIN_K8_H
#define KAT_CHAIN_K8_H

#include <stdint.h>

/** The self-comparing verdict shape the driver's `KAT_SELFCOMPARING` arm reads.
 *
 *  驱动 `KAT_SELFCOMPARING` 分支读取的自比对判定形状。 */
typedef struct kat_k8_result {
    uint32_t missing;    /* matrix/registry contradictions; always 0 here. 矩阵/注册表矛盾，恒 0。 */
    uint32_t mismatched; /* ~0u when every logit agreed. 全部 logits 一致时为 ~0u。 */
    uint32_t compared;   /* 1: this chain compares; 0 would be a bug. 本链恒为 1，0 即缺陷。 */
    uint32_t elements;   /* logits compared. 比较过的 logit 个数。 */
    uint32_t length_index;
    uint32_t workspace_bytes; /* the scratch the run asked for. 本次运行索取的临时空间。 */
    int32_t logits[4];        /* what the target computed, for the log. 目标端算出的值，供日志用。 */
} kat_k8_result;

/** Run the chain. Returns INFR_OK when every call succeeded; the verdict is in `result`.
 *
 *  运行整条链。每次调用都成功时返回 INFR_OK；判定在 `result` 里。 */
int kat_k8_run(kat_k8_result *result);

#endif /* KAT_CHAIN_K8_H */
