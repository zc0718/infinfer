// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `k6_lstm` chain: one ONNX-shaped LSTM step, as a **v4** blob with seven inputs.
 * @brief [zh] `k6_lstm` 链：一次 ONNX 形状的 LSTM 步进，作为一份七输入的 **v4** blob。
 * @note [en] Self-comparing, like `k3` and `k5`, but with two differences that are the point of the
 *            chain. It is the first target run of a **variadic** node (the v4 record), and it is the
 *            first whose expectation was produced by an implementation that is not ours: ONNX
 *            Runtime, via `emit_lstm_fixture.py`. A target that agrees with this chain therefore
 *            agrees with the de facto LSTM, which is a stronger claim than agreeing with the host's
 *            run of the same C code.
 * @note [zh] 与 `k3`、`k5` 一样自比对，但有两处不同，而这两处正是本链的意义。它是**变长**节点
 *            （v4 记录）第一次在目标上跑，也是期望值第一次不由我们产出：ONNX Runtime，经
 *            `emit_lstm_fixture.py`。所以与它一致的目标是与事实上的 LSTM 一致，这比"与同一份 C
 *            代码的宿主运行一致"更强。
 * @since 0.1.0
 */

#include <stdint.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/workspace.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Counters the driver's self-comparing path reads, same shape as `k3`'s.
 * @brief [zh] 驱动器自比对路径读取的计数，与 `k3` 的计数同形。
 * @since 0.1.0
 */
typedef struct kat_k6_result {
    unsigned compared;      /* Fixtures fully compared. 完整比对过的夹具数。 */
    unsigned missing;       /* Fixtures the registry could not serve. 注册表无法服务的夹具数。 */
    unsigned mismatched;    /* Index of the first disagreeing output, or ~0u. 首个不一致的输出下标。 */
    unsigned long elements; /* Output elements actually compared. 真正比较过的输出元素数。 */
} kat_k6_result;

/**
 * @brief [en] Run the step: three caller buffers in, two outputs compared against ONNX Runtime.
 * @brief [zh] 跑这一步：三块调用方缓冲区进，两个输出对着 ONNX Runtime 比。
 * @param out [en] Receives the counters; must not be NULL.
 * @param out [zh] 接收计数；不得为 NULL。
 * @return `INFR_OK` when both outputs agree (or the disagreement was recorded), a non-OK status
 *         when the blob or the operator refused.
 * @return [zh] 两个输出一致（或已把不一致记进计数）时 `INFR_OK`；blob 或算子拒绝时返回非 OK 状态。
 * @since 0.1.0
 */
infr_status kat_k6_run(kat_k6_result *out);

#ifdef __cplusplus
}
#endif
