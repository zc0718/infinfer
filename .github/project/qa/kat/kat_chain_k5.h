// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `k5_composed` chain: five composed operators, each driven by its own generated blob.
 * @brief [zh] `k5_composed` 链：五个组合算子，各自由自己那份生成的 blob 驱动。
 * @note [en] Self-comparing, like `k3`: the chain owns the expectations, does every comparison on
 *            the target, and answers through the driver's verdict codes. The expectations are the
 *            generator's Python — the same five directories the host test reads — so a target that
 *            agrees with this chain agrees with the definition, not merely with a host run of the
 *            same C code.
 * @note [zh] 与 `k3` 一样自比对：期望归链自己持有，全部比对在目标上完成，判定经驱动器的
 *            通用码给出。期望来自生成器的 Python——与宿主测试读的是同五个目录——所以与本链
 *            一致的目标是与**定义**一致，而不只是与同一份 C 代码的宿主运行一致。
 * @since 0.1.0
 */

#include <stdint.h>

/* The workspace type and status codes are public API, so the chain does not reach into the
 * runtime's internal headers -- that is what `k4` does too, and it is why a chain can be built
 * against an installed package as well as against this checkout.
 *
 * 工作区类型与状态码都是公开 API，所以链不伸进运行时的内部头文件——`k4` 也是这么做的，这也
 * 是链既能对着安装好的包、也能对着本检出构建的原因。 */
#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/workspace.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Counters the driver's self-comparing path reads.
 * @brief [zh] 驱动器自比对路径读取的计数。
 * @note [en] Same shape as `kat_k3_result`, so one driver branch serves both chains; `mismatched`
 *            carries the **operator index**, which on a target without a console is the one piece
 *            of information that would otherwise cost a rebuild to learn.
 * @note [zh] 与 `kat_k3_result` 同形，于是一个驱动分支服务两条链；`mismatched` 携带**算子
 *            下标**——目标上没有控制台时，那是唯一本来要重编一次才能知道的信息。
 * @since 0.1.0
 */
typedef struct kat_k5_result {
    unsigned compared;      /* Fixtures fully compared. 完整比对过的夹具数。 */
    unsigned missing;       /* Fixtures the registry could not serve. 注册表无法服务的夹具数。 */
    unsigned mismatched;    /* Index of the first disagreeing fixture, or ~0u. 首个不一致夹具下标。 */
    unsigned long elements; /* Output elements actually compared. 真正比较过的输出元素数。 */
} kat_k5_result;

/**
 * @brief [en] Run every fixture in the generated table.
 * @brief [zh] 跑生成表里的每一份夹具。
 * @param out [en] Receives the counters; must not be NULL.
 * @param out [zh] 接收计数；不得为 NULL。
 * @return `INFR_OK` when every fixture agreed, or when a disagreement was recorded in `out` (a
 *         disagreement is a verdict, not an error, exactly as in `k3`). A non-OK status means the
 *         blob or an operator **refused**, which the driver reports with its own exit code so the
 *         two classes never get confused in a log.
 * @return [zh] 全部一致、或"不一致已记进 `out`"时返回 `INFR_OK`（不一致是判定不是错误，与
 *         `k3` 一致）。返回非 OK 表示 blob 或算子**拒绝执行**，驱动器会给它单独的退出码，
 *         免得两类事在日志里混淆。
 * @since 0.1.0
 */
infr_status kat_k5_run(kat_k5_result *out);

#ifdef __cplusplus
}
#endif
