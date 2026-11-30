// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*
 * k7_adapt: one SGD step, and then forty, of a three-layer MLP -- on the target.
 *
 * This is the chain that turns "the library can train" into "the device can adapt": everything it
 * runs is the same C ABI the host test `graph_adapt_kat.cpp` runs, against the same committed
 * fixture (`resources/kat/k7_adapt`), and the expectation is the fixture's independent float32
 * reference -- not a host run of this library. Alongside the numerics it asserts the two memory
 * legs, which is where the RAM budget in `claim-basis.json` comes from.
 *
 * k7_adapt：三层 MLP 的一步 SGD，然后四十步——在目标上。
 *
 * 这条链把"库能训练"变成"设备能自适应"：它跑的全是与宿主测试 `graph_adapt_kat.cpp` 相同的 C
 * ABI，对着同一份已入库的夹具（`resources/kat/k7_adapt`），而期望值来自夹具那份**独立**的
 * float32 参考——不是本库的一次宿主运行。除数值外它还断言两条内存腿，`claim-basis.json` 里的
 * RAM 预算就出自这里。
 */

/** The self-comparing verdict shape the driver's `KAT_SELFCOMPARING` arm reads.
 *
 *  驱动 `KAT_SELFCOMPARING` 分支读取的自比对判定形状。 */
typedef struct kat_k7_result {
    uint32_t missing;     /* matrix/registry contradictions; always 0 here. 矩阵/注册表矛盾，恒 0。 */
    uint32_t mismatched;  /* ~0u when every comparison agreed. 全部一致时为 ~0u。 */
    uint32_t compared;    /* 1: this chain compares; 0 would be a bug. 本链恒为 1，0 即缺陷。 */
    uint32_t elements;    /* floats compared. 比较过的 float 个数。 */
    uint32_t length_index;
    float loss_start;     /* the loss before the first step. 第一步之前的损失。 */
    float loss_final;     /* after the last step. 最后一步之后的损失。 */
    uint32_t persist_bytes; /* the persist leg the run used. 本次运行用掉的持久腿。 */
    uint32_t retain_bytes;  /* and the retain leg. 以及保留腿。 */
} kat_k7_result;

/** Run the chain. Returns INFR_OK when every call succeeded; the verdict is in `result`.
 *
 *  运行整条链。每次调用都成功时返回 INFR_OK；判定在 `result` 里。 */
int kat_k7_run(kat_k7_result *result);
