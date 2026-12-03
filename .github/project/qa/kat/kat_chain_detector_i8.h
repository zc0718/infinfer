// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `detector_i8` chain: the **same graph**, quantised, through the same C executor on the
 *            target, held to ONNX Runtime's answer with the tolerance the int8 step allows.
 * @brief [zh] `detector_i8` 链：**同一张图**、量化之后，经同一个 C 执行器在目标端跑一遍，对着
 *            ONNX Runtime 的答案、按 int8 步长允许的容差校验。
 * @note [en] Why the expectation comes from ONNX Runtime and not from our own int8 output: an
 *            artefact compared against itself proves that two implementations agree, not that either
 *            is right. The host test already holds the *fp32* blob to `boxes.f32`/`scores.f32`, which
 *            are ONNX Runtime's answer to 1.91e-06; this chain holds the *int8* blob to the same
 *            numbers with a two-step tolerance, which is the quantisation the host measured (0.142 of
 *            17.06 at one step = 0.134).
 * @note [zh] 为什么期望值来自 ONNX Runtime 而不是我们自己的 int8 输出：拿产物和自己比，只能证明两份
 *            实现一致，不能证明任一份是对的。宿主用例已经把 *fp32* blob 对齐到 `boxes.f32`/`scores.f32`
 *            ——那是 ONNX Runtime 的答案、差 1.91e-06；这条链把 *int8* blob 对齐到同一批数字，容差取
 *            **两步**，那正是宿主量到的量化误差（17.06 量程上 0.142，一步 = 0.134）。
 * @note [en] One output, not two: v3's node record carries one input, so a declaration naming both
 *            answers cannot be written (G-359) and the executor answers with the last node's slot --
 *            `permute`, the DFL stack. The class map is not addressable in this format, and the chain
 *            says so rather than pretending to check it.
 * @note [zh] 一个输出而不是两个：v3 的节点记录只放得下一个输入，所以点名两个答案的声明写不出来
 *            （G-359），执行器答的是最后一个节点的槽——`permute`，DFL 堆叠。分类图在这个格式里不可
 *            寻址，链把这件事说出来，而不是假装校验过它。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/** @brief [en] The graph's input, already quantised: 3,072 int8. @brief [zh] 图的输入，已量化：3,072 个 int8。 */
#define KAT_DETECTOR_I8_INPUT_BYTES 3072U

/** @brief [en] `permute`, one byte per DFL value: 1,024. @brief [zh] `permute`，每个 DFL 值一字节：1,024。 */
#define KAT_DETECTOR_I8_BOX_BYTES 1024U

/** @brief [en] The arena the blob's slot table asks for, in bytes: 60 KiB. @brief [zh] blob 槽表要求的 arena，按字节计：60 KiB。 */
#define KAT_DETECTOR_I8_ARENA_BYTES 61440U

/** @brief [en] Scratch for the widest operator; the host run needed 8 KiB. @brief [zh] 给最宽算子的临时空间；宿主用了 8 KiB。 */
#define KAT_DETECTOR_I8_WORKSPACE_BYTES 8192U

/**
 * @brief [en] The tolerance, in int8 steps. Two, because the host measured 0.142 on a range of 17.06
 *            where one step is 0.134 -- a chain that demanded one step would be asking the graph to
 *            beat the arithmetic it is built on.
 * @brief [zh] 容差，按 int8 步长计。取**两步**：宿主在 17.06 的量程上量到 0.142，而一步是 0.134
 *            ——要求一步等于要求这张图跑赢它自己的算术。
 * @since 0.1.0
 */
#define KAT_DETECTOR_I8_TOLERANCE_STEPS 2.0F

/**
 * @brief [en] What the chain reports: the dequantised answer plus the driver's counters.
 * @brief [zh] 链报告的东西：反量化后的答案，加上驱动要的计数。
 */
typedef struct kat_detector_i8_result {
    /** @brief [en] `permute` dequantised, blob layout. @brief [zh] 反量化后的 `permute`，blob 布局。 */
    float boxes[KAT_DETECTOR_I8_BOX_BYTES];
    /** @brief [en] Numbers compared; the driver refuses zero. @brief [zh] 比较过的数字个数；驱动拒绝零。 */
    unsigned compared;
    /** @brief [en] Numbers produced. @brief [zh] 产出的数字个数。 */
    unsigned elements;
    /** @brief [en] First index outside the tolerance, or `~0u`. @brief [zh] 第一个超容差的下标，或 `~0u`。 */
    unsigned mismatched;
    /** @brief [en] Always zero: this chain has no matrix question. @brief [zh] 恒为零：本链没有矩阵问题。 */
    unsigned missing;
} kat_detector_i8_result;

/**
 * @brief [en] Run the quantised graph once; `KAT_BLOB_OK` when it ran, counters carry the verdict.
 * @brief [zh] 跑一遍量化图；跑完就是 `KAT_BLOB_OK`，判定在计数里。
 * @since 0.1.0
 */
int kat_detector_i8_run(kat_detector_i8_result *result);

/** @brief [en] `sizeof(kat_detector_i8_result)`. @brief [zh] `sizeof(kat_detector_i8_result)`。 @since 0.1.0 */
unsigned kat_detector_i8_expect_len(void);

/** @brief [en] Copy the result out as bytes, for the host emitter. @brief [zh] 把结果按字节拷出去，供宿主发射器使用。 @since 0.1.0 */
void kat_detector_i8_expect(const kat_detector_i8_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
