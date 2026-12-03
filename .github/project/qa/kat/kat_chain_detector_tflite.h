// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `detector_tflite` chain: the blob the **importer** produced from TFLite's own int8
 *            model, held to what TFLite's interpreter answers on the same input.
 * @brief [zh] `detector_tflite` 链：**导入器**从 TFLite 自己的 int8 模型产出的 blob，对着 TFLite
 *            解释器在同一输入上的答案校验。
 * @note [en] Why this chain exists beside `detector_i8`: they carry **different artifacts**. The
 *            older one holds a blob a measurement script built from the ONNX graph to ONNX Runtime's
 *            float answer; this one holds a blob the front end emitted from the quantised `.tflite`
 *            file to TFLite's int8 answer. M7's second criterion is about the *importer*, and its
 *            third is about a target -- a target run of a different blob would answer neither.
 * @note [zh] 为什么它与 `detector_i8` 并立：两者装的是**不同的产物**。旧的那条把测量脚本从 ONNX
 *            图搭出的 blob 对齐 ONNX Runtime 的浮点答案；这一条把前端从量化 `.tflite` 文件吐出的
 *            blob 对齐 TFLite 的 int8 答案。M7 的第二条判据说的是**导入器**，第三条说的是目标端
 *            ——拿另一份 blob 的目标端去回答哪一条都不算数。
 * @note [en] The comparison is **integer**: `|got - expected| <= 1` step, which is the bound the
 *            host measured (294 of 1,024 box bytes, every one of them exactly one). Comparing bytes
 *            keeps the float curve off the target, where `newlib`'s `expf` would otherwise decide a
 *            verdict that has nothing to do with the graph.
 * @note [zh] 比较是**整数**的：`|got - expected| <= 1` 步，正是宿主量到的界（1,024 个框字节里 294
 *            个，每一个都恰好一步）。按字节比，就把浮点曲线留在宿主——否则 `newlib` 的 `expf` 会
 *            决定一个与这张图无关的判定。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/** @brief [en] The graph's input, already quantised with the model's own step: 3,072 int8. @brief [zh] 图的输入，已按模型自己的步长量化：3,072 个 int8。 */
#define KAT_DETECTOR_TFLITE_INPUT_BYTES 3072U

/** @brief [en] The node the graph ends with, one byte per value: 1,024. @brief [zh] 图的最后一个节点，每个值一字节：1,024。 */
#define KAT_DETECTOR_TFLITE_OUT_BYTES 1024U

/** @brief [en] The arena the blob's slot table asks for, in bytes: 83,948 (no liveness reuse). @brief [zh] blob 槽表要求的 arena，按字节计：83,948（不做存活复用）。 */
#define KAT_DETECTOR_TFLITE_ARENA_BYTES 83948U

/** @brief [en] Scratch for the widest operator; 16 KiB covers the 18x18 padding rows. @brief [zh] 给最宽算子的临时空间；16 KiB 够 18×18 的填充行。 */
#define KAT_DETECTOR_TFLITE_WORKSPACE_BYTES 16384U

/**
 * @brief [en] The tolerance, in int8 steps: one, measured on the host.
 * @brief [zh] 容差，按 int8 步长计：一步，宿主量出来的。
 * @note [en] Not zero, and not a guess: TFLite approximates `sigmoid` in integer arithmetic while
 *            this library evaluates the fp32 curve and requantises, so the last place can differ by
 *            one for a legitimate reason. Not two either -- the host measured no value at two, and a
 *            bound nobody measured is a bound nobody can defend.
 * @note [zh] 不是零，也不是猜的：TFLite 用整数近似算 `sigmoid`、本库算 fp32 曲线再量化，所以最后
 *            一位可以有一个合法的差。也不是二——宿主一个两点差都没量到，而没人量过的界没人守得住。
 * @since 0.1.0
 */
#define KAT_DETECTOR_TFLITE_TOLERANCE_STEPS 1

/**
 * @brief [en] What the chain reports: the produced bytes plus the driver's counters.
 * @brief [zh] 链报告的东西：产出的字节，加上驱动要的计数。
 */
typedef struct kat_detector_tflite_result {
    /** @brief [en] The last node's slot, blob layout, one byte per value. @brief [zh] 最后一个节点的槽，blob 布局，每个值一字节。 */
    signed char boxes[KAT_DETECTOR_TFLITE_OUT_BYTES];
    /** @brief [en] Numbers compared; the driver refuses zero. @brief [zh] 比较过的数字个数；驱动拒绝零。 */
    unsigned compared;
    /** @brief [en] Numbers produced. @brief [zh] 产出的数字个数。 */
    unsigned elements;
    /** @brief [en] First index past the tolerance, or `~0u`. @brief [zh] 第一个超容差的下标，或 `~0u`。 */
    unsigned mismatched;
    /** @brief [en] Always zero: this chain has no matrix question. @brief [zh] 恒为零：本链没有矩阵问题。 */
    unsigned missing;
} kat_detector_tflite_result;

/**
 * @brief [en] Run the imported graph once; `KAT_BLOB_OK` when it ran, counters carry the verdict.
 * @brief [zh] 跑一遍导入的图；跑完就是 `KAT_BLOB_OK`，判定在计数里。
 * @since 0.1.0
 */
int kat_detector_tflite_run(kat_detector_tflite_result *result);

/** @brief [en] `sizeof(kat_detector_tflite_result)`. @brief [zh] `sizeof(kat_detector_tflite_result)`。 @since 0.1.0 */
unsigned kat_detector_tflite_expect_len(void);

/** @brief [en] Copy the result out as bytes, for the host emitter. @brief [zh] 把结果按字节拷出去，供宿主发射器使用。 @since 0.1.0 */
void kat_detector_tflite_expect(const kat_detector_tflite_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
