// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `detector` chain: a whole YOLO-shaped detection graph -- 50 nodes, two outputs --
 *            through the C executor on the target, checked against the numbers the host measured.
 * @brief [zh] `detector` 链：一整张 YOLO 形状的检测图——50 个节点、两个输出——经 C 执行器在目标端跑
 *            一遍，对着宿主量出来的数字校验。
 * @note [en] This is the first chain whose answer is **two tensors chosen by a declaration**. Every
 *            other chain's answer is the last node's output; this graph ends in an `output` node
 *            (op 28) naming `boxes` and `scores`, which is what let a detector be said in this
 *            format at all (G-305). A reader on the target that only knew the old rule would answer
 *            with nothing, so the chain asserts `out_count == 2` before it looks at a single float.
 * @note [zh] 这是第一条"答案由**声明**选出的两个张量"的链。其余每条链的答案都是最后一个节点的输出；
 *            这张图以 `output` 节点（op 28）收尾，点名 `boxes` 与 `scores`——那正是检测器能被这个
 *            格式说出来的原因（G-305）。目标端只会旧规则的读取器会答出空，所以链在看第一个浮点之前
 *            先断言 `out_count == 2`。
 * @note [en] Self-comparing, for the same reason `minimind` and `k8` are: the graph contains a
 *            `softmax` and a `sigmoid`, both of which reach `expf`, and newlib and glibc round it
 *            differently in the last place. The chain holds itself to the written `1e-5` rule and
 *            the exit code carries the verdict.
 * @note [zh] 自比对，理由与 `minimind`、`k8` 相同：图里有 `softmax` 与 `sigmoid`，两者都到 `expf`，
 *            而 newlib 与 glibc 在最后一位上舍入不同。链自己按书面 `1e-5` 规则判定，退出码携带结论。
 * @note [en] The memory row this chain exists to report: **26.6 KiB of blob** (the weights live in
 *            the blob, so this is flash) and a **78 KiB arena** -- 19,968 floats, the high-water mark
 *            of a first-fit plan over 65 slots. That is why it runs on the two unconstrained QEMU
 *            MCUs and not on AN505, whose profile declares 32 KiB of flash.
 * @note [zh] 这条链存在就是为了交出的内存行：**26.6 KiB 的 blob**（权重住在 blob 里，所以这是 flash）
 *            与 **78 KiB 的 arena**——19,968 个 float，65 个槽上首适配规划的高水位。这就是它只在两块
 *            没有声明的 QEMU MCU 上跑、而不跑 AN505（其板型声明 32 KiB flash）的原因。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] The graph's input: one 32x32 RGB image, 3,072 floats.
 * @brief [zh] 图的输入：一张 32×32 的 RGB 图，3,072 个 float。
 * @since 0.1.0
 */
#define KAT_DETECTOR_INPUT_FLOATS 3072U

/**
 * @brief [en] `boxes`: 16x16 grid cells, four corners each, TFLite's `[y1, x1, y2, x2]` order.
 * @brief [zh] `boxes`：16×16 个网格格、每格四个角，TFLite 的 `[y1, x1, y2, x2]` 顺序。
 * @since 0.1.0
 */
#define KAT_DETECTOR_BOX_FLOATS 1024U

/**
 * @brief [en] `scores`: three classes on the same 16x16 grid.
 * @brief [zh] `scores`：同一个 16×16 网格上的三个类。
 * @since 0.1.0
 */
#define KAT_DETECTOR_SCORE_FLOATS 768U

/**
 * @brief [en] The arena the plan asks for, in floats -- measured from the blob's own slot table.
 * @brief [zh] 规划器要的 arena，按 float 计——从 blob 自己的槽表量出来。
 * @since 0.1.0
 */
#define KAT_DETECTOR_ARENA_FLOATS 19968U

/**
 * @brief [en] Scratch for the widest operator in the graph; the host run needed 8 KiB and gave it
 *            all back.
 * @brief [zh] 给图里最宽的算子用的临时空间；宿主那次跑了 8 KiB 并且全部还了回来。
 * @since 0.1.0
 */
#define KAT_DETECTOR_WORKSPACE_BYTES 8192U

/**
 * @brief [en] The rule the comparison uses, in the library's written units.
 * @brief [zh] 比对用的判据，按本库书面的单位。
 * @since 0.1.0
 */
#define KAT_DETECTOR_TOLERANCE 1e-5F

/**
 * @brief [en] The two tensors the graph declares, in declaration order.
 * @brief [zh] 图声明的两个张量，按声明顺序。
 * @since 0.1.0
 */
typedef struct kat_detector_result {
    /**
     * @brief [en] `boxes` exactly as the executor wrote the slot: the blob's layout, not the ONNX
     *            tensor's.
     * @brief [zh] `boxes` 就是执行器写进槽的样子：blob 的布局，不是 ONNX 张量的布局。
     */
    float boxes[KAT_DETECTOR_BOX_FLOATS];
    /**
     * @brief [en] `scores`, the same way.
     * @brief [zh] `scores`，同样处理。
     */
    float scores[KAT_DETECTOR_SCORE_FLOATS];
    /**
     * @brief [en] Number of numbers compared; the driver refuses a zero here, because "nothing was
     *            compared" is not a pass.
     * @brief [zh] 比较过的数字个数；驱动拒绝零，因为"什么都没比"不是通过。
     */
    unsigned compared;
    /**
     * @brief [en] Number of numbers the graph produced -- both tensors together.
     * @brief [zh] 图产出的数字个数——两个张量合起来。
     */
    unsigned elements;
    /**
     * @brief [en] Index of the first number outside the tolerance, or `~0u` when all of them
     *            agreed. The index runs over `boxes` first and then `scores`, so the exit code can
     *            say which of the two declared outputs broke.
     * @brief [zh] 第一个超出容差的数字下标，全部一致时是 `~0u`。下标先走 `boxes` 再走 `scores`，
     *            于是同一个退出码能说清两个声明输出里是哪一个坏了。
     */
    unsigned mismatched;
    /**
     * @brief [en] Always zero here: this chain has no matrix-versus-registry question to answer.
     * @brief [zh] 这里恒为零：本链没有"矩阵与注册表"之争要回答。
     */
    unsigned missing;
} kat_detector_result;

/**
 * @brief [en] Run the graph once and fill both answers plus the verdict counters.
 * @brief [zh] 跑一遍图，填好两个答案与判定计数。
 * @return [en] `KAT_BLOB_OK` when the graph ran -- **including** when the numbers disagree, because
 *         the verdict is the counters and the driver reads them: a chain that returned its own
 *         mismatch code would make the driver's `missing` / `compared` checks unreachable, and those
 *         are the checks that stop an image that compared nothing from looking green.
 * @return [zh] 图跑完就是 `KAT_BLOB_OK`——**包括**数字不一致时，因为判定就是计数、由驱动去读：
 *         链自己返回一个不一致码会让驱动的 `missing`/`compared` 检查永远走不到，而那两条正是拦住
 *         "什么都没比却变绿"的检查。
 * @since 0.1.0
 */
int kat_detector_run(kat_detector_result *result);

/**
 * @brief [en] How many bytes the emitter writes; `sizeof(kat_detector_result)`.
 * @brief [zh] 发射器写多少字节；即 `sizeof(kat_detector_result)`。
 * @since 0.1.0
 */
unsigned kat_detector_expect_len(void);

/**
 * @brief [en] Copy the result out as bytes, for the host emitter.
 * @brief [zh] 把结果按字节拷出去，供宿主发射器使用。
 * @since 0.1.0
 */
void kat_detector_expect(const kat_detector_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
