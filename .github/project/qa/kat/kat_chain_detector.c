// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "generated/kat_detector_blob.h"
#include "generated/kat_detector_expect.h"
#include "generated/kat_detector_input.h"
#include "kat_chain_detector.h"
// Conan::ImportEnd

/*!
 * @brief [en] The detector on the target: one graph, two declared outputs, 1,792 floats checked.
 * @brief [zh] 目标端的检测器：一张图、两个声明输出、1,792 个 float 被校验。
 * @note [en] Three byte arrays from one place -- `test_package/resources/kat/detector`. The blob
 *            travels as a `.incbin` segment (26.6 KiB is past the point where spelling bytes as
 *            text buys anything) and the input and expectation as C arrays. Nothing here is
 *            transcribed by hand, so "it ran on the target" cannot mean a stale copy.
 * @note [zh] 三个字节数组来自**同一处**——`test_package/resources/kat/detector`。blob 以 `.incbin`
 *            段旅行（26.6 KiB 已经过了"把字节拼成文本还有任何好处"那条线），输入与期望值以 C 数组
 *            旅行。这里没有手抄的字节，所以"它在目标端跑过"不可能意味着跑了一份过期的拷贝。
 * @note [en] The expectation is the **same** `boxes.f32` / `scores.f32` the host test holds the blob
 *            to, and those in turn are ONNX Runtime's answer to 1.91e-06. So the target leg is not a
 *            second opinion about the model -- it is the same opinion, computed by the same C
 *            kernels on a Cortex-M instead of on x86.
 * @note [zh] 期望值就是宿主用例用来对齐 blob 的那两份 `boxes.f32` / `scores.f32`，而它们又是 ONNX
 *            Runtime 的答案、差 1.91e-06。于是目标端那一腿不是关于模型的第二个意见——而是同一个意见，
 *            由同一批 C 内核在 Cortex-M 上而不是 x86 上算出来。
 * @since 0.1.0
 */

/* Static and not on the stack: 78 KiB of arena plus 7 KiB of result will not fit a Cortex-M stack,
 * and the point of putting it in `.bss` is that the linker refuses the image when a board cannot
 * host it -- which is a fact about the board, stated at build time rather than as a fault at run
 * time.
 *
 * 放静态区而不放栈上：78 KiB 的 arena 加 7 KiB 的结果放不进 Cortex-M 的栈；放进 `.bss` 的要点是
 * 板子装不下时**链接器**会拒绝这张镜像——那是关于板子的事实，在构建期说出来，而不是运行期一次异常。 */
static float g_arena[KAT_DETECTOR_ARENA_FLOATS];
static unsigned char g_workspace[KAT_DETECTOR_WORKSPACE_BYTES] __attribute__((aligned(8)));
static kat_detector_result g_result;

/* One comparison over both tensors, `boxes` first and then `scores`, so a mismatch index says which
 * of the two declared outputs broke. NaN fails too: `!(diff <= tolerance)` and not
 * `diff > tolerance`, because the second spelling accepts a NaN as "close enough" and a NaN is
 * exactly what a mis-sized shape produces.
 *
 * 一次比完两个张量，先 `boxes` 后 `scores`，于是不一致下标能说清两个声明输出里哪一个坏了。NaN 也会
 * 失败：写 `!(diff <= tolerance)` 而不是 `diff > tolerance`，因为后一种写法会把 NaN 当成"够近"，而
 * NaN 正是形状算错时产生的东西。 */
static unsigned first_mismatch(const float *want, const kat_detector_result *got) {
    unsigned index;

    for (index = 0U; index < KAT_DETECTOR_BOX_FLOATS + KAT_DETECTOR_SCORE_FLOATS; ++index) {
        const float produced = index < KAT_DETECTOR_BOX_FLOATS
                                   ? got->boxes[index]
                                   : got->scores[index - KAT_DETECTOR_BOX_FLOATS];
        float diff = want[index] - produced;

        if (diff < 0.0F) {
            diff = -diff;
        }
        if (!(diff <= KAT_DETECTOR_TOLERANCE)) {
            return index;
        }
    }
    return ~0u;
}

int kat_detector_run(kat_detector_result *result) {
    const float *inputs[1];
    uint32_t input_lens[1];
    const float *expected;
    infr_workspace workspace;
    kat_blob_view view;
    int blob_status;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    memset(g_arena, 0, sizeof g_arena);
    memset(&g_result, 0, sizeof g_result);
    if (infr_workspace_init(&workspace, g_workspace, sizeof g_workspace) != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* The caller's one buffer, in the layout the blob declares (NHWC). `inputs` is an array of
     * pointers for the same reason the multi-input chains needed it: the executor asks for them in
     * the order the slot table gives, and a graph with one input should not have a different code
     * path from a graph with three.
     *
     * 调用方的唯一一个缓冲区，按 blob 声明的布局（NHWC）。`inputs` 是指针数组，理由与那些多输入链
     * 相同：执行器按槽表给出的顺序索取，而"一个输入"的图不该与"三个输入"的图走不同的代码路径。 */
    /* The generated arrays are `unsigned char` aligned to 8 (see `run_kat.py`), so reading them as
     * floats is what the alignment is for; the cast states it rather than leaving an implicit
     * conversion to be a warning someone silences later.
     *
     * 生成的数组是 `unsigned char`、按 8 字节对齐（见 `run_kat.py`），所以按 float 读正是那次对齐
     * 的用途；这个强制转换把那件事写出来，而不是留一个隐式转换等以后有人把警告关掉。 */
    inputs[0] = (const float *)kat_detector_input_bytes;
    /* In **floats**, because that is what the executor compares this against (`slot_floats`): the
     * generated header's `_LEN` is a byte count and would be four times too large.
     *
     * 单位是 **float**，因为执行器正是拿它与 `slot_floats` 相比：生成头里的 `_LEN` 是字节数，会大
     * 四倍。 */
    input_lens[0] = KAT_DETECTOR_INPUT_FLOATS;
    blob_status = kat_blob_run_multi(kat_detector_blob, KAT_DETECTOR_BLOB_LEN, inputs, 1U,
                                     input_lens, g_arena, KAT_DETECTOR_ARENA_FLOATS, &workspace,
                                     &view);
    if (blob_status != KAT_BLOB_OK) {
        return blob_status;
    }
    if (infr_workspace_used(&workspace) != 0U) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* **Two** outputs, and their extents and order are the declaration's, not the last node's: the
     * reader was changed to honour an `output` node (G-305), and a reader that silently kept the
     * old rule would report zero here -- which is why the count is the first thing checked.
     *
     * **两个**输出，且它们的尺寸与顺序来自声明而不是最后一个节点：读取器已改为认 `output` 节点
     * （G-305），而悄悄沿用旧规则的读取器在这里会报 0——这也是先查计数的原因。 */
    if (view.out_count != 2U || view.out_lens[0] != KAT_DETECTOR_BOX_FLOATS ||
        view.out_lens[1] != KAT_DETECTOR_SCORE_FLOATS) {
        return KAT_BLOB_ERR_SHAPE;
    }
    memcpy(g_result.boxes, view.outs[0], KAT_DETECTOR_BOX_FLOATS * sizeof(float));
    memcpy(g_result.scores, view.outs[1], KAT_DETECTOR_SCORE_FLOATS * sizeof(float));

    expected = (const float *)kat_detector_expect_bytes;
    g_result.compared = KAT_DETECTOR_BOX_FLOATS + KAT_DETECTOR_SCORE_FLOATS;
    g_result.elements = g_result.compared;
    g_result.mismatched = first_mismatch(expected, &g_result);
    g_result.missing = 0U;
    memcpy(result, &g_result, sizeof g_result);
    return KAT_BLOB_OK;
}

unsigned kat_detector_expect_len(void) { return (unsigned)sizeof(kat_detector_result); }

void kat_detector_expect(const kat_detector_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result, sizeof(kat_detector_result));
}
