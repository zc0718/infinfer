// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "generated/kat_detector_expect.h"
#include "generated/kat_detector_i8_blob.h"
#include "generated/kat_detector_i8_input.h"
#include "kat_chain_detector_i8.h"
// Conan::ImportEnd

/*!
 * @ingroup group_kat
 * @file
 * @brief [en] The quantised detector on the target: one graph, one answer, 1,024 bytes checked.
 * @brief [zh] 目标端的量化检测器：一张图、一个答案、1,024 字节被校验。
 * @note [en] The blob and the input travel as generated arrays (`.incbin` for the blob, 11.5 KiB is
 *            past the point where spelling bytes as text buys anything); the expectation is the
 *            **fp32** chain's, i.e. ONNX Runtime's answer. Nothing here is transcribed by hand.
 * @note [zh] blob 与输入以生成数组旅行（blob 走 `.incbin`，11.5 KiB 已经过了"把字节拼成文本还有任何
 *            好处"那条线）；期望值用的是**fp32** 那条链的，也就是 ONNX Runtime 的答案。这里没有手抄
 *            的字节。
 * @note [en] Static, not on the stack: 60 KiB of arena, and putting it in `.bss` means a board that
 *            cannot host the graph is refused by the **linker**, which is a fact stated at build time
 *            rather than a fault at run time.
 * @note [zh] 放静态区而不放栈上：60 KiB 的 arena 放进 `.bss`，装不下这张图的板子会被**链接器**拒绝
 *            ——那是构建期说出的事实，而不是运行期的一次异常。
 * @since 0.1.0
 */

static unsigned char g_arena[KAT_DETECTOR_I8_ARENA_BYTES];
static unsigned char g_workspace[KAT_DETECTOR_I8_WORKSPACE_BYTES];

int kat_detector_i8_run(kat_detector_i8_result *result) {
    infr_workspace workspace;
    int8_t out[KAT_DETECTOR_I8_BOX_BYTES];
    const float *expected = (const float *)kat_detector_expect_bytes;
    const float tolerance = KAT_DETECTOR_I8_TOLERANCE_STEPS * KAT_DETECTOR_I8_OUT_SCALE;
    unsigned index;
    int status;

    if (result == NULL) {
        return -1;
    }
    if (infr_workspace_init(&workspace, g_workspace, sizeof(g_workspace)) != INFR_OK) {
        return -1;
    }
    status = kat_blob_run_i8(kat_detector_i8_blob, KAT_DETECTOR_I8_BLOB_LEN,
                             (const int8_t *)(const void *)kat_detector_i8_input_bytes,
                             KAT_DETECTOR_I8_INPUT_BYTES, g_arena, sizeof(g_arena), &workspace, out,
                             KAT_DETECTOR_I8_BOX_BYTES);
    if (status != KAT_BLOB_OK) {
        /* Name the node: `KAT_BLOB_ERR_OP` alone says an operator returned not-OK, which on a graph
         * this wide is not a location. The offset keeps the status readable (negative, in the
         * hundreds) while the chain is brought up.
         *
         * 点名节点：光说 `KAT_BLOB_ERR_OP` 在这么宽的图上不等于位置。调试期用负的百位数携带下标。 */
        return -(((-status) * 100) + kat_i8_last_node);
    }

    result->compared = 0U;
    result->elements = 0U;
    result->mismatched = ~0U;
    result->missing = 0U;
    for (index = 0U; index < KAT_DETECTOR_I8_BOX_BYTES; ++index) {
        /* Dequantise with the step the blob records for this slot, and hold the result to the
         * answer ONNX Runtime gave the **fp32** graph. The tolerance is that step times two: a
         * quantised artefact cannot be asked to reproduce the float answer to better than its own
         * resolution.
         *
         * 用 blob 给这个槽记的步长反量化，再对齐 ONNX Runtime 给 **fp32** 图的答案。容差是步长的
         * 两倍：不能要求一个量化产物比它自己的分辨率更准地复现浮点答案。 */
        const float got = ((float)out[index] - (float)KAT_DETECTOR_I8_OUT_ZERO) * KAT_DETECTOR_I8_OUT_SCALE;
        const float gap = got - expected[index];
        result->boxes[index] = got;
        result->elements += 1U;
        result->compared += 1U;
        if (result->mismatched == ~0U && (gap > tolerance || gap < -tolerance)) {
            result->mismatched = index;
        }
    }
    return KAT_BLOB_OK;
}

unsigned kat_detector_i8_expect_len(void) { return (unsigned)sizeof(kat_detector_i8_result); }

void kat_detector_i8_expect(const kat_detector_i8_result *result, unsigned char *out) {
    if (result != NULL && out != NULL) {
        memcpy(out, result, sizeof(kat_detector_i8_result));
    }
}
