// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "generated/kat_detector_tflite_blob.h"
#include "generated/kat_detector_tflite_expect.h"
#include "generated/kat_detector_tflite_input.h"
#include "kat_chain_detector_tflite.h"
// Conan::ImportEnd

/*!
 * @ingroup group_kat
 * @file
 * @brief [en] The **imported** quantised detector on the target: one graph, one answer, 1,024 bytes
 *            held to TFLite's own int8 output.
 * @brief [zh] 目标端的**导入**量化检测器：一张图、一个答案、1,024 字节对着 TFLite 自己的 int8
 *            输出校验。
 * @note [en] Where the three arrays come from: the blob is `test_package/resources/kat/detector/
 *            detector_tflite_i8.blob`, which `emit_detector_int8_import_case.py` writes by calling
 *            the importer and nothing else; the input is the same script's `image_i8.bin`; the
 *            expectation is its `expect_boxes_i8.bin`, i.e. what TFLite's interpreter answered. All
 *            three travel as generated objects -- the blob through `.incbin` (15.7 KiB), the two
 *            small ones as arrays.
 * @note [zh] 三个数组的来源：blob 是 `test_package/resources/kat/detector/detector_tflite_i8.blob`
 *            ——`emit_detector_int8_import_case.py` 只调用导入器就写下了它；输入是同一个脚本的
 *            `image_i8.bin`；期望是它的 `expect_boxes_i8.bin`，也就是 TFLite 解释器给出的答案。
 *            三个都以生成对象旅行——blob 走 `.incbin`（15.7 KiB），两个小的走数组。
 * @note [en] Static, not on the stack: 82 KiB of arena in `.bss` means a board that cannot host the
 *            graph is refused by the **linker**, which is a fact at build time rather than a fault
 *            at run time.
 * @note [zh] 放静态区而不放栈上：82 KiB 的 arena 放进 `.bss`，装不下这张图的板子会被**链接器**拒绝
 *            ——那是构建期的事实，而不是运行期的异常。
 * @since 0.1.0
 */

static unsigned char g_arena[KAT_DETECTOR_TFLITE_ARENA_BYTES];
static unsigned char g_workspace[KAT_DETECTOR_TFLITE_WORKSPACE_BYTES];

int kat_detector_tflite_run(kat_detector_tflite_result *result) {
    infr_workspace workspace;
    int8_t out[KAT_DETECTOR_TFLITE_OUT_BYTES];
    const signed char *expected = (const signed char *)kat_detector_tflite_expect_bytes;
    unsigned index;
    int status;

    if (result == NULL) {
        return -1;
    }
    if (infr_workspace_init(&workspace, g_workspace, sizeof(g_workspace)) != INFR_OK) {
        return -1;
    }
    status = kat_blob_run_i8(kat_detector_tflite_blob, KAT_DETECTOR_TFLITE_BLOB_LEN,
                             (const int8_t *)(const void *)kat_detector_tflite_input_bytes,
                             KAT_DETECTOR_TFLITE_INPUT_BYTES, g_arena, sizeof(g_arena), &workspace, out,
                             KAT_DETECTOR_TFLITE_OUT_BYTES);
    if (status != KAT_BLOB_OK) {
        /* Name the node: on a graph this wide, "an operator returned not-OK" is not a location. The
         * offset keeps the code readable (negative, in the hundreds) while the chain is brought up.
         *
         * 点名节点：在这么宽的图上，「某个算子返回了非 OK」不等于位置。调试期用负的百位数携带下标，
         * 于是码本身仍然可读。 */
        return -(((-status) * 100) + kat_i8_last_node);
    }

    result->compared = 0U;
    result->elements = 0U;
    result->mismatched = ~0U;
    result->missing = 0U;
    for (index = 0U; index < KAT_DETECTOR_TFLITE_OUT_BYTES; ++index) {
        /* Bytes against bytes, with the one-step bound the host measured. No dequantisation: the
         * question is whether the target reproduces the model's own int8 answer, and a float
         * conversion would put `newlib`'s rounding between the graph and the verdict.
         *
         * 字节对字节，界是宿主量到的一步。不反量化：问的是目标端能不能复现模型自己的 int8 答案，
         * 而一次浮点转换会把 `newlib` 的舍入塞进图与判定之间。 */
        const int gap = (int)out[index] - (int)expected[index];
        result->boxes[index] = (signed char)out[index];
        result->elements += 1U;
        result->compared += 1U;
        if (result->mismatched == ~0U &&
            (gap > KAT_DETECTOR_TFLITE_TOLERANCE_STEPS || gap < -KAT_DETECTOR_TFLITE_TOLERANCE_STEPS)) {
            result->mismatched = index;
        }
    }
    return KAT_BLOB_OK;
}

unsigned kat_detector_tflite_expect_len(void) { return (unsigned)sizeof(kat_detector_tflite_result); }

void kat_detector_tflite_expect(const kat_detector_tflite_result *result, unsigned char *out) {
    if (result != NULL && out != NULL) {
        memcpy(out, result, sizeof(kat_detector_tflite_result));
    }
}
