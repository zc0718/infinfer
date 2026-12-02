// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "generated/kat_transconv_blob.h"
#include "generated/kat_transconv_expect.h"
#include "generated/kat_transconv_input.h"
#include "kat_chain_transconv.h"
// Conan::ImportEnd

/*!
 * @brief [en] A transpose convolution on the target: one operator, grown map, exact arithmetic.
 * @brief [zh] 目标端的转置卷积：一个算子、放大的图、精确的算术。
 * @note [en] Three byte arrays arrive from one place -- the fixture under
 *            `test_package/resources/kat/transconv`, which the generator wrote and labelled with a
 *            reference computed from the input's side. Nothing here is transcribed by hand.
 * @note [zh] 三个字节数组来自**同一处**——`test_package/resources/kat/transconv` 夹具，由生成器写出、
 *            并用从输入侧算的参考标注。这里没有一个字节是手抄的。
 * @since 0.1.0
 */

/* Two runtime slots: the 3x4x2 input (24 floats) and the 5x7x3 output (105). Summed rather than
 * reused, because the executor refuses rather than overrunning when the arena is short.
 *
 * 两个运行期槽：3×4×2 的输入（24 个浮点）与 5×7×3 的输出（105 个）。相加而不是复用，因为 arena
 * 不够时执行器是拒绝而不是越界。 */
#define TRANSCONV_ARENA_FLOATS 160U
/* One accumulator per output channel plus one gathered input row: 3 + 2.
 *
 * 每个输出通道一个累加器，加一行 gather 到的输入：3 + 2。 */
#define TRANSCONV_WORKSPACE_BYTES 64U

int kat_transconv_run(kat_transconv_result *result) {
    static float arena[TRANSCONV_ARENA_FLOATS];
    static uint8_t workspace_bytes[TRANSCONV_WORKSPACE_BYTES];
    infr_workspace workspace;
    infr_status status;
    kat_blob_view view;
    const float *input = (const float *)(const void *)kat_transconv_input_bytes;
    uint32_t input_len = (uint32_t)(KAT_TRANSCONV_INPUT_BYTES_LEN / sizeof(float));
    int blob_status;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
    if (status != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    blob_status = kat_blob_run_multi(kat_transconv_blob, KAT_TRANSCONV_BLOB_LEN, &input, 1U, &input_len, arena,
                                    TRANSCONV_ARENA_FLOATS, &workspace, &view);
    if (blob_status != KAT_BLOB_OK) {
        return blob_status;
    }
    if (infr_workspace_used(&workspace) != 0U) {
        return KAT_BLOB_ERR_ARENA;
    }
    if (view.out_count == 0U || view.out_lens[0] != (uint32_t)sizeof result->out / sizeof(float)) {
        return KAT_BLOB_ERR_SHAPE;
    }
    memcpy(result->out, view.outs[0], sizeof result->out);
    /* Equality, not a tolerance: every weight is a small integer, so both implementations are exact
     * and a difference is a defect rather than a rounding choice.
     *
     * 相等而不是容差：每个权重都是小整数，所以两个实现都是精确的，差异是缺陷而不是舍入选择。 */
    if (memcmp(result->out, kat_transconv_expect_bytes, KAT_TRANSCONV_EXPECT_BYTES_LEN) != 0) {
        return KAT_BLOB_ERR_MISMATCH;
    }
    return KAT_BLOB_OK;
}

unsigned kat_transconv_expect_len(void) { return (unsigned)sizeof(((kat_transconv_result *)0)->out); }

void kat_transconv_expect(const kat_transconv_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result->out, sizeof result->out);
}
