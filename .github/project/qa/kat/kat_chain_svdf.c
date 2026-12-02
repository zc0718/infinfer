// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "generated/kat_svdf_blob.h"
#include "generated/kat_svdf_expect0.h"
#include "generated/kat_svdf_expect1.h"
#include "generated/kat_svdf_input0.h"
#include "generated/kat_svdf_input1.h"
#include "kat_chain_svdf.h"
// Conan::ImportEnd

/*!
 * @brief [en] A singular-value filter on the target: two calls, one arena, one state operand.
 * @brief [zh] 目标端的奇异值滤波器：两次调用、一块 arena、一个状态操作数。
 * @note [en] Five byte arrays from one place -- the fixture under `test_package/resources/kat/svdf`.
 *            Nothing here is transcribed by hand.
 * @note [zh] 五个字节数组来自**同一处**——`test_package/resources/kat/svdf` 夹具。这里没有手抄的字节。
 * @since 0.1.0
 */

/* Three runtime slots: the input row (3 floats), the state (6) and the output (2). Summed rather
 * than reused, because the executor refuses rather than overrunning when the arena is short.
 *
 * 三个运行期槽：输入行（3 个浮点）、状态（6）与输出（2）。相加而不是复用，因为 arena 不够时执行器是
 * 拒绝而不是越界。 */
#define SVDF_ARENA_FLOATS 32U
/* `num_filters + num_units`: one gathered activation row and one accumulator row.
 *
 * `num_filters + num_units`：一行 gather 到的激活值与一行累加器。 */
#define SVDF_WORKSPACE_BYTES 64U

int kat_svdf_run(kat_svdf_result *result) {
    static float arena[SVDF_ARENA_FLOATS];
    static uint8_t workspace_bytes[SVDF_WORKSPACE_BYTES];
    infr_workspace workspace;
    infr_status status;
    kat_blob_view view;
    const float *rows[2];
    const unsigned char *expects[2];
    uint32_t input_len = (uint32_t)(KAT_SVDF_INPUT0_BYTES_LEN / sizeof(float));
    uint32_t step;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    rows[0] = (const float *)(const void *)kat_svdf_input0_bytes;
    rows[1] = (const float *)(const void *)kat_svdf_input1_bytes;
    expects[0] = kat_svdf_expect0_bytes;
    expects[1] = kat_svdf_expect1_bytes;
    /* **Two** calls on the target, sharing one arena. The state is a slot the blob flags
     * **persistent**, so the executor neither asks the caller for it nor copies over it -- which is
     * exactly what lets the second call see what the first one wrote. Before that flag existed
     * this chain could only run once: the state lived in memory the caller could not reach.
     *
     * 目标端**两次**调用，共用一块 arena。状态是 blob 标记为**持久**的槽，于是执行器既不向调用方
     * 索要它、也不覆盖它——这正是第二次调用能看见第一次写了什么的原因。在那个标志存在之前，这条链
     * 只能跑一次：状态落在调用方够不到的内存里。 */
    memset(arena, 0, sizeof arena);
    for (step = 0U; step < 2U; ++step) {
        const float *row = rows[step];
        const uint32_t row_len = input_len;
        int blob_status;
        status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
        if (status != INFR_OK) {
            return KAT_BLOB_ERR_ARENA;
        }
        blob_status = kat_blob_run_multi(kat_svdf_blob, KAT_SVDF_BLOB_LEN, &row, 1U, &row_len, arena,
                                        SVDF_ARENA_FLOATS, &workspace, &view);
        if (blob_status != KAT_BLOB_OK) {
            return blob_status;
        }
        if (infr_workspace_used(&workspace) != 0U) {
            return KAT_BLOB_ERR_ARENA;
        }
        if (view.out_count == 0U || view.out_lens[0] != 2U) {
            return KAT_BLOB_ERR_SHAPE;
        }
        memcpy(&result->out[step * 2U], view.outs[0], 2U * sizeof(float));
        if (memcmp(&result->out[step * 2U], expects[step], 2U * sizeof(float)) != 0) {
            return KAT_BLOB_ERR_MISMATCH;
        }
    }
    return KAT_BLOB_OK;
}

unsigned kat_svdf_expect_len(void) { return (unsigned)sizeof(((kat_svdf_result *)0)->out); }

void kat_svdf_expect(const kat_svdf_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result->out, sizeof result->out);
}
