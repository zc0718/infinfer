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
    /* **One** call on the target, and the reason is a measurement rather than a shortcut: the C
     * executor copies every caller input into its own arena, so the state a call advances lives in
     * memory the caller cannot read back. The second expectation -- the one that proves the state
     * carried -- stays on the host, where the arena is the caller's own buffer.
     *
     * That is the same missing piece the language-model page names: a blob has no persistent
     * region, so an operator whose output depends on the previous call can be *verified* on the
     * target but not yet *used* in a loop.
     *
     * 目标端只跑**一次**，理由是实测而不是图省事：C 执行器把调用方的每个输入都拷进它自己的 arena，
     * 于是一次调用推进的状态落在调用方读不回来的内存里。那个能证明状态被携带的第二个期望值留在宿主——在
     * 那里 arena 就是调用方自己的缓冲区。
     *
     * 这与语言模型那一页缺的是同一件东西：blob 没有持久区，所以输出依赖上一次调用的算子可以在目标端
     * **验证**，还不能在循环里**使用**。 */
    memset(arena, 0, sizeof arena);
    for (step = 0U; step < 1U; ++step) {
        /* Two buffers, because the blob declares two graph inputs: the row and the state. The state
         * is the operator's operand, so the caller has to bring it -- there is nothing in the blob
         * to start it from.
         *
         * 两块缓冲区，因为 blob 声明了两个图输入：输入行与状态。状态是算子的操作数，所以调用方必须带
         * 它来——blob 里没有能拿它起步的东西。 */
        static float state[6];
        const float *buffers[2];
        uint32_t lens[2];
        buffers[0] = rows[step];
        buffers[1] = state;
        lens[0] = input_len;
        lens[1] = 6U;
        int blob_status;
        status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
        if (status != INFR_OK) {
            return KAT_BLOB_ERR_ARENA;
        }
        blob_status = kat_blob_run_multi(kat_svdf_blob, KAT_SVDF_BLOB_LEN, buffers, 2U, lens, arena,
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
