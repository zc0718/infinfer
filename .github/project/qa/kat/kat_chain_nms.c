// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "generated/kat_nms_blob.h"
#include "generated/kat_nms_expect.h"
#include "kat_chain_nms.h"
// Conan::ImportEnd

/*!
 * @brief [en] NMS on the target: one call, one graph, an answer made of indices.
 * @brief [zh] 目标端的非极大值抑制：一次调用、一张图、答案是一串下标。
 * @note [en] Three byte arrays from one place -- the fixture under `test_package/resources/kat/nms_kat`.
 *            The blob travels as a `.incbin` image and the expectation as a C array, so nothing here
 *            is transcribed by hand.
 * @note [zh] 三个字节数组来自**同一处**——`test_package/resources/kat/nms_kat` 夹具。blob 以
 *            `.incbin` 镜像旅行、期望值以 C 数组旅行，所以这里没有手抄的字节。
 * @since 0.1.0
 */

/* Two int32 runtime slots (3 + 1) and nothing else: the boxes and the scores are constants inside
 * the blob, so the arena holds only what the graph writes. Rounding up to 16 leaves room to notice a
 * plan that grew.
 *
 * 两个 int32 运行期槽（3 + 1），别无他物：框与分数都是 blob 里的常量，所以 arena 里只有图自己写的
 * 东西。向上取整到 16，留一点空间好让"计划变大了"被发现。 */
#define NMS_ARENA_FLOATS 16U
/* `3 * count` floats for the sort, per `infr_nms_f32`'s own note. 64 B covers five boxes. */
#define NMS_WORKSPACE_BYTES 64U

int kat_nms_run(kat_nms_result *result) {
    static float arena[NMS_ARENA_FLOATS];
    static uint8_t workspace_bytes[NMS_WORKSPACE_BYTES];
    infr_workspace workspace;
    infr_status status;
    kat_blob_view view;
    int blob_status;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    memset(arena, 0, sizeof arena);
    status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
    if (status != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    blob_status = kat_blob_run_multi(kat_nms_blob, KAT_NMS_BLOB_LEN, NULL, 0U, NULL, arena,
                                     NMS_ARENA_FLOATS, &workspace, &view);
    if (blob_status != KAT_BLOB_OK) {
        return blob_status;
    }
    if (infr_workspace_used(&workspace) != 0U) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* The graph has no caller inputs, so `out_count` is the two outputs of the single node and the
     * first of them is the index list. Reading them through `view.outs` is what makes this chain
     * prove the *executor's* slot addressing rather than a private reinterpretation of the arena.
     *
     * 这张图没有调用方输入，所以 `out_count` 就是那个单节点的两个输出，其中第一个是下标表。经
     * `view.outs` 读它们，正是让这条链证明**执行器**的槽寻址、而不是对 arena 的一次私自解释。 */
    if (view.out_count != 2U || view.out_lens[0] != 3U || view.out_lens[1] != 1U) {
        return KAT_BLOB_ERR_SHAPE;
    }
    memcpy(result->selected, view.outs[0], 3U * sizeof(int32_t));
    memcpy(&result->count, view.outs[1], sizeof(int32_t));
    if (memcmp(result, kat_nms_expect_bytes, sizeof(kat_nms_result)) != 0) {
        return KAT_BLOB_ERR_MISMATCH;
    }
    return KAT_BLOB_OK;
}

unsigned kat_nms_expect_len(void) { return (unsigned)sizeof(kat_nms_result); }

void kat_nms_expect(const kat_nms_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result, sizeof(kat_nms_result));
}
