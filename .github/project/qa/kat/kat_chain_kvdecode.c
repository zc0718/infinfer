// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "generated/kat_kvdecode_blob.h"
#include "generated/kat_kvdecode_expect.h"
#include "generated/kat_kvdecode_input.h"
#include "kat_chain_kvdecode.h"
// Conan::ImportEnd

/*!
 * @brief [en] A prompt pass and three decode steps on the target: the packed records decode, the
 *            persistent caches hold what the operator wrote, and the last step equals the prompt row.
 * @brief [zh] 目标端的一次整段与三步解码：打包的记录被解开、持久缓存持有算子写入的东西、最后一步等于
 *            整段那一行。
 * @note [en] Every byte arrives from the fixture under `test_package/resources/kat/kvdecode`, which the
 *            host gtest reads too -- "it ran on the target" cannot mean "a hand-maintained array that
 *            used to match".
 * @note [zh] 每个字节都来自 `test_package/resources/kat/kvdecode` 夹具，宿主 gtest 读的是同一份——
 *            "它跑在目标端"不能意味着"一个曾经对得上的手抄数组"。
 * @since 0.1.0
 */

/* Three runtime buffers: the prompt query (6 floats), the two caches (6 each), the gathered leaf (12),
 * plus the intermediate decode and concat slots the planner packs over. 64 is comfortable for this
 * graph and the executor refuses rather than overruns if it ever is not.
 *
 * 三个运行期缓冲：整段查询（6 个 float）、两份缓存（各 6）、收拢后的叶子（12），再加上规划器叠放的
 * 中间解码与 concat 槽。对这张图 64 很宽裕；万一不够，执行器是拒绝而不是越界。 */
#define KVDECODE_ARENA_FLOATS 64U
/* One row of scores plus one weighted row: 3 + 2 floats, with room to spare. */
/* 一行分数加一行加权：3 + 2 个 float，留有余量。 */
#define KVDECODE_WORKSPACE_BYTES 64U
/* `expf` is a libm call, so the target is held to the written rule rather than to the host's last
 * bit: newlib and glibc round it differently, and a memcmp would go red for a reason that has nothing
 * to do with this library.
 *
 * `expf` 是 libm 调用，所以目标端对齐的是那条书面规则、而不是宿主的最后一位：newlib 与 glibc 的舍入
 * 不同，memcmp 会为一个与本库无关的理由变红。 */
#define KVDECODE_TOLERANCE 1e-5F

int kat_kvdecode_run(kat_kvdecode_result *result) {
    static float arena[KVDECODE_ARENA_FLOATS];
    static uint8_t workspace_bytes[KVDECODE_WORKSPACE_BYTES];
    infr_workspace workspace;
    infr_status status;
    kat_blob_view view;
    const float *input = (const float *)(const void *)kat_kvdecode_input_bytes;
    uint32_t input_len = (uint32_t)(KAT_KVDECODE_INPUT_BYTES_LEN / sizeof(float));
    int blob_status;
    uint32_t i;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
    if (status != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    blob_status = kat_blob_run_multi(kat_kvdecode_blob, KAT_KVDECODE_BLOB_LEN, &input, 1U, &input_len, arena,
                                     KVDECODE_ARENA_FLOATS, &workspace, &view);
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
    /* The counters the driver's self-comparing verdict reads: twelve compared out of twelve produced,
     * and the first disagreement wins so the exit code names one index.
     *
     * 驱动自比对判定要读的计数：产出十二个、比较十二个；第一处不一致胜出，于是退出码能点名一个
     * 下标。 */
    result->compared = (unsigned)(sizeof result->out / sizeof(float));
    result->elements = result->compared;
    result->mismatched = ~0u;
    result->missing = 0U;
    /* The written rule: the twelve numbers agree with the `double` reference to `1e-5`. */
    /* 那条书面规则：十二个数字与 `double` 参考在 `1e-5` 内一致。 */
    for (i = 0U; i < result->compared; ++i) {
        const float *expected = (const float *)(const void *)kat_kvdecode_expect_bytes;
        float difference = result->out[i] - expected[i];
        if (difference < 0.0F) {
            difference = -difference;
        }
        if (!(difference <= KVDECODE_TOLERANCE) && result->mismatched == ~0u) {
            result->mismatched = i;
        }
    }
    /* And the claim this library makes about itself, on the target: the twelve numbers are laid out
     * prompt rows 0..2 then decode steps 0..2, so step 2 is elements 10..11 and prompt row 2 is 4..5.
     * They must be identical -- same prefix, same order, same arithmetic -- and this one is a memcmp
     * because a tolerance here would hide exactly the bug it exists to catch.
     *
     * 以及本库关于自己的那条断言，在目标端：十二个数按整段第 0..2 行、再按解码第 0..2 步排布，所以
     * 第 2 步是第 10..11 个、整段第 2 行是第 4..5 个。它们必须完全相同——同样的前缀、同样的顺序、
     * 同样的算术——而这一条用 memcmp，因为在这里用容差会掩盖它专门要抓的那个缺陷。 */
    if (memcmp(&result->out[10], &result->out[4], 2U * sizeof(float)) != 0) {
        /* Named as index 10, which is the first element of the step that should have matched: a
         * second statement about the same two paths, with its own index, so the two failures cannot
         * be confused in a log.
         *
         * 记为下标 10，即本该一致的那一步的第一个元素：关于同两条路径的第二条陈述，有自己的下标，
         * 于是两种失败在日志里不会混。 */
        if (result->mismatched == ~0u) {
            result->mismatched = 10U;
        }
    }
    return KAT_BLOB_OK;
}

unsigned kat_kvdecode_expect_len(void) { return (unsigned)sizeof(((kat_kvdecode_result *)0)->out); }

void kat_kvdecode_expect(const kat_kvdecode_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result->out, sizeof result->out);
}
