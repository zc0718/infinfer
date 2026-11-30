// Conan::ImportStart
#include "kat_chain_k5.h"

#include <math.h>
#include <string.h>

#include "blob_graph.h"

// Conan::ImportEnd

/* Every buffer size below comes from the generated header, which measures them from the fixtures
 * themselves (the arena is `blobfmt.plan_arena`, the same planner both executors re-derive). No
 * hand-tuned constant appears here on purpose: a constant that is only checked by "the tests pass"
 * is a constant nobody revisits when a sixth fixture arrives.
 *
 * 下面每个缓冲区尺寸都来自生成的头文件，而它从夹具自身量出来（arena 用的是
 * `blobfmt.plan_arena`，两份执行器各自重新推导的同一个规划）。这里故意不出现手工调的常数：
 * 只靠"测试过了"背书的常数，在第六份夹具到来时没人会回头改。
 */
#include "generated/kat_k5_fixtures.h"

/* `static`, not automatic: a Cortex-M chain runs with a few kilobytes of stack and these are
 * fixed buffers whose lifetime is the whole call anyway (same reasoning as `k4`).
 *
 * 用 static 而不是自动变量：Cortex-M 链的栈只有几 KB，而这些缓冲区的生命周期本来就是整个调用
 *（理由同 `k4`）。
 */
static float kat_k5_arena[KAT_K5_ARENA];
static float kat_k5_input[KAT_K5_INPUT];
static uint8_t kat_k5_workspace_bytes[KAT_K5_WORKSPACE_BYTES];

/* The two comparison classes, and why they are two. A layout operator moves bytes: a tolerance
 * there would hide a wrong axis whose values happen to be close, which is precisely the defect the
 * fixture exists to expose. A reducing operator sums in an order this machine may pick differently,
 * so it gets a tolerance tied to fp32 epsilon rather than to whatever the first target happens to
 * produce.
 *
 * 两类比对，以及为什么必须是两类。布局算子只搬字节：在这里留容差会掩盖"某个轴转错了但数值恰好
 * 接近"，而那正是夹具存在的意义。归约算子在这台机器上可能以不同顺序求和，所以给它一个与 fp32
 * epsilon 挂钩的容差，而不是"第一个目标碰巧算出来的那个数"。
 */
#define KAT_K5_TOLERANCE 1e-5F

infr_status kat_k5_run(kat_k5_result *out) {
    infr_workspace workspace;
    infr_status status;
    unsigned which = 0U;

    if (out == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out->compared = 0U;
    out->missing = 0U;
    out->mismatched = ~0U;
    out->elements = 0UL;

    status = infr_workspace_init(&workspace, kat_k5_workspace_bytes, sizeof kat_k5_workspace_bytes);
    if (status != INFR_OK) {
        return status;
    }

    for (which = 0U; which < KAT_K5_CASE_COUNT; ++which) {
        const kat_k5_fixture *item = &kat_k5_fixtures[which];
        kat_blob_view view;
        int blob_status;
        unsigned index = 0U;

        if (item->input_len > KAT_K5_INPUT || item->expect_len > KAT_K5_EXPECT) {
            return INFR_ERR_INVALID_ARGUMENT; /* the generated table contradicts its own maxima */
        }
        /* Through a `float` array, not a cast of the payload: the reader wants floats and the
         * payload is bytes whose alignment the header does not promise.
         *
         * 经一块 `float` 数组中转，而不是把负载硬转：读取器要 float，而负载是字节、其对齐不被
         * 头文件承诺。 */
        memcpy(kat_k5_input, item->input, (size_t) item->input_len * sizeof(float));

        blob_status = kat_blob_run(item->blob, item->blob_len, kat_k5_input, item->input_len,
                                   kat_k5_arena, KAT_K5_ARENA, &workspace, &view);
        if (blob_status != KAT_BLOB_OK) {
            /* A refusal is not a disagreement: report it as a status so the driver gives it its own
             * exit code. The index is recoverable by bisecting five fixtures; the alternative — a
             * shared exit code for two different failure classes — is what makes logs unusable.
             *
             * 拒绝不是不一致：作为状态返回，让驱动器给它自己的退出码。下标靠对五份夹具二分即可
             * 恢复；而"两类失败共用一个退出码"才是让日志没法用的那个做法。
             *
             * The reader's own codes are negative (a malformed blob or table); a non-OK operator
             * status is positive and is passed through unchanged, so `-DKAT_STATUS_CODE` still
             * tells "the graph is wrong" apart from "this tier cannot do this operator".
             *
             * 读取器自己的码是负数（blob 或表坏了），算子返回的非 OK 状态是正数、原样透出，于是
             * 带 `-DKAT_STATUS_CODE` 的构建仍能区分"图写错了"与"本档做不了这个算子"。 */
            return (blob_status < 0) ? INFR_ERR_INVALID_ARGUMENT : (infr_status) blob_status;
        }
        if (view.out == NULL || view.out_len != item->expect_len) {
            out->mismatched = which; /* the operator produced the wrong amount of work */
            return INFR_OK;
        }
        if (item->bitwise != 0) {
            if (memcmp(view.out, item->expect, (size_t) item->expect_len * sizeof(float)) != 0) {
                out->mismatched = which;
                return INFR_OK;
            }
        } else {
            for (index = 0U; index < item->expect_len; ++index) {
                if (fabsf(view.out[index] - item->expect[index]) > KAT_K5_TOLERANCE) {
                    out->mismatched = which;
                    return INFR_OK;
                }
            }
        }
        /* The workspace must be back where it started after every operator, or a longer graph
         * would hand the next node a buffer that is already spoken for.
         *
         * 每个算子返回后工作区都必须回到起点，否则更长的图会把一块已被占用的缓冲区交给下一个
         * 节点。 */
        if (infr_workspace_used(&workspace) != 0U) {
            out->mismatched = which;
            return INFR_OK;
        }
        out->compared += 1U;
        out->elements += (unsigned long) item->expect_len;
    }
    return INFR_OK;
}
