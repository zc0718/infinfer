// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "kat_chain_fci4.h"
#include "generated/kat_fci4_fixture.h"
// Conan::ImportEnd

/*!
 * @file kat_chain_fci4.c
 *
 * @brief [en] `fc_i4group` on the target: a four-bit packed weight matrix decoded and multiplied,
 * against an expectation the emitter computed in **float64** from the packed bytes.
 * @brief [zh] 目标端的 `fc_i4group`：四比特打包的权重矩阵被解出并相乘，期望值由发射器从**那些打包
 * 字节**按 float64 算出。
 * @note [en] The decode is the *test-side reader's* implementation, not the product kernel's: a
 * chain that called `infr_dequantize_i4` would agree with the library by construction, and the
 * whole point of a KAT is that it does not. What the chain does call is `fc`, because that is the
 * multiplier both sides share.
 * @note [zh] 解码用的是**测试侧读取器**的实现，不是产品内核的：调用 `infr_dequantize_i4` 的链在构造
 * 上就会与本库一致，而 KAT 的要义正是不一致。链真正调用的是 `fc`，因为那是两边共用的乘法件。
 * @note [en] Same rule as `k4` and `k5`: every size comes from the fixture through the generated
 * header, including the arena, which the emitter plans with `blobfmt.plan_arena` -- the same
 * planner both executors re-derive.
 * @note [zh] 与 `k4`、`k5` 同一条规则：每个尺寸都经生成头来自夹具，包括 arena——发射器用
 * `blobfmt.plan_arena` 规划，而那是两份执行器各自重新推导的同一个规划。
 * @since 0.1.0
 */

/* The fixture's own tolerance, and why it is this number: an int4 code can only move a weight by
 * one whole scale, so a decode that read the wrong nibble, the wrong group or the wrong offset
 * lands at least `0.02 * |x|` away -- twenty times this. The slack absorbs fp32 summation order,
 * nothing else.
 *
 * 夹具自己的容差，以及为什么是这个数：一个 int4 码最小只能把权重挪动一个整 scale，所以读错半字节、
 * 读错组、读错偏移的解码至少偏离 `0.02 * |x|`——是本容差的二十倍。这点余量只吸收 fp32 求和顺序。
 */
#define KAT_FCI4_TOLERANCE 1e-4F

int kat_fci4_run(kat_fci4_result *out) {
    /* static, not automatic: a Cortex-M chain runs with a few kilobytes of stack, and the arena is
     * the biggest single object any chain carries (this one's is measured in kilobytes, not bytes).
     *
     * 用 static 而不是自动变量：Cortex-M 链的栈只有几 KB，而 arena 是所有链里最大的一件东西（本链
     * 那份以 KB 计而不是以字节计）。 */
    static float arena[KAT_FCI4_ARENA];
    static uint8_t workspace_bytes[KAT_FCI4_WORKSPACE_BYTES];
    static float input[KAT_FCI4_INPUT];
    infr_workspace workspace;
    infr_status status;
    int blob_status;
    kat_blob_view view;
    uint32_t i;

    if (out == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    out->compared = 0U;
    out->missing = 0U;
    out->mismatched = ~0U;
    out->elements = 0UL;

    status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
    if (status != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    if (KAT_FCI4_INPUT != (uint32_t)(sizeof input / sizeof input[0])) {
        return KAT_BLOB_ERR_INPUT;
    }
    memcpy(input, kat_fci4_input, sizeof input);

    blob_status =
        kat_blob_run(kat_fci4_blob, KAT_FCI4_BLOB_LEN, input, KAT_FCI4_INPUT, arena, KAT_FCI4_ARENA, &workspace, &view);
    if (blob_status != KAT_BLOB_OK) {
        return blob_status;
    }
    if (view.out == NULL) {
        out->missing = 1U;
        return KAT_BLOB_OK;
    }
    if (view.out_len != KAT_FCI4_EXPECT) {
        return KAT_BLOB_ERR_SHAPE;
    }
    out->elements = (unsigned long)view.out_len;
    for (i = 0U; i < view.out_len; ++i) {
        const float diff = view.out[i] - kat_fci4_expect[i];
        out->compared += 1U;
        if (diff > KAT_FCI4_TOLERANCE || diff < -KAT_FCI4_TOLERANCE) {
            if (out->mismatched == ~0U) {
                out->mismatched = i;
            }
        }
    }
    /* The workspace must come back where it started: a decode that quietly leaves scratch put would
     * be invisible here and a leak in the next node of a longer graph.
     *
     * 工作区必须回到起点：悄悄留下临时占用的解码，在这里看不见，却会成为更长图里下一个节点的泄漏。 */
    if (infr_workspace_used(&workspace) != 0U) {
        return KAT_BLOB_ERR_ARENA;
    }
    return KAT_BLOB_OK;
}
