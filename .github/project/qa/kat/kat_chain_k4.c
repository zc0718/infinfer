// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "kat_chain_k4.h"
#include "generated/kat_k4_blob.h"
#include "generated/kat_k4_expect.h"
#include "generated/kat_k4_input.h"
// Conan::ImportEnd

/*!
 * @brief [en] `k4_slice` on the target: one single-axis slice, driven by the blob's own fields.
 * @brief [zh] 目标端的 `k4_slice`：一次单轴切片，由 blob 自己的字段驱动。
 * @note [en] The three byte arrays come from one place -- the fixture under
 *            `test_package/resources/kat/k4_slice` -- so the chain runs the same artifact the host
 *            test reads and the generator wrote. Nothing is transcribed by hand.
 * @note [zh] 三个字节数组来自**同一处**——`test_package/resources/kat/k4_slice` 夹具——所以本链跑
 *            的东西、宿主测试读的东西、生成器写的东西是同一个产物。没有一个字节是手抄的。
 * @since 0.1.0
 */

/* Two runtime slots (input and output) and one nested call: `infr_slice_f32` borrows nothing for
 * the elements it copies -- the coalescing decides how many `copy` calls to make, not how much
 * workspace to take. 64 bytes is the arena; the chain asserts the workspace comes back empty, so an
 * operator that quietly starts needing scratch fails here rather than in a later node.
 *
 * 两个运行期槽（输入与输出），一次嵌套调用：`infr_slice_f32` 为它复制的元素**不借**任何工作区
 * ——合并策略决定的是调用几次 `copy`，不是占多少临时空间。arena 是 64 字节；链在末尾断言工作区
 * 归零，于是某个算子悄悄开始需要临时空间时是在这里失败，而不是在后续节点里。
 */
#define K4_ARENA_BYTES (2U * 256U)
#define K4_WORKSPACE_BYTES 64U

int kat_k4_run(kat_k4_result *result) {
    /* static, not automatic: a Cortex-M chain runs with a few kilobytes of stack and these are two
     * fixed buffers whose lifetime is the whole call anyway.
     *
     * 用 static 而不是自动变量：Cortex-M 链的栈只有几 KB，而这两块缓冲区的生命周期本来就是整个
     * 调用。 */
    static float arena[K4_ARENA_BYTES];
    static uint8_t workspace_bytes[K4_WORKSPACE_BYTES];
    static float input[KAT_K4_INPUT_BYTES_LEN / sizeof(float)];
    infr_workspace workspace;
    infr_status status;
    int blob_status;
    kat_blob_view view;
    uint32_t i;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
    if (status != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* The input arrives as bytes; the executor wants floats. Copying through a `float` array keeps
     * the alignment the blob's slot promises without casting a `unsigned char *` into `float *`,
     * which is the kind of cast that works everywhere until a target disagrees.
     *
     * 输入以字节到达，而执行器要 float。经一块 `float` 数组中转，保住 blob 槽位承诺的对齐，而不
     * 把 `unsigned char *` 硬转成 `float *`——那种转换在所有地方都能用，直到某块板子不同意。 */
    if ((KAT_K4_INPUT_BYTES_LEN % sizeof(float)) != 0U) {
        return KAT_BLOB_ERR_INPUT;
    }
    memcpy(input, kat_k4_input_bytes, KAT_K4_INPUT_BYTES_LEN);

    blob_status = kat_blob_run(kat_k4_blob, KAT_K4_BLOB_LEN, input,
                               (uint32_t)(KAT_K4_INPUT_BYTES_LEN / sizeof(float)), arena,
                               (uint32_t)(sizeof arena / sizeof arena[0]), &workspace, &view);
    if (blob_status != KAT_BLOB_OK) {
        return blob_status;
    }
    if (view.out == NULL || view.out_len != (uint32_t)(sizeof result->out / sizeof result->out[0])) {
        return KAT_BLOB_ERR_SHAPE;
    }
    for (i = 0U; i < view.out_len; ++i) {
        result->out[i] = view.out[i];
    }
    /* The workspace must be back where it started, or the next node in a longer graph would be
     * handed a buffer that is already spoken for.
     *
     * 工作区必须回到起点，否则更长图里的下一个节点会拿到一块已经被占用的缓冲区。 */
    if (infr_workspace_used(&workspace) != 0U) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* And the arithmetic, against the generator's own list slicing rather than against a host run
     * of this same code. A slice is a copy, so bitwise equality is the claim -- a tolerance here
     * would hide exactly the index arithmetic the fixture exists to expose.
     *
     * 还有算术本身：对齐的是生成器那份列表切片，而不是本代码的一次宿主运行。切片就是复制，所以
     * 主张是逐位相等——在这里留容差恰好会盖住夹具存在的意义（下标算术）。 */
    if (memcmp(result->out, kat_k4_expect_bytes, KAT_K4_EXPECT_BYTES_LEN) != 0) {
        return KAT_BLOB_ERR_MISMATCH;
    }
    return KAT_BLOB_OK;
}

unsigned kat_k4_expect_len(void) { return (unsigned)sizeof(((kat_k4_result *)0)->out); }

void kat_k4_expect(const kat_k4_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result->out, sizeof result->out);
}
