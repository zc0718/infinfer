// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "kat_chain_helloi8.h"
#include "generated/kat_helloi8_blob.h"
#include "generated/kat_helloi8_expect.h"
#include "generated/kat_helloi8_input.h"
#include "generated/kat_i8wide_blob.h"
#include "generated/kat_i8wide_expect.h"
#include "generated/kat_i8wide_input.h"
// Conan::ImportEnd

/*!
 * @brief [en] `hello_world_int8` on the target: a real quantised model, one sample at a time.
 * @brief [zh] 目标端的 `hello_world_int8`：真实量化模型，逐样本跑。
 * @note [en] Three byte arrays arrive from one place -- the fixture under
 *            `test_package/resources/kat/hello_i8` -- which the importer produced from the
 *            `.tflite` file and the generator labelled with an integer reference. Nothing here is
 *            transcribed by hand, and the model's own weights never touch this source file.
 * @note [zh] 三个字节数组来自**同一处**——`test_package/resources/kat/hello_i8` 夹具——它由导入器
 *            从 `.tflite` 生成、由生成器用整数参考标注。这里没有一个字节是手抄的，模型自己的权重
 *            也从不经过本源文件。
 * @since 0.1.0
 */

/* One buffer per runtime slot: this graph has two (the two intermediate `[1,16]` tensors) plus the
 * one-byte output. The executor refuses rather than overrunning when this is too small, so the
 * figure is checkable rather than remembered -- it was found exactly that way on the host side.
 *
 * 每个运行期槽一块：这张图有两个（两个 `[1,16]` 中间张量）加上一字节输出。这个数太小时执行器是
 * 拒绝而不是越界，所以数字可核对而不是靠记——宿主侧正是这么找到的。 */
#define HELLOI8_ARENA_BYTES 128U
#define HELLOI8_WORKSPACE_BYTES 64U

int kat_helloi8_run(kat_helloi8_result *result) {
    /* static, not automatic: a Cortex-M chain runs with a few kilobytes of stack.
     *
     * 用 static 而不是自动变量：Cortex-M 链的栈只有几 KB。 */
    static unsigned char arena[HELLOI8_ARENA_BYTES];
    static uint8_t workspace_bytes[HELLOI8_WORKSPACE_BYTES];
    infr_workspace workspace;
    infr_status status;
    uint32_t sample;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
    if (status != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* One graph run per sample, each with a one-element input, because the model's input is a
     * scalar. The workspace is re-initialised per sample for the same reason the chain asserts it
     * comes back empty: a graph that leaked would pass the first sample and fail the second.
     *
     * 每个样本跑一遍图、每次输入一个元素，因为模型的输入是标量。每样本重新初始化工作区，理由与
     * 链末尾断言工作区归零相同：会泄漏的图能过第一个样本、过不了第二个。 */
    for (sample = 0U; sample < (uint32_t)KAT_HELLOI8_EXPECT_BYTES_LEN; ++sample) {
        int blob_status;
        status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
        if (status != INFR_OK) {
            return KAT_BLOB_ERR_ARENA;
        }
        blob_status = kat_blob_run_i8(kat_helloi8_blob, KAT_HELLOI8_BLOB_LEN,
                                      (const int8_t *)(const void *)&kat_helloi8_input_bytes[sample], 1U, arena,
                                      (uint32_t)sizeof arena, &workspace,
                                      (int8_t *)(void *)&result->out[sample], 1U);
        if (blob_status != KAT_BLOB_OK) {
            return blob_status;
        }
        if (infr_workspace_used(&workspace) != 0U) {
            return KAT_BLOB_ERR_ARENA;
        }
    }
    /* The arithmetic, against the generator's integer reference rather than a host run of this
     * same code. Byte equality is the whole claim.
     *
     * 算术本身对齐的是生成器那份整数参考，而不是本代码的宿主运行。逐字节相等就是全部主张。 */
    if (memcmp(result->out, kat_helloi8_expect_bytes, KAT_HELLOI8_EXPECT_BYTES_LEN) != 0) {
        return KAT_BLOB_ERR_MISMATCH;
    }

    /* The reader's own ceiling, made runnable. `kat_blob_run_i8` keeps its slot and node tables in
     * fixed arrays whose size is a per-build knob, and the model above is four nodes and ten slots
     * -- nowhere near it. `i8_wide` is ten identity `fc` stages (11 nodes / 31 slots), past the
     * 8 / 16 default this chain raises, so this call fails with `KAT_BLOB_ERR_TABLE` unless the
     * tables really are indexed at that width. Identity under scale 1.0 makes the expectation
     * `max(input, 0)`: a reader that lost a stage's weight slot or wrapped a slot index cannot
     * produce `[0, 0, 3, 0]` from `[-100, 0, 3, -7]`.
     *
     * 读取器自己的上限，做成可跑的一步。`kat_blob_run_i8` 的槽表与节点表是按构建给尺寸的定长
     * 数组，而上面那个模型只有四节点十槽，离上限很远。`i8_wide` 是十级恒等 `fc`（11 节点 /
     * 31 槽），超过本链抬到的 8 / 16 默认值，所以除非那两张表真的按这个宽度被索引，这次调用就会以
     * `KAT_BLOB_ERR_TABLE` 失败。scale 1.0 下的恒等让期望值就是 `max(input, 0)`：漏掉某级的权重
     * 槽、或槽下标回绕的读取器，不可能从 `[-100, 0, 3, -7]` 得到 `[0, 0, 3, 0]`。 */
    {
        static unsigned char wide_arena[64];
        static int8_t wide_out[KAT_I8WIDE_EXPECT_BYTES_LEN];
        int wide_status;
        status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
        if (status != INFR_OK) {
            return KAT_BLOB_ERR_ARENA;
        }
        wide_status = kat_blob_run_i8(kat_i8wide_blob, KAT_I8WIDE_BLOB_LEN,
                                      (const int8_t *)(const void *)kat_i8wide_input_bytes,
                                      KAT_I8WIDE_INPUT_BYTES_LEN, wide_arena,
                                      (uint32_t)sizeof wide_arena, &workspace, wide_out,
                                      (uint32_t)sizeof wide_out);
        if (wide_status != KAT_BLOB_OK) {
            return wide_status;
        }
        if (infr_workspace_used(&workspace) != 0U) {
            return KAT_BLOB_ERR_ARENA;
        }
        if (memcmp(wide_out, kat_i8wide_expect_bytes, KAT_I8WIDE_EXPECT_BYTES_LEN) != 0) {
            return KAT_BLOB_ERR_MISMATCH;
        }
    }
    return KAT_BLOB_OK;
}

unsigned kat_helloi8_expect_len(void) { return (unsigned)sizeof(((kat_helloi8_result *)0)->out); }

void kat_helloi8_expect(const kat_helloi8_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result->out, sizeof result->out);
}
