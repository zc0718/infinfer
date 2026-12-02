// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "generated/kat_minimind_blob.h"
#include "generated/kat_minimind_expect.h"
#include "kat_chain_minimind.h"
// Conan::ImportEnd

/*!
 * @brief [en] A whole decoder on the target: forty-seven nodes, one leaf, three hundred and eighty
 *            four logits compared against the model that produced the weights.
 * @brief [zh] 目标端的整个解码器：四十七个节点、一个叶子、三百八十四个 logits，对着产出这些权重的
 *            那个模型比。
 * @note [en] Every byte arrives from the fixture under `test_package/resources/kat/minimind_blob`,
 *            which the host gtest reads too. The blob travels as an `.incbin` segment because it is
 *            101,356 bytes and spelling that as a C array would add six figures of source to review
 *            for no benefit; the expectation is 1,536 bytes and stays an array.
 * @note [zh] 每个字节都来自 `test_package/resources/kat/minimind_blob` 夹具，宿主 gtest 读的是同一
 *            份。blob 走 `.incbin` 段，因为它有 101,356 字节，把这个多的字节拼成文本只会给 review 增加
 *            六位数的源码而没有收益；期望值 1,536 字节，仍作为数组。
 * @note [en] **Nothing is an input.** The whole decoder is constant, tokens included, so the caller
 *            passes no buffers at all: `input_count` is zero and every operand is a slot with a
 *            payload. That is the claim the fixture was built to make, and the target is where "the
 *            blob is a closed object" stops being an intention.
 * @note [zh] **没有任何输入。** 整个解码器都是常量，词也是，所以调用方一个缓冲区都不给：`input_count`
 *            为零、每个操作数都是带载荷的槽。这正是夹具要下的那条断言，而目标端是"blob 是个闭合对象"
 *            这句话不再只是意图的地方。
 * @since 0.1.0
 */

/* The arena plan is 2,688 floats for this graph, and it is derived rather than copied: the C
 * executor lays the live ranges out itself and the driver asserts the two plans agree. The margin
 * above the plan is there so a growing graph fails by refusing rather than by overrunning.
 *
 * 这张图的 arena 计划是 2,688 个 float，而且是**推出来的**而不是抄来的：C 执行器自己排活跃区间，驱动
 * 断言两边一致。计划之上留的余量是为了让变大后的图以"拒绝"而不是"越界"失败。 */
#define MINIMIND_ARENA_FLOATS 2816U
/* `silu` and `attention` each need one row of scratch; the widest row is 64 floats, and the
 * workspace is also what `infr_workspace_used() == 0` proves was returned whole.
 *
 * `silu` 与 `attention` 各需要一行临时区；最宽的一行是 64 个 float，而这块工作区也正是
 * `infr_workspace_used() == 0` 所证明"完整归还"的东西。 */
#define MINIMIND_WORKSPACE_BYTES 512U
/* `expf` is a libm call, so the target is held to the written rule rather than to the host's last
 * bit: newlib and glibc round it differently, and a memcmp would go red for a reason that has
 * nothing to do with this library.
 *
 * `expf` 是 libm 调用，所以目标端对齐的是那条书面规则、而不是宿主的最后一位：newlib 与 glibc 的舍入
 * 不同，memcmp 会为一个与本库无关的理由变红。 */
#define MINIMIND_TOLERANCE 1e-5F
/* The arena the emitter derived **from the blob** is a floor, not a suggestion: the executor is
 * handed the larger of the two and the compiler refuses a chain whose budget is short. Baking the
 * derived number as an assertion is what turns "the plan says 2,688 floats" into something a red
 * test defends.
 *
 * 发射器**从 blob 推出来**的 arena 是下限而不是建议：执行器拿到的是两者中较大的那个，而编译期拒绝
 * 预算不足的链。把推出来的数写成断言，才让"计划说 2,688 个 float"变成一条能变红的断言守住的
 * 东西。 */
typedef char minimind_arena_covers_the_plan[(MINIMIND_ARENA_FLOATS >= KAT_MINIMIND_BLOB_ARENA) ? 1 : -1];
typedef char minimind_leaf_is_the_expectation[(KAT_MINIMIND_BLOB_OUT_FLOATS == 384u) ? 1 : -1];

int kat_minimind_run(kat_minimind_result *result) {
    static float arena[MINIMIND_ARENA_FLOATS];
    static uint8_t workspace_bytes[MINIMIND_WORKSPACE_BYTES];
    infr_workspace workspace;
    infr_status status;
    kat_blob_view view;
    int blob_status;
    uint32_t i;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
    if (status != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* Zero inputs: the blob is closed. The executor is handed a null input vector and a count of
     * zero, which is the shape that would catch a reader that quietly demanded one anyway.
     *
     * 零个输入：blob 是闭合的。执行器拿到的输入向量是空的、计数为零——这正是能抓住"偷偷要求一个
     * 输入"的读取器的形状。 */
    blob_status = kat_blob_run_multi(kat_minimind_blob, KAT_MINIMIND_BLOB_LEN, NULL, 0U, NULL, arena,
                                     MINIMIND_ARENA_FLOATS, &workspace, &view);
    if (blob_status != KAT_BLOB_OK) {
        return blob_status;
    }
    if (infr_workspace_used(&workspace) != 0U) {
        return KAT_BLOB_ERR_ARENA;
    }
    if (view.out_count == 0U || view.out_lens[0] != (uint32_t)(sizeof result->out / sizeof(float))) {
        return KAT_BLOB_ERR_SHAPE;
    }
    memcpy(result->out, view.outs[0], sizeof result->out);
    result->compared = (unsigned)(sizeof result->out / sizeof(float));
    result->elements = result->compared;
    result->mismatched = ~0u;
    result->missing = 0U;
    /* The written rule: three hundred and eighty-four numbers agree with the model's own logits
     * within `1e-5`, and the first disagreement wins so the exit code names one index.
     *
     * 书面规则：三百八十四个数与模型自己的 logits 在 `1e-5` 内一致；第一处不一致胜出，于是退出码
     * 能点名一个下标。 */
    for (i = 0U; i < result->compared; ++i) {
        const float *expected = (const float *)(const void *)kat_minimind_expect_bytes;
        float difference = result->out[i] - expected[i];
        if (difference < 0.0F) {
            difference = -difference;
        }
        if (!(difference <= MINIMIND_TOLERANCE) && result->mismatched == ~0u) {
            result->mismatched = i;
        }
    }
    return KAT_BLOB_OK;
}

unsigned kat_minimind_expect_len(void) { return (unsigned)sizeof(((kat_minimind_result *)0)->out); }

void kat_minimind_expect(const kat_minimind_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result->out, sizeof result->out);
}
