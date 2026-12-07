// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
/* One chain, two profiles: the same source compiles against whichever fixture the board can hold.
 * `MINIMIND_PROFILE_NANO` is the size, not a different statement -- a 32 KB part runs the nano
 * fixture through this exact code path, which is what makes "the tightest board still walks the
 * whole path" a fact rather than an intention.
 *
 * 一条链、两个 profile：同一份源码对着板子装得下的那份夹具编译。`MINIMIND_PROFILE_NANO` 是**尺寸**，
 * 不是另一句话——32 KB 的板子用这条一模一样的代码路径跑 nano 夹具，于是"最紧的板子也走完了整条通路"
 * 是事实而不是意图。 */
#if defined(MINIMIND_PROFILE_Q8)
#include "generated/kat_minimind_q8_blob.h"
#include "generated/kat_minimind_q8_expect.h"
#define kat_minimind_blob kat_minimind_q8_blob
#define KAT_MINIMIND_BLOB kat_minimind_q8_blob
#define KAT_MINIMIND_BLOB_LEN KAT_MINIMIND_Q8_BLOB_LEN
#define KAT_MINIMIND_BLOB_ARENA KAT_MINIMIND_Q8_BLOB_ARENA
#define KAT_MINIMIND_BLOB_OUT_FLOATS KAT_MINIMIND_Q8_BLOB_OUT_FLOATS
#define kat_minimind_expect_bytes kat_minimind_q8_expect_bytes
#elif defined(MINIMIND_PROFILE_NANO)
#include "generated/kat_minimind_nano_blob.h"
#include "generated/kat_minimind_nano_decode_blob.h"
#include "generated/kat_minimind_nano_decode_expect.h"
#include "generated/kat_minimind_nano_expect.h"
/* The generated macros carry the profile in their names, so the body below names them through
 * aliases: **one body**, two fixtures. Threading a different name through every use is how the two
 * profiles would start disagreeing about which graph they are describing.
 *
 * 生成的宏名字里带 profile，所以下面的正文通过别名去点它们：**一份正文**、两份夹具。把不同的名字
 * 穿进每一处用法，正是两个 profile 开始对"自己在说哪张图"产生分歧的方式。 */
/* The **array symbols** need aliases too: the body calls `kat_blob_run_multi(kat_minimind_blob,
 * ...)`, and a macro that only renames the `KAT_`-spelled constants would leave the symbol itself
 * pointing at a graph this profile never included.
 *
 * **数组符号**也要别名：正文里是 `kat_blob_run_multi(kat_minimind_blob, ...)`，只重命名 `KAT_`
 * 拼法的常量，会让那个符号仍然指向本 profile 从未包含过的图。 */
#define kat_minimind_blob kat_minimind_nano_blob
#define kat_minimind_decode_blob kat_minimind_nano_decode_blob
#define KAT_MINIMIND_BLOB kat_minimind_nano_blob
#define KAT_MINIMIND_BLOB_LEN KAT_MINIMIND_NANO_BLOB_LEN
#define KAT_MINIMIND_BLOB_ARENA KAT_MINIMIND_NANO_BLOB_ARENA
#define KAT_MINIMIND_BLOB_OUT_FLOATS KAT_MINIMIND_NANO_BLOB_OUT_FLOATS
#define KAT_MINIMIND_DECODE_BLOB kat_minimind_nano_decode_blob
#define KAT_MINIMIND_DECODE_BLOB_LEN KAT_MINIMIND_NANO_DECODE_BLOB_LEN
#define KAT_MINIMIND_DECODE_BLOB_ARENA KAT_MINIMIND_NANO_DECODE_BLOB_ARENA
#define KAT_MINIMIND_DECODE_BLOB_OUT_FLOATS KAT_MINIMIND_NANO_DECODE_BLOB_OUT_FLOATS
#define kat_minimind_expect_bytes kat_minimind_nano_expect_bytes
#define kat_minimind_decode_expect_bytes kat_minimind_nano_decode_expect_bytes
#else
#include "generated/kat_minimind_blob.h"
#include "generated/kat_minimind_decode_blob.h"
#include "generated/kat_minimind_decode_expect.h"
#include "generated/kat_minimind_expect.h"
#endif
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
/* The q8 profile's plan is larger than the fp32 nano one, and the reason is worth naming: a
 * dequantised weight is a **live fp32 buffer**, so the seven matrices that used to sit in flash
 * unchanged now occupy arena while their `fc` runs. That is the price of the memory-at-rest win,
 * and the emitter's derived number is the floor the assertion below defends.
 *
 * q8 profile 的计划比 fp32 nano 大，理由值得点明：反量化出来的权重是一块**活的 fp32 缓冲区**，
 * 于是原先安静躺在 flash 里的 7 个矩阵，现在在它们的 `fc` 运行时占着 arena。这就是"静态变小"
 * 的代价，而下面那条断言守的就是发射器推出来的那个下限。 */
#if defined(MINIMIND_PROFILE_NANO)
#define MINIMIND_ARENA_FLOATS 640U
#elif defined(MINIMIND_PROFILE_Q8)
#define MINIMIND_ARENA_FLOATS 2448U
#else
#define MINIMIND_ARENA_FLOATS 2816U
#endif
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
/* The prompt pass's leaf is the first `KAT_MINIMIND_BLOB_OUT_FLOATS` numbers of the result and the
 * decode blob's leaf the rest; the split is a constant of the format rather than a run-time `if`.
 *
 * 整段的叶子是结果的前 `KAT_MINIMIND_BLOB_OUT_FLOATS` 个数，解码 blob 的叶子是其余部分；这条分界
 * 是格式的常量而不是运行期的 `if`。 */
#define MINIMIND_PROMPT_FLOATS ((uint32_t)MINIMIND_PROMPT_OUT)
#define MINIMIND_DECODE_FLOATS ((uint32_t)MINIMIND_DECODE_OUT)
/* The arena the emitter derived **from the blob** is a floor, not a suggestion: the executor is
 * handed the larger of the two and the compiler refuses a chain whose budget is short. Baking the
 * derived number as an assertion is what turns "the plan says 2,688 floats" into something a red
 * test defends.
 *
 * 发射器**从 blob 推出来**的 arena 是下限而不是建议：执行器拿到的是两者中较大的那个，而编译期拒绝
 * 预算不足的链。把推出来的数写成断言，才让"计划说 2,688 个 float"变成一条能变红的断言守住的
 * 东西。 */
typedef char minimind_arena_covers_the_plan[(MINIMIND_ARENA_FLOATS >= KAT_MINIMIND_BLOB_ARENA) ? 1 : -1];
typedef char minimind_leaf_is_the_expectation[
    (KAT_MINIMIND_BLOB_OUT_FLOATS == MINIMIND_PROMPT_FLOATS) ? 1 : -1];
#if !defined(MINIMIND_PROFILE_Q8)
typedef char minimind_decode_leaf_is_the_expectation[
    (KAT_MINIMIND_DECODE_BLOB_OUT_FLOATS == MINIMIND_DECODE_FLOATS) ? 1 : -1];
typedef char minimind_arena_covers_the_decode_plan[(MINIMIND_ARENA_FLOATS >= KAT_MINIMIND_DECODE_BLOB_ARENA) ? 1 : -1];
#endif

int kat_minimind_run(kat_minimind_result *result) {
    /* **One** arena, reused: the prompt pass and the decode steps run one after the other, exactly as
     * a decoder's prefill and decode do, so they need the same buffer rather than two. That is not a
     * saving invented for small parts -- two arenas cost 22 KB of a 32 KB Cortex-M23 and the build
     * said so (`region RAM overflowed by 27272 bytes`); one costs the larger plan.
     *
     * **一块** arena，复用：整段与解码是先后跑的，正如解码器的 prefill 与 decode 那样，所以它们需要
     * 的是同一块缓冲区而不是两块。这不是为小板子发明出来的节省——两块 arena 在 32 KB 的 Cortex-M23
     * 上要 22 KB，构建当场就说了（`region RAM overflowed by 27272 bytes`）；一块只要较大的那份计划。 */
    static float arena[MINIMIND_ARENA_FLOATS];
    static uint8_t workspace_bytes[MINIMIND_WORKSPACE_BYTES];
    infr_workspace workspace;
    infr_status status;
    kat_blob_view view;
    kat_blob_view decode_view;
    int blob_status;
    uint32_t i;
    uint32_t difference_index;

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
    if (view.out_count == 0U || view.out_lens[0] != MINIMIND_PROMPT_FLOATS) {
        return KAT_BLOB_ERR_SHAPE;
    }
    memcpy(result->out, view.outs[0], MINIMIND_PROMPT_FLOATS * sizeof(float));
#if !defined(MINIMIND_PROFILE_Q8)
    /* The second shape, in the same call: three decode steps over a persistent cache, each rotating
     * from its own row of the tables. Its leaf is the prompt pass's first three rows -- the same
     * statement `kvdecode` makes about one attention op, made here about two whole blocks.
     *
     * 同一个调用里的第二种形状：三步解码走一份持久缓存，各自从表的那一行开始旋转。它的叶子就是整段
     * 的前三行——`kvdecode` 关于一个注意力算子下的断言，在这里落成关于两个完整块的断言。 */
    blob_status = kat_blob_run_multi(kat_minimind_decode_blob, KAT_MINIMIND_DECODE_BLOB_LEN, NULL, 0U, NULL, arena,
                                     MINIMIND_ARENA_FLOATS, &workspace, &decode_view);
    if (blob_status != KAT_BLOB_OK) {
        return blob_status;
    }
    if (infr_workspace_used(&workspace) != 0U) {
        return KAT_BLOB_ERR_ARENA;
    }
    if (decode_view.out_count == 0U || decode_view.out_lens[0] != MINIMIND_DECODE_FLOATS) {
        return KAT_BLOB_ERR_SHAPE;
    }
    memcpy(result->out + MINIMIND_PROMPT_FLOATS, decode_view.outs[0], MINIMIND_DECODE_FLOATS * sizeof(float));
#endif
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
        const float *expected;
        if (i < MINIMIND_PROMPT_FLOATS) {
            expected = (const float *)(const void *)kat_minimind_expect_bytes;
            difference_index = i;
        } else {
#if defined(MINIMIND_PROFILE_Q8)
            return KAT_BLOB_ERR_SHAPE;
#else
            expected = ((const float *)(const void *)kat_minimind_decode_expect_bytes);
            difference_index = i - MINIMIND_PROMPT_FLOATS;
#endif
        }
        float difference = result->out[i] - expected[difference_index];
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
