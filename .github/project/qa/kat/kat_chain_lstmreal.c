// Conan::ImportStart
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
#include "kat_chain_lstmreal.h"
#include "generated/kat_lstmreal_blob.h"
#include "generated/kat_lstmreal_expect.h"
#include "generated/kat_lstmreal_input.h"
// Conan::ImportEnd

/*!
 * @brief [en] `trained_lstm` on the target: one whole sequence through four operators.
 * @brief [zh] 目标端的 `trained_lstm`：整段序列过一次四个算子。
 * @note [en] Three byte arrays arrive from one place -- the fixture under
 *            `test_package/resources/kat/lstm_real`, which the importer produced from the original
 *            `.tflite` file and `emit_lstm_real_blob.py` labelled with an interpreter over the
 *            blob's own slots. Nothing here is transcribed by hand, and the model's forty kilobytes
 *            of weights never touch this source file.
 * @note [zh] 三个字节数组来自**同一处**——`test_package/resources/kat/lstm_real` 夹具，它由导入器从
 *            原始 `.tflite` 生成、由 `emit_lstm_real_blob.py` 用读 blob 自己槽的解释器标注。这里没有
 *            一个字节是手抄的，模型那四十 KB 权重也从不经过本源文件。
 * @since 0.1.0
 */

/* The four runtime slots, summed rather than reused: the input (784 floats), the LSTM's whole
 * sequence output (560), the class scores (10) and the softmax (10). The executor refuses rather
 * than overrunning when the arena is short, so the figure is checkable instead of remembered.
 *
 * 四个运行期槽相加而不是复用：输入（784 个浮点）、LSTM 的整段输出（560）、类别分数（10）、softmax
 *（10）。arena 不够时执行器是拒绝而不是越界，所以这个数字可核对而不是靠记。 */
#define LSTMREAL_ARENA_FLOATS 1536U
/* Ten rows of `hidden`, the size the operator's own rule asks for.
 *
 * 十行 `hidden`，算子自己的规则要求的尺寸。 */
#define LSTMREAL_WORKSPACE_BYTES 1024U

int kat_lstmreal_run(kat_lstmreal_result *result) {
    /* static, not automatic: a Cortex-M chain runs with a few kilobytes of stack.
     *
     * 用 static 而不是自动变量：Cortex-M 链的栈只有几 KB。 */
    static float arena[LSTMREAL_ARENA_FLOATS];
    static uint8_t workspace_bytes[LSTMREAL_WORKSPACE_BYTES];
    infr_workspace workspace;
    infr_status status;
    kat_blob_view view;
    /* The reader counts its input in **floats**, not bytes: `input_lens[k]` is compared against the
     * slot's element count, so passing the byte length refuses the call with `KAT_BLOB_ERR_INPUT`
     * even though every byte is there. The fixture file is 3,136 bytes, i.e. 784 floats.
     *
     * 读取器的输入长度单位是**浮点个数**而不是字节：`input_lens[k]` 与槽的元素个数比较，所以传
     * 字节长度会以 `KAT_BLOB_ERR_INPUT` 拒掉这次调用——尽管每个字节都在。夹具文件是 3,136 字节，
     * 也就是 784 个浮点。 */
    uint32_t input_len = (uint32_t)(KAT_LSTMREAL_INPUT_BYTES_LEN / sizeof(float));
    const float *input = (const float *)(const void *)kat_lstmreal_input_bytes;
    int blob_status;
    uint32_t index;
    double total = 0.0;

    if (result == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    status = infr_workspace_init(&workspace, workspace_bytes, sizeof workspace_bytes);
    if (status != INFR_OK) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* One call, one whole sequence: the states the model leaves uninitialised are zero constants in
     * the blob, so nothing has to be threaded in from the caller.
     *
     * 一次调用、一整段序列：模型没给初值的状态在 blob 里是全零常量，所以不需要调用方把任何东西
     * 串进来。 */
    blob_status = kat_blob_run_multi(kat_lstmreal_blob, KAT_LSTMREAL_BLOB_LEN, &input, 1U, &input_len,
                                     arena, LSTMREAL_ARENA_FLOATS, &workspace, &view);
    if (blob_status != KAT_BLOB_OK) {
        return blob_status;
    }
    /* The workspace comes back empty, or the graph leaked and a second call would differ.
     *
     * 工作区必须归零，否则说明图泄漏了、第二次调用就会不同。 */
    if (infr_workspace_used(&workspace) != 0U) {
        return KAT_BLOB_ERR_ARENA;
    }
    /* `out_lens` is counted in floats for the same reason `input_lens` is, so the extent of ten class
     * scores is ten, not forty bytes.
     *
     * `out_lens` 与 `input_lens` 同理按浮点个数计，所以十个类别分数的长度是十而不是四十字节。 */
    if (view.out_count == 0U || view.out_lens[0] != (uint32_t)(sizeof result->out / sizeof(float))) {
        return KAT_BLOB_ERR_SHAPE;
    }
    memcpy(result->out, view.outs[0], sizeof result->out);
    /* The counters the driver's self-comparing verdict reads: ten compared out of ten produced, and
     * the first disagreement's index rather than a bare boolean, because that index is the one
     * piece of information a debugger would otherwise be needed for.
     *
     * 驱动自比对判定读的那些计数：产出十个、比较十个，不一致时给出第一个下标而不是一个裸布尔值
     * ——那个下标正是唯一本来需要调试器才能拿到的信息。 */
    result->compared = 10U;
    result->elements = 10U;
    result->mismatched = ~0u;
    result->missing = 0U;

    /* Tolerance, not byte equality, and the reason is in the header: the reference is Python double
     * arithmetic. The sum is checked separately because a softmax that lost its normalisation would
     * still be element-wise close on a peaked distribution.
     *
     * 用容差而不是逐字节，理由写在头里：参考实现是 Python 的双精度算术。总和单独查一次，因为在
     * 尖峰分布上，一个丢了归一化的 softmax 逐元素看仍然接近。 */
    for (index = 0U; index < 10U; ++index) {
        float expected;
        memcpy(&expected, kat_lstmreal_expect_bytes + (index * sizeof(float)), sizeof(float));
        if (fabsf(result->out[index] - expected) > 1e-5f && result->mismatched == ~0u) {
            result->mismatched = index;
        }
        total += (double)result->out[index];
    }
    if (fabs(total - 1.0) > 1e-5) {
        return KAT_BLOB_ERR_MISMATCH;
    }
    return KAT_BLOB_OK;
}

unsigned kat_lstmreal_expect_len(void) { return (unsigned)sizeof(((kat_lstmreal_result *)0)->out); }

void kat_lstmreal_expect(const kat_lstmreal_result *result, unsigned char *out) {
    if (result == NULL || out == NULL) {
        return;
    }
    memcpy(out, result->out, sizeof result->out);
}
