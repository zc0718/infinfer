// Conan::ImportStart
#pragma once

#include <stdint.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @brief [en] Run an `INFRKAT` v2 graph blob through the public L2 operators, on the target.
 * @brief [zh] 在目标端把 `INFRKAT` v2 图 blob 通过公开 L2 算子跑起来。
 * @note [en] This is the C twin of `test_package/test/unit/blob_graph.hpp`. Two
 *            implementations on purpose: the C++ one is checked against numpy on the
 *            host, this one proves the *same bytes* execute the same way on a
 *            Cortex-M, and a shared parser would only prove one implementation agrees
 *            with itself. Both re-derive every output shape from the operator's own
 *            arithmetic and compare it against what the slot declares, so a generator
 *            that writes a wrong shape fails here instead of feeding garbage floats to
 *            the next layer.
 * @note [zh] 这是 `test_package/test/unit/blob_graph.hpp` 的 C 版。故意两份实现：C++ 那份
 *            在宿主上对 numpy 校验，这份证明**同一批字节**在 Cortex-M 上走同一条路；共享
 *            解析器只能证明一个实现和它自己一致。两边都会用算子自己的算术重推每个输出
 *            形状并与槽声明比对，所以生成器把形状写错时是在这里失败，而不是把垃圾浮点数
 *            喂给下一层。
 * @note [en] No heap and no libc beyond `memcpy`: the slot table lives in a fixed
 *            array, and the caller owns both the arena and the workspace. "It ran on
 *            the target" therefore does not secretly mean "a malloc succeeded".
 * @note [zh] 不用堆、除 `memcpy` 外不依赖 libc：槽表放在固定数组里，arena 与 workspace
 *            都由调用方提供。于是"它在目标端跑通了"不会悄悄等于"某次 malloc 成功了"。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Error codes below `infr_status`: distinct so a QEMU failure names its stage.
 * @brief [zh] `infr_status` 之外的错误码：彼此可区分，好让 QEMU 上的失败直接点名阶段。
 * @since 0.1.0
 */
#define KAT_BLOB_OK 0
#define KAT_BLOB_ERR_HEADER (-40)
#define KAT_BLOB_ERR_VERSION (-41)
#define KAT_BLOB_ERR_TABLE (-42)
#define KAT_BLOB_ERR_SLOT (-43)
#define KAT_BLOB_ERR_SHAPE (-44)
#define KAT_BLOB_ERR_OP (-45)
#define KAT_BLOB_ERR_ARENA (-46)
#define KAT_BLOB_ERR_INPUT (-47)
#define KAT_BLOB_ERR_MISMATCH (-48)

/**
 * @brief [en] Most graph outputs a view can carry. Two is what exists today (`h'`, `c'`); four
 *        leaves room for a node that reports a state pair plus a diagnostic.
 * @brief [zh] 视图最多能装几个图输出。今天是两个（`h'`、`c'`）；四留出的余量够"状态对加一路
 *        诊断"这种节点用。
 * @since 0.1.0
 */
#define KAT_BLOB_MAX_OUTPUTS 4U

/**
 * @brief [en] What the caller reads after a successful run.
 * @brief [zh] 运行成功后调用方要读的东西。
 * @since 0.1.0
 */
typedef struct kat_blob_view {
    /**
     * @brief [en] First element of the last node's output slot, inside the arena.
     * @brief [zh] 最后一个节点输出槽的首元素，位于 arena 内。
     */
    const float *out;
    /**
     * @brief [en] Element count of that slot.
     * @brief [zh] 该槽的元素个数。
     */
    uint32_t out_len;
    /**
     * @brief [en] Floats the executor's own layout actually needed, i.e. the first-fit
     *        reuse high-water mark. Reported so a caller can size the arena from the
     *        graph instead of trusting a number written in a document.
     * @brief [zh] 执行器自己排出的布局真正需要的 float 个数，即首次适配复用的高水位。
     *        报出来是为了让调用方能按图算 arena 大小，而不是相信文档里的数字。
     */
    uint32_t arena_floats;
    /**
     * @brief [en] Every graph output, in node order, for graphs with more than one (`h'` and `c'`
     *        of an LSTM step). `out`/`out_len` remain the first one, so a single-output caller
     *        reads exactly what it read before.
     * @brief [zh] 图的所有输出，按节点顺序，供有多个输出的图使用（一步 LSTM 的 `h'` 与 `c'`）。
     *        `out`/`out_len` 仍是第一个，于是单输出的调用方读到的与以前完全相同。
     */
    const float *outs[KAT_BLOB_MAX_OUTPUTS];
    /**
     * @brief [en] Element count of each entry in `outs`.
     * @brief [zh] `outs` 每个条目的元素个数。
     */
    uint32_t out_lens[KAT_BLOB_MAX_OUTPUTS];
    /**
     * @brief [en] How many entries of `outs` are meaningful.
     * @brief [zh] `outs` 中有多少条是有意义的。
     */
    uint32_t out_count;
} kat_blob_view;

/**
 * @brief [en] Parse and execute a v2 graph blob.
 * @brief [zh] 解析并执行一份 v2 图 blob。
 * @param bytes [en] Blob bytes; must stay alive for the duration of the call.
 * @param bytes [zh] blob 字节；调用期间必须保持有效。
 * @param byte_len [en] Length of `bytes`.
 * @param byte_len [zh] `bytes` 的长度。
 * @param input [en] Data for the input slot, or NULL when the graph has no `input` node.
 * @param input [zh] 输入槽的数据；图里没有 `input` 节点时为 NULL。
 * @param input_len [en] Element count of `input`; must equal the input slot's extent.
 * @param input_len [zh] `input` 的元素个数；必须等于输入槽的容量。
 * @param arena [en] Scratch for every runtime slot. The size it needs is the
 *              first-fit high-water mark of the slots' live ranges (not the sum of
 *              their extents: a slot is reused once the node that last reads it has
 *              run), and `KAT_BLOB_ERR_ARENA` is returned when it is short.
 * @param arena [zh] 所有运行期槽的临时空间。所需大小是各槽活跃区间按首次适配排出的高水位
 *              （不是容量之和：最后一个读它的节点跑完之后这个槽就可以被复用），不够时返回
 *              `KAT_BLOB_ERR_ARENA`。
 * @param arena_len [en] Element count of `arena`.
 * @param arena_len [zh] `arena` 的元素个数。
 * @param workspace [en] Scratch for the operators themselves (rewound by each of them).
 * @param workspace [zh] 算子自身要的临时空间（每个算子返回前都会回退）。
 * @param view [en] Receives the output pointer and length; must not be NULL.
 * @param view [zh] 接收输出指针与长度；不得为 NULL。
 * @return KAT_BLOB_OK, or one of the KAT_BLOB_ERR_* codes, or a non-OK `infr_status`
 *         passed through from the operator that failed.
 * @note [en] Weights are read straight out of `bytes`: the slot payload is handed to
 *            `infr_tensor_init` as a writable pointer because the contract has no
 *            const form, and the L2 operators never write a filter. A constant slot is
 *            never a node's output, which is checked while walking the table.
 * @note [zh] 权重直接从 `bytes` 里读：槽的负载以可写指针交给 `infr_tensor_init`，因为契约
 *            没有 const 形式，而 L2 算子从不写滤波器。常量槽永不作为节点的输出，这一点在
 *            遍历槽表时就会检查。
 * @since 0.1.0
 */
int kat_blob_run(const unsigned char *bytes, uint32_t byte_len, const float *input, uint32_t input_len, float *arena,
                 uint32_t arena_len, infr_workspace *workspace, kat_blob_view *view);

/**
 * @brief [en] The same executor with **several** caller buffers: a v4 graph may read more than one
 *        runtime slot before it computes anything (an LSTM step reads `x`, `h` and `c`).
 * @brief [zh] 同一个执行器，但允许**多个**调用方缓冲区：v4 图可能在算出任何东西之前就读多个
 *        运行期槽（一步 LSTM 读 `x`、`h`、`c`）。
 * @param bytes [en] Blob bytes; v2, v3 or v4.
 * @param bytes [zh] blob 字节；v2、v3 或 v4。
 * @param byte_len [en] Length of `bytes`.
 * @param byte_len [zh] `bytes` 的长度。
 * @param inputs [en] One buffer per graph input, in **ascending slot index** order. A graph input is
 *             a runtime slot whose only writer is an `input` node, or which has no writer at all --
 *             the same rule `blobfmt.graph_inputs` uses on the Python side.
 * @param inputs [zh] 每个图输入一块缓冲区，顺序按**槽下标升序**。图输入指"唯一写者是 `input`
 *            节点"或"没有写者"的运行期槽——与 Python 侧 `blobfmt.graph_inputs` 同一条规则。
 * @param input_count [en] Length of `inputs`; must equal the graph's input count.
 * @param input_count [zh] `inputs` 的长度；必须等于图的输入个数。
 * @param input_lens [en] Element count of each buffer, checked against its slot.
 * @param input_lens [zh] 每块缓冲区的元素个数，与其槽核对。
 * @param arena [en] Scratch for every runtime slot, as above.
 * @param arena [zh] 所有运行期槽的临时空间，同上。
 * @param arena_len [en] Element count of `arena`.
 * @param arena_len [zh] `arena` 的元素个数。
 * @param workspace [en] Scratch for the operators themselves.
 * @param workspace [zh] 算子自身要的临时空间。
 * @param view [en] Receives every output; must not be NULL.
 * @param view [zh] 接收全部输出；不得为 NULL。
 * @return KAT_BLOB_OK, or one of the KAT_BLOB_ERR_* codes, or a non-OK `infr_status` from an
 *         operator.
 * @return [zh] KAT_BLOB_OK，或某个 KAT_BLOB_ERR_*，或算子返回的非 OK `infr_status`。
 * @note [en] `kat_blob_run` is this function with `input_count == 1`; keeping the narrow spelling
 *            is what lets every chain written before v4 keep its call site.
 * @note [zh] `kat_blob_run` 就是 `input_count == 1` 的本函数；保留那个窄写法，才让 v4 之前写下的
 *            每条链都不用改调用点。
 * @since 0.1.0
 */
int kat_blob_run_multi(const unsigned char *bytes, uint32_t byte_len, const float *const *inputs,
                       uint32_t input_count, const uint32_t *input_lens, float *arena, uint32_t arena_len,
                       infr_workspace *workspace, kat_blob_view *view);

/**
 * @brief [en] Run a **v3** blob whose only operator is `input -> conv2d -> output`, all int8.
 * @brief [zh] 跑一张 **v3** blob，唯一算子是 `input -> conv2d -> output`、全 int8。
 * @param bytes [en] The blob's bytes; must be version 3.
 * @param bytes [zh] blob 的字节；必须是版本 3。
 * @param input [en] The activation bytes, element count matching the input slot.
 * @param input [zh] 激活字节，元素数须与输入槽一致。
 * @param arena [en] Byte-addressed scratch. An int8 slot is one byte per element, so this is
 *            sized in bytes and only has to hold the output slot: the weights and the bias are
 *            constants inside the blob's own image.
 * @param arena [zh] 按字节寻址的临时空间。int8 槽每元素一字节，所以这里按字节定尺寸，且只需要
 *            装下输出槽——权重与偏置是常量，住在 blob 自己的映像里。
 * @param out [en] Receives the output slot's bytes.
 * @param out [zh] 接收输出槽的字节。
 * @return KAT_BLOB_OK, or one of the negative codes above naming the stage that refused.
 * @note [en] A separate entry point rather than a branch inside `kat_blob_run`, for the same
 *            reason the C++ twin has a separate reader: the fp32 executor accounts for its arena
 *            in floats, and an int8 arena is bytes. Two accounting systems in one function would
 *            mean one of them is wrong on some path.
 * @note [zh] 单独一个入口，而不是在 `kat_blob_run` 里加分支，理由与 C++ 那份单独一个读取器
 *            相同：fp32 执行器按 float 记账，而 int8 的 arena 是字节。两套记账塞进一个函数，
 *            总有一条路径会算错。
 * @since 0.1.0
 */
/* Diagnostic: the node index the int8 runner was executing when it refused. */
extern int kat_i8_last_node;

int kat_blob_run_i8(const unsigned char *bytes, uint32_t byte_len, const int8_t *input, uint32_t input_len,
                    unsigned char *arena, uint32_t arena_len, infr_workspace *workspace, int8_t *out, uint32_t out_len);

#ifdef __cplusplus
}
#endif
