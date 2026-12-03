// Conan::ImportStart
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/activation.h>
#include <infinfer/runtime/state.h>
#include <infinfer/runtime/workspace.h>
// Conan::ImportEnd

// C linkage, because this header is included from C and from the C++ core.
// 见 kernel.h 的说明：头文件自带保护，树内与装机两种消费方式一致。
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * @ingroup group_runtime
 * @file graph_exec.h
 *
 * @brief [en] A graph object: slots with element counts, nodes in execution order, and one of three
 *            modes (`EVAL`, `GRAD`, `STEP`) that decides which memory legs are needed.
 * @brief [zh] 图对象：带元素数的槽 + 按执行顺序排列的节点，以及三种模式（`EVAL`、`GRAD`、
 *            `STEP`）之一——模式决定需要哪几条内存腿。
 * @note [en] Why the library owns this object rather than every consumer: the reverse order is
 *            information the graph already has (the node list **is** the order), and re-deriving it
 *            per consumer is how a gradient ends up accumulated into the wrong buffer -- a failure
 *            that produces plausible numbers instead of a crash.
 * @note [zh] 为什么这个对象归库、而不是每个消费者自己写：反向序是图本来就有的信息（节点表**就是**
 *            那个顺序），而让每个消费者各推一遍，正是"梯度累积进错的缓冲"这条失败的来路——它产出
 *            看起来合理的数字，而不是崩溃。
 * @note [en] What a mode changes here is the **memory model**, not a flag: `EVAL` takes every
 *            non-parameter slot from the reusable leg and refuses `backward`; `GRAD` takes them from
 *            the retain leg, which is what lets a reverse body read a forward value later.
 * @note [zh] 模式在这里改变的是**内存模型**，不是一个标志位：`EVAL` 的非参数槽全部取自复用腿，并
 *            拒绝 `backward`；`GRAD` 取自保留腿——那才是反向体稍后能读到前向值的原因。
 * @note [en] Node kinds, by name: an **elementwise** op (the registry's `relu`/`exp`/`sigmoid`/
 *            `tanh`/`rsqrt`/`copy`/`add`/`mul`/`shift`/`scale`) has one or two inputs and writes one
 *            output; `fc` is one dot product per call, so the graph loops over rows and needs the
 *            slot extents; `sum` reduces its input to one element. Everything else is refused, and
 *            so is a node whose reverse has no registered body -- refused rather than skipped,
 *            because a skipped node is a gradient that stops propagating.
 * @note [zh] 节点种类按名字分：**逐元素**算子（注册表里的 `relu`/`exp`/`sigmoid`/`tanh`/`rsqrt`/
 *            `copy`/`add`/`mul`/`shift`/`scale`）一到两个输入、一个输出；`fc` 每次调用一个点积，
 *            所以图自己按行循环、需要槽的行列数；`sum` 把输入归约成一个元素。其它一律拒绝，反向体
 *            没有注册的节点也拒绝而不是跳过——被跳过的节点等于梯度停止传播。
 * @note [en] Why `fc` and `sum` reverse inside this file rather than in a kernel: the kernel contract
 *            has no shape, and both reverses need one -- `fc` needs `(M, N, K)` to place each partial,
 *            `sum` needs the input's extent to broadcast into it. The claim that they are correct is
 *            not this comment: it is the finite-difference case that reads `grad[first]`.
 * @note [zh] 为什么 `fc` 与 `sum` 的反向写在本文件里、而不是一个内核里：内核契约里没有形状，而这两个
 *            反向都需要——`fc` 要 `(M, N, K)` 才知道每个偏导落在哪，`sum` 要知道输入多大才能广播进去。
 *            它们正确的依据不是这段注释，而是读 `grad[first]` 的那个有限差分用例。
 * @since 0.1.0
 */

/**
 * @brief [en] Execution mode; selects which legs a graph may allocate from.
 * @brief [zh] 执行模式；决定图可以从哪几条腿分配。
 * @since 0.1.0
 */
typedef enum infr_graph_mode { /* NOLINT(performance-enum-size): C ABI enum in a header that must parse as C99, where a fixed narrower base type cannot be written; the note above `infr_status` in kernel.h has the whole reason. */
                               /**
     * @brief [en] Forward only; non-parameter slots come from the reusable leg and `backward` is
     *            refused.
     * @brief [zh] 只做前向；非参数槽取自复用腿，`backward` 被拒绝。
     */
                               INFR_GRAPH_EVAL = 0,
                               /**
     * @brief [en] Forward plus reverse; non-parameter slots come from the retain leg and a second
     *            buffer per slot holds the gradient.
     * @brief [zh] 前向加反向；非参数槽取自保留腿，每个槽另有一块缓冲保存梯度。
     */
                               INFR_GRAPH_GRAD = 1,
                               /**
     * @brief [en] Same memory model as `INFR_GRAPH_GRAD`; declared for the parameter update that
     *            consumes the gradients, which this version does not perform.
     * @brief [zh] 与 `INFR_GRAPH_GRAD` 同一内存模型；为消费这些梯度的参数更新预留，本版本不做该更新。
     */
                               INFR_GRAPH_STEP = 2
} infr_graph_mode;

/**
 * @brief [en] Upper bound on slots per graph, so the object needs no heap.
 * @brief [zh] 每张图的槽数上限，使该对象不需要堆。
 * @note [en] A macro rather than an enumerator: this header is the C ABI and has to stay includable
 *            from C99, where an array bound must be a constant expression. `INFR_TENSOR_MAX_RANK`
 *            settled the same question the same way.
 * @note [zh] 用宏而不是枚举常量：本头是 C ABI，必须能被 C99 include，而数组边界在那里必须是常量
 *            表达式。`INFR_TENSOR_MAX_RANK` 用同样的方式回答过同一个问题。
 * @since 0.1.0
 */
#define INFR_GRAPH_MAX_SLOTS 16U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Upper bound on nodes per graph, so the object needs no heap.
 * @brief [zh] 每张图的节点数上限，使该对象不需要堆。
 * @since 0.1.0
 */
#define INFR_GRAPH_MAX_NODES 16U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] One slot: an element count and whether it holds a parameter.
 * @brief [zh] 一个槽：一个元素数，以及它是否保存参数。
 * @note [en] A parameter slot is allocated from the persist leg and survives every pass; the others
 *            are per-graph working values. The whole distinction exists so a budget can say how much
 *            of the RAM is parameters and how much is activation.
 * @note [zh] 参数槽从持久腿分配，跨每次 pass 存活；其余是图内的工作值。这个区分的全部理由是让预算
 *            能说清"多少 RAM 是参数、多少是激活"。
 * @since 0.1.0
 */
typedef struct infr_graph_slot {
    /**
     * @brief [en] Element count of the slot's buffer (floats, this version).
     * @brief [zh] 该槽缓冲的元素数（本版本为 float）。
     */
    uint32_t elem_count;
    /**
     * @brief [en] Rows, for a slot a matmul reads or writes; 0 means "1-D".
     * @brief [zh] 行数，仅对矩阵乘读写到的槽有意义；0 表示"一维"。
     */
    uint32_t rows;
    /**
     * @brief [en] Columns; 0 means "1-D".
     * @brief [zh] 列数；0 表示"一维"。
     */
    uint32_t cols;
    /**
     * @brief [en] Nonzero when the slot holds a parameter.
     * @brief [zh] 非零表示该槽保存参数。
     */
    uint8_t is_parameter;
    /**
     * @brief [en] The element type, or `0` for "written before this member existed".
     * @brief [zh] 元素类型；`0` 表示"这个成员还没存在时写下的槽"。
     * @note [en] `INFR_DTYPE_F32` is `1`, not `0`, so a zero-initialised slot from a caller that
     *            predates this member cannot be read as a valid dtype by accident. It is read as
     *            f32 instead, because every graph written then was f32 -- and that is stated here
     *            rather than assumed at each use: **`0` is a migration, not a type**.
     * @note [zh] `INFR_DTYPE_F32` 的值是 `1` 而不是 `0`，所以"这个成员还不存在时"零初始化的槽不会
     *            被误读成一个合法 dtype。它被读成 f32，因为那个时候写下的每张图都是 f32——这一点写在
     *            这里而不是在每个使用点上各自假定：**`0` 是一次迁移，不是一个类型**。
     * @since 0.1.0
     */
    infr_dtype dtype;
    /**
     * @brief [en] The slot's quantisation record; `kind == INFR_QUANT_NONE` for a float slot.
     * @brief [zh] 该槽的量化记录；浮点槽是 `kind == INFR_QUANT_NONE`。
     * @note [en] Embedded rather than pointed at: a slot's record is read on every dispatch, and a
     *            pointer would be a second thing to keep alive across `infr_graph_init`. The record
     *            is 48 bytes, and the channel arrays it points at stay the caller's.
     * @note [zh] 内嵌而不是指向：每次派发都要读这个记录，而指针会变成 `infr_graph_init` 之后还要
     *            存活的第二样东西。记录本身 48 字节，它指向的逐通道数组仍归调用方。
     * @since 0.1.0
     */
    infr_quant quant;
} infr_graph_slot;

/**
 * @brief [en] One node: a registry kernel name plus the slot ids it reads and writes.
 * @brief [zh] 一个节点：一个注册表内核名，加上它读写的槽 id。
 * @note [en] The arrays are owned by the caller and must outlive the graph.
 * @note [zh] 数组归调用方所有，且必须比图活得久。
 * @since 0.1.0
 */
typedef struct infr_graph_node {
    /**
     * @brief [en] Kernel name as registered (`relu`, `exp`, `sigmoid`, ...).
     * @brief [zh] 注册表里的内核名（`relu`、`exp`、`sigmoid` 等）。
     */
    const char *op;
    /**
     * @brief [en] Slot ids this node reads.
     * @brief [zh] 本节点读的槽 id。
     */
    const uint32_t *inputs;
    /**
     * @brief [en] Number of input slots; this version accepts exactly 1.
     * @brief [zh] 输入槽个数；本版本只接受 1。
     */
    uint32_t input_count;
    /**
     * @brief [en] Slot ids this node writes; exactly 1 in this version.
     * @brief [zh] 本节点写的槽 id；本版本恰好 1 个。
     */
    const uint32_t *outputs;
    /**
     * @brief [en] Number of output slots; this version accepts exactly 1.
     * @brief [zh] 输出槽个数；本版本只接受 1。
     */
    uint32_t output_count;
} infr_graph_node;

/**
 * @brief [en] A graph bound to three legs and the caller's slot/node tables.
 * @brief [zh] 绑定到三条腿与调用方槽/节点表的图。
 * @note [en] Treat the fields as read-only; they exist because the object has no heap, not as an
 *            interface.
 * @note [zh] 字段请视为只读：它们存在是因为该对象不碰堆，而不是因为它们是对外接口。
 * @since 0.1.0
 */
typedef struct infr_graph {
    /**
     * @brief [en] Mode this graph was built for.
     * @brief [zh] 本图建立时使用的模式。
     */
    infr_graph_mode mode;
    /**
     * @brief [en] Caller-owned slot table.
     * @brief [zh] 调用方拥有的槽表。
     */
    const infr_graph_slot *slots;
    /**
     * @brief [en] Number of slots in use.
     * @brief [zh] 实际使用的槽数。
     */
    uint32_t slot_count;
    /**
     * @brief [en] Caller-owned node table, already in execution order.
     * @brief [zh] 调用方拥有的节点表，已按执行顺序排列。
     */
    const infr_graph_node *nodes;
    /**
     * @brief [en] Number of nodes in use.
     * @brief [zh] 实际使用的节点数。
     */
    uint32_t node_count;
    /**
     * @brief [en] Per-slot forward buffers (null until `init` succeeds).
     * @brief [zh] 每个槽的前向缓冲（`init` 成功之前为空）。
     */
    void *data[INFR_GRAPH_MAX_SLOTS];
    /**
     * @brief [en] Per-slot gradient buffers; null in `EVAL`.
     * @brief [zh] 每个槽的梯度缓冲；`EVAL` 下为空。
     */
    void *grad[INFR_GRAPH_MAX_SLOTS];
    /**
     * @brief [en] The reusable leg, when the mode has one.
     * @brief [zh] 复用腿（模式用到时）。
     */
    infr_workspace *workspace;
    /**
     * @brief [en] The retain leg, when the mode has one.
     * @brief [zh] 保留腿（模式用到时）。
     */
    infr_activation_region *activation;
    /**
     * @brief [en] The persist leg, when the graph has parameters.
     * @brief [zh] 持久腿（图有参数时）。
     */
    infr_state_region *state;
    /**
     * @brief [en] One scratch buffer as wide as the widest slot; null in `EVAL`.
     * @brief [zh] 一块与最宽槽等宽的临时缓冲；`EVAL` 下为空。
     */
    void *scratch;
    /**
     * @brief [en] Element count of `scratch`.
     * @brief [zh] `scratch` 的元素数。
     */
    uint32_t scratch_count;
} infr_graph;

/**
 * @brief [en] Bind a graph to its slot/node tables and allocate every buffer from the legs.
 * @brief [zh] 把图绑定到槽/节点表，并从各条腿分配全部缓冲。
 * @param graph [en] Graph to build; must not be null.
 * @param graph [zh] 要建立的图；不得为空。
 * @param mode [en] `EVAL` takes every non-parameter slot from `workspace` and allocates no gradient
 *        buffer; `GRAD`/`STEP` take them from `activation` and allocate one gradient buffer each.
 * @param mode [zh] `EVAL` 的非参数槽全部取自 `workspace`，不分配梯度缓冲；`GRAD`/`STEP` 取自
 *        `activation`，每槽再分配一块梯度缓冲。
 * @param slots [en] Slot table; must not be null and must outlive the graph.
 * @param slots [zh] 槽表；不得为空，且必须比图活得久。
 * @param slot_count [en] Slots in use, 1..`INFR_GRAPH_MAX_SLOTS`.
 * @param slot_count [zh] 使用的槽数，1..`INFR_GRAPH_MAX_SLOTS`。
 * @param nodes [en] Node table, already in execution order; must outlive the graph.
 * @param nodes [zh] 节点表，已按执行顺序排列；必须比图活得久。
 * @param node_count [en] Nodes in use, 1..`INFR_GRAPH_MAX_NODES`.
 * @param node_count [zh] 使用的节点数，1..`INFR_GRAPH_MAX_NODES`。
 * @param workspace [en] Reusable leg; required by `EVAL`, may be null otherwise.
 * @param workspace [zh] 复用腿；`EVAL` 必需，其余模式可为空。
 * @param activation [en] Retain leg; required by `GRAD`/`STEP`, may be null otherwise.
 * @param activation [zh] 保留腿；`GRAD`/`STEP` 必需，其余模式可为空。
 * @param state [en] Persist leg; required when any slot is a parameter, may be null otherwise.
 * @param state [zh] 持久腿；有参数槽时必需，否则可为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null/out-of-range table, a node that
 *         reads a slot no earlier node wrote, a slot written twice, a mode whose leg is missing, or
 *         a node whose input and output element counts differ;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when a leg cannot hold a slot;
 *         `INFR_ERR_UNSUPPORTED` for a node shape this version does not accept.
 * @return [zh] `INFR_OK`；表为空或越界、节点读了没有更早节点写过的槽、槽被写两次、模式缺腿、或
 *         节点输入与输出的元素数不同时 `INFR_ERR_INVALID_ARGUMENT`；某条腿装不下某槽时
 *         `INFR_ERR_BUFFER_TOO_SMALL`；节点形状本版本不接受时 `INFR_ERR_UNSUPPORTED`。
 * @since 0.1.0
 */
infr_status infr_graph_init(infr_graph *graph, infr_graph_mode mode, const infr_graph_slot *slots, uint32_t slot_count,
                            const infr_graph_node *nodes, uint32_t node_count, infr_workspace *workspace,
                            infr_activation_region *activation, infr_state_region *state);

/**
 * @brief [en] Address of a slot's forward buffer, or null for an out-of-range slot.
 * @brief [zh] 某槽前向缓冲的地址；槽 id 越界时为空。
 * @param graph [en] Graph to read; null yields null.
 * @param graph [zh] 要读取的图；为空时返回空指针。
 * @param slot [en] Slot id.
 * @param slot [zh] 槽 id。
 * @return [en] The buffer, which stays valid for the graph's lifetime.
 * @return [zh] 该缓冲，在图的生命周期内有效。
 * @since 0.1.0
 */
void *infr_graph_slot_data(const infr_graph *graph, uint32_t slot);

/**
 * @brief [en] Address of a slot's gradient buffer, or null in `EVAL` or for an out-of-range slot.
 * @brief [zh] 某槽梯度缓冲的地址；`EVAL` 下或槽 id 越界时为空。
 * @param graph [en] Graph to read; null yields null.
 * @param graph [zh] 要读取的图；为空时返回空指针。
 * @param slot [en] Slot id.
 * @param slot [zh] 槽 id。
 * @return [en] The gradient buffer, or null.
 * @return [zh] 梯度缓冲，或空指针。
 * @since 0.1.0
 */
void *infr_graph_grad_data(const infr_graph *graph, uint32_t slot);

/**
 * @brief [en] Run the nodes in order; dispatch is by name through the kernel registry.
 * @brief [zh] 按顺序执行节点；派发按名字走内核注册表。
 * @param graph [en] Graph to run; must not be null.
 * @param graph [zh] 要执行的图；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null or uninitialised graph;
 *         `INFR_ERR_UNSUPPORTED` when a node's kernel is not registered.
 * @return [zh] `INFR_OK`；图为空或未初始化时 `INFR_ERR_INVALID_ARGUMENT`；节点的内核没注册时
 *         `INFR_ERR_UNSUPPORTED`。
 * @since 0.1.0
 */
infr_status infr_graph_forward(infr_graph *graph);

/**
 * @brief [en] One SGD step over the parameter slots: `p -= learning_rate * grad[p]`.
 * @brief [zh] 对参数槽走一步 SGD：`p -= learning_rate * grad[p]`。
 * @param graph [en] Graph whose parameters to update; must not be null.
 * @param graph [zh] 要更新其参数的图；不得为空。
 * @param learning_rate [en] Step size; must be finite and positive.
 * @param learning_rate [zh] 步长；必须是有限正数。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` in `EVAL` (no gradients exist);
 *         `INFR_ERR_INVALID_ARGUMENT` for a null graph or a non-positive/non-finite rate.
 * @return [zh] `INFR_OK`；`EVAL` 下 `INFR_ERR_UNSUPPORTED`（没有梯度）；图为空或步长非正、非有限时
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Only parameter slots move. A graph with no parameters is not an error -- it is a graph
 *            with nothing to learn, and saying so with `INFR_OK` would hide a caller that forgot to
 *            mark them.
 * @note [zh] 只有参数槽会被更新。没有参数的图不是错误——它只是没有任何可学的东西；用 `INFR_OK`
 *            蒙过去会掩盖"调用方忘了标记参数"这件事。
 * @since 0.1.0
 */
infr_status infr_graph_step(infr_graph *graph, float learning_rate);

/**
 * @brief [en] Propagate `grad[last]` backwards through the nodes and leave it in `grad[first]`.
 * @brief [zh] 把 `grad[last]` 沿节点表反向传播，最终留在 `grad[first]` 上。
 * @param graph [en] Graph to differentiate; must not be null.
 * @param graph [zh] 要求导的图；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` in `EVAL` mode (it has no gradient buffers) or
 *         when a node's reverse body is not registered; `INFR_ERR_INVALID_ARGUMENT` for a null or
 *         uninitialised graph.
 * @return [zh] `INFR_OK`；`EVAL` 模式（没有梯度缓冲）或某节点的反向体未注册时
 *         `INFR_ERR_UNSUPPORTED`；图为空或未初始化时 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] The caller seeds `grad[last]` before the call and reads `grad[first]` after it: the
 *            chain has one input by construction, so those two slots are the only boundary.
 * @note [zh] 调用方在调用前写入 `grad[last]`，调用后读 `grad[first]`：本版本的链只有一个输入，
 *            所以那两个槽就是全部的边界。
 * @note [en] Every gradient is **zeroed first**, then contributions accumulate -- except the seed
 *            slot, which is what the caller wrote and what the pass starts from. A slot read by two
 *            nodes receives the sum of its partials, which is the whole difference between "a graph"
 *            and "a chain of independent operator tests".
 * @note [zh] 所有梯度**先清零**再累加——**种子槽除外**：那是调用方写的、也是这一趟的起点。被两个
 *            节点读的槽收到的是偏导之和，这正是"一张图"与"一串互不相干的算子测试"的全部差别。
 * @since 0.1.0
 */
infr_status infr_graph_backward(infr_graph *graph);

#ifdef __cplusplus
}
#endif
