// Conan::ImportStart
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/activation.h>
#include <infinfer/runtime/state.h>
#include <infinfer/runtime/tensor.h>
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
 * @brief [en] A graph object: slots with element counts, nodes in execution
 * order, and one of three modes (`EVAL`, `GRAD`, `STEP`) that decides which
 * memory legs are needed.
 * @brief [zh] 图对象：带元素数的槽 +
 * 按执行顺序排列的节点，以及三种模式（`EVAL`、`GRAD`、
 *            `STEP`）之一——模式决定需要哪几条内存腿。
 * @note [en] Why the library owns this object rather than every consumer: the
 * reverse order is information the graph already has (the node list **is** the
 * order), and re-deriving it per consumer is how a gradient ends up accumulated
 * into the wrong buffer -- a failure that produces plausible numbers instead of
 * a crash.
 * @note [zh]
 * 为什么这个对象归库、而不是每个消费者自己写：反向序是图本来就有的信息（节点表**就是**
 *            那个顺序），而让每个消费者各推一遍，正是"梯度累积进错的缓冲"这条失败的来路——它产出
 *            看起来合理的数字，而不是崩溃。
 * @note [en] What a mode changes here is the **memory model**, not a flag:
 * `EVAL` takes every non-parameter slot from the reusable leg and refuses
 * `backward`; `GRAD` takes them from the retain leg, which is what lets a
 * reverse body read a forward value later.
 * @note [zh] 模式在这里改变的是**内存模型**，不是一个标志位：`EVAL`
 * 的非参数槽全部取自复用腿，并 拒绝 `backward`；`GRAD`
 * 取自保留腿——那才是反向体稍后能读到前向值的原因。
 * @note [en] Node kinds, by name: an **elementwise** op (the registry's
 * `relu`/`exp`/`sigmoid`/ `tanh`/`rsqrt`/`copy`/`add`/`mul`/`shift`/`scale`)
 * has one or two inputs and writes one output; `fc` is one dot product per
 * call, so the graph loops over rows and needs the slot extents; `sum` reduces
 * its input to one element. Everything else is refused, and so is a node whose
 * reverse has no registered body -- refused rather than skipped, because a
 * skipped node is a gradient that stops propagating.
 * @note [zh] 节点种类按名字分：**逐元素**算子（注册表里的
 * `relu`/`exp`/`sigmoid`/`tanh`/`rsqrt`/
 *            `copy`/`add`/`mul`/`shift`/`scale`）一到两个输入、一个输出；`fc`
 * 每次调用一个点积， 所以图自己按行循环、需要槽的行列数；`sum`
 * 把输入归约成一个元素。其它一律拒绝，反向体
 *            没有注册的节点也拒绝而不是跳过——被跳过的节点等于梯度停止传播。
 * @note [en] Why `fc` and `sum` reverse inside this file rather than in a
 * kernel: the kernel contract has no shape, and both reverses need one -- `fc`
 * needs `(M, N, K)` to place each partial, `sum` needs the input's extent to
 * broadcast into it. The claim that they are correct is not this comment: it is
 * the finite-difference case that reads `grad[first]`.
 * @note [zh] 为什么 `fc` 与 `sum`
 * 的反向写在本文件里、而不是一个内核里：内核契约里没有形状，而这两个
 *            反向都需要——`fc` 要 `(M, N, K)` 才知道每个偏导落在哪，`sum`
 * 要知道输入多大才能广播进去。 它们正确的依据不是这段注释，而是读 `grad[first]`
 * 的那个有限差分用例。
 * @note [en] Claim `on-device-adaptation` (L2), pinned by `k7_adapt` (KAT chain `k7`).
 * @note [zh] 主张 `on-device-adaptation`（L2），由 `k7_adapt`（KAT 链 `k7`）钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] Execution mode; selects which legs a graph may allocate from.
 * @brief [zh] 执行模式；决定图可以从哪几条腿分配。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_graph_mode { /* NOLINT(performance-enum-size): C ABI enum in a
                                  header that must parse as C99, where a fixed
                                  narrower base type cannot be written; the note
                                  above `infr_status` in kernel.h has the whole
                                  reason. */
                               /**
                                * @brief [en] Forward only; non-parameter slots
                                * come from the reusable leg and `backward` is
                                *            refused.
                                * @brief [zh]
                                * 只做前向；非参数槽取自复用腿，`backward`
                                * 被拒绝。
                                */
                               INFR_GRAPH_EVAL = 0,
                               /**
                                * @brief [en] Forward plus reverse;
                                * non-parameter slots come from the retain leg
                                * and a second buffer per slot holds the
                                * gradient.
                                * @brief [zh]
                                * 前向加反向；非参数槽取自保留腿，每个槽另有一块缓冲保存梯度。
                                */
                               INFR_GRAPH_GRAD = 1,
                               /**
                                * @brief [en] Same memory model as
                                * `INFR_GRAPH_GRAD`; the mode that says "this
                                * graph is here to be trained", so a caller can
                                * declare the intent where the memory is chosen.
                                * @brief [zh] 与 `INFR_GRAPH_GRAD`
                                * 同一内存模型；这个模式的意思是“这张图是拿来训的”，
                                *            让调用方在选内存的地方就把意图写下来。
                                * @note [en] The update itself is
                                * `infr_graph_step`, which also works on a
                                * `GRAD` graph: a mode is a memory decision, and
                                * requiring a second one to call the step added
                                * a way to be wrong without adding a way to be
                                * right.
                                * @note [zh] 更新本身是 `infr_graph_step`，它在
                                * `GRAD` 图上也能用：模式是**内存**决定，
                                *            再要求一个模式才能调
                                * step，只会多一种写错的方式，不会多一种写对的方式。
                                * @since 0.1.0
                                */
                               INFR_GRAPH_STEP = 2
} infr_graph_mode;

/**
 * @brief [en] Upper bound on slots per graph, so the object needs no heap.
 * @brief [zh] 每张图的槽数上限，使该对象不需要堆。
 * @note [en] A macro rather than an enumerator: this header is the C ABI and
 * has to stay includable from C99, where an array bound must be a constant
 * expression. `INFR_TENSOR_MAX_RANK` settled the same question the same way.
 * @note [zh] 用宏而不是枚举常量：本头是 C ABI，必须能被 C99
 * include，而数组边界在那里必须是常量 表达式。`INFR_TENSOR_MAX_RANK`
 * 用同样的方式回答过同一个问题。
 * @since 0.1.0
 */
/*
 * The default is a size that admits a **real** model, not a test graph. At 16 the executor could
 * hold a fixture and refused every imported network: `detector.blob` alone declares 65 slots, so
 * `infr_graph_init` answered INVALID_ARGUMENT and the whole "run the file you wrote" path stopped
 * there. A build that must keep the object small defines its own -- the cost is three arrays of
 * eight or nine bytes per slot, so 256 costs about 2 KiB per graph object and 16 costs 144 B.
 *
 * 默认值取的是**真实模型**放得下的规模，而不是夹具的规模。取 16 时执行器装得下一张测试图，却拒收
 * 每一个导入来的网络：光 `detector.blob` 就声明了 65 个槽，于是 `infr_graph_init` 答
 * INVALID_ARGUMENT，"跑你自己写出来的文件"这条路就断在这里。需要把对象压小的构建自己定义——
 * 代价是每槽三个数组、八九个字节，所以 256 大约每个图对象 2 KiB，16 是 144 B。
 */
#ifndef INFR_GRAPH_MAX_SLOTS
#define INFR_GRAPH_MAX_SLOTS 256U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */
#endif

/**
 * @brief [en] Upper bound on nodes per graph, so the object needs no heap.
 * @brief [zh] 每张图的节点数上限，使该对象不需要堆。
 * @since 0.1.0
 */
/*
 * Same argument as `INFR_GRAPH_MAX_SLOTS`: 16 admits a fixture and refuses every imported network
 * (`detector.blob` has 50 nodes), and the node array is supplied by the caller, so the only cost
 * here is the cap itself. A build that must stay small defines its own.
 *
 * 与 `INFR_GRAPH_MAX_SLOTS` 同一个道理：16 装得下夹具、拒收每一个导入来的网络（`detector.blob`
 * 有 50 个节点），而节点数组是调用方给的，所以这里的代价只有这个上限本身。需要小对象的构建自己定义。
 */
#ifndef INFR_GRAPH_MAX_NODES
#define INFR_GRAPH_MAX_NODES 256U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */
#endif

/**
 * @brief [en] One slot: an element count and whether it holds a parameter.
 * @brief [zh] 一个槽：一个元素数，以及它是否保存参数。
 * @note [en] A parameter slot is allocated from the persist leg and survives
 * every pass; the others are per-graph working values. The whole distinction
 * exists so a budget can say how much of the RAM is parameters and how much is
 * activation.
 * @note [zh] 参数槽从持久腿分配，跨每次 pass
 * 存活；其余是图内的工作值。这个区分的全部理由是让预算 能说清"多少 RAM
 * 是参数、多少是激活"。
 * @since 0.1.0
 * @exporter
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
   * @brief [en] The element type, or `0` for "written before this member
   * existed".
   * @brief [zh] 元素类型；`0` 表示"这个成员还没存在时写下的槽"。
   * @note [en] `INFR_DTYPE_F32` is `1`, not `0`, so a zero-initialised slot
   * from a caller that predates this member cannot be read as a valid dtype by
   * accident. It is read as f32 instead, because every graph written then was
   * f32 -- and that is stated here rather than assumed at each use: **`0` is a
   * migration, not a type**.
   * @note [zh] `INFR_DTYPE_F32` 的值是 `1` 而不是
   * `0`，所以"这个成员还不存在时"零初始化的槽不会 被误读成一个合法
   * dtype。它被读成 f32，因为那个时候写下的每张图都是 f32——这一点写在
   *            这里而不是在每个使用点上各自假定：**`0`
   * 是一次迁移，不是一个类型**。
   * @since 0.1.0
   */
    infr_dtype dtype;
    /**
   * @brief [en] The slot's quantisation record; `kind == INFR_QUANT_NONE` for a
   * float slot.
   * @brief [zh] 该槽的量化记录；浮点槽是 `kind == INFR_QUANT_NONE`。
   * @note [en] Embedded rather than pointed at: a slot's record is read on
   * every dispatch, and a pointer would be a second thing to keep alive across
   * `infr_graph_init`. The record is 48 bytes, and the channel arrays it points
   * at stay the caller's.
   * @note [zh] 内嵌而不是指向：每次派发都要读这个记录，而指针会变成
   * `infr_graph_init` 之后还要 存活的第二样东西。记录本身 48
   * 字节，它指向的逐通道数组仍归调用方。
   * @since 0.1.0
   */
    infr_quant quant;
    /**
   * @brief [en] The slot's shape; `rank == 0` means "the caller described none".
   * @brief [zh] 该槽的形状；`rank == 0` 表示"调用方没有描述形状"。
   * @note [en] This completes a truncation rather than inventing geometry: the blob already stores
   * a rank and its dims per slot, and `rows`/`cols` are only enough for the operators that existed
   * before a node could carry parameters. Read exactly like `dtype`'s zero: **`rank == 0` is a
   * migration, not a shape** -- such a slot is read as `rows` x `cols` when both are non-zero and
   * as a flat run of `elem_count` otherwise, which is what every graph written before this member
   * meant.
   * @note [zh] 这是**补全一处截断**，不是发明几何：blob 本来就按槽存了阶数与各维长度，而
   * `rows`/`cols` 只够那些"节点还不能带参数"之前就存在的算子用。读法与 `dtype` 的零值完全一样：
   * **`rank == 0` 是一次迁移，不是一个形状**——这种槽在 `rows`/`cols` 都非零时读作 `rows` x
   * `cols`，否则读作 `elem_count` 个元素的一维段，而这正是该成员存在之前写下的每张图的含义。
   * @since 0.1.0
   */
    infr_shape shape;
    /**
   * @brief [en] Nonzero when the slot's buffer must survive across calls; `0` means a
   *        per-pass working value.
   * @brief [zh] 非零表示该槽的缓冲必须跨调用保留；`0` 表示每趟的工作值。
   * @note [en] The `.infr` slot flag `persistent` reaches the graph here. `infr_graph_init`
   *       allocates such a slot from the state leg even though `is_parameter` stays zero, so
   *       a stateful cache is not mistaken for a trainable parameter. `0` is the migration
   *       value for every slot written before this member existed.
   * @note [zh] `.infr` 槽标志 `persistent` 在这里进入图。`infr_graph_init` 把这种槽从持久腿
   *       分配，即使 `is_parameter` 仍为 0，于是有状态缓存不会被当成可训练参数。`0` 是这个成员
   *       存在之前写下的每个槽的迁移值。
   * @since 0.1.0
   */
    uint8_t persistent;
    /**
     * @brief [en] Optional caller-owned payload pointer for a parameter bound from a v8
     *        external-weight declaration; null for ordinary slots.
     * @brief [zh] 可选的、由调用方拥有的参数载荷指针；只由外部权重绑定写入，普通槽为
     *       空。
     * @note [en] When non-null, `infr_graph_init` uses this pointer directly instead of
     *       allocating the slot from the state leg, and the constants-fill entry points skip
     *       writing it. Only `INFR_GRAPH_EVAL` accepts bound slots because `infr_graph_step`
     *       updates parameter buffers in place; the slot must be a parameter and the pointer
     *       must be aligned to `alignof(float)`. When every parameter slot is bound, the state
     *       region may be null. `0` (null) is the migration value for every slot written before
     *       this member existed.
     * @note [zh] 非空时 `infr_graph_init` 直接使用该指针、不从持久腿分配该槽，常量填充入
     *       口也跳过写入它。只有 `INFR_GRAPH_EVAL` 接受绑定槽，因为 `infr_graph_step` 会
     *       原地更新参数缓冲；该槽必须是参数槽，且指针必须按 `alignof(float)` 对齐。
     *       所有参数槽都绑定时，持久腿可以为空。该成员存在之前写下的每个槽，其迁移值为
     *       0（空）。
     * @since 0.1.0
     */
    const void *external_data;
} infr_graph_slot;

/**
 * @brief [en] One node: a registry kernel name plus the slot ids it reads and
 * writes.
 * @brief [zh] 一个节点：一个注册表内核名，加上它读写的槽 id。
 * @note [en] The arrays are owned by the caller and must outlive the graph.
 * @note [zh] 数组归调用方所有，且必须比图活得久。
 * @since 0.1.0
 * @exporter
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
    /**
   * @brief [en] Operator parameters, opaque here; `NULL` for the operators that need none.
   * @brief [zh] 算子参数，在此不透明；不需要参数的算子为 `NULL`。
   * @note [en] Why the type is `const void *`: the parameters belong to the **operator**, and the
   * kernel contract deliberately keeps shape out of a kernel's signature (a kernel's identity
   * already fixes its inner dimension). The graph is where geometry lives, so the graph carries
   * it, per operator, without this header having to know every operator's parameter type. It must
   * outlive the graph, like `inputs` and `outputs` do.
   * @note [zh] 为什么类型是 `const void *`：参数属于**算子**，而内核契约刻意不让形状进入内核签名
   * （内核的身份已经固定了它的内维）。形状住在图层，所以由图层按算子携带，本头文件不必知道每个
   * 算子的参数类型。它必须比图活得久，与 `inputs`/`outputs` 一样。
   * @since 0.1.0
   */
    const void *params;
} infr_graph_node;

/**
 * @brief [en] A graph bound to three legs and the caller's slot/node tables.
 * @brief [zh] 绑定到三条腿与调用方槽/节点表的图。
 * @note [en] Treat the fields as read-only; they exist because the object has
 * no heap, not as an interface.
 * @note [zh]
 * 字段请视为只读：它们存在是因为该对象不碰堆，而不是因为它们是对外接口。
 * @since 0.1.0
 * @exporter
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
   * @brief [en] Nonzero when the slot may be updated by `infr_graph_step`.
   * @brief [zh] 非零表示该槽可以被 `infr_graph_step` 更新。
   * @note [en] Set to 1 for every slot by `infr_graph_init`, so a caller that
   * never touches it gets the behaviour this library had before the mask
   * existed. It is separate from `infr_graph_slot.is_parameter` because they
   * answer different questions: the slot table says *what is allocated from the
   * persist leg*, which cannot change after `init`, while the mask says *what
   * this run is allowed to learn* -- and freezing a backbone is exactly the
   * case where a slot stays a parameter and stops being trainable. Folding the
   * two together would make freezing a re-initialisation.
   * @note [zh] `infr_graph_init` 把每个槽都填成
   * 1，所以从不碰它的调用方得到的是这张掩码存在 之前的行为。它和
   * `infr_graph_slot.is_parameter` 分开，因为两者回答不同的问题：
   *            槽表说的是**什么从持久腿分配**（`init`
   * 之后不可变），掩码说的是**这一次允许
   *            学什么**——而冻结主干的恰恰是“槽仍是参数、但不再可训”。把两者合一，等于让
   *            冻结变成一次重新初始化。
   * @since 0.1.0
   */
    uint8_t trainable[INFR_GRAPH_MAX_SLOTS];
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
 * @brief [en] Version stamped into one typed operator-attribute record.
 * @brief [zh] 写入单个类型化算子属性记录的版本号。
 * @since 0.1.0
 */
#define INFR_ATTR_RECORD_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Version stamped into a typed operator-attribute set.
 * @brief [zh] 写入类型化算子属性集合的版本号。
 * @since 0.1.0
 */
#define INFR_OP_ATTRS_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] One typed attribute value attached to a graph node through `params`.
 * @brief [zh] 通过 `params` 挂在图节点上的一个类型化属性值。
 * @note [en] `name` chooses the schema entry from `infr_attr_get_info`; `type`
 *       must match that entry. Numeric types carry an exact-size array in
 *       `data` (`element_count` elements, `data_bytes` bytes); `ACTIVATION` and
 *       `ENUM` carry a bounded NUL-terminated string whose terminator must lie
 *       inside `data_bytes`. All pointers are borrowed and must outlive the
 *       validation or handler call that reads them.
 * @note [zh] `name` 选择 `infr_attr_get_info` 中的 schema 条目，`type` 必须与
 *       该条目一致。数值类型在 `data` 中携带定长数组（`element_count` 个元素、
 *       `data_bytes` 字节）；`ACTIVATION` 与 `ENUM` 携带长度有界的 NUL 结尾字符串，
 *       终止符必须落在 `data_bytes` 范围内。所有指针都是借用的，必须比读取它们的
 *       校验或处理器调用活得更久。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_attr_record {
    /** @brief [en] Size of this structure in bytes. @brief [zh] 本结构的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Record contract version (`INFR_ATTR_RECORD_VERSION`). @brief [zh] 记录契约版本（`INFR_ATTR_RECORD_VERSION`）。 */
    uint32_t version;
    /** @brief [en] NUL-terminated attribute name from the generated schema. @brief [zh] 生成 schema 中以 NUL 结尾的属性名。 */
    const char *name;
    /** @brief [en] Attribute value type declared by the schema. @brief [zh] schema 声明的属性值类型。 */
    infr_attr_type type;
    /** @brief [en] Number of elements in `data` (1 for scalars and strings). @brief [zh] `data` 中元素个数（标量与字符串为 1）。 */
    uint32_t element_count;
    /** @brief [en] Borrowed read-only payload. @brief [zh] 借用的只读载荷。 */
    const void *data;
    /** @brief [en] Payload length in bytes; also the bound for string values. @brief [zh] 载荷字节数；也是字符串值的边界。 */
    uint32_t data_bytes;
} infr_attr_record;

/**
 * @brief [en] A borrowed, heap-free set of typed operator attributes.
 * @brief [zh] 借用式、无堆的类型化算子属性集合。
 * @note [en] A custom operator handler may store a pointer to this set in
 *       `infr_graph_node.params` and call `infr_op_attrs_validate` from its
 *       `validate` hook. Existing handlers that treat `params` as an opaque
 *       operator-specific block keep working unchanged.
 * @note [zh] 自定义算子处理器可以把本集合的指针放入 `infr_graph_node.params`，
 *       并在自己的 `validate` 钩子里调用 `infr_op_attrs_validate`。把 `params`
 *       当作算子专用不透明块的既有处理器保持原行为不变。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_op_attrs {
    /** @brief [en] Size of this structure in bytes. @brief [zh] 本结构的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Attribute set contract version (`INFR_OP_ATTRS_VERSION`). @brief [zh] 属性集合契约版本（`INFR_OP_ATTRS_VERSION`）。 */
    uint32_t version;
    /** @brief [en] Borrowed array of `record_count` records. @brief [zh] 借用的 `record_count` 条记录数组。 */
    const infr_attr_record *records;
    /** @brief [en] Number of records in `records`. @brief [zh] `records` 中的记录条数。 */
    uint32_t record_count;
} infr_op_attrs;

/**
 * @brief [en] Validate a typed attribute set against the generated op and attr schema.
 * @brief [zh] 按生成的算子/属性 schema 校验一个类型化属性集合。
 * @param op [en] Operator name whose descriptor declares the allowed attributes.
 * @param op [zh] 其描述符声明允许属性的算子名。
 * @param attrs [en] Attribute set to validate; NULL or zero records is legal
 *              only when the operator declares no required attributes.
 * @param attrs [zh] 要校验的属性集合；仅当算子没有必需属性时，NULL 或零条记录才合法。
 * @param why [en] Optional static refusal reason; set to NULL on success.
 * @param why [zh] 可选的静态拒绝理由；成功时置为 NULL。
 * @return [en] `INFR_OK` when the set matches the schema;
 *         `INFR_ERR_INVALID_ARGUMENT` for malformed records, duplicate names,
 *         type/size mismatches, disallowed enum/activation values or missing
 *         required attributes; `INFR_ERR_UNSUPPORTED` for an unknown operator
 *         or an attribute that is not declared by that operator.
 * @return [zh] 属性集合与 schema 一致时返回 `INFR_OK`；记录畸形、重名、类型/尺寸不匹配、
 *         enum/activation 值不允许或缺失必需属性返回 `INFR_ERR_INVALID_ARGUMENT`；
 *         未知算子或算子未声明的属性返回 `INFR_ERR_UNSUPPORTED`。
 * @note [en] The unknown-attribute rule is fail-closed: every record must be
 *       declared by `infr_op_descriptor.attrs`; optional attributes may be
 *       omitted, required attributes may not. Validation never allocates and
 *       never mutates the borrowed bytes.
 * @note [zh] 未知属性规则是 fail-closed 的：每条记录都必须由
 *       `infr_op_descriptor.attrs` 声明；可选属性可以省略，必需属性不可省略。
 *       校验过程不分配内存，也不修改借用的字节。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_op_attrs_validate(const char *op, const infr_op_attrs *attrs, const char **why);

/**
 * @brief [en] Version stamped into the public operator handler contract.
 * @brief [zh] 写入公开算子处理器契约的版本号。
 * @since 0.1.0
 */
#define INFR_OP_HANDLER_VERSION 3U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Handler capability bit: legal in `EVAL` graphs.
 * @brief [zh] 处理器能力位：可在 `EVAL` 图中使用。
 * @note [en] Every handler must declare this bit; an EVAL-only handler is the
 * minimal legal descriptor.
 * @note [zh] 每个处理器都必须声明这一位；只支持 EVAL 的处理器就是最小合法描述符。
 * @since 0.1.0
 */
#define INFR_OP_MODE_EVAL 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Handler capability bit: legal in `GRAD` graphs (requires `backward`).
 * @brief [zh] 处理器能力位：可在 `GRAD` 图中使用（需要 `backward`）。
 * @since 0.1.0
 */
#define INFR_OP_MODE_GRAD 2U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Handler capability bit: legal in `STEP` graphs (requires `GRAD` and `backward`).
 * @brief [zh] 处理器能力位：可在 `STEP` 图中使用（需要 `GRAD` 与 `backward`）。
 * @since 0.1.0
 */
#define INFR_OP_MODE_STEP 4U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] `param_kind` value: `node->params` is an opaque operator-specific block.
 * @brief [zh] `param_kind` 取值：`node->params` 是算子专用的不透明块。
 * @since 0.1.0
 */
#define INFR_OP_HANDLER_PARAM_OPAQUE 0U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] `param_kind` value: `node->params` is an `infr_op_attrs` set.
 * @brief [zh] `param_kind` 取值：`node->params` 是一个 `infr_op_attrs` 集合。
 * @since 0.1.0
 */
#define INFR_OP_HANDLER_PARAM_ATTRS 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Optional validation callback for a registered operator handler.
 * @brief [zh] 已注册算子处理器的可选校验回调。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_op_handler_validate_fn)(const infr_graph_slot *slots, uint32_t slot_count,
                                                   const infr_graph_node *node, const char **why);

/**
 * @brief [en] Optional deduction callback for a registered operator handler.
 * @brief [zh] 已注册算子处理器的可选推导回调。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_op_handler_deduce_fn)(const infr_graph_slot *slots, uint32_t slot_count,
                                                 const infr_graph_node *node, const char **why);

/**
 * @brief [en] Optional scratch request callback for a registered operator handler.
 * @brief [zh] 已注册算子处理器的可选 scratch 请求回调。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_op_handler_scratch_fn)(const infr_graph_slot *slots, uint32_t slot_count,
                                                  const infr_graph_node *node, uint32_t *bytes, const char **why);

/**
 * @brief [en] Optional plan callback for a registered operator handler.
 * @brief [zh] 已注册算子处理器的可选计划回调。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_op_handler_plan_fn)(const infr_graph_slot *slots, uint32_t slot_count,
                                               const infr_graph_node *node, const char **why);

/**
 * @brief [en] Required execution callback for a registered operator handler.
 * @brief [zh] 已注册算子处理器的必需执行回调。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_op_handler_execute_fn)(infr_graph *graph, const infr_graph_node *node, void *scratch,
                                                  uint32_t scratch_bytes, const char **why);

/**
 * @brief [en] Optional reverse callback for a registered operator handler.
 * @brief [zh] 已注册算子处理器的可选反向回调。
 * @param graph [en] Graph whose gradient buffers receive the accumulated partials.
 * @param graph [zh] 接收累加偏导的梯度缓冲所在图。
 * @param node [en] Node being reversed, in reverse execution order.
 * @param node [zh] 正在反向的节点，按执行逆序到达。
 * @param scratch [en] Borrowed training scratch buffer; null when `scratch_bytes` is zero.
 * @param scratch [zh] 借用的训练临时缓冲；`scratch_bytes` 为 0 时为空。
 * @param scratch_bytes [en] Bytes available in `scratch`.
 * @param scratch_bytes [zh] `scratch` 可用字节数。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK` on success, or a status to abort the reverse pass.
 * @return [zh] 成功返回 `INFR_OK`，否则返回中止反向趟的状态。
 * @note [en] The training unit zeroes every gradient buffer before the reverse
 *       pass and seeds the last output. A callback must **accumulate** partials
 *       into `infr_graph_grad_data` buffers (never overwrite another node's
 *       contribution), read upstream gradients from the node's output slot, and
 *       must not use the heap. It is only called when the graph mode was
 *       accepted at init and the handler registered a matching mode bit.
 * @note [zh] 训练单元在反向趟前清零全部梯度缓冲并写入末输出种子。回调必须把偏导**累加**进
 *       `infr_graph_grad_data` 缓冲（不得覆盖其它节点的贡献），从节点输出槽读取上游梯度，
 *       且不得使用堆。只有 init 接受了图模式、且处理器注册了对应模式位时才会调用它。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_op_handler_backward_fn)(infr_graph *graph, const infr_graph_node *node, void *scratch,
                                                   uint32_t scratch_bytes, const char **why);

/**
 * @brief [en] Static handler callbacks for an operator the graph executes by
 * registration rather than by a built-in branch.
 * @brief [zh] 图通过注册而不是内置分支执行的算子处理器静态回调。
 * @note [en] The registry stores a copy of this descriptor and of its name; the
 *       callback code and any `node->params` bytes remain the caller's. A
 *       handler declares the graph modes it supports in `modes`: `EVAL` is
 *       mandatory, while `GRAD` and `STEP` are optional. An EVAL-only handler
 *       (the minimal legal descriptor) is accepted for `EVAL` graphs and
 *       refused in `GRAD`/`STEP`; a handler claiming `GRAD` or `STEP` must
 *       provide `backward` (`STEP` also requires `GRAD`). `arity_min == 0`
 *       means "exactly `arity`", matching the built-in row convention.
 *       `param_kind == INFR_OP_HANDLER_PARAM_ATTRS` makes `infr_graph_init`
 *       validate `node->params` as an `infr_op_attrs` set before any hook runs;
 *       `INFR_OP_HANDLER_PARAM_OPAQUE` keeps the old opaque interpretation.
 * @note [zh] 注册表保存本描述符及其名字的副本；回调代码与 `node->params` 字节仍归调用方。
 *       处理器在 `modes` 中声明支持的图模式：`EVAL` 必选，`GRAD` 与 `STEP` 可选。
 *       只支持 `EVAL` 的处理器（最小合法描述符）可用于 `EVAL` 图，在 `GRAD`/`STEP` 图中被拒绝；
 *       声明 `GRAD` 或 `STEP` 的处理器必须提供 `backward`（`STEP` 还需同时声明 `GRAD`）。
 *       `arity_min == 0` 表示"恰好 `arity`"，与内置行约定一致。
 *       `param_kind == INFR_OP_HANDLER_PARAM_ATTRS` 时，`infr_graph_init` 会在任何钩子运行前
 *       把 `node->params` 当作 `infr_op_attrs` 校验；`INFR_OP_HANDLER_PARAM_OPAQUE` 保持旧的
 *       不透明解释。
 * @note [en] A v1 descriptor (`struct_size` ending at `param_kind`) or a v2
 *       descriptor (`struct_size` ending before `modes`) is accepted and
 *       normalized to `INFR_OP_MODE_EVAL` with a null `backward`; a current v3
 *       descriptor that leaves `modes` zero is normalized the same way.
 * @note [zh] v1 描述符（`struct_size` 截止于 `param_kind`）或 v2 描述符（`struct_size` 截止于
 *       `modes` 之前）会被接受并归一化为只支持 `INFR_OP_MODE_EVAL`、`backward` 为空；当前 v3
 *       描述符若把 `modes` 留为 0，也按同样方式归一化。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_op_handler {
    /** @brief [en] Size of this structure in bytes. @brief [zh] 本结构的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Contract version (`INFR_OP_HANDLER_VERSION`). @brief [zh] 契约版本（`INFR_OP_HANDLER_VERSION`）。 */
    uint32_t version;
    /** @brief [en] NUL-terminated operator name. @brief [zh] 以 NUL 结尾的算子名。 */
    const char *name;
    /** @brief [en] Minimum input slot count; 0 means exactly `arity`. @brief [zh] 最少输入槽数；0 表示恰好 `arity`。 */
    uint32_t arity_min;
    /** @brief [en] Maximum input slot count. @brief [zh] 最多输入槽数。 */
    uint32_t arity;
    /** @brief [en] Output slot count (1..16). @brief [zh] 输出槽数（1..16）。 */
    uint32_t outputs;
    /** @brief [en] Optional validation hook; called before allocation. @brief [zh] 可选校验钩子；在分配前调用。 */
    infr_op_handler_validate_fn validate;
    /** @brief [en] Optional shape/constraint deduction hook; called before allocation. @brief [zh] 可选形状/约束推导钩子；在分配前调用。 */
    infr_op_handler_deduce_fn deduce;
    /** @brief [en] Optional per-call scratch request; `*bytes` is allocated from workspace in EVAL or borrowed from the retain leg in GRAD/STEP when workspace is absent. @brief [zh] 可选每次调用 scratch 请求；EVAL 下从工作区分配，GRAD/STEP 无工作区时从保留腿借用并恢复。 */
    infr_op_handler_scratch_fn scratch;
    /** @brief [en] Optional plan-time hook; called before allocation. @brief [zh] 可选计划钩子；在分配前调用。 */
    infr_op_handler_plan_fn plan;
    /** @brief [en] Required execution hook; `scratch` is null when `scratch_bytes` is zero. @brief [zh] 必需执行钩子；`scratch_bytes` 为 0 时 `scratch` 为空。 */
    infr_op_handler_execute_fn execute;
    /** @brief [en] How `infr_graph_node.params` is interpreted (`INFR_OP_HANDLER_PARAM_*`). @brief [zh] `infr_graph_node.params` 的解释方式（`INFR_OP_HANDLER_PARAM_*`）。 */
    uint32_t param_kind;
    /** @brief [en] Supported graph modes (`INFR_OP_MODE_*`); zero normalizes to `EVAL`. @brief [zh] 支持的图模式（`INFR_OP_MODE_*`）；0 归一化为 `EVAL`。 */
    uint32_t modes;
    /** @brief [en] Reverse callback required when `modes` contains `GRAD` or `STEP`. @brief [zh] `modes` 含 `GRAD` 或 `STEP` 时必需的反向回调。 */
    infr_op_handler_backward_fn backward;
} infr_op_handler;

/**
 * @brief [en] Register a static operator handler for the graph executor.
 * @brief [zh] 为图执行器注册一个静态算子处理器。
 * @param handler [en] Handler descriptor; `struct_size`, `version`, `name` and
 *                `execute` are required.
 * @param handler [zh] 处理器描述符；`struct_size`、`version`、`name` 与 `execute` 必需。
 * @param why [en] Optional static refusal reason, or NULL when unsupported.
 * @param why [zh] 可选的静态拒绝理由；不需要时为 NULL。
 * @return [en] `INFR_OK` on registration (an identical re-registration is
 *         idempotent); `INFR_ERR_INVALID_ARGUMENT` for a malformed descriptor
 *         or a conflicting handler with the same name; `INFR_ERR_BUFFER_TOO_SMALL`
 *         when the fixed handler table is full.
 * @return [zh] 注册成功返回 `INFR_OK`（完全相同的重复注册幂等）；描述符畸形或同名处理器冲突返回
 *         `INFR_ERR_INVALID_ARGUMENT`；固定处理器表满返回 `INFR_ERR_BUFFER_TOO_SMALL`。
 * @note [en] The registry is static and heap-free. A registered handler follows
 *       its declared `modes`; built-in operator rows stay unchanged, and a
 *       registered name shadows a built-in name only if the caller chooses to
 *       register it (a shadowing handler does not inherit the built-in reverse
 *       path). A legacy v1/v2 descriptor is accepted and normalized to
 *       `INFR_OP_HANDLER_PARAM_OPAQUE` plus `INFR_OP_MODE_EVAL`.
 * @note [zh] 注册表是静态且无堆的。已注册处理器按其声明的 `modes` 工作；内置算子行保持不变，
 *       已注册名字只会在调用方主动注册同名处理器时遮蔽内置名字（遮蔽处理器不会继承内置反向路径）。
 *       旧版 v1/v2 描述符会被接受并归一化为 `INFR_OP_HANDLER_PARAM_OPAQUE` 与 `INFR_OP_MODE_EVAL`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_op_handler_register(const infr_op_handler *handler, const char **why);

/**
 * @brief [en] Remove a registered operator handler by name.
 * @brief [zh] 按名字移除已注册算子处理器。
 * @param name [en] Operator name; null is invalid.
 * @param name [zh] 算子名；空指针非法。
 * @return [en] `INFR_OK` when removed or when no such handler exists;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null name.
 * @return [zh] 移除成功或不存在该处理器时返回 `INFR_OK`；名字为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_op_handler_unregister(const char *name);

/**
 * @brief [en] Bind a graph to its slot/node tables and allocate every buffer
 * from the legs.
 * @brief [zh] 把图绑定到槽/节点表，并从各条腿分配全部缓冲。
 * @param graph [en] Graph to build; must not be null.
 * @param graph [zh] 要建立的图；不得为空。
 * @param mode [en] `EVAL` takes every non-parameter slot from `workspace` and
 * allocates no gradient buffer; `GRAD`/`STEP` take them from `activation` and
 * allocate one gradient buffer each.
 * @param mode [zh] `EVAL` 的非参数槽全部取自
 * `workspace`，不分配梯度缓冲；`GRAD`/`STEP` 取自
 *        `activation`，每槽再分配一块梯度缓冲。
 * @param slots [en] Slot table; must not be null and must outlive the graph.
 * @param slots [zh] 槽表；不得为空，且必须比图活得久。
 * @param slot_count [en] Slots in use, 1..`INFR_GRAPH_MAX_SLOTS`.
 * @param slot_count [zh] 使用的槽数，1..`INFR_GRAPH_MAX_SLOTS`。
 * @param nodes [en] Node table, already in execution order; must outlive the
 * graph.
 * @param nodes [zh] 节点表，已按执行顺序排列；必须比图活得久。
 * @param node_count [en] Nodes in use, 1..`INFR_GRAPH_MAX_NODES`.
 * @param node_count [zh] 使用的节点数，1..`INFR_GRAPH_MAX_NODES`。
 * @param workspace [en] Reusable leg; required by `EVAL`, may be null
 * otherwise. **The region must outlive the graph**: what is kept is the pointer, not a copy.
 * @param workspace [zh] 复用腿；`EVAL` 必需，其余模式可为空。**区域必须比图活得久**：保存的是
 *        指针，不是副本。
 * @param activation [en] Retain leg; required by `GRAD`/`STEP`, may be null
 * otherwise. Must outlive the graph, same as `workspace`.
 * @param activation [zh] 保留腿；`GRAD`/`STEP` 必需，其余模式可为空。与 `workspace` 一样，必须
 *        比图活得久。
 * @param state [en] Persist leg; required when any slot is a parameter, may be
 * null otherwise. Must outlive the graph, same as `workspace`.
 * @param state [zh] 持久腿；有参数槽时必需，否则可为空。与 `workspace` 一样，必须比图活得久。
 * @note [en] Why the legs are borrowed rather than copied: `infr_workspace_alloc` moves a cursor
 * inside the region on every forward pass, so the graph has to see the **caller's** bytes; a copy
 * would make every allocation invisible to the caller's own accounting. The price is that a leg
 * declared on a stack frame and returned from is a dangling pointer, and the symptom is not a
 * crash: sizes read as zero and every operator answers `INFR_ERR_BUFFER_TOO_SMALL` no matter how
 * much memory the caller passed. Measured on 2026-12-11 in the Python binding, which handed init
 * locals and copied them into members afterwards -- raising the workspace to 16 MiB changed
 * nothing, because the executor was reading a dead frame.
 * @note [zh] 为什么腿是**借的**而不是拷贝的：`infr_workspace_alloc` 每次前向都会在区域内移动
 * 游标，所以图必须看到**调用方那些字节**；拷一份会让每次分配都对调用方自己的账目不可见。代价是
 * 在栈帧上声明一条腿再返回就是悬空指针，而症状不是崩溃：尺寸读成零，任何算子都答
 * `INFR_ERR_BUFFER_TOO_SMALL`，无论调用方给了多少内存。2026-12-11 在 Python 绑定里量到：它把
 * 局部变量交给 init、事后再拷进成员——把工作区加到 16 MiB 也没有变化，因为执行器读的是一个已经
 * 死掉的栈帧。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null/out-of-range
 * table, a node that reads a slot no earlier node wrote, a slot written twice,
 * a mode whose leg is missing, or a node whose input and output element counts
 * differ; `INFR_ERR_BUFFER_TOO_SMALL` when a leg cannot hold a slot;
 *         `INFR_ERR_UNSUPPORTED` for a node shape this version does not accept
 *         or a handler whose declared `modes` does not cover the graph mode.
 * @return [zh]
 * `INFR_OK`；表为空或越界、节点读了没有更早节点写过的槽、槽被写两次、模式缺腿、或
 *         节点输入与输出的元素数不同时
 * `INFR_ERR_INVALID_ARGUMENT`；某条腿装不下某槽时
 *         `INFR_ERR_BUFFER_TOO_SMALL`；节点形状本版本不接受、或处理器的 `modes` 不覆盖
 *         当前图模式时 `INFR_ERR_UNSUPPORTED`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_init(infr_graph *graph, infr_graph_mode mode, const infr_graph_slot *slots, uint32_t slot_count,
                            const infr_graph_node *nodes, uint32_t node_count, infr_workspace *workspace,
                            infr_activation_region *activation, infr_state_region *state);

/**
 * @brief [en] Optional flags for `infr_graph_init_ex`.
 * @brief [zh] `infr_graph_init_ex` 的可选标志。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_graph_init_flags { /* NOLINT(performance-enum-size) */
                                     /**
                                      * @brief [en] Reuse non-overlapping EVAL workspace slot buffers.
                                      * @brief [zh] 复用 EVAL 下生命周期不重叠的工作区槽缓冲。
                                      */
                                     INFR_GRAPH_INIT_REUSE_WORKSPACE = 1
} infr_graph_init_flags;

/**
 * @brief [en] `infr_graph_init` with explicit optional flags.
 * @brief [zh] 带显式可选标志的 `infr_graph_init`。
 * @param graph [en] Graph to initialize; same contract as `infr_graph_init`.
 * @param graph [zh] 要初始化的图；契约同 `infr_graph_init`。
 * @param mode [en] Execution mode; reuse is limited to `INFR_MODE_EVAL`.
 * @param mode [zh] 执行模式；复用仅限 `INFR_MODE_EVAL`。
 * @param slots [en] Slot table; same shape and ownership as `infr_graph_init`.
 * @param slots [zh] 槽表；形状与所有权同 `infr_graph_init`。
 * @param slot_count [en] Number of slots in `slots`.
 * @param slot_count [zh] `slots` 中的槽数。
 * @param nodes [en] Node table; same validation as `infr_graph_init`.
 * @param nodes [zh] 节点表；校验同 `infr_graph_init`。
 * @param node_count [en] Number of nodes in `nodes`.
 * @param node_count [zh] `nodes` 中的节点数。
 * @param workspace [en] Borrowed workspace leg, advanced by allocations.
 * @param workspace [zh] 借用的工作区腿，分配会推进其游标。
 * @param activation [en] Optional persistent activation leg, unchanged.
 * @param activation [zh] 可选的持久激活腿，行为不变。
 * @param state [en] Optional persistent state leg, unchanged.
 * @param state [zh] 可选的持久状态腿，行为不变。
 * @param flags [en] `infr_graph_init_flags` bits; zero is identical to `infr_graph_init`.
 * @param flags [zh] `infr_graph_init_flags` 位；0 与 `infr_graph_init` 等价。
 * @return [en] Same as `infr_graph_init`; `INFR_ERR_UNSUPPORTED` for unknown flags, or for
 *         `INFR_GRAPH_INIT_REUSE_WORKSPACE` with `GRAD`/`STEP`. When reuse is requested but the
 *         graph is outside the bounded tracker (more than 96 slots, more than 254 nodes, a
 *         workspace slot above 262140 bytes, or contains a `reshape` view), the call falls back
 *         to sequential allocation and still succeeds; compare `infr_workspace_used` with the P1
 *         plan report to observe it.
 * @return [zh] 与 `infr_graph_init` 相同；未知标志、或在 `GRAD`/`STEP` 下请求
 *         `INFR_GRAPH_INIT_REUSE_WORKSPACE` 返回 `INFR_ERR_UNSUPPORTED`。请求复用但图超出
 *         有界追踪器（超过 96 个槽、超过 254 个节点、任一工作区槽超过 262140 字节或含
 *         `reshape` 视图）时回退顺序分配并仍成功；可用 `infr_workspace_used` 与 P1 plan
 *         报告对账观察。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_init_ex(infr_graph *graph, infr_graph_mode mode, const infr_graph_slot *slots,
                               uint32_t slot_count, const infr_graph_node *nodes, uint32_t node_count,
                               infr_workspace *workspace, infr_activation_region *activation, infr_state_region *state,
                               uint32_t flags);

/**
 * @brief [en] Address of a slot's forward buffer, or null for an out-of-range
 * slot.
 * @brief [zh] 某槽前向缓冲的地址；槽 id 越界时为空。
 * @param graph [en] Graph to read; null yields null.
 * @param graph [zh] 要读取的图；为空时返回空指针。
 * @param slot [en] Slot id.
 * @param slot [zh] 槽 id。
 * @return [en] The buffer, which stays valid for the graph's lifetime.
 * @return [zh] 该缓冲，在图的生命周期内有效。
 * @since 0.1.0
 * @exporter
 */
void *infr_graph_slot_data(const infr_graph *graph, uint32_t slot);

/**
 * @brief [en] Address of a slot's gradient buffer, or null in `EVAL` or for an
 * out-of-range slot.
 * @brief [zh] 某槽梯度缓冲的地址；`EVAL` 下或槽 id 越界时为空。
 * @param graph [en] Graph to read; null yields null.
 * @param graph [zh] 要读取的图；为空时返回空指针。
 * @param slot [en] Slot id.
 * @param slot [zh] 槽 id。
 * @return [en] The gradient buffer, or null.
 * @return [zh] 梯度缓冲，或空指针。
 * @since 0.1.0
 * @exporter
 */
void *infr_graph_grad_data(const infr_graph *graph, uint32_t slot);

/**
 * @brief [en] Run the nodes in order; dispatch is by name through the kernel
 * registry.
 * @brief [zh] 按顺序执行节点；派发按名字走内核注册表。
 * @param graph [en] Graph to run; must not be null.
 * @param graph [zh] 要执行的图；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null or
 * uninitialised graph; `INFR_ERR_UNSUPPORTED` when a node's kernel is not
 * registered.
 * @return [zh] `INFR_OK`；图为空或未初始化时
 * `INFR_ERR_INVALID_ARGUMENT`；节点的内核没注册时 `INFR_ERR_UNSUPPORTED`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_forward(infr_graph *graph);

/**
 * @brief [en] Advance the graph `n_tokens` times, stopping at the first failure.
 * @brief [zh] 把图推进 `n_tokens` 次，遇到第一次失败就停。
 * @param graph [en] Graph to run; must not be null.
 * @param graph [zh] 要执行的图；不得为空。
 * @param n_tokens [en] How many passes to run; `0` runs none.
 * @param n_tokens [zh] 要跑几遍；`0` 一遍也不跑。
 * @return [en] `INFR_OK` when every pass succeeded, `0` included; otherwise the first status
 *         `infr_graph_forward` answered: `INFR_ERR_INVALID_ARGUMENT` for a null or uninitialised
 *         graph, or `INFR_ERR_UNSUPPORTED` when a node's kernel is not registered.
 * @return [zh] 每一遍都成功时 `INFR_OK`（含 `0` 遍）；否则是 `infr_graph_forward` 第一次答的那
 *         个状态：图为空或未初始化时为 `INFR_ERR_INVALID_ARGUMENT`，节点内核未注册时为
 *         `INFR_ERR_UNSUPPORTED`。
 * @note [en] This is a driver, not a second execution model: every pass is exactly
 *           `infr_graph_forward`, in the same order, with the same dispatch. The count is a
 *           **repetition count**, not a length the graph knows about -- nothing here reads which token
 *           it is on, because the graph has no such notion. A caller whose input changes per token
 *           fills the slots and calls `infr_graph_forward` itself; this exists so the loop's rules
 *           (first failure stops, no pass after a failure, a partial run is never reported as `INFR_OK`)
 *           live in one place instead of in every caller.
 * @note [zh] 这是**驱动**，不是第二种执行模型：每一遍就是 `infr_graph_forward`，顺序相同、派发相同。
 *           这个计数是**重复次数**，不是图知道的长度——这里不读“现在第几个 token”，因为图里没有
 *           这个概念。输入逐 token 变化的调用方自己填槽、自己调 `infr_graph_forward`；本函数存在的
 *           意义是让循环的规则（第一次失败就停、失败后不再跑、部分跑过的结果绝不报 `INFR_OK`）只住在
 *           一处，而不是每个调用方各写一遍。
 * @note [en] `n_tokens == 0` answers `INFR_OK` without touching the graph: a zero-length run is a
 *           no-op, not an error, and it must not cost an empty pass over the nodes.
 * @note [zh] `n_tokens == 0` 直接答 `INFR_OK` 且不碰图：零长度运行是空操作而不是错误，也不该
 *           为此空跑一遍节点。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_advance(infr_graph *graph, uint32_t n_tokens);

/**
 * @brief [en] One SGD step over the **trainable** parameter slots: `p -=
 * learning_rate * grad[p]`.
 * @brief [zh] 对**可训**参数槽走一步 SGD：`p -= learning_rate * grad[p]`。
 * @param graph [en] Graph whose parameters to update; must not be null.
 * @param graph [zh] 要更新其参数的图；不得为空。
 * @param learning_rate [en] Step size; must be finite and positive.
 * @param learning_rate [zh] 步长；必须是有限正数。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` in `EVAL` (no gradients
 * exist); `INFR_ERR_INVALID_ARGUMENT` for a null graph or a
 * non-positive/non-finite rate.
 * @return [zh] `INFR_OK`；`EVAL` 下
 * `INFR_ERR_UNSUPPORTED`（没有梯度）；图为空或步长非正、非有限时
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Only parameter slots move. A graph with no parameters is not an
 * error -- it is a graph with nothing to learn, and saying so with `INFR_OK`
 * would hide a caller that forgot to mark them.
 * @note [zh]
 * 只有参数槽会被更新。没有参数的图不是错误——它只是没有任何可学的东西；用
 * `INFR_OK` 蒙过去会掩盖"调用方忘了标记参数"这件事。
 * @note [en] A frozen slot (see `infr_graph_set_trainable`) keeps its value.
 * Freezing is not "a zero gradient": the reverse pass never *forms* that
 * weight's partial, so the work is not spent. The pass still zeroes the buffer
 * along with every other slot -- which is why reading a frozen slot's gradient
 * afterwards gives 0 rather than the previous step's value. Both statements
 * matter: "no work" is the point, and "no stale value" is what makes the buffer
 * safe to read while debugging.
 * @note [zh] 被冻结的槽（见
 * `infr_graph_set_trainable`）保持原值。冻结不是“梯度为零”：反向里
 *            从不**形成**那个权重的偏导，所以这份算力没有被花掉。零清那一趟仍然会连它一起清，
 *            于是事后读冻结槽的梯度是
 * 0、而不是上一步留下的值。两句话都要：**不算**是要点，
 *            **不留旧值**是它可被安全读取（比如调模型时）的原因。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_step(infr_graph *graph, float learning_rate);

/**
 * @brief [en] Declare which slots this run may learn, by slot id.
 * @brief [zh] 按槽 id 声明这一次允许学哪些槽。
 * @param graph [en] Initialised graph; must not be null and must not be in
 * `EVAL`.
 * @param graph [zh] 已初始化的图；不得为空，且不得是 `EVAL`。
 * @param slots [en] Slot ids to keep trainable; every other slot becomes
 * frozen. `count == 0` (with `slots` null) freezes everything, which is a legal
 * way to ask "is the forward alone what I think it is" before re-enabling.
 * @param slots [zh] 要保持可训的槽 id；其余槽一律冻结。`count == 0`（`slots`
 * 为空）冻结全部，
 *        这是合法用法：在重新开启之前先问“光靠前向是不是我以为的那样”。
 * @param count [en] Number of ids in `slots`, 0..`slot_count`.
 * @param count [zh] `slots` 里的 id 个数，0..`slot_count`。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null graph, an id
 * at or past `slot_count`, a repeated id, or a slot that is not a parameter;
 * `INFR_ERR_UNSUPPORTED` in `EVAL`, which has no gradients to spend.
 * @return [zh] `INFR_OK`；图为空、id 越界、id 重复、或该槽不是参数时
 *         `INFR_ERR_INVALID_ARGUMENT`；`EVAL` 下
 * `INFR_ERR_UNSUPPORTED`（没有梯度可花）。
 * @note [en] Rejecting a non-parameter slot is the point: naming one is a
 * caller that confused "the value I computed" with "the value I am learning",
 * and ignoring it would let that confusion survive as a graph that trains
 * nothing while reporting success.
 * @note [zh]
 * 拒绝非参数槽正是要点：点名它是把“我算出来的值”当成了“我要学的值”，忽略它会让这个
 *            混淆以“训练了个寂寞但报告成功”的形式活下来。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_set_trainable(infr_graph *graph, const uint32_t *slots, uint32_t count);

/**
 * @brief [en] Floats a momentum buffer must hold for this graph, given the
 * current mask.
 * @brief [zh] 在当前掩码下，动量缓冲需要多少个 float。
 * @param graph [en] Initialised graph; may be null, in which case the answer is
 * 0.
 * @param graph [zh] 已初始化的图；可为空，这时回答 0。
 * @return [en] The sum of `elem_count` over the trainable parameter slots. It
 * changes when the mask changes, so the caller asks after
 * `infr_graph_set_trainable`, not before.
 * @return [zh] 可训参数槽的 `elem_count` 之和。掩码变了它就变，所以调用方要在
 *         `infr_graph_set_trainable` **之后**问，而不是之前。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_graph_velocity_floats(const infr_graph *graph);

/**
 * @brief [en] One SGD step with momentum:
 *            `v = momentum * v + grad[p]; p -= learning_rate * v`.
 * @brief [zh] 带动量的一步 SGD：
 *            `v = momentum * v + grad[p]; p -= learning_rate * v`。
 * @param graph [en] Initialised, non-`EVAL` graph; must not be null.
 * @param graph [zh] 已初始化且非 `EVAL` 的图；不得为空。
 * @param learning_rate [en] Step size; finite and positive.
 * @param learning_rate [zh] 步长；有限正数。
 * @param momentum [en] 0 gives exactly `infr_graph_step`; 1 keeps everything
 * forever (allowed, and usually a mistake). Must be finite and in [0, 1].
 * @param momentum [zh] 0 时逐位等于 `infr_graph_step`；1
 * 表示永不衰减（允许，但通常是错的）。 必须有限且在 [0, 1] 内。
 * @param velocity [en] Caller-owned buffer of at least
 * `infr_graph_velocity_floats` floats, in slot order over the trainable
 * parameters. The caller owns it because momentum state is training RAM: on an
 * MCU it is the same size as the trainable parameters, and a library that
 * allocated it quietly would be spending the budget it exists to report.
 * @param velocity [zh] 调用方拥有的缓冲，至少 `infr_graph_velocity_floats` 个
 * float，按槽序覆盖 可训参数。归调用方所有是因为动量状态就是**训练 RAM**：在
 * MCU 上它和可训参数一样大，
 *        库要是偷偷分配它，就等于花掉了自己存在的意义——把预算报准。
 * @param velocity_count [en] Floats available in `velocity`; short by one is an
 * error, not a clamp.
 * @param velocity_count [zh] `velocity` 里可用的 float
 * 数；差一个就是错误，不是截断。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null graph or
 * buffer, a non-positive or non-finite rate, a momentum outside [0, 1], or a
 * short buffer; `INFR_ERR_UNSUPPORTED` in `EVAL`.
 * @return [zh] `INFR_OK`；图为空、缓冲为空、步长非正/非有限、动量不在 [0,
 * 1]、缓冲不足时 `INFR_ERR_INVALID_ARGUMENT`；`EVAL` 下
 * `INFR_ERR_UNSUPPORTED`。
 * @note [en] Frozen slots are skipped exactly as in `infr_graph_step`, and
 * their velocity floats are left alone -- a slot that comes back later must not
 * inherit an update it never earned.
 * @note [zh] 冻结槽的跳过与 `infr_graph_step` 完全一致，它们的动量 float
 * 也原样不动——一个之后 重新启用的槽不能继承它从未挣到过的更新。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_step_momentum(infr_graph *graph, float learning_rate, float momentum, float *velocity,
                                     uint32_t velocity_count);

/**
 * @brief [en] Propagate `grad[last]` backwards through the nodes and leave it
 * in `grad[first]`.
 * @brief [zh] 把 `grad[last]` 沿节点表反向传播，最终留在 `grad[first]` 上。
 * @param graph [en] Graph to differentiate; must not be null.
 * @param graph [zh] 要求导的图；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` in `EVAL` mode (it has no
 * gradient buffers) or when a node's reverse body is not registered;
 * `INFR_ERR_INVALID_ARGUMENT` for a null or uninitialised graph.
 * @return [zh] `INFR_OK`；`EVAL` 模式（没有梯度缓冲）或某节点的反向体未注册时
 *         `INFR_ERR_UNSUPPORTED`；图为空或未初始化时
 * `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] The caller seeds `grad[last]` before the call and reads
 * `grad[first]` after it: the chain has one input by construction, so those two
 * slots are the only boundary.
 * @note [zh] 调用方在调用前写入 `grad[last]`，调用后读
 * `grad[first]`：本版本的链只有一个输入， 所以那两个槽就是全部的边界。
 * @note [en] Every gradient is **zeroed first**, then contributions accumulate
 * -- except the seed slot, which is what the caller wrote and what the pass
 * starts from. A slot read by two nodes receives the sum of its partials, which
 * is the whole difference between "a graph" and "a chain of independent
 * operator tests".
 * @note [zh]
 * 所有梯度**先清零**再累加——**种子槽除外**：那是调用方写的、也是这一趟的起点。被两个
 *            节点读的槽收到的是偏导之和，这正是"一张图"与"一串互不相干的算子测试"的全部差别。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_backward(infr_graph *graph);

#ifdef __cplusplus
}
#endif
