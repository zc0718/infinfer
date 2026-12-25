// Conan::ImportStart
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>

#include "dtype_internal.h"
// Conan::ImportEnd

/* The fp32 order is part of the contract, so it is pinned in the source rather
 * than in the build: every kernel and every composition accumulates in the
 * order written, never as a fused multiply-add. Clang honours the standard
 * pragma, GCC needs its own spelling, and MSVC does not contract unless asked.
 * Without the pin, Apple clang on arm64 fuses the tail of a dot product and the
 * bitwise comparison against the training reference fails by one ulp;
 * the build files are the template's surface, which is why this cannot
 * be a compile flag here.
 *
 * fp32
 * 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC
 * 不主动融合。没有这个钉子， Apple clang 在 arm64 上会把点积尾部融成
 * FMA，与训练参考的逐位比较就差一个 ulp；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#ifndef INFR_RUNTIME_GRAPH_INTERNAL_HPP
#define INFR_RUNTIME_GRAPH_INTERNAL_HPP

/* Internal F16-storage entry for the fused LSTM; the public entry remains
 * `infr_lstm_fused_f32` in graph.h. */
infr_status infr_lstm_fused_f16(const infr_tensor* input, const infr_tensor* initial_output_state,
                                const infr_tensor* initial_cell_state, const infr_lstm_fused_weights* weights,
                                const infr_lstm_fused_params* params, infr_tensor* output, infr_workspace* workspace);

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The parts of the graph object that the forward and the training
 * translation units both need: the operator table and three words of pointer
 * arithmetic.
 * @brief [zh]
 * 前向与训练两个编译单元都要用的那部分图对象：算子表与三行指针换算。
 * @since 0.1.0
 *
 * @note [en] This header exists because `infr_graph_backward` and
 * `infr_graph_step` live in their own translation unit, and the reason they do
 * is link-time trimming: a consumer that only infers pulls `graph_exec.o`, and
 * `graph_train.o` -- with the reverse bodies it registers -- never enters the
 * binary. Keeping the two halves in one object file would make that claim false
 * no matter how the symbols are named.
 * @note [zh] 这个头存在的原因是：`infr_graph_backward` 与 `infr_graph_step`
 * 单独占一个编译单元， 而它们单独占的原因就是链接期裁剪：只做推理的消费者只拉进
 * `graph_exec.o`， `graph_train.o`
 * 连同它注册的反向体根本不进二进制。把两半放回同一个目标文件，
 *            无论符号怎么命名，那个主张都不再成立。
 */

namespace infr_detail {

/* Three readings of a slot that both translation units need: `graph_exec`
 * dispatches with them and `graph_train` reverses with them. They live here for
 * the reason `shape_internal.hpp` gives for its own helpers -- a second copy of
 * "what shape does this slot describe" would drift from the first, and the
 * drift would be invisible until a graph with a legacy `rows`/`cols` slot was
 * trained.
 *
 * 两个编译单元都要的三种"读槽"：`graph_exec` 用它们派发、`graph_train`
 * 用它们求反向。放在这里的理由与 `shape_internal.hpp`
 * 为自己的助手写下的相同——"这个槽描述的是什么形状"的第二份拷贝必然会
 * 与第一份漂移，而漂移在一张带旧式 `rows`/`cols` 槽的图被训练之前是看不见的。
 */

/**
 * @brief [en] The slot's effective dtype; `0` is the migration value read as
 * f32.
 * @brief [zh] 槽的有效 dtype；`0` 是迁移值，读作 f32。
 * @note [en] Deciding that here and nowhere else is the point: the alternative
 * is `|| dtype == 0U` at every use site, which is how one migration becomes
 * permanent ambiguity.
 * @note [zh] 只在这一处决定它才是重点：另一种做法是每个使用点都写一遍 `|| dtype
 * == 0U`，而那正是 "一次迁移"变成"永久歧义"的方式。
 * @since 0.1.0
 */
inline infr_dtype slot_dtype(const infr_graph_slot& slot) { return slot.dtype == 0 ? INFR_DTYPE_F32 : slot.dtype; }

/* Shape-only concat validation used by the variadic handler so it does not need an
 * eight-element `infr_tensor` array (empty quant/data fields included) on its stack.
 *
 * 变长处理器使用的仅形状拼接校验，避免在栈上放八项 `infr_tensor` 数组（含空的 quant/data 字段）。 */
infr_status concat_output_shape_from_shapes(const infr_shape* const* shapes, const infr_concat_params* params,
                                            infr_shape* out_shape);

/**
 * @brief [en] The slot's quantisation kind, forced to `NONE` for a float slot.
 * @brief [zh] 槽的量化种类，浮点槽一律为 `NONE`。
 * @note [en] The pair `(dtype, kind)` is one decision, and letting a stale
 * `kind` on a float slot pick a quantised kernel is the failure this function
 * makes impossible; the float class comes from the shared dtype facts table
 * rather than a hard-coded f32 comparison.
 * @note [zh] `(dtype, kind)` 是**一个**决定，而让浮点槽上残留的 `kind`
 * 去挑一个量化内核，正是这个 函数要让它不可能发生的那种失败；浮点类别来自共享
 * dtype 事实表，而不是写死的 f32 比较。
 * @since 0.1.0
 */
inline infr_quant_kind slot_quant(const infr_graph_slot& slot) {
    return infr_detail_dtype_is_float(slot_dtype(slot)) != 0 ? INFR_QUANT_NONE : slot.quant.kind;
}

/**
 * @brief [en] The shape a slot describes: its own when it has one, the legacy
 * reading otherwise.
 * @brief [zh] 槽所描述的形状：有就用它自己的，否则按旧读法。
 * @note [en] `rank == 0` is the migration sentinel, documented on the member
 * itself. A slot with `rows` and `cols` was a matrix; one without was a flat
 * vector, and reading it as rank 1 keeps every element count right while giving
 * an operator a rank to work with.
 * @note [zh] `rank == 0` 是迁移哨兵，写在该成员自己的注释里。带 `rows`/`cols`
 * 的槽曾经是矩阵， 不带的曾经是平向量；读作 1
 * 维既让元素数保持正确，又给了算子一个可用的秩。
 * @since 0.1.0
 */
inline infr_shape slot_shape(const infr_graph_slot& slot) {
    if (slot.shape.rank != 0U) {
        return slot.shape;
    }
    infr_shape shape{};
    if (slot.rows != 0U && slot.cols != 0U) {
        uint32_t dims[2] = {slot.rows, slot.cols};
        (void)infr_shape_init(&shape, 2U, dims);
        return shape;
    }
    uint32_t dims[1] = {slot.elem_count};
    (void)infr_shape_init(&shape, 1U, dims);
    return shape;
}

/**
 * @brief [en] Compare two shapes field by field, including their element counts.
 * @brief [zh] 逐字段比较两个形状，包括元素数。
 * @param actual [en] Shape to test.
 * @param actual [zh] 待测试的形状。
 * @param expected [en] Shape the first must equal.
 * @param expected [zh] 第一个形状必须等于的形状。
 * @return [en] True when rank, dimensions and element count all match.
 * @return [zh] 秩、各维与元素数全部相同时为真。
 * @since 0.1.0
 */
inline bool shape_matches(const infr_shape& actual, const infr_shape& expected) {
    if (actual.rank != expected.rank || actual.elem_count != expected.elem_count) {
        return false;
    }
    for (uint32_t axis = 0U; axis < expected.rank; ++axis) {
        if (actual.dims[axis] != expected.dims[axis]) {
            return false;
        }
    }
    return true;
}

/**
 * @brief [en] A tensor view onto a slot's buffer, with its quantisation record copied in.
 * @brief [zh] 指向槽缓冲的张量视图，并拷入其量化记录。
 * @param slot [en] Slot metadata describing the tensor.
 * @param slot [zh] 描述该张量的槽元数据。
 * @param data [en] Slot buffer; must not be null.
 * @param data [zh] 槽缓冲；不得为空。
 * @return [en] The initialised tensor view.
 * @return [zh] 初始化后的张量视图。
 * @note [en] The quantisation record is copied because a composed operator such as
 * `slice` moves bytes and refuses when the two sides disagree about the mapping.
 * @note [zh] 量化记录一并拷入：`slice` 这类组合算子只搬字节，两侧映射不一致时会拒绝。
 * @since 0.1.0
 */
infr_tensor slot_view(const infr_graph_slot& slot, void* data);

/**
 * @brief [en] What each operator needs from the graph, in one table.
 * @brief [zh] 每个算子需要图提供什么，集中在一张表里。
 *
 * @note [en] `grad_op == nullptr` marks the ops whose reverse is computed by
 * the training unit itself, because the kernel contract has no shape: `fc`
 * cannot place a partial without
 *            `(M, N, K)`, `sum` cannot broadcast without the input's extent,
 * and `add`/`shift`'s partial with respect to either operand is 1 (their
 * reverse is a copy of `dy`, not a call). Marking them here -- rather than
 * letting `backward` report a missing registration -- is what keeps "how many
 * ops can this object differentiate" honest.
 * @note [zh] `grad_op == nullptr`
 * 标出反向由训练单元自己处理的算子，因为内核契约里没有形状： `fc` 没有 `(M, N,
 * K)` 不知道偏导落在哪，`sum` 不知道输入多大就无从广播，而 `add`/`shift`
 * 对任一操作数的偏导都是 1（它们的反向是把 `dy` 抄过去，不是一次调用）。
 *            在这里标出来——而不是让 `backward`
 * 报"未注册"——是为了让"本对象能对几个算子求导" 这个数字诚实。
 */
struct op_row {
    const char* op;
    const char* grad_op; /* nullptr: computed by the training unit */
    bool reads_output;   /* true: the reverse body reads the node's output (y),
                      false its input (z) */
    uint32_t arity;      /* input slots */
    /* A boundary operator: its input and output slots may be **different
   * dtypes**, and the kernel it dispatches to is keyed by the *input* dtype
   * (the registry instantiates `quantize` on f32 and `dequantize` on i8). Every
   * other operator keeps one dtype per node -- an int8 body casts its pointers
   * without looking, so a mixed node outside this table would produce silent
   * garbage. That is why this is a table cell and not a string comparison at
   * the use site (ADR-010/ADR-011).
   *
   * 边界算子：它的输入槽与输出槽**可以不是同一个
   * dtype**，且它派发到的内核按**输入** dtype 建键（注册表把 `quantize`
   * 实例化在 f32 上、`dequantize` 在 i8 上）。其余算子仍是一节点一 dtype——int8
   * 内核体直接强转指针，于是表外的混合节点会产出静默的垃圾。所以这是一个表单元
   * 而不是使用点上的字符串比较（ADR-010/ADR-011）。 */
    bool mixed_dtype = false;
    /* A **composed** row: its forward is a routine the graph calls itself
   * (`infr_slice_f32` and friends) rather than a body it looks up in the
   * registry. Such a row exists so `init` can accept the node at all -- it
   * refuses any name it cannot find here -- and so the training unit can say
   * *why* it refuses the reverse instead of failing on a null body lookup.
   *
   * **组合**行：它的前向是图层自己调用的例程（`infr_slice_f32`
   * 之类），不是它去注册表里查的 体。这一行存在的理由是让 `init`
   * 能接受这个节点（它拒绝任何在这里找不到的名字），也让训练单元
   * 能说出**为什么**拒绝反向，而不是在一个空体查询上失败。 */
    bool composed = false;
    /* The **fewest** input slots the node may have; 0 means "exactly `arity`".
   * Only an operator with an optional operand needs this, and `conv2d` is the
   * first: its bias may be absent, and demanding a zero-filled bias slot so
   * that one number can equal another would spend memory on a 128 KiB part to
   * satisfy a validation rule.
   *
   * 节点至少需要的输入槽数；0 表示"恰好
   * `arity`"。只有带可选操作数的算子需要它，而 `conv2d` 是
   * 第一个：偏置可以缺席，而为了"一个数与另一个数相等"去要求一个填零的偏置槽，会在
   * 128 KiB 的片子上 为一条校验规则花掉内存。 */
    uint32_t arity_min = 0;
    /* The input slot that carries **indices** rather than data, or `UINT32_MAX`
   * for none. An embedding's second operand is a list of token ids: it is int32
   * while the rest of the node is f32, so it is the one place where "one dtype
   * per node" cannot hold and still describe the operator. The exemption is a
   * table cell for the same reason `mixed_dtype` is -- a name comparison at the
   * check site would be a second, silent definition of which operators carry an
   * index.
   *
   * Note what this cell does **not** say: it does not say the operand must be
   * int32. That is the operator's own validation, which returns
   * `INVALID_ARGUMENT` (the caller built it wrong) rather than `UNSUPPORTED`
   * (this version cannot express it).
   *
   * 装着**下标**而不是数据的输入槽，没有则为
   * `UINT32_MAX`。嵌入的第二操作数是一串 token id：它是 int32、节点其余部分是
   * f32，这是"一节点一 dtype"唯一撑不住的地方。这个豁免是表单元，理由与
   * `mixed_dtype`
   * 相同——在检查点上比较名字会是"哪些算子带下标"的第二份、静默的定义。
   *
   * 注意这一格**没有**说的事：它没说那个操作数必须是
   * int32。那是算子自己的校验，它返回 `INVALID_ARGUMENT`（调用方搭错了）而不是
   * `UNSUPPORTED`（这个版本表达不了）。 */
    uint32_t index_operand = UINT32_MAX;
    /* A composed row whose reverse the **training unit** computes. Without this
   * cell the unit would have to name the operators it can reverse, and that
   * list grows with every composed row that gains a reverse -- which is exactly
   * the name comparison this table exists to avoid. `false` therefore means
   * "this composed row is a place a reverse could attach, not a reverse": the
   * unit refuses it with a reason instead of reporting a missing registration.
   *
   * 反向由**训练单元**计算的组合行。没有这一格，训练单元就只能把"它能反向的算子"写成名单，而那份
   * 名单会随着每个接上反向的组合行一起变长——正是这张表要避免的那种名字比较。所以
   * `false` 的意思是
   * "这一行是反向可以挂上去的位置，不是反向本身"：训练单元带着理由拒绝它，而不是报"漏了注册"。
   */
    bool reverse_in_unit = false;
    /* How many output slots this row declares; 1 for everything but `svdf`. The
   * graph refuses `node.output_count != row->outputs`, so a row that says 1
   * keeps exactly the refusal it always had, and a row that says 2 accepts a
   * second slot **and nothing else changes**: every existing row reads 1 here,
   * so every existing graph takes the same path with the same comparison
   * result.
   *
   * `svdf` is the one row that needs 2, and the reason is checkable rather than
   * stylistic: `infr_svdf_f32` writes the activations into `output` and
   * **then** shifts the delay line in `state`, so the two cannot be the same
   * slot -- aliasing them would destroy the output.
   *
   * 这一行声明几个输出槽；除 `svdf` 外都是 1。图层拒绝 `node.output_count !=
   * row->outputs`，所以 声明 1 的行保有的正是它一直有的那条拒绝，而声明 2
   * 的行接受第二个槽、**别的什么都不变**：每一 个既有行在这里都读到
   * 1，于是每一张既有图走的都是同一条路、同一个比较结果。
   *
   * 需要 2 的只有 `svdf`，理由是可核对的而不是风格上的：`infr_svdf_f32`
   * 把激活写进 `output`、
   * **然后**才在 `state`
   * 里移位延迟线，所以两者不能是同一个槽——别名会把输出毁掉。 */
    uint32_t outputs = 1U;
    /* A row whose **output** is an index-typed slot rather than a computed
   * tensor: `shape` writes dims as int32, which is data about the tensor rather
   * than a value from it. Same reasoning as `index_operand` and the same shape
   * of exception -- the cell says "this row's dtype rule has one exemption",
   * and the operator's own validation says what the exempt slot must be.
   *
   * 输出是**下标类型**的槽而不是算出来的张量的行：`shape` 把各轴长度写成
   * int32，那是关于这个张量的 数据，不是从它算出来的值。理由与 `index_operand`
   * 相同，例外的形状也相同——这一格说的是"这一行的 dtype
   * 规则有一处豁免"，而豁免的槽必须是什么类型由算子自己的校验说。
   */
    bool index_output = false;
    /* The input slot that carries an **int32 accumulator** rather than a
   * quantised sample: the bias of an int8 convolution. It is the third shape of
   * the same exception -- `index_operand` says "this operand selects a row",
   * `index_output` says "this output is data *about* the tensor", and this one
   * says "this operand is added to an accumulator, so it has no scale".
   *
   * It is a separate cell rather than a reuse of `index_operand` because the
   * two answer different questions and merging them would let a bias pass as an
   * index (or an index as a bias) with nothing to catch it. Without the cell an
   * int8 convolution cannot be a graph node at all: the "one dtype per node"
   * rule below compares every operand to the output's dtype, and an int8 output
   * with an int32 bias is exactly the case it refuses.
   *
   * 装着 **int32 累加量**而不是量化采样的输入槽：int8
   * 卷积的偏置。它是同一个例外的第三种形状—— `index_operand`
   * 说的是"这个操作数选一行"，`index_output` 说的是"这个输出是关于张量的数据"，
   * 而这一格说的是"这个操作数加进累加器，所以它没有 scale"。
   *
   * 它是**独立**的一格而不是复用
   * `index_operand`，因为两者回答的是不同的问题，合并之后就再没有东西
   * 阻止一个偏置被当成下标（或反过来）。没有这一格，int8
   * 卷积根本无法成为图节点：下面那条"一节点一
   * dtype"规则把每个操作数都比到输出的 dtype 上，而 int8 输出配 int32
   * 偏置正是它拒绝的情形。
   */
    uint32_t i32_operand = UINT32_MAX;
    /* The input slot that carries a **float table** rather than a sample: the
   * per-group scales of a packed weight. It is the fourth shape of the same
   * exception -- `index_operand` says "this operand selects a row",
   * `index_output` says "this output is data *about* the tensor",
   * `i32_operand` says "this operand is added to an accumulator", and this one
   * says "this operand *describes* the other one".
   *
   * It has to be a cell because the mixed-dtype rule compares every operand to
   * the first one, and that comparison is right for the two boundary operators
   * it was written for: `quantize` and `dequantize` each have **one** operand,
   * so the rule never had a second operand to look at. A packed-weight decode
   * has two, and they are deliberately of different types -- refusing it here
   * was the whole reason a hand-built `dequantize_i4` graph answered
   * `UNSUPPORTED` while the body it dispatches to was registered.
   *
   * What the cell does **not** say: that the operand may be any float slot with
   * any extent. Its dtype and its length are the operator's own validation,
   * which answers `INVALID_ARGUMENT` (the caller built it wrong) rather than
   * `UNSUPPORTED` (this version cannot express it) -- the same split
   * `index_operand` documents.
   *
   * 装着**浮点表**而不是采样的输入槽：打包权重的逐组 scale。它是同一个例外的第
   * 四种形状——`index_operand` 说的是"这个操作数选一行"，`index_output` 说的是
   * "这个输出是关于张量的数据"，`i32_operand` 说的是"这个操作数加进累加器"，
   * 而这一格说的是"这个操作数**描述**另一个"。
   *
   * 它必须是一格，因为混合精度规则把每个操作数都比到第一个上，而那个比较对它
   * 写的两个边界算子是对的：`quantize` 与 `dequantize` 各自只有**一个**操作数，
   * 规则从来没有第二个操作数可看。打包权重的解码有两个，而且刻意不同类——在这里
   * 拒掉它，正是手搭的 `dequantize_i4` 图答 `UNSUPPORTED`、而它派发到的体却已注册
   * 的全部原因。
   *
   * 这一格**没有**说的事：那个操作数可以是任意范围的任意浮点槽。它的 dtype 与长度
   * 是算子自己的校验，返回 `INVALID_ARGUMENT`（调用方搭错了）而不是 `UNSUPPORTED`
   * （这个版本表达不了）——与 `index_operand` 写下的同一处分界。 */
    uint32_t float_operands = 0U;
};

inline constexpr op_row kOps[] = {
#if defined(KAT_K_OPS_TABLE)
/* `KAT_K_OPS_TABLE` is an unquoted path passed by the KAT build; the two-step
 * stringify produces the `"..."` spelling `#include` needs and keeps cppcheck
 * from reading the directive as an empty include.
 *
 * `KAT_K_OPS_TABLE` 是 KAT 构建传入的不带引号路径；两级字符串化给出 `#include`
 * 需要的 `"..."` 拼法，也让 cppcheck 不会把这条指令读成空的 include。 */
#define INFR_KAT_OPS_STR_(text) #text                  /* NOLINT(cppcoreguidelines-macro-usage) */
#define INFR_KAT_OPS_STR(text) INFR_KAT_OPS_STR_(text) /* NOLINT(cppcoreguidelines-macro-usage) */
#include INFR_KAT_OPS_STR(KAT_K_OPS_TABLE)
#else
    {"relu", "relu_grad", false, 1U},
    {"exp", "exp_grad", true, 1U},
    {"sigmoid", "sigmoid_grad", true, 1U},
    {"tanh", "tanh_grad", true, 1U},
    {"rsqrt", "rsqrt_grad", true, 1U},
    /* `copy`'s partial is one and its reverse is `dy` itself, so it is computed
     * by the training unit rather than looked up: the copy *kernel* copies its
     * input, which is the forward, and handing it to the reverse pass made it
     * copy the node's **value** into the gradient. That looked plausible -- a
     * gradient of the right shape with the right magnitude -- and the Python
     * consumer found it on its first run.
     *
     * `copy` 的偏导是 1、反向就是 `dy`
     * 本身，所以由训练单元自己算而不是查表：copy **内核**拷的是它的
     * 输入（那是前向），把它交给反向趟会让它把节点的**值**拷进梯度。那看起来很像——形状与量级都对的
     * 梯度——而 Python 消费者第一次跑就抓到了它。 */
    {"copy", nullptr, false, 1U},
    {"sum", nullptr, false, 1U},
    /* `max` is a node because the compositions that need it exist (`softmax` in
     * its stable form and `attention` both subtract a row maximum before
     * exponentiating), and a chain that cannot name its reduction cannot be
     * built. Its own matrix cell stays `no-grad` and this row routes **no**
     * gradient: the kernel returns the value, not the index, so there is
     * nothing to route to.
     *
     * That is exact wherever the maximum is used as a *shift*, which is the
     * only way these compositions use it: `exp(s - m) / sum(exp(s - m))` is
     * invariant to a constant shift, so the derivative of `m` cancels and
     * treating it as a constant gives the true Jacobian. It would be wrong for
     * a maximum whose *value* is an output -- which is why the `max` cell keeps
     * its own `no-grad`, and why a composed row that carries gradient through
     * it says so in its note rather than claiming the operator is
     * differentiable in general.
     *
     * `max` 是节点，因为需要它的组合确实存在（稳定形式下的 `softmax` 与
     * `attention` 都在取指数前
     * 减一行最大值），而一条说不出它那个归约的链根本搭不起来。它自己的矩阵格仍是
     * `no-grad`，这一行
     * **不路由**梯度：内核返回的是值不是下标，没有可路由的目标。
     *
     * 只要最大值被当作**平移量**用，这个做法就是精确的，而这些组合里它也只有这一种用法：
     * `exp(s - m) / sum(exp(s - m))` 对常数平移不变，所以 `m`
     * 的导数相消，把它当常数得到的就是真实 的
     * Jacobian。若最大值的**结果本身是输出**，这样做就是错的——这正是 `max`
     * 那一格保留自己的
     * `no-grad`、也正是一条经由它求导的组合行要在注释里写明这一点的原因，而不是声称该算子一般可微。
     */
    {"max", nullptr, false, 1U},
    {"mul", "mul_grad", false, 2U},
    /* The four elemental binary operators (B1). None of them gets a `<op>_grad`
     * body, and the reason is the same one `add`/`shift` already carry: their
     * reverses are arithmetic on values the training unit is holding. `sub` is
     * a sign per side; `maximum`/`minimum` are a *masked* copy of `dy`; `div`
     * needs an **asymmetric** pair of formulas (`dy/b` against `-dy*a/b^2`)
     * that one body with one output cannot express. A registered body would
     * also have to be handed three things -- this side's operand, the other,
     * and `dy` -- where every existing reverse takes two, so the third would
     * exist for these rows alone.
     *
     * 四个逐元素二元算子（B1）。都不另设 `<op>_grad` 体，理由与 `add`/`shift`
     * 已有的那条相同： 它们的反向是训练单元本来握着的值上的算术。`sub`
     * 是一侧取符号，`maximum`/`minimum` 是 `dy` 的**掩码拷贝**，`div`
     * 需要一对**不对称**的公式（`dy/b` 与 `-dy*a/b^2`），一个体一个
     * 输出表达不了。已注册的体还得被交三样东西——本侧操作数、另一个、`dy`——而现有每个反向体只
     * 拿两样，那第三样只为这几行存在。 */
    {"sub", nullptr, false, 2U},
    {"maximum", nullptr, false, 2U},
    {"minimum", nullptr, false, 2U},
    {"div", nullptr, false, 2U},
    /* `slice` is the first composed operator a node can name. Its geometry
     * arrives in the node's `params` (an `infr_slice_params`) and the axis
     * lengths in the slots' shapes, which is what `infr_graph_slot.shape` was
     * added for.
     *
     * `slice` 是第一个可以被节点点名的组合算子。它的几何随节点的 `params`
     * 到达（一个 `infr_slice_params`），各轴长度随槽的 shape
     * 到达——`infr_graph_slot.shape` 正是为此而加。 */
    {"slice", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/true},
    /* `transpose` is the last layout row to become a node, and the only one
     * whose backward moves a model that has something to learn
     * (the gradient-coverage report: 26 -> 28 usable). It walks a permutation,
     * so both directions need `infr_transpose_params` and the input's rank --
     * the same pair the routine needs, which is why the plan is shared rather
     * than re-derived.
     *
     * `transpose`
     * 是最后一个变成节点的布局行，也是唯一一个反向能推动"有东西可学"的模型的
     * （覆盖率报告：可学 26 →
     * 28）。它走的是一次置换，所以两个方向都需要 `infr_transpose_params`
     * 与输入的秩——与例程需要的同一对，这也是置换被共享而不是重推的原因。 */
    {"transpose", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/true},
    /* `mean` has **no parameters at all**: its geometry is entirely in the two
     * shapes (`[1,H,W,C]` ->
     * `[1,1,1,C]`), so the node needs nothing but its operand. It is also the
     * row the better instrument named: models exactly one dispatchable row
     * short of running lack `lstm_fused` 4, `svdf` 2, `mean` 2 and `custom` 1
     * -- and this is the only one of the four that is work rather than a
     * boundary or a recurrence.
     *
     * `mean` **完全没有参数**：它的几何全在两个形状里（`[1,H,W,C]` →
     * `[1,1,1,C]`），所以节点除了它的
     * 操作数什么也不需要。它同时也是更好的那台仪器点名的那一行：恰好差一个可派发行就能跑的模型缺的是
     * `lstm_fused` 4、`svdf` 2、`mean` 2、`custom`
     * 1——而四个里只有这一个既是活、又不是边界或递推。 */
    {"mean", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/true},
    /* `shape` is the operator that returns **data about a tensor rather than
     * from it**: one int32 slot holding the input's extents. Like `mean` it
     * needs no `params` -- everything it reports is in the operand's own slot
     * -- and like `embedding`'s index operand it is the one place the "one
     * dtype per node" rule cannot hold, which is what `index_output` records.
     *
     * `shape` 是那个返回**关于张量的数据而不是从张量算出的值**的算子：一个
     * int32 槽，装着输入的各轴 长度。与 `mean` 一样它不需要
     * `params`——它报告的一切都在操作数自己的槽里；而与 `embedding` 的
     * 下标操作数一样，它是"一节点一 dtype"唯一撑不住的地方，那正是
     * `index_output` 记下的事。 */
    /* `lut` is a kernel row, not a composed one: the whole operator is one body that reads a
     * 256-entry table and writes the byte it found. What the graph contributes is the check the
     * kernel cannot make -- that operand two **is** those 256 bytes -- which is why the row carries
     * arity 2 and nothing else: no parameters, no rounding, no workspace.
     *
     * `lut` 是内核行而不是组合行：整个算子就是一个读 256 项表、写下它找到的那个字节的体。图贡献的是
     * 内核做不了的那个检查——第二个操作数**就是**那 256 个字节——这也是这一行只需要元数 2 的原因：
     * 没有参数、没有舍入、没有工作区。 */
    {"lut", nullptr, false, 2U, /*mixed_dtype=*/false, /*composed=*/false},
    {"shape", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/false, /*outputs=*/1U,
     /*index_output=*/true},
    /* `reshape` is the second row that assembles nothing, and its nothing is a
     * different one: `shape` produces **metadata about** a tensor, `reshape`
     * produces **the same tensor under another shape**. No bytes move, none are
     * allocated (init points the output slot at the input's buffer and skips
     * its allocation, which is where a view differs from a copy in the only
     * place anyone can see it -- the budget), so there is no kernel to call and
     * no routine to compose. What init does check is the thing a view cannot do
     * silently: a shape whose axis boundaries fall where the input's never did
     * would have to reorder elements to be true, and that is refused rather
     * than papered over.
     *
     * `reshape`
     * 是第二条什么都不组合的行，而它的"什么都不"是另一种：`shape` 产出**关于**一个张量的
     * 元数据，`reshape` 产出**同一个张量换一种形状**。没有字节移动、也没有字节被分配（init 把
     * 输出槽指向输入的缓冲并跳过它的分配，视图与拷贝的差别正是体现在这唯一能被看见的地方——
     * 预算），所以没有内核可调、也没有例程可组合。init 检查的是视图没法静默做到的那件事：
     * 一条轴边界落在输入从未落过的位置上的形状，要成立就得重排元素——这种形状被拒绝而不是被
     * 糊过去。 */
    {"reshape", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/false, /*outputs=*/1U,
     /*index_output=*/false},
    /* `lstm_fused` takes **fifteen** operands, and that is the whole reason it
     * could not be a node before: its twelve weights are separate tensors
     * (`infr_lstm_fused_weights` holds twelve pointers), and a node's `inputs`
     * is an array -- so `arity` is all that was missing, not a new concept.
     * Three operands are activations (input, `h_0`, `c_0`) and twelve are
     * parameters.
     *
     * Note what this row does **not** need: an in-out state. The routine is a
     * whole unrolled sequence with no state kept between calls, so nothing
     * aliases. `svdf` is the operator that does need aliasing, and it is a
     * separate decision.
     *
     * `lstm_fused`
     * 吃**十五个**操作数，而这正是它此前不能成为节点的全部原因：它的十二份权重是彼此独立的
     * 张量（`infr_lstm_fused_weights` 装着十二个指针），而节点的 `inputs`
     * 本来就是个数组——所以缺的只是
     * `arity`，不是一个新概念。三个操作数是激活（输入、`h_0`、`c_0`），十二个是参数。
     *
     * 注意这一行**不需要**什么：不需要 in-out
     * 状态。该例程是整条展开的序列、调用之间不留状态，所以没有
     * 任何别名。真正需要别名的是 `svdf`，那是一个独立的决定。 */
    {"lstm_fused", nullptr, false, 15U, /*mixed_dtype=*/false,
     /*composed=*/true, /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/false},
    /* `svdf` is the only row with **two** output slots: the activations and the
     * advanced delay line. Its operand list is `{input, weights_feature,
     * weights_time, state, bias?}` -- the state sits at index 3 and is also
     * `outputs[1]`, which is what "in-out" means here: one slot that the
     * routine reads and then writes. Bias is last and optional, exactly as
     * `conv2d`'s is, so the operand that may be absent is not the one whose
     * index matters.
     *
     * `svdf` 是唯一有**两个**输出槽的行：激活与推进后的延迟线。它的操作数列表是
     * `{input, weights_feature, weights_time, state, bias?}`——state 在索引
     * 3，同时也是 `outputs[1]`，
     * 这就是这里"双向"的含义：一个例程先读、后写的槽。偏置在最后且可选，与
     * `conv2d` 的偏置一样，于是 "可能缺席的那个操作数"不是"下标要紧的那个"。 */
    {"svdf", nullptr, false, 5U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/4U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/false, /*outputs=*/2U},
    /* Two equal halves along one axis, with two outputs. The second row in the table that writes
     * more than one slot (the first is `svdf`), and the second whose operand count is fixed at one:
     * there is nothing to concatenate and nothing to add, only an extent to halve.
     *
     * 沿一条轴切成两个相等的半，两个输出。表里第二个写多个槽的行（第一个是 `svdf`），也是第二个操作数
     * 固定为一个的行：没有要拼接的东西、没有要加的东西，只有一条要减半的长度。 */
    {"split", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/false, /*outputs=*/2U},
    /* `pad` is the second composed row a node can name. It needs no workspace,
     * so unlike `slice` it borrows nothing from the graph -- the only thing it
     * needs that a kernel cannot supply is the rank, and that is what
     * `infr_graph_slot.shape` is for.
     *
     * `pad` 是第二个可以被节点点名的组合行。它不需要工作区，所以与 `slice`
     * 不同，它不从图那里借用 任何东西——它唯一需要、而内核给不了的是秩，而那正是
     * `infr_graph_slot.shape` 的用途。 */
    {"pad", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/true},
    /* `softmax` is the third. It needs a workspace of `dim(axis) + 2` floats,
     * which the graph lends the same way it does for `slice` -- and it
     * preserves the shape, so its validation is the cheapest of the three:
     * output extents must equal input extents, and the axis must be inside the
     * rank.
     *
     * `softmax` 是第三个。它需要 `dim(axis) + 2` 个 float 的工作区，图层像对
     * `slice` 那样借给它——
     * 而它保持形状，所以三个里它的校验最便宜：输出尺寸必须等于输入尺寸，轴必须在秩之内。
     */
    {"softmax", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true},
    /* `conv2d` is the largest of them and the first with an optional operand:
     * `inputs[0]` is the NHWC input, `inputs[1]` the filter and `inputs[2]`,
     * when present, the bias. Two or three.
     *
     * `conv2d` 是这些里最大的一个、也是第一个带可选操作数的：`inputs[0]` 是
     * NHWC 输入、 `inputs[1]`
     * 是滤波器、`inputs[2]`（若存在）是偏置。两个或三个。 */
    {"conv2d", nullptr, false, 3U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/2U, /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/true,
     /*outputs=*/1U, /*index_output=*/false, /*i32_operand=*/2U},
    /* `dwconv2d` shares that row's dispatch: one routine, one branch, and the
     * group count is the only thing that separates them.
     *
     * `dwconv2d` 与那一行共用派发：一个例程、一个分支，分开它们的只有组数。 */
    {"dwconv2d", nullptr, false, 3U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/2U, /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/true,
     /*outputs=*/1U, /*index_output=*/false, /*i32_operand=*/2U},
    /* `concat` is the first **variadic** composed node: two to eight operands
     * joined along one axis. The upper bound is a stack array's size, not a
     * property of the operator -- eight is what the models here concatenate at
     * most, and a model that needs more gets a clear refusal instead of a
     * silent truncation.
     *
     * `concat`
     * 是第一个**变长**的组合节点：两到八个操作数沿一条轴拼接。上界是一块栈数组的尺寸，不是
     * 算子的属性——八是本仓见过的模型最多拼的个数，需要更多的模型会得到一次明确的拒绝，而不是静默截断。
     */
    {"concat", nullptr, false, 8U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/2U},
    /* `pack` is the second variadic composed node and the only one that gives
     * the result an axis none of its operands has: TFLite's `PACK` stacks N
     * tensors along a **new** axis, so the axis is a position in the output
     * rather than in the input. That is the whole reason it could not be
     * spelled as `concat` -- same bytes moved, different geometry -- and why
     * the arity bound lives here (eight, the same stack array) while the axis
     * and the count travel in `infr_pack_params`.
     *
     * Its forward needs no routine and no new kernel: every run is a `copy`
     * call, so the row says `uses: [copy]` and the graph walks the runs. A
     * one-operand stack is legal and is an insert of a length-1 axis, which is
     * what a importer produces after folding a single-input pack.
     *
     * `pack`
     * 是第二个变长组合节点，也是唯一一个给结果一条它任何操作数都没有的轴的：TFLite
     * 的 `PACK` 把 N
     * 个张量沿一条**新**轴堆起来，所以那条轴是输出里的位置、不是输入里的。这正是它没法拼作
     * `concat`
     * 的全部原因——搬的字节一样、几何不一样——也是元数上界放在这里（八，与那块栈数组同源）
     * 而轴与个数走 `infr_pack_params` 的原因。
     *
     * 它的前向不需要例程、也不需要新内核：每一段都是一次 `copy`
     * 调用，所以这一行写 `uses: [copy]`、
     * 由图层走这些段。单操作数堆叠是合法的，就是插入一条长度为 1
     * 的轴，也是导入器折掉单输入 pack 之后 得到的东西。 */
    {"pack", nullptr, false, 8U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/1U},
    /* `max_pool2d` was the last composed row a model was waiting on: one model
     * in the corpus has every operator as a matrix row and every one of them
     * dispatchable except this one, which is what the instrument prints as
     * "needs a routine call, not a graph". The routine already existed and
     * takes exactly one operand plus `infr_pool_params`, so the row costs a
     * table entry, a shape check against `infr_max_pool2d_output_shape` and one
     * call -- the same shape of work as `mean`, with a window instead of a
     * reduction.
     *
     * `max_pool2d`
     * 是模型最后等着的那个组合行：语料里有一个模型每个算子都是矩阵里的一行、每个都能
     * 派发、只差这一个——那正是仪器印成"需要一个例程调用而不是一张图"的东西。例程本来就有，只吃一个
     * 操作数外加 `infr_pool_params`，所以这一行的代价是一条表项、一次对着
     * `infr_max_pool2d_output_shape` 的形状检查和一次调用——与 `mean`
     * 同形的工作量，用一个窗口换掉一个归约。 */
    {"max_pool2d", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U},
    /* `resize` is the row every detection model waited on and no instrument
     * counted: it has been a composed row **with** a body, a blob op code, an
     * ONNX translation and both dtype pairs for months, and had no branch -- so
     * a graph could not name it, and the models that need it (the PAN upsample
     * in every YOLO, the proto branch in the v5 segmentation head) were
     * reported as blocked on an operator the library already serves. The row
     * costs one table entry, a shape check against `infr_resize_output_shape`
     * and one call, exactly like `max_pool2d`.
     *
     * `resize`
     * 是每个检测模型都在等、却没有一个仪器在数的行：它作为组合行同时有实现体、blob
     * 操作 码、ONNX 翻译和两种 dtype
     * 配对已经好几个月，就是没有分支——于是图点不了它的名，而需要它的那
     * 些模型（每个 YOLO 的 PAN 上采样、v5 分割头的 proto
     * 分支）被报成"被一个库已经服务的算子挡
     * 住"。这一行的代价是一条表项、一次对着 `infr_resize_output_shape`
     * 的形状检查和一次调用，与 `max_pool2d` 完全同形。 */
    {"resize", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U},
    /* `transpose_conv` has the same operand shape as `conv2d` -- input, filter,
     * optional bias -- and its own routine, because a transposed convolution is
     * not a convolution with different numbers.
     *
     * `transpose_conv` 的操作数与 `conv2d`
     * 同形——输入、滤波器、可选偏置——但它有自己的例程，因为
     * 转置卷积不是一个换了数字的卷积。 */
    {"transpose_conv", nullptr, false, 3U, /*mixed_dtype=*/false,
     /*composed=*/true, /*arity_min=*/2U, /*index_operand=*/UINT32_MAX,
     /*reverse_in_unit=*/false, /*outputs=*/1U, /*index_output=*/false,
     /*i32_operand=*/2U},
    /* `embedding` is the only node whose second operand is an **index** rather
t han a tensor: `inputs[0]`
     * is the `[vocab, dim]` table and `inputs[1]` an int32 slot of token ids. T
hat slot is why the row
     * exists at all -- the gather was always expressible, the vocabulary just
ha d no word for "a slot
     * whose elements are not floats until now".
     *
     * `embedding` 是唯一一个第二操作数是**下标**而不是张量的节点：`inputs[0]`
是
`[vocab, dim]` 表，
     * `inputs[1]` 是一个装着 token id 的 int32
槽。这一行之所以存在就是因为那个槽 ——汇聚本来就表达得
     * 出来，只是词汇里一直没有"一个元素不是浮点的槽"这个词。 */
    {"embedding", nullptr, false, 2U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/1U, /*reverse_in_unit=*/true},
    /* `rope` takes three tensors -- input, `cos`, `sin` -- and reads the table
r ows its parameters name.
     * The rotation itself happens inside the routine, so the graph needs no per
mute node to describe it;
     * the "permutation" was never a permutation of slots.
     *
     * `rope` 吃三个张量——输入、`cos`、`sin`——并读取参数点名的那些表行。旋转本身
发生在例程内部，
     * 所以图不需要 permute 节点来描述它；那个"重排"从来不是槽的重排。 */
    {"rope", nullptr, false, 3U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/true},
    /* The product `fc` cannot express: `inputs = [a, b]`, both tensors, neither
     * of them an index or a static weight. It is `composed` because its forward
     * is `infr_matmul_f32` rather than a body the registry holds, and `arity`
     * is 2 because a product has two operands -- the optional `arity_min` is
     * not needed, since omitting either operand is not a product.
     *
     * `fc` 表达不了的那个乘积：`inputs = [a,
     * b]`，两个都是张量，都不是下标、也不是静态权重。 它是
     * `composed`，因为它的前向是 `infr_matmul_f32`
     * 而不是注册表里的一个体；`arity` 是 2， 因为乘积有两个操作数——不需要可选的
     * `arity_min`，缺任一操作数就不是乘积。
     *
     * `reverse_in_unit` is `false` on purpose: `matmul` has no reverse body yet
     * (`grad: todo` in the matrix), so the training unit must report "not
     * differentiable" rather than look one up and fail on a null.
     *
     * `reverse_in_unit` 故意是 `false`：`matmul` 目前没有反向体（矩阵里 `grad:
     * todo`），所以 训练单元应当报"不可微"，而不是去查一个空体。
     *
     * `reverse_in_unit` is **true** now: the reverse is `dA = G * B'` and `dB = A^T * G`, written out
     * per `transpose_b` in the training unit, and `GradMatmul` checks both settings against a double
     * reference. It was false while the row claimed `grad: todo`, and the cell is what changed.
     *
     * `reverse_in_unit` 现在是 **true**：反向是 `dA = G * B'`、`dB = A^T * G`，在训练单元里按
     * `transpose_b` 分别写出，而 `GradMatmul` 对两种取值都拿双精度参照校验。它在这一行还是
     * `grad: todo` 时是 false——变的是这一格。
     */
    {"matmul", nullptr, false, 2U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U, /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/true},
    /* `leaky_relu` is a kernel with its own matrix row
     * (`src/kernel/scalar/leaky_relu.c`), so the node adds nothing but a name:
     * the generic dispatch hands `inputs[0]` and `inputs[1]` to the registered
     * body, and the slope is the second operand -- exactly the arrangement the
     * kernel contract states. Before this row a blob naming it was refused by
     * `infr_graph_init`, so the operator existed but the product could not
     * reach it.
     *
     * `leaky_relu`
     * 是带自己矩阵行的内核（`src/kernel/scalar/leaky_relu.c`），所以节点只加一个名字：
     * 通用分派把 `inputs[0]` 与 `inputs[1]`
     * 交给注册的体，斜率就是第二操作数——正是内核契约写下的
     * 安排。在这一行之前，点名它的 blob 会被 `infr_graph_init`
     * 拒绝，于是算子存在、产品却够不到它。 */
    {"leaky_relu", "leaky_relu_grad", false, 2U},
    {"relu6", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true},
    {"hard_swish", nullptr, false, 1U, /*mixed_dtype=*/false, /*composed=*/true},
    /* The three structured operators a decoder needs. They were C APIs with matrix rows and
     * no node, so a graph could not name them -- the superset audit found
     * that the decoder graph only ran through the test-side interpreter. The node adds dispatch, not
     * arithmetic: the routines themselves are unchanged.
     *
     * 解码器需要的三个结构化算子。它们一直是带矩阵行的 C API、却没有节点，于是图点不了名
     * ——超集对账发现解码器图只靠测试侧解释器在跑。节点加的是分派，
     * 不是算术：例程本身一字未改。 */
    {"rms_norm", nullptr, false, 2U, /*mixed_dtype=*/false, /*composed=*/true},
    /* `layer_norm` is `rms_norm`'s sibling with the mean subtracted, and the difference that matters
     * to the node table is its **optional** second weight: the routine takes `(input, scale?, bias?)`,
     * so the arity is a range -- two operands are "input and scale", three add the bias, and there is
     * no spelling for "bias without scale" because the C API has none either.
     *
     * `layer_norm` 是 `rms_norm` 的兄弟，只多减了一个均值；对节点表有意义的差别是它**可选**的第二
     * 份权重：例程吃 `(input, scale?, bias?)`，所以元数是一个区间——两个操作数是"输入与 scale"，
     * 三个再加上 bias，而没有"只有 bias 没有 scale"的拼法，因为 C API 也没有。 */
    {"layer_norm", nullptr, false, 3U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/2U},
    {"attention", nullptr, false, 3U, /*mixed_dtype=*/false, /*composed=*/true},
    {"attention_cache", nullptr, false, 5U, /*mixed_dtype=*/false, /*composed=*/true},
    {"add", nullptr, false, 2U},
    {"shift", nullptr, false, 2U},
    {"scale", nullptr, false, 2U},
    /* `fc` takes an **optional third operand**: the bias. It was two for a long time, and the reason
     * recorded then was that a biased fully-connected node could be expressed as two nodes -- except
     * it cannot, because `add` has no broadcast and a bias row over `rows` columns is exactly a
     * broadcast. A real exported classifier found it: `onnx/models`' resnet18 ends in
     * `Gemm(A, W, b)` and every standard ResNet/SqueezeNet/VGG export does the same, so refusing the
     * third operand refused the shape of every image classifier in the world.
     *
     * `fc` 带一个**可选的第三操作数**：偏置。它长期是 2，当时的理由是一个带偏置的全连接到节点可以拆成
     * 两个节点——但拆不了：`add` 没有广播，而“一行偏置铺满 `rows` 行”正是广播。一份真模型找到了它：
     * `onnx/models` 的 resnet18 以 `Gemm(A, W, b)` 结尾，而每个标准 ResNet/SqueezeNet/VGG 导出都
     * 一样，于是拒绝第三操作数等于拒绝了世界上每一种图像分类器的形状。 */
    {"fc", nullptr, false, 3U, /*mixed_dtype=*/false, /*composed=*/false, /*arity_min=*/2U,
     /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/false, /*outputs=*/1U,
     /*index_output=*/false, /*i32_operand=*/2U},
    /* The two boundary operators a mixed-precision graph is built from
     * (ADR-011): f32 -> i8 and i8 -> f32. Their arithmetic was already in the
     * registry; what was missing was permission to have an input and an output
     * of different types in one node.
     *
     * 混合精度图由这两个边界算子搭成（ADR-011）：f32 -> i8 与 i8 ->
     * f32。它们的算术早就在注册表里，
     * 缺的只是"一个节点的输入与输出允许不同类型"这件事本身。 */
    {"quantize", nullptr, false, 1U, true},
    {"dequantize", nullptr, false, 1U, true},
    /* Two operands: the packed payload and one float per group. The group size is **derived**
     * from the two extents rather than carried in a parameter, so a record and a table that
     * disagree about how many groups there are is a shape error and not a silent misread.
     *
     * 两个操作数：打包载荷与每组一个 float。组大小由两个范围**推出**而不是放在参数里，于是
     * "记录与表对组数各说各话"是一条形状错误，而不是静默误读。 */
    {"dequantize_i4", nullptr, false, 2U, /*mixed_dtype=*/true, /*composed=*/false,
     /*arity_min=*/0U, /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/false, /*outputs=*/1U,
     /*index_output=*/false, /*i32_operand=*/UINT32_MAX, /*float_operands=*/1U << 1},
    /* The **fused** four-bit dot: `(packed weights, activation, group scales)` in, one float
     * out. Two operands are float by design -- the activation and the scale table -- which is why
     * the exception cell is a **mask** rather than one index: the boundary rule is about "an
     * operand the record does not describe", and this row has two of them.
     *
     * **融合**的四比特点积：进 `(打包权重, 激活, 组 scale)`、出一个 float。两个操作数按设计就是
     * 浮点——激活与组表——这也是那一格从单个下标改成**掩码**的原因：边界规则关心的是"记录描述
     * 不了的操作数"，而这一行有两个。 */
    {"fc_i4", nullptr, /*reads_output=*/false, /*arity=*/3U, /*mixed_dtype=*/true,
     /*composed=*/false, /*arity_min=*/0U, /*index_operand=*/UINT32_MAX, /*reverse_in_unit=*/false,
     /*outputs=*/1U, /*index_output=*/false, /*i32_operand=*/UINT32_MAX,
     /*float_operands=*/(1U << 1) | (1U << 2)},
    /* Structure extension classes B and C (ADR-E9). Both are composed rows: the arithmetic of
     * `stateful_scan` is `mul`/`add` per step and `sparse_conditional` copies the branch the gate
     * picks; neither has a reverse (`no-grad` in the matrix, with the reason there), and both
     * carry their bounds in `node->params` (`infr_scan_params` / `infr_route_params`).
     *
     * 结构扩展 B/C 类（ADR-E9）。两行都是组合行：`stateful_scan` 的算术是每步的 `mul`/`add`，
     * `sparse_conditional` 拷贝 gate 选中的分支；两者都没有反向（矩阵里 `no-grad` 并写了理由），
     * 上界都随 `node->params` 到达（`infr_scan_params` / `infr_route_params`）。 */
    {"stateful_scan", nullptr, false, 4U, /*mixed_dtype=*/false, /*composed=*/true},
    {"sparse_conditional", nullptr, false, 3U, /*mixed_dtype=*/false, /*composed=*/true},
    /* Structure extension class D (ADR-E9). `gather` reads a rank-2 f32 data
     * slot through a rank-2 int32 coordinate slot; the coordinate operand is an
     * `index_operand`, which is what keeps the one-dtype-per-node rule from
     * refusing the int32 slot. It is a composed row (`uses: [copy]`), has no
     * reverse (`no-grad` in the matrix) and needs no parameter record.
     *
     * 结构扩展 D 类（ADR-E9）。`gather` 通过 rank-2 int32 坐标槽读取 rank-2 f32
     * 数据槽；坐标操作数是 `index_operand`，正是它让"一节点一 dtype"规则不拒绝
     * int32 槽。它是组合行（`uses: [copy]`）、没有反向（矩阵里 `no-grad`）、
     * 也不需要参数记录。 */
    {"gather", nullptr, false, 2U, /*mixed_dtype=*/false, /*composed=*/true,
     /*arity_min=*/0U, /*index_operand=*/1U},
#endif
};

/* One row of the generated handler capability matrix (`handler_modes` in
 * `src/spec/vocab.yml`). The matrix stays the single readable source; this
 * table is its runtime lookup form. */
struct op_mode_row {
    const char* op;
    uint32_t modes;
};

/**
 * @brief [en] Compare two names without falling over a null.
 * @brief [zh] 比较两个名字，遇到空指针也不倒。
 * @return [en] True when both are non-null and equal.
 * @return [zh] 两者非空且相等时为真。
 * @since 0.1.0
 */
inline bool same_name(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    while (*a != '\0' && *a == *b) {
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

#include "handler_modes_generated.inc"

/**
 * @brief [en] Capability mask for a built-in handler name, or zero when the
 *        name is not in the generated matrix.
 * @brief [zh] 内置处理器名的能力掩码；名字不在生成矩阵中时为零。
 * @note [en] Called from graph validation (init-time), never from the forward
 *       dispatch loop: checking a capability is a property of the graph
 *       declaration, not of every invocation.
 * @note [zh] 仅在图层校验（init 时）调用，绝不放进前向派发循环：能力检查属于图声明，
 *       而不是每次调用。
 * @since 0.1.0
 */
inline uint32_t op_mode_mask(const char* op) {
    for (const op_mode_row& row : kOpModes) {
        if (same_name(row.op, op)) {
            return row.modes;
        }
    }
    return 0U;
}

/* The handler capability bit corresponding to a graph mode. */
inline uint32_t graph_mode_mask(infr_graph_mode mode) {
    if (mode == INFR_GRAPH_EVAL) {
        return INFR_OP_MODE_EVAL;
    }
    if (mode == INFR_GRAPH_GRAD) {
        return INFR_OP_MODE_GRAD;
    }
    return INFR_OP_MODE_STEP;
}

/* Count of currently registered custom handlers. The training unit checks this
 * before looking up a node's custom reverse hook, so a graph with no custom
 * handlers pays one load and a not-taken branch per node instead of a
 * cross-TU call. Defined in `graph_exec.cpp` and maintained by register and
 * unregister. */
extern uint32_t g_registered_handler_count;

/**
 * @brief [en] Look up a registered operator handler by name, or null.
 * @brief [zh] 按名字查找已注册算子处理器；不存在时为空。
 * @since 0.1.0
 */
const infr_op_handler* find_registered_handler(const char* op);

/**
 * @brief [en] The row for an operator name, or null when the name is not in the
 * table.
 * @brief [zh] 按算子名取行；名字不在表里时为空。
 * @since 0.1.0
 */
inline const op_row* find_op(const char* op) {
    for (const op_row& row : kOps) {
        if (same_name(row.op, op)) {
            return &row;
        }
    }
    return nullptr;
}

/**
 * @brief [en] A slot buffer read as floats.
 * @brief [zh] 把槽缓冲读成 float。
 * @since 0.1.0
 */
inline float* as_floats(void* p) { return static_cast<float*>(p); }

/**
 * @brief [en] A slot buffer read as read-only floats.
 * @brief [zh] 把槽缓冲读成只读 float。
 * @since 0.1.0
 */
inline const float* as_cfloats(const void* p) { return static_cast<const float*>(p); }

} // namespace infr_detail

#endif /* INFR_RUNTIME_GRAPH_INTERNAL_HPP */
