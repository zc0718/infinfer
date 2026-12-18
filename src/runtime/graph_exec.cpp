// Conan::ImportStart
#include <infinfer/runtime/backend.h>
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>
#include <infinfer/runtime/profile.h>
// Conan::ImportEnd

#include <cstddef>
#include <cstring>
#include <cstdint>

#include "graph_internal.hpp"

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Graph object: allocation across the three legs, forward dispatch
 * by name, the reverse pass over the node list, and one SGD step.
 * @brief [zh]
 * 图对象：跨三条腿的分配、按名字的前向派发、沿节点表反向的一趟，以及一步 SGD。
 * @since 0.1.0
 */

using infr_detail::as_cfloats;
using infr_detail::as_floats;
using infr_detail::find_op;
using infr_detail::op_row;
using infr_detail::same_name;
using infr_detail::slot_dtype;
using infr_detail::slot_quant;
using infr_detail::slot_shape;

namespace {

/* Look a body up for this node's dtype, trying the slot's quantisation scheme first and
 * `INFR_QUANT_NONE` second.
 *
 * The fallback exists because a kernel is instantiated per *scheme it reads*, not per scheme its
 * tensor has: `relu` on an int8 tensor is registered as `(relu, I8, NONE)` because relu never looks
 * at a scale, while `fc` needs one and is registered as `(fc, I8, PER_TENSOR)`. Dispatching strictly
 * on the tensor's scheme therefore refused every activation in a quantised graph -- which is what the
 * first version of this change did. The order matters: the exact scheme wins, so an op that *does*
 * carry a quantised body still gets it, and the fallback can only reach a body that declared it does
 * not read one.
 *
 * 按节点的 dtype 查内核体：先试槽的量化方案，再试 `INFR_QUANT_NONE`。
 *
 * 这个回退之所以存在，是因为内核是按**它要读的方案**实例化的，而不是按它张量上的方案：int8 张量上
 * 的 `relu` 登记为 `(relu, I8, NONE)`，因为 relu 从不看 scale；而 `fc` 需要，登记为
 * `(fc, I8, PER_TENSOR)`。严格按张量的方案派发，于是拒绝了量化图里的每一个激活——这正是本次改动的
 * 第一版干的事。顺序很重要：精确方案优先，所以**确实**带量化体的算子仍然拿到它，而回退只能命中那些
 * 声明自己不读量化参数的内核。
 */
const infr_kernel_desc* find_body(const char* op, infr_dtype dtype, infr_quant_kind kind) {
    const infr_kernel_desc* body = infr_kernel_find_best(op, dtype, kind);
    if (body == nullptr && kind != INFR_QUANT_NONE) {
        body = infr_kernel_find_best(op, dtype, INFR_QUANT_NONE);
    }
    return body;
}

/* A tensor view onto a slot's buffer. The quantisation record is copied in, because a composed
 * operator such as `slice` moves bytes and refuses when the two sides disagree about the mapping.
 *
 * 指向槽缓冲的张量视图。量化记录一并拷入：`slice` 这类组合算子只搬字节，两侧映射不一致时会拒绝。 */
infr_tensor slot_view(const infr_graph_slot& slot, void* data) {
    infr_tensor view{};
    const infr_shape shape = slot_shape(slot);
    (void)infr_tensor_init(&view, data, slot_dtype(slot), &shape);
    view.quant = slot.quant;
    return view;
}

/* Fixed, heap-free custom handler table. Registration copies the descriptor and its name; the
 * callback addresses and `node->params` stay the caller's. A new operator reaches `infr_graph_init`
 * through this table before any built-in row is consulted, so adding a handler needs no new branch
 * in the executor.
 *
 * 固定、无堆的自定义处理器表。注册复制描述符与名字；回调地址和 `node->params` 仍归调用方。
 * 新算子在查任何内置行之前先经过这张表，因此增加处理器不必在执行器里写新分支。 */
constexpr uint32_t kOpHandlerCapacity = 16U;
constexpr std::size_t kOpHandlerNameCapacity = 48U;

struct op_handler_entry {
    infr_op_handler handler;
    char name[kOpHandlerNameCapacity];
};

op_handler_entry g_op_handlers[kOpHandlerCapacity];
uint32_t g_op_handler_count = 0U;

const infr_op_handler* find_handler(const char* op) {
    if (op == nullptr) {
        return nullptr;
    }
    for (uint32_t i = 0U; i < g_op_handler_count; ++i) {
        if (std::strcmp(g_op_handlers[i].name, op) == 0) {
            return &g_op_handlers[i].handler;
        }
    }
    return nullptr;
}

bool same_handler(const infr_op_handler& lhs, const infr_op_handler& rhs) {
    return lhs.arity_min == rhs.arity_min && lhs.arity == rhs.arity && lhs.outputs == rhs.outputs &&
           lhs.validate == rhs.validate && lhs.deduce == rhs.deduce && lhs.scratch == rhs.scratch &&
           lhs.plan == rhs.plan && lhs.execute == rhs.execute;
}

} // namespace

/**
 * @brief [en] Bind a graph to its tables and allocate every buffer from the
 * legs.
 * @brief [zh] 把图绑定到各表，并从各条腿分配全部缓冲。
 * @since 0.1.0
 */
/**
 * @brief [en] A node that **declares** something about the graph rather than computing.
 * @brief [zh] **声明**图的一件事、而不是做计算的节点。
 * @since 0.1.0
 *
 * @note [en] `input` and `output` are records in a blob, not kernels: a blob has to say where the
 *            graph starts and which slot is the answer, and it says so with nodes. They are not in
 *            the operator table because there is nothing to dispatch -- so every loop below has to
 *            skip them explicitly. Without that, `find_op` answers null on the **first** node of
 *            every imported model and the whole graph is refused with UNSUPPORTED, which is
 *            precisely how loading a committed `.blob` failed.
 * @note [zh] `input` 与 `output` 是 blob 里的**记录**而不是内核：blob 必须说明图从哪开始、哪个槽是
 *           答案，而它用节点来说。它们不在算子表里，因为没有东西可派发——所以下面每个循环都必须显式
 *           跳过它们。不这么做，`find_op` 会在每一个导入模型的**第一个**节点上答 null，整张图被
 *           UNSUPPORTED 拒掉——加载一个已提交 `.blob` 时失败的原因正是这个。
 */
bool is_declaration(const char* op) {
    return (op != nullptr) && ((strcmp(op, "input") == 0) || (strcmp(op, "output") == 0));
}

/**
 * @brief [en] `true` when every axis boundary of `to` is also one of `from`.
 * @brief [zh] 当 `to` 的每条轴边界都同时是 `from` 的边界时返回 `true`。
 * @note [en] Extents of 1 are skipped while building the edges: a leading `[1,...]` adds a
 *           boundary at 1 that both shapes share and neither can violate, and keeping it would
 *           reject `[2,3] -> [1,6]` -- the case that says the rule works. The boundaries are the
 *           **cumulative products** of the extents, so the question is
 *           "can `to` be read off `from` by grouping axes", never "can the bytes be reinterpreted"
 *           -- on a contiguous buffer they always can, which is why this had to be written down as
 *           a policy instead of being derived.
 * @note [zh] 边界是各轴长度的**累积乘积**，所以问的是"`to` 能不能靠把 `from` 的轴分组读出来"，
 *           而不是"这批字节能不能被重新解释"——在连续缓冲上它们永远可以，这也是这条规则只能写成
 *           策略、无法推导出来的原因。
 * @since 0.1.0
 */
bool boundaries_align(const infr_shape& from, const infr_shape& to) {
    uint32_t from_edges[INFR_TENSOR_MAX_RANK] = {};
    uint32_t to_edges[INFR_TENSOR_MAX_RANK] = {};
    uint32_t from_count = 0U;
    uint32_t to_count = 0U;
    uint32_t edge = 1U;
    for (uint32_t d = 0U; d < from.rank; ++d) {
        edge *= from.dims[d];
        if (edge != 1U) {
            from_edges[from_count++] = edge;
        }
    }
    edge = 1U;
    for (uint32_t d = 0U; d < to.rank; ++d) {
        edge *= to.dims[d];
        if (edge != 1U) {
            to_edges[to_count++] = edge;
        }
    }
    /* The final edge is the element count, which the caller has already compared, so it is skipped:
     * what is being asked is whether the **intermediate** edges are shared.
     *
     * 最后一条边界就是元素个数，调用方已经比过了，所以跳过：这里问的是**中间**边界是否共享。 */
    for (uint32_t t = 0U; (t + 1U) < to_count; ++t) {
        bool found = false;
        for (uint32_t f = 0U; (f + 1U) < from_count; ++f) {
            if (from_edges[f] == to_edges[t]) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

/**
 * @brief [en] The slot a `reshape` node's output views, or `UINT32_MAX` when no node reshapes into
 *            `slot`.
 * @brief [zh] 某个 `reshape` 节点的输出所视图的那个槽；没有节点 reshape 进 `slot` 时返回
 *            `UINT32_MAX`。
 * @note [en] A slot has at most one writer, so at most one node can answer here -- the same rule
 *           `infr_graph_init` already enforces elsewhere.
 * @note [zh] 一个槽最多一个写入者，所以最多一个节点会在这里作答——与 `infr_graph_init` 在别处已经
 *           执行的规则相同。
 * @since 0.1.0
 */
uint32_t reshape_source_of(const infr_graph_node* nodes, uint32_t node_count, uint32_t slot) {
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        if (same_name(node.op, "reshape") && node.output_count == 1U && node.outputs[0] == slot &&
            node.input_count == 1U) {
            return node.inputs[0];
        }
    }
    return UINT32_MAX;
}

/**
 * @brief [en] Validate one node's operator-specific geometry and dtypes before allocation.
 * @brief [zh] 在分配前校验单个节点的算子特定几何与 dtype。
 * @param node [en] Node to validate.
 * @param node [zh] 要校验的节点。
 * @param slots [en] Slot table the node index refers to.
 * @param slots [zh] 节点索引引用的槽表。
 * @param out [en] Output slot id (`node.outputs[0]`).
 * @param out [zh] 输出槽 id（`node.outputs[0]`）。
 * @param retains [en] True in `GRAD`/`STEP` modes.
 * @param retains [zh] `GRAD`/`STEP` 模式下为真。
 * @return [en] `INFR_OK` when valid; otherwise the refusal status.
 * @return [zh] 合法时为 `INFR_OK`；否则为拒绝状态。
 * @since 0.1.0
 */
static infr_status validate_node_geometry(const infr_graph_node& node, const infr_graph_slot* slots, uint32_t out,
                                          bool retains) {
    if (same_name(node.op, "fc")) {
        /* `fc` is the one node kind whose operand extents must be declared: (M,
   * K) times (N, K) gives (M, N), and an element count alone cannot say
   * which extent is which.
   *
   * `fc` 是唯一必须声明操作数尺寸的节点：(M, K) 乘 (N, K) 得 (M,
   * N)，而只给元素数说不出 哪个是哪个。 */
        const infr_graph_slot& x = slots[node.inputs[0]];
        const infr_graph_slot& w = slots[node.inputs[1]];
        const infr_graph_slot& y = slots[out];
        if (x.rows == 0U || x.cols == 0U || w.rows == 0U || w.cols == 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (x.cols != w.cols || y.rows != x.rows || y.cols != w.rows) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* A third operand is the bias, and the graph adds it per output column after the dot
         * product. For fp32 the bias shares the output dtype; for int8 it is the int32
         * accumulator bias (no scale), and the int8 run path composes dot + requant so the bias
         * is added before the single rounding step.
         *
         * 第三操作数是偏置，图层在点积之后按输出列加上。fp32 的偏置与输出同 dtype；int8 的
         * 偏置是无 scale 的 int32 累加量，运行路径组合 dot + requant，使偏置在唯一一次舍入前加上。 */
        if (node.input_count == 3U) {
            const infr_dtype out_dtype = slot_dtype(slots[out]);
            const infr_dtype bias_dtype = slot_dtype(slots[node.inputs[2]]);
            if (infr_detail_dtype_is_float(out_dtype) != 0) {
                if (bias_dtype != out_dtype) {
                    return INFR_ERR_UNSUPPORTED;
                }
            } else if (out_dtype == INFR_DTYPE_I8) {
                if (bias_dtype != INFR_DTYPE_I32) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            } else {
                return INFR_ERR_UNSUPPORTED;
            }
            if (slots[node.inputs[2]].elem_count != y.cols) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "slice")) {
        /* A composed operator's geometry is checked here, before anything is allocated, for the
         * same reason every other node kind is: a graph that only fails part-way through a
         * forward has already overwritten half its slots with plausible numbers.
         *
         * 组合算子的几何在这里校验、在任何分配之前，理由与其它节点种类相同：跑到前向中途才失败的图，
         * 已经用看似合理的数字覆盖了它一半的槽。 */
        if (node.params == nullptr || node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape y_shape = slot_shape(slots[out]);
        infr_shape expected{};
        if (infr_slice_output_shape(&x_shape, static_cast<const infr_slice_params*>(node.params), &expected) !=
            INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "svdf")) {
        /* The in-out contract, checked rather than assumed: `outputs[1]` must be **the same slot**
         * as `inputs[3]`, because the routine reads the delay line and then writes it back. A
         * node that named two different slots would leave the graph allocating a buffer nothing
         * ever fills, and the caller would see a state that never advanced.
         *
         * 双向契约是**查出来的**而不是假定的：`outputs[1]` 必须与 `inputs[3]` 是**同一个槽**，因为
         * 例程读那条延迟线、然后写回去。一个点名了两个不同槽的节点会让图分配一块永远没人填的缓冲，
         * 而调用方会看到一个从不推进的状态。 */
        if (node.params == nullptr || node.output_count != 2U || node.input_count < 4U ||
            node.outputs[1] != node.inputs[3]) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* In a training graph the in-place slot is a hazard rather than a feature: the forward
         * overwrites the state a reverse would have to read. `svdf` has no reverse either way, so
         * refusing the combination costs nothing and keeps the rule "a GRAD graph never destroys
         * an input".
         *
         * 在训练图里，就地槽是隐患而不是特性：前向会覆盖反向需要读的那个状态。`svdf` 本来也没有
         * 反向，所以拒绝这个组合不花任何代价，同时守住了"GRAD 图绝不销毁输入"这条规则。 */
        if (retains) {
            return INFR_ERR_UNSUPPORTED;
        }
    } else if (same_name(node.op, "split")) {
        /* Two outputs, one operand, and an even axis: the geometry is the whole check, because
         * the arithmetic is a copy and a copy cannot be wrong once the halves are right.
         *
         * 两个输出、一个操作数、一条偶数长度的轴：几何就是全部检查，因为算术是拷贝，而只要两半
         * 分对了，拷贝不会错。 */
        if (node.params == nullptr || node.input_count != 1U || node.output_count != 2U || retains) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const auto& split = *static_cast<const infr_split_params*>(node.params);
        const infr_graph_slot& whole = slots[node.inputs[0]];
        if (split.axis >= whole.shape.rank || (whole.shape.dims[split.axis] % 2U) != 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t half = 0U; half < 2U; ++half) {
            const infr_graph_slot& part = slots[node.outputs[half]];
            if (part.shape.rank != whole.shape.rank) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            for (uint32_t axis = 0U; axis < whole.shape.rank; ++axis) {
                const uint32_t want = axis == split.axis ? whole.shape.dims[axis] / 2U : whole.shape.dims[axis];
                if (part.shape.dims[axis] != want) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            }
        }
    } else if (same_name(node.op, "lstm_fused")) {
        /* Fifteen operands and one output, so the validation is the **output's** geometry: the
         * routine cross-checks every weight against `params` on its first line, and repeating
         * twelve matrix shapes here would be a second copy of that arithmetic. What the graph
         * can say cheaply and the routine cannot is that this node was wired to a slot whose
         * shape is not the answer.
         *
         * 十五个操作数、一个输出，所以校验看的是**输出**的几何：例程第一行就把每份权重与 `params`
         * 对过，在这里重复十二个矩阵形状等于给那份算术抄第二份。图能便宜地说、而例程说不了的是：
         * 这个节点被接到一个形状不是答案的槽上。
         */
        if (node.params == nullptr || node.input_count != 15U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const auto* fused = static_cast<const infr_lstm_fused_params*>(node.params);
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != 3U || y_shape.dims[0] != 1U || y_shape.dims[1] != fused->timesteps ||
            y_shape.dims[2] != fused->hidden_size) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (same_name(node.op, "shape")) {
        /* The output is a **dims vector**: rank 1, `rank` elements, int32.
   * Nothing about the input needs checking beyond its rank being
   * representable -- the values written are the extents themselves.
   *
   * 输出是一条**各轴长度向量**：1 维、`rank`
   * 个元素、int32。输入除了"秩能表示"之外没有别的
   * 要查——写进去的值就是各轴长度本身。
   */
        if (node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape y_shape = slot_shape(slots[out]);
        if (slot_dtype(slots[out]) != INFR_DTYPE_I32 || y_shape.rank != 1U || y_shape.dims[0] != x_shape.rank) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (same_name(node.op, "lut")) {
        /* A lookup table is `y[i] = table[x[i]]`, and the graph's job is the part the kernel
         * cannot see: that the second operand **is** a 256-entry table and not just some other
         * tensor of the same dtype. The count is the dtype's, not a parameter -- an int8 domain
         * has exactly 256 values -- so what init checks is that the slot carries exactly those
         * 256 bytes and nothing else.
         *
         * A table that is longer is refused as well as one that is shorter: a 512-byte slot
         * would mean the caller is passing something else (two tables, or a table plus its
         * inverse) and the kernel would silently use the first half.
         *
         * 查表就是 `y[i] = table[x[i]]`，而图负责的是内核看不见的那部分：第二个操作数**确实**
         * 是一张 256 项的表，而不是另一个同 dtype 的张量。这个数目属于 dtype 而不是参数——int8
         * 定义域恰好 256 个值——所以 init 检查的是该槽恰好装着 256 字节、不多不少。
         *
         * 比需要的长与比需要的短一样被拒：一个 512 字节的槽意味着调用方传的是别的东西（两张表、
         * 或者一张表加它的逆），而内核会静静地只用前一半。 */
        if (node.input_count != 2U || node.params != nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if ((slot_dtype(slots[node.inputs[0]]) != INFR_DTYPE_I8) ||
            (slot_dtype(slots[node.inputs[1]]) != INFR_DTYPE_I8) || (slot_dtype(slots[out]) != INFR_DTYPE_I8)) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (slots[node.inputs[1]].elem_count != 256U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (slots[out].elem_count != slots[node.inputs[0]].elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (same_name(node.op, "reshape")) {
        /* A **view**: the same bytes under another shape, so the only thing to refuse is a
         * reshape that would have to move data to be true. On a contiguous buffer every
         * same-count reshape keeps the flat element order, which means the shape rule cannot be
         * derived from the memory -- it is a **policy**, and the policy here is that a new axis
         * boundary may only fall where an old one already fell. `[2,3] -> [1,6]` passes;
         * `[2,3] -> [3,2]` does not, and that is the case the plan named: a caller who wanted a
         * transpose gets a refusal instead of a silent reinterpretation it would read as the
         * transpose it did not get.
         *
         * 一个**视图**：同一批字节换一个形状，于是唯一要拒的是"必须搬数据才能成立"的 reshape。
         * 在连续缓冲上，任何等元素个数的 reshape 都保持扁平元素序，所以这条形状规则**推导不出**
         * 内存里的事实——它是一条**策略**：新轴的边界只能落在旧边界已经落过的位置。
         * `[2,3] -> [1,6]` 通过，`[2,3] -> [3,2]` 不通过——那正是计划点名的情形：想要转置的
         * 调用方拿到的是拒绝，而不是一个会被它当成转置去读的静默重解释。
         *
         * A split (`[6] -> [2,3]`) is refused by the same rule, deliberately rather than by
         * oversight: what this row accepts is "group the axes, do not cut them", the set a reader
         * can verify from the two shapes alone. Widening it to admit splits is a decision with a
         * named trigger -- the first decoder that needs a head split as a node
         * (`[B,T,3H] -> [B,T,3,H]`) -- and today every attention routine takes the head count in
         * its parameters, so no such model exists yet.
         *
         * 拆分（`[6] -> [2,3]`）被同一条规则拒掉，是有意而不是疏漏：本行接受的是"把轴分组、
         * 不去切开"的那一族 reshape，也正是读者只看两个形状就能验证的那一族。放宽到允许拆分是
         * 一个带具名触发条件的决定——第一个需要把按头拆分做成节点的解码器（`[B,T,3H] -> [B,T,3,H]`）
         * ——而今天每个 attention 例程都把头数放在自己的参数里，所以这样的模型还不存在。 */
        if (node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* A training graph cannot carry a view: the reverse pass would have to write the
         * output's gradient into the input's buffer, and no row says it does. Refusing is
         * honest; inventing a copy so GRAD works would put two operators under one name.
         *
         * 训练图带不了视图：反向趟得把输出的梯度写进输入的缓冲，而没有任何一行说它这么做。拒绝是
         * 诚实的；造一份拷贝让 GRAD 能跑，只会让 `reshape` 一个名字底下住两个算子。 */
        if (retains) {
            return INFR_ERR_UNSUPPORTED;
        }
        /* A parameter slot owns bytes on the persist leg; a view owns nothing. Saying so here
         * keeps `is_parameter` equal to what the budget report means by it.
         *
         * 参数槽拥有持久腿上的字节；视图什么也不拥有。在这里说出来，`is_parameter` 才继续等于
         * 预算报告里那个意思。 */
        if (slots[out].is_parameter != 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape view_in = slot_shape(slots[node.inputs[0]]);
        const infr_shape view_out = slot_shape(slots[out]);
        if ((slot_dtype(slots[out]) != slot_dtype(slots[node.inputs[0]])) ||
            (view_out.elem_count != view_in.elem_count) || !boundaries_align(view_in, view_out)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (same_name(node.op, "pack")) {
        /* A **new** axis, so the expected output shape is the operand's with one
   * extent inserted -- the check is written as "the output minus that axis
   * is the input", which is the same statement backwards and catches a
   * wrong axis without a second formula. The parameters carry their own
   * count for the reason `concat`'s do: accepting a node whose operand list
   * disagrees with them would let the run walk read past the array.
   *
   * **新**轴，所以期望的输出形状是操作数的形状插进一条轴——这条检查写成"输出减去那条轴就是
   * 输入"，是同一句话反过来讲，于是不用第二份公式也能抓住轴写错的情形。参数自带个数，理由与
   * `concat`
   * 的相同：接受一个操作数列表与它不一致的节点，会让运行趟读过数组末尾。 */
        /* The operand count's bounds are the **table's** (`arity` 8, `arity_min` 1), refused
         * before this branch runs, so they are not repeated here: a refusal no test can reach is
         * not a refusal. What is left is the pair the table cannot know -- a missing `params`
         * and a count that disagrees with the operand list.
         *
         * 操作数个数的上下界属于**表**（`arity` 8、`arity_min` 1），在这个分支之前就被拒了，所以
         * 不在这里重复：测试到不了的拒绝不算拒绝。剩下的是表不可能知道的那一对——缺 `params`，以及
         * 与操作数列表不一致的计数。 */
        if (node.params == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const auto* stack = static_cast<const infr_pack_params*>(node.params);
        if (stack->values_count != node.input_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* `rank == INFR_TENSOR_MAX_RANK` is refused because the result would need one more axis
         * than a shape can hold, and `stack->axis > rank` because the new axis has to land
         * between existing ones or after the last (`axis == rank` is legal and tested).
         *
         * 秩等于 `INFR_TENSOR_MAX_RANK` 会被拒，因为结果需要比形状能装的多一条轴；`stack->axis >
         * 秩` 也被拒，因为新轴必须落在既有轴之间或最后一条之后（`axis == rank` 合法且有测试）。 */
        const infr_shape part_shape = slot_shape(slots[node.inputs[0]]);
        if (part_shape.rank >= INFR_TENSOR_MAX_RANK || stack->axis > part_shape.rank) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t i = 1U; i < node.input_count; ++i) {
            const infr_shape other = slot_shape(slots[node.inputs[i]]);
            if (other.rank != part_shape.rank || other.elem_count != part_shape.elem_count) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            for (uint32_t a = 0U; a < part_shape.rank; ++a) {
                if (other.dims[a] != part_shape.dims[a]) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            }
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != part_shape.rank + 1U || y_shape.dims[stack->axis] != stack->values_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U, b = 0U; a < y_shape.rank; ++a) {
            if (a == stack->axis) {
                continue;
            }
            if (y_shape.dims[a] != part_shape.dims[b]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            ++b;
        }
    } else if (same_name(node.op, "mean")) {
        /* No `params` to check, so the whole validation is the two shapes: a rank-4 input and an
         * output that is `[1,1,1,channels]` of it. The routine would refuse anything else in its
         * first lines; doing it here keeps "this graph is well formed" a statement about the
         * graph rather than about the order in which it happens to be exercised.
         *
         * 没有 `params` 要查，所以整个校验就是那两个形状：4 维输入，以及它的 `[1,1,1,通道数]` 输出。
         * 别的情形例程头几行也会拒；放在这里，是让"这张图是良构的"成为一句关于图的话，而不是关于
         * 它恰好被哪种顺序执行到的话。 */
        if (node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape y_shape = slot_shape(slots[out]);
        if (x_shape.rank != 4U || y_shape.rank != 4U || y_shape.dims[0] != 1U || y_shape.dims[1] != 1U ||
            y_shape.dims[2] != 1U || y_shape.dims[3] != x_shape.dims[3]) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (same_name(node.op, "transpose")) {
        /* A permutation preserves the element count, so the check is "the output is the permuted
         * input" -- and the expected shape comes from `infr_transpose_output_shape`, which is also
         * what rejects a `perm` that repeats an axis or names one outside the rank. Writing the
         * permutation rule a second time here would be a second place for it to be wrong.
         *
         * 置换保持元素数，所以校验是"输出就是被置换的输入"——期望形状来自
         * `infr_transpose_output_shape`，它同时也拒绝重复或越界的 `perm`。在这里把置换规则写第二
         * 遍，等于给它第二个出错的地方。 */
        if (node.params == nullptr || node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        infr_shape expected{};
        if (infr_transpose_output_shape(&x_shape, static_cast<const infr_transpose_params*>(node.params), &expected) !=
            INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "pad")) {
        /* Same rule as `slice`: the shapes are checked against what the parameters imply before
         * anything is allocated, so a graph with a mis-sized pad slot is refused rather than
         * half-run.
         *
         * 与 `slice` 同一条规则：在任何分配之前就把形状与参数应有的结果对过，于是尺寸写错的 pad
         * 槽会被拒掉，而不是跑到一半。 */
        if (node.params == nullptr || node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* Shape only, no buffer: `infr_pad_output_shape` reads `input->shape` and nothing else,
         * and `slot_view` refuses a null data pointer by design -- a view onto nothing is not a
         * view. Building the descriptor directly keeps the validation honest about what it
         * actually needs.
         *
         * 只要形状、不要缓冲：`infr_pad_output_shape` 只读 `input->shape`，而 `slot_view` 按设计
         * 拒绝空数据指针——指向虚无的视图不是视图。直接构造描述符，让这次校验对"它真正需要什么"
         * 保持诚实。 */
        infr_tensor shape_only{};
        shape_only.shape = slot_shape(slots[node.inputs[0]]);
        shape_only.dtype = slot_dtype(slots[node.inputs[0]]);
        infr_shape expected{};
        if (infr_pad_output_shape(&shape_only, static_cast<const infr_pad_params*>(node.params), &expected) !=
            INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "softmax")) {
        /* The cheapest of the three composed validations: this operator preserves the shape, so
         * there is nothing to compute -- only something to compare, and an axis to bounds-check.
         * `infr_softmax_f32` would refuse a bad axis itself, but by then the graph would be
         * half-allocated.
         *
         * 三个组合校验里最便宜的一个：该算子保持形状，所以没有东西要算——只有东西要比，外加一条
         * 轴要查界。`infr_softmax_f32` 自己会拒绝坏轴，但到那时图已经分配了一半。 */
        if (node.params == nullptr || node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape y_shape = slot_shape(slots[out]);
        if (x_shape.rank == 0U || static_cast<const infr_softmax_params*>(node.params)->axis >= x_shape.rank) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (y_shape.rank != x_shape.rank || y_shape.elem_count != x_shape.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < x_shape.rank; ++a) {
            if (y_shape.dims[a] != x_shape.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "relu6") || same_name(node.op, "hard_swish")) {
        /* Both are shape-preserving activations: fp32 is composed from registered kernels,
         * while int8 uses the quantised fused-activation table with the input's record
         * preserved. The validation is the same comparison twice: one input, one output,
         * identical extents. The dtype gate is `UNSUPPORTED` rather than `INVALID_ARGUMENT`
         * because a dtype outside the row's declaration is a combination this build does
         * not have, not a malformed node.
         *
         * 两者都是保持形状的激活：fp32 由已注册内核拼成，int8 则走量化融合激活表并保持
         * 输入的量化记录。校验是同一次比较写两遍：一个输入、一个输出、形状相同。dtype 门
         * 回答 `UNSUPPORTED` 而不是 `INVALID_ARGUMENT`，因为行声明之外的 dtype 是本构建
         * 没有的组合，而不是一个写错的节点。 */
        if (node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_dtype activation_dtype = slot_dtype(slots[node.inputs[0]]);
        if (activation_dtype != INFR_DTYPE_F32 && activation_dtype != INFR_DTYPE_I8) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != x_shape.rank || y_shape.elem_count != x_shape.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < x_shape.rank; ++a) {
            if (y_shape.dims[a] != x_shape.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "rms_norm")) {
        /* P1-7: the three structured operators a decoder needs had C APIs and matrix rows but
         * no node, so the decoder graph could only run through the test-side interpreter. The
         * geometry checks here are the cheapest ones the C API would repeat anyway -- the
         * operator validates the last axis against the weight and refuses a bad one before
         * touching memory, which is the rule every composed row follows.
         *
         * P1-7：解码器需要的三个结构化算子一直有 C API 和矩阵行、却没有节点，于是解码器图
         * 只能靠测试侧解释器跑。这里的几何校验是 C API 反正也会重复的最便宜那几条——算子自己
         * 会在碰内存之前把末轴与权重对一遍，这是每条组合行都遵守的规则。 */
        if (node.params == nullptr || node.input_count != 2U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_dtype rms_dtype = slot_dtype(slots[node.inputs[0]]);
        if (infr_detail_dtype_is_float(rms_dtype) == 0 && rms_dtype != INFR_DTYPE_I8) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != x_shape.rank || y_shape.elem_count != x_shape.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < x_shape.rank; ++a) {
            if (y_shape.dims[a] != x_shape.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "layer_norm")) {
        /* Same shape of check as `rms_norm`'s, plus the one this operator has and that one does
         * not: `axis` has to name a real axis. A `layer_norm` whose `axis` is past the rank would
         * normalise nothing and return its input unchanged -- a graph that runs and is silently an
         * identity -- and the routine only says so after the graph was already declared well
         * formed, which is the wrong moment to find out.
         *
         * 与 `rms_norm` 同形的检查，加上这个算子有、那个没有的一条：`axis` 必须点名一条真实存在
         * 的轴。`axis` 越过秩的 `layer_norm` 什么也不归一化、原样返回输入——一张能跑、却默默变成
         * 恒等变换的图——而例程要等图已经被宣布合法之后才说这件事，那不是发现它的时机。 */
        if (node.params == nullptr || node.input_count < 2U || node.input_count > 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape ln_shape = slot_shape(slots[node.inputs[0]]);
        const auto* ln_params = static_cast<const infr_layer_norm_params*>(node.params);
        if (ln_params->axis >= ln_shape.rank) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            const infr_dtype operand_dtype = slot_dtype(slots[node.inputs[i]]);
            if (infr_detail_dtype_is_float(operand_dtype) == 0 && operand_dtype != INFR_DTYPE_I8) {
                return INFR_ERR_UNSUPPORTED;
            }
        }
        const infr_shape ln_out = slot_shape(slots[out]);
        if (ln_out.rank != ln_shape.rank || ln_out.elem_count != ln_shape.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < ln_shape.rank; ++a) {
            if (ln_out.dims[a] != ln_shape.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "attention")) {
        if (node.params == nullptr || node.input_count != 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_dtype attn_dtype = slot_dtype(slots[node.inputs[0]]);
        if (infr_detail_dtype_is_float(attn_dtype) == 0 && attn_dtype != INFR_DTYPE_I8) {
            return INFR_ERR_UNSUPPORTED;
        }
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (slot_shape(slots[node.inputs[i]]).rank != 3U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        if (slot_shape(slots[out]).rank != 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (same_name(node.op, "attention_cache")) {
        if (node.params == nullptr || node.input_count != 5U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_dtype cache_dtype = slot_dtype(slots[node.inputs[0]]);
        if (infr_detail_dtype_is_float(cache_dtype) == 0 && cache_dtype != INFR_DTYPE_I8) {
            return INFR_ERR_UNSUPPORTED;
        }
        for (uint32_t i = 0U; i < 5U; ++i) {
            if (slot_shape(slots[node.inputs[i]]).rank != 3U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        if (slot_shape(slots[out]).rank != 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (same_name(node.op, "dequantize_i4")) {
        /* The one check a body cannot make: an array carries no length, so "the table is
         * `ceil(n / groups)` long" is answerable here and nowhere else.
         *
         * 实体做不了的那条检查：数组不带长度，所以"表长是 `ceil(n / groups)`"只能在这里
         * 回答。 */
        if (node.input_count != 2U || node.output_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape packed_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape table_shape = slot_shape(slots[node.inputs[1]]);
        const infr_shape out_shape = slot_shape(slots[out]);
        if (slot_dtype(slots[node.inputs[0]]) != INFR_DTYPE_I8 || slot_dtype(slots[node.inputs[1]]) != INFR_DTYPE_F32 ||
            slot_dtype(slots[out]) != INFR_DTYPE_F32) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (table_shape.elem_count == 0U || table_shape.elem_count > out_shape.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if ((out_shape.elem_count % table_shape.elem_count) != 0U ||
            (packed_shape.elem_count * 2U) != out_shape.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (same_name(node.op, "fc_i4")) {
        /* `(packed weights, activation, group scales)`. The group size is **derived** here, not
         * carried: the packed extent counts bytes, the scale extent counts groups, and their
         * quotient is how many values share a scale -- the same arithmetic `dequantize_i4`
         * uses, applied to a weight matrix instead of a vector.
         *
         * `(打包权重, 激活, 组 scale)`。组大小在这里被**推出**而不是携带：打包范围数的是字节、
         * scale 范围数的是组，商就是多少个值共用一个 scale——与 `dequantize_i4` 同一份算术，只是
         * 作用在权重矩阵上而不是向量上。 */
        if (node.input_count != 3U || node.output_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (slot_dtype(slots[node.inputs[0]]) != INFR_DTYPE_I8 || slot_dtype(slots[node.inputs[1]]) != INFR_DTYPE_F32 ||
            slot_dtype(slots[node.inputs[2]]) != INFR_DTYPE_F32 || slot_dtype(slots[out]) != INFR_DTYPE_F32) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        {
            const infr_graph_slot& xs = slots[node.inputs[1]];
            const infr_graph_slot& ys = slots[out];
            const uint64_t weight_values = (uint64_t)ys.cols * (uint64_t)xs.cols;
            uint32_t group;
            if (xs.rows == 0U || xs.cols == 0U || ys.rows != xs.rows || ys.cols == 0U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (weight_values == 0U || weight_values > 0xFFFFFFFFULL) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (slot_shape(slots[node.inputs[0]]).elem_count * 2U != (uint32_t)weight_values) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (slots[node.inputs[2]].elem_count == 0U || (weight_values % slots[node.inputs[2]].elem_count) != 0U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            group = (uint32_t)(weight_values / slots[node.inputs[2]].elem_count);
            if (group == 0U || (xs.cols % group) != 0U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "conv2d") || same_name(node.op, "dwconv2d")) {
        /* The expected shape comes from `infr_conv2d_output_shape`, not from a stride/"halo"
         * formula written again here: a second copy of that arithmetic is a second definition, and
         * the two would disagree exactly at the odd-padding cases where it matters.
         *
         * 期望形状来自 `infr_conv2d_output_shape`，而不是在这里重写一遍步长/"半核"公式：那份算术的
         * 第二份拷贝就是第二个定义，而两者恰好会在真正要紧的奇填充情形上不同。 */
        if (node.params == nullptr || node.input_count < 2U || node.input_count > 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        infr_shape expected{};
        if (infr_conv2d_output_shape(static_cast<const infr_conv2d_params*>(node.params), &x_shape, &expected) !=
            INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "max_pool2d")) {
        /* Expected shape from `infr_max_pool2d_output_shape`. The operand count is exactly one
         * by the table's own `arity`, so a pool with weights is refused before this branch
         * runs; `channels` in the parameters must equal the input's last extent, and that is the
         * routine's own check -- doing it here as well would be a second definition of the same
         * rule, so it is left where it is.
         *
         * 期望形状来自 `infr_max_pool2d_output_shape`，操作数恰好一个：池化没有权重，第二个操作数
         * 会成为这个算子描述不了的图。参数里的 `channels` 必须等于输入最后一维，而那是例程自己的
         * 检查——在这里再做一遍就是同一条规则的第二份定义，所以留给它。 */
        if (node.params == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        infr_shape expected{};
        if (infr_max_pool2d_output_shape(static_cast<const infr_pool_params*>(node.params), &x_shape, &expected) !=
            INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "concat")) {
        /* The parameters carry their own count, so a node whose operand count disagrees with it
         * is refused here: accepting it would let the routine read past the array the graph
         * built, and a read past an array is not a shape error that surfaces later.
         *
         * 参数自带一个计数，所以操作数个数与它不一致的节点在这里就被拒：接受它会让例程读过图搭出的
         * 数组末尾，而读越界不是一个稍后才现身的形状错误。 */
        if (node.params == nullptr || node.input_count < 2U || node.input_count > 8U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const auto* join = static_cast<const infr_concat_params*>(node.params);
        if (join->input_count != node.input_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_tensor tensor_storage[8] = {};
        const infr_tensor* views[8] = {};
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            tensor_storage[i].shape = slot_shape(slots[node.inputs[i]]);
            tensor_storage[i].dtype = slot_dtype(slots[node.inputs[i]]);
            tensor_storage[i].quant = slots[node.inputs[i]].quant;
            views[i] = &tensor_storage[i];
        }
        infr_shape expected{};
        if (infr_concat_output_shape(views, join, &expected) != INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "transpose_conv")) {
        if (node.params == nullptr || node.input_count < 2U || node.input_count > 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        infr_shape expected{};
        if (infr_conv_transpose_output_shape(static_cast<const infr_conv_transpose_params*>(node.params), &x_shape,
                                             &expected) != INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "embedding")) {
        /* The only validation here that looks at an **input's dtype**: `inputs[1]` holds token
         * ids, and reading a float slot as int32 would produce indices nobody wrote. The slot's
         * declared dtype is the only place that promise is recorded, so it is checked against
         * `INFR_DTYPE_I32` rather than trusted from the element count.
         *
         * 这里是唯一一处要**看输入 dtype** 的校验：`inputs[1]` 装的是 token 下标，而把一个浮点槽
         * 当 int32 读会得到没人写过的下标。槽自己声明的 dtype 是那个承诺唯一被记录的地方，所以
         * 它被拿来与 `INFR_DTYPE_I32` 比对，而不是靠元素数去猜。 */
        if (node.params == nullptr || node.input_count != 2U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const auto* gather = static_cast<const infr_embedding_params*>(node.params);
        const infr_graph_slot& table_slot = slots[node.inputs[0]];
        const infr_graph_slot& index_slot = slots[node.inputs[1]];
        if (slot_dtype(index_slot) != INFR_DTYPE_I32 || index_slot.elem_count != gather->tokens) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_shape expected{};
        const infr_shape table_shape = slot_shape(table_slot);
        if (infr_embedding_output_shape(&table_shape, gather, &expected) != INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "matmul")) {
        /* A product's geometry is the one thing an element count cannot say: `[M, K]` times
         * `[K, N]` and `[M, K]` times `[N, K]` have the same operands and different answers, and
         * the difference is decided by a parameter rather than by a shape. So the row is checked
         * through the same function the operator uses -- a second copy of the extent arithmetic
         * here is a second place for `K` to disagree with itself.
         *
         * 乘积的几何正是元素数说不出的那件事：`[M, K]` 乘 `[K, N]` 与乘 `[N, K]` 操作数相同、
         * 答案不同，而这个差别由一个参数决定而不是由形状决定。所以这一行走算子自己用的同一个
         * 函数——在这里再写一份尺寸换算，就是第二处让 `K` 与它自己分歧的地方。 */
        if (node.params == nullptr || node.input_count != 2U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape a_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape b_shape = slot_shape(slots[node.inputs[1]]);
        infr_shape expected{};
        if (infr_matmul_output_shape(&a_shape, &b_shape, static_cast<const infr_matmul_params*>(node.params),
                                     &expected) != INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "rope")) {
        /* `rope` preserves the shape, so -- as with `softmax` -- there is nothing to compute,
         * only something to compare. The tables' own geometry (are there rows for
         * `start + positions`, is `dim` even) is left to the routine: it is the same check it
         * would run in the first microsecond of the forward, and duplicating it here would put
         * a second copy of "how many rows does a table need" next to the first.
         *
         * `rope` 保持形状，所以——与 `softmax` 一样——没有东西要算，只有东西要比。表自身的几何
         * （`start + positions` 行够不够、`dim` 是不是偶数）留给例程：那是它在前向的第一微秒就
         * 会跑的同一个检查，在这里重复等于把"表需要多少行"抄成第二份。
         */
        if (node.params == nullptr || node.input_count != 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        const infr_shape y_shape = slot_shape(slots[out]);
        if (x_shape.rank == 0U || y_shape.rank != x_shape.rank || y_shape.elem_count != x_shape.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < x_shape.rank; ++a) {
            if (y_shape.dims[a] != x_shape.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "resize")) {
        /* `resize` changes the extent, so it has to be named **before** the equal-extent rule at
         * the end of this chain: that rule is what a node falls into when no other branch
         * matched, and an upsample is precisely a node whose output is not its input's shape.
         *
         * The expected shape comes from `infr_resize_output_shape`, never from extents read out
         * of `params` a second time here: a second reading of the same target extents is a
         * second definition, and the two would disagree on the day one of them learned a new
         * mode. The dtype rule is the operator's own, stated once: fp32 or int8, same on both
         * sides -- a mixed pair would be the silent-garbage case `mixed_dtype` exists to refuse.
         *
         * `resize` 改变尺寸，所以必须在链末那条等长规则**之前**点名：那条规则是没有别的分支匹配
         * 时节点掉进去的地方，而上采样恰恰是一个输出形状不等于输入形状的节点。
         *
         * 期望形状来自 `infr_resize_output_shape`，绝不在这里把 `params` 里的目标长度再读一遍：
         * 对同一组目标长度的第二次读法就是第二个定义，两者会在其中一个学会新模式的当天分歧。dtype
         * 规则是算子自己的、只写一次：fp32 或 int8，两侧相同——混合配对正是 `mixed_dtype` 存在
         * 的理由所要拒绝的静默垃圾。 */
        if (node.params == nullptr || node.input_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* Only the dtype **set** is checked here; "one dtype per node" is the table rule above,
         * and repeating it would be a second definition of the same fact. A dtype outside
         * fp32/int8 is `UNSUPPORTED` rather than `INVALID_ARGUMENT` because it is the status
         * `infr_resize_f32` itself returns for it: this version cannot express it, the caller
         * did not build anything wrong.
         *
         * 这里只查 dtype 的**集合**；"一节点一 dtype"是上面那条表规则，在这里重说一遍等于给同一个
         * 事实写第二个定义。fp32/int8 以外的类型返回 `UNSUPPORTED` 而不是 `INVALID_ARGUMENT`，
         * 因为那正是 `infr_resize_f32` 对它的返回值：是这个版本表达不了，而不是调用方搭错了。 */
        const infr_dtype dtype = slot_dtype(slots[out]);
        if (infr_detail_dtype_is_float(dtype) == 0 && dtype != INFR_DTYPE_I8) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_shape x_shape = slot_shape(slots[node.inputs[0]]);
        infr_shape expected{};
        if (infr_resize_output_shape(&x_shape, static_cast<const infr_resize_params*>(node.params), &expected) !=
            INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_shape y_shape = slot_shape(slots[out]);
        if (y_shape.rank != expected.rank || y_shape.elem_count != expected.elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < expected.rank; ++a) {
            if (y_shape.dims[a] != expected.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (same_name(node.op, "sum") || same_name(node.op, "max")) {
        /* A reduction's output is one element, and saying so here is what lets `max` exist as a
         * node at all: without this branch the equal-extent rule below rejects it, because a
         * 4-element input and a 1-element output is exactly what a reduction is.
         *
         * 归约的输出是一个元素，写明这一点正是让 `max` 能作为节点存在的原因：没有这个分支，
         * 下面的等长规则会拒掉它，而 4 元素输入、1 元素输出正是归约的定义。 */
        if (slots[out].elem_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else if (slots[node.inputs[0]].elem_count != slots[out].elem_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status infr_op_handler_register(const infr_op_handler* handler, const char** why) {
    if (why != nullptr) {
        *why = nullptr;
    }
    if (handler == nullptr) {
        if (why != nullptr) {
            *why = "operator handler is null";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (handler->struct_size != sizeof(infr_op_handler) || handler->version != INFR_OP_HANDLER_VERSION) {
        if (why != nullptr) {
            *why = "operator handler struct_size or version is unsupported";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (handler->name == nullptr || handler->name[0] == '\0') {
        if (why != nullptr) {
            *why = "operator handler has no name";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (handler->arity_min > handler->arity || handler->outputs == 0U || handler->outputs > 16U ||
        handler->execute == nullptr) {
        if (why != nullptr) {
            *why = "operator handler arity, outputs or execute hook is invalid";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::size_t name_len = std::strlen(handler->name); /* DevSkim: ignore DS140021 */
    if (name_len >= kOpHandlerNameCapacity) {
        if (why != nullptr) {
            *why = "operator handler name is too long";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < g_op_handler_count; ++i) {
        if (std::strcmp(g_op_handlers[i].name, handler->name) == 0) {
            if (same_handler(g_op_handlers[i].handler, *handler)) {
                return INFR_OK;
            }
            if (why != nullptr) {
                *why = "a conflicting handler is already registered for this operator";
            }
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    if (g_op_handler_count >= kOpHandlerCapacity) {
        if (why != nullptr) {
            *why = "the operator handler table is full";
        }
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    op_handler_entry& entry = g_op_handlers[g_op_handler_count];
    entry.handler = *handler;
    std::memcpy(entry.name, handler->name, name_len + 1U); /* DevSkim: ignore DS121708 */
    entry.handler.name = entry.name;
    ++g_op_handler_count;
    return INFR_OK;
}

infr_status infr_op_handler_unregister(const char* name) {
    if (name == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < g_op_handler_count; ++i) {
        if (std::strcmp(g_op_handlers[i].name, name) == 0) {
            for (uint32_t j = i + 1U; j < g_op_handler_count; ++j) {
                g_op_handlers[j - 1U] = g_op_handlers[j];
            }
            g_op_handlers[g_op_handler_count - 1U] = op_handler_entry{};
            --g_op_handler_count;
            return INFR_OK;
        }
    }
    return INFR_OK;
}

infr_status infr_graph_init(infr_graph* graph, infr_graph_mode mode, const infr_graph_slot* slots, uint32_t slot_count,
                            const infr_graph_node* nodes, uint32_t node_count, infr_workspace* workspace,
                            infr_activation_region* activation, infr_state_region* state) {
    if (graph == nullptr || slots == nullptr || nodes == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (slot_count == 0U || slot_count > INFR_GRAPH_MAX_SLOTS) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (node_count == 0U || node_count > INFR_GRAPH_MAX_NODES) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool retains = mode == INFR_GRAPH_GRAD || mode == INFR_GRAPH_STEP;
    if (mode != INFR_GRAPH_EVAL && !retains) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (retains ? activation == nullptr : workspace == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    /* Every slot is checked once, before anything is allocated: a graph that
   * would fail halfway leaves the legs with holes that no later call can
   * attribute.
   *
   * 每个槽在任何分配之前先查一遍：半途失败的图会在腿上留下没人能归因的洞。 */
    uint32_t widest = 0U;
    for (uint32_t s = 0U; s < slot_count; ++s) {
        if (slots[s].elem_count == 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_dtype dtype = slot_dtype(slots[s]);
        const uint32_t dtype_size = infr_detail_dtype_size(dtype);
        if (dtype_size == 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* Reverse bodies and RMSProp/SGD index every slot through `float*`, so a slot narrower
         * than a float cannot safely hold a gradient or the scratch buffer. Refusing those
         * narrow slots here keeps the whole training allocation type-safe; width-4 slots such
         * as the embedding index stay legal because a float-sized write is still in bounds.
         * A trainable parameter must be F32 because both optimisers update it as a float.
         *
         * 反向体与 RMSProp/SGD 都用 `float*` 索引每个槽，所以比 float 更窄的槽装不下梯度或
         * scratch。在这里拒绝窄槽，才能让整个训练分配类型安全；embedding 下标这类 4 字节槽仍
         * 合法，因为按 float 宽写仍在界内。可训参数必须是 F32，因为两个优化器都按 float 更新它。 */
        if (retains && (dtype_size < sizeof(float) || (slots[s].is_parameter != 0U && dtype != INFR_DTYPE_F32))) {
            return INFR_ERR_UNSUPPORTED;
        }
        if ((slots[s].is_parameter != 0U || slots[s].persistent != 0U) && state == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (slots[s].elem_count > widest) {
            widest = slots[s].elem_count;
        }
    }
    /* Who produces each slot. A slot with no producer is a **graph input**: the
   * caller fills it, so reading it is legal from the first node. Requiring
   * every input to be written by an earlier node instead would reject every
   * graph that has one -- which is all of them.
   *
   * 每个槽由谁产出。没有产出者的槽是**图输入**：调用方填它，所以第一个节点读它就是合法的。反过来
   * 要求每个输入都由更早的节点写过，会拒绝掉每一张带输入的图——也就是所有的图。
   */
    int32_t producer[INFR_GRAPH_MAX_SLOTS];
    for (uint32_t s = 0U; s < INFR_GRAPH_MAX_SLOTS; ++s) {
        producer[s] = -1;
    }
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        if (is_declaration(node.op)) {
            /* A declaration has no operator to check and no arithmetic to type-check; its slot
             * stays a graph input or a declared answer, which is what `producer == -1` already
             * means below.
             * 声明既没有算子可查、也没有算术要定类型；它占的槽保持"图输入"或"被声明的答案"，
             * 而那正是下面 `producer == -1` 已经表达的意思。 */
            continue;
        }
        const infr_op_handler* custom = find_handler(node.op);
        if (custom != nullptr) {
            if ((node.input_count > 0U && node.inputs == nullptr) || node.outputs == nullptr) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            const uint32_t minimum = custom->arity_min == 0U ? custom->arity : custom->arity_min;
            if (node.input_count > custom->arity || node.input_count < minimum ||
                node.output_count != custom->outputs) {
                return INFR_ERR_UNSUPPORTED;
            }
            for (uint32_t i = 0U; i < node.input_count; ++i) {
                if (node.inputs[i] >= slot_count) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            }
            for (uint32_t o = 0U; o < node.output_count; ++o) {
                if (node.outputs[o] >= slot_count) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            }
            if (retains) {
                return INFR_ERR_UNSUPPORTED;
            }
            const char* hook_why = nullptr;
            infr_status hook_status = INFR_OK;
            if (custom->validate != nullptr) {
                hook_status = custom->validate(slots, slot_count, &node, &hook_why);
            }
            if (hook_status == INFR_OK && custom->deduce != nullptr) {
                hook_status = custom->deduce(slots, slot_count, &node, &hook_why);
            }
            if (hook_status == INFR_OK && custom->plan != nullptr) {
                hook_status = custom->plan(slots, slot_count, &node, &hook_why);
            }
            if (hook_status != INFR_OK) {
                return hook_status;
            }
            for (uint32_t o = 0U; o < node.output_count; ++o) {
                const uint32_t produced = node.outputs[o];
                if (producer[produced] != -1) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
                producer[produced] = static_cast<int32_t>(n);
            }
            continue;
        }
        const op_row* row = find_op(node.op);
        if (row == nullptr || node.inputs == nullptr || node.outputs == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        /* `row->outputs` is 1 for every row but `svdf`, so this is the same refusal it has always
         * been for every other node -- the comparison result cannot change for a graph that exists.
         *
         * 除 `svdf` 外每一行的 `row->outputs` 都是 1，所以对其它任何节点这仍是它一直有的那条拒绝
         * ——对一张已经存在的图，比较结果不可能改变。 */
        if (node.input_count > row->arity || node.output_count != row->outputs ||
            node.input_count < (row->arity_min == 0U ? row->arity : row->arity_min)) {
            return INFR_ERR_UNSUPPORTED;
        }
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            if (node.inputs[i] >= slot_count) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        const uint32_t out = node.outputs[0];
        /* One dtype per node, checked rather than assumed: an int8 kernel body casts its pointers
         * without looking, so a node that mixes an f32 input with an i8 output would produce silent
         * garbage rather than an error.
         *
         * The two **boundary operators** are the exception, and the exception is a cell in the op
         * table (`mixed_dtype`), not a name comparison here: `quantize` (f32 -> i8) and
         * `dequantize` (i8 -> f32) are exactly the mixed nodes a quantised pipeline needs, and
         * refusing them wholesale was what kept a mixed-precision graph inexpressible (ADR-011).
         * Their dispatch is keyed by the **input** dtype, and the quantisation record comes from
         * whichever side is integer -- both consequences are spelled out where they happen.
         *
         * 本版本每个节点一种 dtype，而且是**检查**出来的：int8 内核体直接强转指针、不做判断，于是
         * "f32 进、i8 出"的节点会产出静默的垃圾而不是一个错误。
         *
         * **边界算子**是例外，而这个例外是算子表里的一个单元（`mixed_dtype`），不是这里的名字比较：
         * `quantize`（f32 -> i8）与 `dequantize`（i8 -> f32）正是量化流水线要的混合节点，把它们整
         * 体拒掉才是"混合精度图不可表达"的原因（ADR-011）。它们的派发按**输入** dtype 建键，量化
         * 记录取自**整数的那一侧**——两条后果都写在它们发生的地方。 */
        if (row->mixed_dtype) {
            /* The inputs must still agree with each other: a boundary operator has one integer side
             * and one float side, so "two inputs of different types" is a graph this rule cannot
             * describe -- not a case to guess at.
             * 输入之间仍要彼此一致：边界算子一侧整数、一侧浮点，"两个输入类型不同"是这条规则描述
             * 不了的事，不是可以猜的情形。
             *
             * The operand a row names as `float_operand` is the one exception,
             * and it is the row's own cell rather than this loop's judgement: a
             * packed-weight decode carries its scales in a second operand that is
             * float **by design**, and the operator's own validation already says
             * which dtypes those two operands must be. Without the cell the rule
             * refused every such graph while the body existed, which is a refusal
             * no caller could act on.
             *
             * 行里点名 `float_operand` 的那个操作数是唯一例外，而它是行自己的单元、不是这个
             * 循环的判断：打包权重解码把 scale 放在第二个操作数里，那是**设计上**的浮点，而算子
             * 自己的校验已经说过这两个操作数必须是什么类型。没有这一格，规则会拒掉每一张这样的
             * 图，而体是存在的——那是一种调用方无法据以行动拒绝。 */
            for (uint32_t i = 1U; i < node.input_count; ++i) {
                if ((row->float_operands & (1U << i)) != 0U) {
                    continue;
                }
                if (slot_dtype(slots[node.inputs[i]]) != slot_dtype(slots[node.inputs[0]])) {
                    return INFR_ERR_UNSUPPORTED;
                }
            }
            if (slot_dtype(slots[out]) == slot_dtype(slots[node.inputs[0]])) {
                /* A boundary node that does not change the type is a mistake with no meaning: the
                 * caller meant `copy`, and saying so here keeps the arithmetic honest instead of
                 * silently reinterpreting bytes.
                 * 不改变类型的边界节点是没有意义的笔误：调用方要的是 `copy`，在这里点明才能让算术
                 * 诚实，而不是悄悄重新解释字节。 */
                return INFR_ERR_UNSUPPORTED;
            }
            /* A quantisation is not differentiable as a function (it is a step), and a
             * straight-through estimator would be a training-path decision this library has not
             * made (C3). Refusing GRAD/STEP here is the honest place to say so.
             * 量化作为函数不可微（它是阶跃），而直通估计是属于训练路径的、本库还未做的决定（C3）。
             * 在 GRAD/STEP 上拒绝，是诚实地把这个边界说出来。 */
            if (retains) {
                return INFR_ERR_UNSUPPORTED;
            }
        } else {
            /* A row that declares an **index output** (`shape`) keeps the rule for its operands and
             * exempts the slot it writes: the values it stores are extents, not samples, so they are
             * int32 whatever the operand is. The exemption is the cell; which type the output must
             * be is the operator's own validation.
             *
             * 声明了**下标输出**（`shape`）的行对它的操作数保留这条规则、只豁免它写的那个槽：它存的
             * 值是各轴长度而不是采样值，所以无论操作数是什么类型，它们都是 int32。豁免是那一格；输出
             * 必须是什么类型由算子自己的校验说。 */
            const infr_dtype node_dtype = slot_dtype(slots[out]);
            const infr_dtype operand_dtype = row->index_output ? slot_dtype(slots[node.inputs[0]]) : node_dtype;
            for (uint32_t i = 0U; i < node.input_count; ++i) {
                if (row->index_operand == i) {
                    /* Exempt, not unchecked: which type this operand must be is the operator's own
                     * question, answered where the operator's other geometry is checked. Exempting it
                     * here is what lets the rule above stay unconditional for every other operand.
                     *
                     * 豁免，而不是不查：这个操作数必须是什么类型是**算子自己**的问题，答在它别的几何
                     * 被检查的地方。在这里豁免它，正是上面那条规则能对其余每个操作数保持无条件的原因。 */
                    continue;
                }
                if (row->i32_operand == i) {
                    /* Same exemption, different question: an int8 convolution's bias is an int32
                     * accumulator with no scale, so it cannot be compared to the output's dtype.
                     * The cell also removes the need for a quantisation record on that slot -- the
                     * "an integer slot needs a scale" rule below looks at the **output** only, and
                     * a bias has no scale to give.
                     *
                     * 同一个豁免、不同的问题：int8 卷积的偏置是一个没有 scale 的 int32 累加量，所以
                     * 它没法与输出的 dtype 相比。这一格同时也免掉了那个槽的量化记录——下面"整数槽需要
                     * scale"那条规则只看**输出**，而偏置没有 scale 可给。 */
                    continue;
                }
                if (slot_dtype(slots[node.inputs[i]]) != operand_dtype) {
                    return INFR_ERR_UNSUPPORTED;
                }
            }
        }
        const infr_dtype node_dtype = slot_dtype(slots[out]);
        /* An **index output** is the second exception to "an integer slot needs a scale": a dims
         * vector is not a quantised activation, so there is nothing for a scale to describe. Every
         * other integer slot still has to say where its scale came from.
         *
         * **下标输出**是"整数槽需要 scale"的第二处例外：一条各轴长度不是量化激活，没有任何东西需要
         * scale 来描述。其它每一个整数槽仍然要说清它的 scale 从哪来。 */
        if (infr_detail_dtype_is_float(node_dtype) == 0 && slots[out].quant.kind == INFR_QUANT_NONE &&
            !row->index_output) {
            /* An integer slot with no quantisation record has no scale, so every kernel that reads
             * one would reject it at run time -- after the graph was declared well formed. Refusing
             * it here keeps `infr_graph_init` the one place that says whether a graph is runnable.
             *
             * 没有量化记录的整数槽没有 scale，于是每个读它的内核都会在运行期拒绝——那是在图被宣布
             * 合法之后。在这里拒绝它，才能让 `infr_graph_init` 成为"这张图能不能跑"的唯一说法。 */
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (row->mixed_dtype && infr_detail_dtype_is_float(slot_dtype(slots[node.inputs[0]])) == 0 &&
            slots[node.inputs[0]].quant.kind == INFR_QUANT_NONE) {
            /* `dequantize` reads an integer slot, so the record it needs is on the **input** side
             * and the check above (which looks at the output) does not see it. A missing scale
             * there is a graph input the caller never filled in -- refused here for the same reason
             * as the output-side check: `infr_graph_init` is the one place that says whether a
             * graph is runnable.
             * `dequantize` 读的是整数槽，所以它需要的记录在**输入**那侧，上面的检查（看输出）看不到
             * 它。那里缺 scale 意味着调用方从没填过的图输入——在这里拒掉，理由与输出侧那条相同。 */
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* Every output this node declares, not just the first: a second slot with no producer would
         * be readable by a later node as if it were a graph input, and would never be checked for
         * being written twice. The loop is one iteration for every row but `svdf`, so the pass over
         * an existing graph is unchanged.
         *
         * 这个节点声明的**每一个**输出，而不只是第一个：一个没有产出者的第二槽会被后面的节点当作
         * 图输入来读，也永远不会被查"写两次"。除 `svdf` 外每一行这个循环都只转一圈，于是对既有图的
         * 这一趟没有变化。 */
        for (uint32_t o = 0U; o < node.output_count; ++o) {
            const uint32_t produced = node.outputs[o];
            if (produced >= slot_count) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (producer[produced] != -1) {
                return INFR_ERR_INVALID_ARGUMENT; /* written twice */
            }
            producer[produced] = static_cast<int32_t>(n);
        }
    }
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        if (is_declaration(node.op)) {
            continue;
        }
        if (find_handler(node.op) != nullptr) {
            for (uint32_t i = 0U; i < node.input_count; ++i) {
                const uint32_t in = node.inputs[i];
                if (producer[in] != -1 && producer[in] >= static_cast<int32_t>(n)) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            }
            continue;
        }
        const op_row* row = find_op(node.op);
        const uint32_t out = node.outputs[0];
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            const uint32_t in = node.inputs[i];
            /* A producer that has not run yet means the node list is not in execution
       * order: accepting it would read uninitialised memory and produce a
       * plausible model.
       *
       * 产出者还没跑过，说明节点表不是执行序：接受它就会读到未初始化的内存，产出一个看起来
       * 合理的模型。 */
            /* `producer[in] == n` means **this** node produces the slot it reads -- in-place, which
             * only `svdf` declares. It is allowed for exactly the rows that say `outputs > 1`, so
             * the rule for every other row is unchanged: a producer that has not run yet is still
             * refused, and the only relaxed case is the one a row asked for.
             *
             * `producer[in] == n` 表示**这个**节点产出它自己读的槽——就地，只有 `svdf` 会声明它。
             * 它只为声明了 `outputs > 1` 的行放行，于是其它每一行的规则不变：还没跑的产出者照样被拒，
             * 唯一被放宽的情形是某一行主动要求的那一个。 */
            const bool in_place = producer[in] == static_cast<int32_t>(n) && row->outputs > 1U;
            if (producer[in] != -1 && producer[in] >= static_cast<int32_t>(n) && !in_place) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        const infr_status geometry_status = validate_node_geometry(node, slots, out, retains);
        if (geometry_status != INFR_OK) {
            return geometry_status;
        }
        /* Only the two elementwise pairs must have equal extents. `scale` and
     * `shift` read a single scalar from `inputs[1]`, so requiring equality
     * there would reject every use of them -- which is how this check first
     * failed.
     *
     * 只有两对逐元素算子要求等长。`scale` 与 `shift` 从 `inputs[1]`
     * 读一个标量，在那里要求等长
     * 会拒绝它们的每一次使用——这条检查第一次就是这么失败的。 */
        if ((same_name(node.op, "add") || same_name(node.op, "mul") || same_name(node.op, "sub") ||
             same_name(node.op, "div") || same_name(node.op, "maximum") || same_name(node.op, "minimum")) &&
            slots[node.inputs[1]].elem_count != slots[node.inputs[0]].elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }

    /* Graph fields are written only after every validation passes, so a rejected
     * declaration leaves the caller's graph untouched.
     *
     * 只有全部校验通过后才写图字段，于是被拒绝的声明不会改动调用方的图。 */
    graph->mode = mode;
    graph->slots = slots;
    graph->slot_count = slot_count;
    graph->nodes = nodes;
    graph->node_count = node_count;
    graph->workspace = workspace;
    graph->activation = activation;
    graph->state = state;
    graph->scratch = nullptr;
    graph->scratch_count = 0U;
    for (uint32_t s = 0U; s < INFR_GRAPH_MAX_SLOTS; ++s) {
        graph->data[s] = nullptr;
        graph->grad[s] = nullptr;
        /* Trainable by default: a caller that never calls `infr_graph_set_trainable` keeps the
         * behaviour this library had before the mask existed, so adding it could not change the
         * meaning of an existing graph.
         *
         * 默认全可训：从不调用 `infr_graph_set_trainable` 的调用方保持掩码存在之前的行为，
         * 于是加这张掩码不可能改变任何既存图的含义。 */
        graph->trainable[s] = 1U;
    }

    /* Allocation failure must not leave half a graph in the legs: remember where each
     * leg started and rewind all of them, then clear the graph so a failed init is not
     * mistaken for a runnable graph.
     *
     * 分配失败不能让腿里留下半张图：记住每条腿的起点，失败时全部回卷，并清空图，
     * 避免失败的 init 被误认为可运行的图。 */
    const size_t workspace_before = workspace != nullptr ? infr_workspace_used(workspace) : 0U;
    const size_t state_before = state != nullptr ? infr_state_used(state) : 0U;
    const size_t activation_before = activation != nullptr ? infr_activation_used(activation) : 0U;
    auto rollback = [&]() {
        if (workspace != nullptr) {
            (void)infr_workspace_release(workspace, workspace_before);
        }
        if (state != nullptr) {
            state->used_bytes = state_before;
        }
        if (activation != nullptr) {
            activation->used_bytes = activation_before;
        }
        *graph = infr_graph{};
    };

    /* Allocation happens only after the whole graph is known to be well formed.
   * Parameters go to the persist leg, everything else to whichever leg the mode
   * names, and gradients get their own buffers because `exp`/`sigmoid`/`tanh`'s
   * reverse bodies read `y` -- overwriting it in place would destroy the value
   * they need.
   *
   * 只有在整张图被确认合法之后才分配。参数进持久腿，其余按模式进对应的腿；梯度单独占缓冲，因为
   * `exp`/`sigmoid`/`tanh` 的反向体读的是 `y`——原地覆盖会毁掉它们需要的值。 */
    for (uint32_t s = 0U; s < slot_count; ++s) {
        /* A `reshape` output owns nothing: its bytes are the input's. Skipping the allocation is
         * the difference between a view and a copy at the only place the difference is observable
         * -- the budget. The pointer is filled in by the second pass below, because the source slot
         * may have a higher id than the view it feeds.
         *
         * `reshape` 的输出什么也不拥有：它的字节就是输入的。跳过这次分配，正是"视图"与"拷贝"
         * 在唯一能被观察到的地方——预算——上的差别。指针由下面的第二趟填，因为源槽的 id 可能比它
         * 喂的那个视图更大。 */
        if (reshape_source_of(nodes, node_count, s) != UINT32_MAX) {
            continue;
        }
        /* Sized by the slot's own element width. Before this line every slot got four bytes per
         * element, which for an int8 activation is a 4x over-allocation: harmless on a host and the
         * difference between fitting and not on a 128 KiB part.
         *
         * 按槽自己的元素宽度定尺寸。这一行之前每个槽都按每元素四字节分配，对 int8 激活就是 4 倍
         * 过量占用：在宿主上无害，在 128 KiB 的片子上是"装得下"与"装不下"的差别。 */
        const size_t bytes = static_cast<size_t>(slots[s].elem_count) * infr_detail_dtype_size(slot_dtype(slots[s]));
        infr_status status;
        if (slots[s].is_parameter != 0U || slots[s].persistent != 0U) {
            status = infr_state_alloc(state, bytes, alignof(float), &graph->data[s]);
        } else if (retains) {
            status = infr_activation_alloc(activation, bytes, alignof(float), &graph->data[s]);
        } else {
            status = infr_workspace_alloc(workspace, bytes, alignof(float), &graph->data[s]);
        }
        if (status != INFR_OK) {
            rollback();
            return status;
        }
        if (retains) {
            status = infr_activation_alloc(activation, bytes, alignof(float), &graph->grad[s]);
            if (status != INFR_OK) {
                rollback();
                return status;
            }
        }
    }
    if (retains) {
        /* One scratch of the widest slot: a reverse body writes its result there
     * and the pass adds it into the target's gradient, which is what makes
     * accumulation order-independent.
     *
     * 一块最宽槽大小的临时区：反向体把结果写在那里，本趟再把它累加进目标梯度——累加因此与顺序无关。
     */
        const size_t bytes = static_cast<size_t>(widest) * sizeof(float);
        const infr_status status = infr_activation_alloc(activation, bytes, alignof(float), &graph->scratch);
        if (status != INFR_OK) {
            rollback();
            return status;
        }
        graph->scratch_count = widest;
    }
    /* Second pass: a view points at its source. After the first pass every owning slot has its
     * buffer, so the order of the two slot ids no longer matters.
     *
     * 第二趟：视图指向它的源。第一趟之后每个"拥有字节"的槽都有缓冲了，于是两个槽 id 的先后
     * 顺序不再影响结果。 */
    for (uint32_t s = 0U; s < slot_count; ++s) {
        const uint32_t source = reshape_source_of(nodes, node_count, s);
        if (source != UINT32_MAX) {
            graph->data[s] = graph->data[source];
        }
    }
    return INFR_OK;
}

infr_status infr_graph_init_profile(infr_graph* graph, infr_graph_mode mode, const infr_graph_slot* slots,
                                    uint32_t slot_count, const infr_graph_node* nodes, uint32_t node_count,
                                    infr_workspace* workspace, infr_activation_region* activation,
                                    infr_state_region* state, const char* profile_id, const char* profile_hash) {
    if (profile_id == nullptr || profile_hash == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_runtime_profile profile{};
    const infr_status profile_status = infr_runtime_limits(&profile);
    if (profile_status != INFR_OK) {
        return profile_status;
    }
    if (std::strcmp(profile_id, profile.profile_id) != 0 || std::strcmp(profile_hash, profile.profile_hash) != 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    return infr_graph_init(graph, mode, slots, slot_count, nodes, node_count, workspace, activation, state);
}

/**
 * @brief [en] Address of a slot's forward buffer, or null for an out-of-range
 * slot.
 * @brief [zh] 某槽前向缓冲的地址；槽 id 越界时为空。
 * @since 0.1.0
 */
void* infr_graph_slot_data(const infr_graph* graph, uint32_t slot) {
    if (graph == nullptr || slot >= graph->slot_count || slot >= INFR_GRAPH_MAX_SLOTS) {
        return nullptr;
    }
    return graph->data[slot];
}

/**
 * @brief [en] Address of a slot's gradient buffer, or null in `EVAL` or for an
 * out-of-range slot.
 * @brief [zh] 某槽梯度缓冲的地址；`EVAL` 下或槽 id 越界时为空。
 * @since 0.1.0
 */
void* infr_graph_grad_data(const infr_graph* graph, uint32_t slot) {
    if (graph == nullptr || slot >= graph->slot_count || slot >= INFR_GRAPH_MAX_SLOTS) {
        return nullptr;
    }
    return graph->grad[slot];
}

/**
 * @brief [en] Run the nodes in order; dispatch is by name through the kernel
 * registry.
 * @brief [zh] 按顺序执行节点；派发按名字走内核注册表。
 * @since 0.1.0
 */
infr_status infr_graph_forward(infr_graph* graph) {
    if (graph == nullptr || graph->slots == nullptr || graph->nodes == nullptr || graph->data[0] == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t n = 0U; n < graph->node_count; ++n) {
        const infr_graph_node& node = graph->nodes[n];
        if (is_declaration(node.op)) {
            /* Nothing to compute, and `find_op` would answer null for it -- see `is_declaration`.
             * 没有东西要算，而 `find_op` 会对它答 null——见 `is_declaration`。 */
            continue;
        }
        const uint32_t out = node.outputs[0];
        const infr_op_handler* custom = find_handler(node.op);
        if (custom != nullptr) {
            uint32_t scratch_bytes = 0U;
            const char* hook_why = nullptr;
            infr_status hook_status = INFR_OK;
            if (custom->scratch != nullptr) {
                hook_status = custom->scratch(graph->slots, graph->slot_count, &node, &scratch_bytes, &hook_why);
            }
            if (hook_status != INFR_OK) {
                return hook_status;
            }
            void* scratch = nullptr;
            size_t mark = 0U;
            if (scratch_bytes > 0U) {
                if (graph->workspace == nullptr) {
                    return INFR_ERR_UNSUPPORTED;
                }
                mark = infr_workspace_mark(graph->workspace);
                hook_status =
                    infr_workspace_alloc(graph->workspace, scratch_bytes, alignof(std::max_align_t), &scratch);
                if (hook_status != INFR_OK) {
                    return hook_status;
                }
            }
            const infr_status executed = custom->execute(graph, &node, scratch, scratch_bytes, &hook_why);
            if (scratch_bytes > 0U) {
                const infr_status released = infr_workspace_release(graph->workspace, mark);
                if (executed == INFR_OK && released != INFR_OK) {
                    return released;
                }
            }
            if (executed != INFR_OK) {
                return executed;
            }
            continue;
        }
        if (find_op(node.op) == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }

        /* One dtype per node, taken from the **output** slot: a kernel is instantiated to produce
         * the type its result has, and the registry is keyed that way (`(name, dtype, quant)`). The
         * input pointers are then whatever the slots hold -- which is why this function stopped
         * casting them to `float*` at the call site.
         *
         * 每个节点一种 dtype，取自**输出**槽：一个内核是为它要产出的类型实例化的，注册表也正是按
         * `(名字, dtype, quant)` 建键的。于是输入指针就是槽里那个东西本身——这也是本函数不再在调用点
         * 把它们转成 `float*` 的原因。 */
        const infr_graph_slot& out_slot = graph->slots[out];
        const op_row* row = find_op(node.op);
        /* A boundary operator is keyed by its **input** dtype (the registry instantiates `quantize`
         * on f32 and `dequantize` on i8), and its quantisation record lives on the **integer** side
         * -- which is the input for `dequantize` and the output for `quantize`. Both facts come
         * from `row->mixed_dtype`, so a new boundary operator needs no third rule here.
         *
         * 边界算子按**输入** dtype 建键（注册表把 `quantize` 实例化在 f32、`dequantize` 在 i8），
         * 量化记录在**整数**那一侧——`dequantize` 是输入侧、`quantize` 是输出侧。两件事都从
         * `row->mixed_dtype` 推出来，于是再加一个边界算子不需要第三条规则。 */
        const bool mixed = row != nullptr && row->mixed_dtype;
        const infr_graph_slot& quant_slot =
            (mixed && infr_detail_dtype_is_float(slot_dtype(out_slot)) != 0) ? graph->slots[node.inputs[0]] : out_slot;
        const infr_dtype dtype = mixed ? slot_dtype(graph->slots[node.inputs[0]]) : slot_dtype(out_slot);
        const infr_quant_kind quant_kind = slot_quant(quant_slot);
        const infr_quant* quant = quant_kind == INFR_QUANT_NONE ? nullptr : &quant_slot.quant;

        /* Composed operators that a node can name because it can now carry parameters. Their
         * geometry is the slot's own, which is why `infr_graph_slot.shape` had to exist first:
         * `slice` needs a rank, not an element count -- an operator that cuts a window out of a
         * tensor cannot be dispatched by asking a kernel to walk `elem_count` values.
         *
         * 现在因为"节点能带参数"而可以被点名的组合算子。它们的几何来自槽自身——这正是
         * `infr_graph_slot.shape` 必须先存在的原因：`slice` 需要的是阶数，不是元素数；一个从张量
         * 里切窗口的算子没法靠"让内核走 `elem_count` 个值"来派发。 */
        if (same_name(node.op, "resize")) {
            /* No workspace: the integer mapping is monotone, so `infr_resize_f32` writes the output
             * straight from the input in order, one `copy` per run. That is also where its
             * acceleration comes from -- the runs are `copy` calls, so a faster `copy` makes this
             * operator faster without touching this file, the same relationship `conv2d` has with
             * `fc`.
             *
             * 不需要工作区：整数映射是单调的，所以 `infr_resize_f32` 按输出顺序直接从输入写出，每
             * 一段一次 `copy`。它的加速也正是从那里来的——每一段都是一次 `copy` 调用，于是更快的
             * `copy` 让本算子变快而不必改这个文件，与 `conv2d` 和 `fc` 的关系相同。 */
            if (node.params == nullptr || node.input_count != 1U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            const infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            const infr_status resized =
                infr_resize_f32(&input_view, static_cast<const infr_resize_params*>(node.params), &output_view);
            if (resized != INFR_OK) {
                return resized;
            }
            continue;
        }
        if (same_name(node.op, "transpose_conv")) {
            if (node.params == nullptr || node.input_count < 2U || node.input_count > 3U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor filter_view = slot_view(graph->slots[node.inputs[1]], graph->data[node.inputs[1]]);
            const void* bias = node.input_count == 3U ? graph->data[node.inputs[2]] : nullptr;
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            /* Two arms, chosen by the node's dtype, because the two routines take different bias
             * types: fp32 accumulates in float over a float bias, int8 accumulates in int32 over an
             * int32 bias and requantises once. The int8 routine existed and the TFLite importer
             * emitted it while this branch called the fp32 one unconditionally, so an int8
             * `transpose_conv` node was refused at run time with the body available one call away.
             *
             * 两个分支，按节点的 dtype 选，因为两个例程的偏置类型不同：fp32 在 float 里累加、偏置也
             * 是 float；int8 在 int32 里累加、偏置是 int32，并且只重量化一次。int8 例程早就存在、
             * TFLite 导入器也在发出它，而这条分支却无条件调用 fp32 那个——于是一个 int8 的
             * `transpose_conv` 节点在运行期被拒绝，而它的实现就在一次调用之外。 */
            const infr_status spread =
                slot_dtype(out_slot) == INFR_DTYPE_I8
                    ? infr_conv_transpose_i8(&input_view, &filter_view, static_cast<const int32_t*>(bias),
                                             static_cast<const infr_conv_transpose_params*>(node.params), &output_view,
                                             scratch)
                    : infr_conv_transpose_f32(&input_view, &filter_view, static_cast<const float*>(bias),
                                              static_cast<const infr_conv_transpose_params*>(node.params), &output_view,
                                              scratch);
            if (spread != INFR_OK) {
                return spread;
            }
            continue;
        }
        if (same_name(node.op, "max_pool2d")) {
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status pooled = infr_max_pool2d_f32(
                &input_view, static_cast<const infr_pool_params*>(node.params), &output_view, scratch);
            if (pooled != INFR_OK) {
                return pooled;
            }
            continue;
        }
        if (same_name(node.op, "concat")) {
            infr_tensor tensor_storage[8] = {};
            const infr_tensor* views[8] = {};
            for (uint32_t i = 0U; i < node.input_count; ++i) {
                tensor_storage[i] = slot_view(graph->slots[node.inputs[i]], graph->data[node.inputs[i]]);
                views[i] = &tensor_storage[i];
            }
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status joined =
                infr_concat_f32(views, static_cast<const infr_concat_params*>(node.params), &output_view, scratch);
            if (joined != INFR_OK) {
                return joined;
            }
            continue;
        }
        if (same_name(node.op, "dequantize_i4")) {
            /* The extents say everything: `n` is the decoded count and the table's extent is the
             * group count, so the group size is their quotient -- the same number `init` already
             * checked divides evenly.
             *
             * 范围说明了一切：`n` 是解码后的个数、表的大小是组数，于是组大小是它们的商——
             * `init` 已经查过它能整除。 */
            const uint32_t n = static_cast<uint32_t>(slot_shape(graph->slots[node.outputs[0]]).elem_count);
            const uint32_t groups = static_cast<uint32_t>(slot_shape(graph->slots[node.inputs[1]]).elem_count);
            infr_quant quant{};
            quant.kind = INFR_QUANT_PER_GROUP;
            quant.channel_count = n / groups;
            quant.channel_scales = static_cast<const float*>(graph->data[node.inputs[1]]);
            const infr_kernel_desc* body = infr_kernel_find_best("dequantize_i4", INFR_DTYPE_I8, INFR_QUANT_PER_GROUP);
            if (body == nullptr || body->fn == nullptr) {
                return INFR_ERR_UNSUPPORTED;
            }
            const void* inputs_one[1] = {graph->data[node.inputs[0]]};
            void* outputs_one[1] = {graph->data[node.outputs[0]]};
            const infr_status decoded = body->fn(inputs_one, outputs_one, n, &quant);
            if (decoded != INFR_OK) {
                return decoded;
            }
            continue;
        }
        if (same_name(node.op, "fc_i4")) {
            /* One fused dot per output element, the same loop `fc` runs -- except that the weight row
             * is unpacked inside the body instead of having been decoded into a matrix beforehand.
             * The scale slice for a row is `k / group` long, and which row that is comes from the
             * output column, which is graph arithmetic rather than a kernel argument.
             *
             * 每个输出元素一次融合点积，与 `fc` 跑的是同一个循环——只是权重行在体内解包，而不是事先
             * 解成一个矩阵。某一行对应的 scale 切片长 `k / group`，是哪一行由输出列号给出，而那是
             * 图层算术、不是内核参数。 */
            const infr_graph_slot& xs = graph->slots[node.inputs[1]];
            const infr_graph_slot& ss = graph->slots[node.inputs[2]];
            const uint32_t k = xs.cols;
            const uint32_t n = out_slot.cols;
            const uint32_t rows = xs.rows;
            const uint32_t weight_values = n * k;
            const uint32_t group = weight_values / ss.elem_count;
            const uint32_t scales_per_row = k / group;
            const infr_kernel_desc* body = infr_kernel_find_best("fc_i4", INFR_DTYPE_I8, INFR_QUANT_PER_GROUP);
            const uint8_t* packed = static_cast<const uint8_t*>(graph->data[node.inputs[0]]);
            const float* xf = static_cast<const float*>(graph->data[node.inputs[1]]);
            const float* sc = static_cast<const float*>(graph->data[node.inputs[2]]);
            float* yf = static_cast<float*>(graph->data[out]);
            infr_quant quant{};
            uint32_t b;
            uint32_t o;
            if (body == nullptr || body->fn == nullptr) {
                return INFR_ERR_UNSUPPORTED;
            }
            quant.kind = INFR_QUANT_PER_GROUP;
            quant.channel_count = group;
            for (b = 0U; b < rows; ++b) {
                for (o = 0U; o < n; ++o) {
                    const void* ins[2] = {packed + ((size_t)o * (k / 2U)), xf + ((size_t)b * k)};
                    void* outs[1] = {yf + ((size_t)b * n) + o};
                    quant.channel_scales = sc + ((size_t)o * scales_per_row);
                    const infr_status fused = body->fn(ins, outs, k, &quant);
                    if (fused != INFR_OK) {
                        return fused;
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "conv2d") || same_name(node.op, "dwconv2d")) {
            /* Two or three operands: the bias is optional, which is why `op_row` grew a minimum
             * arity. The bias pointer is passed as `nullptr` rather than as a zero-filled slot.
             *
             * 两个或三个操作数：偏置是可选的，这也是 `op_row` 长出最小元数的原因。偏置以 `nullptr`
             * 传入，而不是一个填零的槽。 */
            if (node.params == nullptr || node.input_count < 2U || node.input_count > 3U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor filter_view = slot_view(graph->slots[node.inputs[1]], graph->data[node.inputs[1]]);
            const void* bias = node.input_count == 3U ? graph->data[node.inputs[2]] : nullptr;
            infr_tensor output_view = slot_view(
                out_slot,
                graph
                    ->data[out]); /* Same lending rule as `slice` and `softmax`: a training graph has no workspace, so a
             * zero-capacity region turns "not provided" into BUFFER_TOO_SMALL rather than a null
             * argument.
             *
             * 与 `slice`、`softmax` 同一条借用规则：训练图没有工作区，于是零容量区域把"没给"变成
             * BUFFER_TOO_SMALL，而不是一个空参数错误。 */
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            /* Two arms, chosen by the node's dtype. The int8 routine had existed since the
             * quantisation work and this branch called the fp32 one unconditionally, so **an int8
             * convolution could not be a graph node at all** -- the whole quantised path was
             * reachable only through the C reader, never through `infr_graph`. Measured on
             * 2026-12-08 while wiring the config the segmentation work needs; the bias's int32 type
             * is what made it invisible, and `op_row.i32_operand` is the cell that says so.
             *
             * 两个分支，按节点的 dtype 选。int8 例程从量化那一轮起就存在，而这条分支无条件调用 fp32
             * 那个，于是 **int8 卷积根本不能作为图节点存在**——整条量化路径只能通过 C 读取器到达，
             * 永远不经过 `infr_graph`。这是 2026-12-08 在接分割所需配置时量出来的；让它一直看不见的
             * 是偏置的 int32 类型，而 `op_row.i32_operand` 正是说出这件事的那一格。 */
            const infr_status convolved =
                slot_dtype(out_slot) == INFR_DTYPE_I8
                    ? infr_conv2d_i8(&input_view, &filter_view, static_cast<const int32_t*>(bias),
                                     static_cast<const infr_conv2d_params*>(node.params), &output_view, scratch)
                    : infr_conv2d_f32(&input_view, &filter_view, static_cast<const float*>(bias),
                                      static_cast<const infr_conv2d_params*>(node.params), &output_view, scratch);
            if (convolved != INFR_OK) {
                return convolved;
            }
            continue;
        }
        if (same_name(node.op, "embedding")) {
            infr_tensor table_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            /* The indices are read raw, not through `slot_view`: the routine takes `const int32_t*`
             * because an index is not a tensor -- it has no shape of its own, and giving it one would
             * invent a rank the operator never reads.
             *
             * 下标是**裸读**的，不走 `slot_view`：例程要的是 `const int32_t*`，因为下标不是张量——它
             * 没有自己的形状，给它一个就等于发明一个算子从不读取的秩。 */
            const auto* tokens = static_cast<const int32_t*>(graph->data[node.inputs[1]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            const infr_status gathered = infr_embedding_f32(
                &table_view, tokens, static_cast<const infr_embedding_params*>(node.params), &output_view);
            if (gathered != INFR_OK) {
                return gathered;
            }
            continue;
        }
        if (same_name(node.op, "matmul")) {
            /* Both operands are read as tensors; neither is an index or a static weight, which is
             * what separates this node from `fc` (
             * its second operand is a weight the graph was built around). `scratch` is empty in the
             * `[N, K]` layout and carries the one-shot transpose in the `[K, N]` one, and the
             * operator states that itself -- the graph does not need to know which layout is in use.
             *
             * 两个操作数都按张量读，都不是下标、也不是静态权重——这就是它与 `fc` 的区别（后者的第二
             * 操作数是图围绕它搭起来的权重）。`scratch` 在 `[N, K]` 布局下是空的，在 `[K, N]`
             * 布局下装那一趟转置，而这件事由算子自己声明——图层不需要知道在用哪种布局。 */
            infr_tensor a_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor b_view = slot_view(graph->slots[node.inputs[1]], graph->data[node.inputs[1]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status multiplied = infr_matmul_f32(
                &a_view, &b_view, static_cast<const infr_matmul_params*>(node.params), &output_view, scratch);
            if (multiplied != INFR_OK) {
                return multiplied;
            }
            continue;
        }
        if (same_name(node.op, "rope")) {
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor cos_view = slot_view(graph->slots[node.inputs[1]], graph->data[node.inputs[1]]);
            infr_tensor sin_view = slot_view(graph->slots[node.inputs[2]], graph->data[node.inputs[2]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status rotated =
                infr_rope_f32(&input_view, &cos_view, &sin_view, static_cast<const infr_rope_params*>(node.params),
                              &output_view, scratch);
            if (rotated != INFR_OK) {
                return rotated;
            }
            continue;
        }
        if (same_name(node.op, "softmax")) {
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            /* Same lending rule as `slice`, and the same reason: the routine refuses a null
             * workspace up front, and a training graph's slots live on the activation leg, so there
             * may be no workspace at all. A zero-capacity region turns "not provided" into the
             * truthful BUFFER_TOO_SMALL instead of a misreported null argument.
             *
             * 与 `slice` 同一条借用规则、同一个理由：例程开头就拒绝空工作区，而训练图的槽住在激活腿上，
             * 可能根本没有工作区。零容量区域把"没给"变成如实的 BUFFER_TOO_SMALL，而不是一个被误报的
             * 空参数错误。 */
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status normalised = infr_softmax_f32(
                &input_view, static_cast<const infr_softmax_params*>(node.params), &output_view, scratch);
            if (normalised != INFR_OK) {
                return normalised;
            }
            continue;
        }
        if (same_name(node.op, "relu6") || same_name(node.op, "hard_swish")) {
            /* The two MobileNetV3 activations, composed **here** out of registered kernels rather
             * than re-derived in this file: `relu6 = minimum(relu(x), 6)` and
             * `hard_swish = x * scale(minimum(relu(shift(x, +3)), 6), 1/6)`. Every numeric step is
             * a call to a body the matrix declares, so one definition per operator stays the rule,
             * operation, and a faster `minimum` or `mul` speeds this node up without a line
             * changing here.
             *
             * `minimum` has no scalar form (G-679), so the 6.0 clamp vector is materialised in
             * workspace for the duration of the call and handed back. `hard_swish` also needs an
             * n-element scratch for the sigmoid factor; both allocations are visible in the
             * documented workspace requirement of this operator.
             *
             * 两个 MobileNetV3 激活，在**这里**由已注册内核拼成，而不是在本文件里再推导一遍：
             * `relu6 = minimum(relu(x), 6)`、`hard_swish = x * scale(minimum(relu(shift(x, +3)), 6), 1/6)`。
             * 每一步数值都是一次对矩阵声明的体的调用，所以"每个算子一个定义"仍是规则，而更快的
             * `minimum` 或 `mul` 会让这个节点自动变快、这里一行不用改。
             *
             * `minimum` 没有标量形式（G-679），所以 6.0 的夹取向量在调用期间物化在工作区里、随后
             * 归还。`hard_swish` 另需一块 n 元素的 sigmoid 临时区；两笔分配都写在该算子文档化的
             * 工作区需求里。 */
            const bool hard = same_name(node.op, "hard_swish");
            if (dtype == INFR_DTYPE_I8) {
                const infr_quant* in_quant = &graph->slots[node.inputs[0]].quant;
                const infr_act_i8_fn body = infr_activation_i8(hard ? INFR_ACT_HARD_SWISH : INFR_ACT_RELU6);
                if (quant == nullptr) {
                    return INFR_ERR_UNSUPPORTED;
                }
                if (in_quant->kind != quant->kind || in_quant->scale != quant->scale ||
                    in_quant->zero_point != quant->zero_point) {
                    return INFR_ERR_UNSUPPORTED;
                }
                if (body == nullptr) {
                    return INFR_ERR_NOT_IMPLEMENTED;
                }
                const infr_status active_i8 = body(static_cast<const int8_t*>(graph->data[node.inputs[0]]),
                                                   static_cast<int8_t*>(graph->data[out]), out_slot.elem_count, quant);
                if (active_i8 != INFR_OK) {
                    return active_i8;
                }
                continue;
            }
            const infr_kernel_desc* relu_body = find_body("relu", INFR_DTYPE_F32, INFR_QUANT_NONE);
            const infr_kernel_desc* min_body = find_body("minimum", INFR_DTYPE_F32, INFR_QUANT_NONE);
            const infr_kernel_desc* shift_body = hard ? find_body("shift", INFR_DTYPE_F32, INFR_QUANT_NONE) : nullptr;
            const infr_kernel_desc* scale_body = hard ? find_body("scale", INFR_DTYPE_F32, INFR_QUANT_NONE) : nullptr;
            const infr_kernel_desc* mul_body = hard ? find_body("mul", INFR_DTYPE_F32, INFR_QUANT_NONE) : nullptr;
            if (relu_body == nullptr || min_body == nullptr ||
                (hard && (shift_body == nullptr || scale_body == nullptr || mul_body == nullptr))) {
                return INFR_ERR_NOT_IMPLEMENTED;
            }
            const uint32_t n = out_slot.elem_count;
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const size_t activ_mark = infr_workspace_mark(scratch);
            void* six_raw = nullptr;
            void* factor_raw = nullptr;
            infr_status active =
                infr_workspace_alloc(scratch, static_cast<size_t>(n) * sizeof(float), alignof(float), &six_raw);
            if (active == INFR_OK && hard) {
                active =
                    infr_workspace_alloc(scratch, static_cast<size_t>(n) * sizeof(float), alignof(float), &factor_raw);
            }
            if (active != INFR_OK) {
                (void)infr_workspace_release(scratch, activ_mark);
                return active;
            }
            auto* six = static_cast<float*>(six_raw);
            for (uint32_t i = 0U; i < n; ++i) {
                six[i] = 6.0F;
            }
            const float* x = as_floats(graph->data[node.inputs[0]]);
            float* y = as_floats(graph->data[out]);
            if (hard) {
                auto* factor = static_cast<float*>(factor_raw);
                const float three = 3.0F;
                const float sixth = 1.0F / 6.0F;
                const void* shift_in[2] = {x, &three};
                void* shift_out[1] = {factor};
                active = shift_body->fn(shift_in, shift_out, n, nullptr);
                if (active == INFR_OK) {
                    const void* relu_in[2] = {factor, nullptr};
                    void* relu_out[1] = {factor};
                    active = relu_body->fn(relu_in, relu_out, n, nullptr);
                }
                if (active == INFR_OK) {
                    const void* min_in[2] = {factor, six};
                    void* min_out[1] = {factor};
                    active = min_body->fn(min_in, min_out, n, nullptr);
                }
                if (active == INFR_OK) {
                    const void* scale_in[2] = {factor, &sixth};
                    void* scale_out[1] = {factor};
                    active = scale_body->fn(scale_in, scale_out, n, nullptr);
                }
                if (active == INFR_OK) {
                    const void* mul_in[2] = {x, factor};
                    void* mul_out[1] = {y};
                    active = mul_body->fn(mul_in, mul_out, n, nullptr);
                }
            } else {
                const void* relu_in[2] = {x, nullptr};
                void* relu_out[1] = {y};
                active = relu_body->fn(relu_in, relu_out, n, nullptr);
                if (active == INFR_OK) {
                    const void* min_in[2] = {y, six};
                    void* min_out[1] = {y};
                    active = min_body->fn(min_in, min_out, n, nullptr);
                }
            }
            const infr_status activ_released = infr_workspace_release(scratch, activ_mark);
            const infr_status activ_final = active == INFR_OK ? activ_released : active;
            if (activ_final != INFR_OK) {
                return activ_final;
            }
            continue;
        }
        if (same_name(node.op, "rms_norm") || same_name(node.op, "layer_norm") || same_name(node.op, "attention") ||
            same_name(node.op, "attention_cache")) {
            /* The structured operators call their C routines through tensor views, exactly the way
             * `softmax` does: the geometry lives in the slots, the parameters were attached by the
             * reader, and the workspace story is the same borrow-and-return. Building the views
             * here rather than passing raw pointers is what keeps quantisation records and shapes
             * attached to the operands (G-678's lesson about half-translated loaders).
             *
             * 三个结构化算子与 `softmax` 完全一样地经张量视图调用自己的 C 例程：几何在槽里、参数由
             * 读取器附上、工作区同样是借了必还。在这里构造视图而不是传裸指针，是让量化记录与形状
             * 始终跟着操作数（G-678 关于"只翻译了一半的加载器"的教训）。 */
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_tensor first = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor second = slot_view(graph->slots[node.inputs[1]], graph->data[node.inputs[1]]);
            infr_status structured = INFR_OK;
            if (same_name(node.op, "rms_norm")) {
                structured = infr_rms_norm_f32(&first, &second, static_cast<const infr_rms_norm_params*>(node.params),
                                               &output_view, scratch);
            } else if (same_name(node.op, "layer_norm")) {
                /* Three operands mean `(input, scale, bias)`; two mean the bias is absent, which the
                 * routine spells as a null tensor rather than as a second flag. Passing the null on
                 * is what keeps the node and the C API one contract instead of two.
                 *
                 * 三个操作数是 `(input, scale, bias)`；两个表示没有 bias，而例程用"空张量"而不是
                 * 第二个布尔量来表达这件事。把这个空值原样传下去，节点与 C API 才是一份契约而不是两份。 */
                infr_tensor third{};
                const infr_tensor* bias_view = nullptr;
                if (node.input_count == 3U) {
                    third = slot_view(graph->slots[node.inputs[2]], graph->data[node.inputs[2]]);
                    bias_view = &third;
                }
                /* No workspace: normalising the trailing axes keeps every block contiguous, so the
                 * routine copies the block into the output and transforms it in place -- its signature
                 * says so by not taking one.
                 *
                 * 不需要工作区：在末尾那些轴上归一化让每块都连续，于是例程把块拷进输出后就地变换
                 * ——它的签名里没有这个参数，说的就是这件事。 */
                structured = infr_layer_norm_f32(&first, &second, bias_view,
                                                 static_cast<const infr_layer_norm_params*>(node.params), &output_view);
            } else if (same_name(node.op, "attention")) {
                infr_tensor third = slot_view(graph->slots[node.inputs[2]], graph->data[node.inputs[2]]);
                structured =
                    infr_attention_f32(&first, &second, &third, static_cast<const infr_attention_params*>(node.params),
                                       &output_view, scratch);
            } else {
                infr_tensor third = slot_view(graph->slots[node.inputs[2]], graph->data[node.inputs[2]]);
                infr_tensor key_cache = slot_view(graph->slots[node.inputs[3]], graph->data[node.inputs[3]]);
                infr_tensor value_cache = slot_view(graph->slots[node.inputs[4]], graph->data[node.inputs[4]]);
                structured = infr_attention_cache_f32(&first, &second, &third, &key_cache, &value_cache,
                                                      static_cast<const infr_attention_cache_params*>(node.params),
                                                      &output_view, scratch);
            }
            if (structured != INFR_OK) {
                return structured;
            }
            continue;
        }
        if (same_name(node.op, "pad")) {
            /* `pad` needs a tensor view and nothing else: no workspace, no scratch, no graph state.
             * That is why it is a two-line branch where `slice` needed a workspace story -- the
             * composed contract is not uniformly expensive, and saying so here keeps the next
             * operator's author from assuming the worst.
             *
             * `pad` 只需要一个张量视图，别的都不要：不要工作区、不要临时区、不要图的状态。这就是它只占
             * 两行、而 `slice` 需要一套工作区说法"的原因——组合契约的代价并不一致，写在这里能让下一个
             * 算子的作者不必先假定最坏情况。 */
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            const infr_status padded =
                infr_pad_f32(&input_view, static_cast<const infr_pad_params*>(node.params), &output_view);
            if (padded != INFR_OK) {
                return padded;
            }
            continue;
        }
        if (same_name(node.op, "split")) {
            /* The two halves are copied run by run along the split axis. The node is a *layout*
             * operator, so the fast path is the one that copies whole inner runs: with an NHWC
             * tensor split on the channel axis the runs are one element, and on any axis the count
             * of runs is the extent before it times the (halved) extent after it. Written that way
             * rather than as one `copy` per half because the two halves are interleaved once the
             * split axis is not the outermost one.
             *
             * 两半沿切分轴按段拷贝。这个节点是**布局**算子，所以快路径就是整段拷贝：在 NHWC 张量上按
             * 通道轴切时段长为一，而在任何轴上，段数都是它前面的长度乘上（减半后的）后面的长度。
             * 之所以这样写而不是“每半一次 copy”，是因为切分轴一旦不是最外层，两半就是交错的。 */
            const auto& split = *static_cast<const infr_split_params*>(node.params);
            const infr_graph_slot& whole = graph->slots[node.inputs[0]];
            const auto* source = static_cast<const unsigned char*>(graph->data[node.inputs[0]]);
            uint32_t before = 1U;
            for (uint32_t axis = 0U; axis < split.axis; ++axis) {
                before *= whole.shape.dims[axis];
            }
            const uint32_t half = whole.shape.dims[split.axis] / 2U;
            uint32_t after = 1U;
            for (uint32_t axis = split.axis + 1U; axis < whole.shape.rank; ++axis) {
                after *= whole.shape.dims[axis];
            }
            const size_t bytes = infr_detail_dtype_size(slot_dtype(graph->slots[node.inputs[0]]));
            for (uint32_t out_index = 0U; out_index < 2U; ++out_index) {
                auto* target = static_cast<unsigned char*>(graph->data[node.outputs[out_index]]);
                for (uint32_t outer = 0U; outer < before; ++outer) {
                    const size_t from = ((static_cast<size_t>(outer) * whole.shape.dims[split.axis]) +
                                         (static_cast<size_t>(out_index) * half)) *
                                        after;
                    const size_t to = (static_cast<size_t>(outer) * half * after);
                    /* Runs are derived from the graph-validated split dims: half, after and bytes
                     * bound both the source and the destination; no untrusted length reaches this copy.
                     * 段长来自图校验过的切分维度：half、after、bytes 同时约束源和目标，没有不可信长度。 */
                    auto* dst = target + (to * bytes);
                    const auto* src = source + (from * bytes);
                    const size_t run_bytes = static_cast<size_t>(half) * after * bytes;
                    std::memcpy(dst, src, run_bytes); /* DevSkim: ignore DS121708 */
                }
            }
            continue;
        }
        if (same_name(node.op, "svdf")) {
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor feature_view = slot_view(graph->slots[node.inputs[1]], graph->data[node.inputs[1]]);
            infr_tensor time_view = slot_view(graph->slots[node.inputs[2]], graph->data[node.inputs[2]]);
            /* The state is read and written through **one** view, which is what makes the in-place
             * contract visible at the call site instead of being a fact about two pointers that
             * happen to be equal.
             *
             * 状态通过**一个**视图读写，这让就地契约在调用点上看得见，而不是"两个恰好相等的指针"这一
             * 事实。 */
            infr_tensor state_view = slot_view(graph->slots[node.inputs[3]], graph->data[node.inputs[3]]);
            const float* bias =
                node.input_count > 4U ? static_cast<const float*>(graph->data[node.inputs[4]]) : nullptr;
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status filtered =
                infr_svdf_f32(&input_view, &feature_view, &time_view, bias, &state_view,
                              static_cast<const infr_svdf_params*>(node.params), &output_view, scratch);
            if (filtered != INFR_OK) {
                return filtered;
            }
            continue;
        }
        if (same_name(node.op, "lstm_fused")) {
            /* The twelve weights become `infr_tensor` views built on this frame: the routine's
             * weights bundle holds **pointers**, and a view is the only way to hand it slots without
             * the graph inventing a second layout. The bundle is zero-initialised so the seven
             * optional fields are NULL by construction -- the routine refuses a non-NULL one.
             *
             * 十二份权重在这里变成此栈帧上的 `infr_tensor` 视图：例程的权重包装的是**指针**，而要在不
             * 让图发明第二套布局的前提下把槽交给它，视图是唯一办法。权重包零初始化，于是七个可选字段
             * 由构造即为 NULL——例程会拒绝非 NULL 的那七个。
             */
            infr_tensor weight_views[12];
            for (uint32_t w = 0U; w < 12U; ++w) {
                const uint32_t slot = node.inputs[3U + w];
                weight_views[w] = slot_view(graph->slots[slot], graph->data[slot]);
            }
            infr_lstm_fused_weights bundle{};
            bundle.input_to_input = &weight_views[0];
            bundle.input_to_forget = &weight_views[1];
            bundle.input_to_cell = &weight_views[2];
            bundle.input_to_output = &weight_views[3];
            bundle.recurrent_to_input = &weight_views[4];
            bundle.recurrent_to_forget = &weight_views[5];
            bundle.recurrent_to_cell = &weight_views[6];
            bundle.recurrent_to_output = &weight_views[7];
            bundle.input_gate_bias = &weight_views[8];
            bundle.forget_gate_bias = &weight_views[9];
            bundle.cell_gate_bias = &weight_views[10];
            bundle.output_gate_bias = &weight_views[11];

            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor hidden_view = slot_view(graph->slots[node.inputs[1]], graph->data[node.inputs[1]]);
            infr_tensor cell_view = slot_view(graph->slots[node.inputs[2]], graph->data[node.inputs[2]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status unrolled =
                infr_lstm_fused_f32(&input_view, &hidden_view, &cell_view, &bundle,
                                    static_cast<const infr_lstm_fused_params*>(node.params), &output_view, scratch);
            if (unrolled != INFR_OK) {
                return unrolled;
            }
            continue;
        }
        if (same_name(node.op, "reshape")) {
            /* Nothing to compute, and that is the operator: init already pointed this slot at its
       * source's buffer and the shape lives in the slot table, so a pass over a view would be a
       * pass that copies it to itself. A `continue` here is what keeps the view free -- one byte
       * moved per forward would make it a copy with extra steps.
       *
       * 没有东西要算，而这正是这个算子：init 已经把这个槽指向它源的缓冲，形状又住在槽表里，
       * 所以对视图走一遍只会是把它拷给自己。这里的 `continue` 正是让视图保持免费的东西——每次
       * forward 搬一个字节，就等于一次绕远路的拷贝。
       */
            continue;
        }
        if (same_name(node.op, "shape")) {
            /* No kernel and no routine: the answer is already in the slot's own
       * shape. Writing it here rather than looking one up keeps "which
       * operators need a body" honest -- this one needs none, and inventing a
       * `shape` kernel would put a shape in a kernel signature, which the
       * kernel contract does not carry -- the same reason every composed
       * operator is a routine the graph calls rather than a body the registry
       * holds.
       *
       * 没有内核、也没有例程：答案就在槽自己的形状里。写在这里而不是去查一个体，是为了让"哪些
       * 算子需要一个体"保持诚实——这一个不需要，而发明一个 `shape`
       * 内核会把形状塞进内核签名，
       * 而内核契约并不携带形状——这也是每个组合算子都是图层自己调的例程、而不是注册表持有的体
       * 的同一个理由。
       */
            const infr_shape x_shape = slot_shape(graph->slots[node.inputs[0]]);
            auto* dims = static_cast<int32_t*>(graph->data[out]);
            for (uint32_t a = 0U; a < x_shape.rank; ++a) {
                dims[a] = static_cast<int32_t>(x_shape.dims[a]);
            }
            continue;
        }
        if (same_name(node.op, "pack")) {
            /* Every run is one `copy` call, and the run count is the **outer** extent
       * while the run length is everything from the inserted axis inwards:
       * stacking inserts the new axis between them, so an operand's contiguous
       * block lands at `(outer * values_count + i)`. No new kernel and no
       * routine -- the body is the registered `copy`, which is what the matrix
       * row claims it uses.
       *
       * 每一段都是一次 `copy`
       * 调用，段数是**外层**长度、段长是从插入轴往里的一切：堆叠把新轴插在
       * 两者之间，于是某个操作数里连续的一块落在 `(外层 * 个数 + i)`
       * 处。没有新内核、也没有例程 ——体就是已注册的
       * `copy`，那也是矩阵行声称用到的东西。 */
            const auto* stack = static_cast<const infr_pack_params*>(node.params);
            const infr_kernel_desc* body = find_body("copy", dtype, INFR_QUANT_NONE);
            if (body == nullptr) {
                return INFR_ERR_NOT_IMPLEMENTED;
            }
            const std::size_t width = infr_detail_dtype_size(dtype);
            const infr_shape part_shape = slot_shape(graph->slots[node.inputs[0]]);
            size_t outer = 1U;
            size_t inner = 1U;
            for (uint32_t a = 0U; a < part_shape.rank; ++a) {
                if (a < stack->axis) {
                    outer *= part_shape.dims[a];
                } else {
                    inner *= part_shape.dims[a];
                }
            }
            auto* destination = static_cast<unsigned char*>(graph->data[out]);
            for (size_t o = 0U; o < outer; ++o) {
                for (uint32_t i = 0U; i < node.input_count; ++i) {
                    const void* start[] = {
                        static_cast<const unsigned char*>(graph->data[node.inputs[i]]) + (o * inner * width), nullptr};
                    void* finish[] = {destination + (((o * node.input_count) + i) * inner * width)};
                    const infr_status copied = body->fn(start, finish, static_cast<uint32_t>(inner), quant);
                    if (copied != INFR_OK) {
                        return copied;
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "mean")) {
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status pooled = infr_mean_hw_f32(&input_view, &output_view, scratch);
            if (pooled != INFR_OK) {
                return pooled;
            }
            continue;
        }
        if (same_name(node.op, "transpose")) {
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status permuted = infr_transpose_f32(
                &input_view, static_cast<const infr_transpose_params*>(node.params), &output_view, scratch);
            if (permuted != INFR_OK) {
                return permuted;
            }
            continue;
        }
        if (same_name(node.op, "slice")) {
            infr_tensor input_view = slot_view(graph->slots[node.inputs[0]], graph->data[node.inputs[0]]);
            infr_tensor output_view = slot_view(out_slot, graph->data[out]);
            /* The routine needs a workspace object even when it will not touch it (it refuses a null
             * argument up front, which is the right contract). A graph built for training puts its
             * slots on the activation leg and leaves no workspace, so a zero-capacity region stands
             * in: the contiguous case then succeeds, and a genuinely strided innermost axis reports
             * BUFFER_TOO_SMALL -- which is true, rather than being misreported as a bad argument.
             *
             * 该函数即使不会用到工作区也要求一个对象（它开头就拒绝空参数，那是对的契约）。为训练建的
             * 图把槽放在激活腿上、没有工作区，于是用一个零容量区域顶替：末轴连续的切片照常成功，而真的
             * 带步长时如实报 BUFFER_TOO_SMALL，而不是被误报成参数错误。 */
            infr_workspace empty_workspace{};
            infr_workspace* scratch = graph->workspace;
            if (scratch == nullptr) {
                (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
                scratch = &empty_workspace;
            }
            const infr_status sliced =
                infr_slice_f32(&input_view, static_cast<const infr_slice_params*>(node.params), &output_view, scratch);
            if (sliced != INFR_OK) {
                return sliced;
            }
            continue;
        }

        if (dtype == INFR_DTYPE_I8 &&
            (same_name(node.op, "add") || same_name(node.op, "sub") || same_name(node.op, "mul"))) {
            /* The registry cell for these three takes one shared record; a model quantised by
             * another converter has one step per operand and one for the output. The three-record
             * tail already exists (`infr_add/sub/mul_i8_requant`), so resolve it here instead of
             * silently reusing the output step for both inputs. Per-channel is refused rather than
             * guessed at: that is a different loop, not a scale the body was given.
             *
             * 这三个算子的注册表格只收一份共用记录；别人的转换器量化出来的模型每个操作数各有一步、
             * 输出还有一步。三记录尾部早已存在（`infr_add/sub/mul_i8_requant`），所以在这里解析，
             * 而不是悄悄拿输出步长当两个输入的步长。逐通道按名拒绝而不是猜：那是另一种循环，不是
             * 本体拿到的一个 scale。 */
            if (node.input_count != 2U) {
                return INFR_ERR_UNSUPPORTED;
            }
            const infr_quant* qa = &graph->slots[node.inputs[0]].quant;
            const infr_quant* qb = &graph->slots[node.inputs[1]].quant;
            const infr_quant* qy = &out_slot.quant;
            const auto* a = static_cast<const int8_t*>(graph->data[node.inputs[0]]);
            const auto* b = static_cast<const int8_t*>(graph->data[node.inputs[1]]);
            auto* y = static_cast<int8_t*>(graph->data[out]);
            const uint32_t count = out_slot.elem_count;
            infr_status status;
            if (qa->kind != INFR_QUANT_PER_TENSOR || qb->kind != INFR_QUANT_PER_TENSOR ||
                qy->kind != INFR_QUANT_PER_TENSOR) {
                return INFR_ERR_UNSUPPORTED;
            }
            if (same_name(node.op, "mul")) {
                status = infr_mul_i8_requant(a, b, y, count, qa, qb, qy);
            } else if (same_name(node.op, "sub")) {
                status = infr_sub_i8_requant(a, b, y, count, qa, qb, qy);
            } else {
                status = infr_add_i8_requant(a, b, y, count, qa, qb, qy);
            }
            if (status != INFR_OK) {
                return status;
            }
            continue;
        }

        if (dtype == INFR_DTYPE_I8 && same_name(node.op, "scale")) {
            /* A scalar multiply has its scalar in a one-element slot, so the generic elementwise
             * path would read `element_count` factors past that byte. Resolve the three per-tensor
             * records here and read the factor once, exactly as `infr_mul_i8_requant` does for
             * two vectors.
             *
             * 标量乘法的标量住在一个单元素槽里，通用逐元素路径会越过那个字节读 `element_count`
             * 个因子。在这里解析三份逐张量记录并在循环前只读一次因子，与 `infr_mul_i8_requant`
             * 对两个向量的做法完全相同。 */
            if (node.input_count != 2U || graph->slots[node.inputs[1]].elem_count != 1U ||
                slot_dtype(graph->slots[node.inputs[0]]) != INFR_DTYPE_I8 ||
                slot_dtype(graph->slots[node.inputs[1]]) != INFR_DTYPE_I8) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            const int8_t factor = *static_cast<const int8_t*>(graph->data[node.inputs[1]]);
            const infr_status status = infr_scale_i8_requant(static_cast<const int8_t*>(graph->data[node.inputs[0]]),
                                                             factor, static_cast<int8_t*>(graph->data[out]),
                                                             out_slot.elem_count, &graph->slots[node.inputs[0]].quant,
                                                             &graph->slots[node.inputs[1]].quant, &out_slot.quant);
            if (status != INFR_OK) {
                return status;
            }
            continue;
        }

        if (!same_name(node.op, "fc")) {
            /* A per-channel record on a boundary node is resolved into one per-tensor call per
             * slice, so the body is looked up as per-tensor -- the same reason `conv2d` asks the
             * registry for the per-tensor kernel while it walks a per-channel filter. Looking it up
             * by the declared kind would answer UNSUPPORTED for a combination that is not missing
             * but *not instantiated*, which reads like a missing body instead of a layer rule.
             *
             * 边界节点上的逐通道记录会被解析成每片一次逐张量调用，所以体是按逐张量查的——与
             * `conv2d` 走逐通道滤波器时向注册表要逐张量内核同一个理由。按声明的种类去查，会对一个
             * 并非缺失、只是**没有实例化**的组合回答 UNSUPPORTED，读起来像缺体而不是图层规则。 */
            const infr_quant_kind body_kind =
                (mixed && quant_kind == INFR_QUANT_PER_CHANNEL) ? INFR_QUANT_PER_TENSOR : quant_kind;
            const infr_kernel_desc* body = find_body(node.op, dtype, body_kind);
            if (body == nullptr) {
                return INFR_ERR_UNSUPPORTED;
            }
            const void* inputs[2] = {graph->data[node.inputs[0]],
                                     node.input_count == 2U ? graph->data[node.inputs[1]] : nullptr};
            void* outputs[1] = {graph->data[out]};
            /* A reduction's count is the number of *terms*, so `sum` wants the
       * input's extent while every elementwise body wants the output's. Passing
       * the output's for `sum` sums a single element and leaves the rest of the
       * loss out -- a graph that still runs, still trains, and is silently
       * optimising one element of the vector.
       *
       * 归约的计数是**项数**：`sum` 要输入的宽度，逐元素体要输出的宽度。给
       * `sum` 传输出宽度
       * 只会加一项，损失里其余元素全部缺席——图照样能跑、能训，只是悄悄只优化了一个元素。
       */
            const uint32_t count = same_name(node.op, "sum") || same_name(node.op, "max")
                                       ? graph->slots[node.inputs[0]].elem_count
                                       : graph->slots[out].elem_count;
            /* A per-channel record on a **boundary** node means one slice per outermost-axis
             * entry, and the graph layer is what resolves each slice's parameters -- the same rule
             * `conv2d` states for a per-channel filter, and the reason no kernel signature carries
             * an axis. It is confined to the boundary operators on purpose: for every other op the
             * record is the *output* slot's and describes the result, so looping over it here would
             * silently redefine what an existing graph means.
             *
             * 边界节点上的逐通道记录表示**最外层轴**每个条目一片，而把每片的参数解析出来的是图层
             * ——与 `conv2d` 对逐通道滤波器写下的同一条规则，也正是内核签名里不带轴的原因。它被
             * 刻意限制在边界算子上：其它算子的记录来自**输出**槽、描述的是结果，在这里循环等于
             * 悄悄重新定义既有图的含义。
             */
            if (mixed && quant != nullptr && quant->kind == INFR_QUANT_PER_CHANNEL) {
                const uint32_t channels = quant->channel_count;
                const infr_dtype in_dtype = slot_dtype(graph->slots[node.inputs[0]]);
                const infr_dtype out_dtype = slot_dtype(out_slot);
                const auto width_of = [](infr_dtype kind) -> std::size_t { return infr_detail_dtype_size(kind); };
                if (channels == 0U || quant->channel_scales == nullptr || (count % channels) != 0U) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
                const uint32_t slice = count / channels;
                const auto* source = static_cast<const unsigned char*>(inputs[0]);
                auto* destination = static_cast<unsigned char*>(outputs[0]);
                for (uint32_t channel = 0U; channel < channels; ++channel) {
                    infr_quant one = *quant;
                    one.kind = INFR_QUANT_PER_TENSOR;
                    one.scale = quant->channel_scales[channel];
                    if (quant->channel_zero_points != nullptr) {
                        one.zero_point = quant->channel_zero_points[channel];
                    }
                    one.channel_scales = nullptr;
                    one.channel_zero_points = nullptr;
                    one.channel_count = 1U;
                    const void* slice_in[2] = {
                        source + (static_cast<std::size_t>(channel) * slice * width_of(in_dtype)), nullptr};
                    void* slice_out[1] = {destination +
                                          (static_cast<std::size_t>(channel) * slice * width_of(out_dtype))};
                    const infr_status status = body->fn(slice_in, slice_out, slice, &one);
                    if (status != INFR_OK) {
                        return status;
                    }
                }
                continue;
            }
            const infr_status status = body->fn(inputs, outputs, count, quant);
            if (status != INFR_OK) {
                return status;
            }
            continue;
        }

        /* `fc` is one dot product per call -- that is the kernel's contract -- so
     * the graph is the layer that loops over the rows it knows about.
     *
     * `fc` 每次调用只做一个点积——那是内核的契约——所以按已知的行循环的就是图层。
     */
        const infr_kernel_desc* body = find_body("fc", dtype, quant_kind);
        if (body == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_graph_slot& xs = graph->slots[node.inputs[0]];
        const infr_graph_slot& ys = out_slot;
        if (dtype == INFR_DTYPE_I8) {
            /* The int8 spelling of the same loop: bytes in, bytes out, and the requantisation record
             * from the output slot. `xs.cols` is still the count of **terms**, which is what the
             * kernel's contract asks for.
             *
             * 同一个循环的 int8 写法：字节进、字节出，再量化记录取自输出槽。`xs.cols` 仍然是**项数**，
             * 那正是内核契约要的东西。 */
            const auto* xi = static_cast<const std::int8_t*>(graph->data[node.inputs[0]]);
            const auto* wi = static_cast<const std::int8_t*>(graph->data[node.inputs[1]]);
            auto* yi = static_cast<std::int8_t*>(graph->data[out]);
            const infr_graph_slot& weight_slot = graph->slots[node.inputs[1]];
            /* The blob carries the two operand scales and the output scale, not the resolved
             * requantisation pair. Resolve it here from all three records -- the same arithmetic
             * `infr_matmul_f32` and conv2d use -- otherwise the scalar fc_i8 body rejects every
             * blob-built int8 fully-connected node because its `requant_multiplier` is still 0.
             *
             * blob 只带两个操作数 scale 与输出 scale，不带已解析的再量化对。这里由三份记录解析
             * ——与 `infr_matmul_f32`、conv2d 同一算术——否则由 blob 搭出的 int8 fc 节点会因
             * `requant_multiplier` 为 0 被标量体全部拒绝。 */
            if (xs.quant.kind != INFR_QUANT_PER_TENSOR || weight_slot.quant.kind != INFR_QUANT_PER_TENSOR ||
                out_slot.quant.kind != INFR_QUANT_PER_TENSOR || !(xs.quant.scale > 0.0F) ||
                !(weight_slot.quant.scale > 0.0F) || !(out_slot.quant.scale > 0.0F)) {
                return INFR_ERR_UNSUPPORTED;
            }
            infr_quant resolved{};
            resolved.kind = INFR_QUANT_PER_TENSOR;
            resolved.zero_point = out_slot.quant.zero_point;
            infr_quant_set_requant(
                &resolved, (static_cast<double>(xs.quant.scale) * static_cast<double>(weight_slot.quant.scale)) /
                               static_cast<double>(out_slot.quant.scale));
            if (!(resolved.requant_multiplier > 0.0F)) {
                return INFR_ERR_UNSUPPORTED;
            }
            const int32_t* bias =
                node.input_count == 3U ? static_cast<const int32_t*>(graph->data[node.inputs[2]]) : nullptr;
            /* The vendor capability computes the whole row in one call, which is the only reason it is
             * worth reaching for: this loop is `rows * cols` dot products and the call overhead is most
             * of what a small fully-connected spends (the same finding that put "call per pixel" ahead
             * of "call per element" in conv2d). A refusal -- no backend, a zero multiplier, a scratch
             * that does not fit -- falls through to the loop below, so the numbers stay correct in every
             * configuration.
             *
             * 厂商能力一次算完整行，这也是它值得用的唯一理由：下面是 `rows * cols` 次点积，而小全连接
             * 的开销大头就是调用本身（与 conv2d 里"逐像素调用"胜过"逐元素调用"是同一个发现）。拒绝时
             * ——没后端、乘子为 0、缓冲不够——落到下面的循环，所以每种配置下数字都对。 */
            bool vendor_ran = resolved.requant_multiplier_q31 != 0;
            if (vendor_ran) {
                const uint32_t need = infr_backend_fc_i8_scratch_bytes(xs.cols, ys.cols);
                const size_t vendor_mark = infr_workspace_mark(graph->workspace);
                void* scratch = nullptr;
                if (need != 0U) {
                    vendor_ran =
                        infr_workspace_alloc(graph->workspace, need, alignof(std::int32_t), &scratch) == INFR_OK;
                }
                for (uint32_t r = 0U; vendor_ran && r < ys.rows; ++r) {
                    infr_backend_fc_i8_args args{};
                    args.input = xi + (r * xs.cols);
                    args.filter = wi;
                    args.bias = bias;
                    args.output = yi + (r * ys.cols);
                    args.terms = xs.cols;
                    args.out_c = ys.cols;
                    args.multiplier_q31 = resolved.requant_multiplier_q31;
                    args.shift = resolved.requant_shift;
                    args.output_zero_point = resolved.zero_point;
                    args.scratch = scratch;
                    args.scratch_bytes = need;
                    vendor_ran = infr_backend_fc_i8(&args) == INFR_OK;
                }
                if (vendor_ran) {
                    /* Same borrow-and-return rule as the failure path two lines down: the scratch is
                     * dead once the call returned, and a `continue` that skipped the release leaked one
                     * row's window per node (found by the same int8 chain run as the convolution leak,
                     * 2026-12-04).
                     *
                     * 与下面两行失败路径同一条“借了必还”规则：调用一返回 scratch 就死了，而跳过释放
                     * 的 `continue` 每节点漏掉一行的窗口（与卷积那处泄漏由同一次 int8 链运行发现，
                     * 2026-12-04）。 */
                    (void)infr_workspace_release(graph->workspace, vendor_mark);
                    continue;
                }
                (void)infr_workspace_release(graph->workspace, vendor_mark);
            }
            if (bias != nullptr) {
                /* A bias must be added to the int32 accumulator before the one rounding step.
                 * Compose the two cells that expose that accumulator (`dot` -> `requant`) so the
                 * int8 fully-connected path carries the same bias semantics as int8 conv2d.
                 *
                 * 偏置必须在唯一一次舍入前加到 int32 累加器上。组合两个暴露累加器的格
                 * （`dot` -> `requant`），使 int8 全连接与 int8 conv2d 的偏置语义一致。 */
                const infr_kernel_desc* dot_body = find_body("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR);
                const infr_kernel_desc* requant_body = find_body("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR);
                if (dot_body == nullptr || requant_body == nullptr) {
                    return INFR_ERR_UNSUPPORTED;
                }
                for (uint32_t r = 0U; r < ys.rows; ++r) {
                    for (uint32_t c = 0U; c < ys.cols; ++c) {
                        int32_t accumulator = 0;
                        const void* dot_inputs[2] = {xi + (r * xs.cols), wi + (c * xs.cols)};
                        void* dot_outputs[1] = {&accumulator};
                        infr_status status = dot_body->fn(dot_inputs, dot_outputs, xs.cols, nullptr);
                        if (status != INFR_OK) {
                            return status;
                        }
                        const int32_t column_bias = bias[c];
                        const void* requant_inputs[2] = {&accumulator, &column_bias};
                        void* requant_outputs[1] = {yi + (r * ys.cols + c)};
                        status = requant_body->fn(requant_inputs, requant_outputs, 1U, &resolved);
                        if (status != INFR_OK) {
                            return status;
                        }
                    }
                }
                continue;
            }
            for (uint32_t r = 0U; r < ys.rows; ++r) {
                for (uint32_t c = 0U; c < ys.cols; ++c) {
                    const void* inputs[2] = {xi + (r * xs.cols), wi + (c * xs.cols)};
                    void* outputs[1] = {yi + (r * ys.cols + c)};
                    const infr_status status = body->fn(inputs, outputs, xs.cols, &resolved);
                    if (status != INFR_OK) {
                        return status;
                    }
                }
            }
            continue;
        }
        if (dtype == INFR_DTYPE_F16) {
            if (node.input_count == 3U) {
                /* The f16 dot body has no bias operand and rounding the dot before adding a
                 * bias would add a second RNE step. Refuse until a fused f32-accumulating
                 * path exists rather than return a value that disagrees with the reference.
                 *
                 * f16 点积体没有偏置操作数；先把点积舍成 f16 再加偏置会多一次 RNE。
                 * 在存在融合的 f32 累加路径之前按名拒绝，而不是返回一个与参考不符的值。 */
                return INFR_ERR_UNSUPPORTED;
            }
            const auto* xh = static_cast<const uint16_t*>(graph->data[node.inputs[0]]);
            const auto* wh = static_cast<const uint16_t*>(graph->data[node.inputs[1]]);
            auto* yh = static_cast<uint16_t*>(graph->data[out]);
            for (uint32_t r = 0U; r < ys.rows; ++r) {
                for (uint32_t c = 0U; c < ys.cols; ++c) {
                    const void* inputs[2] = {xh + (r * xs.cols), wh + (c * xs.cols)};
                    void* outputs[1] = {yh + (r * ys.cols + c)};
                    const infr_status status = body->fn(inputs, outputs, xs.cols, nullptr);
                    if (status != INFR_OK) {
                        return status;
                    }
                }
            }
            continue;
        }
        const float* x = as_cfloats(graph->data[node.inputs[0]]);
        const float* w = as_cfloats(graph->data[node.inputs[1]]);
        const float* bias = node.input_count == 3U ? as_cfloats(graph->data[node.inputs[2]]) : nullptr;
        float* y = as_floats(graph->data[out]);
        for (uint32_t r = 0U; r < ys.rows; ++r) {
            for (uint32_t c = 0U; c < ys.cols; ++c) {
                const void* inputs[2] = {x + (r * xs.cols), w + (c * xs.cols)};
                void* outputs[1] = {y + (r * ys.cols + c)};
                const infr_status status = body->fn(inputs, outputs, xs.cols, nullptr);
                if (status != INFR_OK) {
                    return status;
                }
                /* The bias is the graph's job because the kernel's contract is one dot product:
                 * pushing it inside would either change that contract or make the int8 arm look
                 * supported when it is not.
                 *
                 * 偏置是图层的活，因为内核的契约就是一次点积：塞进去要么改契约，要么让 int8 那条
                 * 看起来被支持而其实不是。 */
                if (bias != nullptr) {
                    y[(r * ys.cols) + c] += bias[c];
                }
            }
        }
    }
    return INFR_OK;
}

infr_status infr_graph_advance(infr_graph* graph, uint32_t n_tokens) {
    if (graph == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* One pass per repetition, and the loop is the whole function: the driver adds a stop rule, not
     * an execution model. A zero count leaves the graph untouched -- not even an empty pass, because
     * "run nothing" should not cost a walk over the node list.
     *
     * 每次重复一遍，而循环就是整个函数：这个驱动加的是停止规则，不是第二种执行模型。计数为零时
     * 完全不碰图——连一次空跑都不做，因为"什么都不跑"不该花一次节点表遍历的代价。 */
    for (uint32_t token = 0U; token < n_tokens; ++token) {
        const infr_status status = infr_graph_forward(graph);
        if (status != INFR_OK) {
            /* The first failure is the answer: a caller told `INFR_OK` after a partial run would
             * read slots that half a graph produced.
             *
             * 第一次失败就是答案：部分跑过之后还告诉调用方 `INFR_OK`，它会去读半张图产出的槽。 */
            return status;
        }
    }
    return INFR_OK;
}
