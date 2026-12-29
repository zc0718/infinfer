// Conan::ImportStart
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>
// Conan::ImportEnd

#include "conv2d_internal.hpp"
#include "graph_internal.hpp"
#include "shape_internal.hpp"
#include "slice_internal.hpp"
#include "transpose_internal.hpp"

#include <cmath>
#include <cstring>

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The training half of the graph object: the reverse pass over the
 * node list and one SGD step. It is a translation unit of its own so that a
 * consumer which only infers never links it -- and therefore never links a
 * reverse body.
 * @brief [zh] 图对象的训练那一半：沿节点表反向的一趟，以及一步
 * SGD。它单独占一个编译单元，
 *            为的是只做推理的消费者根本不链接它——也就根本不会链进任何反向体。
 * @since 0.1.0
 *
 * @note [en] `infr_graph_backward` is the first thing in this library that
 * needs the reverse rows, so it asks for them: `infr_kernel_init` registers the
 * forward rows only, which is what makes the trimming claim true rather than
 * nominal. The registration is idempotent and the registry is a static table,
 * so doing it on every call costs one branch.
 * @note [zh] `infr_graph_backward`
 * 是本库第一个需要反向行的东西，所以由它来要：`infr_kernel_init`
 *            只登记前向行——这正是让裁剪主张成立而非名义上的原因。登记是幂等的，注册表是静态表，
 *            因此每次调用只多一个分支。
 */

namespace {

using infr_detail::as_cfloats;
using infr_detail::as_floats;
using infr_detail::find_op;
using infr_detail::find_registered_handler;
using infr_detail::graph_mode_mask;
using infr_detail::op_row;
using infr_detail::same_name;
using infr_detail::slot_dtype;
using infr_detail::slot_shape;

/**
 * @brief [en] The gradient buffer a write may target, or null when the slot is
 * frozen.
 * @brief [zh] 一次写入可以落在哪块梯度缓冲上；槽被冻结时返回空。
 * @param graph [en] The graph whose mask decides; must not be null.
 * @param graph [zh] 由它的掩码来决定的图；不得为空。
 * @param slot [en] Slot id the write would land on.
 * @param slot [zh] 写入会落到的槽 id。
 * @return [en] The slot's gradient buffer, or null when `trainable[slot]` is
 * zero.
 * @return [zh] 该槽的梯度缓冲；`trainable[slot]` 为零时为空。
 * @note [en] Every gradient *partial* in the reverse pass lands through this.
 * One door rather than a guard per site: "no partial was formed for this slot"
 * is only checkable if no site can accumulate behind the checker's back. The
 * zeroing pass at the top of `infr_graph_backward` deliberately does **not** go
 * through this door -- it writes zeros everywhere, so a frozen slot reads back
 * 0 instead of the previous step's value.
 * @note [zh]
 * 反向里每一处梯度**偏导**都落在这道门上，包括通往永远不会被冻结的槽的那些。
 *            **一道门**而不是逐处加守卫："这个槽没有形成偏导"只有在没有任何一处能绕过检查去累加
 *            时才可被检查。`infr_graph_backward`
 * 开头的零清那一趟**故意**不走这道门——它到处写零， 于是冻结槽读回来是
 * 0，而不是上一步留下的值。
 * @since 0.1.0
 */
float* writable(const infr_graph* graph, uint32_t slot) {
    /* Only a **parameter** can be frozen. The mask answers "may this run learn
   * this?", and an activation is never learned -- it is how the gradient
   * travels. Reading the mask for activations too made a fully frozen graph
   * stop propagating anything, which is the one thing freezing a backbone must
   * not do: the layers above it keep learning *through* it.
   *
   * 只有**参数**能被冻结。掩码回答的是"这一次允许学它吗"，而激活从来不是被学的东西——它是
   * 梯度经过的路。对激活也读掩码，会让"全部冻结"的图连传播都停下，而那正是冻结主干唯一不能
   * 做的事：它上面的层仍要通过它学习。 */
    if (graph->slots[slot].is_parameter != 0U && graph->trainable[slot] == 0U) {
        return nullptr;
    }
    return as_floats(graph->grad[slot]);
}

/**
 * @brief [en] Register the reverse rows once, on the first reverse pass.
 * @brief [zh] 在第一次反向趟时把反向行登记一次。
 * @return [en] The first registration error, or `INFR_OK`.
 * @return [zh] 首次登记的错误，或 `INFR_OK`。
 * @since 0.1.0
 */
infr_status register_reverses_once(void) {
    static infr_status cached = INFR_ERR_NOT_IMPLEMENTED;
    if (cached == INFR_ERR_NOT_IMPLEMENTED) {
        cached = infr_kernel_register_grad();
    }
    return cached;
}

} // namespace

/**
 * @brief [en] Propagate `grad[last]` backwards through the nodes and leave it
 * in `grad[first]`.
 * @brief [zh] 把 `grad[last]` 沿节点表反向传播，最终留在 `grad[first]` 上。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_backward(infr_graph* graph) {
    if (graph == nullptr || graph->slots == nullptr || graph->nodes == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (graph->mode == INFR_GRAPH_EVAL) {
        /* No gradient buffers were allocated, so there is nothing to write into.
     * Returning `INFR_ERR_UNSUPPORTED` says "this graph was not built for it",
     * which is more useful than a null-pointer surprise two calls later.
     *
     * 没有分配梯度缓冲，也就没有东西可写。返回 `INFR_ERR_UNSUPPORTED`
     * 说的是"这张图不是为它 建的"，比两次调用之后才空指针更有用。 */
        return INFR_ERR_UNSUPPORTED;
    }
    if (graph->scratch == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_status registered = register_reverses_once();
    if (registered != INFR_OK) {
        return registered;
    }
    /* Zero first, then accumulate. A slot read by two nodes, or twice by one
   * node, receives the sum of its partials -- and "the sum" is the entire
   * difference between a graph and a list of independent operator tests.
   * Zeroing here (rather than asking the caller) keeps the pass idempotent: two
   * calls in a row give the same gradient.
   *
   * 先清零再累加。被两个节点读、或被同一个节点读两次的槽，收到的是偏导之和——而"和"正是"一张图"
   * 与"一串互不相干的算子测试"的全部差别。在这里清零（而不是要求调用方）让这一趟幂等：连着跑两次
   * 得到同一个梯度。 */
    const uint32_t seed_slot = graph->nodes[graph->node_count - 1U].outputs[0];
    for (uint32_t s = 0U; s < graph->slot_count; ++s) {
        if (s == seed_slot) {
            /* The seed is the one gradient the caller writes, and it is where the
       * pass starts: zeroing it would erase the whole reason for the call.
       *
       * 种子是调用方唯一写入的那块梯度，也是这一趟的起点：把它清零等于把这次调用的理由擦掉。
       */
            continue;
        }
        /* Zero the slot's own allocation, not an assumed float array: width-4 index slots
         * are legal in a GRAD graph, and a future dtype must not turn this clear into an
         * overrun again.
         *
         * 清零按槽自己的分配宽度来，而不是假定成 float 数组：width-4 下标槽在 GRAD 图里合法，
         * 未来新增 dtype 也不能让这次清零再次越界。 */
        std::memset(graph->grad[s], 0,
                    static_cast<std::size_t>(graph->slots[s].elem_count) *
                        static_cast<std::size_t>(infr_detail_dtype_size(slot_dtype(graph->slots[s]))));
    }
    float* scratch = as_floats(graph->scratch);

    for (uint32_t remaining = graph->node_count; remaining > 0U; --remaining) {
        const infr_graph_node& node = graph->nodes[remaining - 1U];
        const infr_op_handler* custom = nullptr;
        if (infr_detail::g_registered_handler_count != 0U) {
            custom = find_registered_handler(node.op);
        }
        if (custom != nullptr) {
            if (custom->backward == nullptr || (custom->modes & graph_mode_mask(graph->mode)) == 0U) {
                return INFR_ERR_UNSUPPORTED;
            }
            const uint32_t scratch_bytes = static_cast<uint32_t>(graph->scratch_count * sizeof(float));
            const char* custom_why = nullptr;
            const infr_status custom_status =
                custom->backward(graph, &node, graph->scratch, scratch_bytes, &custom_why);
            if (custom_status != INFR_OK) {
                return custom_status;
            }
            continue;
        }
        const op_row* row = find_op(node.op);
        if (row == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (row->composed && !row->reverse_in_unit) {
            /* Which composed rows this unit can reverse is a **table cell** (`reverse_in_unit`),
             * not a list of names here. The list was two names long when the cell was added and it
             * grows with every composed row that gains a reverse; a growing name list inside a
             * reverse pass is exactly what `op_row` exists to prevent.
             *
             * What refuses is the rest, and the reason is worth keeping exact: their reverses are
             * **scatters or contractions over geometry the node does not carry** (spread `dy` over
             * the patches a `conv2d` summed, replay a recurrence). Refusing here, with a reason,
             * beats falling through to a null body lookup: that would report a missing kernel
             * registration for an operator that never had one.
             *
             * 这一单元能反向哪些组合行是一**格表**（`reverse_in_unit`），不是这里的名字名单。加这一格
             * 时名单只有两个名字，而它随着每个接上反向的组合行一起变长；反向趟里一份会变长的名字名单，
             * 正是 `op_row` 存在的目的所要防止的东西。
             *
             * 仍被拒绝的是其余那些，理由要说准：它们的反向是**对节点并不携带的几何做 scatter 或收缩**
             * （把 `dy` 摊回 `conv2d` 求和过的那些 patch、重放一段递推）。在这里带理由地拒绝，好过落到
             * 空体查询上：那会把一个从来没有内核的算子报成"漏了注册"。 */
            return INFR_ERR_UNSUPPORTED;
        }
        const uint32_t out = node.outputs[0];
        const infr_graph_slot& ys = graph->slots[out];
        const float* dy = as_cfloats(graph->grad[out]);
        if (same_name(node.op, "embedding")) {
            /* The reverse of a gather is a **scatter that accumulates**: every token adds its row of
             * `dy` into the row of the table it read, and a token listed twice adds it twice. That
             * accumulation is the whole point -- overwriting instead would make a repeated token
             * learn only from its last occurrence.
             *
             * The index slot gets nothing. It is int32, its "gradient" has no meaning, and the zeroing
             * pass leaves it at zero, which is the honest value rather than a number derived from a
             * `dy` it never influenced.
             *
             * 汇聚的反向是一次**累加的 scatter**：每个 token 把它那一行 `dy` 加进它读过的表行，列了
             * 两次的 token 就加两次。这个累加就是全部要点——改成覆盖会让重复出现的 token 只从最后
             * 一次出现学。
             *
             * 下标槽什么也拿不到。它是 int32，"它的梯度"没有意义，而清零那一趟把它留在零——那是
             * 诚实值，而不是从一份它从未影响过的 `dy` 推出来的数。 */
            if (node.params == nullptr || node.input_count != 2U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            const auto* gather = static_cast<const infr_embedding_params*>(node.params);
            float* dtable = writable(graph, node.inputs[0]);
            if (dtable != nullptr) {
                if (gather->tokens == 0U || (ys.elem_count % gather->tokens) != 0U) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
                const uint32_t dim = ys.elem_count / gather->tokens;
                if (dim == 0U) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
                const auto* tokens = static_cast<const int32_t*>(graph->data[node.inputs[1]]);
                const std::size_t rows = graph->slots[node.inputs[0]].elem_count / dim;
                for (uint32_t token = 0U; token < gather->tokens; ++token) {
                    const int32_t index = tokens[token];
                    /* The init-time check already refused a slot of the wrong type, and the routine
                     * refused an out-of-range index -- but a reverse must not depend on the forward
                     * having run with the same indices, so the bound is re-checked instead of
                     * assumed.
                     *
                     * 初始化时的校验已经拒掉了类型不对的槽，例程也拒过越界下标——但反向不能依赖
                     * "前向用的是同一批下标"，所以这里重查上界，而不是假定它成立。 */
                    if (index < 0 || static_cast<std::size_t>(index) >= rows) {
                        return INFR_ERR_INVALID_ARGUMENT;
                    }
                    float* target = dtable + (static_cast<std::size_t>(index) * dim);
                    const float* source = dy + (static_cast<std::size_t>(token) * dim);
                    for (uint32_t k = 0U; k < dim; ++k) {
                        target[k] += source[k];
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "rope")) {
            /* The forward is a rotation of each element pair by the angle of that position, so the
             * reverse is that rotation's **transpose** -- and the transpose is not "the same
             * rotation with `-sin`": the two halves read different columns of the tables, which is
             * the detail a guessed inverse gets wrong.
             *
             *   y_lo[i] = x_lo[i]*cos[i]      - x_hi[i]*sin[i]
             *   y_hi[i] = x_lo[i]*sin[half+i] + x_hi[i]*cos[half+i]
             *
             * so
             *
             *   dx_lo[i] += cos[i]      * dy_lo[i] + sin[half+i] * dy_hi[i]
             *   dx_hi[i] += -sin[i]     * dy_lo[i] + cos[half+i] * dy_hi[i]
             *
             * The tables themselves get no gradient: they are constants by contract, and the row of
             * the matrix that names this operator says so.
             *
             * 前向是每一对元素按该位置的角旋转，所以反向是那次旋转的**转置**——而转置并不是"把同一个
             * 旋转换成 `-sin`"：两个半区读的是表里不同的列，这正是猜出来的逆会搞错的细节。
             *
             * 表本身没有梯度：按契约它们是常量，矩阵里给这个算子的那一行写明了这一点。 */
            if (node.params == nullptr || node.input_count != 3U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            const auto* spin = static_cast<const infr_rope_params*>(node.params);
            float* dinput = writable(graph, node.inputs[0]);
            if (dinput != nullptr) {
                const infr_shape x_shape = graph->slots[node.inputs[0]].shape;
                const uint32_t dim = x_shape.rank == 3U ? x_shape.dims[2] : 0U;
                const uint32_t heads = x_shape.rank == 3U ? x_shape.dims[1] : 0U;
                if (dim == 0U || (dim % 2U) != 0U || heads == 0U || spin->positions != x_shape.dims[0]) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
                const uint32_t half = dim / 2U;
                const auto* cosine = static_cast<const float*>(graph->data[node.inputs[1]]);
                const auto* sine = static_cast<const float*>(graph->data[node.inputs[2]]);
                for (uint32_t position = 0U; position < spin->positions; ++position) {
                    const float* cos_row = cosine + (static_cast<std::size_t>(spin->start + position) * dim);
                    const float* sin_row = sine + (static_cast<std::size_t>(spin->start + position) * dim);
                    for (uint32_t head = 0U; head < heads; ++head) {
                        const std::size_t base = ((static_cast<std::size_t>(position) * heads) + head) * dim;
                        for (uint32_t i = 0U; i < half; ++i) {
                            const float lower = dy[base + i];
                            const float upper = dy[base + half + i];
                            dinput[base + i] += (cos_row[i] * lower) + (sin_row[half + i] * upper);
                            dinput[base + half + i] += (cos_row[half + i] * upper) - (sin_row[i] * lower);
                        }
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "slice")) {
            /* The reverse of a cut is a **scatter back into the window it came from**, and the window
         * is not re-derived here: `resolve_slice_plan` hands back the same `base` and
         * `in_delta` the forward reads through, so the two cannot disagree about how a negative
         * start or an `INT64_MAX` end clamps. Everything outside the window keeps the zero the
         * pass started with, which is the correct partial -- a cut does not depend on what it
         * cut away.
         *
         * 切片的反向是一次**scatter 回它切出的那个窗口**，而窗口不在这里重推：`resolve_slice_plan`
         * 交回的就是前向读的那份 `base` 与 `in_delta`，于是两者不可能在"负起点或 `INT64_MAX`
         * 终点怎么夹"上产生分歧。窗口之外保持本趟开始时清零的零，那正是正确的偏导——一次切
         * 与它切掉的东西无关。
         */
            if (node.params == nullptr || node.input_count != 1U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            infr_detail::slice_plan plan{};
            if (infr_detail::resolve_slice_plan(slot_shape(graph->slots[node.inputs[0]]),
                                                static_cast<const infr_slice_params*>(node.params), &plan) != INFR_OK) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (plan.total != static_cast<size_t>(ys.elem_count)) {
                /* The graph checked this at init by comparing shapes; re-checking costs one
             * comparison and means the reverse never walks `dy` past its buffer if that check
             * ever stops being enough.
             *
             * 图层在初始化时用比较形状的方式查过这一点；再查一次只花一次比较，却意味着万一那条
             * 检查不再足够时，反向永远不会走过 `dy` 的缓冲末尾。 */
                return INFR_ERR_INVALID_ARGUMENT;
            }
            float* gx = writable(graph, node.inputs[0]);
            if (gx != nullptr) {
                uint32_t idx[INFR_TENSOR_MAX_RANK] = {0U, 0U, 0U, 0U};
                ptrdiff_t at = plan.base;
                for (size_t p = 0U; p < plan.total; ++p) {
                    gx[at] += dy[p];
                    /* `plan.rank`, not `plan.rank - 1U`: the forward copies a whole run of the innermost axis
                     * per call and therefore advances only the outer ones, while this loop emits one element per
                     * call. Reusing the helper means reusing **its** contract, not the forward's call site.
                     *
                     * 传 `plan.rank` 而不是 `plan.rank - 1U`：前向每次调用搬末轴的一整段，所以只推进外层轴，
                     * 而这个循环每次只写一个元素。复用助手意味着复用**它**的契约，不是前向调用点的那个。 */
                    if (!infr_detail::advance_odometer(idx, plan.out_dims, plan.in_delta, plan.rank, &at)) {
                        break;
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "mean")) {
            /* The reverse of "average over H and W" is the opposite of an average: every input
             * element receives **the same** partial, `dy / (H*W)` -- the operator threw `H*W` values
             * into one, so the gradient hands that one back to all of them, divided by the count
             * that was used on the way in.
             *
             * The divisor is read from the **input** shape, not from `dy`: the output is `[1,1,1,C]`
             * and carries no `H`/`W` at all, which is exactly why this reverse cannot be a kernel --
             * the contract has no shape.
             *
             * "对 H、W 求平均"的反向是平均的反面：每个输入元素收到**同一份**偏导 `dy / (H*W)`——算子把
             * `H*W` 个值并成了一个，梯度就把这一个交回给它们全部，再除以进来时用过的那个计数。
             *
             * 除数取自**输入**形状，而不是从 `dy` 推：输出是 `[1,1,1,C]`，根本不带 `H`/`W`，这也正是这个
             * 反向不能做成内核的原因——契约里没有形状。 */
            /* No operand-count or rank guard: `infr_graph_init` refuses both for this row (arity 1,
             * rank 4 checked where the node was accepted), so such a guard could never fire -- and a
             * refusal no test can reach is not a refusal. The shapes are read as the promise they
             * already are.
             *
             * 没有操作数个数与秩的守卫：`infr_graph_init` 对这一行两者都拒绝过（元数 1、秩 4 在节点被
             * 接受的地方查过），所以那样的守卫永远响不了——而到不了的拒绝不是拒绝。形状按它已经是的那
             * 个承诺读取。 */
            const infr_shape x_shape = slot_shape(graph->slots[node.inputs[0]]);
            float* gx = writable(graph, node.inputs[0]);
            if (gx != nullptr) {
                const float area = static_cast<float>(x_shape.dims[1]) * static_cast<float>(x_shape.dims[2]);
                const float scale = 1.0F / area;
                for (uint32_t c = 0U; c < x_shape.dims[3]; ++c) {
                    const float partial = dy[c] * scale;
                    const uint32_t plane = x_shape.dims[1] * x_shape.dims[2];
                    for (uint32_t i = 0U; i < plane; ++i) {
                        gx[(i * x_shape.dims[3]) + c] += partial;
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "transpose")) {
            /* A permutation's reverse is the **inverse permutation**, and it is obtained without
             * inverting anything: the plan already carries `in_delta` -- how far the input moves per
             * step along each **output** axis -- so the same walk that read `dy` in order writes `dx`
             * in order. Walking it per element means passing the full rank to `advance_odometer`,
             * not the forward's `rank - 1`: the forward copies whole innermost runs, so it advances
             * only the outer axes.
             *
             * 置换的反向是**逆置换**，而且不需要真的去求逆：plan 已经带着 `in_delta`——沿每条**输出**
             * 轴走一步时输入移动多远——于是读出 `dy` 的那次走查，按同一顺序写回 `dx` 就是了。逐元素
             * 走查要把整个秩传给 `advance_odometer`，而不是前向的 `rank - 1`：前向搬的是末轴的整段，
             * 所以它只推进外层轴。 */
            if (node.params == nullptr || node.input_count != 1U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            infr_detail::transpose_plan plan{};
            if (infr_detail::resolve_transpose_plan(slot_shape(graph->slots[node.inputs[0]]),
                                                    static_cast<const infr_transpose_params*>(node.params),
                                                    &plan) != INFR_OK) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            /* No `plan.total != ys.elem_count` guard here, and the absence is deliberate: a
             * permutation **preserves** the element count, so the two are equal for every `params`
             * that `resolve_transpose_plan` accepts -- which means such a guard could never fire.
             * A refusal no test can reach is not a refusal, it is a line that looks like safety.
             * (`slice` keeps its guard because a cut's total genuinely can disagree with a mutated
             * `params`; a permutation cannot.)
             *
             * 这里**没有** `plan.total != ys.elem_count` 的守卫，而"没有"是刻意的：置换**保持**元素数，
             * 于是对 `resolve_transpose_plan` 接受的每一个 `params` 两者都相等——那条守卫永远响不了。
             * 到不了的拒绝不是拒绝，是一行看起来像安全网的东西。（`slice` 保留它的守卫，因为一次切分的
             * 结果确实可能与改动过的 `params` 不一致；置换不可能。）
             */
            float* gx = writable(graph, node.inputs[0]);
            if (gx != nullptr) {
                uint32_t idx[INFR_TENSOR_MAX_RANK] = {0U, 0U, 0U, 0U};
                ptrdiff_t at = 0;
                for (size_t p = 0U; p < plan.total; ++p) {
                    gx[at] += dy[p];
                    if (!infr_detail::advance_odometer(idx, plan.out_dims, plan.in_delta, plan.rank, &at)) {
                        break;
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "pad")) {
            /* Padding *adds* elements, so its reverse **drops** them: every input element maps to
         * exactly one output element, `before` further along on each axis, and the filled region
         * receives nothing at all. The fill value is a scalar in `params`, not a slot, so there
         * is no third partial to form -- which is why this reverse is a walk and not a kernel.
         *
         * 填充**增加**元素，所以它的反向**丢掉**它们：每个输入元素对应恰好一个输出元素，在每条轴
         * 上往后 `before` 个，而填充区什么也收不到。填充值是 `params` 里的标量、不是槽，所以没有
         * 第三份偏导要形成——这也是这个反向是一次走查而不是一个内核的原因。
         */
            if (node.params == nullptr || node.input_count != 1U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            const auto* grow = static_cast<const infr_pad_params*>(node.params);
            const infr_shape x_shape = slot_shape(graph->slots[node.inputs[0]]);
            const infr_shape y_shape = slot_shape(ys);
            if (grow->rank == 0U || grow->rank > INFR_TENSOR_MAX_RANK || grow->rank != x_shape.rank ||
                grow->rank != y_shape.rank) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            float* gx = writable(graph, node.inputs[0]);
            if (gx != nullptr) {
                /* Row-major strides of the **output**, which is the tensor `dy` indexes.
             *
             * **输出**的行主序步长——`dy` 索引的正是那个张量。 */
                ptrdiff_t stride[INFR_TENSOR_MAX_RANK] = {0, 0, 0, 0};
                ptrdiff_t running = 1;
                for (uint32_t a = grow->rank; a-- > 0U;) {
                    stride[a] = running;
                    running *= static_cast<ptrdiff_t>(y_shape.dims[a]);
                }
                ptrdiff_t at = 0;
                for (uint32_t a = 0U; a < grow->rank; ++a) {
                    at += static_cast<ptrdiff_t>(grow->before[a]) * stride[a];
                }
                uint32_t idx[INFR_TENSOR_MAX_RANK] = {0U, 0U, 0U, 0U};
                for (uint32_t p = 0U; p < x_shape.elem_count; ++p) {
                    gx[p] += dy[at];
                    if (!infr_detail::advance_odometer(idx, x_shape.dims, stride, grow->rank, &at)) {
                        break;
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "conv2d") || same_name(node.op, "dwconv2d")) {
            /* All three partials or none. A reverse that produced `dW` and `dB` but not `dX` would
             * leave a graph that trains its filter and silently drops the gradient of everything
             * underneath the convolution -- the exact failure a `grad: done` cell promises is not
             * happening, and nothing at run time would say so.
             *
             * The geometry comes from `build_conv_plan`, the same function the forward resolves
             * with: `pad_bottom`/`pad_right` defaulting to `pad_h`/`pad_w` and the `out_extent_asym`
             * floor decide which input element a tap reads, and a second copy of that rule would
             * disagree with the first exactly on asymmetric padding.
             *
             * 三份偏导要么全有、要么全无。一个产出 `dW` 与 `dB` 却不产出 `dX` 的反向，会留下一张
             * "训练了滤波器、同时静默丢掉卷积以下所有梯度"的图——那正是 `grad: done` 这一格承诺不会
             * 发生的事，而运行期没有任何东西会说。
             *
             * 几何来自 `build_conv_plan`，与前向解析时用的是同一个函数：`pad_bottom`/`pad_right`
             * 缺省等于 `pad_h`/`pad_w`、以及 `out_extent_asym` 的向下取整，决定一个抽头读哪个输入
             * 元素，而那份规则的第二份拷贝会恰好在非对称填充上与第一份不一致。 */
            if (node.params == nullptr || node.input_count < 2U || node.input_count > 3U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (slot_dtype(ys) != INFR_DTYPE_F32) {
                /* A quantised convolution is a step function end to end, and a straight-through
                 * estimator is a training-path decision this library has not made (C3). The registry
                 * has no reverse body for it either; saying it here keeps the two refusals one
                 * statement.
                 *
                 * 量化卷积端到端是阶跃函数，而直通估计是本库尚未作出的训练路径决定（C3）。注册表
                 * 那边也没有它的反向体；写在这里，让两处拒绝是同一句话。 */
                return INFR_ERR_UNSUPPORTED;
            }
            /* Shape-only descriptors, as the composed validations build them: `build_conv_plan`
             * reads `shape` and `dtype`, never a buffer.
             *
             * 只带形状的描述符，与组合校验那边的做法相同：`build_conv_plan` 只读 `shape` 与
             * `dtype`，从不读缓冲。 */
            infr_tensor x_only{};
            infr_tensor w_only{};
            infr_tensor y_only{};
            x_only.shape = slot_shape(graph->slots[node.inputs[0]]);
            x_only.dtype = INFR_DTYPE_F32;
            w_only.shape = slot_shape(graph->slots[node.inputs[1]]);
            w_only.dtype = INFR_DTYPE_F32;
            y_only.shape = slot_shape(ys);
            y_only.dtype = INFR_DTYPE_F32;
            infr_detail::conv_plan plan{};
            if (infr_detail::build_conv_plan(&x_only, &w_only, static_cast<const infr_conv2d_params*>(node.params),
                                             &y_only, &plan) != INFR_OK) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            const auto* x = static_cast<const float*>(graph->data[node.inputs[0]]);
            const auto* kernel = static_cast<const float*>(graph->data[node.inputs[1]]);
            float* dx = writable(graph, node.inputs[0]);
            float* dw = writable(graph, node.inputs[1]);
            float* db = node.input_count == 3U ? writable(graph, node.inputs[2]) : nullptr;
            const std::size_t plane = static_cast<std::size_t>(plan.in_w);
            const std::size_t out_plane = static_cast<std::size_t>(plan.out_w);
            /* `dB` first and on its own: every output element contributes exactly once, so it is the
             * one partial that can be checked by eye against `sum(dy)` per channel.
             *
             * 先算 `dB` 且单独一轮：每个输出元素恰好贡献一次，所以它是唯一能用"逐通道 `sum(dy)`"
             * 一眼核对的那份偏导。 */
            if (db != nullptr) {
                for (uint32_t oy = 0U; oy < plan.out_h; ++oy) {
                    for (uint32_t ox = 0U; ox < plan.out_w; ++ox) {
                        const float* pixel = dy + (((static_cast<std::size_t>(oy) * out_plane) + ox) * plan.out_c);
                        for (uint32_t co = 0U; co < plan.out_c; ++co) {
                            db[co] += pixel[co];
                        }
                    }
                }
            }
            /* The order is the forward's: output pixel, then group, then tap. `dW` and `dX` are
             * accumulated in that same walk so that a training run reproduces the forward's
             * summation order -- reassociating here would make the two disagree in the last bits
             * for no gain.
             *
             * 顺序就是前向的：输出像素、分组、抽头。`dW` 与 `dX` 在同一次走查里累加，于是训练跑出来
             * 的是前向的求和顺序——在这里重新结合只会让两者在最后几位上不一致，没有任何好处。 */
            for (uint32_t oy = 0U; oy < plan.out_h; ++oy) {
                for (uint32_t ox = 0U; ox < plan.out_w; ++ox) {
                    const int32_t base_y = static_cast<int32_t>(oy * plan.stride_h) - static_cast<int32_t>(plan.pad_h);
                    const int32_t base_x = static_cast<int32_t>(ox * plan.stride_w) - static_cast<int32_t>(plan.pad_w);
                    const float* out_pixel = dy + (((static_cast<std::size_t>(oy) * out_plane) + ox) * plan.out_c);
                    for (uint32_t group = 0U; group < plan.groups; ++group) {
                        const uint32_t in_base = group * plan.in_per_group;
                        const uint32_t out_base = group * plan.out_per_group;
                        for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                            const int32_t iy = base_y + static_cast<int32_t>(ky);
                            if (iy < 0 || iy >= static_cast<int32_t>(plan.in_h)) {
                                continue; /* the pad contributed a zero, so its partial is zero */
                            }
                            for (uint32_t kx = 0U; kx < plan.kw; ++kx) {
                                const int32_t ix = base_x + static_cast<int32_t>(kx);
                                if (ix < 0 || ix >= static_cast<int32_t>(plan.in_w)) {
                                    continue;
                                }
                                const float* in_pixel =
                                    x +
                                    (((static_cast<std::size_t>(iy) * plane) + static_cast<uint32_t>(ix)) * plan.in_c);
                                for (uint32_t slot_c = 0U; slot_c < plan.in_per_group; ++slot_c) {
                                    const uint32_t ci = in_base + slot_c;
                                    for (uint32_t co = out_base; co < out_base + plan.out_per_group; ++co) {
                                        const float tap =
                                            kernel[((((static_cast<std::size_t>(co) * plan.kh) + ky) * plan.kw) + kx) *
                                                       plan.in_per_group +
                                                   slot_c];
                                        const float dyv = out_pixel[co];
                                        if (dw != nullptr) {
                                            dw[((((static_cast<std::size_t>(co) * plan.kh) + ky) * plan.kw) + kx) *
                                                   plan.in_per_group +
                                               slot_c] += in_pixel[ci] * dyv;
                                        }
                                        if (dx != nullptr) {
                                            /* Indexed by the input **pixel**, not by the channel: the
                                             * same element is reached once per (output pixel, tap) that
                                             * reads it, and those partials add up -- which is the whole
                                             * difference between a convolution's reverse and a copy.
                                             *
                                             * 按输入的**像素**索引，不是按通道：同一个元素会被"每个读取它的
                                             * （输出像素, 抽头）"各命中一次，而那些偏导要相加——这正是卷积反向与
                                             * 一次复制的全部区别。 */
                                            dx[(((static_cast<std::size_t>(iy) * plane) + static_cast<uint32_t>(ix)) *
                                                plan.in_c) +
                                               ci] += dyv * tap;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }
        /* `sum` and `fc` need the shapes the kernel contract does not carry, so
     * this file computes them. Every other op either has a registered reverse
     * body or (add/shift) a partial of 1.
     *
     * `sum` 与 `fc`
     * 需要内核契约不携带的形状，所以由本文件计算。其余算子要么有已注册的反向体，
     * 要么（add/shift）偏导恒为 1。 */
        if (same_name(node.op, "sum")) {
            float* g = writable(graph, node.inputs[0]);
            if (g == nullptr) {
                continue;
            }
            const float seed = dy[0];
            for (uint32_t i = 0U; i < graph->slots[node.inputs[0]].elem_count; ++i) {
                g[i] += seed;
            }
            continue;
        }
        if (same_name(node.op, "matmul")) {
            /* `dA = G * B'` and `dB = A^T * G`, with `B'` standing for `B` or its transpose -- which
             * is the only thing `transpose_b` changes and the only thing a reverse can get wrong
             * without any number looking implausible. The two cases are written out separately
             * rather than through an index helper, because a helper that is wrong in the same way
             * for both is a helper that passes both.
             *
             * `dA = G * B'`、`dB = A^T * G`，其中 `B'` 代表 `B` 或它的转置——这是 `transpose_b` 改
             * 的唯一一件事，也是反向可能弄错却不产生任何"看起来不合理"的数字的唯一地方。两种情形分开
             * 写、不经过下标助手：一个在两处犯同样错误的助手，会在两处都通过。
             *
             * The accumulations use `+=` like every other reverse here: a slot read by two nodes
             * receives both contributions.
             *
             * 累加与这里的其它反向一样用 `+=`：被两个节点读的槽会收到两份贡献。 */
            const infr_matmul_params* mp = static_cast<const infr_matmul_params*>(node.params);
            const uint32_t sa = node.inputs[0];
            const uint32_t sb = node.inputs[1];
            float* ga = writable(graph, sa);
            float* gb = writable(graph, sb);
            const float* a = as_cfloats(graph->data[sa]);
            const float* b = as_cfloats(graph->data[sb]);
            const float* g = as_cfloats(graph->grad[out]);
            const uint32_t m = graph->slots[out].rows;
            const uint32_t n = graph->slots[out].cols;
            const uint32_t k = graph->slots[sa].cols;
            uint32_t row;
            uint32_t col;
            uint32_t inner;
            if (mp == nullptr || ga == nullptr || gb == nullptr || g == nullptr) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (mp->transpose_b != 0U) {
                /* `b` is stored `[n][k]`: `dA[m][k] = sum_n G[m][n] * b[n][k]`, and
                 * `dB[n][k] = sum_m G[m][n] * a[m][k]`.
                 *
                 * `b` 按 `[n][k]` 存：`dA[m][k] = sum_n G[m][n] * b[n][k]`，`dB[n][k] = sum_m
                 * G[m][n] * a[m][k]`。 */
                for (row = 0U; row < m; ++row) {
                    for (col = 0U; col < k; ++col) {
                        float acc = 0.0F;
                        for (inner = 0U; inner < n; ++inner) {
                            acc += g[(row * n) + inner] * b[(inner * k) + col];
                        }
                        ga[(row * k) + col] += acc;
                    }
                }
                for (row = 0U; row < n; ++row) {
                    for (col = 0U; col < k; ++col) {
                        float acc = 0.0F;
                        for (inner = 0U; inner < m; ++inner) {
                            acc += g[(inner * n) + row] * a[(inner * k) + col];
                        }
                        gb[(row * k) + col] += acc;
                    }
                }
            } else {
                /* `b` is stored `[k][n]`: the same two products with the transpose taken on the other
                 * operand.
                 *
                 * `b` 按 `[k][n]` 存：同样的两个乘积，转置落在另一个操作数上。 */
                for (row = 0U; row < m; ++row) {
                    for (col = 0U; col < k; ++col) {
                        float acc = 0.0F;
                        for (inner = 0U; inner < n; ++inner) {
                            acc += g[(row * n) + inner] * b[(col * n) + inner];
                        }
                        ga[(row * k) + col] += acc;
                    }
                }
                for (row = 0U; row < k; ++row) {
                    for (col = 0U; col < n; ++col) {
                        float acc = 0.0F;
                        for (inner = 0U; inner < m; ++inner) {
                            acc += a[(inner * k) + row] * g[(inner * n) + col];
                        }
                        gb[(row * n) + col] += acc;
                    }
                }
            }
            continue;
        }
        if (same_name(node.op, "fc")) {
            const uint32_t in_x = node.inputs[0];
            const uint32_t in_w = node.inputs[1];
            const infr_graph_slot& xs = graph->slots[in_x];
            const infr_graph_slot& ws = graph->slots[in_w];
            const float* x = as_cfloats(graph->data[in_x]);
            const float* w = as_cfloats(graph->data[in_w]);
            float* gx = writable(graph, in_x);
            float* gw = writable(graph, in_w);
            float* gb = node.input_count == 3U ? writable(graph, node.inputs[2]) : nullptr;
            /* dX = dY * W   (contract over N) and   dW = dY^T * X   (contract over
       * M). The same summation order as the forward, element by element: a
       * reverse that reassociated would be a second definition of the same dot
       * product.
       *
       * dX = dY * W（对 N 收缩）、dW = dY^T * X（对 M
       * 收缩）。求和顺序与前向一致、逐个元素：
       * 重新结合过的反向等于给同一个点积写了第二份定义。 */
            if (gx != nullptr) {
                for (uint32_t r = 0U; r < xs.rows; ++r) {
                    for (uint32_t k = 0U; k < xs.cols; ++k) {
                        float acc = 0.0F;
                        for (uint32_t c = 0U; c < ws.rows; ++c) {
                            acc += dy[r * ys.cols + c] * w[c * ws.cols + k];
                        }
                        gx[r * xs.cols + k] += acc;
                    }
                }
            }
            /* A frozen weight still propagates dX -- that is what freezing a backbone
       * *means*: the layers above it keep learning through it. Only the
       * weight's own update is suppressed, and suppressed by not forming it
       * rather than by forming zero.
       *
       * 冻结的权重**仍然**向下传
       * dX——这正是"冻结主干"的意思：它上面的层仍通过它学习。
       * 被抑制的只是权重自己的更新，而且是**不形成**而不是形成零。 */
            if (gw != nullptr) {
                for (uint32_t c = 0U; c < ws.rows; ++c) {
                    for (uint32_t k = 0U; k < ws.cols; ++k) {
                        float acc = 0.0F;
                        for (uint32_t r = 0U; r < xs.rows; ++r) {
                            acc += dy[r * ys.cols + c] * x[r * xs.cols + k];
                        }
                        gw[c * ws.cols + k] += acc;
                    }
                }
            }
            /* The optional bias is broadcast over every output row, so dY
             * reaches each column's bias once per row. Summing over rows is
             * therefore the whole reverse -- dropping it would make a biased
             * `fc` train its weights while silently leaving the bias untouched.
             *
             * 可选偏置广播到每一输出行，所以 dY 每行都会到达该列偏置一次；
             * 对行求和就是整个反向——漏掉它会让带偏置的 `fc` 训练权重却静默
             * 不更新偏置。 */
            if (gb != nullptr) {
                for (uint32_t c = 0U; c < ys.cols; ++c) {
                    float acc = 0.0F;
                    for (uint32_t r = 0U; r < ys.rows; ++r) {
                        acc += dy[r * ys.cols + c];
                    }
                    gb[c] += acc;
                }
            }
            continue;
        }

        if (same_name(node.op, "scale")) {
            /* d(x) = dy * factor and d(factor) = sum(dy * x): the factor is one
       * scalar, so its gradient is a dot product. Riding the generic path here
       * would multiply by the first element of `dy` instead of by the factor --
       * plausible numbers, wrong derivative.
       *
       * d(x) = dy * factor、d(factor) = sum(dy *
       * x)：因子只有一个标量，所以它的梯度是一个点积。 走通用路径会拿 `dy`
       * 的第一个元素当因子——数字看起来合理，导数是错的。 */
            const uint32_t in0 = node.inputs[0];
            const uint32_t in1 = node.inputs[1];
            const float factor = as_cfloats(graph->data[in1])[0];
            const float* x = as_cfloats(graph->data[in0]);
            float* g0 = writable(graph, in0);
            float* g1 = writable(graph, in1);
            float acc = 0.0F;
            for (uint32_t i = 0U; i < graph->slots[in0].elem_count; ++i) {
                if (g0 != nullptr) {
                    g0[i] += dy[i] * factor;
                }
                acc += dy[i] * x[i];
            }
            if (g1 != nullptr) {
                g1[0] += acc;
            }
            continue;
        }

        /* `add`, `shift` and `copy` hand `dy` to their input unchanged: the partial
     * of any operand is 1. For `shift` the second input is a scalar, so its
     * gradient is the sum of `dy`; `copy` has only the one input and nothing
     * else to do.
     *
     * `copy` used to be looked up as a body -- `{"copy", "copy"}` -- and the
     * copy kernel copies its *input*, so the reverse pass put the node's value
     * into the gradient instead of `dy`. A right-shaped gradient of the wrong
     * origin, which the Python consumer found on its first run (gaps G-184) and
     * no C++ test had covered.
     *
     * `add`、`shift` 与 `copy` 把 `dy` 原样给输入：任一操作数的偏导都是
     * 1。`shift` 的第二个输入是 标量，所以它的梯度是 `dy` 之和；`copy`
     * 只有一个输入，别的事不用做。
     *
     * `copy` 以前按体查表（`{"copy", "copy"}`），而 copy
     * 内核拷的是它的**输入**，于是反向趟把节点的 值写进了梯度而不是
     * `dy`——形状对、来路错的梯度，Python 消费者第一次跑就抓到（gaps G-184），
     * 而此前没有任何 C++ 测试覆盖到它。 */
        if (same_name(node.op, "add") || same_name(node.op, "shift") || same_name(node.op, "copy")) {
            const uint32_t n0 = node.inputs[0];
            float* g0 = writable(graph, n0);
            for (uint32_t i = 0U; g0 != nullptr && i < graph->slots[n0].elem_count; ++i) {
                g0[i] += dy[i];
            }
            if (same_name(node.op, "shift")) {
                float total = 0.0F;
                for (uint32_t i = 0U; i < graph->slots[n0].elem_count; ++i) {
                    total += dy[i];
                }
                float* g1 = writable(graph, node.inputs[1]);
                if (g1 != nullptr) {
                    g1[0] += total;
                }
            }
            continue;
        }

        /* The four elemental binary operators reverse into arithmetic on values already in hand,
     * so they take no body (see the note on their rows in `graph_internal.hpp`). Each gets its
     * own loop rather than one loop with a mode: that is the same reason the *forward* rows are
     * four kernels instead of one "binary op with a mode" -- a mode would be a runtime branch in
     * the inner loop.
     *
     * 四个逐元素二元算子的反向是手上已有值之间的算术，所以不查体（理由写在 `graph_internal.hpp`
     * 它们那几行上）。每个算子自己一个循环、而不是一个循环带模式：这与**前向**那四行是四个内核
     * 而非一个「带模式的二元算子」是同一个理由——模式会是内层循环里的运行期分支。 */
        if (same_name(node.op, "sub")) {
            /* `a - b` has partials `+1` and `-1`, so the two sides differ only in sign. Aliasing
             * (`inputs[0] == inputs[1]`) accumulates zero, which is the derivative of `a - a`.
             *
             * `a - b` 的两个偏导是 `+1` 与 `-1`，两侧只差一个符号。别名（`inputs[0] == inputs[1]`）
             * 时累加得零，那正是 `a - a` 的导数。 */
            const uint32_t sa = node.inputs[0];
            const uint32_t sb = node.inputs[1];
            float* ga = writable(graph, sa);
            float* gb = writable(graph, sb);
            const uint32_t count = graph->slots[out].elem_count;
            for (uint32_t i = 0U; i < count; ++i) {
                if (ga != nullptr) {
                    ga[i] += dy[i];
                }
                if (gb != nullptr) {
                    gb[i] -= dy[i];
                }
            }
            continue;
        }
        if (same_name(node.op, "maximum")) {
            /* The forward's routing is `isnan(a) ? a : isnan(b) ? b : (a >= b ? a : b)`, and the mask
             * below is that expression with `dy` in place of the value. Reading the same routing
             * rather than just `a >= b` is what keeps a NaN going to the operand that *produced*
             * the NaN -- the side whose value the output actually took.
             *
             * 前向的路由是 `isnan(a) ? a : isnan(b) ? b : (a >= b ? a : b)`，下面这张掩码就是同一个
             * 式子、把值换成 `dy`。跟着同一条路由、而不是只写 `a >= b`，才能让 NaN 落到**产出**它的
             * 那个操作数上——输出真正取走的那一侧。 */
            const uint32_t sa = node.inputs[0];
            const uint32_t sb = node.inputs[1];
            float* ga = writable(graph, sa);
            float* gb = writable(graph, sb);
            const float* a = as_cfloats(graph->data[sa]);
            const float* b = as_cfloats(graph->data[sb]);
            const uint32_t count = graph->slots[out].elem_count;
            for (uint32_t i = 0U; i < count; ++i) {
                const bool to_a = std::isnan(a[i]) || (!std::isnan(b[i]) && a[i] >= b[i]);
                if (to_a) {
                    if (ga != nullptr) {
                        ga[i] += dy[i];
                    }
                } else if (gb != nullptr) {
                    gb[i] += dy[i];
                }
            }
            continue;
        }
        if (same_name(node.op, "minimum")) {
            /* Same mask as `maximum` with the comparison flipped: `a <= b ? a : b`.
             *
             * 与 `maximum` 同一张掩码、比较方向相反：`a <= b ? a : b`。 */
            const uint32_t sa = node.inputs[0];
            const uint32_t sb = node.inputs[1];
            float* ga = writable(graph, sa);
            float* gb = writable(graph, sb);
            const float* a = as_cfloats(graph->data[sa]);
            const float* b = as_cfloats(graph->data[sb]);
            const uint32_t count = graph->slots[out].elem_count;
            for (uint32_t i = 0U; i < count; ++i) {
                const bool to_a = std::isnan(a[i]) || (!std::isnan(b[i]) && a[i] <= b[i]);
                if (to_a) {
                    if (ga != nullptr) {
                        ga[i] += dy[i];
                    }
                } else if (gb != nullptr) {
                    gb[i] += dy[i];
                }
            }
            continue;
        }
        if (same_name(node.op, "div")) {
            /* The quotient rule, which is why this row has no kernel: `d/da = 1/b` and
             * `d/db = -a/b^2` are different formulas, and a reverse body has one output. The
             * divisor is read twice rather than squared into a temporary -- it is the same value
             * the forward divided by.
             *
             * 商法则，也是这一行不设内核的原因：`d/da = 1/b` 与 `d/db = -a/b^2` 是两个不同的公式，
             * 而反向体只有一个输出。除数读两次、不先平方进临时量——它就是前向除的那个值。 */
            const uint32_t sa = node.inputs[0];
            const uint32_t sb = node.inputs[1];
            float* ga = writable(graph, sa);
            float* gb = writable(graph, sb);
            const float* a = as_cfloats(graph->data[sa]);
            const float* b = as_cfloats(graph->data[sb]);
            const uint32_t count = graph->slots[out].elem_count;
            for (uint32_t i = 0U; i < count; ++i) {
                if (ga != nullptr) {
                    ga[i] += dy[i] / b[i];
                }
                if (gb != nullptr) {
                    gb[i] += -dy[i] * a[i] / (b[i] * b[i]);
                }
            }
            continue;
        }

        if (same_name(node.op, "max")) {
            /* No gradient flows through a reduce-max: the kernel returns the value, not the index,
             * so there is no target to route to -- the matrix keeps the operator's own cell
             * `no-grad` for exactly that reason. Reporting UNSUPPORTED here would refuse the whole
             * graph instead of this one node, and the compositions that carry a maximum are the
             * stable `softmax` and `attention`, both of which are invariant to it: the term cancels
             * and dropping it yields the true Jacobian. A composed row says that in its own note
             * rather than claiming the operator became differentiable.
             *
             * 归约 max 上没有梯度流过：内核返回的是值而不是下标，没有可路由的目标——矩阵把该算子
             * 自己的格记为 `no-grad` 正是这个原因。在这里报 UNSUPPORTED 会拒掉整张图而不是这一个
             * 节点，而带着最大值的组合是稳定形式的 `softmax` 与 `attention`，两者都对它不变：那一项
             * 相消，丢掉它得到的就是真实 Jacobian。组合行在自己的注释里说明这一点，而不是声称该算子
             * 变可微了。 */
            continue;
        }

        /* Everything else goes through a registered reverse body, into the scratch,
     * then accumulates.
     *
     * 其余一律走已注册的反向体：先写进临时区，再累加。 */
        const infr_kernel_desc* body = infr_kernel_find_best(row->grad_op, INFR_DTYPE_F32, INFR_QUANT_NONE);
        if (body == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (same_name(node.op, "mul")) {
            /* The product's two partials: d(u) = dy * v and d(v) = dy * u. Both
       * operands may be the same slot, in which case the accumulations above
       * add up -- which is exactly the derivative of a square.
       *
       * 乘积的两个偏导：d(u) = dy * v、d(v) = dy *
       * u。两个操作数可以是同一个槽，那时上面两次 累加相加——那正是平方的导数。
       */
            for (uint32_t side = 0U; side < 2U; ++side) {
                const uint32_t other = node.inputs[1U - side];
                const uint32_t mine = node.inputs[side];
                const void* inputs[2] = {graph->data[other], graph->grad[out]};
                void* outputs[1] = {graph->scratch};
                const infr_status status = body->fn(inputs, outputs, graph->slots[mine].elem_count, nullptr);
                if (status != INFR_OK) {
                    return status;
                }
                float* g = writable(graph, mine);
                for (uint32_t i = 0U; g != nullptr && i < graph->slots[mine].elem_count; ++i) {
                    g[i] += scratch[i];
                }
            }
            continue;
        }
        if (same_name(node.op, "leaky_relu")) {
            /* The slope is the node's **second operand**, so the reverse reads the same slot the
             * forward did rather than carrying a copy in a parameter. A reverse that took `alpha`
             * from anywhere else could disagree with the forward about the number it is a
             * derivative of.
             *
             * 斜率是节点的**第二个操作数**，于是反向读的是前向读过的同一个槽，而不是在参数里带一份
             * 副本。从别处取 `alpha` 的反向，可能与它所求导的那个前向对"这个数是多少"各说各话。 */
            const void* sloped[3] = {graph->data[node.inputs[0]], graph->grad[out], graph->data[node.inputs[1]]};
            void* written[1] = {graph->scratch};
            const infr_status sloped_status =
                body->fn(sloped, written, graph->slots[node.inputs[0]].elem_count, nullptr);
            if (sloped_status != INFR_OK) {
                return sloped_status;
            }
            float* slope_grad = writable(graph, node.inputs[0]);
            for (uint32_t i = 0U; slope_grad != nullptr && i < graph->slots[node.inputs[0]].elem_count; ++i) {
                slope_grad[i] += scratch[i];
            }
            continue;
        }
        const void* inputs[2] = {row->reads_output ? graph->data[out] : graph->data[node.inputs[0]], graph->grad[out]};
        void* outputs[1] = {graph->scratch};
        const infr_status status = body->fn(inputs, outputs, graph->slots[node.inputs[0]].elem_count, nullptr);
        if (status != INFR_OK) {
            return status;
        }
        float* g = writable(graph, node.inputs[0]);
        for (uint32_t i = 0U; g != nullptr && i < graph->slots[node.inputs[0]].elem_count; ++i) {
            g[i] += scratch[i];
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] One SGD step over the parameter slots.
 * @brief [zh] 对参数槽走一步 SGD。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_step(infr_graph* graph, float learning_rate) {
    if (graph == nullptr || !(learning_rate > 0.0F) || std::isinf(learning_rate)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (graph->mode == INFR_GRAPH_EVAL) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (uint32_t s = 0U; s < graph->slot_count; ++s) {
        if (graph->slots[s].is_parameter == 0U || graph->trainable[s] == 0U) {
            continue;
        }
        float* p = as_floats(graph->data[s]);
        const float* g = as_cfloats(graph->grad[s]);
        for (uint32_t i = 0U; i < graph->slots[s].elem_count; ++i) {
            p[i] -= learning_rate * g[i];
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] Declare which slots this run may learn.
 * @brief [zh] 声明这一次允许学哪些槽。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_set_trainable(infr_graph* graph, const uint32_t* slots, uint32_t count) {
    if (graph == nullptr || graph->slots == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (graph->mode == INFR_GRAPH_EVAL) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (count > graph->slot_count || (count > 0U && slots == nullptr)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Validated before anything is written: a rejected call must leave the
   * previous mask exactly as it was, or a caller that retries with corrected
   * ids would be training a graph it did not ask for.
   *
   * 先全部校验再落笔：被拒绝的调用必须把上一张掩码原样留下，否则"用改好的 id
   * 重试"的调用方 会去训一张它没要求的图。 */
    for (uint32_t i = 0U; i < count; ++i) {
        if (slots[i] >= graph->slot_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (graph->slots[slots[i]].is_parameter == 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t j = 0U; j < i; ++j) {
            if (slots[j] == slots[i]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    }
    for (uint32_t s = 0U; s < graph->slot_count; ++s) {
        graph->trainable[s] = 0U;
    }
    for (uint32_t i = 0U; i < count; ++i) {
        graph->trainable[slots[i]] = 1U;
    }
    return INFR_OK;
}

/**
 * @brief [en] Floats a momentum buffer must hold for this graph, given the
 * current mask.
 * @brief [zh] 在当前掩码下，动量缓冲需要多少个 float。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_graph_velocity_floats(const infr_graph* graph) {
    if (graph == nullptr || graph->slots == nullptr) {
        return 0U;
    }
    uint32_t total = 0U;
    for (uint32_t s = 0U; s < graph->slot_count; ++s) {
        if (graph->slots[s].is_parameter == 0U || graph->trainable[s] == 0U) {
            continue;
        }
        total += graph->slots[s].elem_count;
    }
    return total;
}

/**
 * @brief [en] One SGD step with momentum.
 * @brief [zh] 带动量的一步 SGD。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_step_momentum(infr_graph* graph, float learning_rate, float momentum, float* velocity,
                                     uint32_t velocity_count) {
    if (graph == nullptr || velocity == nullptr || !(learning_rate > 0.0F) || std::isinf(learning_rate) ||
        !(momentum >= 0.0F) || !(momentum <= 1.0F) || std::isnan(momentum)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (graph->mode == INFR_GRAPH_EVAL) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (velocity_count < infr_graph_velocity_floats(graph)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    uint32_t offset = 0U;
    for (uint32_t s = 0U; s < graph->slot_count; ++s) {
        if (graph->slots[s].is_parameter == 0U || graph->trainable[s] == 0U) {
            continue;
        }
        float* p = as_floats(graph->data[s]);
        const float* g = as_cfloats(graph->grad[s]);
        for (uint32_t i = 0U; i < graph->slots[s].elem_count; ++i) {
            /* `momentum == 0` reduces this to `v = grad[p]` and then the same update
       * `infr_graph_step` performs -- not a special case, the same arithmetic,
       * so the two functions cannot drift.
       *
       * `momentum == 0` 把它化成 `v = grad[p]` 再走与 `infr_graph_step`
       * 相同的更新——不是特例， 是同一段算术，所以两个函数不可能各自漂移。 */
            velocity[offset + i] = (momentum * velocity[offset + i]) + g[i];
            p[i] -= learning_rate * velocity[offset + i];
        }
        offset += graph->slots[s].elem_count;
    }
    return INFR_OK;
}
