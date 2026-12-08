// Conan::ImportStart
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>
// Conan::ImportEnd

#include "graph_internal.hpp"

#include <cmath>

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
using infr_detail::op_row;
using infr_detail::same_name;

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
        float* g = as_floats(graph->grad[s]);
        for (uint32_t i = 0U; i < graph->slots[s].elem_count; ++i) {
            g[i] = 0.0F;
        }
    }
    float* scratch = as_floats(graph->scratch);

    for (uint32_t remaining = graph->node_count; remaining > 0U; --remaining) {
        const infr_graph_node& node = graph->nodes[remaining - 1U];
        const op_row* row = find_op(node.op);
        if (row == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (row->composed) {
            /* Two composed rows are reversed **here**, where the rest refuse: `embedding` and
             * `rope`. Their reverses are arithmetic over data this pass can already reach -- the
             * token ids and the angle tables are node inputs -- so they need no body and no new
             * node concept, the same arrangement `fc`, `div` and `sum` use.
             *
             * What refuses is the rest, and the reason is worth keeping exact: their reverses are
             * **scatters over geometry the node does not carry** (write `dy` back into the window a
             * `slice` cut, spread it over the patches a `conv2d` summed). Refusing here, with a
             * reason, beats falling through to a null body lookup: that would report a missing
             * kernel registration for an operator that never had one.
             *
             * 有两行组合算子的反向**在这里**做，其余仍然拒绝：`embedding` 与 `rope`。它们的反向是对
             * 这一趟本来就拿得到的数据做算术——token 下标与角度表都是节点的输入——所以既不需要内核体，
             * 也不需要新的节点概念，与 `fc`、`div`、`sum` 同一种安排。
             *
             * 仍被拒绝的是其余那些，理由要说准：它们的反向是**对节点并不携带的几何做 scatter**
             * （把 `dy` 写回 `slice` 切出的窗口、摊回 `conv2d` 求和过的那些 patch）。在这里带理由地
             * 拒绝，好过落到空体查询上：那会把一个从来没有内核的算子报成"漏了注册"。 */
            if (!same_name(node.op, "embedding") && !same_name(node.op, "rope")) {
                return INFR_ERR_UNSUPPORTED;
            }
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
        if (same_name(node.op, "fc")) {
            const uint32_t in_x = node.inputs[0];
            const uint32_t in_w = node.inputs[1];
            const infr_graph_slot& xs = graph->slots[in_x];
            const infr_graph_slot& ws = graph->slots[in_w];
            const float* x = as_cfloats(graph->data[in_x]);
            const float* w = as_cfloats(graph->data[in_w]);
            float* gx = writable(graph, in_x);
            float* gw = writable(graph, in_w);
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
