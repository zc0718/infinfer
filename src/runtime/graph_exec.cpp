// Conan::ImportStart
#include <infinfer/runtime/graph_exec.h>
// Conan::ImportEnd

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

/**
 * @brief [en] Bind a graph to its tables and allocate every buffer from the
 * legs.
 * @brief [zh] 把图绑定到各表，并从各条腿分配全部缓冲。
 * @since 0.1.0
 */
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
        if (slots[s].is_parameter != 0U && state == nullptr) {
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
        const op_row* row = find_op(node.op);
        if (row == nullptr || node.inputs == nullptr || node.outputs == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (node.input_count != row->arity || node.output_count != 1U) {
            return INFR_ERR_UNSUPPORTED;
        }
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            if (node.inputs[i] >= slot_count) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        const uint32_t out = node.outputs[0];
        if (out >= slot_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (producer[out] != -1) {
            return INFR_ERR_INVALID_ARGUMENT; /* written twice */
        }
        producer[out] = static_cast<int32_t>(n);
    }
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        const uint32_t out = node.outputs[0];
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            const uint32_t in = node.inputs[i];
            /* A producer that has not run yet means the node list is not in execution
       * order: accepting it would read uninitialised memory and produce a
       * plausible model.
       *
       * 产出者还没跑过，说明节点表不是执行序：接受它就会读到未初始化的内存，产出一个看起来
       * 合理的模型。 */
            if (producer[in] != -1 && producer[in] >= static_cast<int32_t>(n)) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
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
        } else if (same_name(node.op, "sum")) {
            if (slots[out].elem_count != 1U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        } else if (slots[node.inputs[0]].elem_count != slots[out].elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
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

    /* Allocation happens only after the whole graph is known to be well formed.
   * Parameters go to the persist leg, everything else to whichever leg the mode
   * names, and gradients get their own buffers because `exp`/`sigmoid`/`tanh`'s
   * reverse bodies read `y` -- overwriting it in place would destroy the value
   * they need.
   *
   * 只有在整张图被确认合法之后才分配。参数进持久腿，其余按模式进对应的腿；梯度单独占缓冲，因为
   * `exp`/`sigmoid`/`tanh` 的反向体读的是 `y`——原地覆盖会毁掉它们需要的值。 */
    for (uint32_t s = 0U; s < slot_count; ++s) {
        const size_t bytes = static_cast<size_t>(slots[s].elem_count) * sizeof(float);
        infr_status status;
        if (slots[s].is_parameter != 0U) {
            status = infr_state_alloc(state, bytes, alignof(float), &graph->data[s]);
        } else if (retains) {
            status = infr_activation_alloc(activation, bytes, alignof(float), &graph->data[s]);
        } else {
            status = infr_workspace_alloc(workspace, bytes, alignof(float), &graph->data[s]);
        }
        if (status != INFR_OK) {
            return status;
        }
        if (retains) {
            status = infr_activation_alloc(activation, bytes, alignof(float), &graph->grad[s]);
            if (status != INFR_OK) {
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
            return status;
        }
        graph->scratch_count = widest;
    }
    return INFR_OK;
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
        const uint32_t out = node.outputs[0];

        if (!same_name(node.op, "fc")) {
            const infr_kernel_desc* body = infr_kernel_find_best(node.op, INFR_DTYPE_F32, INFR_QUANT_NONE);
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
            const uint32_t count =
                same_name(node.op, "sum") ? graph->slots[node.inputs[0]].elem_count : graph->slots[out].elem_count;
            const infr_status status = body->fn(inputs, outputs, count, nullptr);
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
        const infr_kernel_desc* body = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
        if (body == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_graph_slot& xs = graph->slots[node.inputs[0]];
        const infr_graph_slot& ys = graph->slots[out];
        const float* x = as_cfloats(graph->data[node.inputs[0]]);
        const float* w = as_cfloats(graph->data[node.inputs[1]]);
        float* y = as_floats(graph->data[out]);
        for (uint32_t r = 0U; r < ys.rows; ++r) {
            for (uint32_t c = 0U; c < ys.cols; ++c) {
                const void* inputs[2] = {x + (r * xs.cols), w + (c * xs.cols)};
                void* outputs[1] = {y + (r * ys.cols + c)};
                const infr_status status = body->fn(inputs, outputs, xs.cols, nullptr);
                if (status != INFR_OK) {
                    return status;
                }
            }
        }
    }
    return INFR_OK;
}
