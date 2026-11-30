// Conan::ImportStart
#include <infinfer/runtime/graph_exec.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Graph object: allocation across the three legs, forward dispatch by name, and the
 *            reverse pass over the node list.
 * @brief [zh] 图对象：跨三条腿的分配、按名字的前向派发、以及沿节点表反向的一趟。
 * @since 0.3.0
 */

/* Which argument each reverse body reads. It is a table rather than a guess because the answer is
 * a property of the forward: the four invertible activations have a closed form in their output
 * (`y`), while `relu` does not -- half of its output says "somewhere <= 0" without saying where, so
 * its reverse body reads the pre-activation (`z`, which is the node's *input* slot).
 *
 * 每个反向体读哪个入参。这是一张表而不是猜出来的，因为答案是前向的性质：四个可逆激活的导数在其
 * 输出上有闭式（`y`），而 `relu` 没有——它输出里那一半 0 只说"某处 <= 0"，没说在哪，所以它的反向
 * 体读激活前的值（`z`，也就是节点的**输入**槽）。
 *
 * A node whose op is not in this table is refused by `infr_graph_backward` instead of being skipped:
 * a silently skipped node is a gradient that stops propagating, and the numbers that come out look
 * like a slightly worse model rather than a bug.
 *
 * 不在这张表里的算子，`infr_graph_backward` 会拒绝而不是跳过：静默跳过的节点等于让梯度停止传播，
 * 而算出来的数字看起来只是模型差一点，不像一个 bug。
 */
namespace {

struct reverse_of {
    const char* op;
    const char* grad_op;
    bool reads_output; /* true: the reverse body reads the node's output (y); false: its input (z) */
};

constexpr reverse_of kReverseTable[] = {
    {"relu", "relu_grad", false},      {"exp", "exp_grad", true},
    {"sigmoid", "sigmoid_grad", true}, {"tanh", "tanh_grad", true},
    {"rsqrt", "rsqrt_grad", true},     {"copy", "copy", false}, /* the identity: dy passes through unchanged */
};

const reverse_of* find_reverse(const char* op) {
    for (const reverse_of& row : kReverseTable) {
        const char* a = row.op;
        const char* b = op;
        while (*a != '\0' && *a == *b) {
            ++a;
            ++b;
        }
        if (*a == '\0' && *b == '\0') {
            return &row;
        }
    }
    return nullptr;
}

/* Written before the written[] bookkeeping so a slot is "available" from the node that produces it.
 * 在写入记录之前就算作可用：从产出它的节点开始，该槽就可读了。 */

} // namespace

/**
 * @brief [en] Bind a graph to its tables and allocate every buffer from the legs.
 * @brief [zh] 把图绑定到各表，并从各条腿分配全部缓冲。
 * @since 0.3.0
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
    for (uint32_t s = 0U; s < INFR_GRAPH_MAX_SLOTS; ++s) {
        graph->data[s] = nullptr;
        graph->grad[s] = nullptr;
    }

    /* Every slot is checked once, before anything is allocated: a graph that would fail halfway
     * leaves the legs with holes that no later call can attribute.
     *
     * 每个槽在任何分配之前先查一遍：半途失败的图会在腿上留下没人能归因的洞。 */
    for (uint32_t s = 0U; s < slot_count; ++s) {
        if (slots[s].elem_count == 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (slots[s].is_parameter != 0U && state == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    /* Who produces each slot. A slot with no producer is a **graph input**: the caller fills it, so
     * reading it is legal from the first node. Requiring every input to be written by an earlier
     * node instead would reject every graph that has one -- which is all of them.
     *
     * 每个槽由谁产出。没有产出者的槽是**图输入**：调用方填它，所以第一个节点读它就是合法的。反过来
     * 要求每个输入都由更早的节点写过，会拒绝掉每一张带输入的图——也就是所有的图。 */
    int32_t producer[INFR_GRAPH_MAX_SLOTS];
    for (uint32_t s = 0U; s < INFR_GRAPH_MAX_SLOTS; ++s) {
        producer[s] = -1;
    }
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        if (node.op == nullptr || node.inputs == nullptr || node.outputs == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* This version is a chain of elementwise nodes: one input, one output, same element count.
         * Anything else is refused loudly rather than approximated.
         *
         * 本版本是逐元素节点的链：一个输入、一个输出、元素数相同。其它形状一律大声拒绝，不做近似。 */
        if (node.input_count != 1U || node.output_count != 1U) {
            return INFR_ERR_UNSUPPORTED;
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
        const uint32_t in = node.inputs[0];
        const uint32_t out = node.outputs[0];
        if (in >= slot_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* A producer that has not run yet means the node list is not in execution order: accepting
         * it would read uninitialised memory and produce a plausible model.
         *
         * 产出者还没跑过，说明节点表不是执行序：接受它就会读到未初始化的内存，产出一个看起来合理的
         * 模型。 */
        if (producer[in] != -1 && producer[in] >= static_cast<int32_t>(n)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (slots[in].elem_count != slots[out].elem_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }

    /* Allocation happens only after the whole graph is known to be well formed. Parameters go to the
     * persist leg, everything else to whichever leg the mode names, and gradients get their own
     * buffers because `exp`/`sigmoid`/`tanh`'s reverse bodies read `y` -- overwriting it in place
     * would destroy the value they need.
     *
     * 只有在整张图被确认合法之后才分配。参数进持久腿，其余按模式进对应的腿；梯度单独占缓冲，
     * 因为 `exp`/`sigmoid`/`tanh` 的反向体读的是 `y`——原地覆盖会毁掉它们需要的值。 */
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
    return INFR_OK;
}

/**
 * @brief [en] Address of a slot's forward buffer, or null for an out-of-range slot.
 * @brief [zh] 某槽前向缓冲的地址；槽 id 越界时为空。
 * @since 0.3.0
 */
void* infr_graph_slot_data(const infr_graph* graph, uint32_t slot) {
    if (graph == nullptr || slot >= graph->slot_count || slot >= INFR_GRAPH_MAX_SLOTS) {
        return nullptr;
    }
    return graph->data[slot];
}

/**
 * @brief [en] Address of a slot's gradient buffer, or null in `EVAL` or for an out-of-range slot.
 * @brief [zh] 某槽梯度缓冲的地址；`EVAL` 下或槽 id 越界时为空。
 * @since 0.3.0
 */
void* infr_graph_grad_data(const infr_graph* graph, uint32_t slot) {
    if (graph == nullptr || slot >= graph->slot_count || slot >= INFR_GRAPH_MAX_SLOTS) {
        return nullptr;
    }
    return graph->grad[slot];
}

/**
 * @brief [en] Run the nodes in order; dispatch is by name through the kernel registry.
 * @brief [zh] 按顺序执行节点；派发按名字走内核注册表。
 * @since 0.3.0
 */
infr_status infr_graph_forward(infr_graph* graph) {
    if (graph == nullptr || graph->slots == nullptr || graph->nodes == nullptr || graph->data[0] == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t n = 0U; n < graph->node_count; ++n) {
        const infr_graph_node& node = graph->nodes[n];
        const infr_kernel_desc* body = infr_kernel_find_best(node.op, INFR_DTYPE_F32, INFR_QUANT_NONE);
        if (body == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        const uint32_t in = node.inputs[0];
        const uint32_t out = node.outputs[0];
        const void* inputs[1] = {graph->data[in]};
        void* outputs[1] = {graph->data[out]};
        const infr_status status = body->fn(inputs, outputs, graph->slots[out].elem_count, nullptr);
        if (status != INFR_OK) {
            return status;
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] Propagate `grad[last]` backwards through the nodes and leave it in `grad[first]`.
 * @brief [zh] 把 `grad[last]` 沿节点表反向传播，最终留在 `grad[first]` 上。
 * @since 0.3.0
 */
infr_status infr_graph_backward(infr_graph* graph) {
    if (graph == nullptr || graph->slots == nullptr || graph->nodes == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (graph->mode == INFR_GRAPH_EVAL) {
        /* No gradient buffers were allocated, so there is nothing to write into. Returning
         * `INFR_ERR_UNSUPPORTED` says "this graph was not built for it", which is more useful than a
         * null-pointer surprise two calls later.
         *
         * 没有分配梯度缓冲，也就没有东西可写。返回 `INFR_ERR_UNSUPPORTED` 说的是"这张图不是为它
         * 建的"，比两次调用之后才空指针更有用。 */
        return INFR_ERR_UNSUPPORTED;
    }
    for (uint32_t remaining = graph->node_count; remaining > 0U; --remaining) {
        const infr_graph_node& node = graph->nodes[remaining - 1U];
        const reverse_of* row = find_reverse(node.op);
        if (row == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_kernel_desc* body = infr_kernel_find_best(row->grad_op, INFR_DTYPE_F32, INFR_QUANT_NONE);
        if (body == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        const uint32_t in = node.inputs[0];
        const uint32_t out = node.outputs[0];
        /* The reverse body reads the value the forward left behind -- `y` for the invertible
         * activations, `z` for relu -- and the incoming gradient, then writes the input's gradient.
         *
         * 反向体读前向留下的值（可逆激活读 `y`、relu 读 `z`）与上游梯度，写出输入的梯度。 */
        const void* inputs[2] = {row->reads_output ? graph->data[out] : graph->data[in], graph->grad[out]};
        void* outputs[1] = {graph->grad[in]};
        const infr_status status = body->fn(inputs, outputs, graph->slots[in].elem_count, nullptr);
        if (status != INFR_OK) {
            return status;
        }
    }
    return INFR_OK;
}
