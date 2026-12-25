// Conan::ImportStart
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>

#include "builtin_handlers_internal.hpp"
#include "graph_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file structure_ops.cpp
 *
 * @brief [en] Structure extension operators: `stateful_scan` (class B),
 *            `sparse_conditional` (class C) and `gather` (class D).
 * @brief [zh] 结构扩展算子：`stateful_scan`（B 类）、`sparse_conditional`（C
 * 类）与 `gather`（D 类）。
 *
 * @note [en] All three are composed rows: `stateful_scan` runs the recurrence
 *            `s_t = a * s_{t-1} + b * x_t` with the `mul` and `add` kernels
 * (two multiplies and one add per step) and keeps its scratch in the caller's
 * workspace; `sparse_conditional` picks the branch with the highest gate score
 * (ties go to the lower index) and copies it with the `copy` kernel; `gather`
 * reads a rank-2 f32 data slot through a rank-2 int32 coordinate slot and
 * copies each selected element with the `copy` kernel. None keeps hidden state,
 * and none writes anything for a branch, step or coordinate it did not select.
 * `gather`'s out-of-bounds policy is fixed: a coordinate pair outside the
 * data's `[rows, cols)` rectangle writes `0.0f` -- it neither clamps nor wraps.
 * @note [zh] 三行都是组合行：`stateful_scan` 用 `mul`、`add` 内核执行递推
 *            `s_t = a * s_{t-1} + b * x_t`（每步两次乘、一次加），临时缓冲放在
 *            调用方的工作区；`sparse_conditional` 取 gate
 * 分数最高的分支（相同则取较小下标）并用 `copy` 内核拷贝；`gather` 通过 rank-2
 * int32 坐标槽读取 rank-2 f32 数据槽，用 `copy` 内核逐个拷贝被选中的元素。
 * 三者都没有隐藏状态，也不为未选中的分支、未走的步或越界的坐标写任何东西（越界
 * 坐标按固定策略写 `0.0f`——既不钳位也不回绕）。
 * @since 0.1.0
 */

namespace infr_detail {

namespace {

bool shape_is_1d(const infr_shape& shape, uint32_t extent) { return shape.rank == 1U && shape.dims[0] == extent; }

bool shape_is_2d(const infr_shape& shape, uint32_t rows, uint32_t cols) {
    return shape.rank == 2U && shape.dims[0] == rows && shape.dims[1] == cols;
}

bool same_shape_as(const infr_shape& left, const infr_shape& right) {
    if (left.rank != right.rank) {
        return false;
    }
    for (uint32_t axis = 0U; axis < left.rank; ++axis) {
        if (left.dims[axis] != right.dims[axis]) {
            return false;
        }
    }
    return true;
}

} // namespace

infr_status builtin_validate_stateful_scan(const infr_graph_slot* slots, uint32_t slot_count,
                                           const infr_graph_node* node, const char** why) {
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 4U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
        if (node->inputs[i] >= slot_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    if (node->outputs[0] >= slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_dtype dtype = slot_dtype(slots[node->outputs[0]]);
    if (dtype != INFR_DTYPE_F32) {
        return INFR_ERR_UNSUPPORTED;
    }
    /* `infr_graph_init` already refuses a node whose operands and output differ in
     * dtype, so f32 is the only dtype question left for this row. */
    const infr_scan_params& scan = *static_cast<const infr_scan_params*>(node->params);
    if (scan.max_steps == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape x = slot_shape(slots[node->inputs[0]]);
    if (x.rank != 2U || x.dims[0] == 0U || x.dims[1] == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The declared bound is the artifact's own contract: a node that asks for
   * more steps than its descriptor allows is refused rather than silently
   * clamped. */
    if (x.dims[0] > scan.max_steps) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t steps = x.dims[0];
    const uint32_t state_size = x.dims[1];
    if (!shape_is_1d(slot_shape(slots[node->inputs[1]]), state_size) ||
        !shape_is_1d(slot_shape(slots[node->inputs[2]]), state_size) ||
        !shape_is_1d(slot_shape(slots[node->inputs[3]]), state_size)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!shape_is_2d(slot_shape(slots[node->outputs[0]]), steps, state_size)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status builtin_execute_stateful_scan(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                          uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const infr_scan_params& scan = *static_cast<const infr_scan_params*>(node->params);
    const infr_shape x_shape = slot_shape(graph->slots[node->inputs[0]]);
    const uint32_t steps = x_shape.dims[0];
    const uint32_t state_size = x_shape.dims[1];
    if (steps == 0U || state_size == 0U || steps > scan.max_steps) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    infr_status status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* multiply = find_kernel_body("mul", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* add = find_kernel_body("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (multiply == nullptr || add == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    infr_workspace local{};
    infr_workspace* workspace = borrow_workspace(graph, &local);
    const size_t mark = infr_workspace_mark(workspace);
    void* scratch_raw = nullptr;
    status =
        infr_workspace_alloc(workspace, static_cast<size_t>(state_size) * sizeof(float), alignof(float), &scratch_raw);
    if (status != INFR_OK) {
        return status;
    }
    auto* weighted = static_cast<float*>(scratch_raw);

    const auto* x = static_cast<const float*>(graph->data[node->inputs[0]]);
    const auto* a = static_cast<const float*>(graph->data[node->inputs[1]]);
    const auto* b = static_cast<const float*>(graph->data[node->inputs[2]]);
    const float* state = static_cast<const float*>(graph->data[node->inputs[3]]);
    auto* y = static_cast<float*>(graph->data[node->outputs[0]]);

    for (uint32_t step = 0U; step < steps; ++step) {
        const float* row_x = x + (static_cast<size_t>(step) * state_size);
        float* row_y = y + (static_cast<size_t>(step) * state_size);
        const void* state_inputs[2] = {state, a};
        const void* input_inputs[2] = {row_x, b};
        const void* add_inputs[2] = {weighted, row_y};
        void* weighted_outputs[1] = {weighted};
        void* row_outputs[1] = {row_y};
        status = multiply->fn(state_inputs, weighted_outputs, state_size, nullptr);
        if (status == INFR_OK) {
            status = multiply->fn(input_inputs, row_outputs, state_size, nullptr);
        }
        if (status == INFR_OK) {
            status = add->fn(add_inputs, row_outputs, state_size, nullptr);
        }
        if (status != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return status;
        }
        state = row_y;
    }
    return infr_workspace_release(workspace, mark);
}

infr_status builtin_validate_sparse_conditional(const infr_graph_slot* slots, uint32_t slot_count,
                                                const infr_graph_node* node, const char** why) {
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 3U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
        if (node->inputs[i] >= slot_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    if (node->outputs[0] >= slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_route_params& route = *static_cast<const infr_route_params*>(node->params);
    /* This version routes top-1 over exactly two branches; anything else is
   * declared unsupported rather than reinterpreted. */
    if (route.k != 1U) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (route.branches != 2U || route.branches != (node->input_count - 1U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_dtype dtype = slot_dtype(slots[node->outputs[0]]);
    if (dtype != INFR_DTYPE_F32) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (!shape_is_1d(slot_shape(slots[node->inputs[0]]), route.branches)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape output_shape = slot_shape(slots[node->outputs[0]]);
    if (!same_shape_as(slot_shape(slots[node->inputs[1]]), output_shape) ||
        !same_shape_as(slot_shape(slots[node->inputs[2]]), output_shape)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status builtin_execute_sparse_conditional(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                               uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const infr_route_params& route = *static_cast<const infr_route_params*>(node->params);
    /* The executor re-checks the declared shape: a parameter record mutated after
     * `infr_graph_init` must not pick a branch this row cannot describe. */
    if (route.k != 1U || route.branches != 2U) {
        return INFR_ERR_UNSUPPORTED;
    }
    const auto* gate = static_cast<const float*>(graph->data[node->inputs[0]]);
    /* Strict `>` keeps the lower branch index on a tie, so the answer does not
   * depend on how a sort would order equal scores. */
    const uint32_t chosen = (gate[1] > gate[0]) ? 1U : 0U;
    const uint32_t source = node->inputs[1U + chosen];
    const uint32_t target = node->outputs[0];
    const uint32_t count = slot_shape(graph->slots[target]).elem_count;

    infr_status status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* copy = find_kernel_body("copy", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (copy == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const void* copy_inputs[1] = {graph->data[source]};
    void* copy_outputs[1] = {graph->data[target]};
    return copy->fn(copy_inputs, copy_outputs, count, nullptr);
}

infr_status builtin_validate_gather(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why) {
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 2U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < 2U; ++i) {
        if (node->inputs[i] >= slot_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    if (node->outputs[0] >= slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Only fp32 is declared for this row; `infr_graph_init` already refuses a
     * node whose data operand and output disagree, so the output dtype is the
     * only fp32 question left. */
    if (slot_dtype(slots[node->outputs[0]]) != INFR_DTYPE_F32) {
        return INFR_ERR_UNSUPPORTED;
    }
    /* The coordinate operand is exempt from the one-dtype-per-node rule because
     * the row marks it as `index_operand`; its dtype and geometry are this
     * row's own check. */
    if (slot_dtype(slots[node->inputs[1]]) != INFR_DTYPE_I32) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape data = slot_shape(slots[node->inputs[0]]);
    if (data.rank != 2U || data.dims[0] == 0U || data.dims[1] == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape index = slot_shape(slots[node->inputs[1]]);
    if (index.rank != 2U || index.dims[0] == 0U || index.dims[1] != 2U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The output shape is static and comes from the graph: one float per
     * coordinate pair, never derived from the coordinate values. */
    if (!shape_is_1d(slot_shape(slots[node->outputs[0]]), index.dims[0])) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status builtin_execute_gather(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    if (graph == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 2U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The executor re-checks the declared geometry: a slot table mutated after
     * `infr_graph_init` must not read past the data rectangle. */
    const infr_shape data_shape = slot_shape(graph->slots[node->inputs[0]]);
    const infr_shape index_shape = slot_shape(graph->slots[node->inputs[1]]);
    if (data_shape.rank != 2U || data_shape.dims[0] == 0U || data_shape.dims[1] == 0U || index_shape.rank != 2U ||
        index_shape.dims[0] == 0U || index_shape.dims[1] != 2U ||
        !shape_is_1d(slot_shape(graph->slots[node->outputs[0]]), index_shape.dims[0]) ||
        slot_dtype(graph->slots[node->inputs[1]]) != INFR_DTYPE_I32) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t rows = data_shape.dims[0];
    const uint32_t cols = data_shape.dims[1];
    const uint32_t count = index_shape.dims[0];
    const auto* data = static_cast<const float*>(graph->data[node->inputs[0]]);
    const auto* coords = static_cast<const int32_t*>(graph->data[node->inputs[1]]);
    auto* y = static_cast<float*>(graph->data[node->outputs[0]]);

    infr_status status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* copy = find_kernel_body("copy", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (copy == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    for (uint32_t i = 0U; i < count; ++i) {
        const int32_t row = coords[2U * i];
        const int32_t col = coords[(2U * i) + 1U];
        const bool inside =
            (row >= 0) && (col >= 0) && (static_cast<uint32_t>(row) < rows) && (static_cast<uint32_t>(col) < cols);
        if (!inside) {
            /* Declared out-of-bounds policy: zero fill. It is a fixed rule of
             * this row, not a clamp and not a wrap: a pair outside the data
             * rectangle never reads a neighbouring element. */
            y[i] = 0.0F;
            continue;
        }
        const float* source = data + (static_cast<size_t>(row) * cols) + static_cast<size_t>(col);
        const void* copy_inputs[1] = {source};
        void* copy_outputs[1] = {&y[i]};
        status = copy->fn(copy_inputs, copy_outputs, 1U, nullptr);
        if (status != INFR_OK) {
            return status;
        }
    }
    return INFR_OK;
}

} // namespace infr_detail
