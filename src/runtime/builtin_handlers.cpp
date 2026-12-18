// Conan::ImportStart
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>

#include "builtin_handlers_internal.hpp"
#include "graph_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file builtin_handlers.cpp
 *
 * @brief [en] Built-in operator handlers: geometry checks and execution bodies kept out of
 * the executor's translation unit.
 * @brief [zh] 内置算子处理器：几何校验与执行体，放在执行器编译单元之外。
 * @since 0.1.0
 *
 * @note [en] The handler table stays in `graph_exec.cpp` so the name vocabulary stays
 * visible to the dispatch audit; these callbacks are the bodies the table points at.
 * `infr_tensor` views are built here, which keeps the executor's static stack frame
 * budget free for dispatch and lets each handler family be accounted for on its own.
 * @note [zh] 处理器表仍留在 `graph_exec.cpp`，让派发审计能看到名字词表；这里的回调是
 * 表中指针指向的函数体。`infr_tensor` 视图在这里构造，既让执行器的静态栈帧预算留给
 * 派发本身，也让每个处理器族能单独核算。
 */

namespace infr_detail {

infr_status builtin_max_pool2d_validate(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                        const char** why) {
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 1U || node->output_count != 1U ||
        node->inputs[0] >= slot_count || node->outputs[0] >= slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    infr_shape expected{};
    if (infr_max_pool2d_output_shape(static_cast<const infr_pool_params*>(node->params), &x_shape, &expected) !=
        INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return shape_matches(slot_shape(slots[node->outputs[0]]), expected) ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_max_pool2d_execute(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                       uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = graph->workspace;
    if (scratch_ws == nullptr) {
        (void)infr_workspace_init(&empty_workspace, nullptr, 0U);
        scratch_ws = &empty_workspace;
    }
    return infr_max_pool2d_f32(&input_view, static_cast<const infr_pool_params*>(node->params), &output_view,
                               scratch_ws);
}

infr_status builtin_resize_validate(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why) {
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 1U || node->output_count != 1U ||
        node->inputs[0] >= slot_count || node->outputs[0] >= slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    const infr_dtype dtype = slot_dtype(slots[out]);
    if (infr_detail_dtype_is_float(dtype) == 0 && dtype != INFR_DTYPE_I8) {
        return INFR_ERR_UNSUPPORTED;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    infr_shape expected{};
    if (infr_resize_output_shape(&x_shape, static_cast<const infr_resize_params*>(node->params), &expected) !=
        INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return shape_matches(slot_shape(slots[out]), expected) ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_resize_execute(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    const infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    return infr_resize_f32(&input_view, static_cast<const infr_resize_params*>(node->params), &output_view);
}

infr_status builtin_shape_validate(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                   const char** why) {
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 1U || node->output_count != 1U || node->inputs[0] >= slot_count ||
        node->outputs[0] >= slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    const infr_shape y_shape = slot_shape(slots[out]);
    if (slot_dtype(slots[out]) != INFR_DTYPE_I32 || y_shape.rank != 1U || y_shape.dims[0] != x_shape.rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status builtin_shape_execute(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                  const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const infr_shape x_shape = slot_shape(graph->slots[node->inputs[0]]);
    auto* dims = static_cast<int32_t*>(graph->data[node->outputs[0]]);
    for (uint32_t a = 0U; a < x_shape.rank; ++a) {
        dims[a] = static_cast<int32_t>(x_shape.dims[a]);
    }
    return INFR_OK;
}

} // namespace infr_detail
