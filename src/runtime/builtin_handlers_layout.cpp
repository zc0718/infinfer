// Conan::ImportStart
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>

#include "builtin_handlers_internal.hpp"
#include "graph_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file builtin_handlers_layout.cpp
 *
 * @brief [en] Built-in handlers for layout and shape-preserving composed operators.
 * @brief [zh] 布局与保形组合算子的内置处理器。
 * @since 0.1.0
 */

namespace infr_detail {

static infr_status same_shape(const infr_shape& actual, const infr_shape& expected) {
    return shape_matches(actual, expected) ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_validate_slice(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                   const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 1U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    const infr_shape y_shape = slot_shape(slots[node->outputs[0]]);
    infr_shape expected{};
    if (infr_slice_output_shape(&x_shape, static_cast<const infr_slice_params*>(node->params), &expected) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return same_shape(y_shape, expected);
}

infr_status builtin_validate_transpose(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                       const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 1U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    infr_shape expected{};
    if (infr_transpose_output_shape(&x_shape, static_cast<const infr_transpose_params*>(node->params), &expected) !=
        INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return same_shape(slot_shape(slots[node->outputs[0]]), expected);
}

infr_status builtin_validate_mean(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 1U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!dtype_is_f32_f16_i8(slot_dtype(slots[node->outputs[0]]))) {
        return INFR_ERR_UNSUPPORTED;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    const infr_shape y_shape = slot_shape(slots[node->outputs[0]]);
    if (x_shape.rank != 4U || y_shape.rank != 4U || y_shape.dims[0] != 1U || y_shape.dims[1] != 1U ||
        y_shape.dims[2] != 1U || y_shape.dims[3] != x_shape.dims[3]) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status builtin_validate_pack(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count == 0U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const auto* stack = static_cast<const infr_pack_params*>(node->params);
    if (stack->values_count != node->input_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape part_shape = slot_shape(slots[node->inputs[0]]);
    if (part_shape.rank >= INFR_TENSOR_MAX_RANK || stack->axis > part_shape.rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 1U; i < node->input_count; ++i) {
        if (!shape_matches(slot_shape(slots[node->inputs[i]]), part_shape)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    const infr_shape y_shape = slot_shape(slots[node->outputs[0]]);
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
    return INFR_OK;
}

infr_status builtin_validate_pad(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                 const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 1U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!dtype_is_f32_f16_i8(slot_dtype(slots[node->outputs[0]]))) {
        return INFR_ERR_UNSUPPORTED;
    }
    infr_tensor shape_only{};
    shape_only.shape = slot_shape(slots[node->inputs[0]]);
    shape_only.dtype = slot_dtype(slots[node->inputs[0]]);
    infr_shape expected{};
    if (infr_pad_output_shape(&shape_only, static_cast<const infr_pad_params*>(node->params), &expected) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return same_shape(slot_shape(slots[node->outputs[0]]), expected);
}

infr_status builtin_validate_split(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                   const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 1U || node->output_count != 2U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const auto& split = *static_cast<const infr_split_params*>(node->params);
    const infr_graph_slot& whole = slots[node->inputs[0]];
    if (split.axis >= whole.shape.rank || (whole.shape.dims[split.axis] % 2U) != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t half = 0U; half < 2U; ++half) {
        const infr_graph_slot& part = slots[node->outputs[half]];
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
    return INFR_OK;
}

infr_status builtin_validate_softmax(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                     const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 1U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    const infr_shape y_shape = slot_shape(slots[node->outputs[0]]);
    if (x_shape.rank == 0U || static_cast<const infr_softmax_params*>(node->params)->axis >= x_shape.rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return same_shape(y_shape, x_shape);
}

infr_status builtin_validate_reshape(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                     const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 1U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_graph_slot& out_slot = slots[node->outputs[0]];
    if (out_slot.is_parameter != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape view_in = slot_shape(slots[node->inputs[0]]);
    const infr_shape view_out = slot_shape(out_slot);
    if (slot_dtype(out_slot) != slot_dtype(slots[node->inputs[0]]) || view_out.elem_count != view_in.elem_count ||
        !boundaries_align(view_in, view_out)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status builtin_execute_slice(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                  const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    return infr_slice_f32(&input_view, static_cast<const infr_slice_params*>(node->params), &output_view, scratch_ws);
}

infr_status builtin_execute_transpose(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                      uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    return infr_transpose_f32(&input_view, static_cast<const infr_transpose_params*>(node->params), &output_view,
                              scratch_ws);
}

infr_status builtin_execute_mean(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    return infr_mean_hw_f32(&input_view, &output_view, scratch_ws);
}

infr_status builtin_execute_pack(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const builtin_node_context ctx = builtin_context(graph, node);
    if (ctx.out_slot == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const auto* stack = static_cast<const infr_pack_params*>(node->params);
    const infr_kernel_desc* body = find_kernel_body("copy", ctx.dtype, INFR_QUANT_NONE);
    if (body == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const std::size_t width = infr_detail_dtype_size(ctx.dtype);
    const infr_shape part_shape = slot_shape(graph->slots[node->inputs[0]]);
    size_t outer = 1U;
    size_t inner = 1U;
    for (uint32_t a = 0U; a < part_shape.rank; ++a) {
        if (a < stack->axis) {
            outer *= part_shape.dims[a];
        } else {
            inner *= part_shape.dims[a];
        }
    }
    auto* destination = static_cast<unsigned char*>(graph->data[node->outputs[0]]);
    for (size_t o = 0U; o < outer; ++o) {
        for (uint32_t i = 0U; i < node->input_count; ++i) {
            const void* start[] = {
                static_cast<const unsigned char*>(graph->data[node->inputs[i]]) + (o * inner * width), nullptr};
            void* finish[] = {destination + (((o * node->input_count) + i) * inner * width)};
            const infr_status copied = body->fn(start, finish, static_cast<uint32_t>(inner), ctx.quant);
            if (copied != INFR_OK) {
                return copied;
            }
        }
    }
    return INFR_OK;
}

infr_status builtin_execute_pad(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const builtin_node_context ctx = builtin_context(graph, node);
    if (ctx.out_slot == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    const auto* pad_params = static_cast<const infr_pad_params*>(node->params);
    return ctx.dtype == INFR_DTYPE_I8 ? infr_pad_i8(&input_view, pad_params, &output_view)
                                      : infr_pad_f32(&input_view, pad_params, &output_view);
}

infr_status builtin_execute_split(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                  const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const auto& split = *static_cast<const infr_split_params*>(node->params);
    const infr_graph_slot& whole = graph->slots[node->inputs[0]];
    const auto* source = static_cast<const unsigned char*>(graph->data[node->inputs[0]]);
    const uint32_t rank = whole.shape.rank <= INFR_TENSOR_MAX_RANK ? whole.shape.rank : 0U;
    const uint32_t split_axis = (split.axis < rank && split.axis < INFR_TENSOR_MAX_RANK) ? split.axis : 0U;
    uint32_t before = 1U;
    for (uint32_t axis = 0U; axis < split_axis; ++axis) {
        before *= whole.shape.dims[axis];
    }
    const uint32_t half = whole.shape.dims[split_axis] / 2U;
    uint32_t after = 1U;
    for (uint32_t axis = split_axis + 1U; axis < rank; ++axis) {
        after *= whole.shape.dims[axis];
    }
    const size_t bytes = infr_detail_dtype_size(slot_dtype(graph->slots[node->inputs[0]]));
    for (uint32_t out_index = 0U; out_index < 2U; ++out_index) {
        auto* target = static_cast<unsigned char*>(graph->data[node->outputs[out_index]]);
        for (uint32_t outer = 0U; outer < before; ++outer) {
            const size_t from = ((static_cast<size_t>(outer) * whole.shape.dims[split_axis]) +
                                 (static_cast<size_t>(out_index) * half)) *
                                after;
            const size_t to = (static_cast<size_t>(outer) * half * after);
            auto* dst = target + (to * bytes);
            const auto* src = source + (from * bytes);
            const size_t run_bytes = static_cast<size_t>(half) * after * bytes;
            std::memcpy(dst, src, run_bytes); /* DevSkim: ignore DS121708 */
        }
    }
    return INFR_OK;
}

infr_status builtin_execute_softmax(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                    uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    return infr_softmax_f32(&input_view, static_cast<const infr_softmax_params*>(node->params), &output_view,
                            scratch_ws);
}

infr_status builtin_execute_reshape(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                    uint32_t scratch_bytes, const char** why) {
    (void)graph;
    (void)node;
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    return INFR_OK;
}

} // namespace infr_detail
