// Conan::ImportStart
#include <cstddef>
#include <cstdint>

#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>

#include "builtin_handlers_internal.hpp"
#include "graph_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file builtin_handlers_recurrent.cpp
 *
 * @brief [en] Built-in handlers for recurrent composed operators.
 * @brief [zh] 递推组合算子的内置处理器。
 * @since 0.1.0
 */

namespace infr_detail {

infr_status builtin_validate_lstm_fused(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                        const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 15U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_dtype out_dtype = slot_dtype(slots[node->outputs[0]]);
    if (out_dtype != INFR_DTYPE_F32 && out_dtype != INFR_DTYPE_F16) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (uint32_t index = 0U; index < node->input_count; ++index) {
        if (slot_dtype(slots[node->inputs[index]]) != out_dtype) {
            return INFR_ERR_UNSUPPORTED;
        }
    }
    const auto* fused = static_cast<const infr_lstm_fused_params*>(node->params);
    const infr_shape y_shape = slot_shape(slots[node->outputs[0]]);
    if (y_shape.rank != 3U || y_shape.dims[0] != 1U || y_shape.dims[1] != fused->timesteps ||
        y_shape.dims[2] != fused->hidden_size) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status builtin_validate_svdf(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count < 4U || node->output_count != 2U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (node->outputs[1] != node->inputs[3]) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return slot_dtype(slots[node->outputs[0]]) == INFR_DTYPE_F32 ? INFR_OK : INFR_ERR_UNSUPPORTED;
}

infr_status builtin_execute_lstm_fused(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                       uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    infr_tensor weight_views[12];
    for (uint32_t w = 0U; w < 12U; ++w) {
        const uint32_t slot = node->inputs[3U + w];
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

    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor hidden_view = slot_view(graph->slots[node->inputs[1]], graph->data[node->inputs[1]]);
    infr_tensor cell_view = slot_view(graph->slots[node->inputs[2]], graph->data[node->inputs[2]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    if (slot_dtype(graph->slots[out]) == INFR_DTYPE_F16) {
        return infr_lstm_fused_f16(&input_view, &hidden_view, &cell_view, &bundle,
                                   static_cast<const infr_lstm_fused_params*>(node->params), &output_view, scratch_ws);
    }
    return infr_lstm_fused_f32(&input_view, &hidden_view, &cell_view, &bundle,
                               static_cast<const infr_lstm_fused_params*>(node->params), &output_view, scratch_ws);
}

infr_status builtin_execute_svdf(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor feature_view = slot_view(graph->slots[node->inputs[1]], graph->data[node->inputs[1]]);
    infr_tensor time_view = slot_view(graph->slots[node->inputs[2]], graph->data[node->inputs[2]]);
    infr_tensor state_view = slot_view(graph->slots[node->inputs[3]], graph->data[node->inputs[3]]);
    const float* bias = node->input_count > 4U ? static_cast<const float*>(graph->data[node->inputs[4]]) : nullptr;
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    return infr_svdf_f32(&input_view, &feature_view, &time_view, bias, &state_view,
                         static_cast<const infr_svdf_params*>(node->params), &output_view, scratch_ws);
}

} // namespace infr_detail
