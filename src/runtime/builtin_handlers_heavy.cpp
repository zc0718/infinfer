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
 * @file builtin_handlers_heavy.cpp
 *
 * @brief [en] Built-in handlers for variadic, convolutional and structured composed operators.
 * @brief [zh] 变长、卷积与结构化组合算子的内置处理器。
 * @since 0.1.0
 */

namespace infr_detail {

static infr_status same_shape_heavy(const infr_shape& actual, const infr_shape& expected) {
    return shape_matches(actual, expected) ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_validate_concat(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count < 2U || node->input_count > 8U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const auto* join = static_cast<const infr_concat_params*>(node->params);
    if (join->input_count != node->input_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_shape shapes[8] = {};
    const infr_shape* shape_views[8] = {};
    for (uint32_t i = 0U; i < node->input_count; ++i) {
        shapes[i] = slot_shape(slots[node->inputs[i]]);
        shape_views[i] = &shapes[i];
    }
    infr_shape expected{};
    if (concat_output_shape_from_shapes(shape_views, join, &expected) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return same_shape_heavy(slot_shape(slots[node->outputs[0]]), expected);
}

infr_status builtin_validate_transpose_conv(const infr_graph_slot* slots, uint32_t slot_count,
                                            const infr_graph_node* node, const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count < 2U || node->input_count > 3U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    infr_shape expected{};
    if (infr_conv_transpose_output_shape(static_cast<const infr_conv_transpose_params*>(node->params), &x_shape,
                                         &expected) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return same_shape_heavy(slot_shape(slots[node->outputs[0]]), expected);
}

infr_status builtin_validate_embedding(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                       const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 2U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!dtype_is_f32_f16_i8(slot_dtype(slots[node->outputs[0]]))) {
        return INFR_ERR_UNSUPPORTED;
    }
    const auto* gather = static_cast<const infr_embedding_params*>(node->params);
    const infr_graph_slot& table_slot = slots[node->inputs[0]];
    const infr_graph_slot& index_slot = slots[node->inputs[1]];
    if (slot_dtype(index_slot) != INFR_DTYPE_I32 || index_slot.elem_count != gather->tokens) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_shape expected{};
    const infr_shape table_shape = slot_shape(table_slot);
    if (infr_embedding_output_shape(&table_shape, gather, &expected) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return same_shape_heavy(slot_shape(slots[node->outputs[0]]), expected);
}

infr_status builtin_validate_matmul(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 2U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!dtype_is_f32_f16_i8(slot_dtype(slots[node->outputs[0]]))) {
        return INFR_ERR_UNSUPPORTED;
    }
    const infr_shape a_shape = slot_shape(slots[node->inputs[0]]);
    const infr_shape b_shape = slot_shape(slots[node->inputs[1]]);
    infr_shape expected{};
    if (infr_matmul_output_shape(&a_shape, &b_shape, static_cast<const infr_matmul_params*>(node->params), &expected) !=
        INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return same_shape_heavy(slot_shape(slots[node->outputs[0]]), expected);
}

infr_status builtin_validate_rope(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 3U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!dtype_is_f32_f16_i8(slot_dtype(slots[node->outputs[0]]))) {
        return INFR_ERR_UNSUPPORTED;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    const infr_shape y_shape = slot_shape(slots[node->outputs[0]]);
    if (x_shape.rank == 0U || y_shape.rank != x_shape.rank || y_shape.elem_count != x_shape.elem_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t a = 0U; a < x_shape.rank; ++a) {
        if (y_shape.dims[a] != x_shape.dims[a]) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    return INFR_OK;
}

infr_status builtin_validate_rms_norm(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                      const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 2U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_dtype rms_dtype = slot_dtype(slots[node->inputs[0]]);
    if (infr_detail_dtype_is_float(rms_dtype) == 0 && rms_dtype != INFR_DTYPE_I8) {
        return INFR_ERR_UNSUPPORTED;
    }
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    const infr_shape y_shape = slot_shape(slots[node->outputs[0]]);
    if (y_shape.rank != x_shape.rank || y_shape.elem_count != x_shape.elem_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t a = 0U; a < x_shape.rank; ++a) {
        if (y_shape.dims[a] != x_shape.dims[a]) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    return INFR_OK;
}

infr_status builtin_validate_layer_norm(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                        const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count < 2U || node->input_count > 3U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape ln_shape = slot_shape(slots[node->inputs[0]]);
    const auto* ln_params = static_cast<const infr_layer_norm_params*>(node->params);
    if (ln_params->axis >= ln_shape.rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < node->input_count; ++i) {
        const infr_dtype operand_dtype = slot_dtype(slots[node->inputs[i]]);
        if (infr_detail_dtype_is_float(operand_dtype) == 0 && operand_dtype != INFR_DTYPE_I8) {
            return INFR_ERR_UNSUPPORTED;
        }
    }
    const infr_shape ln_out = slot_shape(slots[node->outputs[0]]);
    if (ln_out.rank != ln_shape.rank || ln_out.elem_count != ln_shape.elem_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t a = 0U; a < ln_shape.rank; ++a) {
        if (ln_out.dims[a] != ln_shape.dims[a]) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    return INFR_OK;
}

infr_status builtin_validate_attention(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                       const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 3U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_dtype attn_dtype = slot_dtype(slots[node->inputs[0]]);
    if (infr_detail_dtype_is_float(attn_dtype) == 0 && attn_dtype != INFR_DTYPE_I8) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
        if (slot_shape(slots[node->inputs[i]]).rank != 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    return slot_shape(slots[node->outputs[0]]).rank == 3U ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_validate_attention_cache(const infr_graph_slot* slots, uint32_t slot_count,
                                             const infr_graph_node* node, const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count != 5U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_dtype cache_dtype = slot_dtype(slots[node->inputs[0]]);
    if (infr_detail_dtype_is_float(cache_dtype) == 0 && cache_dtype != INFR_DTYPE_I8) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (uint32_t i = 0U; i < 5U; ++i) {
        if (slot_shape(slots[node->inputs[i]]).rank != 3U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    return slot_shape(slots[node->outputs[0]]).rank == 3U ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_validate_dequantize_i4(const infr_graph_slot* slots, uint32_t slot_count,
                                           const infr_graph_node* node, const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 2U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    const infr_shape packed_shape = slot_shape(slots[node->inputs[0]]);
    const infr_shape table_shape = slot_shape(slots[node->inputs[1]]);
    const infr_shape out_shape = slot_shape(slots[out]);
    if (slot_dtype(slots[node->inputs[0]]) != INFR_DTYPE_I8 || slot_dtype(slots[node->inputs[1]]) != INFR_DTYPE_F32 ||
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
    return INFR_OK;
}

infr_status builtin_validate_fc_i4(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                   const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 3U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    if (slot_dtype(slots[node->inputs[0]]) != INFR_DTYPE_I8 || slot_dtype(slots[node->inputs[1]]) != INFR_DTYPE_F32 ||
        slot_dtype(slots[node->inputs[2]]) != INFR_DTYPE_F32 || slot_dtype(slots[out]) != INFR_DTYPE_F32) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_graph_slot& xs = slots[node->inputs[1]];
    const infr_graph_slot& ys = slots[out];
    const uint64_t weight_values = (uint64_t)ys.cols * (uint64_t)xs.cols;
    if (xs.rows == 0U || xs.cols == 0U || ys.rows != xs.rows || ys.cols == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (weight_values == 0U || weight_values > 0xFFFFFFFFULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (slot_shape(slots[node->inputs[0]]).elem_count * 2U != (uint32_t)weight_values) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (slots[node->inputs[2]].elem_count == 0U || (weight_values % slots[node->inputs[2]].elem_count) != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t group = (uint32_t)(weight_values / slots[node->inputs[2]].elem_count);
    return group != 0U && (xs.cols % group) == 0U ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_execute_concat(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    infr_tensor tensor_storage[8] = {};
    const infr_tensor* views[8] = {};
    for (uint32_t i = 0U; i < node->input_count; ++i) {
        tensor_storage[i] = slot_view(graph->slots[node->inputs[i]], graph->data[node->inputs[i]]);
        views[i] = &tensor_storage[i];
    }
    const uint32_t out = node->outputs[0];
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    return infr_concat_f32(views, static_cast<const infr_concat_params*>(node->params), &output_view, scratch_ws);
}

infr_status builtin_execute_transpose_conv(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                           uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    if (node->params == nullptr || node->input_count < 2U || node->input_count > 3U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor filter_view = slot_view(graph->slots[node->inputs[1]], graph->data[node->inputs[1]]);
    const void* bias = node->input_count == 3U ? graph->data[node->inputs[2]] : nullptr;
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    if (slot_dtype(graph->slots[out]) == INFR_DTYPE_I8) {
        return infr_conv_transpose_i8(&input_view, &filter_view, static_cast<const int32_t*>(bias),
                                      static_cast<const infr_conv_transpose_params*>(node->params), &output_view,
                                      scratch_ws);
    }
    return infr_conv_transpose_f32(&input_view, &filter_view, static_cast<const float*>(bias),
                                   static_cast<const infr_conv_transpose_params*>(node->params), &output_view,
                                   scratch_ws);
}

infr_status builtin_execute_embedding(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                      uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor table_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    const auto* tokens = static_cast<const int32_t*>(graph->data[node->inputs[1]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    return infr_embedding_f32(&table_view, tokens, static_cast<const infr_embedding_params*>(node->params),
                              &output_view);
}

infr_status builtin_execute_matmul(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor a_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor b_view = slot_view(graph->slots[node->inputs[1]], graph->data[node->inputs[1]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    return infr_matmul_f32(&a_view, &b_view, static_cast<const infr_matmul_params*>(node->params), &output_view,
                           scratch_ws);
}

infr_status builtin_execute_rope(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_tensor input_view = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor cos_view = slot_view(graph->slots[node->inputs[1]], graph->data[node->inputs[1]]);
    infr_tensor sin_view = slot_view(graph->slots[node->inputs[2]], graph->data[node->inputs[2]]);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    return infr_rope_f32(&input_view, &cos_view, &sin_view, static_cast<const infr_rope_params*>(node->params),
                         &output_view, scratch_ws);
}

infr_status builtin_execute_structured(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                       uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t out = node->outputs[0];
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    infr_tensor output_view = slot_view(graph->slots[out], graph->data[out]);
    infr_tensor first = slot_view(graph->slots[node->inputs[0]], graph->data[node->inputs[0]]);
    infr_tensor second = slot_view(graph->slots[node->inputs[1]], graph->data[node->inputs[1]]);
    if (same_name(node->op, "rms_norm")) {
        return infr_rms_norm_f32(&first, &second, static_cast<const infr_rms_norm_params*>(node->params), &output_view,
                                 scratch_ws);
    }
    if (same_name(node->op, "layer_norm")) {
        infr_tensor third{};
        const infr_tensor* bias_view = nullptr;
        if (node->input_count == 3U) {
            third = slot_view(graph->slots[node->inputs[2]], graph->data[node->inputs[2]]);
            bias_view = &third;
        }
        return infr_layer_norm_f32(&first, &second, bias_view, static_cast<const infr_layer_norm_params*>(node->params),
                                   &output_view);
    }
    infr_tensor third = slot_view(graph->slots[node->inputs[2]], graph->data[node->inputs[2]]);
    if (same_name(node->op, "attention")) {
        return infr_attention_f32(&first, &second, &third, static_cast<const infr_attention_params*>(node->params),
                                  &output_view, scratch_ws);
    }
    infr_tensor key_cache = slot_view(graph->slots[node->inputs[3]], graph->data[node->inputs[3]]);
    infr_tensor value_cache = slot_view(graph->slots[node->inputs[4]], graph->data[node->inputs[4]]);
    return infr_attention_cache_f32(&first, &second, &third, &key_cache, &value_cache,
                                    static_cast<const infr_attention_cache_params*>(node->params), &output_view,
                                    scratch_ws);
}

infr_status builtin_execute_dequantize_i4(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                          uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const uint32_t n = static_cast<uint32_t>(slot_shape(graph->slots[node->outputs[0]]).elem_count);
    const uint32_t groups = static_cast<uint32_t>(slot_shape(graph->slots[node->inputs[1]]).elem_count);
    const uint32_t group_size = n / groups;
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_GROUP;
    quant.channel_count = group_size;
    quant.channel_scales = static_cast<const float*>(graph->data[node->inputs[1]]);
    const infr_status init = infr_kernel_init();
    if (init != INFR_OK) {
        return init;
    }
    const infr_kernel_desc* body = infr_kernel_find_best("dequantize_i4", INFR_DTYPE_I8, INFR_QUANT_PER_GROUP);
    if (body == nullptr || body->fn == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    const void* inputs_one[1] = {graph->data[node->inputs[0]]};
    void* outputs_one[1] = {graph->data[node->outputs[0]]};
    infr_group_size_params group_params{};
    group_params.group_size = group_size;
    infr_kernel_params params{};
    params.bytes = &group_params;
    params.size = sizeof(group_params);
    params.abi_version = INFR_KERNEL_PARAMS_ABI_VERSION;
    return infr_kernel_execute(body, &params, inputs_one, outputs_one, n, &quant);
}

infr_status builtin_execute_fc_i4(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                  const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const infr_graph_slot& xs = graph->slots[node->inputs[1]];
    const infr_graph_slot& ss = graph->slots[node->inputs[2]];
    const uint32_t out = node->outputs[0];
    const infr_graph_slot& out_slot = graph->slots[out];
    const uint32_t k = xs.cols;
    const uint32_t n = out_slot.cols;
    const uint32_t rows = xs.rows;
    const uint32_t weight_values = n * k;
    const uint32_t group = weight_values / ss.elem_count;
    const uint32_t scales_per_row = k / group;
    const infr_status init = infr_kernel_init();
    if (init != INFR_OK) {
        return init;
    }
    const infr_kernel_desc* body = infr_kernel_find_best("fc_i4", INFR_DTYPE_I8, INFR_QUANT_PER_GROUP);
    const uint8_t* packed = static_cast<const uint8_t*>(graph->data[node->inputs[0]]);
    const float* xf = static_cast<const float*>(graph->data[node->inputs[1]]);
    const float* sc = static_cast<const float*>(graph->data[node->inputs[2]]);
    float* yf = static_cast<float*>(graph->data[out]);
    infr_quant quant{};
    if (body == nullptr || body->fn == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    quant.kind = INFR_QUANT_PER_GROUP;
    quant.channel_count = group;
    infr_group_size_params group_params{};
    group_params.group_size = group;
    infr_kernel_params params{};
    params.bytes = &group_params;
    params.size = sizeof(group_params);
    params.abi_version = INFR_KERNEL_PARAMS_ABI_VERSION;
    for (uint32_t b = 0U; b < rows; ++b) {
        for (uint32_t o = 0U; o < n; ++o) {
            const void* ins[2] = {packed + ((size_t)o * (k / 2U)), xf + ((size_t)b * k)};
            void* outs[1] = {yf + ((size_t)b * n) + o};
            quant.channel_scales = sc + ((size_t)o * scales_per_row);
            const infr_status fused = infr_kernel_execute(body, &params, ins, outs, k, &quant);
            if (fused != INFR_OK) {
                return fused;
            }
        }
    }
    return INFR_OK;
}

} // namespace infr_detail
