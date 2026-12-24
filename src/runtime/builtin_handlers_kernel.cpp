// Conan::ImportStart
#include <cstddef>
#include <cstdint>
#include <limits>

#include <infinfer/runtime/backend.h>
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>

#include "builtin_handlers_internal.hpp"
#include "graph_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file builtin_handlers_kernel.cpp
 *
 * @brief [en] Built-in handlers for kernel-backed, reduction, fully-connected and convolution
 * operators.
 * @brief [zh] 内核支撑、归约、全连接与卷积算子的内置处理器。
 * @since 0.1.0
 *
 * @note [en] These bodies keep the executor's translation unit free of op-specific branches; the
 * table in `graph_exec.cpp` still owns the operator-name vocabulary and dispatch.
 * @note [zh] 这些函数体让执行器编译单元不再出现逐算子分支；`graph_exec.cpp` 的表仍拥有算子名词表与
 * 派发。
 */

namespace infr_detail {

static infr_status generic_kernel_validate(const infr_graph_slot* slots, uint32_t slot_count,
                                           const infr_graph_node* node, const char** why) {
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count == 0U || node->output_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (node->inputs[0] >= slot_count || node->outputs[0] >= slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return slots[node->inputs[0]].elem_count == slots[node->outputs[0]].elem_count ? INFR_OK
                                                                                   : INFR_ERR_INVALID_ARGUMENT;
}

static infr_status generic_kernel_execute(infr_graph* graph, const infr_graph_node* node, bool reduce) {
    const builtin_node_context ctx = builtin_context(graph, node);
    if (ctx.row == nullptr || ctx.out_slot == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t out = node->outputs[0];
    const infr_graph_slot& out_slot = *ctx.out_slot;
    const infr_quant_kind body_kind =
        (ctx.mixed && ctx.quant_kind == INFR_QUANT_PER_CHANNEL) ? INFR_QUANT_PER_TENSOR : ctx.quant_kind;
    const infr_kernel_desc* body = find_kernel_body(node->op, ctx.dtype, body_kind);
    if (body == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    const void* inputs[2] = {graph->data[node->inputs[0]],
                             node->input_count == 2U ? graph->data[node->inputs[1]] : nullptr};
    void* outputs[1] = {graph->data[out]};
    const uint32_t count = reduce ? graph->slots[node->inputs[0]].elem_count : out_slot.elem_count;
    if (ctx.mixed && ctx.quant != nullptr && ctx.quant->kind == INFR_QUANT_PER_CHANNEL) {
        const uint32_t channels = ctx.quant->channel_count;
        const infr_dtype in_dtype = slot_dtype(graph->slots[node->inputs[0]]);
        const infr_dtype out_dtype = slot_dtype(out_slot);
        if (channels == 0U || ctx.quant->channel_scales == nullptr || (count % channels) != 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const uint32_t slice = count / channels;
        const auto* source = static_cast<const unsigned char*>(inputs[0]);
        auto* destination = static_cast<unsigned char*>(outputs[0]);
        for (uint32_t channel = 0U; channel < channels; ++channel) {
            infr_quant one = *ctx.quant;
            one.kind = INFR_QUANT_PER_TENSOR;
            one.scale = ctx.quant->channel_scales[channel];
            if (ctx.quant->channel_zero_points != nullptr) {
                one.zero_point = ctx.quant->channel_zero_points[channel];
            }
            one.channel_scales = nullptr;
            one.channel_zero_points = nullptr;
            one.channel_count = 1U;
            const void* slice_in[2] = {
                source + (static_cast<std::size_t>(channel) * slice * infr_detail_dtype_size(in_dtype)), nullptr};
            void* slice_out[1] = {destination +
                                  (static_cast<std::size_t>(channel) * slice * infr_detail_dtype_size(out_dtype))};
            const infr_status status = body->fn(slice_in, slice_out, slice, &one);
            if (status != INFR_OK) {
                return status;
            }
        }
        return INFR_OK;
    }
    return body->fn(inputs, outputs, count, ctx.quant);
}

infr_status builtin_validate_generic(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                     const char** why) {
    return generic_kernel_validate(slots, slot_count, node, why);
}

infr_status builtin_validate_binary(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why) {
    const infr_status base = generic_kernel_validate(slots, slot_count, node, why);
    if (base != INFR_OK) {
        return base;
    }
    if (node->input_count < 2U || node->inputs[1] >= slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return slots[node->inputs[1]].elem_count == slots[node->inputs[0]].elem_count ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_validate_reduce(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->outputs == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return slots[node->outputs[0]].elem_count == 1U ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
}

infr_status builtin_validate_lut(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                 const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 2U || node->output_count != 1U || node->params != nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (slot_dtype(slots[node->inputs[0]]) != INFR_DTYPE_I8 || slot_dtype(slots[node->inputs[1]]) != INFR_DTYPE_I8 ||
        slot_dtype(slots[node->outputs[0]]) != INFR_DTYPE_I8) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (slots[node->inputs[1]].elem_count != 256U ||
        slots[node->outputs[0]].elem_count != slots[node->inputs[0]].elem_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status builtin_validate_activation(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                        const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count != 1U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_dtype activation_dtype = slot_dtype(slots[node->inputs[0]]);
    if (activation_dtype != INFR_DTYPE_F32 && activation_dtype != INFR_DTYPE_I8) {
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

infr_status builtin_validate_fc(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->inputs == nullptr || node->outputs == nullptr ||
        node->input_count < 2U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    const infr_graph_slot& x = slots[node->inputs[0]];
    const infr_graph_slot& w = slots[node->inputs[1]];
    const infr_graph_slot& y = slots[out];
    if (x.rows == 0U || x.cols == 0U || w.rows == 0U || w.cols == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (x.cols != w.cols || y.rows != x.rows || y.cols != w.rows) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (node->input_count == 3U) {
        const infr_dtype out_dtype = slot_dtype(slots[out]);
        const infr_dtype bias_dtype = slot_dtype(slots[node->inputs[2]]);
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
        if (slots[node->inputs[2]].elem_count != y.cols) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    return INFR_OK;
}

infr_status builtin_validate_conv(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why) {
    (void)slot_count;
    (void)why;
    if (slots == nullptr || node == nullptr || node->params == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || node->input_count < 2U || node->input_count > 3U || node->output_count != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    const infr_shape x_shape = slot_shape(slots[node->inputs[0]]);
    infr_shape expected{};
    if (infr_conv2d_output_shape(static_cast<const infr_conv2d_params*>(node->params), &x_shape, &expected) !=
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
    return INFR_OK;
}

infr_status builtin_execute_activation(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                       uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const builtin_node_context ctx = builtin_context(graph, node);
    if (ctx.out_slot == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t out = node->outputs[0];
    const infr_graph_slot& out_slot = *ctx.out_slot;
    const bool hard = same_name(node->op, "hard_swish");
    if (ctx.dtype == INFR_DTYPE_I8) {
        const infr_quant* in_quant = &graph->slots[node->inputs[0]].quant;
        const infr_act_i8_fn body = infr_activation_i8(hard ? INFR_ACT_HARD_SWISH : INFR_ACT_RELU6);
        if (ctx.quant == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (in_quant->kind != ctx.quant->kind || in_quant->scale != ctx.quant->scale ||
            in_quant->zero_point != ctx.quant->zero_point) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (body == nullptr) {
            return INFR_ERR_NOT_IMPLEMENTED;
        }
        return body(static_cast<const int8_t*>(graph->data[node->inputs[0]]), static_cast<int8_t*>(graph->data[out]),
                    out_slot.elem_count, ctx.quant);
    }
    const infr_kernel_desc* relu_body = find_kernel_body("relu", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* min_body = find_kernel_body("minimum", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* shift_body = hard ? find_kernel_body("shift", INFR_DTYPE_F32, INFR_QUANT_NONE) : nullptr;
    const infr_kernel_desc* scale_body = hard ? find_kernel_body("scale", INFR_DTYPE_F32, INFR_QUANT_NONE) : nullptr;
    const infr_kernel_desc* mul_body = hard ? find_kernel_body("mul", INFR_DTYPE_F32, INFR_QUANT_NONE) : nullptr;
    if (relu_body == nullptr || min_body == nullptr ||
        (hard && (shift_body == nullptr || scale_body == nullptr || mul_body == nullptr))) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const uint32_t n = out_slot.elem_count;
    infr_workspace empty_workspace{};
    infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
    const size_t activ_mark = infr_workspace_mark(scratch_ws);
    void* six_raw = nullptr;
    void* factor_raw = nullptr;
    infr_status active =
        infr_workspace_alloc(scratch_ws, static_cast<size_t>(n) * sizeof(float), alignof(float), &six_raw);
    if (active == INFR_OK && hard) {
        active = infr_workspace_alloc(scratch_ws, static_cast<size_t>(n) * sizeof(float), alignof(float), &factor_raw);
    }
    if (active != INFR_OK) {
        (void)infr_workspace_release(scratch_ws, activ_mark);
        return active;
    }
    auto* six = static_cast<float*>(six_raw);
    for (uint32_t i = 0U; i < n; ++i) {
        six[i] = 6.0F;
    }
    const float* x = as_floats(graph->data[node->inputs[0]]);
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
    const infr_status activ_released = infr_workspace_release(scratch_ws, activ_mark);
    return active == INFR_OK ? activ_released : active;
}

infr_status builtin_execute_generic(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                    uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    return generic_kernel_execute(graph, node, false);
}

infr_status builtin_execute_reduce(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    return generic_kernel_execute(graph, node, true);
}

infr_status builtin_execute_i8_binary(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                      uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const builtin_node_context ctx = builtin_context(graph, node);
    if (ctx.out_slot == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (ctx.dtype != INFR_DTYPE_I8) {
        return generic_kernel_execute(graph, node, false);
    }
    if (node->input_count != 2U) {
        return INFR_ERR_UNSUPPORTED;
    }
    const infr_graph_slot& out_slot = *ctx.out_slot;
    const infr_quant* qa = &graph->slots[node->inputs[0]].quant;
    const infr_quant* qb = &graph->slots[node->inputs[1]].quant;
    const infr_quant* qy = &out_slot.quant;
    if (qa->kind != INFR_QUANT_PER_TENSOR || qb->kind != INFR_QUANT_PER_TENSOR || qy->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    const auto* a = static_cast<const int8_t*>(graph->data[node->inputs[0]]);
    const auto* b = static_cast<const int8_t*>(graph->data[node->inputs[1]]);
    auto* y = static_cast<int8_t*>(graph->data[node->outputs[0]]);
    const uint32_t count = out_slot.elem_count;
    if (same_name(node->op, "mul")) {
        return infr_mul_i8_requant(a, b, y, count, qa, qb, qy);
    }
    if (same_name(node->op, "sub")) {
        return infr_sub_i8_requant(a, b, y, count, qa, qb, qy);
    }
    return infr_add_i8_requant(a, b, y, count, qa, qb, qy);
}

infr_status builtin_execute_i8_scale(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                     uint32_t scratch_bytes, const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const builtin_node_context ctx = builtin_context(graph, node);
    if (ctx.out_slot == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (ctx.dtype != INFR_DTYPE_I8) {
        return generic_kernel_execute(graph, node, false);
    }
    if (node->input_count != 2U || graph->slots[node->inputs[1]].elem_count != 1U ||
        slot_dtype(graph->slots[node->inputs[0]]) != INFR_DTYPE_I8 ||
        slot_dtype(graph->slots[node->inputs[1]]) != INFR_DTYPE_I8) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const int8_t factor = *static_cast<const int8_t*>(graph->data[node->inputs[1]]);
    return infr_scale_i8_requant(static_cast<const int8_t*>(graph->data[node->inputs[0]]), factor,
                                 static_cast<int8_t*>(graph->data[node->outputs[0]]), ctx.out_slot->elem_count,
                                 &graph->slots[node->inputs[0]].quant, &graph->slots[node->inputs[1]].quant,
                                 &ctx.out_slot->quant);
}

infr_status builtin_execute_conv(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why) {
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
    const infr_dtype out_dtype = slot_dtype(graph->slots[out]);
    if (out_dtype == INFR_DTYPE_I8) {
        return infr_conv2d_i8(&input_view, &filter_view, static_cast<const int32_t*>(bias),
                              static_cast<const infr_conv2d_params*>(node->params), &output_view, scratch_ws);
    }
    return infr_conv2d_f32(&input_view, &filter_view, static_cast<const float*>(bias),
                           static_cast<const infr_conv2d_params*>(node->params), &output_view, scratch_ws);
}

infr_status builtin_execute_fc(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                               const char** why) {
    (void)scratch;
    (void)scratch_bytes;
    (void)why;
    const builtin_node_context ctx = builtin_context(graph, node);
    if (ctx.out_slot == nullptr || ctx.row == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t out = node->outputs[0];
    const infr_quant* quant = ctx.quant;
    const infr_dtype dtype = ctx.dtype;
    const infr_quant_kind quant_kind = ctx.quant_kind;
    const bool mixed = ctx.mixed;
    const infr_graph_slot& out_slot = *ctx.out_slot;
    const infr_kernel_desc* body = find_kernel_body("fc", dtype, quant_kind);
    if (body == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    const infr_graph_slot& xs = graph->slots[node->inputs[0]];
    const infr_graph_slot& ys = out_slot;
    if (dtype == INFR_DTYPE_I8) {
        const auto* xi = static_cast<const std::int8_t*>(graph->data[node->inputs[0]]);
        const auto* wi = static_cast<const std::int8_t*>(graph->data[node->inputs[1]]);
        auto* yi = static_cast<std::int8_t*>(graph->data[out]);
        const infr_graph_slot& weight_slot = graph->slots[node->inputs[1]];
        if (xs.quant.kind != INFR_QUANT_PER_TENSOR || weight_slot.quant.kind != INFR_QUANT_PER_TENSOR ||
            out_slot.quant.kind != INFR_QUANT_PER_TENSOR || !(xs.quant.scale > 0.0F) ||
            !(weight_slot.quant.scale > 0.0F) || !(out_slot.quant.scale > 0.0F)) {
            return INFR_ERR_UNSUPPORTED;
        }
        infr_quant resolved{};
        resolved.kind = INFR_QUANT_PER_TENSOR;
        resolved.zero_point = out_slot.quant.zero_point;
        infr_quant_set_requant(&resolved,
                               (static_cast<double>(xs.quant.scale) * static_cast<double>(weight_slot.quant.scale)) /
                                   static_cast<double>(out_slot.quant.scale));
        if (!(resolved.requant_multiplier > 0.0F)) {
            return INFR_ERR_UNSUPPORTED;
        }
        const int32_t* bias =
            node->input_count == 3U ? static_cast<const int32_t*>(graph->data[node->inputs[2]]) : nullptr;
        const int32_t input_zero_point = xs.quant.zero_point;
        bool vendor_ran = resolved.requant_multiplier_q31 != 0;
        if (vendor_ran) {
            const uint32_t need = infr_backend_fc_i8_scratch_bytes(xs.cols, ys.cols);
            infr_workspace empty_workspace{};
            infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
            const size_t vendor_mark = infr_workspace_mark(scratch_ws);
            void* vendor_scratch = nullptr;
            void* corrected_raw = nullptr;
            const int32_t* vendor_bias = bias;
            if (need != 0U) {
                vendor_ran = infr_workspace_alloc(scratch_ws, need, alignof(std::int32_t), &vendor_scratch) == INFR_OK;
            }
            if (vendor_ran && input_zero_point != 0) {
                vendor_ran = infr_workspace_alloc(scratch_ws, static_cast<size_t>(ys.cols) * sizeof(int32_t),
                                                  alignof(std::int32_t), &corrected_raw) == INFR_OK;
                if (vendor_ran) {
                    auto* corrected = static_cast<int32_t*>(corrected_raw);
                    for (uint32_t c = 0U; c < ys.cols; ++c) {
                        int32_t weight_sum = 0;
                        for (uint32_t i = 0U; i < xs.cols; ++i) {
                            weight_sum += static_cast<int32_t>(wi[(static_cast<size_t>(c) * xs.cols) + i]);
                        }
                        corrected[c] = (bias != nullptr ? bias[c] : 0) - input_zero_point * weight_sum;
                    }
                    vendor_bias = corrected;
                }
            }
            for (uint32_t r = 0U; vendor_ran && r < ys.rows; ++r) {
                infr_backend_fc_i8_args args{};
                args.input = xi + (r * xs.cols);
                args.filter = wi;
                args.bias = vendor_bias;
                args.output = yi + (r * ys.cols);
                args.terms = xs.cols;
                args.out_c = ys.cols;
                args.multiplier_q31 = resolved.requant_multiplier_q31;
                args.shift = resolved.requant_shift;
                args.output_zero_point = resolved.zero_point;
                args.scratch = vendor_scratch;
                args.scratch_bytes = need;
                vendor_ran = infr_backend_fc_i8(&args) == INFR_OK;
            }
            if (vendor_ran) {
                (void)infr_workspace_release(scratch_ws, vendor_mark);
                return INFR_OK;
            }
            (void)infr_workspace_release(scratch_ws, vendor_mark);
        }
        if (bias != nullptr || input_zero_point != 0) {
            const infr_kernel_desc* dot_body = find_kernel_body("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR);
            const infr_kernel_desc* requant_body = find_kernel_body("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR);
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
                    int32_t column_bias = bias != nullptr ? bias[c] : 0;
                    if (input_zero_point != 0) {
                        int32_t weight_sum = 0;
                        for (uint32_t i = 0U; i < xs.cols; ++i) {
                            weight_sum += static_cast<int32_t>(wi[(static_cast<size_t>(c) * xs.cols) + i]);
                        }
                        column_bias -= input_zero_point * weight_sum;
                    }
                    const void* requant_inputs[2] = {&accumulator, &column_bias};
                    void* requant_outputs[1] = {yi + (r * ys.cols + c)};
                    status = requant_body->fn(requant_inputs, requant_outputs, 1U, &resolved);
                    if (status != INFR_OK) {
                        return status;
                    }
                }
            }
            return INFR_OK;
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
        return INFR_OK;
    }
    if (dtype == INFR_DTYPE_F16) {
        const auto* xh = static_cast<const uint16_t*>(graph->data[node->inputs[0]]);
        const auto* wh = static_cast<const uint16_t*>(graph->data[node->inputs[1]]);
        auto* yh = static_cast<uint16_t*>(graph->data[out]);
        if (node->input_count == 3U) {
            /* Bias-bearing F16 fc is still storage/IO only: widen the row and weight to
             * f32 workspace, call the registered f32 `fc`, add the bias offset in f32,
             * and round the answer once.  Calling the scalar F16 kernel and then adding
             * the bias would round twice; widening keeps the single-rounding contract.
             *
             * 带偏置的 F16 fc 仍只做存储/IO：把行与权重扩到 f32 工作区，调用已注册的
             * f32 `fc`，在 f32 加偏置，最后只舍入一次。先调标量 F16 内核再加偏置会
             * 舍入两次；扩宽保持单次舍入契约。 */
            const infr_kernel_desc* wide = find_kernel_body("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
            if (wide == nullptr) {
                return INFR_ERR_NOT_IMPLEMENTED;
            }
            const auto* bh = static_cast<const uint16_t*>(graph->data[node->inputs[2]]);
            infr_workspace empty_workspace{};
            infr_workspace* scratch_ws = borrow_workspace(graph, &empty_workspace);
            const size_t mark = infr_workspace_mark(scratch_ws);
            const size_t row_bytes = static_cast<size_t>(xs.cols) * sizeof(float);
            void* x_raw = nullptr;
            void* w_raw = nullptr;
            infr_status status = infr_workspace_alloc(scratch_ws, row_bytes, alignof(float), &x_raw);
            if (status == INFR_OK) {
                status = infr_workspace_alloc(scratch_ws, row_bytes, alignof(float), &w_raw);
            }
            if (status != INFR_OK) {
                (void)infr_workspace_release(scratch_ws, mark);
                return status;
            }
            auto* xf = static_cast<float*>(x_raw);
            auto* wf = static_cast<float*>(w_raw);
            for (uint32_t i = 0U; i < xs.cols; ++i) {
                xf[i] = infr_f16_to_f32(xh[i]);
            }
            for (uint32_t r = 0U; r < ys.rows && status == INFR_OK; ++r) {
                for (uint32_t c = 0U; c < ys.cols && status == INFR_OK; ++c) {
                    for (uint32_t i = 0U; i < xs.cols; ++i) {
                        wf[i] = infr_f16_to_f32(wh[(static_cast<size_t>(c) * xs.cols) + i]);
                    }
                    float accumulator = 0.0F;
                    const void* wide_inputs[2] = {xf, wf};
                    void* wide_outputs[1] = {&accumulator};
                    status = wide->fn(wide_inputs, wide_outputs, xs.cols, nullptr);
                    if (status == INFR_OK) {
                        yh[(static_cast<size_t>(r) * ys.cols) + c] =
                            infr_f16_from_f32(accumulator + infr_f16_to_f32(bh[c]));
                    }
                }
            }
            const infr_status released = infr_workspace_release(scratch_ws, mark);
            return status != INFR_OK ? status : released;
        }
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
        return INFR_OK;
    }
    const float* x = as_cfloats(graph->data[node->inputs[0]]);
    const float* w = as_cfloats(graph->data[node->inputs[1]]);
    const float* bias = node->input_count == 3U ? as_cfloats(graph->data[node->inputs[2]]) : nullptr;
    float* y = as_floats(graph->data[out]);
    for (uint32_t r = 0U; r < ys.rows; ++r) {
        for (uint32_t c = 0U; c < ys.cols; ++c) {
            const void* inputs[2] = {x + (r * xs.cols), w + (c * xs.cols)};
            void* outputs[1] = {y + (r * ys.cols + c)};
            const infr_status status = body->fn(inputs, outputs, xs.cols, nullptr);
            if (status != INFR_OK) {
                return status;
            }
            if (bias != nullptr) {
                y[(r * ys.cols) + c] += bias[c];
            }
        }
    }
    (void)mixed;
    (void)quant;
    return INFR_OK;
}

} // namespace infr_detail
