// Conan::ImportStart
#pragma once

#include <stdint.h>

#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>

#include "graph_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file builtin_handlers_internal.hpp
 *
 * @brief [en] Built-in operator handlers kept out of the executor's translation unit.
 * @brief [zh] 放在执行器编译单元之外的内置算子处理器。
 * @since 0.1.0
 *
 * @note [en] The callbacks live beside the operator family in the `builtin_handlers_*.cpp`
 * translation units rather than inside `graph_exec.cpp`: the executor only maps names to
 * callbacks, and keeping the tensor views out of the executor keeps each translation unit's
 * static stack budget meaningful.
 * @note [zh] 回调与算子族一起放在 `builtin_handlers_*.cpp` 编译单元，而不是
 * `graph_exec.cpp` 内：执行器只负责把名字映射到回调，把张量视图移出执行器，才能让每个
 * 编译单元的静态栈预算继续有意义。
 */

namespace infr_detail {

/* Shared internal contract for the built-in handler table. The one
 * executor-private flag marks a view output that owns no bytes (`reshape`).
 * Mode capabilities live in the single `handler_modes` matrix in
 * `src/spec/vocab.yml`, not in a second per-entry flag here. */
constexpr uint32_t builtin_flag_view = 1U << 0U;

/* Kernel lookup with the quantisation fallback: exact scheme first, then
 * `INFR_QUANT_NONE` for bodies that declared they never read a scale. */
inline const infr_kernel_desc* find_kernel_body(const char* op, infr_dtype dtype, infr_quant_kind kind) {
    const infr_kernel_desc* body = infr_kernel_find_best(op, dtype, kind);
    if (body == nullptr && kind != INFR_QUANT_NONE) {
        body = infr_kernel_find_best(op, dtype, INFR_QUANT_NONE);
    }
    return body;
}

inline bool dtype_is_f32_f16_i8(infr_dtype dtype) {
    return dtype == INFR_DTYPE_F32 || dtype == INFR_DTYPE_F16 || dtype == INFR_DTYPE_I8;
}

/* `true` when every axis boundary of `to` is also one of `from`; extents of 1
 * are skipped because both shapes share that boundary. */
inline bool boundaries_align(const infr_shape& from, const infr_shape& to) {
    uint32_t from_edges[INFR_TENSOR_MAX_RANK] = {};
    uint32_t to_edges[INFR_TENSOR_MAX_RANK] = {};
    uint32_t from_count = 0U;
    uint32_t to_count = 0U;
    uint32_t edge = 1U;
    for (uint32_t d = 0U; d < from.rank; ++d) {
        edge *= from.dims[d];
        if (edge != 1U) {
            from_edges[from_count++] = edge;
        }
    }
    edge = 1U;
    for (uint32_t d = 0U; d < to.rank; ++d) {
        edge *= to.dims[d];
        if (edge != 1U) {
            to_edges[to_count++] = edge;
        }
    }
    for (uint32_t t = 0U; (t + 1U) < to_count; ++t) {
        bool found = false;
        for (uint32_t f = 0U; (f + 1U) < from_count; ++f) {
            if (from_edges[f] == to_edges[t]) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

struct builtin_node_context {
    const infr_graph_slot* out_slot;
    const op_row* row;
    bool mixed;
    infr_dtype dtype;
    infr_quant_kind quant_kind;
    const infr_quant* quant;
};

inline builtin_node_context builtin_context(const infr_graph* graph, const infr_graph_node* node) {
    const uint32_t out = node->outputs[0];
    const infr_graph_slot& out_slot = graph->slots[out];
    const op_row* row = find_op(node->op);
    const bool mixed = row != nullptr && row->mixed_dtype;
    const infr_graph_slot& quant_slot =
        (mixed && infr_detail_dtype_is_float(slot_dtype(out_slot)) != 0) ? graph->slots[node->inputs[0]] : out_slot;
    const infr_dtype dtype = mixed ? slot_dtype(graph->slots[node->inputs[0]]) : slot_dtype(out_slot);
    const infr_quant_kind quant_kind = slot_quant(quant_slot);
    const infr_quant* quant = quant_kind == INFR_QUANT_NONE ? nullptr : &quant_slot.quant;
    return {&out_slot, row, mixed, dtype, quant_kind, quant};
}

inline infr_workspace* borrow_workspace(infr_graph* graph, infr_workspace* local) {
    if (graph->workspace != nullptr) {
        return graph->workspace;
    }
    (void)infr_workspace_init(local, nullptr, 0U);
    return local;
}

/**
 * @brief [en] Validate a `max_pool2d` node's geometry.
 * @brief [zh] 校验 `max_pool2d` 节点的几何。
 * @param slots [en] Slot table the node refers to.
 * @param slots [zh] 节点引用的槽表。
 * @param slot_count [en] Number of entries in the slot table.
 * @param slot_count [zh] 槽表的条目数。
 * @param node [en] Node to validate.
 * @param node [zh] 要校验的节点。
 * @param why [en] Optional failure reason sink.
 * @param why [zh] 可选的失败原因出口。
 * @return [en] `INFR_OK` or an error status.
 * @return [zh] `INFR_OK` 或错误状态。
 * @since 0.1.0
 */
infr_status builtin_max_pool2d_validate(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                        const char** why);

/**
 * @brief [en] Execute a `max_pool2d` node.
 * @brief [zh] 执行 `max_pool2d` 节点。
 * @param graph [en] Graph whose slots and buffers the node references.
 * @param graph [zh] 节点引用的槽与缓冲区所在的图。
 * @param node [en] Node to execute.
 * @param node [zh] 要执行的节点。
 * @param scratch [en] Unused executor scratch pointer.
 * @param scratch [zh] 未使用的执行器临时缓冲指针。
 * @param scratch_bytes [en] Unused scratch byte count.
 * @param scratch_bytes [zh] 未使用的临时缓冲字节数。
 * @param why [en] Optional failure reason sink.
 * @param why [zh] 可选的失败原因出口。
 * @return [en] `INFR_OK` or an error status.
 * @return [zh] `INFR_OK` 或错误状态。
 * @since 0.1.0
 */
infr_status builtin_max_pool2d_execute(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                       uint32_t scratch_bytes, const char** why);

/**
 * @brief [en] Validate a `resize` node's geometry.
 * @brief [zh] 校验 `resize` 节点的几何。
 * @param slots [en] Slot table the node refers to.
 * @param slots [zh] 节点引用的槽表。
 * @param slot_count [en] Number of entries in the slot table.
 * @param slot_count [zh] 槽表的条目数。
 * @param node [en] Node to validate.
 * @param node [zh] 要校验的节点。
 * @param why [en] Optional failure reason sink.
 * @param why [zh] 可选的失败原因出口。
 * @return [en] `INFR_OK` or an error status.
 * @return [zh] `INFR_OK` 或错误状态。
 * @since 0.1.0
 */
infr_status builtin_resize_validate(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why);

/**
 * @brief [en] Execute a `resize` node.
 * @brief [zh] 执行 `resize` 节点。
 * @param graph [en] Graph whose slots and buffers the node references.
 * @param graph [zh] 节点引用的槽与缓冲区所在的图。
 * @param node [en] Node to execute.
 * @param node [zh] 要执行的节点。
 * @param scratch [en] Unused executor scratch pointer.
 * @param scratch [zh] 未使用的执行器临时缓冲指针。
 * @param scratch_bytes [en] Unused scratch byte count.
 * @param scratch_bytes [zh] 未使用的临时缓冲字节数。
 * @param why [en] Optional failure reason sink.
 * @param why [zh] 可选的失败原因出口。
 * @return [en] `INFR_OK` or an error status.
 * @return [zh] `INFR_OK` 或错误状态。
 * @since 0.1.0
 */
infr_status builtin_resize_execute(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why);

/**
 * @brief [en] Validate a `shape` node's geometry.
 * @brief [zh] 校验 `shape` 节点的几何。
 * @param slots [en] Slot table the node refers to.
 * @param slots [zh] 节点引用的槽表。
 * @param slot_count [en] Number of entries in the slot table.
 * @param slot_count [zh] 槽表的条目数。
 * @param node [en] Node to validate.
 * @param node [zh] 要校验的节点。
 * @param why [en] Optional failure reason sink.
 * @param why [zh] 可选的失败原因出口。
 * @return [en] `INFR_OK` or an error status.
 * @return [zh] `INFR_OK` 或错误状态。
 * @since 0.1.0
 */
infr_status builtin_shape_validate(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                   const char** why);

/**
 * @brief [en] Execute a `shape` node.
 * @brief [zh] 执行 `shape` 节点。
 * @param graph [en] Graph whose slots and buffers the node references.
 * @param graph [zh] 节点引用的槽与缓冲区所在的图。
 * @param node [en] Node to execute.
 * @param node [zh] 要执行的节点。
 * @param scratch [en] Unused executor scratch pointer.
 * @param scratch [zh] 未使用的执行器临时缓冲指针。
 * @param scratch_bytes [en] Unused scratch byte count.
 * @param scratch_bytes [zh] 未使用的临时缓冲字节数。
 * @param why [en] Optional failure reason sink.
 * @param why [zh] 可选的失败原因出口。
 * @return [en] `INFR_OK` or an error status.
 * @return [zh] `INFR_OK` 或错误状态。
 * @since 0.1.0
 */
infr_status builtin_shape_execute(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                  const char** why);

/* Remaining built-in handlers. The declarations are grouped by implementation
 * translation unit; every callback is referenced by the executor's
 * `kBuiltinHandlers[]` table. */
infr_status builtin_validate_generic(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                     const char** why);
infr_status builtin_validate_binary(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why);
infr_status builtin_validate_reduce(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why);
infr_status builtin_validate_lut(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                 const char** why);
infr_status builtin_validate_activation(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                        const char** why);
infr_status builtin_validate_fc(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                const char** why);
infr_status builtin_validate_conv(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why);
infr_status builtin_validate_slice(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                   const char** why);
infr_status builtin_validate_transpose(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                       const char** why);
infr_status builtin_validate_mean(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why);
infr_status builtin_validate_pack(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why);
infr_status builtin_validate_pad(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                 const char** why);
infr_status builtin_validate_split(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                   const char** why);
infr_status builtin_validate_softmax(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                     const char** why);
infr_status builtin_validate_reshape(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                     const char** why);
infr_status builtin_validate_concat(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why);
infr_status builtin_validate_transpose_conv(const infr_graph_slot* slots, uint32_t slot_count,
                                            const infr_graph_node* node, const char** why);
infr_status builtin_validate_embedding(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                       const char** why);
infr_status builtin_validate_matmul(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why);
infr_status builtin_validate_rope(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why);
infr_status builtin_validate_rms_norm(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                      const char** why);
infr_status builtin_validate_layer_norm(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                        const char** why);
infr_status builtin_validate_attention(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                       const char** why);
infr_status builtin_validate_attention_cache(const infr_graph_slot* slots, uint32_t slot_count,
                                             const infr_graph_node* node, const char** why);
infr_status builtin_validate_lstm_fused(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                        const char** why);
infr_status builtin_validate_svdf(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                  const char** why);
infr_status builtin_validate_dequantize_i4(const infr_graph_slot* slots, uint32_t slot_count,
                                           const infr_graph_node* node, const char** why);
infr_status builtin_validate_fc_i4(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                   const char** why);

infr_status builtin_execute_generic(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                    uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_reduce(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_i8_binary(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                      uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_i8_scale(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                     uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_fc(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                               const char** why);
infr_status builtin_execute_conv(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why);
infr_status builtin_execute_slice(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                  const char** why);
infr_status builtin_execute_transpose(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                      uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_mean(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why);
infr_status builtin_execute_pack(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why);
infr_status builtin_execute_pad(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                const char** why);
infr_status builtin_execute_split(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                  const char** why);
infr_status builtin_execute_softmax(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                    uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_activation(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                       uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_structured(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                       uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_reshape(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                    uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_concat(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_transpose_conv(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                           uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_embedding(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                      uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_matmul(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_rope(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why);
infr_status builtin_execute_lstm_fused(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                       uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_svdf(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                 const char** why);
infr_status builtin_execute_dequantize_i4(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                          uint32_t scratch_bytes, const char** why);
infr_status builtin_execute_fc_i4(infr_graph* graph, const infr_graph_node* node, void* scratch, uint32_t scratch_bytes,
                                  const char** why);
infr_status builtin_validate_stateful_scan(const infr_graph_slot* slots, uint32_t slot_count,
                                           const infr_graph_node* node, const char** why);
infr_status builtin_execute_stateful_scan(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                          uint32_t scratch_bytes, const char** why);
infr_status builtin_validate_sparse_conditional(const infr_graph_slot* slots, uint32_t slot_count,
                                                const infr_graph_node* node, const char** why);
infr_status builtin_execute_sparse_conditional(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                               uint32_t scratch_bytes, const char** why);
infr_status builtin_validate_gather(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* node,
                                    const char** why);
infr_status builtin_execute_gather(infr_graph* graph, const infr_graph_node* node, void* scratch,
                                   uint32_t scratch_bytes, const char** why);

} // namespace infr_detail
