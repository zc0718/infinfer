// Conan::ImportStart
#include <stdint.h>

#include <infinfer/format/blob_graph.h>
#include <infinfer/format/container.h>

#include "shape_binding_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_format
 * @file shape_binding.cpp
 *
 * @brief [en] Bounded shape table (structure class E) binding helpers for the
 *            `.infr` reader.
 * @brief [zh] `.infr` 读取器的有界形状表（结构 E 类）绑定辅助函数。
 * @since 0.1.0
 *
 * @note [en] Every helper borrows the caller's image bytes, checks every count
 *            against the payload that is actually there, and never allocates.
 * @note [zh] 每个辅助函数都借用调用方映像字节、把每个计数对着实际载荷校验、且从不
 *            分配内存。
 */

namespace infr_detail {

bool blob_has_shape_table(const infr_blob_graph* blob, uint32_t* count_out) {
    if ((blob == nullptr) || (blob->container == 0U) || (blob->image == nullptr)) {
        return false;
    }
    infr_container container{};
    if (infr_container_open(&container, blob->image, blob->image_len, nullptr) != INFR_OK) {
        return false;
    }
    uint32_t count = 0U;
    if (infr_container_shape_table_count(&container, &count, nullptr) != INFR_OK) {
        return false;
    }
    if (count_out != nullptr) {
        *count_out = count;
    }
    return true;
}

infr_status open_shape_binding(const infr_blob_graph* blob, uint32_t shape_index, ShapeBinding* out) {
    if ((blob == nullptr) || (out == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((blob->container == 0U) || (blob->image == nullptr)) {
        return INFR_ERR_UNSUPPORTED;
    }
    infr_container container{};
    if (infr_container_open(&container, blob->image, blob->image_len, nullptr) != INFR_OK) {
        return INFR_ERR_UNSUPPORTED;
    }
    uint32_t count = 0U;
    const infr_status table = infr_container_shape_table_count(&container, &count, nullptr);
    if (table != INFR_OK) {
        /* `UNSUPPORTED` here means the image carries no shape table.
         * `UNSUPPORTED` 在这里表示映像没有形状表。 */
        return table;
    }
    if (shape_index >= count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    uint32_t overrides = 0U;
    const infr_status slots = infr_container_shape_slot_count(&container, shape_index, &overrides, nullptr);
    if (slots != INFR_OK) {
        return slots;
    }
    out->container = container;
    out->shape_index = shape_index;
    out->override_count = overrides;
    out->active = true;
    return INFR_OK;
}

infr_status apply_shape_override(const ShapeBinding* binding, uint32_t slot_index, infr_blob_slot* slot) {
    if ((binding == nullptr) || !binding->active) {
        return INFR_OK;
    }
    for (uint32_t i = 0U; i < binding->override_count; ++i) {
        infr_shape_override entry{};
        const infr_status status =
            infr_container_shape_slot_at(&binding->container, binding->shape_index, i, &entry, nullptr);
        if (status != INFR_OK) {
            return status;
        }
        if (entry.slot_index > slot_index) {
            break;
        }
        if (entry.slot_index == slot_index) {
            slot->rank = entry.rank;
            for (uint32_t axis = 0U; axis < INFR_BLOB_MAX_DIMS; ++axis) {
                slot->dims[axis] = entry.dims[axis];
            }
            break;
        }
    }
    return INFR_OK;
}

infr_status validate_shape_table_slots(const infr_container* container, const infr_blob_graph* blob) {
    if ((container == nullptr) || (blob == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    uint32_t shapes = 0U;
    const infr_status table = infr_container_shape_table_count(container, &shapes, nullptr);
    if (table == INFR_ERR_UNSUPPORTED) {
        return INFR_OK;
    }
    if (table != INFR_OK) {
        return table;
    }
    for (uint32_t shape_index = 0U; shape_index < shapes; ++shape_index) {
        uint32_t overrides = 0U;
        if (infr_container_shape_slot_count(container, shape_index, &overrides, nullptr) != INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t i = 0U; i < overrides; ++i) {
            infr_shape_override entry{};
            infr_blob_slot slot{};
            if (infr_container_shape_slot_at(container, shape_index, i, &entry, nullptr) != INFR_OK) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if ((entry.slot_index >= blob->slot_count) ||
                (infr_blob_graph_slot(blob, entry.slot_index, &slot) != INFR_OK)) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (slot.byte_len != 0U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
    }
    return INFR_OK;
}

} // namespace infr_detail

extern "C" {

/**
 * @brief [en] Implements the public `infr_blob_graph_shape_count` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_blob_graph_shape_count` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_blob_graph_shape_count(const infr_blob_graph* blob, uint32_t* count) {
    if ((blob == nullptr) || (count == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((blob->container == 0U) || (blob->image == nullptr)) {
        return INFR_ERR_UNSUPPORTED;
    }
    infr_container container{};
    if (infr_container_open(&container, blob->image, blob->image_len, nullptr) != INFR_OK) {
        return INFR_ERR_UNSUPPORTED;
    }
    return infr_container_shape_table_count(&container, count, nullptr);
}

/**
 * @brief [en] Implements the public `infr_blob_graph_plan_shape` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_blob_graph_plan_shape` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_blob_graph_plan_shape(const infr_blob_graph* blob, uint32_t shape_index, infr_blob_plan* out) {
    if ((blob == nullptr) || (out == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_detail::ShapeBinding binding{};
    const infr_status bound = infr_detail::open_shape_binding(blob, shape_index, &binding);
    if (bound != INFR_OK) {
        return bound;
    }
    return infr_detail::plan_with_binding(blob, &binding, out);
}

/**
 * @brief [en] Implements the public `infr_blob_graph_build_shape` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_blob_graph_build_shape` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_blob_graph_build_shape(const infr_blob_graph* blob, uint32_t shape_index, infr_graph_slot* slots,
                                        uint32_t slot_capacity, infr_graph_node* nodes, uint32_t node_capacity,
                                        uint32_t* edges, uint32_t edge_capacity, void* params,
                                        uint32_t param_capacity) {
    if ((blob == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_detail::ShapeBinding binding{};
    const infr_status bound = infr_detail::open_shape_binding(blob, shape_index, &binding);
    if (bound != INFR_OK) {
        return bound;
    }
    infr_blob_plan plan{};
    const infr_status planned = infr_detail::plan_with_binding(blob, &binding, &plan);
    if (planned != INFR_OK) {
        return planned;
    }
    return infr_detail::build_tables(blob, &binding, plan, slots, slot_capacity, nodes, node_capacity, edges,
                                     edge_capacity, params, param_capacity);
}

} // extern "C"
