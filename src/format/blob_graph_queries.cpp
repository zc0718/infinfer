// Conan::ImportStart
#include <stdint.h>

#include <string.h>

#include <infinfer/format/blob_graph.h>
#include <infinfer/format/container.h>
#include <infinfer/runtime/graph.h>

#include "plan_metadata_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_format
 * @file blob_graph_queries.cpp
 *
 * @brief [en] Blob graph queries and container-metadata helpers split from
 *            `blob_graph.cpp`.
 * @brief [zh] 从 `blob_graph.cpp` 拆出的图查询与容器元数据辅助函数。
 * @since 0.1.0
 *
 * @note [en] These are separate translation units from the translation walker so
 *            the per-TU static-stack gate keeps headroom on every compiler
 *            version; the public C entry points are unchanged.
 * @note [zh] 它们与翻译遍历器分属不同编译单元，使每编译单元静态栈门禁在各编译器
 *            版本上都有余量；公开 C 入口保持不变。
 */

extern "C" {

/**
 * @brief [en] Implements the public `infr_blob_graph_slot_index` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_blob_graph_slot_index` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_blob_graph_slot_index(const infr_blob_graph* blob, const char* name, uint32_t* index) {
    if ((blob == nullptr) || (name == nullptr) || (index == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < blob->slot_count; ++i) {
        infr_blob_slot slot{};
        if (infr_blob_graph_slot(blob, i, &slot) != INFR_OK) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (strncmp(slot.name, name, sizeof(slot.name)) == 0) {
            *index = i;
            return INFR_OK;
        }
    }
    return INFR_ERR_UNSUPPORTED;
}

/**
 * @brief [en] Implements the public `infr_blob_graph_ref_capacity` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_blob_graph_ref_capacity` API。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_blob_graph_ref_capacity(const infr_blob_graph* blob) {
    if ((blob == nullptr) || (blob->ready == 0U)) {
        return 0U;
    }
    uint32_t total = 0U;
    for (uint32_t i = 0U; i < blob->node_count; ++i) {
        infr_blob_node node{};
        if (infr_blob_graph_node(blob, i, &node) != INFR_OK) {
            return 0U;
        }
        total += node.input_count + node.output_count;
    }
    return total;
}

} /* extern "C" */

namespace infr_detail {

infr_status read_plan_container_metadata(const infr_blob_graph* blob, const infr_blob_plan& plan,
                                         infr_plan_report* out) {
    if ((blob->container == 0U) || (blob->image == nullptr) || (blob->image_len == 0U)) {
        return INFR_OK;
    }
    infr_container container{};
    const infr_status opened = infr_container_open(&container, blob->image, blob->image_len, nullptr);
    if (opened != INFR_OK) {
        return opened;
    }
    uint32_t count = 0U;
    const infr_status counted = infr_container_external_count(&container, &count, nullptr);
    if (counted != INFR_OK) {
        return counted;
    }
    uint64_t bytes = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        infr_external_weight record{};
        const infr_status got = infr_container_external_at(&container, i, &record, nullptr);
        if (got != INFR_OK) {
            return got;
        }
        bytes += record.length;
    }
    out->external_count = count;
    out->external_bytes = bytes;

    infr_plan_hint hint{};
    hint.struct_size = sizeof(hint);
    const infr_status hinted = infr_container_plan_hint(&container, &hint, nullptr);
    if (hinted == INFR_OK) {
        uint32_t mask = 0U;
        if (hint.slot_count != plan.slot_count) {
            mask |= static_cast<uint32_t>(INFR_PLAN_HINT_MISMATCH_SLOT_COUNT);
        }
        if (hint.node_count != plan.node_count) {
            mask |= static_cast<uint32_t>(INFR_PLAN_HINT_MISMATCH_NODE_COUNT);
        }
        if (hint.workspace_bytes != plan.workspace_bytes) {
            mask |= static_cast<uint32_t>(INFR_PLAN_HINT_MISMATCH_WORKSPACE_BYTES);
        }
        out->hint_state = static_cast<uint32_t>(mask == 0U ? INFR_PLAN_HINT_MATCH : INFR_PLAN_HINT_MISMATCH);
        out->hint_mismatch_mask = mask;
    } else if (hinted == INFR_ERR_UNSUPPORTED) {
        out->hint_state = static_cast<uint32_t>(INFR_PLAN_HINT_NONE);
    } else {
        return hinted;
    }
    return INFR_OK;
}

infr_status inspect_external_records(const infr_blob_graph* blob, uint32_t* count, uint64_t* bytes,
                                     const infr_graph* graph) {
    if (count != nullptr) {
        *count = 0U;
    }
    if (bytes != nullptr) {
        *bytes = 0U;
    }
    if ((blob->container == 0U) || (blob->image == nullptr) || (blob->image_len == 0U)) {
        return INFR_OK;
    }
    infr_container container{};
    infr_status status = infr_container_open(&container, blob->image, blob->image_len, nullptr);
    if (status != INFR_OK) {
        return status;
    }
    uint32_t total = 0U;
    status = infr_container_external_count(&container, &total, nullptr);
    if (status != INFR_OK) {
        return status;
    }
    uint64_t payload = 0U;
    for (uint32_t i = 0U; i < total; ++i) {
        infr_external_weight record{};
        status = infr_container_external_at(&container, i, &record, nullptr);
        if (status != INFR_OK) {
            return status;
        }
        payload += record.length;
        if ((graph != nullptr) &&
            ((graph->slots == nullptr) || (graph->slot_count == 0U) || (record.slot_index >= graph->slot_count) ||
             (graph->slots[record.slot_index].external_data == nullptr))) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    if (count != nullptr) {
        *count = total;
    }
    if (bytes != nullptr) {
        *bytes = payload;
    }
    return INFR_OK;
}

} // namespace infr_detail
