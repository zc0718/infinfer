// Conan::ImportStart
#include <infinfer/runtime/profile.h>
// Conan::ImportEnd

#include "../kernel/registry_capacity_generated.inc"

/*!
 * @ingroup group_runtime
 * @file profile.c
 *
 * @brief [en] Expose the build profile and capacity limits compiled into this
 *            translation unit.
 * @brief [zh] 暴露编入本编译单元的构建 profile 与容量上限。
 * @since 0.1.0
 */

static const char kRuntimeProfileId[] = HET_PROFILE_ID;
static const char kRuntimeProfileHash[] = HET_PROFILE_HASH;

infr_status infr_runtime_limits(infr_runtime_profile *out) {
    if (out == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((out->struct_size != 0U) && (out->struct_size < (uint32_t)sizeof(infr_runtime_profile))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out->struct_size = (uint32_t)sizeof(infr_runtime_profile);
    out->version = INFR_RUNTIME_PROFILE_VERSION;
    out->graph_max_slots = (uint32_t)INFR_GRAPH_MAX_SLOTS;
    out->graph_max_nodes = (uint32_t)INFR_GRAPH_MAX_NODES;
    out->kernel_table_capacity = (uint32_t)INFR_KERNEL_TABLE_CAPACITY;
    out->kernel_registry_extra_rows = (uint32_t)INFR_KERNEL_REGISTRY_EXTRA_ROWS;
    out->tensor_max_rank = (uint32_t)INFR_TENSOR_MAX_RANK;
    out->profile_id = kRuntimeProfileId;
    out->profile_hash = kRuntimeProfileHash;
    return INFR_OK;
}
