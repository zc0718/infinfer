// Conan::ImportStart
#include <infinfer/runtime/profile.h>
// Conan::ImportEnd

#include <stddef.h>
#include <string.h>

#include "../kernel/registry_capacity_generated.inc"

typedef struct infr_runtime_profile_entry {
    const char *id;
    const char *hash;
    uint32_t arena_budget_bytes;
    uint32_t stack_budget_bytes;
    uint32_t flash_budget_bytes;
    const char *feature_tier;
    const char *feature_backends;
    const char *feature_isa;
    uint32_t feature_vlen_bits;
} infr_runtime_profile_entry;

#include "profile_table_generated.inc"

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

static const infr_runtime_profile_entry *find_profile_entry(void) {
    const size_t count = sizeof(kRuntimeProfileTable) / sizeof(kRuntimeProfileTable[0]);
    const infr_runtime_profile_entry *by_id = NULL;
    for (size_t i = 0U; i < count; ++i) {
        if (strcmp(kRuntimeProfileTable[i].id, kRuntimeProfileId) != 0) {
            continue;
        }
        if (strcmp(kRuntimeProfileTable[i].hash, kRuntimeProfileHash) == 0) {
            return &kRuntimeProfileTable[i];
        }
        if (kRuntimeProfileHash[0] == '\0') {
            by_id = &kRuntimeProfileTable[i];
        }
    }
    return by_id;
}

/**
 * @brief [en] Implements the public `infr_runtime_limits` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_runtime_limits` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_runtime_limits(infr_runtime_profile *out) {
    if (out == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((out->struct_size != 0U) && (out->struct_size < (uint32_t)sizeof(infr_runtime_profile))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_runtime_profile_entry *entry = find_profile_entry();
    out->struct_size = (uint32_t)sizeof(infr_runtime_profile);
    out->version = INFR_RUNTIME_PROFILE_VERSION;
    out->graph_max_slots = (uint32_t)INFR_GRAPH_MAX_SLOTS;
    out->graph_max_nodes = (uint32_t)INFR_GRAPH_MAX_NODES;
    out->kernel_table_capacity = (uint32_t)INFR_KERNEL_TABLE_CAPACITY;
    out->kernel_registry_extra_rows = (uint32_t)INFR_KERNEL_REGISTRY_EXTRA_ROWS;
    out->tensor_max_rank = (uint32_t)INFR_TENSOR_MAX_RANK;
    out->profile_id = kRuntimeProfileId;
    out->profile_hash = kRuntimeProfileHash;
    out->arena_budget_bytes = entry != NULL ? entry->arena_budget_bytes : 0U;
    out->stack_budget_bytes = entry != NULL ? entry->stack_budget_bytes : 0U;
    out->flash_budget_bytes = entry != NULL ? entry->flash_budget_bytes : 0U;
    out->feature_tier = entry != NULL ? entry->feature_tier : "scalar";
    out->feature_backends = entry != NULL ? entry->feature_backends : "scalar";
    out->feature_isa = entry != NULL ? entry->feature_isa : "";
    out->feature_vlen_bits = entry != NULL ? entry->feature_vlen_bits : 0U;
    return INFR_OK;
}
