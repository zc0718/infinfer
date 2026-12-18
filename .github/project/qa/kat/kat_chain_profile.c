// Conan::ImportStart
#include <string.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

#include "kat_chain_profile.h"

/*!
 * @ingroup group_qa
 * @file
 * @brief [en] Target-side profile check: limits match compile-time macros, the
 *            profile identity matches `HET_PROFILE_ID`/`HET_PROFILE_HASH`, and
 *            `infr_graph_init_profile` rejects a graph beyond the compiled caps.
 * @brief [zh] 目标侧 profile 检查：运行时上限与编译期宏一致，身份与
 *            `HET_PROFILE_ID`/`HET_PROFILE_HASH` 一致，且 `infr_graph_init_profile`
 *            拒绝超过编入上限的图。
 * @since 0.1.0
 */

infr_status kat_profile_run(kat_profile_result *result) {
    if (result == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    result->missing = 0U;
    result->mismatched = ~0U;
    result->compared = 0U;
    result->elements = 0U;
    result->graph_max_slots = 0U;
    result->graph_max_nodes = 0U;

    infr_runtime_profile profile = {0};
    const infr_status limits_status = infr_runtime_limits(&profile);
    if (limits_status != INFR_OK) {
        return limits_status;
    }
    result->graph_max_slots = profile.graph_max_slots;
    result->graph_max_nodes = profile.graph_max_nodes;
    if (profile.graph_max_slots != (uint32_t)INFR_GRAPH_MAX_SLOTS ||
        profile.graph_max_nodes != (uint32_t)INFR_GRAPH_MAX_NODES) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (profile.kernel_table_capacity == 0U || profile.tensor_max_rank != (uint32_t)INFR_TENSOR_MAX_RANK) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (profile.profile_id == NULL || profile.profile_hash == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (strcmp(profile.profile_id, HET_PROFILE_ID) != 0 ||
        strcmp(profile.profile_hash, HET_PROFILE_HASH) != 0) {
        return INFR_ERR_UNSUPPORTED;
    }

    static infr_graph graph;
    static infr_graph_slot slots[2];
    static infr_graph_node nodes[2];
    static uint8_t workspace_bytes[64];
    slots[0].elem_count = 4U;
    slots[0].dtype = INFR_DTYPE_F32;
    slots[0].shape.rank = 2U;
    slots[0].shape.dims[0] = 1U;
    slots[0].shape.dims[1] = 4U;
    slots[1] = slots[0];
    uint32_t input_slots[1] = {0U};
    uint32_t output_slots[1] = {1U};
    nodes[0].op = "input";
    nodes[0].outputs = input_slots;
    nodes[0].output_count = 1U;
    nodes[1].op = "output";
    nodes[1].inputs = output_slots;
    nodes[1].input_count = 1U;
    nodes[1].outputs = output_slots;
    nodes[1].output_count = 1U;

    infr_workspace workspace = {0};
    if (infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, (uint32_t)INFR_GRAPH_MAX_SLOTS + 1U, nodes, 2U,
                                &workspace, NULL, NULL, HET_PROFILE_ID, HET_PROFILE_HASH) !=
        INFR_ERR_INVALID_ARGUMENT) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes,
                                (uint32_t)INFR_GRAPH_MAX_NODES + 1U, &workspace, NULL, NULL, HET_PROFILE_ID,
                                HET_PROFILE_HASH) != INFR_ERR_INVALID_ARGUMENT) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, NULL, NULL,
                                "wrong-profile", HET_PROFILE_HASH) != INFR_ERR_UNSUPPORTED) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, NULL, NULL,
                                HET_PROFILE_ID, "wrong-hash") != INFR_ERR_UNSUPPORTED) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, NULL, NULL,
                                HET_PROFILE_ID, HET_PROFILE_HASH) != INFR_OK ||
        graph.slot_count != 2U || graph.node_count != 2U) {
        return INFR_ERR_UNSUPPORTED;
    }
    result->compared = 1U;
    result->elements = 1U;
    return INFR_OK;
}
