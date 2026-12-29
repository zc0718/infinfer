// Conan::ImportStart
#include <string.h>

#include <infinfer/format/blob_graph.h>
#include <infinfer/infinfer.h>
// Conan::ImportEnd

#include "kat_chain_profile.h"

#define KAT_PROFILE_GRAPH_HEADER_BYTES 24U
#define KAT_PROFILE_SLOT_BYTES 60U

static void kat_put_u32(uint8_t *at, uint32_t value) {
    at[0] = (uint8_t)(value & 0xFFU);
    at[1] = (uint8_t)((value >> 8U) & 0xFFU);
    at[2] = (uint8_t)((value >> 16U) & 0xFFU);
    at[3] = (uint8_t)((value >> 24U) & 0xFFU);
}

/* A bare v4 graph with no nodes and exactly `slot_count` input-like slots. The
 * profile chain only needs the slot cap boundary; keeping the image bare avoids
 * a container parser dependency while still exercising `infr_blob_graph_open`
 * and `infr_blob_graph_plan_preflight` on the target build. */
static infr_status kat_profile_fill_graph(uint8_t *graph, uint32_t slot_count) {
    memset(graph, 0, KAT_PROFILE_GRAPH_HEADER_BYTES + ((size_t)slot_count * KAT_PROFILE_SLOT_BYTES));
    memcpy(graph, "INFRKAT\0", 8U);
    kat_put_u32(graph + 8U, 4U);
    kat_put_u32(graph + 12U, 0U);
    kat_put_u32(graph + 16U, slot_count);
    for (uint32_t i = 0U; i < slot_count; ++i) {
        uint8_t *slot = graph + KAT_PROFILE_GRAPH_HEADER_BYTES + ((size_t)i * KAT_PROFILE_SLOT_BYTES);
        /* Wire dtype 1 = F32; quant kind 0 = NONE; rank/dims/byte_len zero is
         * the format's "no payload" slot. */
        kat_put_u32(slot + 16U, 1U);
        slot[44] = 0U;
    }
    return INFR_OK;
}

/*!
 * @ingroup group_qa
 * @file
 * @brief [en] Target-side profile check: limits/budgets/features match the
 *            selected profile, the profile identity matches
 *            `HET_PROFILE_ID`/`HET_PROFILE_HASH`, and `infr_graph_init_profile`
 *            rejects a graph beyond the compiled caps.
 * @brief [zh] 目标侧 profile 检查：运行时上限/预算/特性与所选 profile 一致，身份与
 *            `HET_PROFILE_ID`/`HET_PROFILE_HASH` 一致，且 `infr_graph_init_profile`
 *            拒绝超过编入上限的图。
 * @since 0.1.0
 */

static const uint32_t k_profile_input_slots[1] = {0U};
static const uint32_t k_profile_output_slots[1] = {1U};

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
    if (profile.profile_id == NULL || profile.profile_hash == NULL ||
        profile.feature_tier == NULL || profile.feature_backends == NULL ||
        profile.feature_isa == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (strcmp(profile.profile_id, HET_PROFILE_ID) != 0 ||
        strcmp(profile.profile_hash, HET_PROFILE_HASH) != 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (profile.arena_budget_bytes != (uint32_t)KAT_PROFILE_EXPECT_ARENA_BYTES ||
        profile.stack_budget_bytes != (uint32_t)KAT_PROFILE_EXPECT_STACK_BYTES ||
        profile.flash_budget_bytes != (uint32_t)KAT_PROFILE_EXPECT_FLASH_BYTES ||
        profile.feature_vlen_bits != (uint32_t)KAT_PROFILE_EXPECT_VLEN_BITS ||
        strcmp(profile.feature_tier, KAT_PROFILE_EXPECT_TIER) != 0 ||
        strcmp(profile.feature_backends, KAT_PROFILE_EXPECT_BACKENDS) != 0 ||
        strcmp(profile.feature_isa, KAT_PROFILE_EXPECT_ISA) != 0) {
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
    nodes[0].op = "input";
    nodes[0].outputs = k_profile_input_slots;
    nodes[0].output_count = 1U;
    nodes[1].op = "output";
    nodes[1].inputs = k_profile_output_slots;
    nodes[1].input_count = 1U;
    nodes[1].outputs = k_profile_output_slots;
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

    static uint8_t graph_image[KAT_PROFILE_GRAPH_HEADER_BYTES +
                                ((INFR_GRAPH_MAX_SLOTS + 1U) * KAT_PROFILE_SLOT_BYTES)];
    const uint32_t over_slots = (uint32_t)INFR_GRAPH_MAX_SLOTS + 1U;
    if (kat_profile_fill_graph(graph_image, over_slots) != INFR_OK) {
        return INFR_ERR_UNSUPPORTED;
    }
    infr_blob_graph blob = {0};
    const uint32_t over_len = KAT_PROFILE_GRAPH_HEADER_BYTES + (over_slots * KAT_PROFILE_SLOT_BYTES);
    if (infr_blob_graph_open(graph_image, over_len, &blob) != INFR_OK) {
        return INFR_ERR_UNSUPPORTED;
    }
    infr_plan_preflight preflight = {0};
    preflight.struct_size = (uint32_t)sizeof(preflight);
    if (infr_blob_graph_plan_preflight(&blob, &preflight) != INFR_ERR_BUFFER_TOO_SMALL) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (preflight.plan.slot_count != over_slots ||
        preflight.available_slots != (uint32_t)INFR_GRAPH_MAX_SLOTS ||
        preflight.deficit_slots != 1U || preflight.deficit_nodes != 0U) {
        return INFR_ERR_UNSUPPORTED;
    }

    const uint32_t fit_slots = (uint32_t)INFR_GRAPH_MAX_SLOTS;
    if (kat_profile_fill_graph(graph_image, fit_slots) != INFR_OK) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t fit_len = KAT_PROFILE_GRAPH_HEADER_BYTES + (fit_slots * KAT_PROFILE_SLOT_BYTES);
    blob = (infr_blob_graph){0};
    if (infr_blob_graph_open(graph_image, fit_len, &blob) != INFR_OK) {
        return INFR_ERR_UNSUPPORTED;
    }
    preflight = (infr_plan_preflight){0};
    preflight.struct_size = (uint32_t)sizeof(preflight);
    if (infr_blob_graph_plan_preflight(&blob, &preflight) != INFR_OK ||
        preflight.plan.slot_count != fit_slots || preflight.deficit_slots != 0U ||
        preflight.deficit_nodes != 0U) {
        return INFR_ERR_UNSUPPORTED;
    }

    result->compared = 1U;
    result->elements = 1U;
    return INFR_OK;
}
