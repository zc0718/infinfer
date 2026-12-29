// Shared bridge-plan-to-graph-table preparation for blob tests.
#pragma once

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

struct Prepared {
    infr_blob_plan plan{};
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::vector<std::uint32_t> edges;
    std::vector<std::uint64_t> params;
};

inline bool prepare_tables(infr_blob_graph* blob, Prepared* prepared) {
    if (infr_blob_graph_plan(blob, &prepared->plan) != INFR_OK) {
        return false;
    }
    prepared->slots.assign(prepared->plan.slot_count, infr_graph_slot{});
    prepared->nodes.assign(prepared->plan.node_count, infr_graph_node{});
    prepared->edges.assign(prepared->plan.edge_count, 0U);
    if (prepared->plan.param_bytes != 0U) {
        prepared->params.assign((prepared->plan.param_bytes + 7U) / 8U, 0U);
    }
    const infr_status status = infr_blob_graph_build(
        blob, prepared->slots.data(), prepared->plan.slot_count, prepared->nodes.data(), prepared->plan.node_count,
        prepared->edges.data(), prepared->plan.edge_count,
        prepared->plan.param_bytes != 0U ? prepared->params.data() : nullptr, prepared->plan.param_bytes);
    return status == INFR_OK;
}
