// Shared fixture helpers for the structure-class blob tests.
#pragma once

#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/format/blob_graph.h>
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/state.h>
#include <infinfer/runtime/workspace.h>

using Bytes = std::vector<std::uint8_t>;

inline Bytes read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return Bytes((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

inline std::string fixture_path(const char* name) {
#ifdef RESOURCES_PATH
    return std::string(RESOURCES_PATH) + "/format/" + name;
#else
    return std::string("resources/format/") + name;
#endif
}

/* One fixture opened, planned, built and initialised. The tables the graph
 * points at stay owned here so the pointer fields in `infr_graph` do not
 * dangle. */
struct Fixture {
    infr_blob_graph blob{};
    infr_blob_plan plan{};
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::vector<std::uint32_t> edges;
    std::vector<std::uint64_t> params;
    std::vector<std::uint8_t> state_bytes;
    std::vector<std::uint8_t> workspace_bytes;
    infr_state_region state{};
    infr_workspace workspace{};
    infr_graph graph{};
    int constants = 0;

    bool load(const Bytes& image, std::uint32_t extra_workspace = 512U) {
        if (image.empty() ||
            (infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob) != INFR_OK) ||
            (infr_blob_graph_plan(&blob, &plan) != INFR_OK)) {
            return false;
        }
        slots.assign(plan.slot_count, infr_graph_slot{});
        nodes.assign(plan.node_count, infr_graph_node{});
        edges.assign(plan.edge_count, 0U);
        if (plan.param_bytes != 0U) {
            params.assign((plan.param_bytes + 7U) / 8U, 0U);
        }
        if (infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(), plan.node_count, edges.data(),
                                  plan.edge_count, plan.param_bytes != 0U ? params.data() : nullptr,
                                  plan.param_bytes) != INFR_OK) {
            return false;
        }
        state_bytes.assign(plan.state_bytes + 32U, 0U);
        workspace_bytes.assign(plan.workspace_bytes + extra_workspace, 0U);
        if ((infr_state_init(&state, state_bytes.data(), state_bytes.size()) != INFR_OK) ||
            (infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()) != INFR_OK)) {
            return false;
        }
        if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(), plan.node_count,
                            &workspace, nullptr, &state) != INFR_OK) {
            return false;
        }
        constants = infr_blob_graph_constants(&blob, &graph);
        return constants >= 0;
    }
};
