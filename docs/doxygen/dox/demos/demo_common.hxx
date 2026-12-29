// Shared setup helpers for the standalone C++ demos.
#pragma once

#include <infinfer/infinfer.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace demo {

inline std::vector<unsigned char> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

inline int fail(const char* what, int status) {
    std::fprintf(stderr, "%s failed: %d\n", what, status);
    return 1;
}

inline void fill_input(const infr_graph_slot& slot, void* data, uint32_t period) {
    if (data == nullptr || slot.dtype != INFR_DTYPE_F32) {
        return;
    }
    auto* values = static_cast<float*>(data);
    for (uint32_t i = 0; i < slot.elem_count; ++i) {
        values[i] = 0.01f * static_cast<float>(i % period);
    }
}

struct Graph {
    infr_blob_graph blob{};
    infr_blob_plan plan{};
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::vector<uint32_t> edges;
    std::vector<uint64_t> params;
    std::vector<unsigned char> workspace_bytes;
    std::vector<unsigned char> state_bytes;
    infr_workspace workspace{};
    infr_state_region state{};
    infr_graph graph{};
    int32_t constants = 0;
};

inline int load(const std::vector<unsigned char>& bytes, Graph* out, int tier = -1) {
    int status = infr_kernel_init();
    if (status != INFR_OK) {
        return fail("infr_kernel_init", status);
    }
    if (tier >= 0) {
        status = infr_kernel_set_tier(static_cast<infr_tier>(tier));
        if (status != INFR_OK) {
            return fail("infr_kernel_set_tier", status);
        }
    }
    status = infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &out->blob);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_open", status);
    }
    status = infr_blob_graph_plan(&out->blob, &out->plan);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_plan", status);
    }
    out->slots.resize(out->plan.slot_count);
    out->nodes.resize(out->plan.node_count);
    out->edges.resize(out->plan.edge_count);
    out->params.resize((static_cast<std::size_t>(out->plan.param_bytes) + 7U) / 8U);
    void* param_arena = out->params.empty() ? nullptr : static_cast<void*>(out->params.data());
    status = infr_blob_graph_build(&out->blob, out->slots.data(), out->plan.slot_count, out->nodes.data(),
                                   out->plan.node_count, out->edges.data(), out->plan.edge_count, param_arena,
                                   out->plan.param_bytes);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_build", status);
    }
    constexpr uint32_t kForwardScratch = 4096U;
    out->workspace_bytes.assign(static_cast<std::size_t>(out->plan.workspace_bytes) + kForwardScratch, 0U);
    out->state_bytes.assign(out->plan.state_bytes != 0U ? out->plan.state_bytes : 64U, 0U);
    status = infr_workspace_init(&out->workspace, out->workspace_bytes.data(), out->workspace_bytes.size());
    if (status != INFR_OK) {
        return fail("infr_workspace_init", status);
    }
    status = infr_state_init(&out->state, out->state_bytes.data(), out->state_bytes.size());
    if (status != INFR_OK) {
        return fail("infr_state_init", status);
    }
    status = infr_graph_init(&out->graph, INFR_GRAPH_EVAL, out->slots.data(), out->plan.slot_count,
                             out->nodes.data(), out->plan.node_count, &out->workspace, nullptr, &out->state);
    if (status != INFR_OK) {
        return fail("infr_graph_init", status);
    }
    out->constants = infr_blob_graph_constants(&out->blob, &out->graph);
    if (out->constants < 0) {
        return fail("infr_blob_graph_constants", out->constants);
    }
    status = infr_state_seal(&out->state);
    if (status != INFR_OK) {
        return fail("infr_state_seal", status);
    }
    return 0;
}

} // namespace demo
