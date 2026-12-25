// vendor-backend.cxx -- open the same .infr image in a default or vendor build.
// The tier is an init-time policy; cells the chosen tier does not implement
// fall back to the scalar reference.
//
// Build (default): c++ -std=c++17 -I include -DUSE_VENDOR=0 vendor-backend.cxx -linfinfer_cpp -linfinfer
// Build (vendor):  c++ -std=c++17 -I include -DUSE_VENDOR=1 vendor-backend.cxx -linfinfer_cpp -linfinfer
// Run:             ./vendor-backend <graph_model.infr>
#include <infinfer/infinfer.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifndef USE_VENDOR
#define USE_VENDOR 0
#endif

namespace {

std::vector<unsigned char> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

int fail(const char* what, int status) {
    std::fprintf(stderr, "%s failed: %d\n", what, status);
    return 1;
}

void fill_input(const infr_graph_slot& slot, void* data) {
    if (data == nullptr || slot.dtype != INFR_DTYPE_F32) {
        return;
    }
    auto* values = static_cast<float*>(data);
    for (uint32_t i = 0; i < slot.elem_count; ++i) {
        values[i] = 0.01f * static_cast<float>(i % 16U);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <graph_model.infr>\n", argv[0]);
        return 2;
    }
    const std::vector<unsigned char> bytes = read_file(argv[1]);
    if (bytes.empty()) {
        return fail("read graph_model.infr", INFR_ERR_INVALID_ARGUMENT);
    }

    int status = infr_kernel_init();
    if (status != INFR_OK) {
        return fail("infr_kernel_init", status);
    }
    if (USE_VENDOR != 0) {
        status = infr_kernel_set_tier(INFR_TIER_VENDOR);
        if (status != INFR_OK) {
            return fail("infr_kernel_set_tier", status);
        }
    }

    infr_blob_graph blob{};
    status = infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_open", status);
    }
    infr_blob_plan plan{};
    status = infr_blob_graph_plan(&blob, &plan);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_plan", status);
    }

    std::vector<infr_graph_slot> slots(plan.slot_count);
    std::vector<infr_graph_node> nodes(plan.node_count);
    std::vector<uint32_t> edges(plan.edge_count);
    std::vector<uint64_t> params((static_cast<std::size_t>(plan.param_bytes) + 7U) / 8U);
    void* param_arena = params.empty() ? nullptr : static_cast<void*>(params.data());
    status = infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(), plan.node_count, edges.data(),
                                   plan.edge_count, param_arena, plan.param_bytes);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_build", status);
    }

    constexpr uint32_t kForwardScratch = 4096U;
    std::vector<unsigned char> workspace_bytes(static_cast<std::size_t>(plan.workspace_bytes) + kForwardScratch, 0U);
    std::vector<unsigned char> state_bytes(plan.state_bytes != 0U ? plan.state_bytes : 64U, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    status = infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size());
    if (status != INFR_OK) {
        return fail("infr_workspace_init", status);
    }
    status = infr_state_init(&state, state_bytes.data(), state_bytes.size());
    if (status != INFR_OK) {
        return fail("infr_state_init", status);
    }

    infr_graph graph{};
    status = infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(), plan.node_count,
                             &workspace, nullptr, &state);
    if (status != INFR_OK) {
        return fail("infr_graph_init", status);
    }
    const int32_t constants = infr_blob_graph_constants(&blob, &graph);
    if (constants < 0) {
        return fail("infr_blob_graph_constants", constants);
    }
    status = infr_state_seal(&state);
    if (status != INFR_OK) {
        return fail("infr_state_seal", status);
    }

    uint32_t input_slot = 0U;
    status = infr_blob_graph_slot_index(&blob, "input", &input_slot);
    if (status == INFR_OK) {
        fill_input(slots[input_slot], infr_graph_slot_data(&graph, input_slot));
    }
    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return fail("infr_graph_forward", status);
    }
    std::printf("tier=%s: OK (%u slots, %u nodes, %d constants)\n",
                USE_VENDOR != 0 ? "vendor-or-fallback" : "default", plan.slot_count, plan.node_count,
                static_cast<int>(constants));
    return 0;
}
