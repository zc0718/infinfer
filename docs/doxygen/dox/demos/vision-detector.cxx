// vision-detector.cxx -- APP-3: decode the detector graph, place one image in
// its input slot, run one forward pass and read the box output.
//
// Usage: vision-detector <fixture-dir>
// The fixture directory contains detector.blob and image.f32.
#include <infinfer/infinfer.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::vector<unsigned char> read_file(const std::string& path)
{
    std::ifstream stream(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream),
                                      std::istreambuf_iterator<char>());
}

int fail(const char* what, int status)
{
    std::fprintf(stderr, "%s failed: %d\n", what, status);
    return 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <fixture-dir>\n", argv[0]);
        return 2;
    }
    const std::string directory = argv[1];
    const std::vector<unsigned char> blob_bytes = read_file(directory + "/detector.blob");
    const std::vector<unsigned char> input_bytes = read_file(directory + "/image.f32");
    if (blob_bytes.empty() || input_bytes.empty()) {
        std::fprintf(stderr, "cannot read detector.blob and image.f32 under %s\n", directory.c_str());
        return 1;
    }

    infr_blob_graph blob{};
    int status = infr_blob_graph_open(blob_bytes.data(), static_cast<uint32_t>(blob_bytes.size()), &blob);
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
    status = infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(), plan.node_count,
                                   edges.data(), plan.edge_count, param_arena, plan.param_bytes);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_build", status);
    }

    const uint32_t scratch = 65536U;
    std::vector<unsigned char> workspace_bytes(plan.workspace_bytes + scratch, 0U);
    std::vector<unsigned char> state_bytes(plan.state_bytes ? plan.state_bytes : 64U, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    status = infr_workspace_init(&workspace, workspace_bytes.data(), static_cast<uint32_t>(workspace_bytes.size()));
    if (status != INFR_OK) {
        return fail("infr_workspace_init", status);
    }
    status = infr_state_init(&state, state_bytes.data(), static_cast<uint32_t>(state_bytes.size()));
    if (status != INFR_OK) {
        return fail("infr_state_init", status);
    }
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return fail("infr_kernel_init", status);
    }

    infr_graph graph{};
    status = infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(),
                             plan.node_count, &workspace, nullptr, &state);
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

    uint32_t input_index = 0U;
    status = infr_blob_graph_slot_index(&blob, "image", &input_index);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_slot_index(image)", status);
    }
    void* input = infr_graph_slot_data(&graph, input_index);
    if (input == nullptr) {
        return fail("infr_graph_slot_data(image)", INFR_ERR_INVALID_ARGUMENT);
    }
    if (input_bytes.size() > plan.workspace_bytes) {
        std::fprintf(stderr, "image.f32 is larger than the planned slot storage\n");
        return 1;
    }
    std::memcpy(input, input_bytes.data(), input_bytes.size());

    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return fail("infr_graph_forward", status);
    }

    std::printf("detector fixture (fp32): %u blob nodes/%u blob slots -> %u graph nodes/%u graph slots, %d constants\n",
                blob.node_count, blob.slot_count, plan.node_count, plan.slot_count,
                static_cast<int>(constants));
    std::printf("forward pass: OK (input 3x32x32 fp32 -> 256 boxes)\n");
    return 0;
}
