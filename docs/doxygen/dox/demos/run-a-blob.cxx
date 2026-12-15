// run-a-blob.cxx -- turn a .infr image into a runnable graph and run one forward
// pass through the public C ABI. This is the single source for the Doxygen
// tutorial and for the quick-start guide in the Sphinx manual.
//
// Build (host): c++ -std=c++17 -I include run-a-blob.cxx -linfinfer_cpp -linfinfer_c
// Run:          ./run-a-blob test_package/resources/kat/k2_conv_micro
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

std::vector<unsigned char> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

int fail(const char* what, int status) {
    std::fprintf(stderr, "%s failed: %d\n", what, status);
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <fixture-dir>\n", argv[0]);
        return 2;
    }
    const std::string directory = argv[1];

    const std::vector<unsigned char> blob_bytes = read_file(directory + "/model.blob");
    const std::vector<unsigned char> input_bytes = read_file(directory + "/input.bin");
    const std::vector<unsigned char> expect_bytes = read_file(directory + "/expect_fp32.bin");
    if (blob_bytes.empty() || input_bytes.empty() || expect_bytes.empty()) {
        std::fprintf(stderr, "cannot read model.blob, input.bin and expect_fp32.bin under %s\n", directory.c_str());
        return 1;
    }

    // Step 1: decode the container, then plan the runtime tables. The plan is
    // also the honest answer to "can this image become a runnable graph": a
    // fused activation or a per-channel table is translated here, and an
    // operator the executor has no row for is refused here.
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

    // Step 2: build the runtime rows into caller-owned storage. The parameter
    // arena has to be 8-byte aligned; a vector of uint64_t gives that.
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

    // Step 3: bring up the three legs from the plan's floors. They are floors,
    // not guesses: `infr_graph_init` consumes every byte of both. The mean
    // node borrows a plane buffer during forward, and `plan.workspace_bytes`
    // counts slot floors only, so leave scratch headroom on the workspace leg.
    constexpr uint32_t kForwardScratch = 4096U;
    std::vector<unsigned char> workspace_bytes(plan.workspace_bytes + kForwardScratch, 0U);
    std::vector<unsigned char> state_bytes(plan.state_bytes, 0U);
    infr_workspace workspace{};
    status = infr_workspace_init(&workspace, workspace_bytes.data(), static_cast<uint32_t>(workspace_bytes.size()));
    if (status != INFR_OK) {
        return fail("infr_workspace_init", status);
    }
    infr_state_region state{};
    status = infr_state_init(&state, state_bytes.data(), static_cast<uint32_t>(state_bytes.size()));
    if (status != INFR_OK) {
        return fail("infr_state_init", status);
    }
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return fail("infr_kernel_init", status);
    }

    infr_graph graph{};
    status = infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(), plan.node_count,
                             &workspace, nullptr, &state);
    if (status != INFR_OK) {
        return fail("infr_graph_init", status);
    }

    // Step 4: copy the constant payloads into the slots the graph owns, then
    // seal the state leg. Copying is a separate call on purpose: it is the
    // step that costs RAM, and it must happen before the seal.
    const int32_t constants = infr_blob_graph_constants(&blob, &graph);
    if (constants < 0) {
        return fail("infr_blob_graph_constants", constants);
    }
    status = infr_state_seal(&state);
    if (status != INFR_OK) {
        return fail("infr_state_seal", status);
    }

    // Step 5: place the input, run one forward pass, read the output.
    uint32_t input_index = 0U;
    uint32_t output_index = 0U;
    status = infr_blob_graph_slot_index(&blob, "input", &input_index);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_slot_index(input)", status);
    }
    status = infr_blob_graph_slot_index(&blob, "out", &output_index);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_slot_index(out)", status);
    }
    void* input = infr_graph_slot_data(&graph, input_index);
    if (input == nullptr) {
        return fail("infr_graph_slot_data(input)", INFR_ERR_INVALID_ARGUMENT);
    }
    std::memcpy(input, input_bytes.data(), input_bytes.size());

    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return fail("infr_graph_forward", status);
    }
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&graph, output_index));
    if (output == nullptr) {
        return fail("infr_graph_slot_data(out)", INFR_ERR_INVALID_ARGUMENT);
    }

    // Step 6: compare against the committed expectation. The k2 chain compares
    // with the same fp32 tolerance the KAT uses.
    const std::size_t count = expect_bytes.size() / sizeof(float);
    double max_abs = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        float expected = 0.0F;
        std::memcpy(&expected, expect_bytes.data() + (i * sizeof(float)), sizeof(float));
        const double diff = std::fabs(static_cast<double>(output[i]) - static_cast<double>(expected));
        if (diff > max_abs) {
            max_abs = diff;
        }
    }

    std::printf("k2_conv_micro: %u slots, %u nodes, %d constants\n", plan.slot_count, plan.node_count,
                static_cast<int>(constants));
    std::printf("max|y - expect| = %.3e\n", max_abs);
    return max_abs <= 1e-5 ? 0 : 1;
}
