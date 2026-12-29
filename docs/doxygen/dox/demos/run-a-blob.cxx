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

#include "demo_common.hxx"\n\nusing demo::fail;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <fixture-dir>\n", argv[0]);
        return 2;
    }
    const std::string directory = argv[1];

    const std::vector<unsigned char> blob_bytes = demo::read_file(directory + "/model.blob");
    const std::vector<unsigned char> input_bytes = demo::read_file(directory + "/input.bin");
    const std::vector<unsigned char> expect_bytes = demo::read_file(directory + "/expect_fp32.bin");
    if (blob_bytes.empty() || input_bytes.empty() || expect_bytes.empty()) {
        std::fprintf(stderr, "cannot read model.blob, input.bin and expect_fp32.bin under %s\n", directory.c_str());
        return 1;
    }

    demo::Graph loaded;
    if (demo::load(blob_bytes, &loaded) != 0) {
        return 1;
    }
    auto& blob = loaded.blob;
    auto& plan = loaded.plan;
    auto& slots = loaded.slots;
    auto& graph = loaded.graph;
    const int32_t constants = loaded.constants;

    // Step 5: place the input, run one forward pass, read the output.
    uint32_t input_index = 0U;
    uint32_t output_index = 0U;
    int status = infr_blob_graph_slot_index(&blob, "input", &input_index);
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
