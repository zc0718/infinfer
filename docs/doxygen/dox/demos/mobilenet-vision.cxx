// mobilenet-vision.cxx -- run a MobileNetV3-Small backbone .infr image through
// one forward pass. The blob is fixed; the caller supplies the input and reads
// the output slot named "logits".
//
// Build (host): c++ -std=c++17 -I include mobilenet-vision.cxx -linfinfer_cpp -linfinfer
// Run:          ./mobilenet-vision <mobilenet.infr>
#include <infinfer/infinfer.h>

#include "demo_common.hxx"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <mobilenet.infr>\n", argv[0]);
        return 2;
    }
    const std::vector<unsigned char> bytes = demo::read_file(argv[1]);
    if (bytes.empty()) {
        return demo::fail("read mobilenet.infr", INFR_ERR_INVALID_ARGUMENT);
    }
    demo::Graph loaded;
    if (demo::load(bytes, &loaded) != 0) {
        return 1;
    }
    auto& blob = loaded.blob;
    auto& plan = loaded.plan;
    auto& slots = loaded.slots;
    auto& graph = loaded.graph;
    const int32_t constants = loaded.constants;

    uint32_t input_slot = 0U;
    uint32_t output_slot = 0U;
    int status = infr_blob_graph_slot_index(&blob, "input", &input_slot);
    if (status != INFR_OK) {
        return demo::fail("infr_blob_graph_slot_index(input)", status);
    }
    status = infr_blob_graph_slot_index(&blob, "logits", &output_slot);
    if (status != INFR_OK) {
        return demo::fail("infr_blob_graph_slot_index(logits)", status);
    }
    demo::fill_input(slots[input_slot], infr_graph_slot_data(&graph, input_slot), 32U);

    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return demo::fail("infr_graph_forward", status);
    }
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&graph, output_slot));
    if (output == nullptr) {
        return demo::fail("infr_graph_slot_data(logits)", INFR_ERR_INVALID_ARGUMENT);
    }
    int finite = 1;
    for (uint32_t i = 0; i < slots[output_slot].elem_count; ++i) {
        finite &= std::isfinite(output[i]) ? 1 : 0;
    }
    std::printf("mobile net forward: OK (%u slots, %u nodes, %d constants, finite=%s)\n", plan.slot_count,
                plan.node_count, static_cast<int>(constants), finite ? "yes" : "no");
    return finite ? 0 : 1;
}
