// vendor-backend.cxx -- open the same .infr image in a default or vendor build.
// The tier is an init-time policy; cells the chosen tier does not implement
// fall back to the scalar reference.
//
// Build (default): c++ -std=c++17 -I include -DUSE_VENDOR=0 vendor-backend.cxx -linfinfer_cpp -linfinfer
// Build (vendor):  c++ -std=c++17 -I include -DUSE_VENDOR=1 vendor-backend.cxx -linfinfer_cpp -linfinfer
// Run:             ./vendor-backend <graph_model.infr>
#include <infinfer/infinfer.h>

#include "demo_common.hxx"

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

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <graph_model.infr>\n", argv[0]);
        return 2;
    }
    const std::vector<unsigned char> bytes = demo::read_file(argv[1]);
    if (bytes.empty()) {
        return demo::fail("read graph_model.infr", INFR_ERR_INVALID_ARGUMENT);
    }
    demo::Graph loaded;
    if (demo::load(bytes, &loaded, USE_VENDOR != 0 ? static_cast<int>(INFR_TIER_VENDOR) : -1) != 0) {
        return 1;
    }
    auto& blob = loaded.blob;
    auto& plan = loaded.plan;
    auto& slots = loaded.slots;
    auto& graph = loaded.graph;
    const int32_t constants = loaded.constants;

    uint32_t input_slot = 0U;
    int status = infr_blob_graph_slot_index(&blob, "input", &input_slot);
    if (status == INFR_OK) {
        demo::fill_input(slots[input_slot], infr_graph_slot_data(&graph, input_slot), 16U);
    }
    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return demo::fail("infr_graph_forward", status);
    }
    std::printf("tier=%s: OK (%u slots, %u nodes, %d constants)\n",
                USE_VENDOR != 0 ? "vendor-or-fallback" : "default", plan.slot_count, plan.node_count,
                static_cast<int>(constants));
    return 0;
}
