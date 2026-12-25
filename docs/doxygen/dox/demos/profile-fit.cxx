// profile-fit.cxx -- ask the compiled profile for its capacities, then run the
// plan preflight on a decoder .infr image. The preflight fills the deficit
// record before refusing a graph that does not fit.
//
// Build (host): c++ -std=c++17 -I include profile-fit.cxx -linfinfer_cpp -linfinfer
// Run:          ./profile-fit <decoder.infr>
#include <infinfer/infinfer.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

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
        std::fprintf(stderr, "usage: %s <decoder.infr>\n", argv[0]);
        return 2;
    }
    const std::vector<unsigned char> bytes = read_file(argv[1]);
    if (bytes.empty()) {
        return fail("read decoder.infr", INFR_ERR_INVALID_ARGUMENT);
    }

    infr_blob_graph blob{};
    int status = infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_open", status);
    }

    infr_runtime_profile profile{};
    status = infr_runtime_limits(&profile);
    if (status != INFR_OK) {
        return fail("infr_runtime_limits", status);
    }

    infr_plan_preflight preflight{};
    status = infr_blob_graph_plan_preflight(&blob, &preflight);
    std::printf("profile %s: need %u slots / %u nodes; cap %u / %u; deficit %u / %u\n",
                profile.profile_id != nullptr ? profile.profile_id : "(none)", preflight.plan.slot_count,
                preflight.plan.node_count, preflight.available_slots, preflight.available_nodes,
                preflight.deficit_slots, preflight.deficit_nodes);
    if (status == INFR_ERR_BUFFER_TOO_SMALL) {
        std::printf("plan does not fit this profile; choose a larger capacity before flashing\n");
        return 2;
    }
    if (status != INFR_OK) {
        return fail("infr_blob_graph_plan_preflight", status);
    }
    std::printf("plan fits: %u slot(s) and %u node(s) of headroom\n",
                preflight.available_slots - preflight.plan.slot_count,
                preflight.available_nodes - preflight.plan.node_count);
    return 0;
}
