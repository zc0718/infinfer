// Cross-target consumer for the same v8 external-weight `.infr` blob.
//
// The harness is deliberately small: it reads the blob and caller-owned weight bytes,
// binds them with the product API, checks the zero-copy/state/constants structure and
// prints the output bits. The Python driver compiles it for the host and for the
// house arm-linux/QEMU leg and compares the two lines.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <infinfer/format/blob_graph.h>
#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/graph_exec.h>
#include <infinfer/runtime/state.h>
#include <infinfer/runtime/workspace.h>

namespace {

constexpr std::uint32_t kElements = 8U;
constexpr std::uint32_t kWeightSlot = 1U;

struct Bytes {
    unsigned char* data = nullptr;
    std::uint32_t size = 0U;
    Bytes() = default;
    ~Bytes() { std::free(data); }
    Bytes(const Bytes&) = delete;
    Bytes& operator=(const Bytes&) = delete;
};

bool read_file(const char* path, Bytes* out) {
    FILE* file = std::fopen(path, "rb");
    if (file == nullptr) {
        return false;
    }
    if (std::fseek(file, 0, SEEK_END) != 0) {
        std::fclose(file);
        return false;
    }
    const long length = std::ftell(file);
    if ((length <= 0) || (std::fseek(file, 0, SEEK_SET) != 0)) {
        std::fclose(file);
        return false;
    }
    out->data = static_cast<unsigned char*>(std::malloc(static_cast<std::size_t>(length)));
    if (out->data == nullptr) {
        std::fclose(file);
        return false;
    }
    out->size = static_cast<std::uint32_t>(length);
    const bool ok = std::fread(out->data, 1U, out->size, file) == out->size;
    std::fclose(file);
    return ok;
}

std::uint32_t bits_of(float value) {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::printf("CROSS_TARGET_ERROR usage=blob,weights\n");
        return 2;
    }
    Bytes image{};
    Bytes weights{};
    if (!read_file(argv[1], &image) || !read_file(argv[2], &weights)) {
        std::printf("CROSS_TARGET_ERROR read\n");
        return 2;
    }
    if (weights.size != kElements * sizeof(float)) {
        std::printf("CROSS_TARGET_ERROR weights_size=%u\n", weights.size);
        return 2;
    }

    infr_blob_graph blob{};
    if (infr_blob_graph_open(image.data, image.size, &blob) != INFR_OK) {
        std::printf("CROSS_TARGET_ERROR open\n");
        return 1;
    }
    infr_blob_plan plan{};
    if (infr_blob_graph_plan(&blob, &plan) != INFR_OK) {
        std::printf("CROSS_TARGET_ERROR plan\n");
        return 1;
    }
    if ((plan.external_count != 1U) || (plan.external_bytes != weights.size)) {
        std::printf("CROSS_TARGET_ERROR plan_external count=%u bytes=%llu\n", plan.external_count,
                    static_cast<unsigned long long>(plan.external_bytes));
        return 1;
    }

    infr_graph_slot* slots = static_cast<infr_graph_slot*>(std::calloc(plan.slot_count, sizeof(infr_graph_slot)));
    infr_graph_node* nodes = static_cast<infr_graph_node*>(std::calloc(plan.node_count, sizeof(infr_graph_node)));
    std::uint32_t* edges = static_cast<std::uint32_t*>(std::calloc(plan.edge_count, sizeof(std::uint32_t)));
    unsigned char* params = plan.param_bytes == 0U
                                ? nullptr
                                : static_cast<unsigned char*>(std::calloc(plan.param_bytes, 1U));
    struct ArrayCleanup {
        void* slots;
        void* nodes;
        void* edges;
        void* params;
        ~ArrayCleanup() {
            std::free(slots);
            std::free(nodes);
            std::free(edges);
            std::free(params);
        }
    } arrays{slots, nodes, edges, params};
    (void)arrays;
    if ((slots == nullptr) || (nodes == nullptr) || (edges == nullptr) ||
        ((plan.param_bytes != 0U) && (params == nullptr))) {
        std::printf("CROSS_TARGET_ERROR alloc\n");
        return 1;
    }
    if (infr_blob_graph_build(&blob, slots, plan.slot_count, nodes, plan.node_count, edges, plan.edge_count, params,
                              plan.param_bytes) != INFR_OK) {
        std::printf("CROSS_TARGET_ERROR build\n");
        return 1;
    }
    if (infr_blob_graph_bind_external(&blob, weights.data, weights.size, slots, plan.slot_count) != INFR_OK) {
        std::printf("CROSS_TARGET_ERROR bind\n");
        return 1;
    }
    if (slots[kWeightSlot].external_data != static_cast<const void*>(weights.data)) {
        std::printf("CROSS_TARGET_ERROR bound_pointer\n");
        return 1;
    }

    unsigned char state_bytes[4096] = {};
    unsigned char workspace_bytes[4096] = {};
    infr_state_region state{};
    infr_workspace workspace{};
    if ((infr_state_init(&state, state_bytes, sizeof(state_bytes)) != INFR_OK) ||
        (infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)) != INFR_OK)) {
        std::printf("CROSS_TARGET_ERROR regions\n");
        return 1;
    }
    infr_graph graph{};
    if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, plan.slot_count, nodes, plan.node_count, &workspace, nullptr,
                        &state) != INFR_OK) {
        std::printf("CROSS_TARGET_ERROR graph_init\n");
        return 1;
    }
    const std::uint32_t state_used = static_cast<std::uint32_t>(infr_state_used(&state));
    const int constants_copied = infr_blob_graph_constants_plan(&blob, nullptr, &graph);
    if (infr_kernel_init() != INFR_OK) {
        std::printf("CROSS_TARGET_ERROR kernel_init\n");
        return 1;
    }
    auto* input = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
    if (input == nullptr) {
        std::printf("CROSS_TARGET_ERROR input_data\n");
        return 1;
    }
    for (std::uint32_t i = 0U; i < kElements; ++i) {
        input[i] = static_cast<float>(i + 1U);
    }
    if (infr_graph_forward(&graph) != INFR_OK) {
        std::printf("CROSS_TARGET_ERROR forward\n");
        return 1;
    }
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    if (output == nullptr) {
        std::printf("CROSS_TARGET_ERROR output_data\n");
        return 1;
    }
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::uint32_t i = 0U; i < kElements; ++i) {
        hash ^= static_cast<std::uint64_t>(bits_of(output[i]));
        hash *= 1099511628211ULL;
    }
    std::printf("CROSS_TARGET_OK blob=%u external_count=%u external_bytes=%llu state_used=%u constants=%d "
                "out0=%08x out7=%08x hash=%016llx\n",
                image.size, plan.external_count, static_cast<unsigned long long>(plan.external_bytes), state_used,
                constants_copied, bits_of(output[0]), bits_of(output[kElements - 1U]),
                static_cast<unsigned long long>(hash));
    return 0;
}
