// Structural plan consumer for a real HuggingFace MiniMind container.
//
// The harness only calls the product open/preflight/plan-report APIs.  It is
// compiled twice by the Python driver -- once with the default profile limits
// and once with the SoC profile limits -- so the same real graph shows both the
// capacity deficit on the default build and the actual plan on the SoC profile.
// It makes no execution, accuracy or performance claim.
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <infinfer/format/blob_graph.h>
#include <infinfer/runtime/graph_exec.h>
#include <infinfer/runtime/state.h>
#include <infinfer/runtime/workspace.h>

namespace {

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

void print_report(const char* prefix, const infr_plan_report& report) {
    std::printf("%s_struct_size=%u\n", prefix, report.struct_size);
    std::printf("%s_version=%u\n", prefix, report.version);
    std::printf("%s_pass_mask=%u\n", prefix, report.pass_mask);
    std::printf("%s_slot_count=%u\n", prefix, report.slot_count);
    std::printf("%s_node_count=%u\n", prefix, report.node_count);
    std::printf("%s_edge_count=%u\n", prefix, report.edge_count);
    std::printf("%s_param_bytes=%u\n", prefix, report.param_bytes);
    std::printf("%s_external_count=%u\n", prefix, report.external_count);
    std::printf("%s_external_bytes=%llu\n", prefix, static_cast<unsigned long long>(report.external_bytes));
    std::printf("%s_prepack_bytes=%u\n", prefix, report.prepack_bytes);
    std::printf("%s_state_floor=%u\n", prefix, report.state_floor);
    std::printf("%s_state_peak=%u\n", prefix, report.state_peak);
    std::printf("%s_workspace_floor=%u\n", prefix, report.workspace_floor);
    std::printf("%s_workspace_peak=%u\n", prefix, report.workspace_peak);
    std::printf("%s_scratch_peak=%u\n", prefix, report.scratch_peak);
    std::printf("%s_reused_slot_count=%u\n", prefix, report.reused_slot_count);
    std::printf("%s_alias_count=%u\n", prefix, report.alias_count);
    std::printf("%s_dropped_node_count=%u\n", prefix, report.dropped_node_count);
    std::printf("%s_decision_count=%u\n", prefix, report.decision_count);
    std::printf("%s_hint_state=%u\n", prefix, report.hint_state);
    std::printf("%s_hint_mismatch_mask=%u\n", prefix, report.hint_mismatch_mask);
}

} // namespace

int main(int argc, char** argv) {
    if ((argc != 3) && (argc != 4)) {
        std::printf("ERROR usage=blob,weights[,logits_out]\n");
        return 2;
    }
    Bytes image{};
    Bytes weights{};
    if (!read_file(argv[1], &image) || !read_file(argv[2], &weights)) {
        std::printf("ERROR read\n");
        return 2;
    }

    infr_blob_graph blob{};
    const infr_status open_status =
        infr_blob_graph_open(image.data, image.size, &blob);
    std::printf("capacity_slots=%u\n", static_cast<unsigned>(INFR_GRAPH_MAX_SLOTS));
    std::printf("capacity_nodes=%u\n", static_cast<unsigned>(INFR_GRAPH_MAX_NODES));
    std::printf("open_rc=%d\n", static_cast<int>(open_status));
    if (open_status != INFR_OK) {
        return 0;
    }

    infr_plan_preflight preflight{};
    const infr_status preflight_status = infr_blob_graph_plan_preflight(&blob, &preflight);
    std::printf("preflight_rc=%d\n", static_cast<int>(preflight_status));
    std::printf("preflight_slot_count=%u\n", preflight.plan.slot_count);
    std::printf("preflight_node_count=%u\n", preflight.plan.node_count);
    std::printf("preflight_edge_count=%u\n", preflight.plan.edge_count);
    std::printf("preflight_param_bytes=%u\n", preflight.plan.param_bytes);
    std::printf("preflight_state_bytes=%u\n", preflight.plan.state_bytes);
    std::printf("preflight_workspace_bytes=%u\n", preflight.plan.workspace_bytes);
    std::printf("preflight_available_slots=%u\n", preflight.available_slots);
    std::printf("preflight_available_nodes=%u\n", preflight.available_nodes);
    std::printf("preflight_deficit_slots=%u\n", preflight.deficit_slots);
    std::printf("preflight_deficit_nodes=%u\n", preflight.deficit_nodes);

    infr_plan_report p0{};
    const infr_status p0_status = infr_blob_graph_plan_report(&blob, nullptr, &p0, nullptr);
    std::printf("p0_rc=%d\n", static_cast<int>(p0_status));
    if (p0_status == INFR_OK) {
        print_report("p0", p0);
    }

    infr_plan_options options{};
    options.struct_size = static_cast<std::uint32_t>(sizeof(options));
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE);
    infr_plan_report p1{};
    const infr_status p1_status = infr_blob_graph_plan_report(&blob, &options, &p1, nullptr);
    std::printf("p1_rc=%d\n", static_cast<int>(p1_status));
    if (p1_status == INFR_OK) {
        print_report("p1", p1);
    }

    // Bind the declared external weights and initialize a graph only to read
    // the actual leg usage after binding; no forward pass is run.
    infr_blob_plan plan{};
    const infr_status plan_status = infr_blob_graph_plan(&blob, &plan);
    std::printf("bound_plan_rc=%d\n", static_cast<int>(plan_status));
    if (plan_status == INFR_OK) {
        auto* slots = static_cast<infr_graph_slot*>(std::calloc(plan.slot_count, sizeof(infr_graph_slot)));
        auto* nodes = static_cast<infr_graph_node*>(std::calloc(plan.node_count, sizeof(infr_graph_node)));
        auto* edges = static_cast<std::uint32_t*>(std::calloc(plan.edge_count, sizeof(std::uint32_t)));
        auto* params = plan.param_bytes == 0U
                           ? nullptr
                           : static_cast<unsigned char*>(std::calloc(plan.param_bytes, 1U));
        /* The plan's workspace floor accounts for slot buffers, not the runtime
         * scratch a handler may borrow during a forward (G1).  Keep one MiB of
         * headroom so the same harness can execute embedded-constant graphs as
         * well as external-weight graphs whose non-external floor leaves room.
         *
         * 计划的 workspace 下界只算槽缓冲，不算前向中处理器借用的暂存（G1）。
         * 留 1 MiB 余量，让同一个骨架既能跑外置权重图（其非外置下界本身留了
         * 空间），也能跑内嵌常量图。 */
        const std::size_t workspace_bytes =
            (plan.workspace_bytes == 0U ? 1U : plan.workspace_bytes) + (1U << 20U);
        const std::size_t state_bytes = (plan.state_bytes == 0U ? 64U : plan.state_bytes) + 64U;
        auto* workspace_mem = static_cast<unsigned char*>(std::calloc(workspace_bytes, 1U));
        auto* state_mem = static_cast<unsigned char*>(std::calloc(state_bytes, 1U));
        if ((slots == nullptr) || (nodes == nullptr) || (edges == nullptr) ||
            ((plan.param_bytes != 0U) && (params == nullptr)) ||
            (workspace_mem == nullptr) || (state_mem == nullptr)) {
            std::printf("bound_rc=%d\n", static_cast<int>(INFR_ERR_BUFFER_TOO_SMALL));
        } else {
            infr_status status = infr_blob_graph_build(
                &blob, slots, plan.slot_count, nodes, plan.node_count, edges, plan.edge_count, params,
                plan.param_bytes);
            std::printf("bound_build_rc=%d\n", static_cast<int>(status));
            if (status == INFR_OK) {
                status = infr_blob_graph_bind_external(
                    &blob, weights.data, weights.size, slots, plan.slot_count);
                std::printf("bound_bind_rc=%d\n", static_cast<int>(status));
            }
            if (status == INFR_OK) {
                infr_workspace workspace{};
                infr_state_region state{};
                const infr_status ws_status = infr_workspace_init(&workspace, workspace_mem, workspace_bytes);
                const infr_status state_status = infr_state_init(&state, state_mem, state_bytes);
                std::printf("bound_region_rc=%d,%d\n", static_cast<int>(ws_status), static_cast<int>(state_status));
                if ((ws_status == INFR_OK) && (state_status == INFR_OK)) {
                    infr_graph graph{};
                    const infr_status graph_status = infr_graph_init(
                        &graph, INFR_GRAPH_EVAL, slots, plan.slot_count, nodes, plan.node_count,
                        &workspace, nullptr, &state);
                    std::printf("bound_graph_init_rc=%d\n", static_cast<int>(graph_status));
                    if (graph_status == INFR_OK) {
                        std::printf("bound_slot_count=%u\n", graph.slot_count);
                        std::printf("bound_node_count=%u\n", graph.node_count);
                        std::printf("bound_workspace_used=%u\n", infr_workspace_used(&workspace));
                        std::printf("bound_state_used=%u\n", infr_state_used(&state));
                        if (argc == 4) {
                            const int32_t copied = infr_blob_graph_constants(&blob, &graph);
                            const infr_status seal_status = infr_state_seal(&state);
                            int32_t forward_status = INFR_ERR_INVALID_ARGUMENT;
                            std::printf("forward_constants=%d\n", static_cast<int>(copied));
                            if ((copied >= 0) && (seal_status == INFR_OK)) {
                                forward_status = infr_graph_forward(&graph);
                            }
                            std::printf("forward_rc=%d\n", static_cast<int>(forward_status));
                            if (forward_status == INFR_OK) {
                                infr_blob_node last{};
                                infr_blob_slot leaf{};
                                const infr_status last_status =
                                    infr_blob_graph_node(&blob, blob.node_count - 1U, &last);
                                const infr_status leaf_status =
                                    (last_status == INFR_OK) && (last.output_count == 1U)
                                        ? infr_blob_graph_slot(&blob, last.outputs[0], &leaf)
                                        : last_status;
                                std::uint32_t count = 1U;
                                for (std::uint32_t axis = 0U; axis < leaf.rank; ++axis) {
                                    count *= leaf.dims[axis];
                                }
                                const std::uint32_t element_bytes =
                                    leaf.dtype == INFR_DTYPE_F16 ? 2U
                                    : leaf.dtype == INFR_DTYPE_F32 ? 4U
                                    : 0U;
                                const void* leaf_data =
                                    (leaf_status == INFR_OK) ? infr_graph_slot_data(&graph, last.outputs[0])
                                                             : nullptr;
                                std::printf("forward_leaf_dtype=%u\n", static_cast<unsigned>(leaf.dtype));
                                std::printf("forward_leaf_count=%u\n", count);
                                if ((leaf_status == INFR_OK) && (leaf_data != nullptr) &&
                                    (element_bytes != 0U)) {
                                    FILE* out = std::fopen(argv[3], "wb");
                                    if (out != nullptr) {
                                        const std::size_t bytes =
                                            static_cast<std::size_t>(count) * element_bytes;
                                        const std::size_t written = std::fwrite(leaf_data, 1U, bytes, out);
                                        std::fclose(out);
                                        std::printf("forward_write_ok=%d\n", written == bytes ? 1 : 0);
                                    } else {
                                        std::printf("forward_write_ok=0\n");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        std::free(slots);
        std::free(nodes);
        std::free(edges);
        std::free(params);
        std::free(workspace_mem);
        std::free(state_mem);
    }

    return 0;
}
