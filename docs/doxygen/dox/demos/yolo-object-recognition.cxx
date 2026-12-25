// yolo-object-recognition.cxx -- run a YOLO-style detector .infr image, then
// pass its boxes and scores to the public greedy NMS call. The same call
// pattern applies once the host YOLOX-Nano reference is exported to .infr.
//
// Build (host): c++ -std=c++17 -I include yolo-object-recognition.cxx -linfinfer_cpp -linfinfer
// Run:          ./yolo-object-recognition <yolo_detector.infr>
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
        std::fprintf(stderr, "usage: %s <yolo_detector.infr>\n", argv[0]);
        return 2;
    }
    const std::vector<unsigned char> bytes = read_file(argv[1]);
    if (bytes.empty()) {
        return fail("read yolo_detector.infr", INFR_ERR_INVALID_ARGUMENT);
    }

    infr_blob_graph blob{};
    int status = infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob);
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

    uint32_t box_slot = 0U;
    uint32_t score_slot = 0U;
    status = infr_blob_graph_slot_index(&blob, "boxes", &box_slot);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_slot_index(boxes)", status);
    }
    status = infr_blob_graph_slot_index(&blob, "scores", &score_slot);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_slot_index(scores)", status);
    }
    if (slots[box_slot].elem_count == 0U || slots[box_slot].elem_count % 4U != 0U) {
        return fail("boxes slot shape", INFR_ERR_INVALID_ARGUMENT);
    }
    const uint32_t box_count = slots[box_slot].elem_count / 4U;
    if (slots[score_slot].elem_count != box_count) {
        return fail("scores slot length", INFR_ERR_INVALID_ARGUMENT);
    }

    uint32_t box_dims[2] = {box_count, 4U};
    uint32_t score_dims[1] = {box_count};
    infr_shape box_shape{};
    infr_shape score_shape{};
    status = infr_shape_init(&box_shape, 2U, box_dims);
    if (status != INFR_OK) {
        return fail("infr_shape_init(boxes)", status);
    }
    status = infr_shape_init(&score_shape, 1U, score_dims);
    if (status != INFR_OK) {
        return fail("infr_shape_init(scores)", status);
    }
    infr_tensor boxes{};
    infr_tensor scores{};
    status = infr_tensor_init(&boxes, infr_graph_slot_data(&graph, box_slot), slots[box_slot].dtype, &box_shape);
    if (status != INFR_OK) {
        return fail("infr_tensor_init(boxes)", status);
    }
    status = infr_tensor_init(&scores, infr_graph_slot_data(&graph, score_slot), slots[score_slot].dtype, &score_shape);
    if (status != INFR_OK) {
        return fail("infr_tensor_init(scores)", status);
    }

    infr_nms_params nms{};
    nms.max_output_size = box_count;
    nms.iou_threshold = 0.45f;
    nms.score_threshold = 0.25f;

    std::vector<float> nms_scratch(3U * box_count, 0.0f);
    infr_workspace nms_workspace{};
    status = infr_workspace_init(&nms_workspace, nms_scratch.data(), nms_scratch.size() * sizeof(float));
    if (status != INFR_OK) {
        return fail("infr_workspace_init(nms)", status);
    }
    std::vector<int32_t> selected(box_count, 0);
    uint32_t selected_count = 0U;
    status = infr_nms_f32(&boxes, &scores, &nms, selected.data(), &selected_count, &nms_workspace);
    if (status != INFR_OK) {
        return fail("infr_nms_f32", status);
    }
    std::printf("yolo detector: OK (%u slots, %u nodes, selected boxes: %u)\n", plan.slot_count, plan.node_count,
                selected_count);
    return 0;
}
