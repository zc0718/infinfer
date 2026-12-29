// yolo-object-recognition.cxx -- run a YOLO-style detector .infr image, then
// pass its boxes and scores to the public greedy NMS call. The same call
// pattern applies once the host YOLOX-Nano reference is exported to .infr.
//
// Build (host): c++ -std=c++17 -I include yolo-object-recognition.cxx -linfinfer_cpp -linfinfer
// Run:          ./yolo-object-recognition <yolo_detector.infr>
#include <infinfer/infinfer.h>

#include "demo_common.hxx"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <yolo_detector.infr>\n", argv[0]);
        return 2;
    }
    const std::vector<unsigned char> bytes = demo::read_file(argv[1]);
    if (bytes.empty()) {
        return demo::fail("read yolo_detector.infr", INFR_ERR_INVALID_ARGUMENT);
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
    int status = infr_blob_graph_slot_index(&blob, "input", &input_slot);
    if (status == INFR_OK) {
        demo::fill_input(slots[input_slot], infr_graph_slot_data(&graph, input_slot), 16U);
    }
    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return demo::fail("infr_graph_forward", status);
    }

    uint32_t box_slot = 0U;
    uint32_t score_slot = 0U;
    status = infr_blob_graph_slot_index(&blob, "boxes", &box_slot);
    if (status != INFR_OK) {
        return demo::fail("infr_blob_graph_slot_index(boxes)", status);
    }
    status = infr_blob_graph_slot_index(&blob, "scores", &score_slot);
    if (status != INFR_OK) {
        return demo::fail("infr_blob_graph_slot_index(scores)", status);
    }
    if (slots[box_slot].elem_count == 0U || slots[box_slot].elem_count % 4U != 0U) {
        return demo::fail("boxes slot shape", INFR_ERR_INVALID_ARGUMENT);
    }
    const uint32_t box_count = slots[box_slot].elem_count / 4U;
    if (slots[score_slot].elem_count != box_count) {
        return demo::fail("scores slot length", INFR_ERR_INVALID_ARGUMENT);
    }

    uint32_t box_dims[2] = {box_count, 4U};
    uint32_t score_dims[1] = {box_count};
    infr_shape box_shape{};
    infr_shape score_shape{};
    status = infr_shape_init(&box_shape, 2U, box_dims);
    if (status != INFR_OK) {
        return demo::fail("infr_shape_init(boxes)", status);
    }
    status = infr_shape_init(&score_shape, 1U, score_dims);
    if (status != INFR_OK) {
        return demo::fail("infr_shape_init(scores)", status);
    }
    infr_tensor boxes{};
    infr_tensor scores{};
    status = infr_tensor_init(&boxes, infr_graph_slot_data(&graph, box_slot), slots[box_slot].dtype, &box_shape);
    if (status != INFR_OK) {
        return demo::fail("infr_tensor_init(boxes)", status);
    }
    status = infr_tensor_init(&scores, infr_graph_slot_data(&graph, score_slot), slots[score_slot].dtype, &score_shape);
    if (status != INFR_OK) {
        return demo::fail("infr_tensor_init(scores)", status);
    }

    infr_nms_params nms{};
    nms.max_output_size = box_count;
    nms.iou_threshold = 0.45f;
    nms.score_threshold = 0.25f;

    std::vector<float> nms_scratch(3U * box_count, 0.0f);
    infr_workspace nms_workspace{};
    status = infr_workspace_init(&nms_workspace, nms_scratch.data(), nms_scratch.size() * sizeof(float));
    if (status != INFR_OK) {
        return demo::fail("infr_workspace_init(nms)", status);
    }
    std::vector<int32_t> selected(box_count, 0);
    uint32_t selected_count = 0U;
    status = infr_nms_f32(&boxes, &scores, &nms, selected.data(), &selected_count, &nms_workspace);
    if (status != INFR_OK) {
        return demo::fail("infr_nms_f32", status);
    }
    std::printf("yolo detector: OK (%u slots, %u nodes, selected boxes: %u)\n", plan.slot_count, plan.node_count,
                selected_count);
    return 0;
}
