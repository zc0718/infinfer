YOLO in real photos: bears, beds and skis — and the device path
===============================================================

.. admonition:: Scope of this page

   **Answers:** how a YOLO-family detector looks in a real image, how the same
   graph→boxes→NMS contract is written in C/C++ on a device, and what is still
   missing before this exact model runs on a board.
   **Not here:** an mAP benchmark, a camera pipeline, or a claim that the host
   reference model has already been converted to ``.infr``.

**A real YOLOX-Nano model finds bears, beds, potted plants, people and skis in COCO
images — the visible result is the animation below; the device contract is one
portable graph plus a selection step.**

**Where it ran:** ``host`` reference (YOLOX-Nano ONNX, 416×416, CPU inference) plus an
emulated YOLO-style int8 detector/NMS graph. Bringing the exact YOLOX-Nano graph to
``.infr`` and measuring it on a physical board is **not yet** done.

.. _fig-yolo-result:

.. figure:: ../../images/ALL_yolo_object_recognition.gif
   :alt: Animated COCO sample images with real YOLOX-Nano boxes and labels
   :width: 92%

   Three COCO val2017 sample images with the highest-scoring detections from a real
   YOLOX-Nano ONNX forward pass (416×416 input, score threshold 0.25, NMS IoU 0.45),
   rendered locally on CPU. The animation does **not** show a camera stream, a device
   runtime, or an mAP evaluation; it is an illustration of the host reference model.

One idea
--------

A YOLO-family detector does two jobs in one pass: it predicts candidate boxes with
class scores on a grid, then a small selection step keeps the best boxes and removes
overlaps. The interesting engineering question is not the box-drawing code; it is
whether the model's graph can run through the same slot/node/tensor contracts on a
microcontroller and on an application processor without rewriting the post-processing
for each target.

The host reference answers the first half with a real, publicly licensed model. The
device example below shows the second half as ordinary C/C++ using the public graph
and NMS calls.

What the host reference saw
---------------------------

The local validation ran YOLOX-Nano (Apache-2.0, 3.5 MB ONNX, 416×416 input) on three
COCO val2017 sample images. The selected detections at score threshold 0.25 and NMS
IoU 0.45 were:

.. list-table:: Host reference detections (example frames)
   :header-rows: 1
   :widths: 20 42 38

   * - Image
     - Selected classes (score)
     - What it illustrates
   * - 000000000285
     - bear (0.951)
     - one large object
   * - 000000000632
     - bed (0.876), potted plant (0.794), chair (0.463), …
     - multiple classes and overlapping boxes
   * - 000000000785
     - person (0.887), skis (0.745)
     - small object set with different scales

The model and data provenance, kept deliberately explicit:

- **Model:** YOLOX-Nano ONNX from Megvii-BaseDetection/YOLOX, Apache-2.0.
- **Images:** COCO val2017 sample images; attribution and dataset terms belong to the
  COCO project. These are illustrative frames, not a validation split.
- **Pipeline:** RGB resize with aspect-preserving padding to 416×416 (pad value 114),
  ONNX Runtime CPU forward pass, grid decode, score threshold 0.25, greedy NMS IoU
  0.45.
- **Reproducibility:** the local validation record includes the model SHA-256 and the
  selected boxes/scores for the three frames.

Minimal C/C++ example
---------------------

The device side uses a YOLO-style detector graph (``yolo_detector.infr``) followed by
the public NMS call. The same structure applies once the exact host reference graph is
exported to the portable artifact. Convert the artifact once and flash the firmware:

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include <stdint.h>
   #include <stdio.h>
   #include "yolo_detector.h"        // xxd -i yolo_detector.infr > yolo_detector.h

   static infr_graph_slot slots[INFR_GRAPH_MAX_SLOTS];
   static infr_graph_node nodes[INFR_GRAPH_MAX_NODES];
   static uint32_t edges[1024];
   static uint64_t params[PARAM_WORDS];
   static unsigned char workspace_mem[WORKSPACE_BYTES];
   static unsigned char state_mem[STATE_BYTES];
   static int32_t selected[MAX_BOXES];

   int main(void)
   {
       infr_blob_graph blob{};
       infr_blob_graph_open(yolo_detector_infr, yolo_detector_infr_len, &blob);
       infr_blob_plan plan{};
       infr_blob_graph_plan(&blob, &plan);
       infr_blob_graph_build(&blob, slots, plan.slot_count, nodes, plan.node_count,
                             edges, plan.edge_count, params, plan.param_bytes);

       infr_workspace ws{};
       infr_state_region state{};
       infr_workspace_init(&ws, workspace_mem, sizeof workspace_mem);
       infr_state_init(&state, state_mem, sizeof state_mem);
       infr_kernel_init();

       infr_graph graph{};
       infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, plan.slot_count,
                       nodes, plan.node_count, &ws, nullptr, &state);
       infr_blob_graph_constants(&blob, &graph);
       infr_state_seal(&state);

       // front-end: fill the detector input tensor (for example 1x3x416x416)
       // then run the graph and select boxes
       infr_graph_forward(&graph);

       infr_nms_params nms{};
       nms.max_output_size = MAX_BOXES;
       nms.iou_threshold = 0.45f;
       nms.score_threshold = 0.25f;

       uint32_t count = 0;
       uint32_t box_slot = 0, score_slot = 0;
       infr_blob_graph_slot_index(&blob, "boxes", &box_slot);
       infr_blob_graph_slot_index(&blob, "scores", &score_slot);

       uint32_t box_dims[2] = {DETECTION_COUNT, 4};
       uint32_t score_dims[1] = {DETECTION_COUNT};
       infr_shape box_shape{}, score_shape{};
       infr_shape_init(&box_shape, 2, box_dims);
       infr_shape_init(&score_shape, 1, score_dims);
       infr_tensor boxes{}, scores{};
       infr_tensor_init(&boxes, infr_graph_slot_data(&graph, box_slot),
                        INFR_DTYPE_F32, &box_shape);
       infr_tensor_init(&scores, infr_graph_slot_data(&graph, score_slot),
                        INFR_DTYPE_F32, &score_shape);
       infr_nms_f32(&boxes, &scores, &nms, selected, &count, &ws);
       printf("selected boxes: %u\r\n", count);
       for (;;) { /* send or display selected boxes */ }
   }

Build, flash, run
-----------------

1. Convert the model artifact: ``xxd -i yolo_detector.infr > yolo_detector.h``.
2. Build for the target with the SDK headers and library:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o yolo_detector.elf

3. Flash and run the board, or compile the same source for Linux with
   ``aarch64-linux-gnu-gcc`` and copy it to the target. The output is the selected
   box count and the class/score list over UART/stdout.

4. For the host reference shown in the animation, run the YOLOX-Nano ONNX model with
   ONNX Runtime on a machine with a camera or sample images; the device program above
   does not call Python or ONNX Runtime.

What to check
-------------

- The host reference proves that the visible boxes come from a real model forward pass,
  not hand-drawn labels.
- The device example proves the call pattern: one portable graph, one NMS call, no
  target-specific post-processing code.
- The ARTIFACT export of this exact YOLOX-Nano graph is **not yet** in the portable
  path; use :doc:`vision-detector` for the currently measured YOLO-style int8 graph on
  an emulated Cortex-M4 (where the detector cost is above a 30 fps budget).

Honest edge
-----------

- **Not an mAP claim.** No accuracy metric is claimed for the sample frames or for the
  YOLOX-Nano model on a validation split.
- **Not a board claim.** The GIF is a host reference; the device example is not a
  measured physical-board latency or memory result.
- **Not the exact model on device.** The host YOLOX-Nano ONNX graph and the emulated
  YOLO-style fixture are two rungs: the first proves the real model and visual result;
  the second proves the portable graph/NMS contract.
- **Not a camera pipeline.** Image capture, resize, letterbox padding and display are
  caller-side code outside the runtime.
- **Not a fixed 30 fps promise.** The emulated detector cost in
  :doc:`vision-detector` is above the 30 fps budget; a faster application-class SoC is
  a separate design.

Deep dive
---------

- The abstract graph/kernel/NMS structure is in :doc:`../architecture/principles`.
- The measured detector/NMS cost and its honest budget comparison are in
  :doc:`vision-detector`.
- For the portable-artifact path from a model to a runtime graph, see
  :doc:`../guides/model-to-infr-runtime`.
