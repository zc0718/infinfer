Detector + NMS on Cortex-M4: why 30 fps is out of reach
=======================================================

.. admonition:: Scope of this page

   **Answers:** what the detector plus NMS branch runs, how its instruction-cost story
   compares with a 30 fps budget, how the device C/C++ path is shaped, and what is
   deliberately not claimed.
   **Not here:** mAP accuracy, training a detector, or chip timing. For the
   approachable visual stories, start with :doc:`digit-recognizer` or
   :doc:`yolo-object-recognition`.

**A detections-and-selection pipeline on a fixed int8 fixture: 54 nodes and 70 slots,
with a measured Cortex-M4 cost that does not fit a 30 fps frame budget.**

**Where it ran:** ``host`` + ``emulated`` (QEMU ``m4-an386``); the detector and NMS
chains pass on the host and on that target. **Cortex-M4 does not reach 30 fps** for
this pipeline, and there is **no mAP claim**.

.. _fig-detector-boxes:

.. figure:: ../../images/ALL_detector_boxes.png
   :alt: Input fixture image with the selected detector boxes and scores
   :width: 58%

   Committed detector fixture after NMS: the selected boxes are drawn over the fixture
   image. The figure does **not** show mAP, a trained detector, or ground-truth
   accuracy; the weights are fixed-seed fixture values.

One idea
--------

A detector proposes many overlapping boxes per cell; **non-maximum suppression (NMS)**
is the post-processing step that keeps the highest-scoring box and removes boxes that
overlap it. The library's NMS kernel returns selected indices, so the rule is testable
without a floating-point graphics stack. This branch is marked **Advanced** because it
is about graph throughput and selection mechanics; the approachable entry to vision is
:doc:`digit-recognizer` (and the real-model host illustration is
:doc:`yolo-object-recognition`).

Minimal C/C++ example
---------------------

The detector graph runs first; NMS consumes its `[count, 4]` boxes and `[count]`
scores. Box corner order is `[y1, x1, y2, x2]`, matching the NMS contract.

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include <stdint.h>
   #include <stdio.h>
   #include "detector.h"             // xxd -i detector.infr > detector.h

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
       infr_blob_graph_open(detector_infr, detector_infr_len, &blob);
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

       // fill the detector input slot with the same fixed input, then run
       infr_graph_forward(&graph);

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

       infr_nms_params nms{};
       nms.max_output_size = MAX_BOXES;
       nms.iou_threshold = 0.45f;
       nms.score_threshold = 0.25f;
       uint32_t count = 0;
       infr_nms_f32(&boxes, &scores, &nms, selected, &count, &ws);
       printf("selected boxes: %u\r\n", count);
       for (uint32_t i = 0; i < count; ++i) {
           printf("%d ", (int)selected[i]);
       }
       printf("\r\n");
       for (;;) { /* send selected indices to the display/consumer */ }
   }

Build, flash, run
-----------------

1. Convert the artifact: ``xxd -i detector.infr > detector.h``.
2. Build for the board:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o detector.elf

3. Flash and open UART at 115200 baud:

   .. code-block:: sh

      openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program detector.elf verify reset exit"

4. Run the same source with the host compiler to verify the selected box count and
   indices before moving to the board.

What the fixture proves
-----------------------

The detector is a YOLO-style graph stored as an int8-weight artifact of 11,488 B
(fp32: 27,192 B) with a 60 KiB arena. The weights are a fixed-seed fixture, so the
figure is an illustration of the pipeline, not a trained model evaluation. The 13
selected boxes and scores are the expected NMS selection.

The budget column uses 64 MHz at IPC=1 divided by 30 frames per second. The instruction
counts are recorded measurements from the target chain and the A/B record: both
detector figures are above budget, while NMS alone is below it.

.. list-table:: Instruction counts and the 30 fps budget
   :header-rows: 1
   :widths: 22 18 15 15 12 18

   * - Case
     - Board
     - Instructions
     - 30 fps budget
     - Ratio
     - Source
   * - detector_i8
     - QEMU Cortex-M4
     - 28,266,261
     - 2,133,333
     - 13.25×
     - target count
   * - detector_i8
     - Renode STM32F407
     - 48,646,710
     - 2,133,333
     - 22.80×
     - A/B record
   * - NMS
     - QEMU Cortex-M4
     - 147,093
     - 2,133,333
     - 0.07×
     - target count

.. _fig-vision-budget:

.. figure:: ../../images/ALL_vision_budget.png
   :alt: Instruction counts for detector and NMS against the 30 fps budget
   :width: 92%

   Instruction counts on a log scale against the 30 fps budget line. This is an
   instruction-count comparison, **not** chip time or throughput; the figure does
   **not** promise a frame rate on any physical part.

Honest edge
-----------

- **Not a trained detector.** The weights are a committed fixed-seed fixture.
- **Not an mAP evaluation.** No accuracy metric is claimed; the fixture checks
  arithmetic and selection, not model quality.
- **Not a 30 fps promise on Cortex-M4.** The recorded instruction counts are above the
  30 fps budget; a faster application-class core is a separate design.
- **Not a chip-time measurement.** Instruction counts in QEMU/Renode are not cycles or
  wall-clock latency.
- **Not a physical-part memory claim.** A trained detector's flash/RAM budget is
  **not yet** measured.

Deep dive
---------

- The graph, kernel and NMS abstractions are in :doc:`../architecture/principles`.
- How to read instruction counts without turning them into chip time is in
  :doc:`../guides/verify-measure-claim`.
- For a real YOLO-family reference image and its provenance, see
  :doc:`yolo-object-recognition`.
