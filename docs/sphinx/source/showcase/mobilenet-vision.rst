A real MobileNetV3-Small on MCU: resolution is a memory setting
===============================================================

.. admonition:: Scope of this page

   **Answers:** what a real pretrained MobileNetV3-Small run proves on emulated
   Cortex-M targets, how input resolution changes the activation arena while the
   blob stays fixed, and how that memory decision connects to profile planning.
   **Not here:** a full ImageNet accuracy benchmark, a target run at every
   resolution, or chip timing. For the capacity-first plan story, see
   :doc:`profile-fit`.

**A real pretrained MobileNetV3-Small backbone runs bit-identically on emulated
Cortex-M4 and Cortex-M7 targets; shrinking the input from 96×96 to 32×32 cuts the
peak arena from 105,984 to 11,776 floats while the exported blob stays unchanged.**

**Where it ran:** ``host`` reference plus ``emulated`` QEMU targets for the
backbone run. The resolution/arena table is a host export/import measurement;
running the seven-resolution sweep on target is **not yet** done.

.. _fig-mobilenet-arena:

.. figure:: ../../images/ALL_mobilenet_arena.png
   :alt: MobileNetV3-Small arena floats falling with input resolution against a quadratic reference
   :width: 92%

   The left panel plots the measured peak arena floats at 96, 80, 64, 56, 48, 40
   and 32 pixels against the quadratic reference; the right panel shows how much
   of the 96×96 arena remains. The blob is 10,112,128 B at every resolution and
   is byte-identical across the sweep. The figure does **not** show ImageNet
   accuracy, a target run at these resolutions, or chip time.

One idea
--------

A convolutional network's weight bytes are fixed by its filters, but its
activation arena grows with the area of the feature maps. Input resolution is
therefore a deployment-side memory parameter, not a property baked into the
model blob. The same real export can be placed into a tight MCU memory window or
an application-class SoC by choosing the resolution and checking the resulting
arena before flashing.

That is also the plan-first question the profile machinery asks: a profile
declares capacities and budgets, plan preflight reports the translated graph and
workspace needs against them, and a demand-driven profile sweep can search a
slot/node grid and report the budget verdict without editing repository profiles.
The resolution decision and the profile decision are separate inputs to the same
pre-flash check.

What the real model shows
-------------------------

The target run uses timm's ``mobilenetv3_small_050`` backbone without the
1000-class classifier head: 568,224 parameters in a 2,270,992 B blob. It is
exported from PyTorch, imported by the ONNX subset importer, and executed from
the blob on ``m4-an386`` and ``m7-an500``; both target outputs are bit-identical
to the host run of the same chain.

.. list-table:: Real-model facts
   :header-rows: 1
   :widths: 36 28 36

   * - Field
     - Value
     - Evidence
   * - Backbone parameters / blob
     - 568,224 / 2,270,992 B
     - timm ``mobilenetv3_small_050``, no classifier head
   * - Target agreement
     - bit-identical to host
     - ``m4-an386`` and ``m7-an500`` emulated runs
   * - Host worst absolute difference vs PyTorch
     - 1.02e-3 on values around 1.6e2
     - 6e-6 relative; float32 accumulation order
   * - 1000-class head at 96×96
     - ONNX Runtime 5.86e-3 vs PyTorch 2.49e-2
     - head compared on host; residual is accumulation order
   * - Resolution sweep blob
     - 10,112,128 B at all seven resolutions
     - byte-identical across resolutions

.. list-table:: Resolution and peak arena
   :header-rows: 1
   :widths: 30 26 44

   * - Input resolution
     - Peak arena (floats)
     - Relative to 96×96
   * - 96
     - 105,984
     - 100.0%
   * - 80
     - 73,600
     - 69.4%
   * - 64
     - 47,104
     - 44.4% (96→64 is 2.25× = (96/64)²)
   * - 56
     - 36,064
     - 34.0%
   * - 48
     - 26,496
     - 25.0%
   * - 40
     - 20,704
     - 19.5%
   * - 32
     - 11,776
     - 11.1%

**Model provenance and licence:** MobileNetV3 model definitions come from
torchvision (BSD-3-Clause) and timm (Apache-2.0); the exported checkpoints use
pretrained ImageNet weights. The input is a deterministic ramp, not an image from
a dataset, and no ImageNet accuracy claim is made.

Minimal C/C++ example
---------------------

The device program opens the imported blob, runs one forward pass and reads the
output slot. The exported graph's input/output slot names come from the export;
the committed fixture uses ``input`` and ``logits``.

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include <stdint.h>
   #include <stdio.h>
   #include "mobilenet.h"            // xxd -i mobilenet.infr > mobilenet.h

   static infr_graph_slot slots[INFR_GRAPH_MAX_SLOTS];
   static infr_graph_node nodes[INFR_GRAPH_MAX_NODES];
   static uint32_t edges[2048];
   static uint64_t params[PARAM_WORDS];
   static unsigned char workspace_mem[WORKSPACE_BYTES];
   static unsigned char state_mem[STATE_BYTES];

   int main(void)
   {
       infr_blob_graph blob{};
       if (infr_blob_graph_open(mobilenet_infr, mobilenet_infr_len, &blob) != INFR_OK) {
           return 1;
       }
       infr_blob_plan plan{};
       if (infr_blob_graph_plan(&blob, &plan) != INFR_OK) {
           return 1;
       }
       if (infr_blob_graph_build(&blob, slots, plan.slot_count, nodes, plan.node_count,
                                 edges, plan.edge_count, params, plan.param_bytes) != INFR_OK) {
           return 1;
       }

       infr_workspace ws{};
       infr_state_region state{};
       infr_workspace_init(&ws, workspace_mem, sizeof workspace_mem);
       infr_state_init(&state, state_mem, sizeof state_mem);
       infr_kernel_init();

       infr_graph graph{};
       if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, plan.slot_count,
                           nodes, plan.node_count, &ws, nullptr, &state) != INFR_OK) {
           return 1;
       }
       infr_blob_graph_constants(&blob, &graph);
       infr_state_seal(&state);

       // front-end: fill the input slot with the chosen-resolution ramp
       infr_graph_forward(&graph);

       uint32_t out_slot = 0;
       infr_blob_graph_slot_index(&blob, "logits", &out_slot);
       printf("mobile net forward: OK (%u slots, %u nodes)\r\n",
              plan.slot_count, plan.node_count);
       for (;;) { /* read and consume the output features */ }
   }

Build, flash, run
-----------------

1. Convert the artifact: ``xxd -i mobilenet.infr > mobilenet.h``.
2. Build for the board:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o mobilenet.elf

3. Flash and open UART at 115200 baud:

   .. code-block:: sh

      openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program mobilenet.elf verify reset exit"

4. Run the same source with the host compiler to check the output against the
   host reference before moving to the board.

What you see
------------

.. code-block:: text

   mobile net forward: OK (slots/nodes reported by the plan)

The visible result is the real-model agreement table and the arena curve above;
the program prints the plan counts and an OK verdict after one forward pass.

Profile fit at a glance
-----------------------

- Resolution changes the activation arena, so the peak arena floats are an input
  to a capacity/budget conversation; the blob itself stays 10,112,128 B.
- The profile sweep reports capacity and budget verdicts before flashing: it
  compares a plan's slot/node demand and workspace with a profile's declared
  limits and arena budget, and writes a recommendation without editing profiles.
- On this page the resolution sweep is host-only; a target run at all seven
  resolutions and a physical-part latency/memory measurement are **not yet** done.
- See :doc:`profile-fit` for the demand-driven capacity search and
  :doc:`../architecture/graph-and-memory` for the profile contract.

Honest edge
-----------

- **Not an accuracy benchmark.** The input is a deterministic ramp; there is no
  ImageNet or task-accuracy claim.
- **Backbone only on target.** The target run uses the timm backbone without the
  1000-class head; the head comparison is host-side.
- **Resolution sweep is host-side.** No QEMU/target run exists at the seven
  resolutions yet; the arena is a host export/import fact.
- **Not a chip memory datasheet.** The 4 MB comparison window used for the
  resolution discussion is the QEMU MPS2 memory map, not a datasheet for a part.
- **No chip time.** No cycle, throughput or L4/L5 performance number is claimed.
- **No camera pipeline.** Image capture, resize and display are caller-side code
  outside the runtime.

Deep dive
---------

- The graph and memory-leg design is in :doc:`../architecture/graph-and-memory`.
- The capacity/profile contract is in
  :doc:`../architecture/graph-and-memory` and :doc:`profile-fit`.
- How to read structural numbers without turning them into silicon claims is in
  :doc:`../guides/verify-measure-claim`.
