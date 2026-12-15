Always-on keyword spotting: a 20 ms budget the M4 misses
========================================================

.. admonition:: Scope of this page

   **Answers:** what the audio story runs, how its input timeline and instruction
   budget are defined, how to run the int8 graph on a board, and what the recorded
   target count says.
   **Not here:** recognition accuracy, microphone/ADC front-end claims, or chip timing
   (see :doc:`../getting-started/scope` and :doc:`../evidence/evidence`).

**A real exported int8 keyword model — 49 by 40 feature frames and four logits — runs
through the same composition layer as a 20 ms always-on window; on the recorded M4
target its instruction count is above budget.**

**Where it ran:** ``host`` + ``emulated`` (QEMU ``m4-an386``). The target chain passes
on both; its recorded count is 1.65 M instructions against a 20 ms budget of 1.28 M at
64 MHz, IPC=1.

.. _fig-audio-timeline:

.. figure:: ../../images/ALL_audio_timeline.png
   :alt: Three overlapping 30 ms windows with a 20 ms hop feeding one inference
   :width: 92%

   The timeline shows the 30 ms window and 20 ms hop that produce overlapping feature
   frames. It does **not** show microphone sampling, a wake-word product, or
   recognition accuracy.

One idea
--------

A keyword spotter looks at short slices of sound: a 30 ms analysis window with a
20 ms hop at 16 kHz produces overlapping feature frames, and the int8 model maps one
49 by 40 feature map to four class logits in a single 20 ms slot. The graph starts at
those features; the microphone, ADC and feature extraction are a separate front-end
that is not part of this story.

Minimal C/C++ example
---------------------

The firmware copies one feature frame into the graph input and reads four int8 logits.
A typical board loop does the same call every 20 ms:

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include <stdint.h>
   #include <stdio.h>
   #include "audio_model.h"          // xxd -i audio_model.infr > audio_model.h

   static infr_graph_slot slots[INFR_GRAPH_MAX_SLOTS];
   static infr_graph_node nodes[INFR_GRAPH_MAX_NODES];
   static uint32_t edges[512];
   static uint64_t params[PARAM_WORDS];
   static unsigned char workspace_mem[WORKSPACE_BYTES];
   static unsigned char state_mem[STATE_BYTES];
   static int8_t features[49 * 40];

   int main(void)
   {
       infr_blob_graph blob{};
       infr_blob_graph_open(audio_model_infr, audio_model_infr_len, &blob);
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

       uint32_t in_slot = 0, out_slot = 0;
       infr_blob_graph_slot_index(&blob, "input", &in_slot);
       infr_blob_graph_slot_index(&blob, "logits", &out_slot);

       for (;;) {
           // front-end: fill features[49 * 40] with the next overlapping window
           int8_t *in = (int8_t *)infr_graph_slot_data(&graph, in_slot);
           for (int i = 0; i < 49 * 40; ++i) {
               in[i] = features[i];
           }
           infr_graph_forward(&graph);
           const int8_t *logits = (const int8_t *)infr_graph_slot_data(&graph, out_slot);
           printf("logits: %d %d %d %d\r\n", logits[0], logits[1], logits[2], logits[3]);
           // wait for the next 20 ms tick
       }
   }

Build, flash, run
-----------------

1. ``xxd -i audio_model.infr > audio_model.h``.
2. Build the firmware for your Cortex-M board with the SDK headers and ``-linfinfer``:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o audio_kws.elf

3. Flash and watch the UART at 115200 baud:

   .. code-block:: sh

      openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program audio_kws.elf verify reset exit"

What you see
------------

.. code-block:: text

   k8_speech: 49x40x1 int8 -> 25x20x8 -> 4 logits
   logits: -128, 81, 99, 110

Proof
-----

.. list-table:: Audio input facts
   :header-rows: 1
   :widths: 28 72

   * - Field
     - Value
   * - Window / hop / sample rate
     - 30 ms window, 20 ms hop, 16 kHz
   * - Input / output shape
     - 49×40×1 int8 → four class logits
   * - Expected logits
     - -128, 81, 99, 110
   * - Target verdict
     - PASS on host + QEMU Cortex-M4

.. list-table:: Instructions and the 20 ms budget
   :header-rows: 1
   :widths: 24 20 22 20 14

   * - Case
     - Board
     - Instructions
     - 20 ms budget
     - Ratio
   * - k8_speech
     - QEMU Cortex-M4
     - 1,652,346
     - 1,280,000
     - 1.29×

.. _fig-audio-budget:

.. figure:: ../../images/ALL_audio_budget.png
   :alt: k8 instructions compared with the 20 ms budget
   :width: 78%

   The recorded instruction count against the 20 ms budget at 64 MHz, IPC=1. This is
   an instruction-count comparison, **not** chip time or a throughput claim; the count
   is above the budget line.

Honest edge
-----------

- **Not a wake-word product.** There is no microphone, ADC or audio front-end in this
  case; the input is a committed int8 feature fixture.
- **Not an accuracy evaluation.** The expected logits check arithmetic against an
  independent implementation; the fixture label is not a speech benchmark.
- **Not a chip-time claim.** The 1.29× budget ratio is an instruction count at IPC=1
  in QEMU, not a measured latency on silicon.
- **Not a promise that every window fits.** The recorded reading is above the 20 ms
  budget, and the page reports that rather than rounding it away.

Deep dive
---------

- The memory and execution-mode background is in
  :doc:`../architecture/graph-and-memory`.
- How to read an instruction count without turning it into a silicon latency number is
  in :doc:`../guides/verify-measure-claim`.
- The operator mapping and artifact path are covered in
  :doc:`../guides/model-to-infr-runtime`.
