LLM on MCU: a 13 KB decoder graph
=================================

.. admonition:: Scope of this page

   **Answers:** what a decoder graph means on an MCU path, what the host token
   animation shows, how to run the portable graph in C/C++, and which claims are
   intentionally not made.
   **Not here:** chip-level throughput, operator tables, or a deployable model-size
   claim (see :doc:`../getting-started/scope`).

**A host reference decoder streams real greedy tokens; a 13,468 B int8 one-layer
decoder runs through the same graph executor on an emulated MCU — the graph plumbing
is here, the chip memory budget is not yet.**

**Where it ran:** ``host`` (token animation, int8-weight reference and graph checks)
+ ``emulated`` (QEMU Cortex-M4 and Renode STM32F407 / STM32F767 models for the graph
fixture). **Not yet:** one physical target with a memory budget for a whole model.

.. _fig-mcu-decoder-tokens:

.. figure:: ../../images/ALL_mcu_llm_tokens.gif
   :alt: A host reference decoder growing a real token stream one token at a time
   :width: 94%

   A greedy token stream from a host reference decoder with per-row symmetric int8
   weight storage, rendered from the real logits: 61 tokens are generated and every
   frame shows the next token and its top five candidates. The animation does **not**
   show the 13,468 B one-layer MCU fixture or a physical chip; those are separate
   rungs of the ladder below.

One idea
--------

A decoder answers a token at a time. The token animation is the host reference: a
trained multi-layer decoder is quantised per row to int8 weights, dequantised into
fp32 operands, and decoded greedily — every frame shows the next token and the top
five candidates the model actually scored. That is the visible top of the ladder.

The bottom of the ladder is the portable graph: the same operator vocabulary —
embedding, projection, RMS normalisation, attention, activation and key/value caching
— runs a small one-layer decoder as one int8-weight graph artifact on an emulated MCU
path. The small artifact is deliberately not the host model; it proves the graph
plumbing at a size that fits the experiment.

.. _fig-mcu-decoder-ladder:

.. figure:: ../../images/ALL_mcu_llm_ladder.png
   :alt: Four-rung decoder ladder with the chip memory budget still open
   :width: 88%

   The four-rung ladder: operator vocabulary, a whole decoder graph, and int8 weight
   storage are available; the chip memory budget is **not yet**. The figure does
   **not** show a speed, accuracy, or silicon measurement.

Minimal C/C++ example
---------------------

The device program opens the int8-weight artifact, runs one prompt pass and reads the
logits slot. The path is the same public blob-graph call sequence used by every graph:

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include <cmath>
   #include <cstdio>
   #include "decoder_model.h"        // xxd -i decoder_model.infr > decoder_model.h

   static infr_graph_slot slots[INFR_GRAPH_MAX_SLOTS];
   static infr_graph_node nodes[INFR_GRAPH_MAX_NODES];
   static uint32_t edges[512];
   static uint64_t params[PARAM_WORDS];
   static unsigned char workspace_mem[WORKSPACE_BYTES];
   static unsigned char state_mem[STATE_BYTES];

   int main(void)
   {
       infr_blob_graph blob{};
       if (infr_blob_graph_open(decoder_model_infr, decoder_model_infr_len, &blob) != INFR_OK)
           return 1;

       infr_blob_plan plan{};
       if (infr_blob_graph_plan(&blob, &plan) != INFR_OK)
           return 1;
       if (infr_blob_graph_build(&blob, slots, plan.slot_count, nodes, plan.node_count,
                                 edges, plan.edge_count, params, plan.param_bytes) != INFR_OK)
           return 1;

       infr_workspace ws{};
       infr_state_region state{};
       infr_workspace_init(&ws, workspace_mem, sizeof workspace_mem);
       infr_state_init(&state, state_mem, sizeof state_mem);
       infr_kernel_init();

       infr_graph graph{};
       if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, plan.slot_count,
                           nodes, plan.node_count, &ws, nullptr, &state) != INFR_OK)
           return 1;
       if (infr_blob_graph_constants(&blob, &graph) < 0)
           return 1;
       infr_state_seal(&state);

       if (infr_graph_forward(&graph) != INFR_OK)
           return 1;

       uint32_t out_slot = 0;
       infr_blob_graph_slot_index(&blob, "logits", &out_slot);
       const float *logits = (const float *)infr_graph_slot_data(&graph, out_slot);
       int finite = 1;
       for (int i = 0; i < 32; ++i) {
           finite &= std::isfinite(logits[i]) ? 1 : 0;
       }
       std::printf("prompt pass: OK (3x32 logits, finite: %s)\r\n",
                   finite ? "yes" : "no");
       for (;;) { /* decode next token, update cache, run the next step */ }
   }

Build, flash, run
-----------------

1. Convert the artifact: ``xxd -i decoder_model.infr > decoder_model.h``.
2. Build for the board:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o decoder.elf

3. Flash and open UART at 115200 baud:

   .. code-block:: sh

      openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program decoder.elf verify reset exit"

What you see
------------

.. code-block:: text

   decoder graph: 52 slots, 34 nodes, 13,468 B int8 artifact, 18 constants
   prompt pass: OK (3x32 logits, finite: yes)

Proof
-----

.. list-table:: Decoder graph facts
   :header-rows: 1
   :widths: 34 30 36

   * - Metric
     - Value
     - Evidence
   * - Logits worst absolute difference
     - 6e-8
     - independent reference comparison
   * - Int8 static image
     - 13,468 B vs 18,860 B fp32
     - portable graph fixture
   * - Constant/arena storage
     - 2,448 floats
     - dequantised weights are live buffers
   * - Token animation
     - 61 greedy tokens
     - host reference decoder, per-row symmetric int8 weight storage

What it is not
---------------

- **Not int8 arithmetic.** What is int8 here is the storage: the boundary node
  dequantises every weight into an fp32 operand, so every dot product is fp32. An
  8-bit multiply-accumulate is a different piece of work.
- **Not a promise of a speed.** A decoder on an MCU is memory-bandwidth-bound long
  before it is arithmetic-bound; no cycle or instruction reading is claimed for this
  path.
- **Not a deployable model-size claim.** The host reference is much larger than the
  one-layer graph that fits the emulated target; the small emulated graph is not a
  deployable product. A published multi-megabyte decoder (such as the MiniMind-3
  canonical model) is an application-class SoC target, not an MCU target; see
  :doc:`../architecture/llm-architecture-coverage`.
- **Not an accuracy claim.** No task accuracy is claimed; the token animation is an
  illustration of real greedy decoding, not a benchmark score.
- **Not a physical target memory claim.** The chip flash/RAM budget for a whole model
  is **not yet** measured.

Deep dive
---------

- The graph, slots and memory legs are explained in
  :doc:`../architecture/graph-and-memory`; the adaptation loop is in
  :doc:`../architecture/kernels-and-adaptation`.
- The decoder operator vocabulary is covered in
  :doc:`../guides/model-to-infr-runtime`.
- For a full vision story on the same runtime, start with
  :doc:`digit-recognizer` or :doc:`yolo-object-recognition`.
