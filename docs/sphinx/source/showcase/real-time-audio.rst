Always-on keyword spotting: a 20 ms budget the M4 misses
========================================================

.. admonition:: Scope of this page

   **Answers:** what the audio story runs, how real public wavs become 49×40
   features and a four-class output offline, how the input timeline and instruction
   budget are defined, and how to run the int8 graph on a board.
   **Not here:** recognition accuracy, microphone/ADC front-end claims, or chip timing
   (see :doc:`../getting-started/scope` and :doc:`../evidence/evidence`).

**Four real 1000 ms wavs from the TFLite Micro test set pass through an offline
30 ms / 20 ms front-end to 49×40 int8 features and a four-class output; a separate
target fixture measures 1.65 M instructions against a 20 ms budget on the M4.**

**Where it ran:** the four wavs were processed on the host with the upstream TFLite
Micro audio preprocessor and int8 classifier; the target instruction count is from
the emulated QEMU ``m4-an386`` ``k8`` chain on its deterministic feature fixture.
The two measurements are reported separately; no wav-level chip time is claimed.

.. _fig-audio-wavs:

.. figure:: ../../images/ALL_audio_wav_features.png
   :alt: Four real wav feature maps and their four-class output probabilities
   :width: 96%

   The pinned ``yes``, ``no``, ``silence`` and ``noise`` 1000 ms wavs encoded as
   49×40 int8 feature maps by the offline front-end, with the four-class output
   probabilities from the int8 classifier. This is an offline host pipeline, not a
   microphone/ADC front-end, an accuracy evaluation or a chip-time measurement.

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

The four pinned 1000 ms wavs use the upstream TFLite Micro audio preprocessor and
int8 classifier as the reference path. The preprocessor produces the expected
``49×40`` feature tensors for the known 30 ms test vectors, and the classifier maps
the four features to the class order ``["silence", "unknown", "yes", "no"]``. The
recorded outputs are evidence that the real model can be driven end-to-end offline;
they are not a held-out accuracy score.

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

On the target fixture the UART prints the four logits:

.. code-block:: text

   k8_speech: 49x40x1 int8 -> 25x20x8 -> 4 logits
   logits: -128, 81, 99, 110

For the four real wavs, the committed host pipeline produces the following
feature maps and four-class outputs (class order ``silence, unknown, yes, no``):

.. list-table:: Pinned 1000 ms wav pipeline
   :header-rows: 1
   :widths: 22 31 31 16

   * - Wav
     - int8 output
     - Probabilities (rounded)
     - Top label
   * - ``yes_1000ms.wav``
     - -128, -128, 127, -128
     - 0.000000, 0.000000, 0.996094, 0.000000
     - yes
   * - ``no_1000ms.wav``
     - -128, -114, -128, 114
     - 0.000000, 0.054688, 0.000000, 0.945312
     - no
   * - ``silence_1000ms.wav``
     - -42, -68, -68, -78
     - 0.335938, 0.234375, 0.234375, 0.195312
     - silence
   * - ``noise_1000ms.wav``
     - 120, -125, -126, -125
     - 0.968750, 0.011719, 0.007812, 0.011719
     - silence

The noise clip's top class is reported as ``silence`` by this classifier; the
table records the pipeline output rather than asserting that every clip is
classified as its filename might suggest.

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
   * - Target fixture expected logits
     - -128, 81, 99, 110
   * - Target fixture verdict
     - PASS on host + QEMU Cortex-M4

.. list-table:: Real-wav provenance and pinned artifacts
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Value
   * - Wav source
     - TFLite Micro test wavs, commit ``8efacb0447638d7a29bae947526d27535a4bd1e2``
   * - Wav licence
     - Apache-2.0 (TFLite Micro LICENSE)
   * - Wav files
     - Four 16 kHz, 1000 ms, 32,044 B files (``yes``, ``no``, ``silence``, ``noise``)
   * - Wav SHA-256 (prefix)
     - ``b40e137a9d25``, ``21e2b640385e``, ``b2149db40d58``, ``7f9cbb350f20``
   * - Front-end model
     - ``audio_preprocessor_int8.tflite`` (SHA-256 prefix ``278949d19716``)
   * - Classifier model
     - ``micro_speech_quantized.tflite`` (SHA-256 prefix ``09e5e2a9dfb2``)
   * - Output quantisation
     - int8, scale 0.00390625, zero point -128
   * - Class order
     - ``["silence", "unknown", "yes", "no"]``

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

Capacity and profile fit
------------------------

- The 20 ms fixture budget is a capacity decision: a profile declares its arena and
  stack/budget legs, and preflight reports whether a plan's workspace and state fit
  before flashing. The target audio fixture's 1.29× ratio is a visible example of a
  budget verdict that does not pass.
- The demand-driven profile sweep can search a slot/node grid, report decidable
  ``NOMINAL`` / ``REJECT_OR_NARROW`` verdicts and recommend an overlay without
  editing repository profiles; see :doc:`profile-fit` for the complete worked
  example and :doc:`../architecture/graph-and-memory` for the contract.
- On this page the wav pipeline is host-only; the target count comes from the
  separate ``k8_speech`` feature fixture. A combined wav-on-target timing run is
  **not yet** done.

Honest edge
-----------

- **Not a wake-word product.** There is no microphone, ADC or streaming audio
  driver in this case; the wav pipeline starts from pinned files and the target
  fixture starts from a committed int8 feature tensor.
- **Not an accuracy evaluation.** The four wav outputs show the quantised
  classifier is exercised on real inputs and that the feature extractor matches
  its known test vectors; there is no held-out accuracy score or product false-
  accept/false-reject claim.
- **Not a chip-time claim.** The 1.29× budget ratio is an instruction count at IPC=1
  in QEMU, not a measured latency on silicon.
- **Not a combined wav-to-target run.** The four wavs were processed on the host;
  the target instruction count uses the separate feature fixture.
- **Not a promise that every window fits.** The recorded reading is above the 20 ms
  budget, and the page reports that rather than rounding it away.

Deep dive
---------

- The memory and execution-mode background is in
  :doc:`../architecture/graph-and-memory`.
- The capacity and profile contract is in
  :doc:`../architecture/graph-and-memory` and :doc:`profile-fit`.
- How to read an instruction count without turning it into a silicon latency number is
  in :doc:`../guides/verify-measure-claim`.
- The operator mapping and artifact path are covered in
  :doc:`../guides/model-to-infr-runtime`.
