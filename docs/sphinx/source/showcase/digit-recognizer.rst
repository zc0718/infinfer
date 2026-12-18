A 37 KB .infr reads handwritten digits on MCU and SoC
=====================================================

.. admonition:: Scope of this page

   **Answers:** how one 37,160 B ``.infr`` artifact reads handwritten digits on a
   Cortex-M4 model and an AArch64 Linux target, what the held-out accuracy is, how to
   run the C/C++ program on a board, and what remains unmeasured.
   **Not here:** camera/ADC preprocessing, production OCR accuracy, or
   physical-board timing and power measurements.

.. note::

   **Asset status (not-yet).** The 37,160 B digit fixture, its generator and the
   ``digit`` KAT chain are not shipped in this repository after the showcase
   cleanup. The figures on this page are historical recordings from that fixture,
   not a current reproducible claim; treat the page as a design story until the
   fixture is restored.

**A 9,098-parameter CNN reads handwritten MNIST digits from one 37,160 B ``.infr``
artifact on a Cortex-M4 model and an AArch64 Linux target, with 98.21% accuracy on the
10,000-image held-out test set.**

**Where it ran:** ``host`` + ``emulated`` (QEMU Cortex-M4 and AArch64 Linux userspace).
A physical board memory or latency measurement is **not yet** recorded.

.. _fig-digit-recognizer:

.. figure:: ../../images/ALL_digit_recognizer.gif
   :alt: Animated MNIST samples with real class probabilities from the digit CNN
   :width: 82%

   Ten correctly classified MNIST test samples, one per digit, with the real softmax
   probabilities produced by the trained CNN. The animation does **not** show a camera
   pipeline, a physical board run, or accuracy on arbitrary handwriting; the 98.21%
   figure comes from the full held-out test split, not from these ten illustrations.

One idea
--------

The input is a 28 by 28 greyscale image scaled to 0..1. Two small convolution layers
with ReLU and 2 by 2 max-pooling reduce it to 16 by 7 by 7 features, and a
784-to-10 fully connected layer emits one logit per digit. The graph has 6 blob nodes
and 12 slots; one ``.infr`` file is the same artifact the host prototype and both
targets load.

There is no separate model per platform. The target copies the 37,160 B artifact and
the same ten baked input images into the memory the executor plans for it, and checks
all 100 output logits against the ONNX Runtime reference. The MCU board and the SoC
Linux target execute the same bytes; only the memory budget, clock and kernel tier
differ.

Minimal C/C++ example
---------------------

This is the whole inference path a firmware or Linux service needs. Convert the model
once with ``xxd -i``; the input is already normalised to 28×28 floats.

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include <math.h>
   #include <stdio.h>
   #include "digit_model.h"          // xxd -i digit_model.infr > digit_model.h

   static infr_graph_slot slots[INFR_GRAPH_MAX_SLOTS];
   static infr_graph_node nodes[INFR_GRAPH_MAX_NODES];
   static uint32_t edges[512];
   static uint64_t params[PARAM_WORDS];
   static unsigned char workspace_mem[WORKSPACE_BYTES];
   static unsigned char state_mem[STATE_BYTES];

   static int read_digit(const float image[28 * 28])
   {
       infr_blob_graph blob{};
       if (infr_blob_graph_open(digit_model_infr, digit_model_infr_len, &blob) != INFR_OK)
           return -1;

       infr_blob_plan plan{};
       if (infr_blob_graph_plan(&blob, &plan) != INFR_OK)
           return -1;
       if (infr_blob_graph_build(&blob, slots, plan.slot_count, nodes, plan.node_count,
                                 edges, plan.edge_count, params, plan.param_bytes) != INFR_OK)
           return -1;

       infr_workspace ws{};
       infr_state_region state{};
       infr_workspace_init(&ws, workspace_mem, sizeof workspace_mem);
       infr_state_init(&state, state_mem, sizeof state_mem);
       infr_kernel_init();

       infr_graph graph{};
       if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, plan.slot_count,
                           nodes, plan.node_count, &ws, nullptr, &state) != INFR_OK)
           return -1;
       if (infr_blob_graph_constants(&blob, &graph) < 0)
           return -1;
       infr_state_seal(&state);

       uint32_t in_slot = 0, out_slot = 0;
       infr_blob_graph_slot_index(&blob, "image", &in_slot);
       infr_blob_graph_slot_index(&blob, "logits", &out_slot);
       float *in = (float *)infr_graph_slot_data(&graph, in_slot);
       for (int i = 0; i < 28 * 28; ++i) {
           in[i] = image[i];
       }
       if (infr_graph_forward(&graph) != INFR_OK)
           return -1;

       const float *logits = (const float *)infr_graph_slot_data(&graph, out_slot);
       int best = 0;
       for (int i = 1; i < 10; ++i) {
           if (logits[i] > logits[best]) {
               best = i;
           }
       }
       return best;
   }

Build, flash, run
-----------------

**MCU board (bare-metal Cortex-M4 example):**

1. ``xxd -i digit_model.infr > digit_model.h``.
2. Compile with the SDK headers and the library for your board:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o digit.elf

3. Flash and open UART at 115200 baud:

   .. code-block:: sh

      openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program digit.elf verify reset exit"

**SoC / Linux target:** compile the same single source with the AArch64 cross compiler
and copy the executable to the target:

.. code-block:: sh

   aarch64-linux-gnu-gcc -O2 -std=c11 -I"$INFER_INCLUDE" main.c \
     -L"$INFER_LIB" -linfinfer -lm -o digit
   scp digit board:/tmp/digit && ssh board /tmp/digit

What you see
------------

The ten illustration samples are one correctly classified test image per digit. The
observed host stride is:

.. code-block:: text

   digit fixture: 6 blob nodes / 12 blob slots -> 8 graph nodes / 14 graph slots
   sample 0: predicted 0, label 0, top-1 probability 1.0000
   sample 1: predicted 1, label 1, top-1 probability 0.9972
   sample 2: predicted 2, label 2, top-1 probability 0.9970
   sample 3: predicted 3, label 3, top-1 probability 1.0000
   sample 4: predicted 4, label 4, top-1 probability 1.0000
   sample 5: predicted 5, label 5, top-1 probability 0.9913
   sample 6: predicted 6, label 6, top-1 probability 1.0000
   sample 7: predicted 7, label 7, top-1 probability 1.0000
   sample 8: predicted 8, label 8, top-1 probability 0.9992
   sample 9: predicted 9, label 9, top-1 probability 0.9878
   summary: 10/10 samples match labels; max|logits - ONNX Runtime| = 5.722e-06

Proof
-----

.. list-table:: The same artifact, four checks
   :header-rows: 1
   :widths: 32 34 34

   * - Fact
     - Recorded value
     - Meaning
   * - Held-out accuracy
     - 98.21% (9,821 / 10,000)
     - trained on 60,000 MNIST images; evaluated on the 10,000 test images
   * - Model size
     - 9,098 parameters
     - tiny CNN trained from the MNIST train split
   * - Portable artifact
     - 37,160 B (6 blob nodes / 12 slots)
     - same file on host and both target models
   * - Sample predictions
     - 10 / 10
     - deterministic illustration subset, one per digit
   * - Blob vs ONNX Runtime
     - 5.722e-06 max absolute difference
     - over the ten samples' 100 logits
   * - Cross-target parity
     - host PASS / Cortex-M4 PASS / AArch64 Linux PASS
     - same artifact and same 100 logits checked on each

.. _fig-digit-recognizer-grid:

.. figure:: ../../images/ALL_digit_recognizer.png
   :alt: Grid of ten correctly classified MNIST digits with predicted labels and probabilities
   :width: 94%

   The ten illustration samples with label, prediction and top-1 probability. The
   figure does **not** show the full test-set confusion matrix or a live camera stream;
   the model is evaluated on the clean MNIST test split.

Honest edge
-----------

- **Not a production OCR system.** It is a small MNIST classifier; digits from forms,
  cameras, rotated text, or other datasets are outside the measured distribution.
- **Not a camera or sensor pipeline.** The input is already a normalised 28 by 28
  array; image capture, centring, deskewing and display are caller-side work not shown
  here.
- **Not an accuracy claim on arbitrary handwriting.** The 98.21% figure is measured on
  the clean MNIST test split of 10,000 images; the ten illustrations are not an
  accuracy evaluation.
- **Not a physical-board performance claim.** QEMU pass/fail and arena figures are not
  silicon latency, power, or a flash/RAM budget for a particular part.
- **Not a quantised-model claim.** The artifact carries fp32 weights; shrinking it to
  int8 is a separate conversion and evaluation step.

Deep dive
---------

- The runtime abstractions are in :doc:`../architecture/principles`; the artifact and
  planning path are in :doc:`../guides/model-to-infr-runtime`.
- For the detector-plus-NMS branch of the vision story, see :doc:`vision-detector`.
- For a third-party detector model shown in a real image, see
  :doc:`yolo-object-recognition`.
