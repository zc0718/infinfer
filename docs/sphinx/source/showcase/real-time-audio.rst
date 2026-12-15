Always-on keyword inference in a 20 ms window
=============================================

.. admonition:: Scope of this page

   **Answers:** what the audio case runs, how its input timeline and budget are
   defined, and what its instruction count says.
   **Not here:** recognition accuracy, microphone/ADC front-end claims, or chip
   timing (see :doc:`../scope` and :doc:`../evidence`).

**A real exported int8 keyword model — 49×40×1 input features, four logits — run
through the same composition layer as a 20 ms always-on window.**

**Where it ran:** ``host`` + ``emulated`` (QEMU ``m4-an386``). The ``k8`` KAT
chain passes on both; its recorded instruction count is 1.65 M against a 20 ms
budget of 1.28 M at 64 MHz, IPC=1.

.. _fig-audio-timeline:

.. figure:: ../../images/ALL_audio_timeline.png
   :alt: Three overlapping 30 ms windows with a 20 ms hop feeding one inference
   :width: 92%

   The timeline shows the 30 ms window and 20 ms hop that produce overlapping
   feature frames. It does **not** show microphone sampling, a wake-word
   product, or recognition accuracy.

Quick run
---------

.. code-block:: sh

   python3 docs/sphinx/scripts/quickstart.py audio

.. literalinclude:: ../_generated/quickstart_audio.txt
   :language: text

This is the same two-operator sequence the committed host and target tests
run; the budget table below is the measured target cost.

What it is
----------

The input is a 49×40×1 int8 feature map (30 ms analysis window, 20 ms hop at
16 kHz), and the model returns four int8 logits. The fixture's expected logits
are ``-128, 81, 99, 110``. The front-end that would turn microphone samples into
those features is not part of this graph.

.. csv-table:: Audio input facts
   :file: ../_generated/audio_context.csv
   :header-rows: 1
   :widths: 24 76

.. csv-table:: k8 instructions and the 20 ms budget
   :file: ../_generated/audio_budget.csv
   :header-rows: 1
   :widths: 22 14 16 16 14

.. _fig-audio-budget:

.. figure:: ../../images/ALL_audio_budget.png
   :alt: k8 instructions compared with the 20 ms budget
   :width: 78%

   The recorded k8 instruction count against the 20 ms budget at 64 MHz, IPC=1.
   This is an instruction-count comparison, **not** chip time or a throughput
   claim; the count is above the budget line.

The command that produced the reading:

.. code-block:: sh

   python3 .github/project/qa/kat/run_kat.py --chain k8 --boards m4-an386 --count-instructions --no-variants

Where it ran
------------

**Host + emulated.** The ``k8`` KAT chain passes on the host and on QEMU
``m4-an386``. On that target its recorded count is 1,652,346 instructions
against the 20 ms budget of 1,280,000 at 64 MHz, IPC=1 — a ratio of 1.29×. The
instruction count is above budget; no physical-part latency or audio accuracy is
claimed, and a microphone/ADC front-end is **not yet** part of this case.

What it is not
--------------

- **Not a wake-word product.** There is no microphone, ADC or audio front-end in
  this case; the input is a committed int8 feature fixture.
- **Not an accuracy evaluation.** The expected logits check arithmetic against
  an independent implementation; the fixture label is not a speech benchmark.
- **Not a chip-time claim.** The 1.29× budget ratio is an instruction count at
  IPC=1 in QEMU, not a measured latency on silicon.
- **Not a promise that every window fits.** The recorded reading is above the
  20 ms budget, and the page reports that rather than rounding it away.

Reproduce
---------

The recorded reading is checked by ``example_outputs_gate.py --check``; the KAT
verdict is produced by the command shown above.
