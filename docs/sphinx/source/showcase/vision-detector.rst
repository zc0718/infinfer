A detector and NMS on an MCU-sized graph
========================================

.. admonition:: Scope of this page

   **Answers:** what the detector + NMS case runs, which instruction readings
   were recorded, and how its cost compares with a 30 fps frame budget.
   **Not here:** mAP accuracy, training a detector, or chip timing (see
   :doc:`../capability` and :doc:`../evidence`).

**A 54-node, 70-slot detector graph followed by NMS, with every box taken from a
committed fixture and an instruction bill that does not fit a 30 fps frame budget
on Cortex-M4.**

**Where it ran:** ``host`` + ``emulated`` (QEMU ``m4-an386``); the detector and
NMS chains pass on the host and on that target. **M4 does not reach 30 fps** for
this pipeline, and there is **no mAP claim**.

.. _fig-detector-boxes:

.. figure:: ../../images/ALL_detector_boxes.png
   :alt: Input fixture image with the selected detector boxes and scores
   :width: 62%

   Committed detector fixture after NMS: the selected boxes are drawn over the
   fixture image. The figure does **not** show mAP, a trained detector, or
   ground-truth accuracy; the weights are fixed-seed fixture values.

Quick run
---------

.. code-block:: sh

   python3 docs/sphinx/scripts/quickstart.py vision

.. literalinclude:: ../_generated/quickstart_vision.txt
   :language: text

The prototype runs the fp32 fixture through the public graph executor; the
int8 fixture has 54 blob nodes / 70 blob slots / 11,488 B and is the one whose
instruction count the budget table reports.

What it is
----------

The detector is a YOLO-style graph with 54 nodes and 70 slots, stored as an
int8-weight blob of 11,488 B (fp32: 27,192 B) with a 60 KiB arena; the
``detector_i8`` KAT chain checks its arithmetic and the ``nms`` KAT chain checks
the index-returning selection step. The weights are a fixed-seed fixture, so the
figure is an illustration of the pipeline, not a trained model evaluation.

The 13 selected boxes and scores are also recorded as a table:

.. csv-table:: Detections selected by the NMS fixture expectation
   :file: ../_generated/vision_detections.csv
   :header-rows: 1
   :widths: 6 8 9 12 12 12 12

Instruction cost against a 30 fps frame budget
----------------------------------------------

The budget column uses 64 MHz at IPC=1 divided by 30 frames per second. The
instruction counts are recorded measurements from the KAT run and the A/B
record; both detector figures are above the budget, while NMS alone is below it.

.. csv-table:: Instruction counts and the 30 fps budget
   :file: ../_generated/vision_budget.csv
   :header-rows: 1
   :widths: 18 18 12 12 9 18

.. _fig-vision-budget:

.. figure:: ../../images/ALL_vision_budget.png
   :alt: Instruction counts for detector and NMS against the 30 fps budget
   :width: 92%

   Instruction counts on a log scale against the 30 fps budget line. This is an
   instruction-count comparison, **not** chip time or throughput; the figure
   does **not** promise a frame rate on any physical part.

The command that produced the KAT reading and the host/target verdicts:

.. code-block:: sh

   python3 .github/project/qa/kat/run_kat.py --chain detector_i8 --boards m4-an386 --count-instructions --no-variants
   python3 .github/project/qa/kat/run_kat.py --chain nms --boards m4-an386 --count-instructions --no-variants

Where it ran
------------

**Host + emulated.** Both ``detector_i8`` and ``nms`` pass on the host and on
QEMU ``m4-an386``. The recorded instruction counts are 28,266,261 for the
detector and 147,093 for NMS on that target; the Renode STM32F407 reading for
the detector is 48,646,710. For this pipeline **M4 does not reach 30 fps**, and
there is **no mAP claim**. A physical-part memory budget for a trained detector
is **not yet** measured.

What it is not
--------------

- **Not a trained detector.** The weights are a committed fixed-seed fixture.
- **Not an mAP evaluation.** No accuracy metric is claimed; the fixture checks
  arithmetic and selection, not model quality.
- **Not a 30 fps promise on M4.** The recorded instruction counts are above the
  30 fps budget; a faster application-class core is a separate design.
- **Not a chip-time measurement.** Instruction counts in QEMU/Renode are not
  cycles or wall-clock latency.

Reproduce
---------

The numbers above are refreshed by ``example_outputs_gate.py --check`` from the
committed readings and the detector fixture.
