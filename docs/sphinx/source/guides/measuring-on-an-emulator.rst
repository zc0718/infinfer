Measuring on an emulator
========================

.. admonition:: Scope of this page

   **Answers:** what an emulator A/B instruction-count comparison can show, why
   its positive control matters, and which row is a negative result.
   **Not here:** chip time, throughput, or a cycle-accurate claim (see
   :doc:`on-board-acceptance`).

Two faces, one board model
--------------------------

An A/B comparison needs two builds that differ in one thing. Here the chain is
the same in both faces and both are compiled with ``-O2``:

- **F0** is the chain built with CMSIS-NN disabled (``with_cmsis_nn=off``).
- **F1** is the same chain built with ``INFR_WITH_CMSIS_NN=1``, so the int8
  convolution and fully connected cells take the vendor path.

Both faces run the same input and compare against the same golden on the
``renode-m4-stm32f407`` board model. The instrument used for this page is
Renode's instruction counter (``GetCurrentInstructionsCount``); the SysTick
ticks recorded beside it move in the same direction. An instruction count is
deterministic in a given model and has no host noise, but it is still an
instruction count in an emulator, not a measurement of a chip.

The table
---------

``make_figures.py`` reads every ``ab_*.json`` record in the measurement results
and writes this table. The first three rows are the cases selected for this
guide; the fourth is the imported ``detector_tflite`` chain, kept because it is
another A/B record in the same results directory.

.. csv-table:: Emulator A/B instruction counts
   :file: ../_generated/emulator_ab.csv
   :header-rows: 1
   :widths: 20 17 17 12 12

The ratio column is F0 instructions divided by F1 instructions. The control
column is the same F1 chain rebuilt at ``-O0``: its instruction count divided by
the ``-O2`` F1 count. The third row, ``minimindnano``, is the negative result:
both faces execute the same number of instructions because the vendor path never
engaged. Its presence is useful -- it is what a "no change" result looks like
when the comparison is honest.

How the table is produced
-------------------------

The code below is the part of ``make_figures.py`` that turns one record into a
row: it reads the two faces, the ratio and the control, and keeps the order of
the cases stable.

.. literalinclude:: ../../scripts/make_figures.py
   :language: python
   :pyobject: emulator_rows

.. figure:: ../../images/OUT_emulator_ab.png
   :alt: Log-scale instruction counts for F0, F1 and the F1 -O0 control for each case
   :width: 95%

   Emulator instruction counts, not chip time. Bars are F0 and F1; the dashed
   line is F1 rebuilt at ``-O0`` (the positive control). ``claim_gate`` C10
   forbids turning an instruction count into a throughput number. The third row
   is the negative result: ``minimindnano`` executes the same work on both
   faces because the vendor path never engaged.

What the control proves
-----------------------

A comparison that only reports a ratio cannot tell "the change did nothing"
from "the instrument did not see the change". Rebuilding F1 at ``-O0`` gives the
instrument a change it must see: the control column is greater than one in
every row, so the counter is not blind to a slower build.

What this page does not claim
-----------------------------

- **Not chip time.** An instruction count is not cycles, and an emulator model
  is not a part; nothing here is a throughput, latency or energy claim.
- **Not a speedup promise for every model.** F1 only takes the int8 convolution
  and fully connected cells; a graph whose work sits elsewhere shows a smaller
  ratio, and a graph with no engaged path shows no reduction at all.
- **Not accuracy evidence.** The two faces pass the same golden on the same
  input; model accuracy is a separate question answered by the evidence and
  gallery chapters.
