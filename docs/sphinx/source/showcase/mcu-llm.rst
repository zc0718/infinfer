A language model on a microcontroller
=====================================

.. admonition:: Scope of this page

   **Answers:** what a language model on an MCU means here, which rungs of the
   ladder are proven, and which one is still open.
   **Not here:** chip-level throughput, operator tables, or a deployable
   model-size claim (see :doc:`../scope`).

**A language model on a microcontroller — the arithmetic is here; the last rung is
not yet climbed.**

**Where it ran:** ``host`` + ``emulated`` (QEMU Cortex-M4 and Renode STM32F407 /
STM32F767 models). **Not yet:** one physical target with a memory budget for a
whole model.

.. _fig-mcu-llm-ladder:

.. figure:: ../../images/ALL_mcu_llm_ladder.png
   :alt: Four-rung MCU language-model ladder with the chip memory budget still open
   :width: 90%

   The four-rung ladder: operator vocabulary, a whole decoder graph, and int8
   weight storage are available; the chip memory budget is **not yet**. The
   figure does **not** show a speed, accuracy, or silicon measurement.

Quick run
---------

.. code-block:: sh

   python3 docs/sphinx/scripts/quickstart.py llm

.. literalinclude:: ../_generated/quickstart_llm.txt
   :language: text

This runs the committed int8 MiniMind blob through the public graph executor
on the host; the status below is what has and has not been demonstrated.

What it is
----------

A decoder-only language model that answers a token at a time, on a part with
tens of megabytes of memory and no operating system. The graph primitives cover
the decode step, and the operator/storage details live in
:ref:`mcu-decoder-table` in the graph chapter rather than in this story page.

The three numbers that place the current state:

.. csv-table:: MCU language-model numbers
   :file: ../_generated/mcu_llm_numbers.csv
   :header-rows: 1
   :widths: 24 36 40

Where it ran
------------

**Host.** A real ``MiniMindForCausalLM`` runs out of this library's operators,
and its logits agree with the independent inference reference (first row of the
table above). The same model run as one decode step per token, with each layer
keeping a persistent key/value cache, agrees with the single-call pass at every
position.

**Emulated.** QEMU's Cortex-M4 and Renode's ST STM32F407 / STM32F767 models run
a graph of one prompt pass and three decode steps over a persistent cache; the
third step equals the prompt's third row byte for byte. The one-layer decoder
is also committed as one graph blob with per-channel int8 weights, and that
blob passes on QEMU's Cortex-M4 and on the Renode ST STM32F407 model.

**Not yet.** One physical target with a memory budget (flash / RAM / peak arena)
for a whole model, rather than a three-position graph. The host runs a full
two-layer trained model whose int8 weights are tens of megabytes; the small
one-layer model that fits is a different size, and no deployable-size claim is
made here.

What it is not
--------------

- **Not int8 arithmetic.** What is int8 here is the storage: the boundary node
  dequantises every weight into an fp32 operand, so every dot product is fp32.
  An 8-bit multiply-accumulate is a different piece of work.
- **Not a promise of a speed.** A transformer on an MCU is memory-bandwidth-bound
  long before it is arithmetic-bound; no cycle or instruction reading is claimed
  for the language-model path on this page.
- **Not a deployable model-size claim.** The full two-layer trained model is
  tens of megabytes even in int8; the small emulated model that fits is not a
  deployable product.
- **Not an accuracy claim.** No task accuracy is claimed; the internal argmax
  consistency check is not an accuracy or benchmark result.

Reproduce
---------

.. code-block:: sh

   python3 .github/project/qa/kat/run_kat.py --chain minimindq8 --boards m4-an386 --no-variants
