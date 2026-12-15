A language model on a microcontroller
=====================================

.. admonition:: Scope of this page

   **Answers:** what a language model on an MCU means here and which rungs of the ladder are still
   open.
   **Not here:** chip-level throughput or a deployable model-size claim (see :doc:`../scope`).

What it is
----------

A decoder-only language model that answers a token at a time, on a part with tens of megabytes of
memory and no operating system -- the kind of demo that changes what a customer thinks the hardware
is for.

This page exists to state the capability **and its current distance honestly**, because the two
things a reader wants to know are different: what the arithmetic needs, and what this library has
today.

.. list-table::
   :widths: 34 33 33

   * - the decode step needs
     - available here as an operator
     - what is still missing
   * - matrix-vector products (projections, attention scores, the feed-forward block)
     - ``fc``, on every tier
     - nothing at the arithmetic level
   * - the attention softmax
     - ``softmax``
     - nothing at the arithmetic level
   * - residual adds, normalisation, activations
     - ``add``, ``layer_norm``, ``mul``, ``sigmoid``, ``tanh``
     - nothing at the arithmetic level
   * - the key/value cache
     - ``attention_cache``: appends the new key/value rows and attends over the history in **one**
       call, so a caller cannot append twice or forget to append
     - nothing at the operator level. A blob carries one node per decode step, because the slot index
       is a node parameter and a blob is a graph specialised to one call
   * - the cache as storage
     - a slot flag marks a buffer **persistent**: the graph owns it across calls, the executor neither
       asks the caller for it nor reuses its memory
     - a memory budget on a physical part (flash / RAM / peak arena for a whole model)
   * - the weights as storage
     - an int8 weight is a one-byte constant slot carrying **one scale per output row**, and a
       boundary node dequantises it into the fp32 operand the projection reads
     - nothing at the operator level. The arithmetic after the boundary is still fp32, so what this
       buys is bytes at rest and not a faster dot product

So the honest summary is: **the decode loop is expressible here now.** Both pieces that were missing
-- the operator that owns the cache, and storage that survives between calls -- exist and are graded
below. What is still missing is the last two rows of every other page's ladder: a whole model through
the blob path on a part, and its memory budget.

Nothing on this page softens the refusal in :doc:`../scope`: the MCU tier promises the
convolution, fully-connected and recurrent families and nothing beyond them, and a language model
is outside that promise until the two missing pieces exist **and** someone has demonstrated one on
a part this library is meant for. Where the scope page says the binding constraint is memory rather
than kernels, this page agrees and adds the part that matters for a decode loop: the memory a model
needs across *calls*, which today has no home here at all.

Where it ran
------------

**Host.** A real ``MiniMindForCausalLM`` (two layers, four query heads over two key heads, tied
embeddings) runs out of this library's operators, and its logits agree with the model's own to
``6e-8``. The same model run as **one decode step per token**, each layer keeping a key/value cache,
agrees with the single-call pass at every position to the same ``6e-8`` -- which is the check this
page used to say would come last.

**Simulator.** Two emulated parts -- QEMU's Cortex-M4 and Renode's ST STM32F407 and STM32F767 --
run a graph of one prompt pass and three decode steps over a **persistent** cache, and the third
step equals the prompt's third row byte for byte on all three.

**The whole decoder as one blob, with int8 weights.** The one-layer model the host runs is also
committed as a single graph blob whose seven in-block matrices are stored as per-channel int8 and
dequantised by a boundary node before each projection. Against the same model with fp32 weights the
logits move by ``3.244e-4`` at worst and ``1.326e-3`` in relative L2, top-1 is unchanged at all three
positions, and the tightest argmax margin is 351 times the quantisation noise -- so no position is
close enough to a tie for the quantisation to have decided it. The static image is ``13,468 B``
against ``18,860 B``; the arena grows to ``2,448`` floats, because a dequantised matrix is a live
fp32 buffer. The same blob passes on QEMU's Cortex-M4 and on the Renode ST STM32F407 model, against
a reference computed from the very bytes that go into the blob.

**Not yet: one physical target with a memory budget**, for a whole model rather than a three-position
graph. That is the remaining rung, and it needs the model's weights as a blob (about 100 KB at the
size used above) plus a flash/RAM/peak-arena row like every other page carries.

What it is not
--------------

- **Not a training or fine-tuning story.** Inference only; see the training boundary in
  :doc:`../scope`.
- **Not a promise of a speed.** A transformer on an MCU is memory-bandwidth-bound long before it is
  arithmetic-bound, and the performance numbers in :doc:`../performance` are what this library has
  actually measured, on the operators it has.
- **Not int8 arithmetic.** What is int8 here is the **storage**: every dot product is fp32, because
  the dequantised weight is what the projection reads. An 8-bit multiply-accumulate is a different
  piece of work, and no number on this page would survive moving to it unchanged.
- **Not a trained model at a size anyone would deploy.** What runs on the emulated parts is a
  **whole decoder** -- one layer, sixteen hidden units -- out of one blob, and the same model with
  int8 weights. The host runs a full two-layer trained model, but 63.9 million parameters of int8
  weights still come to 78.9 MB, which is not a part this library is meant for. The size that fits is
  the small one, and what that size can say has not been measured here.
- **Not a substitute for the real capability boundary.** :doc:`../capability` remains the list of
  what is served; this page is a destination, not a status.
