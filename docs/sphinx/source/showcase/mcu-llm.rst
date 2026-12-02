A language model on a microcontroller
=====================================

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
     - --
     - an operator that **owns** the cache: appends the new key/value rows and reads the whole
       history. Today a caller would have to re-feed the history every token, which costs the
       quadratic work the cache exists to avoid
   * - the cache as storage
     - --
     - a persistent region. A blob is read-only weights plus an arena the caller lends for one
       call; nothing in it survives to the next token

So the honest summary is: **every piece of the arithmetic is already a kernel here, and the two
pieces that make it a decode loop are not.** That is a smaller gap than "we have no LLM support",
and a larger one than "we could run it today".

Nothing on this page softens the refusal in :doc:`../scope`: the MCU tier promises the
convolution, fully-connected and recurrent families and nothing beyond them, and a language model
is outside that promise until the two missing pieces exist **and** someone has demonstrated one on
a part this library is meant for. Where the scope page says the binding constraint is memory rather
than kernels, this page agrees and adds the part that matters for a decode loop: the memory a model
needs across *calls*, which today has no home here at all.

Where it ran
------------

**Not yet on this library.** An implementation outside this repository has reported a small
language model running on a 36 MB microcontroller; that number is theirs, not a measurement made
here, and this page does not borrow it.

When the two missing pieces exist, this is the order the evidence will arrive in, and each step
gets graded the way every other page is: ``host``, then ``simulator``, then ``one target`` with a
memory budget, then a token-by-token check that the cached path produces the **same** logits as
running the whole sequence in one call.

What it is not
--------------

- **Not a training or fine-tuning story.** Inference only; see the training boundary in
  :doc:`../scope`.
- **Not a promise of a speed.** A transformer on an MCU is memory-bandwidth-bound long before it is
  arithmetic-bound, and the performance numbers in :doc:`../performance` are what this library has
  actually measured, on the operators it has.
- **Not a substitute for the real capability boundary.** :doc:`../capability` remains the list of
  what is served; this page is a destination, not a status.
