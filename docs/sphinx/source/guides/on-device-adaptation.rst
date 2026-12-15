On-device adaptation
====================

.. admonition:: Scope of this page

   **Answers:** how a graph keeps learning on device with ``GRAD``/``STEP`` and what that costs.
   **Not here:** an optimiser library or a PID application walkthrough (see
   :doc:`../showcase/adaptive-pid`).

A released model that keeps improving on the device is the reason this library has a training mode
at all. The shape that gets there is not "train a network on an MCU" -- it is the one a practitioner
would pick anyway: **freeze a pretrained encoder, train a small head on top.**

Two graphs, not two libraries
-----------------------------

.. list-table::
   :widths: 22 78

   * - the encoder
     - lives in an ``EVAL`` graph. Its parameters sit in the persist leg, its activations in the
       reusable leg, and **it has no gradient buffers at all** -- there is nothing for a reverse
       pass to write into, so "frozen" is a property of the wiring rather than of discipline.
   * - the head
     - lives in a ``STEP`` graph. One ``fc`` layer, or a short stack of them, and it is the only
       thing that moves. ``STEP`` gives it retained activations, one gradient buffer per slot, and
       ``step(learning_rate)``.

The loop between them is three lines: run the encoder, copy its output into the head's input slot,
run the head forward, write the loss gradient into the head's output, go backward, step. Nothing is
hidden in a static variable, and every buffer belongs to one of the two graphs.

What this costs, measured
-------------------------

The numbers below are the adaptation budget fixture and are asserted by
``AdaptKat/OneStepMatchesTheIndependentReferenceBitForBit`` and
``AdaptKat/EvalModeNeedsAWorkspaceInsteadOfGradients``:

.. list-table::
   :widths: 34 22 44
   :header-rows: 1

   * - Configuration
     - RAM
     - What it is
   * - head in ``STEP``, 72 parameters
     - 288 B + 752 B
     - 72 parameters persisted; 40 activations, 40 activation gradients, 72 parameter gradients,
       and one scratch of the widest slot retained
   * - the same model in ``EVAL``
     - 288 B + 160 B
     - 448 + 144 B of the training figure disappear with the reverse pass

And for an inference-only binary the encoder costs nothing but itself: a build that never calls
``backward`` carries **zero** reverse symbols, and the training half is 13 kB of code that simply is
not in the image. That is measured by comparing the symbol tables of a forward-only and a training
consumer built from the same archive.

The training primitive, run end to end
---------------------------------------

`train_mlp.c` below is the single source for the 40-step curve: it builds the
4→6→6→2 graph from the `k7_adapt` fixture, selects the scalar tier, runs forward,
seeds the loss gradient, runs backward and steps with learning rate 0.05. It also
checks its losses and first-step weights bit for bit against the fixture's
independent expectation.

.. literalinclude:: ../../scripts/train_mlp.c
   :language: c
   :caption: `train_mlp.c` (EX-3)

The program prints:

.. literalinclude:: ../_generated/train_summary.txt
   :language: text

The loss curve is :numref:`fig-train-loss` on :doc:`../showcase/adaptive-pid`.
That curve shows that the loss decreases over the steps; it does **not** show
that the gradients are correct. Gradient correctness is pinned by the fixture's
one-step weight comparison and by the independent finite-difference reference,
not by a downward-sloping line.

How it was checked
------------------

* **On a target.** ``k7_adapt`` runs a 4→6→6→2 network for one step and then forty, and its
  expected values come from a second float32 implementation that never calls this library. All
  twelve target cells agree bit for bit, including the soft-float Cortex-M3 and the Cortex-M7.
* **In Python.** ``test_adaptation_loop.py`` builds the frozen encoder and the head as two graphs
  and drives the loop from numpy over 64 samples: the loss falls from 0.0774 to 0.0123, against
  0.0109 for the best linear head on the same features -- so the loop is within 1.13× of what a
  closed-form solution can do, which a loop that merely drifts downwards does not achieve.

What is deliberately not claimed
--------------------------------

On the device the objective has to be **self-supervised** -- the device has the inputs, not the
labels. In the Python loop above the labels come from the host, so that loop is *stronger* than
what a device can do on its own. Turning it into a device-side claim means writing down the
adaptation objective (entropy, consistency, a reconstruction error) and measuring that one; until
then this page describes the plumbing and the arithmetic, both of which are pinned.

Reproducing
-----------

.. code-block:: bash

   # the numbers in the budget table and the two EVAL/STEP tests
   conan create . -s build_type=Debug --build=missing

   # the target-side chain (needs the house cross toolchains and qemu)
   python3 .github/project/qa/kat/run_kat.py --chain k7

   # the Python loop (runs as part of the build; numpy comes from the
   # Python test requirements)
   python3 test_package/test/python/test_adaptation_loop.py
