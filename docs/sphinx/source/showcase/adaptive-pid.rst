Adaptive PID, as one application
================================

.. admonition:: Scope of this page

   **Answers:** what the adaptive PID showcase runs, where it ran, and what it does not prove.
   **Not here:** algorithm details of the learning runtime (see
   :doc:`../guides/on-device-adaptation`) or a stability proof.

What it is
----------

A proportional-integral-derivative loop whose three gains are adjusted online by a small network
that is trained **on the device**, from the error history, while the loop runs.

Nothing new had to be added to the library to make this possible, and that is the point of the
page. A PID law is arithmetic; the adaptation is one training step. The mapping is:

.. list-table::
   :widths: 30 70

   * - error history
     - an input ring the application fills; the graph reads it as an ordinary tensor
   * - ``Kp``, ``Ki``, ``Kd``
     - the **parameters of a graph**, not of the controller: they live in the persist leg and are
       what ``step`` moves
   * - the network
     - one or two ``fc`` layers with a ``tanh`` in between -- small enough that the update fits a
       few kilobytes of gradient buffer
   * - the control law
     - ``out = Kp*e + Ki*integral(e) + Kd*d(e)`` is three ``mul`` cells, two ``add`` cells and a
       ``state`` cell that holds the previous error
   * - the adaptation
     - a ``GRAD`` pass over the head and one ``STEP``, exactly the loop
       :doc:`../guides/on-device-adaptation` describes
   * - the interpretable fallback
     - a rule the application applies **outside** the graph: if the network's suggested gains
       leave a band, blend back toward the rule-based ones. It is application policy, not a
       library API

Two consequences follow from writing it this way. The gains are ordinary parameters, so a loop is
adapting itself with the same machinery a model uses to keep learning after release -- there is no
separate "PID tuner" to test, version or explain. And the frozen part stays frozen: the encoder
that turns the error history into features sits in an ``EVAL`` graph with **no gradient buffers at
all**, so "frozen" is a property of the wiring rather than of discipline.

The training primitive, measured
--------------------------------

The mechanism this application stands on is a 4→6→6→2 MLP trained in place for 40
steps from the `k7_adapt` fixture. The source is
:doc:`../guides/on-device-adaptation`; its printed summary is:

.. literalinclude:: ../_generated/train_summary.txt
   :language: text

.. _fig-train-loss:

.. figure:: ../../images/OUT_train_loss.png
   :alt: Loss versus training step for the k7_adapt 4-6-6-2 MLP on a log scale
   :width: 85%

   Loss over 40 SGD steps, on a log scale. The curve does **not** show that the
   gradients are correct -- that is pinned by the `k7_adapt` finite-difference
   and independent-reference checks; it shows only that the loss falls inside
   40 steps. This is the training primitive, not a PID application result.

Where it ran
------------

**The mechanism has run; the PID application has not yet.** The training
primitive above ran on the host, and the same fixture is asserted on twelve
target cells by the KAT chains. The closed-loop PID case described on this page
is not built yet.

When the example lands it will be graded here, in the same vocabulary as every other page: ``host``
first, then ``one target``, then the memory budget on that target.

What it is not
--------------

- **Not a PID library.** There is no controller API to acquire, version or support; the loop is
  application code and the gains are graph parameters. A project that wants a network-based
  tuner as a dependency should keep one -- this page explains why this library does not need to
  become it.
- **Not general training.** One small head, one sample at a time, a fixed learning rate. The
  training-framework refusal in :doc:`../scope` states the same boundary: three execution modes and
  a caller-owned tape, no optimiser, no dataset loop.
- **Not a stability proof.** Adaptation changes the loop's closed-loop behaviour while it runs;
  the fallback rule exists because that is a real risk, not a formality.
