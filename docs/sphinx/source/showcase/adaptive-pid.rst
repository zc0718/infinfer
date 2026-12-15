Adaptive PID, as one application
================================

.. admonition:: Scope of this page

   **Answers:** what the adaptive PID showcase runs, how it is simulated, where it
   ran, and what it does not prove.
   **Not here:** the algorithm details of the learning runtime (see
   :doc:`../guides/on-device-adaptation`) or a stability proof.

**A PID loop whose three gains are adjusted on every 10 ms tick by a 63-parameter
graph trained in place from the error history.**

**Where it ran:** ``host`` (fixed-step simulated plant). A target run for this
application is **not yet** measured.

.. _fig-adaptive-pid:

.. figure:: ../../images/ALL_adaptive_pid.png
   :alt: Step response and adaptive gain traces for the simulated PID loop
   :width: 92%

   Step-scenario response and adaptive gain traces (fixed gains dashed, adaptive
   solid). The figure does **not** show a stability proof or a target timing
   measurement; the plant is a simulation.

Quick run
---------

.. code-block:: sh

   python3 docs/sphinx/scripts/quickstart.py nnpid

.. literalinclude:: ../_generated/quickstart_nnpid.txt
   :language: text

This is the shared C++ prototype in the Doxygen case page; the matrix below is
the full generated evidence.

What it is
----------

The application closes the loop around a second-order plant driven through a
saturating actuator. It starts from fixed gains, reads error and error history
into six normalised features, and runs a small network whose forward pass
proposes three gain deltas. A teacher rule supplies the target deltas, one
backward pass computes the gradient on the 63 graph parameters, and one step
updates them. The gains stay inside the application's box limits. If a proposal
is non-finite, out of band, or has the wrong sign, the application falls back to
the teacher rule for that tick. The adaptation policy and the fallback live in
application code, outside the library.

The four scenarios are a step, a multi-setpoint profile, a disturbance, and
actuator saturation. The adaptive controller never diverges and is never worse
than the fixed baseline by ITAE; it ties the fixed baseline in saturation.

.. csv-table:: PID scenario matrix (fixed vs adaptive)
   :file: ../_generated/nnpid_matrix.csv
   :header-rows: 1
   :widths: 13 8 7 8 7 7 6 6 6 6

.. literalinclude:: ../_generated/nnpid_summary.txt
   :language: text

The learner behind it
---------------------

The mechanism is the same 4→6→6→2 MLP trained in place for 40 steps from the
``k7_adapt`` fixture; its printed summary is:

.. literalinclude:: ../_generated/train_summary.txt
   :language: text

.. _fig-train-loss:

.. figure:: ../../images/OUT_train_loss.png
   :alt: Loss versus training step for the k7_adapt 4-6-6-2 MLP on a log scale
   :width: 82%

   Loss over 40 SGD steps, on a log scale. The curve does **not** show that the
   gradients are correct -- that is pinned by the ``k7_adapt``
   finite-difference and independent-reference checks; it shows only that the
   loss falls inside 40 steps. This is the training primitive, not the closed-loop
   PID result above.

Where it ran
------------

**Host.** The four scenarios above ran as fixed-step simulations (600 steps of
10 ms each), with the adaptive controller never worse than the fixed baseline.
The 63-parameter graph update runs inside the same deterministic host build as
the training-primitive checks, and the generated trace is checked byte for byte
by the example-outputs gate. A target run and its memory budget for this
application are **not yet** measured.

What it is not
--------------

- **Not a PID library.** There is no controller API to acquire, version or
  support; the loop is application code and the gains are graph parameters. A
  project that wants a network-based tuner as a dependency should keep one --
  this page explains why this library does not need to become it.
- **Not general training.** One small head, one sample at a time, a fixed
  learning rate. The training-framework refusal in :doc:`../scope` states the
  same boundary: three execution modes and a caller-owned tape, no optimiser, no
  dataset loop.
- **Not a stability proof.** Adaptation changes the loop's closed-loop behaviour
  while it runs; the fallback rule exists because that is a real risk, not a
  formality, and four simulated scenarios cannot settle it.
- **Not a target timing claim.** No cycle count or instruction count for the
  closed-loop case is claimed here; the 10 ms tick is the simulation step, not a
  measurement on a part.

Reproduce
---------

.. code-block:: sh

   python3 docs/sphinx/scripts/nnpid_case/run_matrix.py --check
