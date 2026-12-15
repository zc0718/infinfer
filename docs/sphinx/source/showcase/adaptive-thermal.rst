Adaptive PID on a thermal plant
===============================

.. admonition:: Scope of this page

   **Answers:** what the thermal adaptive-control case runs, how the plant and
   scenarios are modelled, and what the page does not prove.
   **Not here:** a stability proof, a chip timing measurement, or an operator
   walkthrough (see :doc:`../capability` and :doc:`../guides/on-device-adaptation`).

**A slow two-node thermal plant with a deadband actuator, controlled by the same
63-parameter adaptive PID as the motion case.**

**Where it ran:** ``host`` (a fixed-step two-node RC simulation with a deadband
and hysteresis actuator). A target run for this application is **not yet**
measured.

.. _fig-adaptive-thermal:

.. figure:: ../../images/ALL_adaptive_thermal.png
   :alt: Temperature response and adaptive gain traces for the thermal setpoint step
   :width: 90%

   Temperature response and adaptive gain traces on the setpoint step. The
   figure does **not** show a stability proof, a physical plant measurement, or
   a target timing result: the plant is a simulation and the target budget is
   not yet measured.

Quick run
---------

.. code-block:: sh

   python3 docs/sphinx/scripts/quickstart.py thermal

.. literalinclude:: ../_generated/quickstart_thermal.txt
   :language: text

This is the shared C++ prototype in the Doxygen case page; the matrix below is
the full generated evidence.

What it is
----------

The plant models a heater/cooler driving a mass node that couples to an air node
and the environment. The actuator has a deadband with hysteresis, and the
controller is the same 6→6→3 gain-adaptation graph used by
:doc:`adaptive-pid`: a forward pass proposes gain deltas, a teacher rule supplies
the desired deltas, and one ``GRAD``/``STEP`` updates the 63 parameters. A fixed
gain PID is the baseline on every scenario.

.. csv-table:: Thermal scenario matrix (fixed vs adaptive)
   :file: ../_generated/thermal_matrix.csv
   :header-rows: 1
   :widths: 16 9 8 9 9 8 7 7 7 7

The three scenarios are a setpoint step (20→25 °C), an ambient-temperature step,
and a 50% heat-capacity change. In all three the adaptive controller does not
diverge, keeps the gains inside their limits, and has lower ITAE than the fixed
baseline.

.. literalinclude:: ../_generated/thermal_summary.txt
   :language: text

Where it ran
------------

**Host.** The three scenarios ran as fixed-step two-node RC simulations (1500
steps of 100 ms each). The adaptive controller never diverged, stayed inside
the gain limits, and improved ITAE over the fixed baseline in every scenario.
The generated matrix and trace are checked byte for byte by the example-outputs
gate. A target run and its memory budget for this application are **not yet**
measured.

What it is not
--------------

- **Not a physical thermal model.** The two-node RC network and deadband are a
  simulation fixture, not a calibration of a particular heater, room or part.
- **Not a stability proof.** Adaptive gains change closed-loop behaviour; the
  page shows the recorded scenarios, not a guarantee over every disturbance.
- **Not a hard-real-time measurement.** The 100 ms period leaves the learning
  step ample room in the simulation, but no target instruction count is claimed
  here.
- **Not a second optimiser.** The learner is the same graph primitive described
  in :doc:`../guides/on-device-adaptation`; the plant is never differentiated
  through.

Reproduce
---------

.. code-block:: sh

   python3 docs/sphinx/scripts/thermal_case/run_matrix.py --check
