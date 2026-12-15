Cross-domain adaptive PID: 10 ms motion, 100 ms heat
====================================================

.. admonition:: Scope of this page

   **Answers:** what the cross-domain adaptive-control story runs, how one learner
   behaves on a fast motion plant and a slow thermal plant, how to put the loop on a
   device, and what it does not prove.
   **Not here:** a stability proof, an industrial autotuner, or a factory
   self-calibration claim.

**One 63-parameter learner adjusts PID gains for a 10 ms motion plant and a 100 ms
thermal plant through the same ``forward → backward → step`` graph loop.**

**Where it ran:** ``host`` (fixed-step simulations). A target timing run for this
application is **not yet** measured.

.. _fig-adaptive-control:

.. figure:: ../../images/ALL_adaptive_control.png
   :alt: Same adaptive learner on the motion step and thermal setpoint step
   :width: 94%

   The same learner on the motion step (10 ms) and the thermal setpoint step (100 ms):
   fixed gains dashed, adaptive solid. The figure does **not** show a stability proof,
   a physical hardware measurement, or a target timing result; both plants are
   simulations.

One idea
--------

Both plants expose the same control problem: error and error history feed six
normalised features, a small network proposes three gain deltas, and one in-place
gradient step updates the 63 graph parameters. Gains stay inside application-defined
box limits. If a proposal is non-finite, out of band, or has the wrong sign, the
application falls back to its teacher rule for that tick.

The plants differ in time scale, not in the learner: the motion loop runs every 10 ms
around a second-order plant with a saturating actuator; the thermal loop runs every
100 ms around a two-node RC network with a deadband and hysteresis actuator. That is
the point of the story: the same graph primitive is useful when the object is fast and
when the object is slow.

Minimal C/C++ example
---------------------

The device program is a control tick with one graph in ``INFR_GRAPH_STEP`` mode. The
model is a normal ``.infr`` artifact; convert it once with ``xxd -i`` so the firmware
has no filesystem dependency.

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include "pid_model.h"            // xxd -i pid_model.infr > pid_model.h

   static infr_graph_slot slots[INFR_GRAPH_MAX_SLOTS];
   static infr_graph_node nodes[INFR_GRAPH_MAX_NODES];
   static uint32_t edges[512];
   static uint64_t params[PARAM_WORDS];
   static unsigned char workspace_mem[WORKSPACE_BYTES];
   static unsigned char activation_mem[ACTIVATION_BYTES];
   static unsigned char state_mem[STATE_BYTES];

   int main(void)
   {
       infr_blob_graph blob{};
       infr_blob_graph_open(pid_model_infr, pid_model_infr_len, &blob);

       infr_blob_plan plan{};
       infr_blob_graph_plan(&blob, &plan);
       infr_blob_graph_build(&blob, slots, plan.slot_count, nodes, plan.node_count,
                             edges, plan.edge_count, params, plan.param_bytes);

       infr_workspace ws{};
       infr_activation_region act{};
       infr_state_region state{};
       infr_workspace_init(&ws, workspace_mem, sizeof workspace_mem);
       infr_activation_init(&act, activation_mem, sizeof activation_mem);
       infr_state_init(&state, state_mem, sizeof state_mem);
       infr_kernel_init();

       infr_graph graph{};
       infr_graph_init(&graph, INFR_GRAPH_STEP, slots, plan.slot_count,
                       nodes, plan.node_count, &ws, &act, &state);
       infr_blob_graph_constants(&blob, &graph);

       uint32_t trainable[1] = { /* parameter slot id from the model's slot table */ 0 };
       infr_graph_set_trainable(&graph, trainable, 1);
       infr_state_seal(&state);

       for (;;) {
           // 1) copy the six normalised features into the input slot
           // 2) run forward, write the loss seed, run backward, then one update
           infr_graph_forward(&graph);
           infr_graph_backward(&graph);
           infr_graph_step(&graph, 0.05f);
           // 3) read three proposed gain deltas, clamp, apply, print via UART
           //    sleep until the next 10 ms or 100 ms tick
       }
   }

Build, flash, run
-----------------

1. Convert the model once: ``xxd -i pid_model.infr > pid_model.h``.
2. Build for the board (substitute your include/library paths and linker script):

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o adaptive_pid.elf

3. Flash and open the UART at 115200 baud:

   .. code-block:: sh

      openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program adaptive_pid.elf verify reset exit"

4. Each tick prints the scenario, fixed/adaptive ITAE and the proposed gains. The host
   build (``cc -O2 -std=c11 ...``) prints the same loop from the simulated plant.

What you see
------------

The motion loop runs four scenarios over 600 steps of 10 ms; the thermal loop runs
three scenarios over 1,500 steps of 100 ms. The adaptive controller never diverges and
is never worse than the fixed-gain baseline by ITAE:

.. list-table:: Motion PID (fixed → adaptive ITAE)
   :header-rows: 1
   :widths: 34 22 22 22

   * - Scenario
     - Fixed ITAE
     - Adaptive ITAE
     - Outcome
   * - Step
     - 1.83
     - 0.46
     - lower error
   * - Multi-setpoint
     - 6.30
     - 5.04
     - lower error
   * - Disturbance
     - 1.85
     - 1.48
     - lower error
   * - Actuator saturation
     - 27.13
     - 27.13
     - tie inside limits

.. list-table:: Thermal PID (fixed → adaptive ITAE)
   :header-rows: 1
   :widths: 34 22 22 22

   * - Scenario
     - Fixed ITAE
     - Adaptive ITAE
     - Outcome
   * - Setpoint step
     - 11632.29
     - 10558.82
     - lower error
   * - Ambient step
     - 11677.89
     - 10875.86
     - lower error
   * - Heat-capacity increase
     - 15266.75
     - 14612.04
     - lower error

The worst adaptive/fixed ITAE ratio is 1.0000 on the motion matrix (the saturation
tie) and 0.9571 on the thermal matrix.

.. _fig-adaptive-pid:

.. figure:: ../../images/ALL_adaptive_pid.png
   :alt: Step response and adaptive gain traces for the simulated PID loop
   :width: 88%

   Step-scenario response and adaptive gain traces on the motion plant. The figure does
   **not** show a stability proof or a target timing measurement; the plant is a
   simulation.

.. _fig-adaptive-thermal:

.. figure:: ../../images/ALL_adaptive_thermal.png
   :alt: Temperature response and adaptive gain traces for the thermal setpoint step
   :width: 88%

   Temperature response and adaptive gain traces on the thermal setpoint step. The
   figure does **not** show a physical plant measurement or a target timing result; the
   plant is a simulation.

The learner itself is a 4 → 6 → 6 → 2 MLP trained in place for 40 steps; a separate
finite-difference test pins its gradients, so the loss curve is not asked to prove
gradient correctness.

.. _fig-train-loss:

.. figure:: ../../images/OUT_train_loss.png
   :alt: Loss versus training step for the 4-6-6-2 MLP on a log scale
   :width: 72%

   Loss over 40 SGD steps on a log scale. The curve does **not** show that the
   gradients are correct; it shows only that the loss falls inside 40 steps.

Honest edge
-----------

**Domain boundary.** The teacher rule in these simulations is an oracle: it supplies the
desired gain deltas, so this is a controlled demonstration of the graph-update
primitive, not a deployable self-commissioning controller. A real adaptive controller
needs excitation and identifiability, bounded updates, actuator and anti-windup
analysis, and a safety review; none of those is claimed to be solved by these scenarios.
In particular, this page does **not** claim that a device learns its own sensor or plant
bias after manufacturing: that would require a reference or a known excitation and is a
different engineering problem.

- **Not a PID library or an autotuner.** There is no controller API to acquire, version
  or support; the loop and the teacher oracle are application code.
- **Not a stability proof.** Adaptive gains change closed-loop behaviour while the loop
  runs; the fallback rule exists because that is a real risk, and seven simulated
  scenarios cannot settle it.
- **Not a physical-plant claim.** The two-node RC network, deadband and hysteresis are
  simulation fixtures, not an identification of a particular heater, motor or part.
- **Not general training.** One small head, one sample at a time, a fixed learning rate;
  the training-framework boundary in :doc:`../getting-started/scope` is unchanged.
- **Not a target timing claim.** The 10 ms and 100 ms ticks are simulation steps, not
  measurements on a part.

Deep dive
---------

- The execution modes and memory legs behind the loop are explained in
  :doc:`../architecture/graph-and-memory`.
- The update-operation details and the evidence boundary are in
  :doc:`../guides/model-to-infr-runtime` and
  :doc:`../guides/verify-measure-claim`.
- For an on-device fine-tune story driven by measured encoder and voltage data,
  see :doc:`motor-aging`.
- For a portable vision story on the same runtime, see :doc:`digit-recognizer`.
