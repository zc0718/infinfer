On-device fine-tune: a motor ages, static error 17.5 → 0.01 rad/s
=================================================================

.. admonition:: Scope of this page

   **Answers:** how a compact inverse-dynamics head is fine-tuned on the device
   from its own measured speed and applied voltage while a simulated motor ages,
   and what a frozen copy versus the fine-tuned copy does to steady-state error.
   **Not here:** a physical motor wear test, a stability proof, a production
   autotuner, or a claim that unmodelled dynamics, sensor noise and target timing
   have been measured.

**Over a simulated one-hour aging run, a frozen 31-parameter inverse-dynamics
head lets the 100 rad/s static error grow to 17.5 rad/s. The same head, fine-tuned
in place from the drive's own encoder and voltage data, finishes at 0.0097 rad/s
and tracks the motor's required 100 rad/s voltage (7.21 V → 10.01 V) to within
0.036 V.**

**Where it ran:** ``host`` (deterministic fixed-step simulation: 40 healthy-motor
pretraining epochs, then 360,000 control ticks of 10 ms with a 0.05 rad/s encoder
quantum). **Not yet:** a physical motor wear test, a target timing run for this
full loop, or a noise model beyond that encoder quantum.

.. _fig-motor-aging:

.. figure:: ../../images/ALL_motor_aging.png
   :alt: Simulated one-hour motor aging: frozen head against on-device fine-tune
   :width: 96%

   Simulated one-hour aging run at 100 rad/s. Left: static error for a frozen head
   and an on-device fine-tuned head (log scale); the dotted line marks the wear step
   at 30 min. Right: the true required voltage at 100 rad/s against each head's
   prediction. The figure does **not** show a physical motor measurement, noise
   beyond the 0.05 rad/s encoder quantum, a stability proof, or a target timing
   result.

One idea
--------

A brushed DC motor turns a voltage into speed through winding resistance, back-EMF
and friction. As the motor ages, the voltage needed to hold a speed drifts. A
proportional outer loop alone leaves a static error proportional to that drift;
the loop here puts a learned inverse-dynamics model inside the loop:

.. math::

   a = \frac{\frac{K_t}{R}\left(u - K_e\omega\right)
            - b\omega - T_c\tanh(\omega/\omega_s) - T_{\text{load}}}{J}

The controller asks for acceleration :math:`a_{\text{cmd}} = 20(\omega_{\text{ref}}
- \omega)`, and a 4 → 6 → 1 tanh head turns the feature vector

.. math::

   x = \left[\frac{a}{100},\; \frac{\omega}{200},\;
              \tanh\left(\frac{\omega}{20}\right),\; 1\right]

into the motor voltage :math:`u`. The head has 31 parameters: 24 in the first
fully connected layer, six in the second and one output bias. It is pretrained on
40 epochs of healthy-motor data (4,000 samples of a two-tone voltage excitation;
mean squared voltage error 0.008478) and starts both runs from the same weights.

What makes the second run on-device fine-tuning is the target signal. After each
control tick the application knows the voltage :math:`u` it just applied, the
encoder speed it measured and the finite-difference acceleration
:math:`a_{\text{meas}} = (\omega_k-\omega_{k-1})/dt`. It forms the same four
features from the measured values, writes :math:`u` into the target slot, and runs
``infr_graph_forward → infr_graph_backward → infr_graph_step(1e-4)``. There is no
teacher oracle and no human label: the drive's own command and measured motion are
the supervision. The frozen branch keeps the pretrained head unchanged; the
fine-tuned branch takes one update per tick and keeps its parameter values in the
persistent state leg.

The plant is a reduced-order motor with nominal :math:`J = 2\times10^{-4}\,
\text{kg·m}^2`, :math:`R = 2.0\,\Omega`, :math:`K_t = K_e = 0.05`,
:math:`b = 10^{-4}`, :math:`T_c = 0.015\,\text{N·m}`, :math:`\omega_s = 20\,
\text{rad/s}` and :math:`T_{\text{load}} = 0.03\,\text{N·m}`. The one-hour profile
cycles through 50, 100, 150 and 200 rad/s in 5 s holds (20 s per cycle) and is
deterministic. Over that hour the winding resistance rises 30%, the torque and
back-EMF constants fall 20%, viscous and Coulomb friction double, and at 30 min a
25% wear step raises friction again. Static error is measured on the settled final
2 s of every 100 rad/s hold.

This is a different story from :doc:`adaptive-pid`. That page uses a teacher rule
to show one graph-update primitive across two time scales with a focus on control
accuracy. This page removes the teacher and asks whether the device can keep a
small model useful from its own operating data while the motor changes underneath
it.

Minimal C/C++ example
---------------------

The firmware builds the 14-slot, 8-node head once in ``INFR_GRAPH_STEP`` mode, marks
its three parameter slots trainable, and loads the 31 pretrained float weights.
Every tick it runs the control forward pass and then one self-supervised update:

.. code-block:: c

   #include <infinfer/infinfer.h>
   #include <math.h>
   #include <stdint.h>
   #include <string.h>

   enum { X, W1, Z1, H, W2, Y0, B2, Y, T, NEGT, M1, DIFF, SQ, LOSS, SLOTS };
   static const infr_graph_slot slots[SLOTS] = {
       {.elem_count = 4,  .rows = 1, .cols = 4,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 24, .rows = 6, .cols = 4,  .is_parameter = 1, .dtype = INFR_DTYPE_F32},
       {.elem_count = 6,  .rows = 1, .cols = 6,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 6,  .rows = 1, .cols = 6,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 6,  .rows = 1, .cols = 6,  .is_parameter = 1, .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .is_parameter = 1, .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1,  .dtype = INFR_DTYPE_F32},
   };
   static const uint32_t fc1_in[2] = {X, W1}, z1_out[1] = {Z1}, tanh_in[1] = {Z1};
   static const uint32_t h_out[1] = {H}, fc2_in[2] = {H, W2}, y0_out[1] = {Y0};
   static const uint32_t bias_in[2] = {Y0, B2}, y_out[1] = {Y};
   static const uint32_t negt_in[2] = {T, M1}, negt_out[1] = {NEGT};
   static const uint32_t diff_in[2] = {Y, NEGT}, diff_out[1] = {DIFF};
   static const uint32_t sq_in[2] = {DIFF, DIFF}, sq_out[1] = {SQ};
   static const uint32_t sum_in[1] = {SQ}, sum_out[1] = {LOSS};
   static const infr_graph_node nodes[8] = {
       {.op = "fc", .inputs = fc1_in, .input_count = 2, .outputs = z1_out, .output_count = 1},
       {.op = "tanh", .inputs = tanh_in, .input_count = 1, .outputs = h_out, .output_count = 1},
       {.op = "fc", .inputs = fc2_in, .input_count = 2, .outputs = y0_out, .output_count = 1},
       {.op = "add", .inputs = bias_in, .input_count = 2, .outputs = y_out, .output_count = 1},
       {.op = "scale", .inputs = negt_in, .input_count = 2, .outputs = negt_out, .output_count = 1},
       {.op = "add", .inputs = diff_in, .input_count = 2, .outputs = diff_out, .output_count = 1},
       {.op = "mul", .inputs = sq_in, .input_count = 2, .outputs = sq_out, .output_count = 1},
       {.op = "sum", .inputs = sum_in, .input_count = 1, .outputs = sum_out, .output_count = 1},
   };

   static double state_mem[36];
   static double activation_mem[128];

   static void features(float x[4], double omega, double accel)
   {
       x[0] = (float)(accel / 100.0);
       x[1] = (float)(omega / 200.0);
       x[2] = (float)tanh(omega / 20.0);
       x[3] = 1.0f;
   }

   int main(void)
   {
       infr_state_region state;
       infr_activation_region activation;
       infr_graph graph;

       infr_kernel_init();
       infr_kernel_set_tier(INFR_TIER_SCALAR);
       infr_state_init(&state, state_mem, sizeof state_mem);
       infr_activation_init(&activation, activation_mem, sizeof activation_mem);
       infr_graph_init(&graph, INFR_GRAPH_STEP, slots, SLOTS, nodes, 8,
                       NULL, &activation, &state);
       uint32_t trainable[3] = {W1, W2, B2};
       infr_graph_set_trainable(&graph, trainable, 3);
       ((float *)infr_graph_slot_data(&graph, M1))[0] = -1.0f;
       infr_state_seal(&state);

       /* Load the 31 pretrained floats into W1, W2 and B2 here. */

       double omega_prev = 0.0;
       double omega = 0.0;
       for (;;) {
           /* 1. control tick: features from measured speed and a_cmd. */
           double a_cmd = 20.0 * (100.0 - omega); /* example target */
           float x[4];
           features(x, omega, a_cmd);
           memcpy(infr_graph_slot_data(&graph, X), x, sizeof x);
           infr_graph_forward(&graph);
           float u = *(const float *)infr_graph_slot_data(&graph, Y);
           u = u > 24.0f ? 24.0f : (u < -24.0f ? -24.0f : u);

           /* 2. apply u to the motor, then read the next encoder sample. */
           double omega_next = omega;      /* application: next encoder reading */
           double omega_mid = 0.5 * (omega + omega_next);
           double a_meas = (omega_next - omega_prev) / 0.01;
           features(x, omega_mid, a_meas);

           /* 3. self-supervised fine-tune: the target is the applied voltage. */
           memcpy(infr_graph_slot_data(&graph, X), x, sizeof x);
           *(float *)infr_graph_slot_data(&graph, T) = u;
           infr_graph_forward(&graph);
           ((float *)infr_graph_grad_data(&graph, LOSS))[0] = 1.0f;
           infr_graph_backward(&graph);
           infr_graph_step(&graph, 1.0e-4f);
           omega_prev = omega;
           omega = omega_next;
       }
   }

The encoder read is the application's hook; the graph calls above are the public
ABI. Keeping the head in ``INFR_GRAPH_STEP`` costs 31 trainable float parameters
(124 B) in the persistent leg; an inference-only build can run the same head in
``INFR_GRAPH_EVAL`` without the backward/step calls.

Build, flash, run
-----------------

1. Build the firmware for the board with the library headers and archive:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o motor_aging.elf

2. Flash and open UART at 115200 baud:

   .. code-block:: sh

      openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program motor_aging.elf verify reset exit"

3. On the host, run the same control and update loop against the deterministic
   fixed-step plant. The simulated profile prints the static-error and voltage
   rows below; the script and plant fixture are development-side tools, not a
   requirement of the device program.

What you see
------------

Both runs start from the same pretrained 31-parameter head and see the same
simulated aging profile. A frozen head leaves a static error that grows with
aging; one update per 10 ms tick keeps the head aligned with the changed plant.

.. list-table:: Static error at 100 rad/s over the simulated hour
   :header-rows: 1
   :widths: 30 22 22 26

   * - Measurement
     - Frozen head
     - On-device fine-tune
     - Note
   * - First cycle (0.33 min)
     - 0.4160 rad/s
     - 0.0447 rad/s
     - after healthy pretraining; encoder quantum included
   * - Final cycle (60 min)
     - 17.5125 rad/s
     - 0.0097 rad/s
     - mean over the settled final 2 s of each 100 rad/s hold
   * - Worst cycle mean
     - 17.5125 rad/s
     - 0.0774 rad/s
     - fine peak at 2.67 min; single-sample peak 0.1270 rad/s
   * - Wear-step cycle (30.33 min)
     - 7.9375 rad/s
     - 0.0710 rad/s
     - fine drops to 0.0231 rad/s by 30.67 min; 0.0072 rad/s by 31.0 min

The head's 100 rad/s steady-state output follows the required voltage rather than
the fixed healthy voltage:

.. list-table:: Voltage at 100 rad/s (the required value is computed from the aged plant)
   :header-rows: 1
   :widths: 28 24 24 24

   * - Time
     - True required
     - Frozen head output
     - Fine-tuned head output
   * - First cycle (0.33 min)
     - 7.2061 V
     - 7.1375 V
     - 7.0798 V
   * - Final cycle (60 min)
     - 10.0123 V
     - 7.1375 V (error −2.8747 V)
     - 9.9763 V (error −0.0360 V)

The fine-tuned branch makes 359,999 updates (one per tick after the first sample),
moves its 31-float parameter vector by L2 distance 0.8473 from the pretrained
weights, and finishes within 0.036 V of the true aged required voltage. The frozen
branch's parameter vector does not move. The pretraining run itself reached mean
squared voltage error 0.008478 on the healthy-motor samples.

Honest edge
-----------

**The plant is a simulation, not a motor on a bench.** The fixed-step model is a
reduced-order DC-motor fixture whose aging profile is deliberately deterministic and
accelerated; it is not an identification of a particular motor, bearing or load.
The one-hour run is a simulated service-life profile, not an endurance test.

- **Not a noise claim.** The only sensor non-ideality in this run is a 0.05 rad/s
  encoder quantum; there is no additive measurement noise, current-sensor noise,
  dead-time, backlash or unmodelled dynamics. A real drive would filter the
  finite-difference acceleration and gate the update to valid windows; those
  choices are application policy and are not settled here.
- **Not a stability proof.** The proportional gain, learning rate, feature scale
  and clamp limits were chosen for this fixture. Four speed setpoints, a fixed load
  and one aging profile cannot prove closed-loop stability over all plants or all
  learning rates.
- **Not parameter identification.** The 31 weights fit the voltage needed over the
  tested operating envelope; they are not a unique physical estimate of
  resistance or friction. The page checks the 100 rad/s voltage and the static
  error, not individual plant parameters.
- **Not a full-model fine-tune claim.** This is a compact 31-parameter
  inverse-dynamics head; full-model fine-tuning memory and timing are different
  budgets and remain governed by :doc:`../getting-started/scope`.
- **Not a target timing result.** The graph update primitive itself has target
  evidence in :doc:`../evidence/gallery`, but this page's full simulated loop has
  not been timed or run on a physical board. The host run is what produced the
  rows above.

Deep dive
---------

- The execution modes, persistent state leg and retained activation leg behind the
  update are explained in :doc:`../architecture/graph-and-memory` and
  :doc:`../architecture/kernels-and-adaptation`.
- The public ``forward → backward → step`` contract and the adaptation checklist
  are in :doc:`../guides/model-to-infr-runtime`.
- For the teacher-oracle control story across two time scales, see
  :doc:`adaptive-pid`; for the target-cell adaptation evidence, see
  :doc:`../evidence/gallery`.
