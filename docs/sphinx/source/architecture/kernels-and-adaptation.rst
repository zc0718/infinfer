Kernels, backends and adaptation
================================

.. admonition:: Scope of this page

   **Answers:** how a graph node selects one implementation while the scalar reference
   stays the definition of correctness, and how on-device adaptation is expressed as an
   explicit loop over the same graph.
   **Not here:** artifact layout, tensor views or the memory legs (see
   :doc:`graph-and-memory`), the whole-library principles (see :doc:`principles`), or
   vendor benchmark numbers.

This page covers the bottom two questions of the architecture: how one declared kernel
cell reaches a scalar, SIMD or optional vendor implementation; and how the same graph
can take a bounded update step without becoming a separate training framework.

Kernel cells and tier selection
-------------------------------

.. _fig-arch-tiers:

.. figure:: ../../images/OUT_arch_04-kernel-tiers.svg
   :alt: Kernel node going through declared cell, tier selection, scalar, SIMD, vendor backends and parity contract
   :width: 88%

   **Answers:** how a node picks one implementation while keeping one correctness
   definition. **Does not answer:** throughput numbers for a specific silicon part, or a
   vendor SDK's internal scheduling.

The kernel matrix is a closed declaration: for every operator it names which dtype and
quantization combinations are supported, and which implementation tiers exist. The
scalar implementation is the correctness reference. Auto-vectorized C and platform
intrinsics are additional tiers — x86 SIMD, Arm NEON, Cortex-M DSP/MVE and RISC-V Vector
among them — and an optional vendor backend (for example CMSIS-NN or XNNPACK) sits
behind the same contract.

Two rules keep the matrix honest:

- **Undeclared means refused.** If a graph asks for a cell the matrix does not declare,
  initialisation returns an unsupported-status error instead of silently falling back to
  a different arithmetic.
- **The reference defines the result.** A platform or vendor tier is accepted because it
  matches the scalar reference within the declared tolerance, not because a benchmark
  says it is fast. Tier choice is therefore a performance policy; correctness stays
  anchored to one definition. For integer vendor responses the recorded allowance is one
  LSB at a rounding tie (G-440); the parity harness stays bit-exact when no vendor int8
  backend is compiled in and applies that one-LSB allowance only when one is active.

Selecting a tier is a policy decision made outside the model. The same graph can run
with the scalar reference on a new port while it is being brought up, then switch to a
platform SIMD tier or a vendor backend when the port has a parity result. The model bytes
do not change.

The adaptation loop
-------------------

.. _fig-arch-adaptation:

.. figure:: ../../images/OUT_arch_05-adaptation-loop.svg
   :alt: Explicit adaptation loop: sample, forward, loss seed, target, backward, step, persistent state, return to eval
   :width: 86%

   **Answers:** how bounded on-device adaptation is expressed as graph operations.
   **Does not answer:** how a teacher or target signal is produced, or whether an
   adaptation policy is stable or useful for a given plant.

Adaptation is not a separate framework. It is an explicit loop over the same graph
structure:

1. Run a forward pass on a sample or batch. When gradients are required, the graph
   retains what the reverse pass needs.
2. Write a loss seed — a gradient of the objective with respect to an output slot — into
   a graph slot. The target or teacher signal comes from the caller; the runtime does not
   smuggle one in.
3. Run the reverse pass. Gradient slots receive partial derivatives according to the
   graph's connections.
4. Call the update step with a learning rate. Only slots marked trainable are updated.
   The updated values live in the persistent state leg.
5. Return to evaluation mode when the adaptation window is over; no gradient buffers are
   kept for ordinary inference.

Because the graph is data, the same mechanisms serve a tiny controller and a larger
feature extractor. What stays application-owned is the *policy*: when adaptation is
allowed, what target is trusted, what rate is safe, and how the adapted state is
validated. The runtime only provides the bounded forward/backward/step primitives.

Where to go next
----------------

- **How artifact planning, tensor views and memory legs support this page:**
  :doc:`graph-and-memory`.
- **Back to the whole-library view:** :doc:`principles`.
- **Build and bring up a tier on a board:** :doc:`../guides/build-port-board`.
- **Read the public tier-selection story:** :doc:`../showcase/vendor-backend`.
- **See the adaptation loop in a control application:** :doc:`../showcase/adaptive-pid`.
- **See on-device fine-tuning driven by measured data:** :doc:`../showcase/motor-aging`.
