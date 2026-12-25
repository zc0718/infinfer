Kernels, backends and adaptation
================================

.. admonition:: Scope of this page

   **Answers:** how a kernel cell selects one implementation while the scalar
   reference stays the definition of correctness; the kernel contract and capability
   records, operator handler modes, backend descriptors and their lifecycle; and how
   on-device adaptation is expressed as an explicit loop over the same graph.
   **Not here:** artifact layout, planning, tensor views or the memory legs (see
   :doc:`graph-and-memory`), model coverage and extension boundaries (see
   :doc:`model-boundaries`), the whole-library principles (see :doc:`principles`), or
   vendor benchmark numbers.

This page covers the lower part of the architecture: how one declared kernel cell
reaches a scalar, SIMD or optional vendor implementation, how handlers and backend
descriptors declare their capabilities, and how the same graph can take a bounded update
step without becoming a separate training framework.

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
  LSB at a rounding tie; the parity harness stays bit-exact when no vendor int8 backend
  is compiled in and applies that one-LSB allowance only when one is active.

Selecting a tier is a policy decision made outside the model. The same graph can run
with the scalar reference on a new port while it is being brought up, then switch to a
platform SIMD tier or a vendor backend when the port has a parity result. The model bytes
do not change.

Kernel contract v2 and capability records
-----------------------------------------

The shape-free kernel body ``infr_kernel_fn`` and the five-field
``infr_kernel_desc`` remain the baseline; a kernel that needs operation-specific
data receives an explicit versioned parameter record instead of a wider
quantization struct. The additive public surface is:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Declaration
     - Contract
   * - ``infr_kernel_params``
     - ``bytes``, ``size`` and ``abi_version`` for one explicit parameter
       record; it carries no shape, stride, rank or tensor dimension.
   * - ``infr_kernel_v2_fn`` / ``infr_kernel_desc_v2``
     - Versioned body signature and registration record carrying both the legacy
       ``fn`` and the optional ``fn_v2`` hook.
   * - ``infr_kernel_register_v2`` / ``infr_kernel_execute``
     - Register the legacy row and hook (or attach a hook to an existing row
       with the same key and body); execute calls the legacy body when
       ``params`` is NULL and otherwise validates the record and calls the v2
       hook. A legacy-only row refuses explicit parameters with
       ``INFR_ERR_UNSUPPORTED``; malformed records return
       ``INFR_ERR_INVALID_ARGUMENT``.
   * - ``infr_group_size_params``
     - Explicit ``group_size`` record for 4-bit group kernels; legacy readers
       keep ``quant->channel_count`` compatible.
   * - ``infr_kernel_capability`` / ``infr_kernel_capability_info``
     - Matrix-derived answer for ``(name, dtype, quant, tier)``: legal
       dtype/quant and tier masks, parameter metadata, flag bits and tolerance.
       Undeclared cells or tiers return ``INFR_ERR_UNSUPPORTED``.

``infr_kernel_capability`` reports ``INFR_KERNEL_CAP_DECLARED`` from the matrix
row and adds ``INFR_KERNEL_CAP_IMPLEMENTED`` only when the row is registered in
the build; scratch alignment and parameter metadata are reported even when no
body is linked. ``infr_quant`` stays a frozen 13-field record: per-cell options
use explicit parameter records or versioned extensions, not new overloaded
fields. Weight-layout bits such as ``INFR_WEIGHT_K_MAJOR_TILE4`` are carried
through the slot and consumed only by a compatible packed consumer (see
:doc:`graph-and-memory`).

Handler capability modes
------------------------

``infr_op_handler`` version 3 adds a ``modes`` capability bitmask and an optional
``backward`` callback. ``INFR_OP_MODE_EVAL`` is mandatory; ``INFR_OP_MODE_GRAD`` and
``INFR_OP_MODE_STEP`` are optional, ``STEP`` requires ``GRAD``, and either training bit
requires a non-null ``backward`` callback. The capability decision is made in
``infr_graph_init``, not in the forward dispatch loop: a node whose handler lacks
the graph's mode is refused with ``INFR_ERR_UNSUPPORTED``. A custom handler that
shadows a built-in name does not inherit the built-in reverse path. Legacy v1/v2
descriptors and a v3 descriptor with zero ``modes`` normalize to ``EVAL`` plus
``INFR_OP_HANDLER_PARAM_OPAQUE``. ``src/spec/vocab.yml`` owns the single
handler-mode matrix; the generated table is consulted at init and there is no
second hand-written capability list.

Structure extension capsules
----------------------------

The initial graph-internal structure operators are composed rows in the same
matrix, executed by trusted built-in handlers in the graph layer:

- ``stateful_scan`` (class B) evaluates the bounded recurrence
  ``s_t = a * s_{t-1} + b * x_t`` over ``[steps, state_size]`` rows from per-lane
  factors and an explicit initial state. ``infr_scan_params.max_steps`` is a
  refusal bound, not a clamp; the operator keeps no hidden state and writes each
  step's state to its output rows.
- ``sparse_conditional`` (class C) selects one of a bounded set of branches from
  a gate vector. This version implements top-1 only; a tie goes to the lower
  branch index. ``infr_route_params`` carries ``k`` and ``branches`` and
  ``k != 1`` is refused as unsupported.
- ``gather`` (class D) reads rank-2 f32 data through rank-2 int32 coordinates and
  writes a fixed zero for an out-of-range coordinate rather than clamping or
  wrapping.

These rows declare ``fp32/none`` and an explicit no-gradient reason, so their
handlers support ``EVAL`` only. They compose the existing shape-free kernels
(``mul``, ``add``, ``copy``); the new ``infr_scan_params`` and
``infr_route_params`` records are additive public parameter records, not shape or
stride arguments to a kernel. No arbitrary extension code is loaded at run time,
and host-only orchestration (class F) remains outside the public ABI. See
:doc:`model-boundaries` for the class vocabulary and carrier rules, and
:doc:`../development/add-a-structure-extension` for the extension workflow.

Backend descriptors and lifecycle
---------------------------------

``include/infinfer/runtime/backend.h`` exposes one versioned descriptor and
capability-query contract for internal tiers and vendor backends:

- ``infr_backend_descriptor`` carries ``struct_size``, ``version``, the stable
  name, ``tier``, ``platform_mask``, ``feature_flags``, handle and scratch
  alignment, determinism/thread/baremetal flags, ``query``, optional
  ``prepare``/``run``/``release`` callbacks, and ``handle_bytes`` /
  ``handle_alignment`` for caller-owned storage.
- ``infr_backend_query`` names operator, dtype, quantization, optional shape,
  required layout and optional quantization record; ``query`` returns
  ``INFR_OK``, ``INFR_ERR_UNSUPPORTED`` for an undeclared cell,
  ``INFR_ERR_NOT_IMPLEMENTED`` when the backend or build path is absent, or
  ``INFR_ERR_INVALID_ARGUMENT`` for malformed arguments.
- ``infr_backend_call`` is the typed call record for a prepared handle;
  ``infr_backend_platform_query`` fills ``infr_backend_platform_info`` with
  platform bits, feature bits, RISC-V VLEN and descriptor count. Static-table
  accessors are ``infr_backend_descriptor_count``,
  ``infr_backend_descriptor_at``, ``infr_backend_descriptor_find`` and
  ``infr_backend_descriptor_query``. The public header contains no vendor types;
  adapters live behind ``src/backend/``.

The lifecycle callbacks are all-present or all-absent; nonzero handle storage
requires the trio, and handle/scratch alignments are nonzero powers of two.
Internal tiers leave the callbacks NULL with ``handle_bytes == 0``; the vendor
descriptors use a 32-byte, 8-byte-aligned caller-owned handle. The vendor
lifecycle covers ``fc`` int8 with rank-2 shape ``[out_c][terms]`` and
``quant_params`` carrying the resolved Q0.31 multiplier, shift and output zero
point; other declared vendor cells answer queries but their ``prepare`` returns
``INFR_ERR_NOT_IMPLEMENTED``.

CMSIS-NN is the Arm/bare-metal vendor path, with its optional float feature
reported in the descriptor; XNNPACK is Linux/SoC only and reports
``baremetal_ok == 0``; the in-tree RVV tier has its own descriptor, reports
runtime VLEN through the platform query and remains the bare-metal fallback and
parity oracle. Build configuration keeps CMSIS-NN and XNNPACK mutually exclusive
for this release and fails with a readable policy error when both are requested;
supporting both awaits a real per-node selection need and a measured dispatch
policy. The legacy ``infr_backend_*`` operation entry points remain present and
unchanged.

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
- **How model coverage and future structures are bounded:**
  :doc:`model-boundaries`.
- **How to add a bounded structure extension:**
  :doc:`../development/add-a-structure-extension`.
- **Back to the whole-library view:** :doc:`principles`.
- **Build and bring up a tier on a board:** :doc:`../guides/build-port-board`.
- **Read the public tier-selection story:** :doc:`../showcase/vendor-backend`.
- **See the adaptation loop in a control application:** :doc:`../showcase/adaptive-pid`.
- **See on-device fine-tuning driven by measured data:** :doc:`../showcase/motor-aging`.
