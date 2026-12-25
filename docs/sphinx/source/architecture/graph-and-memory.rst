Artifact, plan, graph and memory
================================

.. admonition:: Scope of this page

   **Answers:** how a model artifact becomes a runnable graph: container sections,
   the explicit Plan stage and its report, external weights and plan hints, slots,
   nodes, tensors and quantization, the caller-owned memory legs and execution modes,
   and profile-driven capacity limits.
   **Not here:** the whole-library principles (see :doc:`principles`), kernel tiers,
   backends and the adaptation loop (see :doc:`kernels-and-adaptation`), model
   coverage and extension boundaries (see :doc:`model-boundaries`), or build/import
   recipes (see :doc:`../guides/model-to-infr-runtime`).

This page covers the middle of the abstraction ladder: the portable artifact, the graph
that is built from it, and the memory regions that make that graph runnable. The
important idea is that a graph is ordinary data — slots and nodes — and that every byte a
node reads or writes lives in a region the caller owns.

From model bytes to a runnable graph
------------------------------------

.. _fig-arch-lifecycle:

.. figure:: ../../images/OUT_arch_02-model-lifecycle.svg
   :alt: Artifact lifecycle from ONNX or TFLite model through container, open, plan, build, execute, output
   :width: 80%

   **Answers:** the one-way path from a trained model to a running graph and its output
   tensors. **Does not answer:** training, calibration, accuracy evaluation or the
   meaning of any particular model's output.

The left side of the path is deliberately small: a front end translates a supported
subset of a model description into the `.infr` container. The container is a document,
not a live object. Reading it is a validation step; planning is a translation step; the
runtime graph is the executable form.

Three properties fall out of this separation:

- **The artifact is portable.** Moving a model from a Cortex-M part to an AArch64 Linux
  target moves the same bytes; only the plan's memory budget and the chosen kernel tier
  change.
- **Planning is explicit.** Shape checks, alias handling and fused-activation lowering
  happen before the first execution, so a malformed graph fails at the boundary instead
  of partway through a control loop. When an image carries a finite shape table, the
  caller selects one allowed shape at plan time; the selected geometry is then fixed
  for that plan and build, with no per-call allocation or cache.
- **The graph is inspectable.** Slots and nodes are tables. A debugger or an inspection
  tool can read them without executing an operator.

.. _arch-plan-stage:

The explicit Plan stage
-----------------------

Between an opened image and ``infr_graph_init`` sits an optional, deterministic
Plan stage: it turns container records into slots, nodes and parameter bytes, and
produces a caller-owned report that can be reconciled with the runtime. It does
not change the ``.infr`` wire format or the ``infr_graph_slot`` /
``infr_graph_node`` layouts. The legacy ``infr_blob_graph_plan``,
``infr_blob_graph_plan_preflight``, ``infr_blob_graph_build``,
``infr_blob_graph_to_runtime`` and ``infr_blob_graph_constants`` entry points
remain valid for fixed-shape images; their default path is the P0 canonicalize
pass, which reproduces the existing slot table, node table, operand order and
parameter bytes. An image carrying a bounded shape table refuses the unbound
plan, preflight, report, build, build-plan and to-runtime entry points with
``INFR_ERR_INVALID_ARGUMENT``: the caller must name one allowed shape through
``infr_blob_graph_plan_shape`` and ``infr_blob_graph_build_shape``.
``infr_blob_graph_constants`` remains usable because overrides name runtime slots
only and never payload slots.

The public records are append-only and carry ``struct_size`` / ``version``:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Record
     - Contract
   * - ``infr_plan_options``
     - ``struct_size``, ``version``, the requested ``pass_mask``, reserved
       ``flags`` and ``decision_capacity`` for caller-provided
       ``infr_plan_decision`` entries. Unknown flags and unknown pass bits are
       refused.
   * - ``infr_plan_report``
     - Passes actually applied; emitted table extents (``slot_count``,
       ``node_count``, ``edge_count``, ``param_bytes``); external declaration
       totals (``external_count``, ``external_bytes``); ``prepack_bytes``;
       memory-floor/peak and reuse counters (``state_floor``, ``state_peak``,
       ``workspace_floor``, ``workspace_peak``, ``scratch_peak``,
       ``reused_slot_count``, ``alias_count``); ``dropped_node_count``,
       ``decision_count``; and ``hint_state`` / ``hint_mismatch_mask``.
   * - ``infr_plan_decision``
     - Fixed-size, pointer-free entries written in node order: ``pass``,
       ``node_index``, ``choice`` and ``detail``.

The pass bits are explicit and opt-in beyond the always-on canonical pass:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Pass bit
     - Meaning
   * - ``INFR_PLAN_PASS_P0_CANONICALIZE``
     - Always on: activation lowering, aliases, parameter/scale expansion and
       deterministic table order. Output is byte-identical to the legacy path.
   * - ``INFR_PLAN_PASS_P1_LIVENESS_REUSE``
     - Report non-overlapping EVAL workspace intervals and reuse; with
       ``INFR_GRAPH_INIT_REUSE_WORKSPACE``, ``infr_graph_init_ex`` applies the
       same strict non-overlap rule at runtime. Graphs beyond the bounded
       tracker or with ``reshape`` views fall back to sequential allocation.
   * - ``INFR_PLAN_PASS_P2_DCE_FOLD``
     - Remove unreachable translated nodes and optionally fold bounded
       constant-input F32 ReLU records (at most 4 records, 64 elements each and
       128 elements total; a budget overrun disables folding for the graph).
       Report and emitter agree on post-DCE extents.
   * - ``INFR_PLAN_PASS_P3_FUSE_DECISION``
     - Record a ``KEEP_LOWERED`` decision for activation-bearing records when no
       fused execution path is available; report-only today.
   * - ``INFR_PLAN_PASS_P4_VENDOR``
     - Query vendor descriptors and record ``VENDOR`` or ``SCALAR_FALLBACK``
       decisions for the bounded F32 ``add``/``mul`` cell; report-only, with no
       table, prepack or scratch change.

``infr_blob_graph_plan_report`` runs the report with the opened blob, options, a
caller-owned report pointer and an optional decision array; a capacity-limited
array receives the first decisions while ``decision_count`` reports the total.
``infr_blob_graph_build_plan`` emits tables for P0 or P2; for P2 it requires
capacities from the matching report. ``infr_blob_graph_constants_plan`` fills
folded and lowering constants with the same options, while
``infr_blob_graph_constants`` remains the P0/legacy pair.

The stage is caller-owned and deterministic: no hidden heap, no background
thread and no pointer values in serialized plan data; record order fixes table
order; every reported size can be reconciled with ``infr_*_used()`` and
``infr_graph_slot_data()``; a v8 plan hint is advisory and is compared only after
the graph walk. P1 and P2 can change runtime reuse or emitted tables; P3 and P4
are report-only and never change table extents, prepack or scratch accounting.
The legacy plan/build APIs and P0 output bytes stay unchanged.

.. _arch-external-weights:

External weights and the v8 artifact
------------------------------------

Format v8 adds an optional external-weight table in ``INFR_SECTION_TENSORS`` and
an optional 32-byte ``INFRPLAN`` advisory hint in ``INFR_SECTION_PLAN``.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Item
     - Contract
   * - External-weight record
     - Fixed 32 bytes: ``slot_index``, ``flags`` (bit 0 marks external memory
       required; unknown bits refused), 64-bit ``offset`` and ``length``,
       ``crc32`` over the caller bytes and a zero ``reserved`` word. At most 256
       records; duplicate sections, duplicate slot indices, zero lengths,
       overflowing ranges and section CRC mismatches are refused.
   * - Readers
     - ``infr_container_external_count``, ``infr_container_external_at`` and
       ``infr_container_external_verify`` expose and verify the declaration.
       Verification checks ``memory_len`` (``INFR_ERR_BUFFER_TOO_SMALL`` when it
       does not fit) and compares the declared CRC32 with caller bytes; it never
       allocates or retains the memory.
   * - Plan hint
     - ``infr_container_plan_hint`` returns ``INFRPLAN`` fields (slot count,
       node count, workspace estimate) only after the PLAN section CRC check;
       unknown schema or non-zero flags return ``INFR_ERR_UNSUPPORTED``, and
       malformed payloads return ``INFR_ERR_INVALID_ARGUMENT``. Empty, opaque or
       legacy hints are valid as "no structured hint"; a mismatch is reported in
       ``hint_state`` / ``hint_mismatch_mask`` and never changes the plan.
   * - Prepacked filters
     - ``infr_conv2d_f32`` consumes an ``INFR_WEIGHT_K_MAJOR_TILE4`` filter only
       when the build has a packed consumer; otherwise it returns
       ``INFR_ERR_UNSUPPORTED`` instead of reading tiles as rows. Row-major
       filters keep the one-time workspace pack fallback. ``prepack_bytes``
       counts eligible row-major F32 unquantized conv2d filter bytes and is zero
       for already-tiled filters.

The payload bytes belong to the caller. ``infr_blob_graph_bind_external`` takes
the opened blob, a caller memory buffer and length, and a runtime slot table; it
verifies records against the table, range, CRC32 and geometry before mutating any
slot, and a refused call leaves the table unchanged. On success each named slot
receives ``infr_graph_slot.external_data = memory + offset`` and is marked as a
parameter, with no allocation or copy. Payload-less external slots (``byte_len
== 0``) bind when the record length matches the slot geometry and no node writes
the slot; inline parameter records must match the slot's inline length and
geometry. ``infr_blob_plan.external_count`` and ``external_bytes`` (and the plan
report) describe the declaration.

``infr_graph_init`` in ``EVAL`` mode skips state-leg allocation for a slot with
non-null ``external_data`` and points the graph directly at caller memory; it
refuses bound non-parameter slots, misaligned pointers and ``GRAD``/``STEP``
modes. When every parameter is bound, the caller may pass a null state region;
the saving is observable through ``infr_state_used``. The constants entry points
skip bound slots and refuse an unbound external declaration rather than copying
an inline payload over it. The same v8 blob runs with identical output bits and
zero-copy structure on the host and on the house ARMv7 Linux/QEMU target.

.. _arch-shape-tables:

Bounded shape tables (class E)
-------------------------------

A bounded shape table lets one artifact declare a finite set of allowed runtime
shapes. It is carried as a ``shape_table`` META record (kind 8) with feature
``shape_table@1``. Schema version 1 uses a 16-byte header (``INFRCHPS`` magic,
schema, header size and entry count) followed by at most
``INFR_SHAPE_TABLE_MAX_ENTRIES`` (16) entries; each entry has a u32 override
count followed by 24-byte override records with ``slot_index``, ``rank`` and
four dimensions. The container reader validates counts against the remaining
payload without allocating.

Overrides apply to runtime (payload-less) slots only; a constant slot keeps the
shape defined by its payload bytes. Slot indices are strictly ascending, rank is
1..4, dimensions past ``rank`` are zero and element counts must not overflow. An
unknown schema or record version returns ``INFR_ERR_UNSUPPORTED``; a duplicate
record, malformed payload, out-of-range count or constant-slot override returns
``INFR_ERR_INVALID_ARGUMENT``.

The public queries are ``infr_container_shape_table_count``,
``infr_container_shape_slot_count`` and ``infr_container_shape_slot_at``, with
``infr_shape_override`` describing one override. The graph-binding path adds
``infr_blob_graph_shape_count``, ``infr_blob_graph_plan_shape`` and
``infr_blob_graph_build_shape``. A bound plan reflects the overridden slot
dimensions in layout, state and workspace floors; the bound build using the same
index produces the same table geometry. The committed ``shape_min`` fixture
illustrates the contract: allowed shapes ``[4]`` and ``[2048]`` require workspace
floors of 48 and 24,576 B, so a 16 KiB profile refuses the larger shape while the
default, M4 and SoC profiles accept it. A shape index outside the table is
refused with ``INFR_ERR_INVALID_ARGUMENT`` before any table is written. Fixed-shape
images keep the old plan and build path byte-for-byte.

.. _arch-profile-capacity:

Profiles and capacity boundaries
--------------------------------

Build-time capacity is selected by explicit layered profiles rather than fixed
architecture macros:

- ``metadata.json`` is the single source for ``default_build_profile`` and
  ``build_profiles``. A profile has a schema version, an optional parent,
  non-wire ``defines`` (graph slot/node limits, extra kernel rows, feature
  switches) and generic build fields; mappings merge recursively, flags append,
  later scalars/lists replace earlier ones and an explicit null clears an
  optional value. Cycles, unknown keys, wrong types, non-positive capacities and
  unknown board/toolchain references are rejected.
- The resolved profile carries a content-addressed hash. The same effective data
  drives the compiler header, the runtime profile table and the kernel registry
  capacity generated from the kernel matrix; there is no second hand-maintained
  copy. The default profile keeps the historical 256-slot/256-node layout.
- ``include/infinfer/runtime/profile.h`` exposes ``infr_runtime_profile`` and
  ``infr_runtime_limits`` (profile id, hash, graph limits, registry capacity,
  rank and feature snapshot, budgets). ``infr_graph_init_profile`` verifies the
  caller's header profile id/hash against the library before initializing. The
  feature snapshot covers build profile features such as tier, backends, ISA and
  vector length; format capabilities such as ``shape_table@1`` are checked through
  container requirements. For a shape-table image, compare the bound
  ``infr_blob_graph_plan_shape`` result and memory floors with the profile limits
  before allocating.
- ``infr_plan_preflight`` and ``infr_blob_graph_plan_preflight`` compare a
  graph's required slot/node counts with the compiled profile before allocation;
  a shortfall returns ``INFR_ERR_BUFFER_TOO_SMALL`` with required and available
  counts.
- Profiles change only non-wire capacities and budgets. ``INFR_TENSOR_MAX_RANK``,
  record versions and format/container layout constants remain versioned ABI or
  wire facts; changing them requires a new version, not a profile override.

A graph is data
---------------

A **slot** is a tensor description plus a leg assignment. It describes rank, extents,
element type, quantization and whether the buffer is persistent. It does not own the
bytes; the graph points the slot at a buffer in one of the caller's memory regions.

A **node** names one operator, a fused activation (if any), its input slot ids and its
output slot ids. Node parameters are records in a parameter area prepared by the plan.
Some slots are *views*: they point at another slot's buffer under a different shape, so
reading a view does not copy data.

The graph layer is also where the library draws its sharpest boundary: **kernel
signatures do not carry shapes or strides.** A kernel receives pointers and an element
count. This keeps the kernel matrix small and portable; layout and extent decisions stay
with the graph planner and the tensor descriptions.

Element types and quantization are first-class slot fields. The schema covers fp32,
fp16, bf16, int8, u8, int16 and int32, with no quantization, per-tensor, per-channel and
grouped quantization records. The v7 blob format can carry fp16 and bf16 slots and the
scalar conversion helpers are public; the v8 container adds the external-weight and
plan-hint sections while leaving slot typing unchanged. F16 has scalar kernel and
composed rows in the capability matrix; BF16 is still storage/IO only, with no
arithmetic cell declared, so the kernel matrix refuses BF16 arithmetic. A model is allowed to store int8 or narrow weights
and widen them to fp32 operands at a boundary node; that is a byte-size
decision, not a promise of a faster dot product. The runtime refuses a dtype/quantization
pair that is not declared in the kernel matrix.

Three memory legs, three execution modes
----------------------------------------

.. _fig-arch-memory:

.. figure:: ../../images/OUT_arch_03-memory-legs.svg
   :alt: Graph slots connected to workspace, activation and state legs, with EVAL, GRAD and STEP contracts
   :width: 86%

   **Answers:** which memory region backs which kind of slot, and how the three graph
   modes change buffer retention. **Does not answer:** a particular part's RAM budget, or
   where the linker places these regions.

The executor recognises three caller-provided legs:

``workspace``
   The leg for every non-parameter slot in ``INFR_GRAPH_EVAL``, plus short-lived
   scratch operators need inside one call. By default slots are allocated once at
   ``infr_graph_init`` and are not reused; ``infr_graph_init_ex`` with
   ``INFR_GRAPH_INIT_REUSE_WORKSPACE`` enables the P1 non-overlapping reuse plan
   in ``EVAL`` mode, with bounded fallback to sequential allocation. Per-call
   scratch is marked and released around the operation.
   ``infr_blob_graph_plan``'s ``workspace_bytes`` is the per-slot floor and does
   not include forward scratch; the report's ``workspace_floor`` /
   ``workspace_peak`` show the reuse gap.

``activation``
   Non-parameter slots in ``INFR_GRAPH_GRAD`` and ``INFR_GRAPH_STEP``, including the
   intermediate values the reverse pass must retain. The current bump allocator never
   reuses a previous reservation; the distinction is workspace versus retained bytes,
   not an implemented reuse policy.

``state``
   Persistent parameters and buffers that outlive one call — weights, adapted
   parameters, recurrent state, key/value cache rows. A persistent slot is never asked
   from the caller on every invocation.

The execution mode is chosen when the graph is initialised:

``INFR_GRAPH_EVAL``
   Forward only. Non-parameter slots come from the workspace leg (allocated at init;
   reused only when ``infr_graph_init_ex`` enables the P1 plan) and ``backward``
   is refused.

``INFR_GRAPH_GRAD``
   Forward plus reverse. Non-parameter slots live in the retain leg and each gradient
   slot has its own buffer.

``INFR_GRAPH_STEP``
   Same memory model as ``GRAD``, with the intent that the caller will also call the
   update step on trainable slots. A mode is a memory decision first; enabling a
   gradient does not silently turn an inference graph into a training loop.

The graph does not allocate these regions. The caller decides whether they live in
static RAM, a linker section, a shared-memory carve-out or a host vector. This is what
makes the same runtime usable in a 10 ms motor loop and in an offline host test.

Where to go next
----------------

- **How implementation tiers are selected, and how adaptation uses these modes:**
  :doc:`kernels-and-adaptation`.
- **How model coverage is bounded and future structures extend the graph:**
  :doc:`model-boundaries`.
- **Back to the whole-library view:** :doc:`principles`.
- **Operational import and runtime guide:** :doc:`../guides/model-to-infr-runtime`.
