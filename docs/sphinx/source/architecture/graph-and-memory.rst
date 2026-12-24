Graph, tensors and memory
=========================

.. admonition:: Scope of this page

   **Answers:** how a model artifact becomes a runnable graph, what slots, nodes,
   tensors and quantization are, and how the three caller-owned memory legs and three
   execution modes work.
   **Not here:** the whole-library principles (see :doc:`principles`), kernel tiers and the
   adaptation loop (see :doc:`kernels-and-adaptation`), or build/import recipes (see
   :doc:`../guides/model-to-infr-runtime`).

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
  of partway through a control loop.
- **The graph is inspectable.** Slots and nodes are tables. A debugger or an inspection
  tool can read them without executing an operator.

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
scalar conversion helpers are public. F16 has scalar kernel and composed rows in the
capability matrix; BF16 is still storage/IO only, with no arithmetic cell declared, so the
kernel matrix refuses BF16 arithmetic. A model is allowed to store int8 or narrow weights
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
   scratch operators need inside one call. Slots are allocated once at ``infr_graph_init``
   and the current executor never reuses them; per-call scratch is marked and released
   around the operation. ``infr_blob_graph_plan``'s ``workspace_bytes`` is that
   per-slot floor and does not include forward scratch.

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
   not reused) and ``backward`` is refused.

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
- **Back to the whole-library view:** :doc:`principles`.
- **Operational import and runtime guide:** :doc:`../guides/model-to-infr-runtime`.
