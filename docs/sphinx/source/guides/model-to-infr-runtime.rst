From model to .infr to runtime
==============================

.. admonition:: Scope of this page

   **Answers:** how a supported model becomes a portable ``.infr`` artifact, what the
   artifact contains, how planning, graph construction, tensors, quantization, memory
   legs and on-device adaptation work.
   **Not here:** a build/port checklist (see :doc:`build-port-board`) or evidence
   policy (see :doc:`verify-measure-claim`).

This guide is the operational companion to :doc:`../architecture/graph-and-memory`. It covers
the path from a trained model to a graph that runs on a target, and the object model
you need to reason about when something does not behave as expected.

1. What can enter the portable path
------------------------------------

The importer accepts a declared subset of a model's operators. That subset is a
contract, not a suggestion: an unsupported operator or dtype/quantization combination
is refused with a clear status rather than approximated by something that happens to
compile.

Before exporting, inspect four things in the source model:

1. **Operator set** — compare the model's nodes against the capability matrix.
2. **Static shapes** — the portable graph normally describes fixed tensor extents.
   A finite set of allowed runtime shapes can be declared through a bounded shape
   table (class E, up to 16 shapes) and selected at plan time; unbounded dynamic
   batch/token dimensions must be specialised or looped outside the graph.
3. **Weight layout** — convolution filter layout, transposes and reshapes must be
   represented by the graph, not hidden in a custom post-processing step.
4. **Quantization metadata** — scales, zero points and per-channel/grouped rules must
   be attached to the right slot; an int8 weight stored without its scale is not a
   portable model.

A useful rule: if two exporters disagree about a transpose, fix the artifact definition
once and test both readers on the same bytes. Do not patch one target's post-processing
to hide a layout mismatch.

2. The `.infr` container and graph image
-----------------------------------------

A ``.infr`` file is a container with typed sections. The graph section carries a graph
image whose header names the format version, node count and slot count. The public
decoders are:

.. code-block:: c

   infr_container container;
   infr_container_open(&container, bytes, byte_len, &why);

   infr_blob_graph blob;
   infr_blob_graph_open(bytes, byte_len, &blob);
   infr_blob_graph_plan(&blob, &plan);

The graph image is a fixed header followed by a node array and a slot array:

- **Node record:** operator name/code, fused activation if any, operand slot ids.
- **Slot record:** tensor shape, element count, dtype, payload length, optional
  quantization record and leg/persistence flags.
- **Payload:** a slot with a non-zero payload is a constant; a slot with zero payload is
  written at run time. Per-channel quantization carries a scale table after the payload.

The container and graph reader accept the declared format versions and refuse unknown
records with ``INFR_ERR_UNSUPPORTED``. Old images keep decoding to the same graph when a
new version only changes the record shape it introduces.

A graph image may also carry a bounded shape-table META record (kind 8, feature
``shape_table@1``, schema 1). The record holds at most 16 allowed shapes; each entry
lists overrides for runtime slots only, with a slot index, rank 1..4 and four
dimensions. The container queries ``infr_container_shape_table_count``,
``infr_container_shape_slot_count`` and ``infr_container_shape_slot_at`` inspect the
table without allocating. Constant slots keep the shape of their payload bytes. See
:doc:`../architecture/graph-and-memory` for the full payload and validation contract.

Python conversion entry points
------------------------------

A host build with ``enable_python_bindings`` enabled installs the
``infinfer_python`` extension and its companion ``infinfer_import`` package
under the package ``lib/`` directory. Add that directory to ``PYTHONPATH`` and
call the conversion functions from Python (``onnx`` and ``flatbuffers`` are
optional, lazy dependencies; importing the module never requires them):

.. code-block:: python

   import infinfer_python as infr

   problems = infr.onnx_check("model.onnx")
   if problems:
       for name, reason in problems:
           print(name, reason)
   else:
       infr.onnx_to_infr("model.onnx", "model.infr")

``onnx_to_infr`` and ``tflite_to_infr`` write a complete ``.infr`` container
(``onnx_check`` and ``tflite_check`` only inspect); ``infr_to_onnx`` exports a
supported image back to ONNX. The same functions are exposed by a thin CLI that
ships with the companion package::

   python3 -m infinfer_import onnx-check model.onnx
   python3 -m infinfer_import onnx-to-infr model.onnx model.infr
   python3 -m infinfer_import tflite-check model.tflite
   python3 -m infinfer_import tflite-to-infr model.tflite model.infr
   python3 -m infinfer_import infr-to-onnx model.infr model.onnx

The scripts under ``.github/project/qa/prep/`` are repository-internal QA and
fixture tools: they are not installed with the package. Use the Python API or
the ``infinfer_import`` CLI for consumer conversions; conversion runs on the
host, not on the target board. Cross-compiled packages do not build the Python
bindings.

3. Plan, build and initialise a graph
-------------------------------------

The call order that works is deliberate:

.. code-block:: c

   infr_blob_graph_open(model, model_len, &blob);
   infr_blob_graph_plan(&blob, &plan);

   infr_blob_graph_build(&blob, slots, plan.slot_count,
                         nodes, plan.node_count,
                         edges, plan.edge_count,
                         params, plan.param_bytes);

   infr_graph_init(&graph, INFR_GRAPH_EVAL,
                   slots, plan.slot_count, nodes, plan.node_count,
                   &workspace, nullptr, &state);
   infr_blob_graph_constants(&blob, &graph);
   infr_state_seal(&state);
   infr_graph_forward(&graph);

What each step owns:

- `infr_blob_graph_plan` translates the image into a **runtime plan**. The plan can
  have more slots and nodes than the raw image: a fused activation becomes an explicit
  kernel chain, and a legacy alias (for example a mean-pool alias) becomes a canonical
  node. `param_bytes`, `state_bytes` and `workspace_bytes` are floors for the caller's
  buffers. `infr_blob_graph_plan_preflight` reports the same needs against the
  compiled profile's slot/node capacities, including exact deficits when the
  compiled profile is too small; `infr_runtime_limits` reports those capacities and
  the profile id/hash.
- `infr_blob_graph_build` fills caller-provided arrays; every node parameter and
  per-channel scale table points into the `params` arena, so that buffer must outlive
  the graph.
- `infr_graph_init` validates the graph, the slot/node invariants and the selected
  execution mode. It does not allocate the caller's memory.
- `infr_blob_graph_constants` copies constant payloads (including synthetic constants
  created by lowering) into slots the graph owns. It must run **before**
  `infr_state_seal`; sealing freezes the persistent leg.

If the image carries a shape table, the unbound plan and build calls above return
``INFR_ERR_INVALID_ARGUMENT``. Name one allowed shape instead:

.. code-block:: c

   uint32_t shape_count = 0;
   infr_blob_graph_shape_count(&blob, &shape_count);

   infr_blob_graph_plan_shape(&blob, shape_index, &plan);
   infr_blob_graph_build_shape(&blob, shape_index, slots, plan.slot_count,
                               nodes, plan.node_count,
                               edges, plan.edge_count,
                               params, plan.param_bytes);

The plan reflects the overridden slot dimensions, including layout, state and
workspace floors. Build with the same ``shape_index`` to obtain the same geometry.
Compare the bound plan with ``infr_runtime_limits`` before allocation; a shape index
outside the table is refused before any table is written. ``infr_blob_graph_constants``
remains usable because overrides never rename payload slots.

Inspect the planned counts before running on a board. For example, a small blob may
translate from 6 blob nodes/12 slots to 8 graph nodes/14 slots because of lowering; a
memory budget built from the raw image count alone will be wrong.

4. Slots, nodes, tensors and views
----------------------------------

A **slot** is a tensor description plus a leg assignment: rank, extents, element type,
quantization and whether it is persistent. It does not own bytes; the graph points it
at a buffer in the workspace, activation or state region.

A **node** names one operator, an optional fused activation, and input/output slot
ids. Node operands are ids in the `edges` array; the graph does not copy them. Typed
operator parameters live in the parameter arena.

**Kernel signatures do not carry shapes or strides.** A kernel receives pointers and an
element count. Shapes and layouts belong to the tensor description and the graph
planner. That boundary is why a kernel can be reused across boards and why a bad shape
is rejected at graph initialisation instead of producing a plausible wrong number.

Some slots are **views**: they point at another slot's buffer under a different shape,
so reading the view does not copy. When you need to reason about a model's memory,
draw the slot table as nodes and arrows; a view is an arrow, not a new buffer.

5. Element types and quantization
---------------------------------

The graph schema covers fp32, fp16, bf16, int8, u8, int16 and int32. A slot carries one
dtype and one quantization record:

- ``INFR_QUANT_NONE`` — no quantization record;
- ``INFR_QUANT_PER_TENSOR`` — one scale and zero point for the whole slot;
- ``INFR_QUANT_PER_CHANNEL`` — one scale per outermost-axis entry; the table is
  owned by the parameter arena;
- ``INFR_QUANT_PER_GROUP`` — grouped scales over a packed payload (typically for 4-bit
  weights).

The v7 blob format can carry fp16 and bf16 slots and the scalar conversion helpers are
public. F16 has declared scalar kernel and composed rows in the capability matrix; BF16
is accepted as a storage/IO dtype only, and the kernel matrix still refuses BF16
arithmetic. Storage width is not arithmetic width.

The kernel matrix declares which dtype × quantization combinations a kernel supports.
If a cell is not declared, the runtime refuses it. This is important during import:
a model that works in a reference framework may contain an operator/quantization pair
the portable matrix does not declare; convert that layer or choose another model.

**Storage width is not arithmetic width.** A common portable pattern stores weights as
per-row int8 constants and widens them into an fp32 operand at a boundary node. That
saves bytes at rest; it does not make the dot product int8. Do not describe such a
model as "int8 arithmetic" or infer a speedup from the storage format. Keep the
transformation visible in the graph and in the page that reports its result.

A worked size ledger is a useful reminder: an "int8 estimate" is not an emitted
artifact, and an int8 reference baseline on another runtime is not a size claim for
the portable artifact. Report only bytes you actually emitted.

6. Execution modes and the three memory legs
--------------------------------------------

The executor has three caller-owned legs and three modes.

.. list-table:: Legs and their owners
   :header-rows: 1
   :widths: 20 38 42

   * - Leg
     - What it stores
     - Lifecycle
   * - workspace
     - Scratch used inside one operator call
     - Marked and released around the call
   * - activation
     - Non-parameter intermediate tensors
     - Reused in ``EVAL``; retained in ``GRAD``/``STEP``
   * - state
     - Persistent parameters, adapted values, recurrent/KV state
     - Survives calls; sealed before execution

.. list-table:: Graph modes
   :header-rows: 1
   :widths: 20 40 40

   * - Mode
     - Forward/backward behaviour
     - Memory consequence
   * - ``INFR_GRAPH_EVAL``
     - Forward only; ``backward`` is refused
     - Workspace leg for non-parameter slots (allocated at init; not reused), no gradient buffers
   * - ``INFR_GRAPH_GRAD``
     - Forward plus reverse
     - Retained activation values; per-slot gradient buffers
   * - ``INFR_GRAPH_STEP``
     - Same memory model as ``GRAD``; intended for a parameter update step
     - Trainable slots update through the state leg

The mode is chosen when the graph is initialised. It is a memory decision first; a
gradient is not enabled merely because a caller might want one. On a small part, the
difference between the workspace leg and the activation leg is often the difference
between fitting and not fitting; the current executor allocates per-slot buffers
without reuse on either leg.

`infr_workspace`, `infr_activation_region` and `infr_state_region` are region
allocators over caller buffers. The runtime does not allocate them for you. A good
port prints the plan floors, adds the graph tables and parameter arena, then checks the
linker map; do not derive a board budget from a host `sizeof`.

7. On-device adaptation loop
----------------------------

Adaptation uses the same graph, slots and kernels as inference. The caller supplies the
policy and the target signal; the runtime supplies the bounded primitives:

.. code-block:: c

   infr_graph_set_trainable(&graph, trainable_slot_ids, trainable_count);

   // for each accepted sample or window:
   infr_graph_forward(&graph);       // retain activations when in GRAD/STEP
   // write the loss gradient seed into the objective's output slot
   infr_graph_backward(&graph);      // populate gradient slots
   infr_graph_step(&graph, learning_rate);

A practical adaptation checklist:

- **Mark only the slots you want to update.** A parameter that is not marked
  trainable must not drift.
- **Keep the update bounded.** Clamp proposed values or check finiteness in the
  application before applying them; the runtime does not know your plant's safe box.
- **Respect the mode contract.** A graph in ``EVAL`` cannot run ``backward``. Do not
  hide a training loop inside a driver that pretends to be inference.
- **Separate teacher or target from the library.** A teacher oracle, if you have one,
  is application code. Do not claim the device learns its own sensor bias without a
  reference or a known excitation.
- **Validate the adapted state.** Run a held-out or reference check after an
  adaptation window; a falling loss on the training sample is not a stability proof.
- **Return to ``EVAL``** for normal operation; a retained activation region costs
  memory and is not needed once the update window closes.

For a worked control example that follows this loop, see
:doc:`../showcase/adaptive-pid`. For a self-supervised fine-tuning example driven
by measured command and speed data, see :doc:`../showcase/motor-aging`.

8. Debugging a model that does not run
--------------------------------------

Work from the outside inward:

1. **Container open** fails → check length, section table and format version.
2. **Blob graph open** fails → check graph header, slot/node counts and operand
   vocabulary; an unknown opcode is refused, not skipped.
3. **Plan** fails → the image is valid as a record but not translatable (an alias or
   lowering the runtime cannot express), or it carries a shape table and an unbound
   entry point was called. Use the shape-bound plan/build path.
4. **Build** fails → check capacities, parameter alignment and `param_bytes`.
5. **Graph init** fails → check missing legs, a slot read before written, a node input/
   output element-count mismatch, or an execution mode that needs an activation leg.
6. **Forward** fails → check that the kernel cell is registered for the chosen tier;
   if the requested tier lacks a cell, recall that dispatch falls back to scalar.
7. **Numerical mismatch** → compare against the scalar row on the same artifact and
   input first; then compare against the independent reference on the same tensor
   layout. Do not change the model until the runtime is proven on a known small case.

Keep one tiny known-good artifact in the firmware test loop. It should be small enough
to run in seconds and should exercise a convolution, a matmul/fully-connected node, a
pooling or resize path, a normalization/attention path if your product uses one, and a
quantized weight boundary. A bring-up that only runs a single-operator fixture has not
tested graph assembly.

9. What stays outside the runtime
----------------------------------

The runtime does not perform training, dataset management, camera/ADC preprocessing,
display drawing, model calibration or backend vendor scheduling. Those are
application or tooling responsibilities, and host-side orchestration such as
tokenizer, sampler and loop state remains outside the public ABI. Keeping them
outside is what makes the graph portable and the evidence small enough to inspect.
If a model needs a custom preprocessing step, document it next to the artifact; if
it needs an unsupported operator, treat that as a real porting task rather than an
implicit extension. See :doc:`../architecture/model-boundaries` for the bounded
structure classes and the limits of extension capsules.

Next steps
----------

- See the whole abstraction chain in :doc:`../architecture/principles`.
- Build and accept on a board with :doc:`build-port-board`.
- Check determinism and measure costs with :doc:`verify-measure-claim`.
- Add a bounded structure extension: :doc:`../development/add-a-structure-extension`.
