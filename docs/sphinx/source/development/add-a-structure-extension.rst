Adding a structure extension
============================

.. admonition:: Scope of this page

   **Answers:** how a new model structure is classified, which carrier it should use,
   which declarations and fixtures make it supported, and which compatibility and
   evidence limits apply.
   **Not here:** the kernel-cell workflow (see :doc:`add-a-kernel`), the public API
   reference (see :doc:`../reference/c-api`), or the verification commands (see
   :doc:`reproducing-the-checks`).

The flat, topologically ordered graph is the stable execution core. New model
structures are not squeezed into existing ``params[4]`` slots or added as silent
fields to an existing graph record. A structure is classified first, then expressed
through a bounded carrier, declared in the repository manifests and exercised by
focused fixtures and tests.

The existing initial support is deliberately small. It establishes the vocabulary,
the carriers and the fail-closed behaviour for seven structure classes (A-G); it is
not a claim of model accuracy, throughput, latency or silicon performance.

1. Classify the structure
-------------------------

Every extension is described by one or more labels from the A-G vocabulary in
``src/spec/vocab.yml`` (``structure_classes_version: 1``). A is the static-dense
baseline whenever a graph-internal class B-E is present; F and G are boundary
classes.

.. list-table::
   :header-rows: 1
   :widths: 8 24 68

   * - Label
     - Class
     - What it covers
   * - A
     - ``static_dense``
     - Fixed shapes, fixed topology, one execution per node; the baseline flat DAG.
   * - B
     - ``stateful_scan``
     - A bounded state recurrence or an explicitly declared persistent cache state.
   * - C
     - ``sparse_conditional``
     - A bounded data-dependent choice among a small, fixed branch set.
   * - D
     - ``irregular_dataop``
     - Input-dependent indexing, gathering or sampling with explicit bounds.
   * - E
     - ``bounded_shape``
     - One artifact with a finite, declared set of allowed runtime shapes selected at
       plan time.
   * - F
     - ``host_orchestration``
     - Host-side tokenizer, sampler, scheduling, loop state or pre/post-processing;
       outside the graph ABI.
   * - G
     - ``deploy_envelope``
     - External weights, build-profile capacity, backend conditions and dtype/quant
       storage rules that bound deployment.

Ask what changes relative to the baseline: state or recurrence (B), a bounded branch
selection (C), a data-dependent coordinate (D), a finite shape choice (E), host-only
control around the graph (F), or deployment envelope conditions (G). If the answer
is "none of these", the feature belongs to an ordinary kernel or composed row from
:doc:`add-a-kernel`.

2. Choose a carrier
-------------------

A class is not a new general-purpose graph format. It is carried by one of four
interfaces:

E1 controlled extension operator or capsule
   A trusted, compiled-in handler with an explicit operator declaration, parameter
   record, scalar reference and focused tests. No arbitrary code is loaded or
   interpreted at run time. B, C and D use this carrier.
E2 versioned extension region or plan subgraph
   Reserved only as a boundary: a required but unknown extension fails closed before
   planning or execution. A general region or subgraph with new planning semantics is
   not implemented.
E3 host orchestration contract
   Host-only examples and contracts for tokenizer, sampler, scheduling, loop state
   and pre/post-processing. This stays outside the public ABI and adds no graph
   operator or library symbol.
E4 profile and capability envelope
   The deployment conditions for an extension: required capabilities, build-profile
   capacities and budgets, external-weight storage and dtype/quant cells.

The six initial structural extensions show the choices in practice:

.. list-table::
   :header-rows: 1
   :widths: 18 14 16 52

   * - Extension
     - Classes
     - Carrier
     - Initial structural fixture
   * - ``deploy_min``
     - A, G
     - envelope
     - 65 slots / 65 nodes, one external-weight record; accepted by the default and
       SoC profiles, refused by the two MCU profiles.
   * - ``scan_min``
     - A, B
     - capsule
     - Bounded recurrence with input, per-lane factors, initial state and output
       rows; EVAL-only.
   * - ``route_min``
     - A, C
     - capsule
     - Top-1 selection over two same-shaped branches; ties go to the lower index.
   * - ``sample_min``
     - A, D
     - capsule
     - Rank-2 data and rank-2 int32 coordinates; out-of-range coordinates write a
       fixed zero.
   * - ``shape_min``
     - A, E
     - capsule
     - One image with allowed shapes ``[4]`` and ``[2048]``; the small MCU profile
       refuses the larger workspace.
   * - ``host_loop_min``
     - F
     - host
     - Host-only tokenizer, greedy sampler and three-step decode loop over a fixed
       static graph; no public ABI change.

3. Declare the vocabulary and format
------------------------------------

Use the existing single-source manifests; do not add a second operator list or a
hand-written switch beside the generated tables.

``src/spec/vocab.yml``
   Add the operator name and code, the operator descriptor (roles, arity, outputs,
   lowering, handler, matrix link), and every graph mode the handler supports.
   ``stateful_scan`` (code 37), ``sparse_conditional`` (code 38) and ``gather``
   (code 39) are declared here; their handlers support EVAL only. The A-G table
   itself lives here under ``structure_classes_version``.
``src/spec/format.yml``
   Change only when the wire format changes. The bounded shape-table record is META
   kind 8 with feature ``shape_table@1`` and schema version 1; its payload is a
   16-byte header followed by at most 16 entries, each with a u32 override count
   and 24-byte overrides. Overrides name runtime slots only; a constant slot keeps
   the shape of its payload bytes.
``src/kernel/matrix.yml``
   Add or extend the matrix row, including the dtype/quant cells and an explicit
   gradient status. A structure operator that has no derivative states that
   explicitly rather than leaving the status open.
``metadata.json``
   Add or adjust a build-profile capacity or budget only when the deployment
   envelope requires it. Wire constants and record versions are not profile knobs.

Regenerate the derived tables after changing a manifest. Generated C/C++ tables,
Python reader tables and documentation pages are consumed by the product and must
not be edited by hand.

4. Implement the bounded execution path
---------------------------------------

A capsule handler is a trusted built-in part of the graph runtime, not a plugin
loader. Keep the kernel boundary invariant: a kernel body still receives pointers
and element counts, never shapes or strides. Shapes and layouts belong to the slot
descriptions and planner.

Implement the operation in the graph runtime under ``src/runtime/`` and, where a new
node is translated from a container image, add the translation branch in
``src/format/blob_graph.cpp``. A new public parameter record belongs in
``include/infinfer/runtime/graph.h`` as an additive, versioned structure; it must not
add fields to a frozen quantization or graph record.

The implementation must obey these rules:

- No hidden heap allocation and no allocation hidden behind a library call; scratch
  comes from the caller-owned workspace and is charged against the plan.
- No hidden persistent state. Inputs and outputs whose values cross steps or a
  recurrence are explicit slots. For the bounded scan, ``s0`` is an input and every
  step's state is written to the output rows.
- Every index, step count and extent is bounded before it is used. A bound is a
  refusal limit, not a value to clamp or wrap silently.
- A missing or unknown required capability fails closed at container open or graph
  initialisation with a named status. It never falls back to treating the extension
  as a plain static graph.
- Optional features may be retained or skipped according to their flags; required
  ones are never silently dropped.

For a public shape-table record, expose read-only query functions and a bound
plan/build path. A container query validates the payload without allocating; a
shape-bound plan uses the overridden runtime slot dimensions for layout, workspace
floors and state floors. The selected shape is a fixed layout choice: the same bound
plan and build always produce the same geometry, with no per-call allocation or
cache.

5. Bind execution, profiles and tests
-------------------------------------

For each class, provide the smallest fixture that exercises the real path and a
reference result that is independent of the implementation:

- Keep the fixture under ``test_package/resources/format/`` and its emitter under
  ``.github/project/qa/prep/``; emitters are development tools, not shipped package
  API.
- Add a unit test under ``test_package/test/unit/`` that covers the reference result,
  every declared refusal and every boundary value. A test that only exercises a
  hand-written interpreter is not enough: the fixture must go through the product
  decoder and executor.
- State accepted and refused build profiles explicitly. A capacity or budget
  shortfall is a named refusal, not a crash and not a silent reduction in workload.
- Update the extension record in ``.github/project/structure-extensions.json``:
  classes, carrier, required capabilities, shape and state contract, budget, dtype
  and quant cells, handlers, scalar reference, gradient contract, evidence pointers
  and profile matrix. The record is checked against the real fixture and test
  paths, and the committed artifact corpus digest must stay consistent with any
  intentional fixture change.
- Keep old v2-v8 fixtures byte-identical. A new extension adds declarations and
  tests; it does not rewrite the layout or meaning of an existing artifact.

The current structural fixtures cover the whole A-G vocabulary:

- ``test_package/resources/format/structure_deploy_min.infr`` and
  ``test_package/test/unit/structure_deploy_min.cpp`` for A+G.
- ``test_package/resources/format/scan_min.infr`` and
  ``test_package/test/unit/structure_scan_route.cpp`` for A+B.
- ``test_package/resources/format/route_min.infr`` and
  ``test_package/test/unit/structure_scan_route.cpp`` for A+C.
- ``test_package/resources/format/sample_min.infr`` and
  ``test_package/test/unit/structure_sample_shape.cpp`` for A+D.
- ``test_package/resources/format/shape_min.infr`` and
  ``test_package/test/unit/structure_sample_shape.cpp`` for A+E.
- ``test_package/resources/kat/host_loop_min.golden`` and
  ``test_package/test/unit/host_loop_min.cpp`` for F.

6. Walk through the bounded shape-table path
--------------------------------------------

``shape_min.infr`` is a small add graph with an ``INFRMETA`` requirement for
``shape_table@1`` and a shape-table record holding two allowed shapes:

1. Open the container and verify the META record and its feature requirement.
   The container query functions report the table entry count, per-entry override
   count and each override without allocating.
2. Open the graph image. The reader validates the table against the image's slot
   table: overrides must name runtime slots, slot indices must be strictly ascending,
   rank is 1..4, unused dimensions are zero and element counts must not overflow.
3. Ask ``infr_blob_graph_shape_count`` for the allowed shape count, then call
   ``infr_blob_graph_plan_shape`` with the chosen index. The returned plan reflects
   the overridden slot dimensions and workspace floor.
4. Allocate caller-owned slot, node, edge, parameter, state and workspace buffers
   from that plan and call ``infr_blob_graph_build_shape`` with the same index.
5. Initialise and run the graph as usual.

For the two committed shapes the workspace floors differ: ``[4]`` needs 48 bytes and
``[2048]`` needs 24,576 bytes. The small 16 KiB MCU profile therefore refuses the
larger shape by capacity while the default, M4 and SoC profiles accept it.

An image carrying a shape table is refused with ``INFR_ERR_INVALID_ARGUMENT`` by the
unbound plan, preflight, report, build, build-plan and to-runtime entry points. The
caller must name one allowed shape through the bound path. ``infr_blob_graph_constants``
remains usable because overrides never rename payload slots. Fixed-shape images keep
the old path unchanged. A shape index outside the table, a malformed table or an
override on a constant slot is a named refusal; unknown schema or record versions are
unsupported.

7. Refusals and compatibility
-----------------------------

Keep refusal categories precise because callers branch on them:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Situation
     - Status
   * - Missing required capability, unknown operator/dtype/feature/backend/extension
     - ``INFR_ERR_UNSUPPORTED``
   * - Feature version too high, unknown shape-table schema or record version
     - ``INFR_ERR_UNSUPPORTED``
   * - Unbound plan/build entry point on an image with a shape table
     - ``INFR_ERR_INVALID_ARGUMENT``
   * - Shape index outside the table, malformed table, constant-slot override
     - ``INFR_ERR_INVALID_ARGUMENT``
   * - Profile slot/node or workspace capacity below the bound plan
     - ``INFR_ERR_BUFFER_TOO_SMALL``
   * - Unsupported execution mode or a structure operator declaring no gradient
     - ``INFR_ERR_UNSUPPORTED`` for that mode
   * - Malformed parameters, rank, shape, lane or runtime slot mutation
     - ``INFR_ERR_INVALID_ARGUMENT``

The boundary is deliberately narrower than a general graph VM:

- Arbitrary/unbounded dynamic shapes, general IF/WHILE control flow, dynamic
  allocation and arbitrary extension code remain outside the runtime.
- A bounded shape table is a finite, plan-time selection; it is not a dynamic shape
  engine.
- The F layer is host orchestration only. Tokenizer, chat template, sampler and
  loop-state names stay out of the public headers, source vocabulary and format
  records.
- Old v2-v8 artifacts, old flat-graph layouts, old ABI calls and existing fixtures
  remain readable and unchanged. New required capabilities fail closed when absent;
  optional capabilities follow their flags.
- Full Mamba, MoE, SAM, diffusion, VLM, point-cloud and other future model families
  are not implemented by this vocabulary. They require a real model, a classification
  audit and a separately scoped design before they are added.

8. Verify and record
--------------------

Before proposing a structure extension, run:

- the package test suite (``conan create`` as described in
  :doc:`reproducing-the-checks`) so the new unit tests and existing graph tests run;
- the project check suite, which verifies the extension manifest against its fixture,
  test, profile matrix, gradient declaration, compatibility digest and public-surface
  isolation;
- the documentation build and strict Sphinx check, including the link and page
  contracts;
- a temporary change that makes one manifest or fixture field invalid, followed by
  the check showing it fails and restoration of the original bytes. This proves the
  check is live rather than prose.

Record the result in the extension manifest and, when a new measurement is needed,
in a committed measurement note under ``.github/project/qa/measure/``. Structural
coverage is not a model accuracy, latency, throughput or silicon claim. State the
scope of every result in the same terms used by :doc:`../guides/verify-measure-claim`.

Checklist
---------

- [ ] A-G class and carrier chosen; multi-label baseline rule satisfied.
- [ ] Vocabulary, format (if changed) and matrix declarations updated through the
      generators.
- [ ] Trusted handler or plan path implemented with no heap, no hidden state and
      explicit bounds.
- [ ] Public ABI changes are additive and versioned; no shape or stride in kernel
      signatures.
- [ ] Fixture, emitter, reference result, unit test, refusal tests and profile matrix
      present.
- [ ] Extension manifest, compatibility digest and measurement note are consistent.
- [ ] Old fixtures and old ABI remain unchanged.
- [ ] Documentation uses product language and states what the result does not claim.
