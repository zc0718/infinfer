C API surface
=============

.. admonition:: Scope of this page

   **Answers:** which public headers exist, what each group owns, and where the symbol-level
   reference lives.
   **Not here:** every declaration or refusal code (the Doxygen reference built from the same
   headers) or task recipes (see :doc:`../getting-started/first-run` and
   :doc:`../guides/build-port-board`).

Header groups
-------------

The public headers live under ``include/infinfer/`` and are C99/C11-clean with ``extern "C"``
guards:

- ``infinfer.h`` -- umbrella header that includes the public surface.
- ``kernel/kernel.h`` -- status codes, dtype and quantisation enums, generated dtype/quant
  facts, generated operator/attribute descriptor queries and extension descriptor queries,
  kernel descriptor and registry calls.
- ``runtime/graph.h`` -- shapes, graph slots, nodes, typed operator parameter records,
  the ``infr_graph_*`` entry points and L2 convolution entry points; the optional
  ``infr_conv2d_f32_trace`` / ``infr_conv2d_i8_trace`` calls fill a caller-owned
  ``infr_conv2d_trace`` with the selected path and any opportunistic-path fallback bits
  while the legacy entry points keep their signatures.
- ``runtime/graph_exec.h`` -- graph execution modes, initialisation (including opt-in EVAL
  workspace reuse via ``infr_graph_init_ex``), forward/backward/step, slot accessors,
  registered operator handlers and generic typed attribute records
  (``infr_op_attrs_validate``).
- ``runtime/workspace.h``, ``runtime/state.h``, ``runtime/activation.h`` -- the three caller-owned
  memory legs.
- ``runtime/tensor.h``, ``runtime/kv_cache.h``, ``runtime/backend.h`` -- tensor helpers, KV cache,
  and backend/tier descriptors, capability queries and vendor seams.
- ``runtime/profile.h`` -- effective build-profile identity, compiled capacity limits,
  profile budgets and feature snapshot (``infr_runtime_profile``,
  ``infr_runtime_limits``) and profile-checked graph initialisation
  (``infr_graph_init_profile``).
- ``format/container.h`` -- ``.infr`` container reading, self-description records,
  extension descriptor decoding, optional external-weight table declarations
  (``infr_container_external_*``) and advisory plan hints
  (``infr_container_plan_hint``; see :doc:`../architecture/adr-e3-v8-external-weights`).
- ``format/blob_graph.h`` -- graph image decoding, planning, needs-vs-caps preflight
  (``infr_blob_graph_plan_preflight``), the deterministic Plan report
  (``infr_blob_graph_plan_report``, including opt-in P1 reuse, P2 reachability DCE,
  bounded constant folding, P3 fusion and P4 vendor/fallback decisions -- P1/P2 change
  emitted tables or runtime reuse, while P3/P4 are report-only and P3 records
  ``KEEP_LOWERED`` -- plus row-major conv2d ``prepack_bytes`` accounting; see
  :doc:`../architecture/adr-e1-plan-stage`), the matching P0/P2 table emitter
  (``infr_blob_graph_build_plan``), the plan-aware constants fill
  (``infr_blob_graph_constants_plan``), v8 external-weight slot binding
  (``infr_blob_graph_bind_external``, which sets ``infr_graph_slot.external_data`` to
  caller-owned zero-copy bytes for inline or payload-less constant slots, reports
  ``infr_blob_plan.external_count`` and ``external_bytes``, and refuses an unbound
  declaration rather than copying inline weights; see
  :doc:`../architecture/adr-e3-v8-external-weights`) and translation into graph tables.

Operator vocabulary
-------------------

The stable wire op codes, activation codes, dtype facts and operator descriptors live in
``src/spec/vocab.yml``.  ``.github/project/vocab_gen.py`` validates that manifest against
``src/kernel/matrix.yml`` and generates the C++ reader table, the Python writer tables and
``OP_DESCRIPTORS``; the product blob reader consumes the generated lowering/handler fields,
so an op added to the manifest but declined or missing a reader fails by name instead of
reaching a hand-written branch.  The op descriptor schema is versioned by
``op_schema_version``; matrix typing, ONNX/TFLite mappings, gradient status and test/claim
keys are linked from the matrix row named by each descriptor's ``matrix`` field.
``infr_op_get_info`` / ``infr_op_get_info_by_name`` expose those facts through the public C
ABI, while ``infr_attr_get_info`` / ``infr_attr_count`` expose the ``attr_schema`` types and
defaults; both tables are generated into ``src/kernel/op_generated.inc`` rather than
maintained by hand.

Symbol reference
----------------

Each declaration carries its contract and refusal codes in its Doxygen comment. This page only
names the groups; it does not duplicate signatures.
