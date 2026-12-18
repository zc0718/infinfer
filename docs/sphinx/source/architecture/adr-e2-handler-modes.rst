Handler capability modes (ADR-E2 supplement)
============================================

.. admonition:: Scope of this page

   **Answers:** which graph modes a registered or built-in operator handler may
   support, how the single capability matrix is declared and checked, and what
   compatibility and refusal rules apply to ``infr_op_handler`` v3.
   **Not here:** the kernel function-pointer signature, per-operator reverse
   arithmetic, or a change to the graph memory legs; those remain owned by the
   graph and kernel architecture pages.

Decision
--------

``infr_op_handler`` version 3 adds a ``modes`` capability bitmask and an
optional ``backward`` callback. A handler declares the graph modes it supports
with ``INFR_OP_MODE_EVAL``, ``INFR_OP_MODE_GRAD``, and ``INFR_OP_MODE_STEP``:

- ``EVAL`` is mandatory, so an EVAL-only handler is the minimal legal
  descriptor.
- ``GRAD`` and ``STEP`` are optional. A handler does not have to implement all
  three modes to be accepted.
- ``STEP`` requires ``GRAD``, and either training bit requires a non-null
  ``backward`` callback.

The capability decision is made in ``infr_graph_init``, not in the forward
dispatch loop. A built-in handler's mode mask comes from the generated table in
``src/spec/vocab.yml``; a registered handler uses its own ``modes`` field.

Single capability matrix
------------------------

``src/spec/vocab.yml`` owns ``handler_modes`` as the single readable matrix:
every row names one executor handler and lists the graph modes it accepts.
``vocab_gen.py`` validates the rows (``eval`` is present, tokens are canonical
and unique, ``step`` implies ``grad``) and generates
``src/runtime/handler_modes_generated.inc``. The executor includes the generated
table once; there is no second hand-written capability list. The node vocabulary
gate checks that ``handler_modes`` names every ``kOps`` row exactly once, so a
handler cannot silently miss or invent a matrix row.

Runtime contract
----------------

- ``infr_graph_init`` refuses a node whose handler does not advertise the graph's
  mode with ``INFR_ERR_UNSUPPORTED``. A custom handler that shadows a built-in
  name does not inherit the built-in reverse path; its declared modes decide.
- ``infr_graph_forward`` keeps the built-in dispatch path unchanged. A custom
  handler path may check its own mode bit and uses the workspace leg for
  scratch when present, or borrows and restores the retain leg's tail in
  ``GRAD``/``STEP`` when no workspace is supplied.
- ``infr_graph_backward`` calls a custom handler's ``backward`` callback in
  reverse execution order only when custom handlers are registered. The
  callback receives the training scratch buffer and must accumulate partials
  into the gradient buffers; built-in operators keep their existing reverse
  path.
- Legacy v1 descriptors (ending at ``param_kind``) and v2 descriptors (ending
  before ``modes``) are accepted and normalized to ``EVAL`` plus
  ``INFR_OP_HANDLER_PARAM_OPAQUE``. A v3 descriptor with zero ``modes`` is
  normalized the same way.

Performance note
----------------

The capability check is a declaration-time decision. A host microbenchmark on
a 128-node ``relu`` graph measured no forward or backward regression from the
v3 prototype (differences stayed within about two to five percent of binary
layout and CPU-frequency noise), while moving the generated mode lookup into
every forward node added roughly seven to eight percent. The generated table is
therefore consulted at graph init only, and the training unit guards its
custom-handler lookup with a registered-handler count. A Cortex-M4 build of the
prototype measured about 771 bytes of additional flash and 132 bytes of static
RAM in the executor and training translation units; compacting the generated
mask table is an implementation option if a profile's flash budget requires it.

Compatibility and evidence
--------------------------

The public C11 header keeps the v3 fields additive after ``param_kind`` so a
caller compiled against v1 or v2 can still register a descriptor by its size
and version. Tests cover EVAL-only refusal in training modes, malformed mode
masks, legacy v1/v2 normalization, GRAD-only versus STEP refusal, custom
forward/backward/step execution with scratch, built-in EVAL-only refusal, and
the shadowing negative case. The generated matrix and its red/green selftests
are enforced by ``vocab_gen.py`` and the node vocabulary gate in CI.
