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
- ``kernel/kernel.h`` -- status codes, dtype and quantisation enums, kernel descriptor and
  registry calls.
- ``runtime/graph.h`` -- shapes, graph slots, nodes, typed operator parameter records and the
  ``infr_graph_*`` entry points.
- ``runtime/graph_exec.h`` -- graph execution modes, initialisation, forward/backward/step and
  slot accessors.
- ``runtime/workspace.h``, ``runtime/state.h``, ``runtime/activation.h`` -- the three caller-owned
  memory legs.
- ``runtime/tensor.h``, ``runtime/kv_cache.h``, ``runtime/backend.h`` -- tensor helpers, KV cache
  and backend capability interfaces.
- ``format/container.h`` -- ``.infr`` container reading.
- ``format/blob_graph.h`` -- graph image decoding, planning and translation into graph tables.

Symbol reference
----------------

Each declaration carries its contract and refusal codes in its Doxygen comment. This page only
names the groups; it does not duplicate signatures.
