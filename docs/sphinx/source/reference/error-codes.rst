Error codes
===========

.. admonition:: Scope of this page

   **Answers:** what each ``infr_status`` code means, and where a function's refusal codes are
   documented.
   **Not here:** the exact numeric values (they live in ``include/infinfer/kernel/kernel.h``) or
   the list of every function that can return each code.

The status enum
---------------

``infr_status`` is the return type of the public calls. Its values, declared in
``include/infinfer/kernel/kernel.h``, are:

``INFR_OK``
   Success.

``INFR_ERR_INVALID_ARGUMENT``
   A pointer, length or parameter is invalid, or an object was used in a state that does not allow
   the call.

``INFR_ERR_UNSUPPORTED``
   The requested combination is not declared by the matrix or the format vocabulary -- for example
   an unknown operator, an unsupported dtype pair, or a feature the operator declares but this
   subset does not implement.

``INFR_ERR_BUFFER_TOO_SMALL``
   A destination buffer or memory leg cannot hold the result.

``INFR_ERR_NOT_IMPLEMENTED``
   The contract exists but no implementation is registered for it.

Structure-extension refusals
----------------------------

The bounded structure extensions keep their refusal categories explicit:

- A missing or unknown required operator, dtype, feature, backend or extension, or a
  feature/record version higher than supported, returns ``INFR_ERR_UNSUPPORTED`` with
  an ``infr_capability_gap`` naming the capability when one is available.
- An image carrying a shape table refuses the unbound plan, preflight, report,
  build, build-plan and to-runtime entry points with ``INFR_ERR_INVALID_ARGUMENT``;
  the caller must use ``infr_blob_graph_plan_shape`` and
  ``infr_blob_graph_build_shape``. A shape index outside the table, a malformed
  table or an override of a constant slot is also ``INFR_ERR_INVALID_ARGUMENT``.
  Direct container queries report malformed payloads as ``INFR_ERR_INVALID_ARGUMENT``;
  when the same metadata is checked through ``infr_blob_graph_open``, malformed
  metadata follows the existing container-check mapping to ``INFR_ERR_UNSUPPORTED``.
- An unknown shape-table schema or record version, or a shape API called on a
  fixed-shape image, returns ``INFR_ERR_UNSUPPORTED``.
- A profile slot/node shortfall or a workspace or scratch shortfall returns
  ``INFR_ERR_BUFFER_TOO_SMALL``; a refused call leaves the caller's tables and slot
  data unchanged.
- ``stateful_scan`` refuses ``steps`` above ``max_steps`` and f16 cells as
  unsupported; a zero ``max_steps``, bad rank/lane/shape parameters or a runtime
  slot mutation returns ``INFR_ERR_INVALID_ARGUMENT``. ``sparse_conditional``
  refuses ``k != 1``, f16 and runtime parameter changes as unsupported, and
  malformed gate/branch shapes or parameters as invalid arguments. ``gather``
  refuses non-int32 coordinates, bad rank/shape and post-init slot changes as
  invalid; out-of-range coordinates write a fixed zero rather than failing.
- A structure operator whose handler declares EVAL only returns
  ``INFR_ERR_UNSUPPORTED`` when a graph is initialised in a gradient or update mode.

Per-call contracts
------------------

Each public function lists the codes it can return in its Doxygen ``@return`` comment, including
the conditions behind each one. A few calls return a signed count instead of ``infr_status``; those
return a negative status code on failure and document that in the same place.

Handling a refusal
------------------

A non-``INFR_OK`` return is a refusal, not a partial result: callers must not read output buffers
written by a call that failed. ``UNSUPPORTED`` and ``NOT_IMPLEMENTED`` are distinct on purpose --
the first says the matrix or format does not declare the combination, the second says it is
declared but missing.
