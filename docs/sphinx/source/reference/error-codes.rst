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
