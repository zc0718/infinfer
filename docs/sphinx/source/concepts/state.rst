State and the state leg
=======================

.. admonition:: Scope of this page

   **Answers:** which slots persist, how the state leg is initialised and sealed, and why constants
   must be copied before the seal.
   **Not here:** the activation/workspace legs (see :doc:`memory-model`) or individual stateful
   operators (see :doc:`../capability`).

Parameter slots
---------------

A graph slot with ``is_parameter`` set lives in the caller's **state leg**, created with
``infr_state_init``. The leg holds constant payloads from an image and parameters that a ``STEP``
graph may update. ``infr_state_seal`` closes the leg: after it, no new allocations are accepted from
that region.

Ordering with decoded images
----------------------------

When a graph comes from a ``.infr`` image, the working order is:

``infr_graph_init`` → ``infr_blob_graph_constants`` → ``infr_state_seal``

The constants call copies both image payloads and constants invented by activation lowering. It
must run before the seal because it writes the parameter slots in the state leg.

Stateful operators
------------------

Some operators keep a buffer across calls, for example ``svdf``, ``lstm_fused`` and
``attention_cache``. A stateful node names the state slot in its operand list; where an operator
writes the state in place, the node also lists the same slot as an output so that graph validation
can check the alias. The caller keeps the leg alive for as long as the graph runs.
