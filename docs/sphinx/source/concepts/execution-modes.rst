Execution modes
===============

.. admonition:: Scope of this page

   **Answers:** what ``EVAL``, ``GRAD`` and ``STEP`` mean for a graph and which buffers each mode
   needs.
   **Not here:** how to build a training example (see :doc:`../guides/on-device-adaptation`).

The graph mode is chosen at ``infr_graph_init``:

``INFR_GRAPH_EVAL``
   Inference only. The graph needs a workspace leg for activation slots and a state leg for
   parameter slots; no gradient buffers are allocated.

``INFR_GRAPH_GRAD``
   Forward and backward. The graph retains the intermediate values needed for ``infr_graph_backward``
   and uses an activation region supplied by the caller; the gradient seeds live in graph slots.

``INFR_GRAPH_STEP``
   Forward, backward and one parameter update in ``infr_graph_step``. Only slots marked trainable
   are updated; an inference-only build keeps no gradient code.

``GRAD`` and ``STEP`` retain state across calls until the caller ends the sequence. The modes do
not add a dataset loop, an optimiser library or quantisation-aware training; those remain outside
this runtime.
