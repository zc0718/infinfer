Graph and tensor
================

.. admonition:: Scope of this page

   **Answers:** what a graph, a slot and a node are, and how a graph refers to tensor data.
   **Not here:** the memory budget (see :doc:`memory-model`) or execution modes (see
   :doc:`execution-modes`).

Slots
-----

A graph owns a fixed table of **slots** (``infr_graph_slot``). A slot is a tensor description:
rank, extents, element count, dtype, quantisation and whether it lives in the persistent leg.
The tensor's bytes do not live in the slot; the graph points the slot at a buffer in one of the
caller-owned legs.

Nodes
-----

A **node** (``infr_graph_node``) names an operator and lists operand slot ids in its ``inputs`` and
``outputs`` arrays. The operand ids live in caller memory; the graph does not copy them. A node's
parameters, when the operator has a typed parameter record, are a pointer supplied by the caller
(``infr_blob_graph_build`` places those records in its parameter arena).

Shapes and views
----------------

Shapes are explicit at the graph layer (``infr_shape``) and absent from kernel signatures. A kernel
receives pointers and an element count. Some graph nodes are views: a slot can point at another
slot's buffer under a new shape, so reading it does not copy.

.. _mcu-decoder-table:

One decode step, operator by operator
-------------------------------------

.. list-table::
   :widths: 34 33 33

   * - the decode step needs
     - available here as an operator
     - what is still missing
   * - matrix-vector products (projections, attention scores, the feed-forward block)
     - ``fc``, on every tier
     - nothing at the arithmetic level
   * - the attention softmax
     - ``softmax``
     - nothing at the arithmetic level
   * - residual adds, normalisation, activations
     - ``add``, ``layer_norm``, ``mul``, ``sigmoid``, ``tanh``
     - nothing at the arithmetic level
   * - the key/value cache
     - ``attention_cache``: appends the new key/value rows and attends over the history in **one**
       call, so a caller cannot append twice or forget to append
     - nothing at the operator level. A blob carries one node per decode step, because the slot index
       is a node parameter and a blob is a graph specialised to one call
   * - the cache as storage
     - a slot flag marks a buffer **persistent**: the graph owns it across calls, the executor neither
       asks the caller for it nor reuses its memory
     - a memory budget on a physical part (flash / RAM / peak arena for a whole model)
   * - the weights as storage
     - an int8 weight is a one-byte constant slot carrying **one scale per output row**, and a
       boundary node dequantises it into the fp32 operand the projection reads
     - nothing at the operator level. The arithmetic after the boundary is still fp32, so what this
       buys is bytes at rest and not a faster dot product

A graph is data
---------------

The node and slot tables are ordinary arrays that ``infr_graph_init`` validates once. The same
structure backs a hand-built graph, a graph decoded from a ``.infr`` image, and a graph driven from
Python. See :doc:`../reference/c-api` for the public headers.
