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

A graph is data
---------------

The node and slot tables are ordinary arrays that ``infr_graph_init`` validates once. The same
structure backs a hand-built graph, a graph decoded from a ``.infr`` image, and a graph driven from
Python. See :doc:`../reference/c-api` for the public headers.
