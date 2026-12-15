Concepts
========

.. admonition:: Scope of this page

   **Answers:** the mental model of a graph, its tensors and slots, dtypes and quantisation,
   execution modes, state and memory.
   **Not here:** step-by-step recipes (see :doc:`../guides/index`) or measured results (see
   :doc:`../capability` and :doc:`../performance`).

The pages in this chapter describe the objects the public headers operate on:

- :doc:`graph-and-tensor` -- slots, nodes, shapes and the caller-owned graph.
- :doc:`dtype-and-quant` -- element types and the quantisation records a slot carries.
- :doc:`blob-format` -- the container and graph image that a ``.infr`` file carries.
- :doc:`execution-modes` -- ``EVAL``, ``GRAD`` and ``STEP``.
- :doc:`state` -- persistent state slots and the seal boundary.
- :doc:`memory-model` -- the three caller-owned legs and the no-allocation rule.

Read this chapter before :doc:`../reference/c-api` if the symbols are new; read
:doc:`../guides/infr-quickstart` first if you only need to run a file.
