Dtype and quantisation
======================

.. admonition:: Scope of this page

   **Answers:** which element types and quantisation schemes a slot can carry, and how they relate
   to the declared capability matrix.
   **Not here:** measured speedups (see :doc:`../performance`) or the full operator list (see
   :doc:`../capability`).

Element types
-------------

The public dtype enum covers ``fp32``, ``int8``, ``u8``, ``int16`` and ``int32``. A slot carries one
dtype; a node's body must accept the operand dtypes the matrix declares for that cell.

Quantisation records
--------------------

A slot's ``infr_quant`` record names the scheme:

- ``INFR_QUANT_NONE`` -- no quantisation record.
- ``INFR_QUANT_PER_TENSOR`` -- one scale and zero point for the whole slot.
- ``INFR_QUANT_PER_CHANNEL`` -- one scale per outermost-axis entry; the array is owned by the
  parameter arena built by ``infr_blob_graph_build``.
- ``INFR_QUANT_PER_GROUP`` -- grouped scales over a packed payload.

Which ``dtype`` and quantisation pair a kernel supports is declared in ``src/kernel/matrix.yml`` and
rendered on :doc:`../capability`. A cell that is not declared is refused by the registry or by graph
initialisation rather than approximated.
