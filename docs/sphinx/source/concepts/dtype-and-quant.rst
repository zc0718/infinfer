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

Which ``dtype`` and quantisation pair a kernel supports is declared in the
capability matrix and rendered on :doc:`../capability`. A cell that is not
declared is refused by the registry or by graph initialisation rather than
approximated.

The int8 size ledger: a worked example of no claim
--------------------------------------------------

The table and figure below come from the recorded size ledger, not from an
emitted model. They are included because a question that looks like it should
have an easy yes/no answer -- "how much smaller is int8?" -- is the one where a
page is most tempted to publish the wrong number.

.. csv-table:: Recorded byte sizes for the detector
   :file: ../_generated/int8_size.csv
   :header-rows: 1
   :widths: 38 18 34

.. figure:: ../../images/OUT_int8_size.png
   :alt: Bar chart of fp32 .infr bytes, the int8 estimate and onnxruntime int8 bytes
   :width: 85%

   Recorded byte sizes from the size ledger. The middle bar is an **estimate**,
   not an emitted `.infr` blob; the right bar is the measured onnxruntime int8
   baseline for the same model. This figure makes no size claim.

There is **no size claim** in this documentation: the int8 estimate is not an
emitted blob (the int8 detector cannot be built until the missing operators
exist), and the only measured baseline available is below the old 25% bar. That
bar was retired rather than argued with (G-318), and the ledger keeps
``claim_made_in_public_docs: false`` so a future reader can see the difference
between a number that is recorded and a number that is allowed to be sold.

What this example teaches: a recorded number can be true and still not support a
claim. Read the table as arithmetic about a model under construction, not as a
compression result.
