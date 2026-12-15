The blob format
===============

.. admonition:: Scope of this page

   **Answers:** what a ``.infr`` container holds, how a graph image is structured, and which public
   calls decode it.
   **Not here:** how to run a decoded graph (see :doc:`../guides/infr-quickstart`) or the operator
   vocabulary in full (see :doc:`../capability`).

Container and graph
-------------------

A ``.infr`` file is a container with typed sections. The graph section carries a graph image whose
header names the format version, the node count and the slot count. The container and graph
decoders are public:

- ``infr_container_open`` and ``infr_container_find_section`` locate a section by
  type.
- ``infr_blob_graph_open`` validates the graph image, ``infr_blob_graph_slot`` and
  ``infr_blob_graph_node`` read records by index, and ``infr_blob_graph_plan`` /
  ``infr_blob_graph_build`` translate a decoded image into runnable graph tables.

Records
-------

A graph image is a fixed header followed by a node array and a slot array. Node records name an
operator, a fused activation and operand slot ids; slot records name a tensor, its dims, dtype,
payload length and optional quantisation record. The format versions 2 through 6 are read by the
decoder; each version changes only the record shape it introduces, so older images keep decoding
to the same graph.

Slots with a payload are constants; slots with a zero payload length are written by the graph at
run time. A per-channel quantisation record carries a scale table after the payload.

Inspecting a real image: inspect_infr
-------------------------------------

This program reads a `.infr` image with the public decoder and prints the raw
counts and the translated plan. With `--csv <directory>` it also writes the raw
slot and node records as CSV files; the tables below are those files, not
transcribed copies.

.. literalinclude:: ../../scripts/inspect_infr.c
   :language: c
   :caption: `inspect_infr.c` (EX-2)

.. literalinclude:: ../_generated/inspect_summary.txt
   :language: text

.. csv-table:: Raw slot records for `k2_conv_micro`
   :file: ../_generated/inspect_slots.csv
   :header-rows: 1
   :widths: 8 14 10 12 12 10

.. csv-table:: Raw node records for `k2_conv_micro`
   :file: ../_generated/inspect_nodes.csv
   :header-rows: 1
   :widths: 8 18 12 18 14

Read the slot table by the `bytes` column: a zero means a runtime buffer the graph
writes (the input, `conv`, `pool`, `dw`, `gap` and `out` slots), while a non-zero
value is a constant payload copied into the parameter leg (the six weight and bias
slots). The `quant` column uses the same vocabulary as `infr_quant_kind`:
``none``, ``tensor``, ``channel`` or ``group``. The `dtype` column is the stored
element type; here every slot is ``f32``.

The raw image has 12 slots and 6 nodes; the translated plan in the summary has 14
slots and 8 nodes because fused activations become kernel chains and the `mean_hw`
alias becomes a `mean` node. That translation is the subject of
:doc:`../guides/infr-quickstart`.

What these tables do not answer: whether the model is accurate. That question is
answered by the evidence and gallery chapters, not by the decoder.

One writer, several readers
---------------------------

The byte layouts are shared with the Python importer so that the encoder and the
C/C++ readers agree on every field. A record the reader does not recognise is
refused with ``INFR_ERR_UNSUPPORTED`` instead of being skipped.
