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

- ``include/infinfer/format/container.h`` -- ``infr_container_open`` and
  ``infr_container_find_section`` locate a section by type.
- ``include/infinfer/format/blob_graph.h`` -- ``infr_blob_graph_open`` validates the graph image,
  ``infr_blob_graph_slot`` and ``infr_blob_graph_node`` read records by index, and
  ``infr_blob_graph_plan`` / ``infr_blob_graph_build`` translate a decoded image into runnable
  graph tables.

Records
-------

A graph image is a fixed header followed by a node array and a slot array. Node records name an
operator, a fused activation and operand slot ids; slot records name a tensor, its dims, dtype,
payload length and optional quantisation record. The format versions 2 through 6 are read by the
decoder; each version changes only the record shape it introduces, so older images keep decoding
to the same graph.

Slots with a payload are constants; slots with a zero payload length are written by the graph at
run time. A per-channel quantisation record carries a scale table after the payload.

One writer, several readers
---------------------------

The byte layouts are shared with the Python importer under ``api/infinfer_import/`` so that the
encoder and the C/C++ readers agree on every field. A record the reader does not recognise is
refused with ``INFR_ERR_UNSUPPORTED`` instead of being skipped.
