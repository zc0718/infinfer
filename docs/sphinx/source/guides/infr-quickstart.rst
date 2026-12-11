Reading a `.infr` file: a quick start
=====================================

This page is for someone who has a `.infr` file and wants to know what to do with
it. It gives the shape of the format, the two ways to consume the library, and --
because it would be dishonest to leave it out -- the one step that has no public
function today and has to be written on the consumer's side.

Two ways to consume the library
-------------------------------

**Call kernels directly.** Include ``infinfer/infinfer.h``, call
``infr_kernel_init()`` once, optionally ``infr_kernel_set_tier()`` to say which
implementation you would like, then call the operator you need:

.. code-block:: c

   #include "infinfer/infinfer.h"

   if (infr_kernel_init() != INFR_OK) { /* nothing else will work */ }
   infr_kernel_set_tier(INFR_TIER_ARM_NEON);   /* a policy, not a promise */

   infr_quant q = {0};
   q.scale = 1.0f / 128.0f;                    /* your own record, not the blob's */
   infr_status st = infr_dequantize_i8(src_i8, dst_f32, count, &q);

Every composed operator is registered the same way, so ``infr_conv2d_f32``,
``infr_softmax_row_f32``, ``infr_lstm_f32`` and the rest are available without
any loader. This is the path that works on the widest range of targets, because
it asks nothing of the file format.

**Run a graph that came out of a `.infr` file.** The file is a *container* of
sections, one of which is the graph. The container half is public:

.. code-block:: c

   #include "infinfer/format/container.h"

   infr_container c;
   const char *why = nullptr;
   infr_status st = infr_container_open(&c, bytes, byte_count, &why);
   infr_container_section graph;
   st = infr_container_find_section(&c, INFR_SECTION_GRAPH, &graph);
   /* graph.data / graph.size are the graph section */

The graph inside those bytes is a header, then a node array, then a slot array:
each slot is a name, a dtype, a rank with up to four dims, a byte length, an
optional quantisation record, and a payload. Run it with:

.. code-block:: c

   st = infr_graph_init(&g, INFR_GRAPH_EVAL, slots, slot_count,
                        nodes, node_count, &workspace, &activation, &state);
   st = infr_graph_forward(&g);

Where the gap is
---------------

``infr_graph_init`` takes ``infr_graph_slot[]`` and ``infr_graph_node[]``, and
**there is no public function that turns the graph section into those two
arrays.** The reference reader is ``.github/project/qa/kat/blob_graph.c`` (with
its C++ twin at ``test_package/test/unit/blob_graph.hpp``), and a consumer
either vendors that reader or writes the equivalent: walk the node records, then
walk the slot headers, and hand the result to ``infr_graph_init``.

This is a real gap rather than a bug, and it is worth knowing before you plan a
product around the format: the container is a stable public API, the graph
*decoder* is reference code in the QA tree.

What the slot header carries
----------------------------

The four fields people ask about first, with the version each appeared in:

``dtype``
   ``1`` fp32, ``2`` int8, ``3`` int32. There is no int4: nothing in the library
   reads or writes four-bit payloads today, in the blob or in a kernel.

``quant``
   A kind (``none`` / ``tensor`` / ``channel``), a scale, a zero point, and, for
   ``channel``, one scale per **outermost-axis** entry -- one per output row of
   an ``[out, in]`` matrix. That is the row an ``fc`` call reads per call.

``flags``
   One byte, v3 and later. Bit 0 is ``SLOT_FLAG_PERSISTENT``: the graph keeps
   this buffer across calls (a KV cache, an LSTM state). Bit 1 is reserved for
   ``SLOT_FLAG_WEIGHT_TILE4`` -- the slot's weights are already in the packing
   ``src/kernel/arm_neon/fc.c`` reads with ``vld4q_f32``. **No importer emits bit
   1 yet**, and the reason is worth reading before you emit it yourself: the
   packed consumer exists only under an ARM guard with a different permutation on
   32-bit ARM, so a tile4 payload read on another target is read as row-major and
   answers wrong numbers without failing.

Versions ``v2`` through ``v5`` differ only in what a record can say, never in
what a slot means: v3 added dtype and the quantisation record, v4 split a node's
operands into ``inputs`` and ``outputs`` lists, v5 widened the operand count.
A reader that handles ``walk_slots`` handles all four.

Who writes them, and what proves the writers agree with the readers
-------------------------------------------------------------------

``.github/project/qa/prep/blobfmt.py`` builds, reads and **re-emits** blobs. Its
self test is the thing to run before trusting an edit:

.. code-block:: bash

   python3 .github/project/qa/prep/blobfmt.py --selftest

The last line of that output matters more than the rest:

.. code-block:: text

   [blobfmt:selftest] PASS rebuild round trip 41/41 byte-identical

Forty-one committed blobs, decoded and written back, byte for byte. That check
exists because a writer and a reader can share the same misunderstanding, and a
round trip that only agrees with itself proves nothing.

Two numbers worth carrying away
-------------------------------

Compressing a weight payload is not free, and the numbers measured on
``minimind_blob`` are the honest ones: per-output-row int8 reconstructs the
weights to **0.138%** relative L2, per-output-row int4 to **2.267%**, and
group-of-32 int4 to **1.687%**. Sixteen levels are simply not enough for these
weights without group scales, and group scales cost extra decode work. The
compression tier labelled ``C2`` in the planning notes is therefore **not built
and not planned**: it would be a new dtype across five kernel tiers, the format
and the decoder, and the measured decode cost lands on the wrong side of its own
budget.
