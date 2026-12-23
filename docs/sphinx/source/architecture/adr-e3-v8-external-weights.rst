Format v8 and external weights (ADR-E3)
========================================

.. admonition:: Scope of this page

   **Answers:** why graph format v8 exists, how the optional external-weight table in
   ``INFR_SECTION_TENSORS`` is laid out, who owns the payload bytes, how C-02.1/C-02.2
   bind verified inline and payload-less records to runtime slots, and what remains open
   in C-02.
   **Not here:** prepacked weight layouts emitted at import time or wall-clock load/pack
   timing on a target; C-02 keeps structural counts, proves the same v8 blob on host and
   ARMv7/QEMU, and leaves timing claims to the evidence ladder rather than implicit
   promises of v8.

Decision
--------

Graph format **v8** keeps the v6/v7 node and slot record shapes (92-byte node, 60-byte
slot header, F16/BF16 stored dtype codes) and reserves one additive meaning: the optional
``INFR_SECTION_TENSORS`` payload may carry the external-weight declaration table
described below. Consequently:

- v2..v7 readers reject v8 by version instead of guessing at an unchanged layout.
- v8 readers accept all v2..v7 images unchanged; committed fixtures remain readable and
  byte-identical on rebuild.
- A v8 image without a table (an empty ``TENSORS`` section, as the shipped fixtures
  already carry) is a valid inline-weight graph with zero external records.
- The table describes **where weight bytes would live in caller-owned memory**. It is a
  declaration, not a payload copied into the `.infr` file; the reader never allocates and
  never retains that memory.

Wire layout
-----------

The table lives in ``INFR_SECTION_TENSORS`` (section type 3). All multi-byte fields are
canonical little-endian. ``src/spec/format.yml`` is the single source for the magic,
offsets, limits and generated C/Python constants; the reader in
``src/format/container.c`` consumes those constants rather than a packed C struct.

Header (16 bytes):

.. list-table::
   :header-rows: 1
   :widths: 18 12 14 56

   * - Field
     - Offset
     - Width
     - Meaning
   * - ``magic``
     - 0
     - 8
     - ``INFRTBL\0``
   * - ``schema_version``
     - 8
     - 2
     - 1
   * - ``header_size``
     - 10
     - 2
     - 16
   * - ``record_count``
     - 12
     - 4
     - Number of 32-byte records; at most 256

Each record (32 bytes):

.. list-table::
   :header-rows: 1
   :widths: 18 12 14 56

   * - Field
     - Offset
     - Width
     - Meaning
   * - ``slot_index``
     - 0
     - 4
     - Graph slot index named by the record; must be unique in the table
   * - ``flags``
     - 4
     - 4
     - Bit 0 = ``INFR_EXTERNAL_WEIGHT_FLAG_REQUIRED`` (external memory required);
       unknown bits refused
   * - ``offset``
     - 8
     - 8
     - Byte offset into the caller-owned memory buffer
   * - ``length``
     - 16
     - 8
     - Byte length of the payload; nonzero and no larger than ``UINT32_MAX``
   * - ``crc32``
     - 24
     - 4
     - Expected IEEE 802.3 CRC32 of ``memory[offset .. offset+length)``
   * - ``reserved``
     - 28
     - 4
     - Must be zero

Reader contract
---------------

``infr_container_external_count``, ``infr_container_external_at`` and
``infr_container_external_verify`` (``include/infinfer/format/container.h``) expose the
declaration:

- The section CRC32 is checked before any record is returned.
- Unknown magic, schema version, record count above 256, unknown flag bits, and lengths
  above ``UINT32_MAX`` are refused as ``INFR_ERR_UNSUPPORTED``.
- Duplicate ``TENSORS`` sections, duplicate ``slot_index`` values, zero lengths,
  overflowing ``offset + length``, nonzero reserved words, truncated/extra bytes and
  section CRC mismatches are refused as ``INFR_ERR_INVALID_ARGUMENT``.
- ``infr_container_external_verify`` checks the declared range against `memory_len`
  (``INFR_ERR_BUFFER_TOO_SMALL`` when it does not fit) and compares the table CRC32 with
  the caller's bytes (``INFR_ERR_INVALID_ARGUMENT`` on mismatch). It never allocates,
  never retains `memory`, and uses the same table-driven CRC32 as the container and
  graph readers.

Advisory plan hint (v8 `INFR_SECTION_PLAN`)
-------------------------------------------

Graph v8 producers may place an optional 32-byte `INFRPLAN` advisory hint in
``INFR_SECTION_PLAN``. It is a hint only: a runtime may recompute every field from the
graph, and nothing in planning or execution is allowed to trust it without checking the graph.
Empty, opaque, or legacy ``INFRSEQ`` payloads remain valid and are reported as having no
structured hint.

Header layout (canonical little-endian, exactly 32 bytes for schema 1):

.. list-table::
   :header-rows: 1
   :widths: 18 12 14 56

   * - Field
     - Offset
     - Width
     - Meaning
   * - ``magic``
     - 0
     - 8
     - ``INFRPLAN``
   * - ``schema_version``
     - 8
     - 2
     - 1
   * - ``header_size``
     - 10
     - 2
     - 32
   * - ``flags``
     - 12
     - 4
     - Must be zero in schema 1
   * - ``slot_count``
     - 16
     - 4
     - Advisory slot count
   * - ``node_count``
     - 20
     - 4
     - Advisory node count
   * - ``workspace_bytes``
     - 24
     - 4
     - Advisory workspace byte estimate
   * - ``reserved``
     - 28
     - 4
     - Must be zero

``infr_container_plan_hint`` (``include/infinfer/format/container.h``) verifies the PLAN
section CRC32 before returning any field, refuses duplicate PLAN sections, and rejects an
unknown schema or non-zero flags as ``INFR_ERR_UNSUPPORTED`` and malformed/truncated/trailing
payloads or non-zero reserved fields as ``INFR_ERR_INVALID_ARGUMENT``. The Python writer
exposes ``encode_plan_hint`` / ``decode_plan_hint`` / ``container_plan_hint`` and an
optional ``plan_hint`` argument to ``container_from_graph``.

Ownership and binding (C-02.1)
------------------------------

The payload bytes are owned by the caller (for example flash/PSRAM mapped by a board
port); the reader only validates the declaration and never allocates or retains that
memory. C-02.1 adds the runtime binding half without introducing a silent inline
fallback:

- ``infr_blob_graph_bind_external`` takes the opened blob, the caller's memory buffer
  and length, and a runtime slot table. It verifies every declared record against the
  table, caller range, CRC32 and slot geometry before mutating any slot. A refused call
  leaves the slot table unchanged. Bare images and containers with no external records
  are a no-op; a v2..v7 image carrying a table is refused as unsupported.
- On success the declared slots receive ``infr_graph_slot.external_data =
  memory + offset`` and are marked as parameters; no allocation or copy occurs. Inline
  parameter slots require the record length to match the slot's inline length and
  geometry. Payload-less external slots (``byte_len == 0``) are bound when their record
  length matches the slot's ``dims``/dtype geometry and no node writes the slot (graph
  ``input``/``output`` declarations and produced runtime buffers are refused).
- ``infr_graph_init`` in EVAL mode skips the state-leg allocation for a slot with
  non-null ``external_data`` and points the graph directly at the caller's bytes. It
  rejects bound non-parameter slots, misaligned pointers, and GRAD/STEP modes (which
  write parameters in place through ``infr_graph_step``). When every parameter is bound,
  the caller may pass a null state region; the actual saving is observable through
  ``infr_state_used``.
- ``infr_blob_plan`` and ``infr_plan_report`` expose ``external_count`` and
  ``external_bytes`` for the declared table. ``state_bytes`` remains the inline plan
  floor until slots are bound, so the binding gain is measured rather than assumed in
  the plan.
- ``infr_blob_graph_constants`` and ``infr_blob_graph_constants_plan`` skip bound slots
  and do not count them as filled. If the blob declares an external record for an
  unbound slot, both entry points refuse with ``INFR_ERR_INVALID_ARGUMENT`` instead of
  copying the inline payload over the declaration.

Prepacked filter consumption (C-02.3)
-------------------------------------

``infr_conv2d_f32`` accepts a filter whose ``infr_quant.weight_layout`` is
``INFR_WEIGHT_K_MAJOR_TILE4`` and uses those caller-owned bytes directly: on a compatible
ARM NEON packed consumer the forward pass skips the per-call workspace pack, so the
prepacked payload is read in place. A tiled filter has no row-major copy to fall back on,
so every other case — a build without a packed consumer, an incompatible tier or
geometry, an F16 pair, or a path that would fall back to a single-window or vendor body —
is refused with ``INFR_ERR_UNSUPPORTED`` rather than read as rows. Row-major filters keep
the existing one-time workspace pack fallback unchanged.

``infr_plan_report.prepack_bytes`` accounts for the eligible row-major F32
unquantized conv2d filter bytes whose shapes satisfy the tile4 multiples (the same
condition the packed consumer requires); already-tiled filters are excluded, so a
prepacked image reports zero caller prepack bytes.

Structural footprint measurement (C-02.5)
-----------------------------------------

``StructuralBoundWeightFootprintMeasurement`` fixes a 256-float (1024-byte) weight fixture
and compares the same graph as an inline image and as a payload-less external image. The
payload-less image is smaller; its plan reports ``external_count == 1``,
``external_bytes == 1024`` and ``state_bytes == 0``. After binding, ``infr_state_used`` is
zero and ``infr_blob_graph_constants_plan`` copies zero constants, whereas the inline image
reports ``state_bytes == 1024``, allocates 1024 state bytes and copies one constant. These
are structural counts (image, leg and copy), not wall-clock load timings or target pack
counts.

Import-time tile4 emission is a recorded no-go decision (G-668): the measured upper
bound was below the 3% gate and tiled payloads would be silently wrong on x86/RVV.
The same v8 blob is consumed on the host and on the house ARMv7 Linux/QEMU leg with
identical output bits and zero-copy structure. Remaining C-02 evidence is target-side
load-time/pack-count measurement under the C-05 evidence policy (no wall-clock claim
below L4/L5). Existing inline-weight graphs and old readers are unaffected; a v7 or
older reader refuses v8 by version, and a v8 reader that sees a table in a graph
without external slots still reports it accurately rather than silently dropping it.

Evidence
--------

- ``api/infinfer_import/blobfmt.py`` checks the v2..v8 fixture rebuild, the external
  table encode/decode round trip, empty ``TENSORS`` as no table, malformed table
  refusals, and the ``tile4_pack``/``tile4_unpack`` 96-element layout round trip with
  shape and length refusals; the structural footprint measurement (smaller image,
  zero state bytes and zero constant copies) is recorded separately.
- ``test_package/test/unit/container_description.cpp`` checks C-side round trip, caller
  memory CRC verification, short-memory refusal, duplicate section/record refusal, and
  each malformed header/record rule with named reasons.
- ``test_package/test/unit/external_weights.cpp`` checks plan/report external fields,
  zero-copy forward reads and in-place external mutation, state-leg allocation skipping,
  payload-less external slot binding (marks the slot parameter, refuses graph-written
  slots and bad geometry), unbound external refusal in the constants entry points,
  atomic refusal on bad range, CRC, geometry, runtime slot or old graph version,
  EVAL-only/alignment rules, and the unchanged inline-weight path.
- ``test_package/test/unit/graph_conv2d_f32.cpp`` checks that a ``K_MAJOR_TILE4`` filter
  is refused with ``INFR_ERR_UNSUPPORTED`` on a build without a packed consumer while the
  row-major path stays correct and the output/workspace are untouched.
- ``test_package/test/unit/blob_graph_public.cpp`` checks that ``prepack_bytes`` reports
  the 15872 eligible row-major conv2d bytes in ``detector.blob`` and drops to zero after
  every weight slot carries the tile4 flag.
- ``.github/project/qa/prep/cross_target_external_blob.py`` builds one v8 container
  with a payload-less external slot and runs the same blob through the product library
  on the host and on the house ``arm-toolchain/11.3.rel1`` ARMv7 Linux/QEMU leg,
  requiring identical output bits, zero state/constant copies and the bound pointer;
  ``--selftest`` tampers caller bytes and requires refusal.
- ``.github/project/external_weight_gate.py`` pins the public header declarations,
  source paths, named evidence tests and documentation tokens, with ``--selftest``
  fixtures proving each rule can turn red.
- ``.github/project/format_schema_gate.py`` extends its field-digest parity loop to v8
  across the schema decoder, Python writer, product C++ reader and test-header reader;
  the KAT reader still refuses v6..v8 by explicit version status.
