Format v8 and external weights (ADR-E3)
========================================

.. admonition:: Scope of this page

   **Answers:** why graph format v8 exists, how the optional external-weight table in
   ``INFR_SECTION_TENSORS`` is laid out, who owns the payload bytes, and what remains for
   the C-02 binding work.
   **Not here:** a runtime executor or planner binding for external weights; that remains
   an explicit C-02 deliverable rather than an implicit promise of v8.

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

Ownership and open items
------------------------

The payload bytes are owned by the caller (for example flash/PSRAM mapped by a board
port); this reader only validates the declaration. Binding a verified record to a runtime
slot, deciding whether a slot may be zero-copy, and reporting external bytes through
``infr_blob_plan`` are deliberately deferred to **C-02**. Existing inline-weight graphs
and old readers are unaffected; a v7 or older reader refuses v8 by version, and a v8
reader that sees a table in a graph without external slots still reports it accurately
rather than silently dropping it.

Evidence
--------

- ``api/infinfer_import/blobfmt.py --selftest`` checks v8 F16/BF16 rebuild, the external
  table encode/decode round trip, empty ``TENSORS`` as no table, and malformed table
  refusals.
- ``test_package/test/unit/container_description.cpp`` checks C-side round trip, caller
  memory CRC verification, short-memory refusal, duplicate section/record refusal, and
  each malformed header/record rule with named reasons.
- ``.github/project/format_schema_gate.py`` extends its field-digest parity loop to v8
  across the schema decoder, Python writer, product C++ reader and test-header reader;
  the KAT reader still refuses v6..v8 by explicit version status.
