Hardcoded-debt cleanup and ecosystem manifests (ADR-E7)
========================================================

.. admonition:: Scope of this page

   **Answers:** which manifest and schema sources own operator, attribute,
   dtype, quantization, format and profile facts; what is generated from them;
   how unknown capabilities and extensions are represented without widening
   closed enums; and what a new operator, dtype or format field must change.
   **Not here:** the detailed v8 wire layout (see
   :doc:`adr-e3-v8-external-weights`), the backend descriptor contract (see
   :doc:`adr-e4-backend-contract`), or future control-flow and dynamic-shape
   implementations.

.. note::

   **Status:** accepted 2026-12-23 (owner decisions D-12 and D-13 adopted
   2026-12-18; closure delegated to the agent).

Decision
--------

Replace hand-maintained parallel tables with a small set of versioned,
machine-readable sources. Every generated artifact carries a digest or is
rechecked by a gate, and the runtime consumes the generated data rather than a
second hand-written copy.

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Source
     - Generated / consumed surface
     - Check
   * - ``src/spec/vocab.yml``
     - ``src/kernel/op_generated.inc``, ``src/runtime/dtype_generated.inc``,
       ``src/runtime/handler_modes_generated.inc``,
       ``src/format/vocab_generated.inc``,
       ``api/infinfer_import/vocab_py_generated.py``, KAT/test generated
       headers
     - ``vocab_gen.py`` and its ``--selftest``; blob/node vocabulary gates
   * - ``src/spec/format.yml``
     - ``src/format/format_generated.inc``,
       ``src/format/format_c_generated.h``,
       ``api/infinfer_import/schema_py_generated.py`` and
       ``format_py_generated.py``
     - ``format_schema_gate.py`` field-digest parity and selftests
   * - ``src/kernel/matrix.yml``
     - ``src/kernel/kernel_capability_generated.inc``,
       ``src/kernel/registry_capacity_generated.inc``,
       ``src/backend/backend_capability_generated.inc``
     - ``registry_gate.py``, ``vendor_gate.py``,
       ``vendor_capability_gate.py``
   * - ``metadata.json``
     - ``p3-gates.json``, profile effective records and
       ``src/runtime/profile_table_generated.inc``
     - ``profile_gate.py``, metadata schema and release checks

Operator and attribute descriptors
----------------------------------

``infr_op_descriptor`` and ``infr_attr_descriptor`` are queried at runtime
through the generated C tables in ``src/kernel/contract.c``. The descriptor
records the handler, lowering rule, arity, operand roles, accepted attributes,
layout and backend/matrix key; the attribute schema records type, default and
enum values. A manifest-only operator can be compiled and executed through the
generic contract without adding a branch to ``graph_exec.cpp`` or
``blob_graph.cpp``. ``vocab_gen.py --selftest`` adds a manifest-only operator,
checks that it reaches the C/C++/Python/KAT/test tables and compiles a small C
consumer against the generated contract.

Graph handlers are registered through ``infr_op_handler`` (v3 adds optional
EVAL/GRAD/STEP modes and a backward hook) and validated against the generated
handler-mode matrix; see :doc:`adr-e2-handler-modes`. Adding an operator means
adding its manifest row, its generated artifacts, its handler/kernel
registration and its tests, not editing a second operator-name switch.

Dtype, quantization and extension boundary
------------------------------------------

The built-in ``infr_dtype`` enum (seven values) and ``infr_quant_kind`` enum
(four values) stay closed and stable. Built-in facts and importer mappings come
from ``vocab.yml`` (``builtin_dtypes`` and ``quant_kinds``); the runtime
queries ``infr_dtype_get_info`` and ``infr_quant_kind_get_info`` and the Python
importer consumes the generated Python table.

Out-of-tree dtypes, packed weight formats and backend capabilities use the
extension descriptor path instead of adding enum members:

- ``infr_extension_descriptor`` declares kind, flags, element/pack bits, group
  semantics, name and minimum version; ``infr_extension_query`` matches it
  against an explicit target capability set and returns a named
  needs-versus-caps decision.
- ``INFRMETA`` requirements are checked fail-closed by
  ``infr_container_check_requirements`` and ``infr_blob_graph_open``; an
  unknown required feature, op, dtype, backend or extension returns a named
  ``infr_capability_gap`` rather than reaching execution. Optional extensions
  remain visible as declared-or-skipped.
- A packed format masquerading as a scalar dtype is refused by name. Future
  model structures (control flow, subgraphs, dynamic shapes) follow
  :doc:`model-structure-extensions` and require a new graph version or
  extension plus a plan ABI change, not a new field in ``params[4]``.

Format evolution
----------------

``src/spec/format.yml`` owns the container, section and record layout
constants. The field-digest gate compares the schema decoder, Python writer,
product C++ reader, test-header reader and KAT probe over v2..v8 fixtures; a
reader that drops or misreads one field makes the gate red. Format v8 and its
external-weight declaration are described in
:doc:`adr-e3-v8-external-weights`. Unknown versions and required sections fail
closed, while additive optional data follows the versioned rules.

Compatibility and regression rules
----------------------------------

- Existing enum numeric values, generated table names and public descriptor
  layouts are append-only; v2..v8 fixtures and existing operator behavior must
  keep passing.
- Generated files are never edited by hand: a generator change is accompanied
  by a regenerated artifact and a selftest proving a hand edit turns red.
- The hard repository boundaries remain: no vendor or architecture headers
  under ``include/``, no shape or stride in kernel signatures, no
  operator-trimming ``#define``, and no new top-level directory.
- A new gate is registered in the project gate list and must demonstrate a red
  fixture before it is treated as protection.

Evidence
--------

The source-to-generated paths above are held together by
``vocab_gen.py --selftest``, ``format_schema_gate.py --selftest``,
``registry_gate.py --selftest``, ``profile_gate.py --selftest``,
``blob_vocab_gate.py``, ``node_vocab_gate.py``, ``dtype_coverage_gate.py``,
``contract_surface_gate.py`` and the vendor capability gate. The regression
radius is the manifest/schema sources, their generators, the runtime descriptor
queries, the container requirement check and the importer tables; individual
operator arithmetic and the existing flat graph execution layout are untouched.
