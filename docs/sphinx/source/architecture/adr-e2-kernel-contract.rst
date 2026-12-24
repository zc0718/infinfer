Kernel contract v2 and capability records (ADR-E2)
==================================================

.. admonition:: Scope of this page

   **Answers:** how a kernel receives explicit parameters without widening
   ``infr_quant``, how the matrix-derived capability record is queried, and how
   the legacy kernel rows remain compatible.
   **Not here:** operator handler modes (see :doc:`adr-e2-handler-modes`), graph
   geometry or shape/stride (owned by the graph layer), or the compile-time
   specialization experiment (deferred to Sprint V).

.. note::

   **Status:** accepted 2026-12-23 (owner decision D-02(a); ADR closure
   delegated to the agent).

Decision
--------

Keep the shape-free kernel body ``infr_kernel_fn`` and the existing five-field
``infr_kernel_desc`` and add an **optional explicit parameter channel** beside
them. A kernel that needs operation-specific data receives a versioned
``infr_kernel_params`` record; legacy rows continue to receive only
``(inputs, outputs, element_count, quant)``.

The public contract in ``include/infinfer/kernel/kernel.h`` is additive:

.. list-table::
   :header-rows: 1
   :widths: 32 60

   * - Declaration
     - Meaning
   * - ``infr_kernel_params``
     - ``bytes``, ``size`` and ``abi_version`` for one explicit parameter
       record; ``INFR_KERNEL_PARAMS_ABI_VERSION`` is 1.
   * - ``infr_kernel_v2_fn``
     - Body signature that receives ``infr_kernel_params`` in addition to the
       legacy arguments.
   * - ``infr_kernel_desc_v2``
     - Versioned registration record carrying both the legacy ``fn`` and the
       optional ``fn_v2`` hook.
   * - ``infr_kernel_register_v2``
     - Registers the legacy row and its v2 hook, or attaches a hook to an
       existing row with the same key and body.
   * - ``infr_kernel_execute``
     - Dispatches to the legacy body when ``params`` is NULL, otherwise
       validates the parameter record and calls the row's v2 hook.
   * - ``infr_kernel_capability_info``
     - Read-only capability record returned by ``infr_kernel_capability``.
   * - ``infr_group_size_params``
     - Explicit ``group_size`` parameter record for the 4-bit group kernels.

The parameter record is deliberately not a geometry record. It carries no
shape, stride, rank or tensor dimension; geometry remains with the graph layer,
and the kernel signature stays shape-free.

Capability record
-----------------

``infr_kernel_capability(name, dtype, quant, tier, out)`` answers from one
matrix-derived table, not from a second hand-written list:

- ``src/kernel/matrix.yml`` declares ``kernel_capability_defaults`` and a
  per-cell ``capability`` block (parameter struct/size/ABI, tolerance override,
  optional flags). ``registry_gate.py`` checks the declarations and generates
  ``src/kernel/kernel_capability_generated.inc``.
- The generated row records the legal ``(dtype, quant)`` mask, the tier mask,
  parameter metadata, flag bits and tolerance. A query for a name that exists
  with a cell the matrix does not declare, or with a tier the matrix does not
  carry, returns ``INFR_ERR_UNSUPPORTED``.
- ``INFR_KERNEL_CAP_DECLARED`` comes from the matrix row. The runtime adds
  ``INFR_KERNEL_CAP_IMPLEMENTED`` only when the row is actually registered for
  this build. Optional flags advertise gradient, fusion and prepack support;
  tolerances are one of unspecified, bit-exact, ULP window or relative window.
- An unspecified tolerance falls back to the matrix defaults for floating
  point versus integer dtypes. Scratch alignment and parameter metadata are
  reported even when no body is linked for the queried tier.
- KAT targets compile a stub that returns ``INFR_ERR_NOT_IMPLEMENTED`` because
  the generated capability table is not part of the target flash image.

Explicit parameters and legacy compatibility
--------------------------------------------

The first migrated ambiguity is the 4-bit group size. Legacy
``infr_dequantize_i4`` and ``infr_scalar_fc_i4_i8`` still read
``quant->channel_count`` as the group size. The v2 bodies read
``infr_group_size_params.group_size`` instead, validate the parameter record's
size and ABI version, and never inspect the overloaded field:

- ``infr_kernel_execute(row, NULL, ...)`` keeps the old behavior and calls
  ``row->fn``.
- ``infr_kernel_execute(row, &params, ...)`` rejects a null byte pointer, a
  zero or short size, or an unknown ABI version with
  ``INFR_ERR_INVALID_ARGUMENT``; a registered row without a v2 hook returns
  ``INFR_ERR_UNSUPPORTED`` instead of silently ignoring the parameters.
- ``infr_kernel_register_v2`` validates the record size and version, and
  refuses a conflicting legacy body while allowing the built-in registration
  path to attach the hook to the already registered scalar row.

No field is added to ``infr_quant`` for this migration. Future per-cell options
use explicit parameter records or a versioned extension, not another overloaded
field in the quantization record.

Weight layout lifecycle (A2.4)
------------------------------

The packed layout is data, not a hidden caller convention:

- ``infr_blob_graph_open`` maps slot flag bit 1 to
  ``infr_blob_slot.weight_layout``; ``infr_blob_graph_build`` and
  ``infr_blob_graph_build_plan`` copy it to
  ``infr_graph_slot.quant.weight_layout``. The plan report excludes already
  tiled payloads from ``prepack_bytes`` while row-major eligible F32 conv2d
  filters still report their one-time prepack bytes.
- ``infr_conv2d_f32`` accepts a ``K_MAJOR_TILE4`` filter only when the target
  has a packed consumer (the NEON pair/32-bit packed body); otherwise it
  returns ``INFR_ERR_UNSUPPORTED`` instead of reading tiles as rows. Row-major
  filters keep the one-time workspace pack fallback, whose allocation failure
  is visible as ``PACK_WORKSPACE`` in ``infr_conv2d_trace``.
- ``test_package/test/unit/blob_graph_public.cpp`` checks the slot bits through
  plan and graph-slot build, ``graph_conv2d_f32.cpp`` checks the no-consumer
  refusal, and ``kernel_parity_fc_two_windows.cpp`` checks the packed and
  row-major FC arithmetic bit for bit on a NEON build.
- A2.4 closes this end-to-end layout path. Unrelated kernel cells that still
  carry legacy overloaded ``infr_quant`` fields keep their compatibility
  readers until a named parameter record replaces them; they are not a blocker
  for the layout path. Kernel-level scratch/prepack values are not ABI fields:
  workspace and prepack accounting live in the C-02 plan report, while template
  flash/compile costs live in the A6.8 profile budget.

Legacy ``infr_quant`` freeze and migration boundary
---------------------------------------------------

The legacy ``infr_quant`` field set is frozen at the 13 fields recorded in
``contract-surfaces.json``. ``contract_surface_gate.py`` rule C6 fails if a
field is added or removed: new per-cell options must use an explicit
``infr_kernel_params`` record through a v2 hook (or a versioned contract)
instead of widening the overloaded quantization record.

The existing overloaded readers (``channel_count``, ``pixel_count`` and
``weight_layout``) remain readable and tested for compatibility; they are not
silently repurposed. The 4-bit ``group_size`` migration is the first completed
example. A future row migration must add a named parameter struct, its v2
hook, a legacy-equality test and a contract-surface decision before any old
reader is removed; until that migration exists, no deprecation date is
claimed. This keeps the remaining compatibility fields explicit rather than
letting an unstated future migration block the current contract.

Compatibility and migration
---------------------------

- Existing public enum values, ``infr_kernel_desc`` and ``infr_kernel_fn`` are
  unchanged; old registration and direct calls behave as before.
- New structs and function declarations are append-only additions to the
  public C header. Callers that do not know about the v2 channel never see it.
- The 4-bit legacy path remains callable and is covered by the same arithmetic
  as the v2 path; new code should supply ``infr_group_size_params``.
- Maintenance of the capability table follows the matrix: adding a row or
  changing a parameter size requires a matrix edit and regeneration, never a
  hand edit of the generated include.

Evidence and regression radius
------------------------------

- ``test_package/test/unit/kernel_capability.cpp`` covers the declared versus
  implemented flags, dtype/quant and tier refusals, parameter/tolerance
  metadata, explicit-parameter 4-bit dequantize and fully-connected execution
  with legacy equality, malformed parameter records, refusal of explicit
  parameters on a legacy-only row, and conflicting/malformed v2 registration.
- ``registry_gate.py --selftest`` proves a matrix parameter-size mismatch and a
  hand-edited capability table turn red.
- ``contract_surfaces.json`` records ``infr_group_size_params``,
  ``infr_kernel_params``, ``infr_kernel_desc_v2`` and
  ``infr_kernel_capability_info``; ``contract_surface_gate.py`` keeps the
  checklist synchronized.
- The change surface is limited to the kernel header, the contract registry,
  the scalar 4-bit bodies, the heavy runtime handlers, the matrix capability
  metadata and the associated tests. Legacy callers, blob format and graph
  geometry are untouched.
