Layered profiles, capacity and ABI/wire boundaries (ADR-E6)
===========================================================

.. admonition:: Scope of this page

   **Answers:** how non-wire capacities and budgets are selected through
   explicit layered profiles, how the kernel registry is sized from the
   matrix, how runtime code reports the effective profile, and which limits
   remain versioned ABI or wire constants instead of profile knobs.
   **Not here:** target wall-clock or chip-performance claims, the profile
   sweep's measurement results, or the future control-flow/dynamic-shape
   extension boundary (see :doc:`model-structure-extensions`).

.. note::

   **Status:** accepted 2026-12-23 (owner decision D-10; profile closure
   delegated to the agent).

Problem and choice
------------------

The old capacity locations had two different failure modes: graph slots and
nodes were fixed defaults not wired into any build option, while the kernel
registry selected 96/80/64 rows by compiler macros and left only one spare row
on a 64-row bare-metal configuration. Raising an assertion would only move the
cliff to the next chip.

The accepted mechanism is a **layered profile data model** plus
matrix-derived registry sizing:

- ``metadata.json`` is the single source for ``default_build_profile`` and
  ``build_profiles``. Each profile has a schema version, an optional
  ``extends`` parent, ``defines`` for non-wire capacities and generic build
  fields (``cflags``, ``cxxflags``, ``cmake_variables``), and project
  ``metadata`` containing references, feature choices, budgets and plan
  options.
- A profile references existing board and toolchain records through
  ``metadata.refs`` (``qa/boards/*.json`` and ``toolchains.json``) instead of
  copying their facts. The profile owns only the facts that belong to the
  profile: graph capacity, extra kernel rows, arena/stack/flash budgets and
  feature selection.
- Inheritance is deterministic. Mappings merge recursively, compiler flags
  append, later scalar and list values replace earlier ones, and an explicit
  null clears an optional value. Cycles, unknown keys, wrong types, non-positive
  capacities and unknown references are rejected by ``profile_gate.py``.
- The resolved effective object carries a content-addressed
  ``effective_sha256``. ``profile_gate.py --dump-effective`` prints it,
  ``--emit-header`` emits the build configuration header, and
  ``--emit-runtime-table`` emits the runtime table
  (``src/runtime/profile_table_generated.inc``) from the same effective data.
  There is no second hand-maintained table of profile values.
- The committed ``default`` profile keeps the historical 256-slot/256-node
  compatibility; smaller profiles such as ``cortex-m23-32k`` and
  ``cortex-m4-qemu`` override only the limits and budgets they need.
- ``metadata.budgets`` also carries the build-side template policy:
  ``template_flash_bytes`` and ``template_compile_ms``. They are non-negative
  integers inherited like the runtime budgets; ``profile_gate.py --emit-header``
  exposes them as ``INFR_PROFILE_TEMPLATE_FLASH_BYTES`` and
  ``INFR_PROFILE_TEMPLATE_COMPILE_MS``. They are compile-time policy values,
  not new runtime allocations, so the ``infr_runtime_profile`` layout is
  unchanged.

Kernel registry sizing
----------------------

``src/kernel/contract.c`` no longer selects a capacity from architecture
macros. ``registry_gate.py`` counts the matrix rows per tier and generates
``src/kernel/registry_capacity_generated.inc``; the table capacity is the sum
of the compiled tiers' rows plus the optional
``INFR_KERNEL_REGISTRY_EXTRA_ROWS`` profile knob. Adding a matrix row therefore
grows the generated capacity automatically, and a profile override is a data
check ("needs N rows, profile allows M") rather than a global assertion about
future chips.

Runtime query and preflight
---------------------------

``include/infinfer/runtime/profile.h`` exposes ``infr_runtime_limits`` with the
profile identifier, effective hash, graph limits, kernel registry capacity,
rank and feature view. ``infr_graph_init`` checks that the header compiled into
the caller and the library's generated runtime profile agree, so mixing two
profiles fails at initialization instead of corrupting a layout.

``infr_plan_preflight`` and ``infr_blob_graph_plan_preflight`` compare a
graph's required slot/node counts with the compiled profile before allocation.
The refusal names the required and available counts and maps to
``INFR_ERR_BUFFER_TOO_SMALL``; callers do not discover a short profile after a
partial allocation. The plan report and runtime limits use the same generated
values.

Versioned limits stay out of profiles
-------------------------------------

Profiles may change only non-wire capacities and budgets. The following remain
versioned ABI or wire facts and are reserved by the profile gate against
being redefined through a profile:

- ``INFR_TENSOR_MAX_RANK``, blob dimension, reference, parameter, name and
  container-section limits;
- handler, runtime-profile and plan-preflight record versions;
- wire format and container layout constants owned by ``format.yml``.

Changing any of these is a new ABI or wire version, not a profile override.
The default profile and the runtime query surface keep the existing
``infr_graph_slot``/``infr_graph_node`` layouts and heap-free core: profile
budgets are caller-owned capacity declarations, not allocations performed by
the library.

Machine sweep and evidence
--------------------------

The profile sweep is a local heavy check declared in
``toolchains.json``: it builds a profile with the target toolchain, runs the
target KAT chain, reads the resulting ELF section sizes and writes a
recommendation record without editing repository data. It is intentionally
kept out of CI because CI lacks the house cross toolchains and emulators.
``profile_gate.py`` checks the committed profiles, inheritance, effective hash
and generated header/table; ``runtime_profile.cpp``,
``graph_init_guards.cpp`` and ``graph_blob_bridge.cpp`` exercise runtime
limits, profile mismatch refusal, rollback and short-profile preflight; the
default host build preserves the 256/256 behavior.

A6.8 folds the A2.5 specialization measurement
(``.github/project/qa/measure/a2_5_dtype_specialization.json``) into
``profile_sweep.py``. Each sweep record includes a ``template_specialization``
object with the measured ``generic``/``if_constexpr``/``split`` variants, the
effective template budget, named ``over_budget`` reasons and a
``WITHIN_BUDGET`` / ``REJECT_OR_NARROW`` / ``BUDGET_UNSET`` /
``NO_MEASUREMENT`` verdict. The committed default budget uses the shipped
``split`` baseline (1916 B, 129 ms); the measured ``if_constexpr`` candidate
(1924 B, 131.75 ms) is therefore reported as ``REJECT_OR_NARROW`` rather than
silently promoted. ``profile_sweep.py --selftest`` proves the rejection,
acceptance, unset-budget and missing-record verdicts can all be distinguished.

Compatibility and regression radius
-----------------------------------

Existing callers that do not select a profile receive the default profile and
retain the old graph capacity. The change surface is the metadata schema,
build-profile wiring, profile generator, registry capacity generator, runtime
profile table and preflight API plus their tests and gate selftests. Blob
wire layout, kernel signatures, vendor contracts and the default scalar tier
are unchanged.
