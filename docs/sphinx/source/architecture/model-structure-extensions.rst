Model structure extension boundary (ADR-E8)
============================================

.. admonition:: Scope of this page

   **Answers:** which parts of ``infinfer``'s graph model are stable, how an unknown
   model feature, operator, dtype or backend requirement is represented and refused, and
   what a future control-flow, subgraph or dynamic-shape model would have to version.
   **Not here:** an implementation of control flow, subgraphs or dynamic shapes; the
   current operator and dtype tables; or performance claims for future extensions.

Decision
--------

The flat, topologically ordered DAG in ``infr_graph`` is the stable L1 execution core.
Future model structures are not packed into the existing ``params[4]`` slots or added as
silent fields to an existing GRAPH record. They use a versioned GRAPH or extension
section, declared requirements in ``INFRMETA``, and — when they need new planning
semantics — an additive ``infr_plan`` / region / subgraph contract.

The current runtime already has the rejection half of that boundary:

- ``INFRMETA`` records can require an operator, dtype, feature, backend or extension with
  a minimum version (``INFR_META_REQUIRE_*``).
- ``infr_container_check_requirements`` returns an ``infr_capability_gap`` naming the
  missing capability, its kind, required version and supported version.
- ``infr_blob_graph_open`` calls that check fail-closed, so an artifact cannot enter
  ``infr_blob_graph_plan`` or execution while a required capability is missing.
- Optional extensions are retained or skipped according to their flags instead of being
  interpreted as if they were part of the flat graph.

Compatibility matrix
--------------------

.. list-table::
   :header-rows: 1
   :widths: 28 22 25 25

   * - Change
     - Representation
     - Compatibility rule
     - What must version
   * - Existing flat graph and v2–v7 artifacts
     - Current ``INFRKAT`` GRAPH and container readers
     - Stay readable; no layout change
     - Nothing; old fixtures must keep passing
   * - New scalar operator
     - Operator manifest entry plus handler/kernel registration
     - Additive; unknown operator named in a capability gap
     - Manifest/generated tables and operator version, not the DAG layout
   * - New scalar dtype or packed weight format
     - Dtype descriptor or extension record; packed formats stay separate from scalar dtype
     - Additive; unknown dtype refused without guessing byte width
     - Descriptor and requirement version; no change to existing ``infr_dtype`` values
   * - New backend capability
     - Backend descriptor and ``INFR_META_REQUIRE_BACKEND``
     - Optional backend may be absent; required backend fails closed with a named gap
     - Descriptor capability version
   * - New node attribute on an existing operator
     - Versioned attribute record with tag, type, length and version
     - Bounded parse; unknown required attribute refused, optional attribute follows its flag
     - Operator attribute schema version
   * - Control flow, subgraph or region
     - New GRAPH version or extension section plus plan region/subgraph contract
     - Old runtime refuses the required feature by name; a capable runtime plans it explicitly
     - GRAPH wire version and additive plan ABI
   * - Dynamic shape
     - Versioned graph/plan record; no shape or stride in L1 kernel signatures
     - Runtime capability query decides support or named refusal
     - GRAPH/plan version and feature requirement
   * - Variable arity or larger rank
     - Additive node/plan record or versioned graph section
     - Existing fixed limits stay versioned; no silent reinterpretation
     - Node/plan ABI or GRAPH version

Rejection and fixture
---------------------

``test_package/test/unit/container_description.cpp`` contains the minimal unknown-feature
fixture: ``UnknownRequiredCapabilitiesAreNamedAndFailClosed`` builds containers whose
``INFRMETA`` requires an unknown feature (``future_ir``), operator, dtype, backend or
required extension, checks that ``infr_container_check_requirements`` names the missing
capability through ``infr_capability_gap``, and checks that ``infr_blob_graph_open``
refuses the artifact before planning. ``ReadsRecordsAndChecksKnownRequirements`` checks
that a known feature and an optional extension are accepted, so the fixture covers both
the fail-closed and the optional-extension sides. A plan caller therefore only sees a
blob after its required capabilities were satisfied; a future structure reaches planning
only through an explicitly supporting runtime.

For non-builtin dtypes and packed weight formats, ``infr_container_extension_find``
decodes the fixed ``INFR_META_EXTENSION`` descriptor payload (kind, element/pack bits,
group semantics, capability name and version) and ``infr_extension_query`` matches it
against an explicit target capability set. An extension-free target reports
``supported_version == 0`` against ``required_version``; a packed format declared as a
scalar dtype is refused by name, so neither can silently reuse one of the built-in
dtype codes.

Triggers
--------

This ADR reserves the extension boundary; it does not implement a future model family. A
new structure is implemented only when a real model and the plan's §6 trigger (D-02/D-03)
require it. The implementation path is a new GRAPH version or extension section, a
capability requirement in ``INFRMETA``, an H-02 handler/plan path, and an additive ABI
only where the public C interface cannot express the new contract. It must not change the
old flat graph layout, put structural data in ``params[4]``, allocate on an MCU core, or
fall back silently when the required capability is absent.
