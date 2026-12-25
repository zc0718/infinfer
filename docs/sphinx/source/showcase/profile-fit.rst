Plan first, flash second: fitting a real decoder to a profile
=============================================================

.. admonition:: Scope of this page

   **Answers:** how a real decoder plan becomes a capacity and budget check, what a
   demand-driven profile sweep compares, and how the minimum feasible slot/node
   envelope is found before flashing.
   **Not here:** decode-with-cache execution, automatic runtime profile selection,
   or a chip-performance claim. For the memory-leg architecture behind the plan, see
   :doc:`../architecture/graph-and-memory`.

**A real F16 decoder checkpoint translates to 289 graph slots and 195 nodes. A
256-slot profile reports a 33-slot deficit; a 512-slot profile fits; a
demand-driven sweep finds the tight feasible envelope at 289 slots / 195 nodes and
checks the plan workspace against the profile arena budget.**

**Where it ran:** ``host`` structural plan/preflight plus the local profile sweep,
with the target ``profile`` KAT chain run under an emulated AArch64 Linux target.
The plan is structural: external weight payloads are declared but not loaded, and
this page makes **no** decode-with-cache, accuracy or chip-timing claim.

.. _fig-profile-fit:

.. figure:: ../../images/ALL_profile_fit.png
   :alt: Feasible region and workspace budget for the decoder plan demand
   :width: 96%

   The left panel plots the translated graph demand (289 slots, 195 nodes) against
   the committed and candidate profile limits; green marks the feasible region,
   red marks a candidate short by one or 33 slots/nodes, and blue marks the
   committed profiles. The right panel compares the bound plan workspace with the
   SoC profile arena budget. The figure does **not** show token generation, a
   physical-board measurement or a runtime profile switch.

One idea
--------

A profile is data, not a runtime guess: it declares graph capacity, a kernel
registry allowance, budgets and feature choices, and the library emits those values
into its build identity. Before either the graph or its legs are allocated, the
plan stage answers the only question that matters for a device: *does this graph
fit this profile, and if not, exactly which capacity is missing?*

The profile sweep turns that question into a search. Given a traceable plan demand
and a candidate slot/node grid, it evaluates the committed profiles, runs the
target profile check for board-backed candidates, applies the profile's budgets,
and records the feasible region, a Pareto frontier, the minimum feasible candidate
and a proposed profile overlay. It writes a recommendation record; it does not edit
``metadata.json`` and it does not select a profile at runtime.

What the plan says
------------------

The real checkpoint is an 8-layer F16 decoder with 90 external weight records
(127,824,384 B declared external payload) and a one-position prompt graph. The
plan report translates the 273-slot / 179-node source graph to **289 slots, 195
nodes and 569 operand entries**. The bound plan workspace is 433,664 B with a
5,252 B state leg; the pre-bind workspace floor includes the payload-less external
slots and is not the bound figure.

.. list-table:: Profile candidates and verdicts
   :header-rows: 1
   :widths: 24 14 12 12 16 22

   * - Candidate
     - Slots × nodes
     - Target KAT
     - Fits
     - Workspace headroom
     - Budget verdict
   * - ``default`` committed
     - 256 × 256
     - SKIP (host-only)
     - No: −33 slots
     - —
     - ``BUDGET_UNSET``
   * - SoC committed
     - 512 × 512
     - PASS
     - Yes
     - 90,624 B
     - ``WITHIN_BUDGET``
   * - Grid boundary
     - 288 × 195
     - PASS
     - No: −1 slot
     - 90,624 B
     - ``WITHIN_BUDGET``
   * - Grid boundary
     - 289 × 194
     - PASS
     - No: −1 node
     - 90,624 B
     - ``WITHIN_BUDGET``
   * - Grid minimum
     - 289 × 195
     - PASS
     - Yes
     - 90,624 B
     - ``WITHIN_BUDGET``

The minimum feasible candidate is the grid boundary **289 × 195**; the two
one-unit-below candidates fail the demand by exactly one slot or one node even
though their target profile check passes. The committed 512 × 512 profile also
fits but leaves 223 slots and 317 nodes of headroom unused for this plan.

.. list-table:: Target and budget measurements
   :header-rows: 1
   :widths: 32 28 40

   * - Field
     - Value
     - Evidence
   * - Plan demand (translated)
     - 289 slots, 195 nodes, 569 edges
     - product plan/preflight over the real container
   * - External weights declared
     - 90 records, 127,824,384 B
     - payload-less external table; not loaded
   * - Bound plan workspace / state
     - 433,664 B / 5,252 B
     - bound plan after external binding and graph init
   * - Arena budget (SoC profile)
     - 524,288 B (headroom 90,624 B)
     - plan workspace compared with the profile arena budget
   * - Target KAT static RAM (512 × 512)
     - 74,352 B, max static frame 3,568 B
     - emulated AArch64 profile KAT; includes chain fixtures
   * - Target KAT static RAM (289 × 195)
     - 57,184 B, max static frame 2,672 B
     - emulated AArch64 profile KAT; includes chain fixtures
   * - Template specialization budget
     - ``REJECT_OR_NARROW``
     - ``if_constexpr`` 1,924 B / 131.75 ms vs 1,916 B / 129 ms

The sweep's proposal is an overlay, not a repository edit: it extends
``soc-aarch64-linux`` with ``INFR_GRAPH_MAX_SLOTS=289`` and
``INFR_GRAPH_MAX_NODES=195`` and resolves to effective hash
``57890506c4110263f079695be6318715284fa7cafc3127229f7cd8bbf12fcc78``. Committing
that candidate and running the ordinary sweep pins its profile identity; the grid
probe itself uses the base profile identity with compile-time capacity defines.

Minimal C/C++ example
---------------------

The device-shaped program asks the compiled profile for its limits and runs the
plan preflight before allocating the graph. The preflight fills the record even
when it refuses the graph, so the caller can print the exact deficit.

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include <stdint.h>
   #include <stdio.h>
   #include "decoder_plan.h"         // xxd -i decoder.infr > decoder_plan.h

   int main(void)
   {
       infr_blob_graph blob{};
       if (infr_blob_graph_open(decoder_infr, decoder_infr_len, &blob) != INFR_OK) {
           return 1;
       }

       infr_runtime_profile profile{};
       if (infr_runtime_limits(&profile) != INFR_OK) {
           return 1;
       }

       infr_plan_preflight preflight{};
       const infr_status status = infr_blob_graph_plan_preflight(&blob, &preflight);
       printf("profile %s: need %u slots / %u nodes; cap %u / %u; deficit %u / %u\r\n",
              profile.profile_id, preflight.plan.slot_count, preflight.plan.node_count,
              preflight.available_slots, preflight.available_nodes,
              preflight.deficit_slots, preflight.deficit_nodes);

       if (status == INFR_ERR_BUFFER_TOO_SMALL) {
           printf("plan does not fit this profile; choose a larger capacity before flashing\r\n");
           return 2;
       }
       if (status != INFR_OK) {
           return 1;
       }
       for (;;) { /* build, bind external weights and initialise the graph */ }
   }

Build, flash, run
-----------------

1. Package the artifact into a C header: ``xxd -i decoder.infr > decoder_plan.h``.
2. Build the sample and the library with the **same effective profile** so the
   header/library identity check passes. For the compact candidate, the profile
   declares 289 slots and 195 nodes; for the committed SoC profile it declares
   512 and 512.

   .. code-block:: sh

      aarch64-linux-gnu-gcc -O2 -std=c11 -I"$INFER_INCLUDE" main.c \
        -L"$INFER_LIB" -linfinfer -lm -o decoder_plan

3. Run on the AArch64 target or under user-mode emulation:

   .. code-block:: sh

      ./decoder_plan

4. Repeat with the 256-slot profile to see the refusal path; the preflight returns
   ``INFR_ERR_BUFFER_TOO_SMALL`` with the exact 33-slot deficit before any graph
   allocation.

What you see
------------

With the 512-slot profile:

.. code-block:: text

   profile soc-aarch64-linux: need 289 slots / 195 nodes; cap 512 / 512; deficit 0 / 0

With the 256-slot profile:

.. code-block:: text

   profile default: need 289 slots / 195 nodes; cap 256 / 256; deficit 33 / 0
   plan does not fit this profile; choose a larger capacity before flashing

What the sweep checks
---------------------

- **Demand provenance:** the demand comes from the committed decoder plan
  summary, which records the product preflight/plan report's translated counts,
  bound workspace and state legs, plus the source hash; a normalised fixture
  also needs a non-empty ``method`` field.
- **Candidate search:** committed profiles and explicit or gridded slot/node
  candidates are evaluated; the first fitting candidate is found by binary first
  fit and the feasible region is the full set of fitting candidates.
- **Budget checks:** flash, static RAM, plan workspace and stack verdicts are
  reported separately; unset budgets are ``BUDGET_UNSET`` rather than silently
  green. The plan workspace check compares 433,664 B against the 524,288 B arena
  budget.
- **Target check:** board-backed candidates run the target ``profile`` KAT chain
  with ``-fstack-usage`` and ELF section measurement; the KAT image includes chain
  fixtures, so those figures are structural evidence, not library-only footprint.
- **Recommendation:** the minimum feasible candidate, Pareto frontier and an
  ``extends``/``defines`` overlay with an effective hash are written to a local
  record. The overlay is **not** auto-applied; no runtime profile auto-selection
  is added.

Honest edge
-----------

- **Structural plan only.** The page proves capacity fit and plan arithmetic, not
  token generation; a separate four-token forward check covers execution.
- **No decode-with-cache claim.** The plan graph has no unrolled KV-cache decode
  step; decode-with-cache remains outside this evidence.
- **No chip timing.** Target KAT ELF sections and stack frames are structural
  measurements, not cycles, throughput or L4/L5 performance.
- **Unset budgets are not green.** ``flash_bytes`` and ``stack_bytes`` are zero
  in the committed SoC profile; the sweep reports ``BUDGET_UNSET`` for them rather
  than claiming a pass.
- **Grid identity caveat.** The capacity-grid probe compiles the base profile
  identity with define overrides; the proposed overlay must be committed and
  re-swept to pin its own identity.
- **No auto-selection or auto-application.** The sweep writes a candidate record
  only; it never edits ``metadata.json`` and the runtime never switches profiles.

Deep dive
---------

- The layered-profile design and ABI/wire boundaries are in
  :doc:`../architecture/graph-and-memory`.
- The memory legs and external-weight lifetime are in
  :doc:`../architecture/graph-and-memory`.
- How to read structural measurements without turning them into silicon claims
  is in :doc:`../guides/verify-measure-claim`.
