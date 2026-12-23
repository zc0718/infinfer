Plan stage and plan report (ADR-E1)
===================================

.. admonition:: Scope of this page

   **Answers:** the accepted explicit Plan stage between an opened image and
   ``infr_graph_*``, the public options/report shape it needs, the fields the report must
   expose, and the existing call sites that must stay unchanged.
   **Not here:** the implementation of individual passes, changes to the ``.infr`` wire
   format, or runtime slot allocation and external-weight binding; later passes stay in
   A1.3+ and binding stays in C-02.

   **Status:** accepted 2026-12-21 (owner delegated ADR closure to the agent). A1.2
   implements the P0 report skeleton, A1.3.1 adds the P1 liveness/reuse report, A1.3.2
   adds opt-in EVAL runtime workspace reuse, A1.4.1 adds opt-in P2 reachability DCE
   reporting, A1.4.2 adds opt-in P3 fusion-decision reporting, A1.4.3 adds the
   DCE-aware emitter ``infr_blob_graph_build_plan`` whose P2 tables and report counts
   agree, A1.4.4 adds bounded atomic constant folding with
   ``infr_blob_graph_constants_plan``, A1.5 adds report-only P4 vendor/fallback
   decisions for the bounded F32 add/mul cell, and A1.6 adds ``plan_gate.py`` to keep
   the API, implementation, evidence tests and docs together; the legacy plan/build
   APIs remain unchanged.

Decision
--------

Add an **optional, deterministic Plan stage** between a validated ``.infr`` image (or a
future IR) and the existing graph tables consumed by ``infr_graph_init``. The stage is
not a new container and does not change the ``.infr`` wire format or the ``infr_graph_slot``
/ ``infr_graph_node`` layouts.

The existing ``infr_blob_graph_plan``, ``infr_blob_graph_plan_preflight``,
``infr_blob_graph_build``, ``infr_blob_graph_to_runtime`` and
``infr_blob_graph_constants`` entry points remain valid. Their default path is the P0
``canonicalize`` pass: for every existing fixture it must produce the same slot table,
node table, operand order and parameter bytes as before. New passes are opt-in through
an explicit options mask until their benefit is measured and their defaults are agreed.

The Plan stage is caller-owned and deterministic:

- no hidden heap allocation, no background thread and no pointer values in serialized
  plan data;
- table order follows record order, so the same input and options produce the same
  counts, parameter bytes and report values on every run;
- every reported size is a quantity a caller can reconcile with the existing
  ``infr_*_used()`` and ``infr_graph_slot_data()`` APIs where those exist;
- a ``.infr`` v8 plan hint is advisory. It may be compared with the graph-derived plan
  report, but it never supplies counts, layouts, allocations or execution decisions
  without checking the graph.

Public shape (C11, accepted)
----------------------------

The record layout rule is the same as the rest of the public headers: append new fields
after the existing ones and carry ``struct_size`` / ``version`` where a record can grow.

``infr_plan_options``:

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Field
     - Type
     - Meaning
   * - ``struct_size``
     - ``uint32_t``
     - Size of the options record; zero means the legacy default.
   * - ``version``
     - ``uint32_t``
     - Options contract version.
   * - ``pass_mask``
     - ``uint32_t``
     - Requested pass bits; P0 ``canonicalize`` is always set and cannot be disabled.
   * - ``flags``
     - ``uint32_t``
     - Reserved for future strictness flags; unknown bits are refused.
   * - ``decision_capacity``
     - ``uint32_t``
     - Number of caller-provided ``infr_plan_decision`` records available.

Pass bits:

.. list-table::
   :header-rows: 1
   :widths: 22 42 36

   * - Bit
     - Pass
     - Default
   * - ``INFR_PLAN_PASS_P0_CANONICALIZE``
     - Fix current translation: activation lowering, aliases, parameter/scale expansion,
       deterministic table order.
     - Always on; output is byte-identical to the existing API path.
   * - ``INFR_PLAN_PASS_P1_LIVENESS_REUSE``
     - Liveness intervals and non-overlapping buffer reuse for EVAL; activation lifetime
       for GRAD/STEP.
     - Opt-in after a measured baseline.
   * - ``INFR_PLAN_PASS_P2_DCE_FOLD``
     - Unreachable-node removal and bounded constant folding with a budget. A1.4.1
       implements reachability DCE reporting, A1.4.3 makes P2 report and emitter omit
       unreachable records, and A1.4.4 folds bounded constant-input F32 ReLU records.
     - Opt-in; disabled in training unless explicitly requested.
   * - ``INFR_PLAN_PASS_P3_FUSE_DECISION``
     - Decide whether a fused kernel is actually available; otherwise keep the lowered
       chain. A1.4.2 records one ``KEEP_LOWERED`` decision per activation-bearing
       record; the runtime exposes no fused activation path yet.
     - Opt-in; no benefit means no change.
   * - ``INFR_PLAN_PASS_P4_VENDOR``
     - Query backend capability and record vendor/prepare/fallback choices. A1.5 records
       report-only ``VENDOR``/``SCALAR_FALLBACK`` decisions for the bounded F32
       ``add``/``mul`` cell; prepack and scratch bytes remain zero for this slice.
     - Opt-in; default policy keeps the current tier preference and tables unchanged.

``infr_plan_report`` counters and decisions:

.. list-table::
   :header-rows: 1
   :widths: 26 16 58

   * - Field
     - Type
     - Meaning / source
   * - ``struct_size``, ``version``
     - ``uint32_t``
     - Record size and report contract version.
   * - ``pass_mask``
     - ``uint32_t``
     - Passes actually applied; may be smaller than requested when a dependency is absent.
   * - ``slot_count``, ``node_count``, ``edge_count``
     - ``uint32_t``
     - Emitted table extents, including lowering nodes; under P2 these are post-DCE
       extents.
   * - ``param_bytes``
     - ``uint32_t``
     - Inline typed parameters and channel-table copies written by ``build``.
   * - ``external_count``, ``external_bytes``
     - ``uint32_t``, ``uint64_t``
     - Declared v8 external-weight records and their total declared payload length; zero
       for inline-only images. Binding to runtime slots stays C-02.
   * - ``prepack_bytes``
     - ``uint32_t``
     - Caller-owned prepacked weight bytes expected by the selected plan; zero when the
       current fallback path reassembles weights.
   * - ``state_floor``, ``state_peak``
     - ``uint32_t``
     - Persistent-leg lower bound and planned peak; equal when no reuse applies.
   * - ``workspace_floor``, ``workspace_peak``
     - ``uint32_t``
     - Workspace (or activation) lower bound and planned peak; the gap is the measured
       reuse effect.
   * - ``scratch_peak``
     - ``uint32_t``
     - Forward scratch the selected plan must reserve beyond the slot table.
   * - ``reused_slot_count``, ``alias_count``
     - ``uint32_t``
     - Slots sharing a non-overlapping buffer and view aliases preserved in the plan.
   * - ``dropped_node_count``
     - ``uint32_t``
     - Translated nodes removed by a reachability/folding pass; P2 report and emitter
       agree; zero under P0.
   * - ``decision_count``
     - ``uint32_t``
     - Number of stable ``infr_plan_decision`` records written; under P2 decisions cover
       surviving records only.
   * - ``hint_state``, ``hint_mismatch_mask``
     - ``uint32_t``, ``uint32_t``
     - Whether a v8 ``INFRPLAN`` hint was present and which graph-derived counts it
       disagreed with (slot, node, workspace); a mismatch is reported, not trusted.

``infr_plan_decision`` records are fixed-size, pointer-free entries written in node/id
order: ``pass``, ``node_index``, ``choice``, ``detail``. P3 decisions precede P4
decisions; both use the blob record index as ``node_index``. A P4 ``VENDOR`` decision
uses ``detail`` bit 0 for descriptor thread-pool eligibility and fallback detail is zero.
A caller that passes no decision array still receives the aggregate report; a short
array fills up to capacity and reports the total ``decision_count`` so it can retry.

The query entry point is ``infr_blob_graph_plan_report`` with the opened blob, options,
a caller-owned report pointer and optional decision array. The table emitter is
``infr_blob_graph_build_plan``: with P0 or absent options it writes the same tables as
``infr_blob_graph_build``; with P2 it omits unreachable records and bounded-folded
constant ReLU records, so callers allocate capacities from a P2 report with the same
options. Folded outputs become parameter slots; pair the emitter with
``infr_blob_graph_constants_plan`` using the same options. Its options/translation status
matches the report, and ``decision_capacity`` is ignored because this entry point writes
no decision records.

Plan hint and external-weight boundary
--------------------------------------

The v8 ``INFRPLAN`` hint and the external-weight table are already validated by the
container readers (see :doc:`adr-e3-v8-external-weights`). In the Plan stage:

- The graph-derived counts are always computed first. The hint is read only to fill
  ``hint_state`` and ``hint_mismatch_mask``; it never bypasses the graph walk.
- A legacy, empty or unknown-schema plan hint keeps ``hint_state == NONE`` and does not
  fail the plan; malformed plan-hint data was already refused when the graph was opened.
- ``external_count`` / ``external_bytes`` describe the declaration only. The Plan stage
  does not copy, verify or bind caller memory. C-02 owns the binding decision, the
  zero-copy/copy-cost choice and the runtime-slot API.
- No plan pass may silently turn an external-weight slot into an inline copy; if a caller
  requests execution without the required external memory, the binding step must refuse
  with a named gap rather than plan a different model.

Compatibility invariants
------------------------

- P0 canonicalize output is byte-identical to the current ``infr_blob_graph_plan`` /
  ``build`` path for all committed v2..v8 fixtures; existing tests require zero edits.
- ``infr_graph_slot`` and ``infr_graph_node`` keep their current layout in A1. Any future
  view/data-source extension is additive and owns its own compatibility note.
- ``reshape`` remains the only existing alias mechanism; a reuse pass must respect it,
  never reuse across overlapping lifetimes, and never share a persistent or parameter slot
  with a non-persistent slot.
- ``GRAD``/``STEP`` reverse order, ``infr_state_seal``, ``persistent`` slots, and the
    workspace, activation and state leg split keep their current semantics; reuse is EVAL-first.
- No hidden heap, no background thread, no vendor type in public headers, and no
  shape/stride in kernel signatures (INV-1, INV-3, INV-5).

Call-site inventory
-------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Call site
     - Role and migration boundary
   * - ``src/format/blob_graph.cpp``: ``translate_blob_plan``,
       ``walk_translation``, ``infr_blob_graph_plan``
     - P0 canonicalize reference. The new report must reuse this walk and prove identical
       counts/bytes; old functions remain unchanged.
   * - ``src/format/blob_graph.cpp``: ``infr_blob_graph_plan_preflight``
     - Calls the existing plan walk and reports slot/node deficits. Report fields are
       additive; deficit semantics stay unchanged.
   * - ``src/format/blob_graph.cpp``: ``infr_blob_graph_build``,
       ``infr_blob_graph_build_plan``, ``infr_blob_graph_to_runtime``,
       ``infr_blob_graph_constants``
     - Current emitter and constant-copy path. P0 leaves them byte-identical;
       ``infr_blob_graph_build_plan`` is the opt-in P0/P2 emitter sharing the live-filtered
       translation walk with the report.
   * - ``src/runtime/graph_exec.cpp``: ``infr_graph_init``,
       ``reshape_source_of``, ``infr_graph_forward``/``backward``/``step``,
       ``infr_graph_slot_data``
     - Allocation, alias and execution semantics. Liveness/reuse must be checked against
       these functions; ``infr_graph_slot_data`` is the reconciliation probe for report
       sizes.
   * - ``api/python_bindings.cpp``: blob plan/build/constants wrapper
     - Calls ``infr_blob_graph_plan``, ``build``, ``constants`` and ``infr_graph_init``.
       It keeps compiling and behaving unchanged; exposing the new report is optional and
       follows the C API.
   * - ``test_package/test/unit``: ``graph_blob_bridge.cpp``, ``graph_blob_public.cpp``,
       ``graph_init_guards.cpp``, budget/train/adaptation tests
     - Existing regression surface: P0 requires zero edits. New report, determinism,
       hint-mismatch and sentinel/reuse tests belong to A1.2/A1.6.
   * - ``docs/sphinx/source/architecture/graph-and-memory.rst`` and this ADR
     - Must be updated together when a reuse default changes; no page may claim buffer
       reuse before an implemented pass is measured.

Verification and red proofs (A1.2+)
-----------------------------------

1. Every committed v2..v8 fixture produces byte-identical tables and parameter bytes
   through P0 and through the existing API path; repeated runs are deterministic.
2. ``infr_plan_report`` floor/peak counts reconcile with
   ``infr_workspace_used`` / ``infr_activation_used`` / ``infr_state_used`` and
   ``infr_graph_slot_data`` in the graph tests.
3. A non-overlapping chain achieves ``workspace_peak < workspace_floor`` only when reuse
   is enabled; corrupting the lifetime check or reusing an overlapping slot must turn the
   sentinel/ASan test red.
4. A crafted v8 container whose ``INFRPLAN`` hint lies about slot/node/workspace counts
   yields ``hint_state == MISMATCH`` with the exact mask bit and leaves the emitted tables
   unchanged; removing an external weight declaration must not silently fall back to an
   inline plan.
5. Existing contract-surface, docs and claim gates stay green; new public fields and
   functions are registered in the same change.

A1.2 implementation notes
-------------------------

A1.2 implements the P0 report skeleton in ``src/format/blob_graph.cpp``:

- ``infr_blob_graph_plan_report`` validates options/report records, invokes the existing
  canonical translation and writes the report. P0, P1, P2 (A1.4.1), P3 (A1.4.2) and P4
  (A1.5) are accepted; any requested pass outside P0|P1|P2|P3|P4 returns
  ``INFR_ERR_UNSUPPORTED``.
- P0 leaves ``scratch_peak``, ``reused_slot_count``, ``alias_count`` and
  ``dropped_node_count`` at zero; ``state_peak == state_floor`` and
  ``workspace_peak == workspace_floor``. ``prepack_bytes`` reports the sum of
  row-major F32 unquantized conv2d filter bytes whose shapes satisfy the tile4
  multiples (C-02.4), and is zero when none are eligible or all are already tiled.
- A1.3.1 implements P1 liveness arithmetic at the report level: read/write intervals over
  translated nodes feed a deterministic strict-non-overlap lane packer, filling
  ``reused_slot_count`` and ``workspace_peak``. A slot may reuse a lane only when the old
  interval ends before the new one begins; parameters and persistent slots stay on the
  state leg. The tracker stores each slot lifetime in four bytes (16-bit workspace bytes
  in 4-byte units plus 8-bit first/last node indices) with bitsets for membership, so its
  stack frame fits the per-TU budget; graphs beyond its bounds (96 slots, 254 translated
  nodes, a workspace slot above 262140 bytes, or a ``reshape`` view) fall back to
  ``reused_slot_count == 0`` and ``workspace_peak == workspace_floor`` without failing.
  A1.3.2 consumes the same bounds for runtime allocation.
- ``infr_blob_graph`` appends the borrowed ``image`` / ``image_len`` / ``container``
  origin fields so the report can reopen container metadata while the caller's image is
  alive. A bare graph reports zero external records and ``INFR_PLAN_HINT_NONE``.
- External-weight declarations are counted and summed through the container reader; a
  malformed optional table returns that reader's refusal status. Plan hints are compared
  only after the graph walk: matching counts set ``INFR_PLAN_HINT_MATCH``; otherwise the
  exact mismatch bits are set.
- The legacy ``infr_blob_graph_plan`` / ``preflight`` / ``build`` / ``to_runtime`` /
  ``constants`` APIs and output bytes are unchanged.

A1.3.2 runtime workspace reuse notes
------------------------------------

A1.3.2 adds an opt-in runtime consumer for the P1 lane plan:

- ``include/infinfer/runtime/graph_exec.h`` adds ``infr_graph_init_flags`` with
  ``INFR_GRAPH_INIT_REUSE_WORKSPACE = 1`` and ``infr_graph_init_ex``. Passing flags 0 is
  identical to ``infr_graph_init``; unknown flags and reuse requests under ``GRAD`` or
  ``STEP`` return ``INFR_ERR_UNSUPPORTED``.
- ``src/runtime/graph_exec.cpp`` tracks EVAL workspace-slot lifetimes with the same
  strict non-overlap rule (a lane is reusable only when the previous lifetime ends
  strictly before the next begins), allocates each lane once through
  ``infr_workspace_alloc`` and assigns the shared buffer to each member slot. Parameter
  and persistent slots stay outside reuse, and ``reshape`` views keep their existing
  behavior.
- The bounded tracker accepts up to 96 slots, 254 translated nodes, and 262140 bytes
  per workspace slot; larger graphs, graphs with a larger workspace slot, or graphs
  containing a ``reshape`` view fall back to sequential allocation and still succeed.
  ``src/format/blob_graph.cpp`` uses the same bounds so the P1 report and runtime
  fallback point stay aligned.
- A caller can reconcile ``infr_workspace_used`` with the P1 report's
  ``workspace_peak`` (and ``infr_graph_slot_data`` with the shared lane addresses).

A1.4.1 P2 reachability DCE notes
--------------------------------

A1.4.1 adds the report-side P2 analysis; A1.4.3 extends the same liveness result to the
emitter without changing the legacy P0 path:

- ``src/format/blob_graph.cpp`` implements a bounded reachability analysis over the raw
  blob records: slots consumed by ``output`` declaration nodes are the roots, and one
  reverse record-order walk marks each live node and propagates need to its inputs.
  Declaration records (``input``/``output``) are retained; only unreachable computation
  records contribute to ``dropped_node_count``. The count includes the activation-lowering
  chain each record would emit (for example a fused producer with ReLU contributes two
  nodes), so it matches the translated plan's node units.
- The live bitset filters the translation walk used by both the report and
  ``infr_blob_graph_build_plan``. P2 ``slot_count``/``node_count``/``edge_count`` are
  therefore post-DCE extents, and ``dropped_node_count`` equals the translated node
  reduction; P1 liveness plans over the same post-DCE tables.
- If there is no ``output`` declaration, the analysis cannot establish roots and the P2
  path falls back to the full translated plan with ``dropped_node_count == 0``; malformed
  records still return the translation/validation refusal status. The legacy P0 plan and
  build APIs remain unchanged.
- A1.4.4 adds the bounded constant-folding slice of P2 (see below). P3 is handled by
  A1.4.2; A1.5 adds the report-only P4 vendor decision slice.

A1.4.2 P3 fusion-decision notes
-------------------------------

A1.4.2 fills the previously unused decision-array contract for the fusion pass:

- ``infr_plan_decision_choice`` adds the stable choice codes used in
  ``infr_plan_decision.choice`` (``KEEP_LOWERED`` is the P3 result today).
- When P3 is requested, ``infr_blob_graph_plan_report`` walks blob records in order and,
  for each record whose activation is not ``none``, writes a decision with
  ``pass = P3_FUSE_DECISION``, ``node_index = blob record index``,
  ``choice = KEEP_LOWERED`` and ``detail = 0``. A short caller array receives the first
  ``decision_capacity`` records while ``decision_count`` reports the total; an absent
  array with capacity zero still reports the count and remains valid.
- The runtime graph node has no activation field and no fused activation handler or
  capability is exposed, so the translated lowered chain is retained and
  ``slot_count``/``node_count``/``edge_count`` stay unchanged. If a future capability
  exposes a fused execution path, the choice can move off ``KEEP_LOWERED`` without
  changing the record shape.
- P3 decisions are deterministic in blob record order. P4 decisions append after P3
  and are deterministic too (see A1.5).

A1.4.3 DCE-aware emitter notes
------------------------------

A1.4.3 gives the P2 liveness analysis a real consumer:

- ``include/infinfer/format/blob_graph.h`` declares ``infr_blob_graph_build_plan`` with
  the same buffer/alignment contract as ``infr_blob_graph_build`` plus the optional
  ``infr_plan_options`` record. Its docs state that P0/absent options reproduce the
  legacy tables, P2 requires capacities from the matching P2 report, P1/P3/P4 do not
  change table extents and ``decision_capacity`` is ignored.
- The report and emitter both run the live-filtered translation walk; P3 report decisions
  skip dead records, and the emitted slot/node/edge/parameter cursors are checked against
  the report before success is returned.
- The reachability scan reads raw records without copying the full ``infr_blob_node``
  into its frame, keeping the TU's static stack frames under the unchanged gate.
- Public API tests cover P2 report/emitter agreement and forward output, P0 equivalence
  with the legacy plan, short-buffer/invalid-option refusal, and parameter-buffer
  alignment.

A1.4.4 bounded constant-folding notes
-------------------------------------

A1.4.4 adds an atomic, bounded fold under P2 without changing the wire format or
runtime kernel ABI:

- Candidate records are live single-node F32 ``activation``/``relu`` records (one input,
  one output) whose input is an image constant slot (F32, unquantized, payload length
  ``elements * 4``) or an earlier folded output, whose output is a non-constant F32 slot
  of the same shape, and whose input/output slot ids fit the packed fold table.
- The budget is at most 4 folded records, 64 elements per record and 128 elements total.
  If any eligible candidate exceeds a bound, folding is disabled for the entire graph
  (the DCE result is kept and the original tables are emitted).
- Folded outputs become parameter slots on the state leg; ``infr_blob_graph_constants_plan``
  writes their values in record order using the same ``x > 0 ? x : 0`` F32 rule as the
  scalar relu kernel, then fills lowering-synthesized constants over the retained records.
  ``infr_blob_graph_constants`` stays the P0/legacy pair; callers must pass the same
  options to the plan emitter and the plan-aware constants fill.
- Tests compare folded P0/P2 outputs bit-for-bit, cover a two-record chain, exercise the
  budget fallback and verify DCE keeps lowering constants aligned when dead records
  precede live ones.

A1.5 P4 vendor-plan notes
--------------------------

A1.5 adds the first report-only P4 vendor-plan slice without changing the emitted
runtime tables:

- ``infr_blob_graph_plan_report`` and ``infr_blob_graph_constants_plan`` accept
  ``INFR_PLAN_PASS_P4_VENDOR``; ``build_plan`` accepts it through the report and still
  emits the P0 tables. P4 decisions are appended after P3 decisions in live blob record
  order; input/output declarations are skipped.
- The bounded first cell is unquantized F32 ``add``/``mul``. For each live computation
  record with that op and an F32 unquantized first input, the plan constructs the public
  ``infr_backend_query`` and asks each vendor descriptor (in static table order) through
  ``infr_backend_descriptor_query``. The first descriptor returning ``INFR_OK`` records
  ``VENDOR``; unsupported or not-implemented answers fall through to another descriptor
  and finally record ``SCALAR_FALLBACK``. Other ops or non-F32 records record fallback.
- For ``VENDOR``, ``decision.detail`` bit 0 is the descriptor's ``uses_threads``
  (fallback detail is zero). The add/mul cell has no weight prepack or scratch requirement,
  so it adds nothing to ``prepack_bytes`` or ``scratch_peak``; conv2d prepack accounting
  is independent of P4; unknown query errors are returned rather than hidden. No runtime
  execution policy changes.
- Tests cover the capability-query-derived choice, deterministic record order, short
  decision arrays, P4 table extents, forward output after ``build_plan`` and
  ``constants_plan``, and P4 option refusal paths.

A1.6 plan-gate notes
--------------------

A1.6 adds ``.github/project/plan_gate.py`` with two roles:

- The check mode validates G1 public declarations (three entry points, all pass and
  choice enums, report counters), G2 implementation definitions and shared
  liveness/P4 capability-query references, G3 named deterministic/reconciliation and
  P0..P4 tests, G4 byte-wise determinism and runtime/report reconciliation tokens in the
  test corpus, and G5 ADR-E1/C API documentation tokens.
- ``--selftest`` builds a minimal clean fixture and one red fixture per rule, proving
  that removing a public symbol, report field, implementation definition, pass
  reference, named test, determinism token, ADR token or C API token fails the gate.
- The gate is wired into ``.github/project/ci.sh`` as part of ``GATES`` and registered
  in ``.github/project/p3-gates.json`` (``plan-stage``); CI runs both the check and its
  self-test.

Decisions recorded (2026-12-21, owner delegated ADR closure to agent)
---------------------------------------------------------------------

1. Accepted the public spelling ``infr_plan_options`` / ``infr_plan_report`` /
   ``infr_plan_decision`` and the ``infr_blob_graph_plan_report`` entry point.
2. Accepted P0 as the only default pass; P1 is opt-in, implemented at the report level
   in A1.3.1 and as opt-in EVAL runtime reuse in A1.3.2; P2 is opt-in, A1.4.1
   implements its reachability DCE report, A1.4.3 consumes it in
   ``infr_blob_graph_build_plan`` and A1.4.4 adds bounded constant folding; P3 is
   opt-in and A1.4.2 records its lowered-chain decisions; P4 is opt-in and A1.5
   records report-only vendor/fallback decisions for the bounded add/mul cell; the full
   vendor prepare/prepack/scratch path remains open. Only P1 (runtime workspace reuse)
   and P2 (DCE/bounded constant folding) change execution today: P3 always records
   ``KEEP_LOWERED`` because there is no fused-activation execution path, and P4 never
   changes emitted tables, prepack/scratch bytes or runtime vendor dispatch. The C-01
   entry is therefore a report-and-slice status, not a claim that every pass is an
   executable optimizer; the remaining pass/layout planning work is tracked under
   Sprint V with the same trigger as the full Plan layer.
3. Accepted ``external_count`` / ``external_bytes`` and hint state in the plan report
   while runtime slot binding remains a separate C-02 decision.
4. Approved and implemented A1.2 (Plan skeleton + P0 canonicalize), A1.3.1 (P1
   liveness/reuse report), A1.3.2 (opt-in EVAL runtime workspace reuse), A1.4.1 (P2
   reachability DCE report), A1.4.2 (P3 fusion-decision report), A1.4.3 (DCE-aware
   emitter), A1.4.4 (bounded constant folding), A1.5 (report-only P4 vendor
   decisions) and A1.6 (plan gate); the full prepare/prepack/scratch vendor path and
   C-02 remain open.

C-01 closure boundary
---------------------

The executable slice accepted here is measurable and pinned in tests:

- P1 workspace reuse: a four-slot chain reports ``workspace_floor == 16 B``,
  ``workspace_peak == 12 B`` and ``reused_slot_count == 1``; the runtime
  ``infr_workspace_used`` equals the report peak. The overlapping-branch case
  keeps distinct live buffers at distinct addresses.
- P2 reachability DCE: the two-branch fixture drops three translated nodes
  (``dropped_node_count == 3``) and the P2 emitter's forward output matches P0;
  bounded constant ReLU folding is recorded with its budget fallback.
- P3/P4 report-only decisions: the bounded fixtures produce two P3
  ``KEEP_LOWERED`` decisions and two P4 vendor/fallback decisions while P0 table
  extents and output stay unchanged.

The remaining full fused-activation execution and general layout planning stay
trigger-bound: they need a real fused kernel consumer or a layout-consuming
runtime/vendor path (D-01/D-04). They are not silently implemented by the plan
report and are not claimed as executable optimizers here.

Evidence
--------

- ``test_package/test/unit/blob_graph_public.cpp``: report fields match the old plan and
  are deterministic; invalid options/unopened blobs are refused;
  ``BuildPlanMatchesP0ReportAndRefusesBadStorage`` checks P0 build-plan counts against the
  legacy plan and refuses short parameter buffers and a misaligned parameter pointer.
- ``test_package/test/unit/container_description.cpp``: external-weight counts, plan-hint
  match/mismatch/none, malformed table refusal and bare graph behavior.
- ``test_package/test/unit/graph_blob_bridge.cpp``: P1 lane packing reports
  ``workspace_peak < workspace_floor`` and ``reused_slot_count == 1`` on a four-slot
  chain; P0 keeps peak equal to floor. ``RuntimeReuseMatchesP1WorkspacePeak`` initializes
  the same graph with ``infr_graph_init_ex(..., INFR_GRAPH_INIT_REUSE_WORKSPACE)`` and
  checks ``infr_workspace_used == report.workspace_peak`` (12 bytes), shared slot
  addresses, distinct overlapping addresses, forward output, legacy tight-buffer
  refusal, unknown-flag refusal and GRAD refusal.
  ``RuntimeReuseKeepsOverlappingWorkspaceSlotsDistinct`` runs a two-branch add graph,
  keeps overlapping slots at distinct addresses and checks the combined output;
  ``RuntimeReuseFallsBackBeyondBoundedTracker`` uses 97 slots to verify that both the P1
  report and runtime fall back to ``workspace_peak == workspace_floor`` (388 bytes) and
  that ``infr_workspace_used`` matches.
- ``test_package/test/unit/graph_blob_bridge.cpp``: ``PlanReportP2DropsUnreachableTranslatedNodes``
  builds a two-branch graph and checks P0 ``dropped_node_count == 0`` while P2 reports
  post-DCE extents (5 slots / 4 nodes / 5 edges) and three dropped translated nodes (a
  fused add+ReLU pair plus a dead activation), builds the P2 graph with
  ``infr_blob_graph_build_plan`` and checks its forward output, and refuses short buffers,
  malformed options and an unknown pass bit.
- ``test_package/test/unit/graph_blob_bridge.cpp``:
  ``PlanReportP3RecordsLoweredFusionDecisions`` checks two activation-bearing records
  produce P3 ``KEEP_LOWERED`` decisions in record order, that a capacity-one array is
  partially filled while ``decision_count`` reports both, and that a null array with
  capacity zero is valid.
- ``.github/project/plan_gate.py``: G1..G5 contract/evidence/doc checks and nine red
  fixtures in ``--selftest``; registered as ``plan-stage`` in ``p3-gates.json`` and
  executed twice by ``ci.sh`` (check and self-test).
- ``test_package/test/unit/graph_blob_bridge.cpp``:
  ``PlanReportP4RecordsVendorDecisionAndKeepsTables`` checks capability-query-derived
  ``VENDOR``/``SCALAR_FALLBACK`` choices, thread detail, deterministic decisions, short
  decision arrays, unchanged P0/P4 table extents and forward output through
  ``build_plan`` and ``constants_plan``.
- ``test_package/test/unit/graph_blob_bridge.cpp``:
  ``PlanReportP2FoldsConstantReluWithBudget`` checks the P0/P2 extents and state/workspace
  floors, bit-identical folded forward output, the two-record chain, the all-or-nothing
  budget fallback and ``constants_plan`` option refusal;
  ``PlanBuildDceKeepsLoweringConstantsAligned`` checks DCE with dead and live
  hard-sigmoid lowerings produces bit-identical forward output after
  ``infr_blob_graph_constants_plan``.
- ``conan create . -s build_type=Debug --build=missing`` -> 797/797 passed;
  ``gates.py all`` 3/3; ``bash .github/project/ci.sh`` rc=0; coverage lines 91.3% /
  functions 98.9% / branches 70.0%; ``stack_gate.py`` OK with the plan-report frame at
  1840 B and 6664 B total static frames for ``blob_graph.cpp`` (limits 4096 B per
  function / 7168 B per TU).
