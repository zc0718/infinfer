Validation safety net and CI truthfulness (ADR-E5)
==================================================

.. admonition:: Scope of this page

   **Answers:** how generated surfaces, claims, public contract changes, skips
   and CI itself are checked so a green run means the thing that was checked is
   the thing that shipped.
   **Not here:** the list of individual performance or model results, the
   workflow trigger policy itself, or heavy-check measurements; those live on
   the evidence pages and in the local heavy-check records.

.. note::

   **Status:** accepted 2026-12-23 (owner decision D-06 confirmed; validation
   closure delegated to the agent).

Decision
--------

Treat every published or generated surface as a claim with a **source, a
reproducible check and a red proof**. The project owns one executable
validation layer instead of relying on the presence of a green CI badge:

- **Generated surfaces self-check their data contract.** Capability, claim,
  gallery and performance pages have a ``--check`` mode and a ``--selftest``
  mode with negative fixtures (missing key, dropped row, stale verdict, bad
  provenance). The capability page uses the same four-part
  ``(op, dtype, quant, tier)`` key as the census, so a row cannot silently
  become "no test named yet". Generated pages publish both ``verdicts`` and
  ``not_claimed`` fields; they never omit the unfavorable half.
- **Claims carry provenance and explicit status.** ``claim-basis.json`` records
  what each claim was measured from. ``claim_gate.py`` and
  ``infr_claims_gate.py`` reject a claim with a missing, stale or unsupported
  gate and reject unsupported performance wording. A heavy check that cannot
  run prints an explicit ``SKIP`` and exits non-zero rather than counting as a
  pass; ``model_block_gate.py`` follows that rule when its host dependencies
  are unavailable. Heavy checks are declared in
  ``.github/project/toolchains.json:heavy_checks`` with their command, required
  profiles and reason for staying out of CI.
- **CI stays cheap and honest.** The template workflow's trigger and commit
  marker model is intentional: the workflow trigger is the master switch and
  the commit marker enables the requested job family. Project gates live in
  ``.github/project/ci.sh`` and run in CI; ``ci_policy_gate.py`` rule Y5
  prevents a declared heavy script from being wired into ``ci.sh`` or a
  workflow. Local-only heavy runs are evidence with a visible status, not CI
  assertions. The project gate script runs every gate together with its own
  ``--selftest`` and the generated documentation surface, so a gate that cannot
  fail is itself caught.
- **Public contract changes are ledgered.** Every public struct field and
  kernel signature change is recorded in
  ``.github/project/contract-surfaces.json`` with a decision identifier and
  regenerated into ``.github/project/CONTRACT-CHECKLIST.md`` by
  ``contract_surface_gate.py``. The gate also rejects shape or stride in a
  kernel signature, so an ABI extension cannot erode the kernel boundary
  unnoticed.
- **Documentation has machine-checkable page contracts.** Sphinx pages carry a
  scope block, English-only content, working ``:doc:`` references, no local
  workspace paths and paired bilingual Doxygen markers. The documentation
  build is part of the release check; generated pages are produced from their
  source data rather than edited as if they were hand-written.

Evidence policy
---------------

Structural measurements (counts, bytes, copies, state legs, workspace floors
and peaks, generated-table digests) are preferred to wall-clock statements.
Timing claims are allowed only at the supported evidence levels, and a heavy
local check that has not run is never described as a CI-verified result. The
measurement gate checks per-op records and their provenance; the report
generators render the same data the gates check.

Compatibility and migration
---------------------------

- Existing gates are extended rather than replaced; the legacy
  ``conan create`` test suite, ``gates.py all`` and the project ``ci.sh`` remain
  the verification entry points.
- Changes to template workflows, scaffold files or workflow triggers are
  outside this ADR and follow the separate scaffold approval rule. Adding a
  project gate requires registering it in the project gate list and providing
  a red selftest.
- A new claim without provenance or a new public ABI field without a contract
  ledger entry is refused by the gate before it reaches the published surface.

Regression radius and evidence
------------------------------

The rule covers the generated documentation scripts, the claim and evidence
manifests, the contract ledger, the project gate registry and the doc gates.
The behavior is evidenced by the selftests of the capability, claim, gallery,
performance, measurement, contract-surface, vocabulary, format-schema,
registry, profile and vendor-capability gates, plus the documentation-build
check. The default build and runtime behavior are unchanged by this ADR.
