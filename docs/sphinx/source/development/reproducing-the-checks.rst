Reproducing the checks
======================

.. admonition:: Scope of this page

   **Answers:** how to build the package, run the project checks, build the
   documentation, and what guarantees the check layer provides.
   **Not here:** CI workflow internals or the meaning of individual claims (see
   :doc:`../evidence/gallery`).

Build and test the package
--------------------------

.. code-block:: bash

   conan create . -s build_type=$(python3 .github/misc/meta.py build_type) --build=missing

This builds the library, creates the package and runs the package test suite,
including the Python consumer when the extension is enabled.

Project checks
--------------

.. code-block:: bash

   bash .github/project/ci.sh

The script runs every project check, then runs each check's own ``--selftest`` so
that a check that cannot fail is caught. The project checks also verify the
structure-extension declaration against its fixture, test, profile matrix,
gradient contract, compatibility digest and public-surface isolation; the
committed structural measurement notes live under
``.github/project/qa/measure/structure_*.json``. The repository-wide source checks
can also be run directly:

.. code-block:: bash

   python3 .github/misc/gates.py all

Documentation
-------------

.. code-block:: bash

   python3 docs/build.py

The build produces the Doxygen reference in English and Chinese and the Sphinx
site. English is the Sphinx delivery language; generated pages are rebuilt from
their generators rather than edited.

What the checks guarantee
-------------------------

The project treats every published or generated surface as a claim with a
source, a reproducible check and a red proof:

- **Generated surfaces self-check their data contract.** Capability, evidence,
  claim, gallery and performance pages have a ``--check`` mode and a
  ``--selftest`` mode with negative fixtures (missing key, dropped row, stale
  verdict, bad provenance). They publish both verdicts and ``not_claimed``
  fields.
- **Claims carry provenance and explicit status.** ``claim-basis.json`` records
  what each claim was measured from; claims with missing, stale or unsupported
  evidence are rejected. A heavy check that cannot run prints an explicit
  ``SKIP`` and exits non-zero rather than counting as a pass. Heavy checks are
  declared in ``.github/project/toolchains.json:heavy_checks`` with their
  command, required profiles and offline reason.
- **CI stays cheap and honest.** Project gates live in
  ``.github/project/ci.sh`` and run with their own ``--selftest``; policy checks
  prevent a declared heavy script from being wired into CI or a workflow.
  Local-only heavy runs are evidence with a visible status, not CI assertions.
- **Public contract changes are ledgered.** Every public struct field and kernel
  signature change is recorded in ``.github/project/contract-surfaces.json`` and
  regenerated into ``.github/project/CONTRACT-CHECKLIST.md``; the check rejects
  shape or stride in a kernel signature.
- **Documentation has machine-checkable page contracts.** Sphinx pages carry a
  scope block, stay English-only, use working ``:doc:`` references and no local
  workspace paths; Doxygen markers stay paired. Generated pages are produced
  from their source data rather than edited as hand-written pages.
- **Structural measurements come first.** Counts, bytes, copies, state legs,
  workspace floors and peaks, and generated-table digests are preferred to
  wall-clock statements. Timing claims are allowed only at the supported
  evidence levels, and a heavy local check that has not run is never described as
  a CI-verified result.

Existing checks are extended rather than replaced; the package test suite,
``gates.py all`` and ``ci.sh`` remain the verification entry points. A new check
must be registered in the project gate list and demonstrate a red fixture before
it counts as protection. Template workflow and scaffold changes follow their
separate approval rule.
