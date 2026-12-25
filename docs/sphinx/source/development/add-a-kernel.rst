Adding a kernel
===============

.. admonition:: Scope of this page

   **Answers:** the order of edits for adding a kernel cell, from the matrix to
   the tests and generated documentation, and which manifests own the operator,
   format and profile facts.
   **Not here:** the reasoning behind the kernel signature (see
   :doc:`../reference/kernel-contract`), model extension boundaries (see
   :doc:`../architecture/model-boundaries`), the structure-extension workflow
   (see :doc:`add-a-structure-extension`) or the check commands (see
   :doc:`reproducing-the-checks`).

Steps
-----

1. Declare the kernel and its ``dtype``/``quant`` cells in
   ``src/kernel/matrix.yml``, including the tiers it supports, its front-end
   operator names and its gradient status.
2. Implement the body under ``src/kernel/`` following the kernel contract:
   validate pointers, read the quantisation record only when the cell uses it,
   return an ``infr_status``.
3. Add the test that judges the cell and make sure the census records it against
   the matrix entry.
4. Regenerate the generated tables and capability page with their generators; do
   not edit generated includes or ``docs/sphinx/source/evidence/capability.rst``
   by hand. A vocabulary change updates ``src/spec/vocab.yml``; a wire-layout
   change updates ``src/spec/format.yml``; a profile capacity or budget change
   updates ``metadata.json``.
5. Run the project check suite (see :doc:`reproducing-the-checks`).

A cell that is declared in the matrix without a body or a test is a gap reported
by the project checks; declaring an absence with a reason is also a valid matrix
state.

Source-of-truth manifests
-------------------------

- ``src/spec/vocab.yml`` owns operator, attribute, dtype, quantization,
  handler-mode and structure-class vocabulary; generators produce the
  C++/Python reader tables, descriptors and KAT/test headers.
  ``src/spec/format.yml`` owns container, section and record layout and the
  generated readers/writers.
- ``src/kernel/matrix.yml`` owns kernel cells, capability records and backend
  capabilities; generated registry and capability tables read from it.
- ``metadata.json`` owns ``default_build_profile`` / ``build_profiles``, budgets
  and the effective profile output.
- Generated files carry digests or are rechecked, and a hand edit should make a
  check fail. Adding an operator means adding its manifest row, generated
  artifacts, handler/kernel registration and tests, not adding a branch to a
  second operator-name switch.
- Built-in ``infr_dtype`` and ``infr_quant_kind`` enums stay closed. Out-of-tree
  dtypes, packed formats and backend capabilities use extension descriptors and
  ``INFRMETA`` requirements: unknown required capabilities are refused
  fail-closed by the container check before planning, and a packed format cannot
  masquerade as a scalar dtype. Unbounded dynamic shapes, general control flow
  and subgraphs remain refused; finite plan-time shape tables and other bounded
  structure classes follow :doc:`../architecture/model-boundaries` and the
  workflow in :doc:`add-a-structure-extension`.
- Hard repository boundaries remain: no vendor or architecture headers under
  ``include/``, no shape or stride in kernel signatures, no operator-trimming
  ``#define``, and no new top-level directory.
