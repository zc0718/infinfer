Adding a kernel
===============

.. admonition:: Scope of this page

   **Answers:** the order of edits for adding a kernel cell, from the matrix to the tests and
   generated documentation.
   **Not here:** the reasoning behind the kernel signature (see :doc:`../reference/kernel-contract`)
   or the check commands (see :doc:`reproducing-the-checks`).

Steps
-----

1. Declare the kernel and its ``dtype``/``quant`` cells in ``src/kernel/matrix.yml``, including the
   tiers it supports, its front-end operator names and its gradient status.
2. Implement the body under ``src/kernel/`` following the kernel contract: validate pointers, read
   the quantisation record only when the cell uses it, return an ``infr_status``.
3. Add the test that judges the cell and make sure the census records it against the matrix entry.
4. Regenerate the generated capability page with the documentation generator; do not edit
   ``docs/sphinx/source/capability.rst`` by hand.
5. Run the project check suite (see :doc:`reproducing-the-checks`).

A cell that is declared in the matrix without a body or a test is a gap reported by the project
checks; declaring an absence with a reason is also a valid matrix state.
