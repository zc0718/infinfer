Scope and boundaries
====================

.. admonition:: Scope of this page

   **Answers:** what infinfer is, what it deliberately refuses, and where each refusal is stated.
   **Not here:** how to run a model (see :doc:`guides/infr-quickstart`) or which cells are
   implemented today (see :doc:`capability`).

What this library is, what it refuses to be, and why the refusals are part of the design rather
than a backlog. Each line below is checkable against the code: the third column says where.

What it is
----------

A kernel and graph runtime for inference on parts with 64 KiB of RAM and no allocator: C11 kernels
behind one registry, a fp32 graph executor that rebuilds its own arena layout from the blob, and a
per-tier dispatch table. The operators are enumerated by :doc:`capability`, which is generated from
the same matrix the tests read.

What it is not
--------------

.. list-table::
   :header-rows: 1
   :widths: 26 52 22

   * - Not offered
     - Reason
     - Where it is stated

   * - Dynamic allocation on the MCU path
     - An allocator is the caller's; the executor borrows a buffer and hands it back, which is why
       every operator's scratch is rewound and asserted at zero.
     - ``include/infinfer/runtime/workspace.h``, the KAT chains' workspace check

   * - Shapes or strides in the kernel signature
     - A kernel sees ``element_count`` and one quantisation struct. Shape lives in the graph layer,
       so a new operator cannot invent a second shape vocabulary.
     - ``include/infinfer/kernel/kernel.h``

   * - A full ONNX operator set
     - The subset is enumerated in the matrix, and the importer refuses the rest **by name** with a
       written reason, so "not supported" is a message rather than a silent number.
     - ``.github/project/qa/prep/onnx_subset.py``

   * - Arbitrary graphs and dynamic shapes
     - The blob's node record carries a fixed ten references and its slots are fixed at build time;
       a graph that does not fit is refused at parse time.
     - ``.github/project/qa/prep/blobfmt.py``

   * - LLMs on an MCU
     - Memory, not kernels, is the binding constraint; the MCU tier promises the conv/fc/recurrent
       families and nothing beyond them.
     - the development ledger (not shipped with this tree)

   * - A training framework
     - The execution modes are ``EVAL``, ``GRAD`` and ``STEP`` with a caller-owned tape; there is no
       optimiser, no dataset loop and no QAT.
     - the development ledger (not shipped with this tree)

How the refusals are kept honest
--------------------------------

A refusal is only worth something if a test can see it. Three mechanisms, all in the check suite:

- **The matrix is the single source.** A capability that is claimed without a test that judges it
  fails the census check; a page that drifts from the matrix fails ``capability_surface.py --check``.
- **Every check proves it can go red.** The project check suite runs each check twice, once against
  the real tree and once against a fixture built to break exactly that rule (``--selftest``).
- **Expectations come from outside where possible.** The layered operators are compared against the
  generator's own Python, the ONNX-shaped LSTM step against ONNX Runtime, and the tier rows against
  the scalar row on the same target -- never against a second run of the code under test.
