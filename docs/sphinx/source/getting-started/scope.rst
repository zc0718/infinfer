Scope and boundaries
====================

.. admonition:: Scope of this page

   **Answers:** what infinfer is, what it deliberately refuses, and how those refusals
   are kept honest.
   **Not here:** how to run a model (see :doc:`first-run`) or which cells are
   implemented today (see :doc:`../evidence/capability`).

What this library is
--------------------

A portable compute-graph runtime for inference and bounded on-device adaptation on
parts with as little as tens of kilobytes of RAM and no allocator: C11 kernels behind
one registry, a graph executor that builds its own slot/node tables from a portable
artifact, caller-owned workspace, activation and state regions, and a selectable kernel tier
table with a scalar correctness definition.

LLM boundary
------------

D-08 keeps the **LLM decoder inference graph** in scope: embedding, normalisation,
RoPE, attention and KV cache, projections, activation and residual nodes, plus
the dtype and external-weight storage rules they use. Tokenizer, chat template,
sampler, dynamic shapes, control flow and a training framework remain out of
scope and outside the public ABI; they stay in examples such as the non-ABI M1
path in ``test_package``. The canonical LLM landing is ``minimind-decode`` with
``minimind-3`` as the sufficient-statistic model. A published multi-megabyte
decoder targets the SoC profile, never an MCU-class part; see
:doc:`../architecture/llm-architecture-coverage` and
:doc:`../architecture/adr-e6-profile-capacity`.

What it is not
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Not offered
     - Reason
   * - Dynamic allocation on the MCU path
     - The caller owns every buffer. Workspace scratch is marked and rewound around an
       operator call; the graph does not hide an allocator.
   * - Shapes or strides in kernel signatures
     - A kernel sees pointers and an element count. Shape belongs to the tensor
       description and graph planner, so a new kernel cannot invent a second layout
       vocabulary.
   * - A full ONNX operator set
     - The portable subset is declared in the capability matrix. An importer refuses an
       unsupported operator or dtype/quantization pair by name instead of approximating
       it silently.
   * - Arbitrary graphs and dynamic shapes
     - Graph images describe fixed slots and fixed operand references; a graph that
       does not fit or does not validate is refused during open/plan.
   * - A training framework
     - ``EVAL``, ``GRAD`` and ``STEP`` provide bounded forward/backward/update
       primitives; there is no optimizer library, dataset loop or quantization-aware
       training in the runtime.
   * - A promise that every model fits every chip
     - Memory and operator coverage are real constraints. Each application page states
       its target and the items marked ``not yet``; a host result is not a chip claim.
   * - A safety-certified component
     - There is no functional-safety or security certification claim. A product that
       needs one must perform its own qualification.

How the boundaries are kept honest
----------------------------------

Three habits keep this page from becoming marketing:

- **One source per fact.** Operator coverage and generated evidence are derived from
  the same declarations the implementation and tests read; a page that drifts from the
  source is visible.
- **One correctness definition.** Every platform or vendor tier is compared with the
  scalar reference using the declared equality/tolerance rule; "fast" never defines
  "correct".
- **Explicit evidence levels.** Host, emulated, emulated-board and physical-board
  results are labelled separately. Where a higher level has not been measured, the
  page says ``not yet`` rather than borrowing the authority of a lower one.

For the full design, read :doc:`../architecture/principles`; for the evidence ladder and
measurement rules, read :doc:`../guides/verify-measure-claim`.
