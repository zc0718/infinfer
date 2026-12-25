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

The **LLM decoder inference graph** is in scope: embedding, normalisation, RoPE,
attention and KV cache, projections, activation and residual nodes, plus the
dtype and external-weight storage rules they use. Tokenizer, chat template,
sampler, unbounded dynamic shapes, general control flow and a training framework
remain out of scope and outside the public ABI. A finite plan-time shape table
(class E, feature ``shape_table@1``) is supported; it is not an arbitrary dynamic
shape engine. Host orchestration (class F) stays in examples and contracts. The
canonical decoder model is ``minimind-3``; a published multi-megabyte decoder
targets the SoC profile, never an MCU-class part. See
:doc:`../architecture/model-boundaries` and the profile contract in
:doc:`../architecture/graph-and-memory`.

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
   * - Arbitrary graphs and unbounded dynamic shapes
     - Graph images describe fixed slots and fixed operand references unless they
       carry a finite plan-time shape table (class E). A graph that does not fit or
       does not validate is refused during open/plan; a general region, subgraph or
       dynamic shape engine is not offered.
   * - Arbitrary extension code or host orchestration in the ABI
     - Extension capsules run compiled-in trusted handlers only. Host-side
       tokenizer, sampler and loop orchestration stay in examples, outside the
       public ABI, and unknown required capabilities fail closed.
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
