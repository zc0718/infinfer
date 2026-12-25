Architecture principles
=======================

.. admonition:: Scope of this page

   **Answers:** the whole abstract shape of infinfer in one place — the seven-level
   abstraction ladder, how the main pieces collaborate, and what the architecture
   deliberately excludes.
   **Not here:** the artifact, plan, graph and memory details (see
   :doc:`graph-and-memory`), kernel backends and adaptation (see
   :doc:`kernels-and-adaptation`), model coverage and extension boundaries (see
   :doc:`model-boundaries`), or the symbol-level API reference.

infinfer is a small compute-graph runtime whose job is to make *one* description of a
model portable across a microcontroller, an application processor and a host, and to let
the same graph either run inference or take a bounded update step. It is not a compiler,
a training framework or a hardware abstraction layer. Its design is easier to understand
as a ladder of seven abstractions: each level adds one decision and inherits everything
below it.

The abstraction ladder
----------------------

.. _fig-arch-ladder:

.. figure:: ../../images/OUT_arch_06-abstraction-ladder.svg
   :alt: Seven-level abstraction ladder from model to memory leg
   :width: 88%

   **Answers:** how the whole library is split from “what the task computes” down to
   “where the bytes live”. **Does not answer:** which operator is implemented on a
   particular part, or how fast it runs.

Read the ladder from top to bottom:

1. **Model** — the mathematical object the application cares about: a classifier, a
   detector head, a controller, a tiny decoder.
2. **Artifact** — a portable `.infr` byte stream with typed sections. It describes the
   graph without naming the compiler, host language or board.
3. **Plan** — a validated interpretation of the artifact: which slots exist, which
   aliases and fused activations need expansion, and how many runtime records result.
4. **Graph** — a fixed table of slots and operator nodes. A graph is ordinary data; it
   has no hidden ownership of the tensors it describes.
5. **Tensor view** — shape, element type, quantization record and a pointer to a buffer.
   Shapes belong to this level, not to kernel signatures.
6. **Kernel cell** — one legal combination of operator, operand types, quantization
   scheme and implementation tier. An undeclared combination is refused rather than
   approximated.
7. **Memory leg** — the caller-owned region that backs a slot: scratch workspace,
   activations, or persistent state.

Each question has one home. “Is this shape valid?” is answered by the tensor
description. “Can this operator run with int8 weights and fp32 activations on this
tier?” is answered by the kernel matrix. “Where does this buffer come from?” is answered
by the graph's slot leg, not by the kernel or the model format.

Overall structure
-----------------

.. _fig-arch-overall:

.. figure:: ../../images/OUT_arch_01-overall-architecture.svg
   :alt: Overall architecture: application, public API, graph model, executor, kernel matrix, memory
   :width: 88%

   **Answers:** the main collaboration paths between application code, the public C
   API, the graph executor, the kernel tiers and the caller-owned memory. **Does not
   answer:** the internal file layout, or which backend is compiled into a given build.

The application owns the control flow: when to read a sensor, when to run a graph, and
what to do with the result. The public C API is the only doorway into the runtime.
Inside, the graph model holds the slot and node tables. The executor walks the nodes,
asks the kernel matrix whether a node's combination is legal, and dispatches to the
selected tier. Every tensor read or written by a node points into a memory leg that the
caller provided.

That is why the library can run on a bare-metal microcontroller without an operating
system: there is no hidden heap, background thread or global scheduler in the diagram. A
port supplies the buffers and the clock; the graph supplies the plan.

What is intentionally outside
-----------------------------

The architecture also says no to several things on purpose:

- No operating system, threads, dynamic loader or hidden heap in the core execution
  path. Platform integration chooses buffers and tiers.
- No automatic differentiation graph built from host objects. Gradients belong to the
  same slot/node representation as inference.
- No built-in training loop, optimizer library or dataset loader. The caller decides the
  adaptation policy and schedule.
- No vendor lock-in. Vendor backends are optional tiers behind the kernel contract; a
  port can always fall back to the scalar reference and platform SIMD tiers.
- No implicit shape or stride contract in kernels. Shapes stay in tensor descriptions
  and graph plans.

Core architecture pages
-----------------------

The chapter has four pages; each is readable on its own, and this page is the
map of the other three:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - What it answers
   * - :doc:`graph-and-memory`
     - How `.infr` becomes a runnable graph; the explicit Plan stage, external
       weights and profiles; slots, nodes, tensors and quantization; the workspace,
       activation and state legs; the ``EVAL``/``GRAD``/``STEP`` modes.
   * - :doc:`kernels-and-adaptation`
     - How a kernel cell selects a scalar, SIMD or vendor tier while the scalar row
       defines correctness; the kernel contract, handler modes and backend
       descriptors; how forward/backward/step form the adaptation loop.
   * - :doc:`model-boundaries`
     - Which LLM and model-structure features are in scope, the A–G structure
       classes and carriers, what is measured for the canonical models, and how
       future model structures extend or get refused by the flat graph core.

Reading paths
-------------

- **Build and port the library, then accept it on a board:** :doc:`../guides/build-port-board`
- **Turn a model into a `.infr` artifact and understand the runtime objects:** :doc:`../guides/model-to-infr-runtime`
- **Check determinism, measure emulated costs and read a claim:** :doc:`../guides/verify-measure-claim`
- **See the abstractions running in applications:** :doc:`../showcase/application-stories`
- **Check model coverage and extension boundaries:** :doc:`model-boundaries`
- **Add a bounded structure extension:** :doc:`../development/add-a-structure-extension`
- **Look up a symbol or refusal code:** the Doxygen reference built from the public
  headers.
