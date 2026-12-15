_`infinfer documentation`
=========================

.. admonition:: Scope of this page

   **Answers:** where to start, what the applications show, which chapter matches your task, and
   where the generated capability, evidence, gallery and performance pages live.
   **Not here:** the symbol-level reference (Doxygen) or measured numbers themselves.

infinfer is a portable C11/C++17 compute-graph runtime for embedded inference and on-device
adaptation. This site is the task and evidence side of the documentation; the symbol-level
contract lives in the Doxygen reference built from the same tree.

Where to start
--------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - If you are...
     - Read
   * - New to the library
     - :doc:`guides/infr-quickstart` — read a ``.infr`` file and run one forward pass
   * - Want an application prototype
     - :doc:`showcase/quickstart` — run one of the five host prototypes in under a minute
   * - Evaluating what it enables
     - :doc:`showcase/index` — application cases first, each with its evidence status
   * - Deciding whether it fits
     - :doc:`scope` (what it refuses to be) and :doc:`capability` (the matrix, generated)
   * - Looking for a task
     - the guides below — toolchain, on-board acceptance, execution determinism, model mapping
   * - Auditing a claim
     - :doc:`gallery` (claim + gate + recorded evidence) and :doc:`evidence` (the numbers and how
       they are recomputed)

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: Start here
   :numbered:

   guides/infr-quickstart
   install
   scope

.. toctree::
   :maxdepth: 1
   :caption: Showcase

   showcase/index
   showcase/quickstart
   showcase/adaptive-pid
   showcase/adaptive-thermal
   showcase/vision-detector
   showcase/real-time-audio
   showcase/mcu-llm

.. toctree::
   :maxdepth: 2
   :caption: Guides
   :numbered:

   guides/index
   guides/on-device-adaptation
   guides/on-board-acceptance
   guides/execution-determinism
   guides/toolchain-scope
   guides/building-without-conan
   guides/operator-mapping
   guides/measuring-on-an-emulator

.. toctree::
   :maxdepth: 2
   :caption: Concepts
   :numbered:

   concepts/index
   concepts/graph-and-tensor
   concepts/dtype-and-quant
   concepts/blob-format
   concepts/execution-modes
   concepts/state
   concepts/memory-model

.. toctree::
   :maxdepth: 2
   :caption: Evidence & limits
   :numbered:

   capability
   evidence
   gallery
   performance

.. toctree::
   :maxdepth: 2
   :caption: Reference

   reference/c-api
   reference/kernel-contract
   reference/error-codes
   reference/config

.. toctree::
   :maxdepth: 2
   :caption: Development & provenance
   :numbered:

   development/add-a-kernel
   development/reproducing-the-checks
   development/doc-conventions

License
-------

Apache-2.0. See ``LICENSE`` in the repository root.
