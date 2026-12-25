infinfer documentation
======================

.. admonition:: Scope of this page

   **Answers:** where to start, what the application stories show, how the library is
   architected, which guide matches your task, and where the generated capability,
   evidence and reference pages live.
   **Not here:** the symbol-level API contract (see the Doxygen reference) or measured
   numbers themselves.

infinfer is a portable C11/C++17 compute-graph runtime for embedded inference and
bounded on-device adaptation. The same ``.infr`` artifact can run on a Cortex-M
microcontroller, an application-class Linux target or a host; scalar, SIMD and
optional vendor tiers share one correctness definition.

Where to start
--------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - If you are...
     - Read
   * - New to the library
     - :doc:`getting-started/first-run` — load one artifact and run one forward pass
   * - Evaluating what it enables
     - :doc:`showcase/application-stories` — ten application stories with visible
       results and honest status badges
   * - Trying to understand the design
     - :doc:`architecture/principles` — the abstraction ladder and the map of the
       architecture pages
   * - Checking a capacity budget before flashing
     - :doc:`showcase/profile-fit` — a worked demand-driven profile sweep
   * - Building or porting to a board
     - :doc:`guides/build-port-board` and :doc:`guides/verify-measure-claim`
   * - Turning a model into ``.infr`` and using the runtime
     - :doc:`guides/model-to-infr-runtime`
   * - Deciding whether it fits
     - :doc:`getting-started/scope` (deliberate refusals) and
       :doc:`evidence/capability` (the generated matrix)
   * - Auditing a claim
     - :doc:`evidence/gallery` and :doc:`evidence/evidence`
   * - Extending the runtime with a new model structure
     - :doc:`development/add-a-structure-extension` — classes, carriers,
       declarations, fixtures and compatibility limits

Contents
--------

.. toctree::
   :maxdepth: 1
   :caption: Start here

   getting-started/install
   getting-started/first-run
   getting-started/scope

.. toctree::
   :maxdepth: 1
   :caption: Showcase

   showcase/application-stories
   showcase/digit-recognizer
   showcase/mobilenet-vision
   showcase/real-time-audio
   showcase/vendor-backend
   showcase/profile-fit
   showcase/adaptive-pid
   showcase/motor-aging
   showcase/mcu-decoder
   showcase/yolo-object-recognition
   showcase/nn-mab

.. toctree::
   :maxdepth: 1
   :caption: Architecture

   architecture/principles
   architecture/graph-and-memory
   architecture/kernels-and-adaptation
   architecture/model-boundaries

.. toctree::
   :maxdepth: 1
   :caption: Guides

   guides/build-port-board
   guides/model-to-infr-runtime
   guides/verify-measure-claim

.. toctree::
   :maxdepth: 1
   :caption: Evidence & limits

   evidence/capability
   evidence/evidence
   evidence/gallery
   evidence/performance
   evidence/budget-and-specialization
   evidence/rvv-vlen-and-matrix

.. toctree::
   :maxdepth: 1
   :caption: Reference

   reference/c-api
   reference/kernel-contract
   reference/error-codes
   reference/config

.. toctree::
   :maxdepth: 1
   :caption: Development & provenance

   development/add-a-kernel
   development/add-a-structure-extension
   development/reproducing-the-checks
   development/doc-conventions

License
-------

Apache-2.0. See the ``LICENSE`` file distributed with the package.
