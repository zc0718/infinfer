_`infinfer documentation`
=========================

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
   * - Deciding whether it fits
     - :doc:`scope` (what it refuses to be) and :doc:`capability` (the matrix, generated)
   * - Looking for a task
     - the guides below — toolchain, on-board acceptance, execution determinism, model mapping
   * - Auditing a claim
     - :doc:`gallery` (claim + check + commit) and :doc:`evidence` (the numbers and how they are
       recomputed)

Contents
--------

.. toctree::
   :maxdepth: 2
   :numbered:

   CMakeList <components/cmake>
   Conanfile <components/conan>
   Metadata <components/meta>
   Capability surface <capability>
   Evidence: the numbers are recomputed <evidence>
   Gallery of claims <gallery>
   On-device adaptation <guides/on-device-adaptation>
   On-board acceptance <guides/on-board-acceptance>
   Execution determinism <guides/execution-determinism>
   Which toolchains may build this <guides/toolchain-scope>
   Building without Conan <guides/building-without-conan>
   How a tflite model maps onto these operators <guides/operator-mapping>
   Reading a .infr file <guides/infr-quickstart>
   Performance (measured) <performance>
   Scope and boundaries <scope>
   Capability showcase <showcase/index>

License
-------

Apache-2.0. See ``LICENSE`` in the repository root.
