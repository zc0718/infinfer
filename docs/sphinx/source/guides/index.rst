Guide index
===========

.. admonition:: Scope of this page

   **Answers:** which guide answers which task question and where to enter each one.
   **Not here:** reference material, generated capability tables or measured numbers; those live in
   the Evidence & limits chapter.

Commitment table
----------------

Each guide below answers one task question. A guide that is listed here is part of the documentation
contract and is checked against the site structure.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Guide
     - Question it answers
   * - :doc:`infr-quickstart`
     - I have a ``.infr`` file; how do I run one forward pass?
   * - :doc:`on-device-adaptation`
     - How can a device keep learning after it ships?
   * - :doc:`on-board-acceptance`
     - What does it mean to say an artifact runs on a board, and which boards are admitted?
   * - :doc:`execution-determinism`
     - Does execution time depend on the data, and what was measured?
   * - :doc:`toolchain-scope`
     - Which compilers may build this project, and how is that enforced?
   * - :doc:`building-without-conan`
     - How do I build the library with plain CMake and no Conan?
   * - :doc:`operator-mapping`
     - How does a TFLite model map onto the library's operators?
   * - :doc:`measuring-on-an-emulator`
     - What can an emulator A/B instruction-count comparison show, and what can it not?

Measurement and evidence questions move to :doc:`../capability`, :doc:`../evidence`,
:doc:`../gallery` and :doc:`../performance`.

The commitment table is rendered by the documentation build:

.. code-block:: sh

   python3 docs/build.py
