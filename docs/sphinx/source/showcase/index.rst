Capability showcase
===================

.. admonition:: Scope of this page

   **Answers:** which showcase pages exist and what evidence status each carries.
   **Not here:** the capability matrix (see :doc:`../capability`) or reproduction commands.

This section is deliberately the first stop after the quick start: most readers arrive asking
"what does this thing make possible", and burying the answers after the reference chapters would
hide the point. It is a **fourth axis** of the documentation, alongside the engineering guides, the
capability surface and the evidence pages. It answers a different question: not "can I ship this"
but "what does this thing make possible".

The three other axes make *checkable* statements -- a capability row is generated from the same
matrix the tests read, and every gallery card names the gate that checks it. A showcase page makes
a different kind of statement: a possibility, demonstrated or planned. Mixing the two would either
weaken the gates on the claim pages or push these pages into inventing evidence they do not have.
So they live here, under their own contract.

The contract
------------

Every page in this section carries three cells, and a page missing one is not accepted:

.. list-table::
   :widths: 20 80

   * - **What it is**
     - what is demonstrated, and which operators or mechanisms it is built from. Operator names
       match :doc:`../capability`.
   * - **Where it ran**
     - the evidence level, written out: ``host``, ``one target``, ``simulator``, or **``not yet``**.
       "Not yet" has to be written, never left implied -- an empty cell reads as a claim.
   * - **What it is not**
     - what the page deliberately does not promise, each line pointing at the matching entry in
       :doc:`../scope`.

Pages
-----

.. toctree::
   :maxdepth: 2

   Adaptive PID <adaptive-pid>
   A language model on a microcontroller <mcu-llm>
