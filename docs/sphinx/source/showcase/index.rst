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

Every **case page** in this section carries three cells, and a case page missing
one is not accepted (the :doc:`quickstart` entry page is the runnable front
door to them):

.. list-table::
   :widths: 20 80

   * - **What it is**
     - what is demonstrated, and which mechanisms it is built from. Names match
       :doc:`../capability`.
   * - **Where it ran**
     - the evidence level, written out: ``host``, ``emulated``, or **``not yet``**. "Not yet" has
       to be written, never left implied -- an empty cell reads as a claim.
   * - **What it is not**
     - what the page deliberately does not promise, each line pointing at the matching boundary in
       :doc:`../scope`.

Four cards
----------

.. list-table::
   :widths: 18 34 20 28

   * - **Card**
     - **One sentence**
     - **One number**
     - **Status and page**
   * - **Learn on the device**
     - A fast motor loop and a slow thermal plant whose PID gains adapt in place.
     - 63 parameters, one graph
     - ``host`` + simulated; target **not yet**; :doc:`adaptive-pid`,
       :doc:`adaptive-thermal`
   * - **See the scene**
     - A 54-node detector graph followed by NMS, with a fixed fixture.
     - 11,488 B int8 weights
     - ``host`` + ``emulated``; M4 does not reach 30 fps; no mAP claim;
       :doc:`vision-detector`
   * - **Hear the word**
     - An always-on int8 keyword model inside a 20 ms window.
     - 1.65 M instructions vs 1.28 M budget
     - ``host`` + ``emulated``; instruction count is above budget;
       :doc:`real-time-audio`
   * - **Dream in tokens**
     - A decode step on an MCU: the arithmetic is here, the chip budget is not.
     - 13,468 B int8 static image
     - ``host`` + ``emulated``; chip memory budget **not yet**;
       :doc:`mcu-llm`

Next steps
----------

New to the cases? Start with :doc:`quickstart` to run a prototype on your own
machine in under a minute. The five case pages themselves are direct entries in
the Showcase section of the navigation tree; each card above links to its page.
