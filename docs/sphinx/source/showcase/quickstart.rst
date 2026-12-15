Run a prototype in a minute
===========================

.. admonition:: Scope of this page

   **Answers:** how to run any of the five application prototypes on a host with
   one command, and what each prints.
   **Not here:** target memory budgets, full scenario matrices, or hardware
   claims; those follow the link to each case page.

**Five small host prototypes, one command each, so you can see an application
work before reading its performance numbers.**

You need Python 3, a C/C++ compiler, and a checkout of this repository. No
board, cross compiler, or emulator is needed. The script compiles the library
once (about two seconds) and runs the selected prototype.

Run all five at once:

.. code-block:: sh

   python3 docs/sphinx/scripts/quickstart.py all

The combined output is:

.. literalinclude:: ../_generated/quickstart_all.txt
   :language: text

The five prototypes
-------------------

.. list-table::
   :header-rows: 1
   :widths: 15 38 47

   * - Case
     - One-line command
     - What you see and where to read next
   * - Adaptive PID
     - ``python3 docs/sphinx/scripts/quickstart.py nnpid``
     - Fixed vs adaptive ITAE for four scenarios; then :doc:`adaptive-pid`
   * - Thermal PID
     - ``python3 docs/sphinx/scripts/quickstart.py thermal``
     - Three thermal-plant scenarios; then :doc:`adaptive-thermal`
   * - Vision detector
     - ``python3 docs/sphinx/scripts/quickstart.py vision``
     - Detector graph counts and one forward pass; then :doc:`vision-detector`
   * - Real-time audio
     - ``python3 docs/sphinx/scripts/quickstart.py audio``
     - Two int8 operator calls and four logits; then :doc:`real-time-audio`
   * - MCU language model
     - ``python3 docs/sphinx/scripts/quickstart.py llm``
     - One MiniMind prompt pass; then :doc:`mcu-llm`

The prototypes are the same C++ examples the Doxygen case pages include. They
are compile-checked by the demo gate, and their printed output is refreshed by
the example-outputs gate. Each case page repeats its Quick run block and then
gives the scenario matrix, evidence status, and limits.
