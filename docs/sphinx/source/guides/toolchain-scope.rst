Which toolchains may build this
===============================

.. admonition:: Scope of this page

   **Answers:** which compilers may build this project and how that rule is enforced.
   **Not here:** board acceptance results (see :doc:`on-board-acceptance`) or build recipes (see
   :doc:`building-without-conan`).

A library that claims to have no vendor lock-in has to answer this question in public:
*which compilers can build it, and what happens to the ones that cannot.* The answer below is
two lists and a test, and the test is the part that matters — a list without a rule is a
snapshot of somebody's habits.

The test
--------

A toolchain is admitted when it clears both halves:

**Open.** The source is available and the binaries can be obtained without a licence key, a
subscription or an account. This is not a preference about price: a compiler we cannot rebuild
is a compiler nobody else can audit, and an admission path that requires a purchase means the
library cannot be built by a person who has not bought one.

**De facto.** The embedded ecosystem already organises around it — it appears in the toolchain
entry points of the implementations this project derives from, as a GNU triplet or a CMake
toolchain file. That is what keeps the answer from being an opinion about compilers: the
reference repositories this project derives from offer CMake toolchain files for
`aarch64-linux-gnu`, `arm-linux-gnueabihf` and vendor RISC-V triplets, and the
CMSIS-NN README that ships beside the kernels states plainly that the IAR compiler
*is not tested* and *may have compilation or performance issues*.

Admitted
--------

.. list-table::
   :widths: 20 22 58
   :header-rows: 1

   * - Toolchain
     - Licence
     - What it builds here
   * - GCC, ARM trains (11.3, 12.3, 13.3, 14.3, 15.2)
     - GPL-3.0-or-later with the GCC Runtime Library Exception
     - every ARM cell: the Cortex-M boards, the two ARM Linux userspace boards, and the DSP
       intrinsics tier
   * - GCC, RISC-V trains (14.3 and later)
     - same
     - the RISC-V cells, including the vector extension — ratified `riscv_vector.h` needs
       GCC 13 or newer, which is why the mainline train is 14.3
   * - Clang / LLVM
     - Apache-2.0 with the LLVM exception
     - the reference tier, proven by measurement rather than by intention: clang 18.1.3
       compiles `contract.c`, `dispatch.c` and all nineteen reference-tier C files —
       twenty-one of twenty-one translation units — with `-std=c11 -Iinclude`. It is also what
       runs the quality gates (`clang-format`, `clang-tidy`)

The Clang row is deliberately narrow: it says the C kernel layer compiles, which is what was
measured. The C++ runtime layer was **not** measured with Clang, and no claim is made that it
compiles.

The admitted packages and their version probes are data in the toolchain inventory:

.. literalinclude:: ../../../../.github/project/toolchains.json
   :language: json
   :start-after: "house": {
   :end-before: "fixture_binaries": [
   :caption: Admitted house toolchains and version probes

Rejected
--------

These are written down with the cost of adopting them, because "we do not support X" is a
preference until it says what supporting X would take.

.. list-table::
   :widths: 22 30 48
   :header-rows: 1

   * - Toolchain
     - Licence
     - What adopting it would cost
   * - Keil MDK / armclang
     - commercial, node-locked seat; the compiler ships only inside the IDE
     - a per-seat subscription, a Windows-only IDE, and a second body of evidence that cannot
       be compared with the GCC builds the acceptance chains produce
   * - IAR Embedded Workbench (iccarm)
     - commercial, per-seat with a size-limited evaluation
     - a licence per seat and per architecture, plus a GNU-incompatible dialect that would
       need its own set of pragmas
   * - TI Code Composer Studio (ticlang)
     - free of charge, but closed and device-specific
     - one admission path per silicon vendor instead of one for the project

The third row is the interesting one: **free is not the test, open is.** A compiler given away
as a binary is still a compiler nobody can rebuild, and its device support stops at one vendor.
The rule is about what the user can do with the tool, not what the tool costs.

What an IDE means here
----------------------

Nothing in this project requires an IDE, and that is a design property rather than a gap. The
evidence path is a command line — configure with CMake, resolve dependencies with Conan, run
tests with CTest, run the on-target acceptance chains with the board runner — and every one of
those is a plain process that returns an exit code. An editor that speaks the language server
protocol or CMake can drive the whole thing; the reference editor used to develop this project
is Visual Studio Code, named here as *an* editor that works, not as a dependency.

Putting an IDE into the admission list would make it a requirement, and a requirement that only
exists inside one proprietary product is the lock-in this project is written against. The
correct place for an editor is the user's machine.

How the rule is enforced
------------------------

Three checks in the toolchain gate keep the lists honest:

- every package that may build the project must appear in the open list, with its licence and
  the way it is obtained — so a new compiler cannot arrive without that sentence;
- every rejection must state the licence and the cost, so deleting a rejection is a visible act
  rather than a quiet line removal;
- every rejection must name a literal that the surface scanner already bans, so a rejection is
  enforced by the same rule that keeps third-party compiler names out of our scripts.

**Not claimed:** nothing about which compiler produces faster code. Two open toolchains being
admitted says both can build the reference tier, not that they agree on generated code.
