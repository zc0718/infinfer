On-board acceptance
===================

.. admonition:: Scope of this page

   **Answers:** how a board is admitted, what the five evidence levels mean, and what the measured
   ceiling is.
   **Not here:** toolchain admission rules (see :doc:`toolchain-scope`) or how to add a board.

"The artifact runs on a board" is a claim with five different meanings, and most
of the time nobody says which one they mean. This page fixes the five, says what
each one rules out, and names the instrument that produces each.

The ladder
----------

The ladder is data, not prose: it lives in the claim-basis data file under
``levels``, every claim carries its ``level``, and ``claim_gate.py`` enforces
three rules on top of it. If a level is missing from the file, or a
claim forgets to name one, or a claim at level 3 quotes a throughput number, the
gate is red.

.. list-table::
   :widths: 6 26 34 34
   :header-rows: 1

   * - Level
     - Name
     - What it rules out
     - What it cannot rule out
   * - 1
     - host
     - arithmetic wrong against an independent reference
     - anything about another ISA, let alone a board
   * - 2
     - emulated generic machine
     - code that only works on the machine it was compiled on (QEMU's ``mps2-*``,
       ``virt``)
     - anything board-shaped: flash base, RAM size, clocks, peripherals
   * - 3
     - emulated vendor board
     - an image whose vector table was never placed at a vendor flash base, or
       which needs more RAM than the part has (Renode's ``stm32f4_discovery``,
       ``nucleo_f767zi``, ``nucleo_wba52cg``, ``zolertia-firefly``)
     - **every** performance number -- the model is not cycle accurate
   * - 4
     - silicon, functional
     - "it does not actually run on the chip"
     - how fast it runs
   * - 5
     - silicon, measured
     - a throughput or energy claim against a vendor library
     - --

The ordering is by *what the evidence rules out*, not by how strong it feels.
Two consequences are worth stating separately, because they are the ones people
get wrong:

**Level 3 never stands in for level 4.** A Renode board model boots a real memory
map and a real clock tree, which is why it catches things QEMU's generic machine
cannot -- and it is still not a chip. A sentence that says "on silicon" needs
level 4 or 5, whatever level 3 said.

**A number about speed below level 5 is an artefact.** Renode can count
instructions and advance virtual time, and both are useful -- the
performance page uses exactly that to show that a kernel's work does not depend
on its data. Neither is a measurement of a part. ``claim_gate.py`` C10 refuses the
vocabulary outright.

The second track
----------------

The board runner runs the same KAT images on vendor board models. It is a second
track, not a replacement: the QEMU sweep stays the default, because it is the one
that runs without a second emulator installed. Each board is described by a small
profile; the STM32F407 entry is shown here in full:

.. literalinclude:: ../../../../.github/project/qa/boards/renode-m4-stm32f407.json
   :language: json
   :caption: Board profile for the STM32F407 Discovery model

.. list-table::
   :widths: 30 12 22 36
   :header-rows: 1

   * - Board model
     - Core
     - QEMU cell it mirrors
     - Why this board
   * - ST STM32F407 Discovery
     - M4F
     - ``mps2-an386``
     - the highest-volume M4 dev board; flash at 0x08000000 and 128K of RAM put
       the vector table and the stack where a real part has them
   * - ST NUCLEO-F767ZI
     - M7
     - ``mps2-an500``
     - it is the M7 family the hardware-in-the-loop list already names, so the
       simulated board and the silicon board share a name
   * - ST NUCLEO-WBA52CG
     - M33
     - ``mps2-an505``
     - the M33 cell; it also shows the image does not depend on the an505 reset
       quirk (that board starts in a 32K SRAM window, this one from flash)
   * - Zolertia Firefly (TI CC2538)
     - M3
     - ``mps2-an385``
     - the only shipped Cortex-M3 *board* in Renode, and its 32K of RAM is what
       makes "fits the budget" testable
   * - virt, RISC-V 64 + V
     - RV64GCV
     - ``rv64-virt``
     - not a purchasable board and not claimed as one: it proves the ``rvv``
       bodies execute under a second RISC-V implementation
   * - GigaDevice GD32F470 *(written here)*
     - M4
     - ``mps2-an386``
     - the board this repository's own benchmark config targets; Renode has no
       GD32 model at all, so the description is ours and says so
   * - GigaDevice GD32L233 *(written here)*
     - M23
     - none
     - the only ARMv8-M *baseline* core in the set, and the only row here with
       no QEMU precursor -- no machine in the generic sweep models an M23, so
       this board is the first evidence for that profile. 32K of RAM, and the
       convolution chain is 30 KB over that
   * - ST STM32F207ZG *(written here, substitute)*
     - M3
     - ``mps2-an385``
     - the M3 cell with a memory map that exists as an artifact. It stands in
       for the STM32F205 the benchmark config names: same family, same profile,
       but the F205 has no vendor linker script and its config names a family
       rather than a suffix, so it could not carry a capacity claim at all
   * - ST STM32U575 *(written here)*
     - M33F
     - ``mps2-an505``
     - ARMv8-M mainline with an FPU and the DSP extension: the only board here
       that can run both the intrinsics tier and the hardware-FPU build

Two of the four written here carry the **part's own memory map**: the STM32U575
uses ST's linker script for that exact suffix (768K RAM, 2M flash), and the
GD32L233 uses the GD32L233CC board definition that also names its OpenOCD script
(32K/256K). Both files are kept verbatim in the development archive with the
line each number came from.

The other two still run on a declared **floor** -- the work area of the OpenOCD
script each board names, a region OpenOCD can only use if it fits in real memory.
One board was **substituted rather than left on a floor**: the M3 row originally
named the STM32F205, and the vendor's F2 firmware tree ships linker scripts for
the F207ZG and F217IG but none for the F205 — nor does that config name a suffix,
so no single map would apply. Board selection is not a fixed decision here; the
requirement is *architecture isomorphic, representative part*, and the F207ZG
meets it while also carrying ST's own map. The GD32F470 stays on its floor: no
artifact was reachable at all (the development archive records the sources), and that
gap does not block anything, because the M4 profile already has a real-map
witness in the STM32F407. A floor is used as a floor: the
chains that do not fit are declared in ``chains_why``, which is the same
discipline the 32K CC2538 board established.

The difference is measurable, and it is the reason this page bothers to separate
the two cases: with a 4K floor standing in for the GD32L233's capacity, three
chains (``k4``/``k5``/``k6``) were declared out; with the part's real 32K they
pass. A budget that is too small does not just look cautious -- it hides results.

The STM32F205 entry is also where a wrong assumption got caught: Cortex-M3 is
ARMv7-M **without** the DSP extension -- that is the difference between M3 and M4
-- so declaring the intrinsics tier there made the parity chain exit 12 ("the
matrix claims this tier but nothing registered"). The claim was withdrawn with
the measurement recorded, and the M4 and M33 boards pass the same chain.

What it takes to add one
------------------------

Three things, and the first two are files of three lines:

#. a platform overlay that ``using``\ s the board description Renode already
   ships and adds exactly one line -- ``semihosting: CPU.SemihostingHandler @
   cpu``. Without it Renode prints ``Semihosting handler is not registered`` and
   *keeps running*, so a failing KAT looks like a hang;
#. a board profile with ``backend: renode``, the flash origin and the RAM length
   -- the same ``ld`` block the QEMU profiles use, so one linker script serves
   both tracks;
#. nothing else. The driver already reports its verdict through semihosting on
   ARM and through the SiFive finisher word on RISC-V, and the runner reads both.

The measured ceiling
--------------------

Sixteen chain-by-board cells pass on the four ARM boards and the RISC-V machine;
the M3 board declares ``chains: [k0, k1]`` because the convolution chain's
``.bss`` overflows its 32K by 30,924 bytes. That number is the reason the board is
in the set: on the generic ``mps2-an385`` (4M) the same chain links and runs, so
"it runs on Cortex-M3" was never a statement about a purchasable M3 part.

What this does not unlock
-------------------------

The board-benchmark item is split in two, and only the first half moves:

P4.2a, board-level acceptance
    the artifact boots a named board, runs the KAT, and respects that part's
    memory. **Delivered by this track** (level 3).
P4.2b, throughput against a vendor library
    still needs silicon (level 5). Renode cannot produce it, and this page would
    rather say so than let an instruction count be read as a benchmark.
