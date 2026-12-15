Execution determinism
=====================

.. admonition:: Scope of this page

   **Answers:** whether execution time depends on data on the measured targets, and what the
   result means for this library's promises.
   **Not here:** throughput or tier speedups (see :doc:`../performance`).

"Execution time does not depend on the data" is a property people assume and rarely
measure. This page reports the measurement, and the answer on the shipped M-profile
build is the uncomfortable one: **it does depend on the data, for every floating-point
operator, and the cause is the ABI rather than any single kernel.**

The instrument
--------------

The trace instrument builds one image per (operator, input set), runs each under QEMU
with ``-d exec`` and compares the **executed translation blocks**: the count first,
then a hash of the block sequence, because two runs with the same count but a
different order are still a difference.

Why this is the right instrument for the question, and why it is not a timer:

- ``-d exec`` logs every translated block the CPU enters, so the log *is* the control
  flow. There is no host noise, no cache effect, no scheduler: two runs of the same image
  produce identical logs.
- It says nothing about how long anything takes. A constant trace does not prove a
  latency bound, and a varying trace does not prove slowness -- it proves the *absence* of
  a property that a latency bound would need.

The inputs are adversarial on purpose. Seven sets cover ordinary positives, negatives and
exact zero, saturated magnitudes, subnormals and ``-0.0``, NaN and ``±inf``, the ``±88``
boundary of the nonlinearities, and a dense sweep as the boring control. Uniform random
floats reach none of those branches, so a random-only corpus would "prove" data
independence for code that is famously data dependent. The seven sets are the
`trace_value` table in the probe:

.. literalinclude:: ../../../../.github/project/qa/kat/trace_probe.c
   :language: c
   :start-at: static float trace_value
   :end-before: static void trace_fill
   :caption: The seven input sets in the trace probe

The result
----------

Every floating-point operator in the reference tier, on the shipped no-FPU Cortex-M4
build, has a trace that changes with the data:

.. list-table::
   :widths: 16 14 70
   :header-rows: 1

   * - Operator
     - Verdict
     - What the trace does
   * - ``relu``
     - varies
     - 17,042 blocks on positive inputs, 20,969 as soon as negatives and exact zeros
       appear -- the soft-float compare behind ``x > 0`` takes another path
   * - ``add``, ``mul``, ``scale``, ``shift``, ``sum``
     - varies
     - 8.8k blocks, five or six distinct counts across the seven sets: the soft-float
       arithmetic itself branches (signs differ, exponents differ, the result is zero)
   * - ``max``
     - varies
     - 16,786 vs 20,691: two compares per element, both soft-float
   * - ``exp``, ``sigmoid``, ``tanh``, ``rsqrt``
     - varies
     - the widest spread: ``exp`` alone runs 203,097 blocks on the sign-mixed set against
       262,586 on the positive set, because range reduction and the special-value paths
       are branches

The mechanism, from the disassembly rather than from intuition
--------------------------------------------------------------

The reference bodies do not contain a single branch on the value. They contain *calls*:

.. code-block:: none

   relu   -> bl  __aeabi_fcmpgt      ; soft-float compare, branches on sign/zero/NaN
   add    -> bl  __addsf3            ; soft-float add, different path per sign pair
   mul    -> bl  __aeabi_fmul        ; soft-float multiply, special-cases zero/inf
   exp    -> bl  expf                ; libm: range reduction, slow paths, special values

On a part without an FPU that is what `-mfloat-abi=soft` means: every floating-point
operation is a library call, and every one of those libraries is written with branches.
So the data dependence is a property of the **ABI**, not of this tree's kernels -- which
is also why it cannot be fixed by rewriting a loop.

What would make the property true, and what is not claimed
----------------------------------------------------------

Three routes exist; none of them is a code change to a kernel:

- **a hardware FPU** -- ``vadd.f32`` and ``vcmp.f32`` are single instructions with no
  branches. The control experiment is *not available today*: QEMU's ``mps2-an386`` model
  has no FPU (a hard-float image faults inside our own handler, exit 13, measured), and
  Renode's STM32F4 model has an FPU but no instruction counter.
- **fixed-point kernels** -- the int8/int16 paths have no soft-float helpers at all, so
  their traces are constant by construction. They are also where the tree already has
  bit-exact evidence.
- **branchless soft-float** -- replacing newlib's helpers with branch-free versions. That
  is a different numerical library, not a kernel edit, and it would need its own parity
  evidence.

**Not claimed**, therefore: no latency bound, no worst-case execution time, and no
statement of the form "this operator behaves identically on any input". What *is*
claimed is the negative result -- measured, reproducible, and scoped to the ABI -- plus the
instrument that makes any future positive result checkable.

The consequence for the project's own promise
---------------------------------------------

The plan's page for real-time determinism asked for "the same operator, N adversarial
inputs, the same number of trace steps". On the shipped no-FPU build that goal is
**unreachable for floating-point operators**, and the honest response is to say so where
the promise is written rather than to quietly narrow the corpus until it passes. The
replacement the measurement supports is per-operator and per-ABI: *which* operators are
constant is now a value the tool prints, and a future FPU-capable target can produce the
positive answer without changing the question.
