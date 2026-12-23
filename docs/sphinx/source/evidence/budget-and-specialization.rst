Budget, stack and dtype-specialization evidence
================================================

.. admonition:: Scope of this page

   **Answers:** how RAM budget rows, host stack baselines, plan-report leg
   reconciliation and the A2.5 ``if constexpr`` experiment are recorded and
   reproduced, and what the experiment showed.
   **Not here:** silicon latency or throughput claims, vendor parity, or the
   generated kernel capability matrix.

RAM budget rows
---------------

``.github/project/budget.json`` records one row per ``(model, mode)`` for five
landing models (ten rows: each model has ``train`` and ``eval``). Every row cites
a GTest name or KAT chain, and ``budget_gate.py`` checks shape, evidence
resolution, arithmetic and train/eval pairing. ``measurement_gate.py`` checks
that the table keeps at least three models with both modes, so a future edit
cannot silently shrink the evidence back to one model.

The budget figures are checked against the runtime tests rather than copied by
hand: ``graph_budget_*.cpp`` and ``external_weights.cpp`` assert the exact
state, workspace and constant-copy leg usage, while ``graph_blob_bridge.cpp``
reconciles the Plan report with the workspace actually consumed by
``infr_graph_init_ex`` (``report.workspace_peak == infr_workspace_used(&workspace)``).
``external_weights.cpp`` performs the same reconciliation for external state and
constant copies. Reproduce with:

.. code-block:: sh

   python3 .github/project/budget_gate.py
   python3 .github/project/measurement_gate.py

Host stack baseline versus target stack
---------------------------------------

``.github/project/stack_usage.json`` is a host per-translation-unit baseline
measured with ``cc``/``c++ -O2 -fstack-usage`` and enforced by
``stack_gate.py`` (per-function and per-TU limits). Target static stack frames
are measured separately by the profile-sweep heavy evidence (G-821/G-823) and
are not mixed into the host table; profile budgets in ``metadata.json`` are the
runtime limits consumed by ``infr_runtime_limits()``. This separation is the
reason the budget note explicitly says the leg figures do not stand in for a
linker script or a stack.

Per-operator instruction evidence
---------------------------------

The heavy harnesses under ``.github/project/qa/measure/`` are the reproducible
source of per-operator instruction counts (see its ``README.md`` table).
They count instructions under QEMU execution traces; no emulator time is
published as chip performance, and no claim below L4/L5 carries a throughput
number. The generated performance surface remains the only page that renders
host tier timings.

A2.5 ``if constexpr`` / template experiment
-------------------------------------------

``.github/project/qa/measure/measure_dtype_specialization.py`` compiles one
source in three code shapes for three hotspots (``add``, ``fc``, ``conv``) and
two dtypes (``f32``, ``i8``):

``generic``
   one loop body with a runtime dtype branch inside the hot loop;
``if_constexpr``
   an outer switch selects a ``template<int D>`` instance whose body uses
   ``if constexpr``;
``split``
   the shipped shape: separate per-dtype bodies selected once outside the loop.

The driver requires identical checksums across variants, counts net ARMv7
instructions with the house toolchain and ``qemu-arm -d exec -singlestep``
(reps=2 minus reps=1), measures ARM object ``.text`` bytes, host compile-time
median and host ns/rep. The committed record is
``.github/project/qa/measure/a2_5_dtype_specialization.json``; the note is an
engineering observation below L4/L5, not a performance claim. Reproduce with:

.. code-block:: sh

   python3 .github/project/qa/measure/measure_dtype_specialization.py --available
   python3 .github/project/qa/measure/measure_dtype_specialization.py --write

Measured instruction counts (per element or nominal MAC) from that record:

.. list-table::
   :header-rows: 1
   :widths: 18 8 16 16 16

   * - workload
     - dtype
     - generic
     - if_constexpr
     - split
   * - add
     - f32
     - 14.008
     - 6.003
     - 6.003
   * - add
     - i8
     - 15.009
     - 6.004
     - 6.004
   * - fc
     - f32
     - 5.246
     - 5.134
     - 5.134
   * - fc
     - i8
     - 5.309
     - 5.180
     - 5.180
   * - conv
     - f32
     - 16.467
     - 14.537
     - 14.537
   * - conv
     - i8
     - 16.805
     - 15.740
     - 15.740

ARM object code size is 1740 B for ``generic``, 1924 B for ``if_constexpr``
and 1916 B for ``split``; the host compile-time medians are 120.83 ms, 131.75 ms
and 128.19 ms respectively (one host, engineering note only). The conclusion is
narrow: ``if constexpr`` removes an inner dtype branch when a generic loop
carries one, but against the already-split per-dtype bodies it produces the
same instruction count and slightly more code, so there is no blanket rewrite
mandate. Host ns/rep is recorded for direction only and is noisy; the
instruction counts, code size and compile time are the reproducible ledger.
