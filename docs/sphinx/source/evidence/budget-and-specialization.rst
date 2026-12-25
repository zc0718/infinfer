Budget, stack and dtype-specialization evidence
================================================

.. admonition:: Scope of this page

   **Answers:** how RAM budget rows, host stack baselines, plan-report leg
   reconciliation, the A2.5 ``if constexpr`` experiment and the structure-extension
   profile/budget matrix are recorded and reproduced, and what the experiments
   showed.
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

``.github/project/qa/measure/per_op_cost.json`` records the elementwise and
transcendental rows from ``measure_elem_ab.c`` on the ARMv7/QEMU leg (house
``arm-none-linux-gnueabihf-gcc`` 11.3.1, ``qemu-arm`` 8.2.2, Cortex-A7).
Instructions per element are net counts from the harness's 1-vs-4 repetition
difference; ``missing`` means the harness reported no row for that tier, not a
zero cost. ``measurement_gate.py`` M5 keeps the row matrix, provenance and the
instruction-only claim level checked. Reproduce with:

.. code-block:: sh

   bash .github/project/qa/measure/run_elem_ab.sh armv7hf default
   bash .github/project/qa/measure/run_elem_ab.sh armv7hf default \
       i8:add i8:sub i8:relu i8:max i8:copy softmax_row

.. list-table::
   :header-rows: 1
   :widths: 20 8 20 20

   * - op
     - dtype
     - scalar instr/elem
     - arm_neon instr/elem
   * - add
     - f32
     - 6.0071
     - 2.0088
   * - sub
     - f32
     - 6.0071
     - 2.0085
   * - mul
     - f32
     - 6.0071
     - 2.0088
   * - div
     - f32
     - 6.0071
     - 6.0071
   * - maximum
     - f32
     - 18.0061
     - 3.5093
   * - minimum
     - f32
     - 18.0061
     - 3.5093
   * - leaky_relu
     - f32
     - 8.0063
     - 8.0063
   * - relu
     - f32
     - 8.0059
     - 10.0090
   * - scale
     - f32
     - 5.0063
     - 1.7593
   * - shift
     - f32
     - 5.0063
     - 1.7585
   * - exp
     - f32
     - 42.0059
     - 27.7625
   * - tanh
     - f32
     - 113.2637
     - 43.0129
   * - sigmoid
     - f32
     - 45.0066
     - 38.7615
   * - rsqrt
     - f32
     - 16.9680
     - 4.2600
   * - sum
     - f32
     - 4.0061
     - 1.5095
   * - max
     - f32
     - 7.0056
     - 11.7615
   * - copy
     - f32
     - 1.0881
     - missing
   * - dwconv3x3
     - f32
     - 32.0293
     - missing
   * - add
     - i8
     - 13.0088
     - 1.2593
   * - sub
     - i8
     - 13.0088
     - missing
   * - relu
     - i8
     - 5.0063
     - 0.4458
   * - max
     - i8
     - 6.0068
     - 0.5303
   * - copy
     - i8
     - 0.2837
     - missing
   * - softmax_row
     - i8
     - 178.3750
     - missing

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

MCU kernel-capability table footprint (G-872)
----------------------------------------------

``.github/project/qa/measure/capability_flash.json`` records the isolated
Cortex-M footprint of the generated ``kernel_capability_generated.inc`` table
and its name/string literals (house ``arm-none-eabi-gcc`` 11.3.1, ``-O2``,
``-ffunction-sections -fdata-sections``). Both Cortex-M23 and Cortex-M4 report
**1382 bytes**: 1088 bytes for the 34-row table plus 294 bytes of string
literals (the probe pointer section is excluded). This is an object-section
engineering note below L4/L5, not a whole-image flash budget or runtime claim;
``measurement_gate.py`` rule M6 pins the source digest, both targets, the
claim level and the section arithmetic. Reproduce with:

.. code-block:: sh

   python3 .github/project/qa/prep/measure_capability_flash.py --available
   python3 .github/project/qa/prep/measure_capability_flash.py --write

A6.8 profile-budget integration
-------------------------------

The profile budgets in ``metadata.json`` add ``template_flash_bytes`` and
``template_compile_ms`` as compile-time policy values (the default committed
values are 1916 B and 129 ms, rounded up from the shipped ``split`` baseline in
the A2.5 record). ``profile_gate.py`` validates and inherits them and emits
``INFR_PROFILE_TEMPLATE_FLASH_BYTES``/``INFR_PROFILE_TEMPLATE_COMPILE_MS`` in
the generated header; the runtime profile ABI is unchanged because these are
not runtime allocations.

``profile_sweep.py`` now attaches a ``template_specialization`` report to every
profile record and checks the measured ``if_constexpr`` candidate against those
budgets. For the committed baseline it names both over-budget reasons
(1924 > 1916 bytes and 131.75 > 129 ms) and sets the verdict to
``REJECT_OR_NARROW``; a candidate that fits both limits becomes
``WITHIN_BUDGET``. Unset budgets are reported as ``BUDGET_UNSET`` and a missing
A2.5 record as ``NO_MEASUREMENT`` so neither case can masquerade as a pass.
Reproduce the gate and sweep verdict locally with:

.. code-block:: sh

   python3 .github/project/profile_gate.py --selftest
   python3 .github/project/qa/kat/profile_sweep.py --selftest
   python3 .github/project/qa/kat/profile_sweep.py --profiles default --output -

Structure-extension profile and budget evidence
-----------------------------------------------

``.github/project/structure-extensions.json`` records the initial bounded structure
extensions and their profile decisions. The two capacity-sensitive cases are:

- ``deploy_min`` has 65 slots / 65 nodes and one external-weight record. The default
  and SoC profiles accept it; ``cortex-m23-32k`` is 33 slots and 33 nodes short, and
  ``cortex-m4-qemu`` is one slot and one node short.
- ``shape_min`` declares allowed shapes ``[4]`` and ``[2048]``. Their workspace floors
  are 48 and 24,576 B; the 16 KiB ``cortex-m23-32k`` arena refuses the larger shape,
  while the default, M4 and SoC profiles accept it.

The remaining four initial extensions (``scan_min``, ``route_min``, ``sample_min`` and
``host_loop_min``) are accepted structurally by all four profiles; ``host_loop_min`` is
a host-only contract with no graph artifact. The five committed measurement notes are
``structure_class_census.json``, ``structure_deploy_matrix.json``,
``structure_scan_route.json``, ``structure_sample_shape.json`` and
``structure_host_loop.json`` under ``.github/project/qa/measure/``. These are structural
measurements only: they do not claim model accuracy, throughput, latency, silicon
performance or a general dynamic-shape/control-flow engine.

Reproduce the profile decisions and structural fixtures with the package and project
check suites described in :doc:`../development/reproducing-the-checks`.
