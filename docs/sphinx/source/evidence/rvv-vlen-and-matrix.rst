RVV VLEN matrix and tier ledger
===============================

.. admonition:: Scope of this page

   **Answers:** how the RVV done cells were checked at QEMU VLEN 128, 256 and
   512, what the runtime platform query reports, and how the 22 ``todo`` and 19
   ``na`` RVV matrix cells are accounted for.
   **Not here:** silicon timing, throughput claims or a promise to implement the
   open RVV cells without the D-07 trigger.

VLEN matrix evidence
--------------------

``.github/project/qa/prep/vlen_matrix.py`` compiles
``vlen_matrix_probe.c`` with the house ``rv-toolchain/14.3.rel1`` Linux compiler
(``riscv64-buildroot-linux-gnu-gcc`` 14.3.0) and runs it under
``qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=N``. The probe calls all 23
RVV ``done`` cells against their scalar reference using the existing parity
contract (bitwise where the GTest parity file says bitwise, float window for
``exp``/``tanh``/``sum``/``fc``) and checks that
``infr_backend_platform_query().vlen_bits`` reports the runtime width rather
than only the compile-time floor. The committed record is
``.github/project/qa/prep/vlen_matrix_result.json``:

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - VLEN
     - recorded result
   * - 128
     - ``VLEN_MATRIX_OK vlen=128 platform_vlen=128 cells=23``
   * - 256
     - ``VLEN_MATRIX_OK vlen=256 platform_vlen=256 cells=23``
   * - 512
     - ``VLEN_MATRIX_OK vlen=512 platform_vlen=512 cells=23``

``--check`` verifies the committed record against the current matrix and the
house ``rv-toolchain/14.3.rel1`` compiler identity; ``--selftest`` proves a stale
matrix review, a non-house toolchain record and a wrong expected VLEN are
rejected. The runtime-width report is implemented by executing ``vsetvli`` in
``backend_registry.c`` (falling back to ``__riscv_v_min_vlen`` when no GNU-style
inline asm is available); the check is a correctness/ISA fact, not a qemu-time
measurement.

Toolchain regression boundary
-----------------------------

The committed record names the Linux compiler from the pinned house package
``rv-toolchain/14.3.rel1`` (``riscv64-buildroot-linux-gnu-gcc`` reporting
14.3.0). A second compiler candidate is not currently pinned or installed in the
tree; adding one is a toolchain upgrade with the same rebuild/parity/record
update as the house package, not an implicit claim that any RISC-V GCC works.
The bare-metal xpack compiler in the same recipe reports 14.2.0 (see
``toolchains.json`` and G-437) and is not silently substituted for the Linux
VLEN leg.

RVV matrix ledger
-----------------

The current matrix has 23 RVV ``done`` cells (the 23 checked above), 22
``todo`` cells and 19 ``na`` cells:

- **16 ``todo`` fp16 cells:** ``relu``, ``fc``, ``add``, ``mul``, ``sub``,
  ``maximum``, ``minimum``, ``div``, ``leaky_relu``, ``exp``, ``shift``,
  ``rsqrt``, ``tanh``, ``sum``, ``scale`` and ``max``. They remain open for the
  D-line FP16 vector work; scalar FP16 cells are already present.
- **6 ``todo`` int8 cells:** ``add/int8/tensor``, ``mul/int8/tensor``,
  ``sub/int8/tensor``, ``lut/int8/tensor``, ``minimum/int8/none`` and
  ``scale/int8/tensor``. They remain open under the D-07(a) boundary: in-tree
  RVV stays the bare-metal fallback/oracle while SoC int8 acceleration belongs
  to XNNPACK; expanding the in-tree RVV cells needs the real bare-metal V
  product trigger.
- **19 ``na`` cells:** recorded in the result JSON by name (gradient rows,
  ``requant``, int4 group cells, ``copy``/``sigmoid``/``softmax_row``,
  ``dwconv3x3``). They are not-applicable for this tier rather than silently
  pending work.

Bare-metal V boundary
---------------------

Under owner decision D-07(a), in-tree RVV remains the bare-metal fallback and
parity oracle, while SoC accelerated cells stay on the XNNPACK side. The 22
open cells above are therefore an explicit trigger backlog, not an unrecorded
implementation gap; adding in-tree RVV conv/dwconv or expanding the todo cells
needs the real bare-metal V product trigger (D-07(b)) before any matrix row is
reopened.

No performance value on this page comes from qemu time; the VLEN rows are
correctness and ISA evidence only.
