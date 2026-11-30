Scope and boundaries
====================

What this library is, what it refuses to be, and why the refusals are part of the design rather
than a backlog. Each line below is checkable against the code: the third column says where.

这个库是什么、明确不做成什么，以及为什么"不做"是设计的一部分而不是待办。每一行都可以对着代码
核对：第三列说明去哪儿核对。

What it is
----------

A kernel and graph runtime for inference on parts with 64 KiB of RAM and no allocator: C11 kernels
behind one registry, a fp32 graph executor that rebuilds its own arena layout from the blob, and a
per-tier dispatch table. The operators are enumerated by :doc:`capability`, which is generated from
the same matrix the tests read.

一个面向"64 KiB RAM、没有分配器"那颗芯片的内核与图运行时：C11 内核挂在同一个注册表后面，fp32
图层执行器自己从 blob 重新推出 arena 布局，档位分发是一张表。算子由 :doc:`capability` 枚举，而
那一页与测试读的是同一份矩阵。

What it is not
--------------

.. list-table::
   :header-rows: 1
   :widths: 26 52 22

   * - Not offered
     - Reason
     - Where it is stated

   * - Dynamic allocation on the MCU path
     - An allocator is the caller's; the executor borrows a buffer and hands it back, which is why
       every operator's scratch is rewound and asserted at zero.
     - ``include/infinfer/runtime/workspace.h``, the KAT chains' workspace check

   * - Shapes or strides in the kernel signature
     - A kernel sees ``element_count`` and one quantisation struct. Shape lives in the graph layer,
       so a new operator cannot invent a second shape vocabulary.
     - ``include/infinfer/kernel/kernel.h``

   * - A full ONNX operator set
     - The subset is enumerated in the matrix, and the importer refuses the rest **by name** with a
       written reason, so "not supported" is a message rather than a silent number.
     - ``.github/project/qa/prep/onnx_subset.py``

   * - Arbitrary graphs and dynamic shapes
     - The blob's node record carries a fixed ten references and its slots are fixed at build time;
       a graph that does not fit is refused at parse time.
     - ``.github/project/qa/prep/blobfmt.py``

   * - LLMs on an MCU
     - Memory, not kernels, is the binding constraint; the MCU tier promises the conv/fc/recurrent
       families and nothing beyond them.
     - ``workspace/PLAN-2026-11-25.md`` §6, item 10

   * - A training framework
     - The execution modes are ``EVAL``, ``GRAD`` and ``STEP`` with a caller-owned tape; there is no
       optimiser, no dataset loop and no QAT.
     - ``workspace/PLAN-2026-11-25.md`` §2.3, §6 item 13

How the refusals are kept honest
--------------------------------

A refusal is only worth something if a test can see it. Three mechanisms, all in the gate suite:

一条"拒绝"只有在测试能看见它时才有价值。三道机制，都在门禁里：

- **The matrix is the single source.** A capability that is claimed without a test that judges it
  fails ``census_gate``; a page that drifts from the matrix fails ``capability_surface.py --check``.
- **Every gate proves it can go red.** ``ci.sh`` runs each gate twice, once against the real tree and
  once against a fixture built to break exactly that rule (``--selftest``).
- **Expectations come from outside where possible.** The layered operators are compared against the
  generator's own Python, the ONNX-shaped LSTM step against ONNX Runtime, and the tier rows against
  the scalar row on the same target -- never against a second run of the code under test.

- **矩阵是唯一事实。** 没有测试判定的能力过不了 ``census_gate``；与矩阵漂移的页面过不了
  ``capability_surface.py --check``。
- **每道门禁都证明自己能红。** ``ci.sh`` 把每道门禁跑两次：一次对着真树，一次对着"专门破坏这条
  规则"的夹具（``--selftest``）。
- **期望值尽量来自外部。** 分层算子对着生成器自己的 Python 比，ONNX 形状的 LSTM 步进对着
  ONNX Runtime 比，档位行对着同一目标上的 scalar 行比——从不与被测代码的第二次运行比。
