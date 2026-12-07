Evidence: the numbers here are recomputed, not typed
====================================================

A page of claims is worth what its provenance is worth, so the numbers this site depends on
are published together with the check that keeps them true. Each one is produced by a gate
in ``.github/project/`` that runs in CI, and each gate is red when the number drifts in
**either** direction: down means a capability was withdrawn, up means the recorded value
is stale.

本页上的每个数都由 ``.github/project/`` 里的门禁在 CI 中重算，并且**两个方向**漂移都会
变红：变小说明能力被撤走，变大说明记录过期。数字与保住它的检查放在一起，读者才能判断
该不该信。

How far differentiability reaches
---------------------------------

Corpus: **149** ``.tflite`` models, corpus digest ``fe093a2ea51c0458``. The vocabulary
is this project's own matrix -- no model is judged against a second list.

.. list-table::
   :header-rows: 1
   :widths: 40 8 52

   * - quantity
     - value
     - what it means
   * - models the matrix covers
     - **71**
     - every operator the model uses is a row of ``matrix.yml``
   * - models a **graph node** can run
     - **30**
     - every operator has a body the registry can dispatch; 41 of the covered models need a direct routine call instead
   * - of those, fully differentiable
     - **23**
     - every operator has a proven gradient; 20 are graphs of pure arithmetic with no weight to train
   * - **usable: differentiable and has a weight**
     - **3**
     - the only number worth quoting -- 10% of what a graph can run

Two corrections are part of that table, not footnotes to it.

**Correction 1.** The first version reported ``23 of 71`` and called it the trainable radius.
Twenty of those twenty-three are graphs whose only operator is ``add``, so there is nothing
to train in them. A graph with no weight is not a small model, it is not a model: the usable
figure is ``3``, roughly seven times smaller.

**Correction 2.** The second version still said ``can run = 71``. A node is
dispatched by asking the kernel registry for a body *by name*, and a composed row has no body
of its own, so 41 of those models cannot be reached by a graph at all. The
figure is ``30``.

The operators that block the most models:

.. list-table::
   :header-rows: 1
   :widths: 30 10 60

   * - operator
     - models
     - why a graph cannot dispatch it
   * - ``strided_slice``
     - 37
     - not implemented as an operator at all
   * - ``conv2d``
     - 25
     - composed: the geometry lives in a routine, and a node carries no parameters
   * - ``leaky_relu``
     - 23
     - not implemented as an operator at all
   * - ``pad``
     - 20
     - composed: filling a border is a layer rule, not a kernel contract

Reuse of a new requirement
--------------------------

A second measured claim: how much of a new requirement was already in the tree. The unit is a
*capability unit*, not a line of code -- a line count answers the wrong question, because
reusing an 8,000-line reader says 95% while a missing contract rule says 99%. The manifest
behind the table contains no classifications: each unit names facts, and the gate reads them
at the baseline commit and again in the worktree.

.. list-table::
   :header-rows: 1
   :widths: 18 6 6 6 22 42

   * - reading
     - R
     - M
     - N
     - reuse rate
     - what it says
   * - before the work
     - 7
     - 4
     - 4
     - **73.3%** (pure 46.7%)
     - units that were already there, there but needing a change, and new
   * - after the work
     - 15
     - 0
     - 0
     - **100.0%** (pure 100.0%)
     - the same units once it landed: the cold-start rate for the next one

That left column is why the account is worth publishing at all: the intuition it replaced was
30%. The measured figure was ``73.3%`` -- the guess was wrong by more than a factor of two,
and no amount of arguing about it would have found that out.

What recomputes what
--------------------

.. list-table::
   :header-rows: 1
   :widths: 30 28 42

   * - number
     - gate
     - what makes it red
   * - the three reach figures
     - ``grad_coverage_gate.py``
     - a ``grad: done`` row withdrawn, or a recorded value that no longer matches
   * - the reuse account
     - ``reuse_gate.py``
     - a unit whose carrier is absent, or a class the tree contradicts
   * - which test judges each operator cell
     - ``census_gate.py`` (R5/R8/R15)
     - a cell with no judge, or a judge that names no real test
   * - what this site says it supports
     - ``capability_surface.py --check``
     - a page that disagrees with ``matrix.yml``
   * - this page
     - ``evidence_surface.py --check``
     - a page that is stale against the files above

None of the numbers on this page is typed by hand. That is the claim; the table above is what
makes it checkable.
