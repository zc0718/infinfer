Evidence: the numbers here are recomputed, not typed
====================================================

.. admonition:: Scope of this page

   **Answers:** which numbers on this site are recomputed by a check, what each number
   means, and where the check lives.
   **Not here:** the capability declaration or measured tier speeds; those live in
   :doc:`capability` and :doc:`performance`.

A page of claims is worth what its provenance is worth, so the numbers this site depends on
are published together with the check that keeps them true. Each one is produced by a gate
in ``.github/project/`` that runs in CI, and each gate is red when the number drifts in
**either** direction: down means a capability was withdrawn, up means the recorded value
is stale.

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
     - **145**
     - every operator the model uses is a row of ``matrix.yml``
   * - models a **graph node** can run
     - **145**
     - every operator has a body the registry can dispatch; 0 of the covered models need a direct routine call instead
   * - of those, fully differentiable
     - **129**
     - every operator has a proven gradient; 101 are graphs of pure arithmetic with no weight to train
   * - **usable: differentiable and has a weight**
     - **28**
     - the only number worth quoting -- 19% of what a graph can run

Two corrections are part of that table, not footnotes to it.

**Correction 1.** The first version reported ``23 of 71`` and called it the trainable radius.
Twenty of those twenty-three are graphs whose only operator is ``add``, so there is nothing
to train in them. A graph with no weight is not a small model, it is not a model: the usable
figure is ``28``, roughly seven times smaller.

**Correction 2.** The second version still said ``can run = 145``. A node is
dispatched by asking the kernel registry for a body *by name*, and a composed row had no body
of its own, so the two figures answered different questions: ``145`` covered
against ``145`` a graph can dispatch. They agree today only because the node
vocabulary work is done, and the number that keeps them apart -- ``0`` models
that need a routine call rather than a graph -- is the one to watch, not the coincidence.

The operators that block the most models:

.. list-table::
   :header-rows: 1
   :widths: 30 10 60

   * - operator
     - models
     - why a graph cannot dispatch it
   * - ``custom``
     - 3
     - a vendor-specific operator: the blob carries it as opaque bytes, so there is no body to dispatch and no row that could name one
   * - ``cast``
     - 2
     - deferred in the importer with a measured reason (the corpus's four casts convert int8 to float on a channel the blob vocabulary does not have)
   * - ``call_once``
     - 1
     - state: the operator exists to run its body once and keep the result across calls
   * - ``if``
     - 1
     - control flow: a node is a pure function of its operands, and a branch is not

Do this project's own models fit a graph?
-----------------------------------------

Each row is a blob this repository ships a fixture for, decoded with the writer's own node
reader -- so the operator set is what the artifact contains, not what a chain is described as
containing. Of **40** blobs, **39** can be built as a graph at all, and
**8** can be trained. That is the boundary the table above measures on a corpus of
someone else's models, stated on our own.

.. list-table::
   :header-rows: 1
   :widths: 22 10 10 10 48

   * - fixture
     - graph
     - trainable
     - usable
     - operators
   * - ``fc_i4group``
     - yes
     - no
     - no
     - ``dequantize_i4``, ``fc``
   * - ``hello_i8``
     - yes
     - yes
     - yes
     - ``fc``
   * - ``i8_concat``
     - yes
     - no
     - no
     - ``concat``
   * - ``i8_math``
     - yes
     - yes
     - no
     - ``add``, ``softmax``, ``sub``
   * - ``i8_struct``
     - yes
     - no
     - no
     - ``concat``, ``max_pool2d``, ``resize``, ``slice``, ``transpose``
   * - ``i8_wide``
     - yes
     - yes
     - yes
     - ``fc``
   * - ``k1_mlp3``
     - yes
     - yes
     - yes
     - ``fc``
   * - ``k2_conv_micro``
     - yes
     - no
     - no
     - ``conv2d``, ``fc``, ``max_pool2d``, ``mean``
   * - ``k2_i8_conv``
     - yes
     - yes
     - yes
     - ``conv2d``
   * - ``k4_slice``
     - yes
     - yes
     - no
     - ``slice``
   * - ``concat``
     - yes
     - no
     - no
     - ``concat``
   * - ``div``
     - yes
     - yes
     - no
     - ``div``
   * - ``layer_norm``
     - yes
     - yes
     - no
     - ``layer_norm``
   * - ``maximum``
     - yes
     - yes
     - no
     - ``maximum``
   * - ``minimum``
     - yes
     - yes
     - no
     - ``minimum``
   * - ``pad``
     - yes
     - yes
     - no
     - ``pad``
   * - ``resize``
     - yes
     - no
     - no
     - ``resize``
   * - ``softmax``
     - yes
     - yes
     - no
     - ``softmax``
   * - ``sub``
     - yes
     - yes
     - no
     - ``sub``
   * - ``transpose``
     - yes
     - yes
     - no
     - ``transpose``
   * - ``k6_lstm``
     - no
     - no
     - no
     - ``lstm``
   * - ``k_i8_conv_fc``
     - yes
     - yes
     - yes
     - ``conv2d``, ``fc``
   * - ``kvdecode``
     - yes
     - no
     - no
     - ``attention``, ``attention_cache``, ``concat``
   * - ``leaky_relu``
     - yes
     - yes
     - no
     - ``leaky_relu``
   * - ``lstm_fused``
     - yes
     - no
     - no
     - ``lstm_fused``
   * - ``lut_blob``
     - yes
     - no
     - no
     - ``lut``
   * - ``matmul``
     - yes
     - yes
     - no
     - ``matmul``
   * - ``matmul_onnx``
     - yes
     - yes
     - no
     - ``matmul``
   * - ``minimind_blob``
     - yes
     - yes
     - yes
     - ``add``, ``attention``, ``embedding``, ``fc``, ``mul``, ``rms_norm``, ``rope``, ``transpose``
   * - ``minimind_blob_nano``
     - yes
     - yes
     - yes
     - ``add``, ``attention``, ``embedding``, ``fc``, ``mul``, ``rms_norm``, ``rope``, ``transpose``
   * - ``minimind_decode``
     - yes
     - no
     - no
     - ``add``, ``attention_cache``, ``concat``, ``embedding``, ``fc``, ``mul``, ``rms_norm``, ``rope``, ``transpose``
   * - ``minimind_decode_nano``
     - yes
     - no
     - no
     - ``add``, ``attention_cache``, ``concat``, ``embedding``, ``fc``, ``mul``, ``rms_norm``, ``rope``, ``transpose``
   * - ``minimind_q8``
     - yes
     - no
     - no
     - ``add``, ``attention``, ``dequantize``, ``embedding``, ``fc``, ``mul``, ``rms_norm``, ``rope``, ``transpose``
   * - ``mixed_boundary``
     - yes
     - no
     - no
     - ``dequantize``, ``quantize``
   * - ``onnx_subset``
     - yes
     - yes
     - yes
     - ``conv2d``, ``div``, ``fc``, ``maximum``, ``mean``, ``minimum``, ``mul``, ``sub``
   * - ``seg_head``
     - yes
     - no
     - no
     - ``conv2d``, ``transpose_conv``
   * - ``seg_mask``
     - yes
     - no
     - no
     - ``conv2d``, ``fc``, ``matmul``, ``mean``, ``transpose_conv``
   * - ``svdf``
     - yes
     - no
     - no
     - ``svdf``
   * - ``transconv``
     - yes
     - no
     - no
     - ``transpose_conv``
   * - ``transconv_i8``
     - yes
     - no
     - no
     - ``transpose_conv``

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
