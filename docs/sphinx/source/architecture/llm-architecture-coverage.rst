LLM landing scope and architecture coverage (D-08)
====================================================

.. admonition:: Scope of this page

   **Answers:** which LLM layer is in scope, which model is the canonical
   sufficient-statistic decoder, what size class it targets, and why Pythia-14m
   is only an optional probe.
   **Not here:** a tokenizer, chat template or sampler implementation; a
   throughput claim; or an MCU fit claim for a published multi-megabyte model.

Decision
--------

**D-08 is accepted: the decoder inference graph is in scope; tokenizer, chat
template, sampler, dynamic shapes, control flow and a training framework remain
out of scope and outside the public ABI.** The non-ABI LLM example in
``test_package`` (M1) already keeps tokenizer, template and sampler on the
example side while driving the committed decoder blob through the public graph
path.

The canonical sufficient-statistic model is **``minimind-3``** under the
``minimind-decode`` landing id. It is a Qwen3 decoder with embedding, RMSNorm,
head-dimension QK norm, full RoPE, grouped-query attention, KV cache, SwiGLU and
tied embeddings. Its architecture features are the ones the runtime already
declares in the operator matrix, so it exercises the modern decoder vocabulary
without adding a second LLM framework.

**Model size decides the target class.** ``minimind-3`` has 63,912,192
parameters in 127,824,384 F16 weight bytes. That is an application-class
**SoC** target, not an MCU target. The architecture must not be squeezed onto a
Cortex-M0-class part; the MCU decoder example remains a small fixture for the
operator and graph plumbing. The tracked profile ``soc-aarch64-linux`` (512
slots / 512 nodes, referencing the existing ``qemu-aarch64-linux`` board record)
is the corresponding SoC capacity line.

Architecture matrix
-------------------

The table is the D-08 comparison recorded in
``.github/project/llm-coverage.json`` and checked by
``.github/project/llm_coverage_gate.py``.

.. list-table::
   :header-rows: 1
   :widths: 24 16 18 16 26

   * - Feature
     - minimind-3
     - minimind2-small
     - pythia-14m
     - Note
   * - Embedding
     - supported
     - supported
     - supported
     - ``embedding``
   * - RMSNorm
     - supported
     - supported
     - not used
     - ``rms_norm``
   * - Full RoPE
     - supported
     - supported
     - not used
     - Pythia uses partial RoPE (needs lowering)
   * - QK norm
     - supported
     - not assessed
     - not used
     - rank-3 ``rms_norm`` on head dimension
   * - Grouped-query attention
     - supported
     - supported
     - not used
     - ``attention`` maps query heads to KV heads
   * - KV cache
     - supported
     - supported
     - supported
     - ``attention_cache`` and persistent state slots
   * - SwiGLU / SiLU gate
     - supported
     - supported
     - not used
     - ``silu`` + ``mul`` lowering
   * - Tied embedding / lm_head
     - supported
     - not assessed
     - not used
     - one external embedding slot can feed both nodes
   * - LayerNorm
     - not used
     - not used
     - supported
     - ``layer_norm``
   * - GELU activation
     - not used
     - not used
     - needs op
     - no ``gelu`` row or activation exists in the vocabulary
   * - Partial RoPE
     - not used
     - not used
     - needs lowering
     - would need slice/rope/concat lowering or a new parameter
   * - Attention bias
     - not used
     - not used
     - supported
     - expressible as the optional third ``fc`` operand
   * - Parallel residual
     - not used
     - not used
     - supported
     - expressible with existing ``add`` nodes

Why Pythia-14m is not the canonical model
-----------------------------------------

``EleutherAI/pythia-14m`` is smaller (14,067,712 parameters, 28,135,424 F16
weight bytes) but it is a GPTNeoX model: it needs GELU (no vocabulary row),
partial RoPE (needs lowering) and uses layer norm, attention bias and a parallel
residual. Its extra features are legacy GPTNeoX semantics rather than the modern
decoder features the matrix is trying to cover, and it is still multi-megabyte
rather than an MCU model. It stays a **secondary compatibility probe**; it is
not a reason to add operators by itself. The rule is recorded in
``.github/project/llm-coverage.json`` and checked by the gate.

BF16 boundary
-------------

BF16 remains untriggered. ``minimind-3`` is F16; a cast of its weights to BF16
is derived data and cannot stand in for a genuine BF16 consumer. The candidate
record is ``HuggingFaceTB/SmolLM2-135M`` (134,515,008 parameters,
269,030,016 BF16 bytes), which is also an SoC-class model. BF16 arithmetic cells
and that trigger remain under D-05/C-06 until a real BF16 model is chosen and
the kernel/composed matrix cells exist.

Real-model plan evidence
------------------------

The local-only probe ``.github/project/qa/prep/minimind_plan_probe.py`` reads
the real ``minimind-3`` config and safetensors header, builds a v8 container
with payload-less F16 external weight slots, and runs the product open /
preflight / plan-report APIs. It writes a local audit record and does not run
a forward pass:

.. code-block:: sh

   python3 .github/project/qa/prep/minimind_plan_probe.py --available
   python3 .github/project/qa/prep/minimind_plan_probe.py --write
   python3 .github/project/qa/prep/minimind_plan_probe.py --selftest

Measured on the local ``minimind-3`` checkpoint (SHA-256
``3adf69402b5d22e693151cabadc12528f923c4ba6bf343738aaf13f0892162e8``):

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Observation
     - Value
   * - Source graph
     - 273 slots / 179 nodes; 90 external F16 weight records; 127,824,384 B
   * - Translated plan
     - 289 slots / 195 nodes / 569 edges; 1,292 B parameter arena
   * - Default profile (256/256)
     - preflight returns ``INFR_ERR_BUFFER_TOO_SMALL``; deficit 33 slots
   * - SoC profile (512/512)
     - preflight succeeds; plan report returns ``INFR_OK``
   * - Exact bound workspace
     - 433,664 B after external weights bind (state 5,252 B); no external
       weight bytes are copied
   * - Plan-report caveat
     - the pre-bind ``workspace_floor`` includes the payload-less external
       slots (128,258,048 B); the bound ``infr_workspace_used`` value is the
       real activation footprint
   * - P1 liveness report
     - returns a conservative result (no reuse) for 289 slots / 195 nodes;
       the bounded liveness table covers smaller graphs

The reported numbers are structural plan metrics only. They are not a runtime,
accuracy or performance claim, and the probe exits 3 with a named reason in a
clean clone without the local model or a host C/C++ compiler. The SoC profile
declares a 512 KiB arena budget for the measured 433,664 B bound workspace with
headroom. See :doc:`adr-e6-profile-capacity` for the capacity profile contract
and :doc:`../getting-started/scope` for the general out-of-scope list.

Real-model F16 forward evidence
-------------------------------

The companion local-only probe
``.github/project/qa/prep/minimind_forward_probe.py`` runs the real
``minimind-3`` prompt graph through ``infr_graph_forward`` under the
``soc-aarch64-linux`` profile with real token IDs and RoPE tables. The graph
binds the same 90 external F16 weights and writes its logits for comparison
with the HuggingFace float32 reference. On the local checkpoint, four prompt
tokens produce 25,600 logits with maximum absolute difference **0.0424** against
a **0.1** tolerance and identical argmax at all four positions; the bound
workspace is **1,734,656 B** and state is **21,008 B**. The record is committed
as ``.github/project/qa/measure/minimind_forward.json`` and checked by
``measurement_gate.py`` M8.

The same prompt graph is also executed on the AArch64 SoC target leg by
``.github/project/qa/prep/minimind_soc_run_probe.py``: it cross-compiles
``minimind_plan_harness.cpp`` with the house Arm GNU toolchain
(``aarch64-none-linux-gnu-g++ 11.3.1``) into a static binary, runs it under
``qemu-aarch64 -cpu cortex-a55``, and compares the resulting F16 logits with
the same float32 reference. The target run reproduces max absolute difference
**0.0424** and identical argmax at all four positions, with the same 25,600-logit
leaf. Its committed record is
``.github/project/qa/measure/minimind_soc_run.json`` and is checked by
``measurement_gate.py`` M10.

These are accuracy/emulator-correctness claims for the real F16 prompt forward
only. They do not claim the decode-with-cache loop, a full accuracy benchmark,
or silicon throughput; M10 records no silicon timing or L4/L5 performance.

Real-model INT4 weight-forward evidence
---------------------------------------

The companion local-only probe
``.github/project/qa/prep/minimind_int4_probe.py`` quantises the 56 transformer
block matrices of the real ``minimind-3`` checkpoint to packed group-32 INT4
weights (offset-8 nibbles, low nibble first, 29,491,200 B packed plus
7,372,800 B of scales), inserts a ``dequantize_i4`` boundary node before each
F32 ``fc``, and runs the same four-token prompt through the product v5 graph
executor under ``soc-aarch64-linux``. Against the HuggingFace float32 reference
computed on the same dequantised weights the maximum absolute logit difference
is **4.43e-5** with identical argmax at all four positions; the graph has 235
nodes / 385 slots, a 56,668,032 B container, 239,398,912 B workspace floor and
56,625,168 B state floor. The record is committed as
``.github/project/qa/measure/minimind_int4.json`` and checked by
``measurement_gate.py`` M9.

The committed three-step decode-loop fixture ``minimind_i4_decode`` uses the
same packed format over the tiny MiniMind model and is exercised by
``GraphBlobMinimindI4.DecodeLoopMatchesQuantizedPromptReference``; the
``fci4`` KAT chain passes on host and ``aarch64-linux``. These are weight-only
INT4 storage claims with F32 activations; they do not claim int8/int4
activation requantisation, a real-model decode-with-cache run, or silicon
timing/L4/L5 performance. The host harness wall time recorded in the measurement
JSON is local-only evidence, not a chip claim.
