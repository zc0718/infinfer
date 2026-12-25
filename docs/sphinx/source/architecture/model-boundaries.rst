Models, coverage and extension boundaries
=========================================

.. admonition:: Scope of this page

   **Answers:** which model layers and structures are in scope, which decoder
   features the canonical models cover, how real-model evidence is bounded, and
   how future model structures extend or get refused by the flat graph core.
   **Not here:** tokenizer, chat template or sampler implementations; throughput
   or accuracy claims; or the graph, plan, memory and kernel contracts covered
   by :doc:`graph-and-memory` and :doc:`kernels-and-adaptation`.

Decoder scope
-------------

The decoder inference graph is in scope: embedding, normalisation, RoPE,
attention and KV cache, projections, activation and residual nodes, and the dtype
and external-weight storage rules they use. A tokenizer, chat template, sampler,
unbounded dynamic shapes, general control flow and a training framework remain out
of scope and outside the public ABI. A finite plan-time shape table (class E) is
supported as a bounded structural exception; F host orchestration stays outside
the ABI. Examples in ``test_package`` keep those layers on the example side while
driving the decoder artifact through the public graph path.

The canonical decoder model is ``minimind-3``: a Qwen3 decoder with embedding,
RMSNorm, head-dimension QK norm, full RoPE, grouped-query attention, KV cache,
SwiGLU and tied embeddings. It has 63,912,192 parameters in 127,824,384 F16
weight bytes. That is an application-class **SoC** target, not an MCU target; the
small MCU decoder fixture exists to exercise graph plumbing, not to claim that a
multi-megabyte decoder fits a microcontroller. The tracked SoC profile provides
512 slots and 512 nodes for the canonical decoder.

``EleutherAI/pythia-14m`` is smaller (14,067,712 parameters, 28,135,424 F16
bytes) but is a GPTNeoX model that needs GELU, partial RoPE lowering, layer norm,
attention bias and a parallel residual. Its extra features are legacy GPTNeoX
semantics rather than the modern decoder features this runtime targets, and it is
still multi-megabyte. It remains a secondary compatibility probe, not a reason to
add operators by itself.

BF16 remains untriggered. ``minimind-3`` is F16; casting its weights to BF16 is
derived data, not a genuine BF16 consumer. The candidate record is
``HuggingFaceTB/SmolLM2-135M`` (134,515,008 parameters, 269,030,016 BF16 bytes),
also an SoC-class model; BF16 arithmetic stays open until a real BF16 model and
the corresponding kernel cells exist.

Feature coverage
----------------

.. list-table::
   :header-rows: 1
   :widths: 26 25 25 24

   * - Feature
     - minimind-3
     - minimind2-small
     - Pythia-14m
   * - Embedding
     - supported
     - supported
     - supported
   * - RMSNorm
     - supported
     - supported
     - not used
   * - Full RoPE
     - supported
     - supported
     - not used
   * - QK norm
     - supported
     - not assessed
     - not used
   * - Grouped-query attention
     - supported
     - supported
     - not used
   * - KV cache
     - supported
     - supported
     - supported
   * - SwiGLU / SiLU gate
     - supported
     - supported
     - not used
   * - Tied embedding / lm_head
     - supported
     - not assessed
     - not used
   * - LayerNorm
     - not used
     - not used
     - supported
   * - GELU activation
     - not used
     - not used
     - needs op
   * - Partial RoPE
     - not used
     - not used
     - needs lowering
   * - Attention bias
     - not used
     - not used
     - supported
   * - Parallel residual
     - not used
     - not used
     - supported

The table describes the operator vocabulary, not end-to-end proof. The generated
capability matrix currently marks 14 ``minimind-decode`` rows proven and leaves
``layer_norm``, ``matmul`` and ``attention_cache`` planned. The real-model
evidence below is prompt-forward only and does not claim a real decode-with-cache
run.

What has been measured
----------------------

- **Structural plan:** the real ``minimind-3`` source graph has 273 slots and 179
  nodes with 90 external F16 weight records; the translated plan has 289 slots,
  195 nodes and 569 edges. The default 256/256 profile is 33 slots short, while
  the 512/512 SoC profile fits; after binding external weights the workspace is
  433,664 B and state is 5,252 B, with no weight copies.
- **F16 prompt forward:** four prompt tokens produce 25,600 logits with maximum
  absolute difference 0.0424 against the float32 reference (tolerance 0.1) and
  identical argmax at all four positions. The same result is reproduced by an
  AArch64 Linux/QEMU leg with workspace 1,734,656 B and state 21,008 B.
- **INT4 weight forward:** 56 transformer matrices quantised to packed group-32
  INT4 weights (29,491,200 B packed plus 7,372,800 B scales) run the same
  four-token prompt with maximum absolute difference 4.43e-5 and identical
  argmax. The graph has 235 nodes and 385 slots; the container is 56,668,032 B
  with a 239,398,912 B workspace floor and 56,625,168 B state floor.

These are structural, accuracy and emulator-correctness observations only: they
do not claim a decode-with-cache loop, a full accuracy benchmark, int8/int4
activation requantisation, or silicon throughput. The claim records and
reproduction commands live in :doc:`../evidence/gallery`; the operator matrix is
in :doc:`../evidence/capability`.

Model structure extension boundary
----------------------------------

The flat, topologically ordered DAG in ``infr_graph`` is the stable execution
core. New model structures are not packed into existing ``params[4]`` slots or
added as silent fields to an existing GRAPH record. They are classified into the
seven labels declared in ``src/spec/vocab.yml`` (``structure_classes_version: 1``):

- **A ``static_dense``:** fixed shapes, fixed topology, one execution per node;
  the baseline flat DAG.
- **B ``stateful_scan``:** a bounded state recurrence or an explicitly declared
  persistent cache state.
- **C ``sparse_conditional``:** a bounded data-dependent choice among a small,
  fixed branch set.
- **D ``irregular_dataop``:** input-dependent indexing, gathering or sampling with
  explicit bounds.
- **E ``bounded_shape``:** one artifact with a finite declared set of allowed
  runtime shapes selected at plan time.
- **F ``host_orchestration``:** host-side tokenizer, sampler, scheduling, loop
  state or pre/post-processing, outside the graph ABI.
- **G ``deploy_envelope``:** external weights, profile capacity, backend
  conditions and dtype/quant storage rules that bound deployment.

A is the baseline for graph-internal classes B-E. A structure is carried by one
of four interfaces:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Carrier
     - Contract
   * - E1 controlled capsule
     - A trusted compiled-in handler with an explicit operator declaration,
       parameter record, scalar reference and tests; no arbitrary code is loaded
       or interpreted. B, C and D use this carrier.
   * - E2 extension region
     - Reserved as a boundary only: a required but unknown extension fails closed
       before planning or execution. A general region or plan subgraph is not
       implemented.
   * - E3 host contract
     - Host-only examples and contracts for orchestration (F); no public ABI,
       graph operator or library symbol is added.
   * - E4 profile envelope
     - Required capabilities, build-profile capacities and budgets, external
       weight storage and dtype/quant cells (G and deployment conditions).

The runtime provides the rejection half and the initial bounded paths:

- ``INFRMETA`` records can require an operator, dtype, feature, backend or
  extension with a minimum version (``INFR_META_REQUIRE_*``).
- ``infr_container_check_requirements`` returns an ``infr_capability_gap`` naming
  the missing capability, its kind, required version and supported version.
- ``infr_blob_graph_open`` fails closed before planning or execution while a
  required capability is missing; optional extensions are retained or skipped by
  their flags instead of being interpreted as part of the flat graph.
- ``infr_container_extension_find`` decodes the fixed ``INFR_META_EXTENSION``
  descriptor payload (kind, element/pack bits, group semantics, capability name
  and version) and ``infr_extension_query`` matches it against an explicit target
  capability set. An extension-free target reports ``supported_version == 0``
  against ``required_version``; a packed format declared as a scalar dtype is
  refused by name rather than reusing a built-in dtype code.
- A finite shape table uses META kind 8 and feature ``shape_table@1`` (schema 1,
  at most 16 entries). The payload is a 16-byte header plus entries with a u32
  override count and 24-byte overrides naming runtime slots only; constant slots
  keep their payload shape. ``infr_container_shape_table_count``,
  ``infr_container_shape_slot_count`` and ``infr_container_shape_slot_at`` query
  the table without allocating; ``infr_blob_graph_shape_count``,
  ``infr_blob_graph_plan_shape`` and ``infr_blob_graph_build_shape`` bind one
  allowed shape at plan time. Unbound plan/build entry points refuse a
  shape-table image with ``INFR_ERR_INVALID_ARGUMENT``; fixed-shape artifacts keep
  their old path unchanged.
- Three built-in composed operators carry the initial graph-internal extension
  vocabulary: ``stateful_scan`` (code 37, B), ``sparse_conditional`` (code 38, C)
  and ``gather`` (code 39, D). They declare ``fp32/none``, EVAL-only execution
  and an explicit no-gradient reason; ``infr_scan_params`` and ``infr_route_params``
  are additive public parameter records.

The initial structural support is summarized by six extensions:

.. list-table::
   :header-rows: 1
   :widths: 18 12 14 56

   * - Extension
     - Classes
     - Carrier
     - Structural fixture and deployment envelope
   * - ``deploy_min``
     - A, G
     - envelope
     - 65 slots / 65 nodes with one external-weight record; accepted by default and
       SoC profiles, refused by the two MCU profiles.
   * - ``scan_min``
     - A, B
     - capsule
     - Bounded recurrence over input rows, per-lane factors, initial state and
       output rows; accepted by all four profiles.
   * - ``route_min``
     - A, C
     - capsule
     - Top-1 selection over two same-shaped branches, ties to the lower index;
       accepted by all four profiles.
   * - ``sample_min``
     - A, D
     - capsule
     - Rank-2 f32 data with rank-2 int32 coordinates and fixed zero fill outside
       bounds; accepted by all four profiles.
   * - ``shape_min``
     - A, E
     - capsule
     - Allowed shapes ``[4]`` and ``[2048]`` with workspace 48 / 24,576 B;
       accepted by default, M4 and SoC profiles, refused by the small MCU profile.
   * - ``host_loop_min``
     - F
     - host
     - Host-only tokenizer, greedy sampler and three-step decode loop over a fixed
       static graph; no public ABI symbol.

All seven structure classes have structural fixtures and tests. This is structural
coverage: it is not a claim of model accuracy, throughput, latency or silicon
performance, and it does not turn the runtime into a general control-flow or
dynamic-shape engine.

Compatibility rules
-------------------

.. list-table::
   :header-rows: 1
   :widths: 24 27 27 22

   * - Change
     - Representation
     - Compatibility rule
     - What must version
   * - Existing flat graph and v2-v8 artifacts
     - Current ``INFRKAT`` GRAPH and container readers
     - Stay readable; no layout change
     - Nothing; old fixtures keep passing
   * - New scalar operator
     - Operator manifest entry plus handler/kernel registration
     - Additive; unknown operator named in a capability gap
     - Manifest/generated tables and operator version, not the DAG layout
   * - New scalar dtype or packed weight format
     - Dtype descriptor or extension record; packed formats stay separate from
       scalar dtype
     - Additive; unknown dtype refused without guessing byte width
     - Descriptor and requirement version; existing ``infr_dtype`` values stay
   * - New backend capability
     - Backend descriptor and ``INFR_META_REQUIRE_BACKEND``
     - Optional backend may be absent; required backend fails closed with a named
       gap
     - Descriptor capability version
   * - New node attribute on an existing operator
     - Versioned attribute record with tag, type, length and version
     - Bounded parse; unknown required attribute refused, optional attribute
       follows its flag
     - Operator attribute schema version
   * - Bounded shape table (class E)
     - META kind 8 plus feature ``shape_table@1`` and additive bound plan API
     - Old runtime refuses the required feature by name; a capable runtime plans
       one of the finite allowed shapes
     - Shape-table schema version and additive plan ABI
   * - Initial structure capsules (B, C, D)
     - Manifest operator row, handler mode and additive parameter record
     - Additive; unknown operator or required capability fails closed
     - Operator version and public contract version
   * - General control flow, subgraph, unbounded dynamic shape or variable arity
     - New GRAPH version or extension region plus additive plan/region contract
     - Old runtime refuses the required feature by name; a capable runtime plans
       it explicitly
     - GRAPH wire version and additive plan ABI

The boundary is intentionally narrow. A-G classification and the initial bounded
carriers are implemented; a general region or plan subgraph, unbounded dynamic
shapes, general IF/WHILE control flow, arbitrary extension code and full model
families such as Mamba, MoE, SAM or diffusion remain future work. A new structure
is added only when a real model and a classification audit require it. It uses
only additive declarations and versioned records, must not change the old flat
graph layout, put structural data in ``params[4]``, allocate on an MCU core, or
fall back silently when a required capability is absent.

Where to go next
----------------

- **Artifact, plan, graph and memory:** :doc:`graph-and-memory`.
- **Kernel contracts, backends and adaptation:** :doc:`kernels-and-adaptation`.
- **Scope and deliberate refusals:** :doc:`../getting-started/scope`.
- **How to add a bounded structure extension:** :doc:`../development/add-a-structure-extension`.
- **The smaller MCU decoder fixture:** :doc:`../showcase/mcu-decoder`.
- **Evidence and measurements behind the claims:** :doc:`../evidence/gallery`.
