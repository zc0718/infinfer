Same .infr, three backends: scalar, SIMD or vendor
==================================================

.. admonition:: Scope of this page

   **Answers:** how the same ``.infr`` graph can select scalar, SIMD or vendor
   acceleration without changing its bytes, how the C/C++ program chooses a tier, and
   where the public evidence stops.
   **Not here:** vendor SDK internals, internal benchmark ledgers, or a promise of
   vendor-silicon parity that has not been measured.

**The model artifact stays fixed; the implementation tier is a build/init-time policy,
and the scalar reference remains the definition of correctness for every tier.**

**Where it ran:** tier parity evidence on host and emulated targets; vendor-board boot
on named emulator models. Vendor silicon parity and a wall-clock speedup claim are
**not yet** measured.

.. _fig-vendor-tiers:

.. figure:: ../../images/OUT_arch_04-kernel-tiers.svg
   :alt: Graph node selecting scalar, platform SIMD or vendor backend through the kernel contract
   :width: 92%

   How one graph node reaches scalar, platform SIMD or an optional vendor backend
   through the declared kernel cells. The figure does **not** show a benchmark result,
   a vendor-specific speedup, or an implementation of every operator in every backend;
   it shows the selection contract.

One idea
--------

Portability is not only about the model file; it is also about the implementation that
executes each node. infinfer separates the two. The ``.infr`` artifact names operators,
tensors and quantization; the kernel matrix declares which operator × dtype ×
quantization cells exist and which tiers implement them. At initialisation, the
application chooses a tier policy:

- **scalar** — the small reference implementation and the correctness definition;
- **platform SIMD** — auto-vectorized C, x86 SIMD, Arm NEON, Cortex-M DSP/MVE or
  RISC-V Vector, when the build and target support it;
- **vendor** — an optional backend such as CMSIS-NN or XNNPACK behind the same
  contract.

The policy is a preference, not a promise: if a requested tier has no row for a cell,
the dispatcher falls back per cell to the scalar reference. A graph does not change a
line when you move it from a laptop to a Cortex-M board or to an application
processor; only available tiers and memory sizing change.

Minimal C/C++ example
---------------------

The application sets the tier once at init, then opens and runs the same artifact as
the scalar build. The two binaries differ only in the linked SDK build and the tier
policy constant.

.. code-block:: cpp

   #include <infinfer/infinfer.h>
   #include <stdio.h>
   #include "graph_model.h"          // xxd -i graph_model.infr > graph_model.h

   #ifndef USE_VENDOR
   #define USE_VENDOR 0
   #endif

   static infr_graph_slot slots[INFR_GRAPH_MAX_SLOTS];
   static infr_graph_node nodes[INFR_GRAPH_MAX_NODES];
   static uint32_t edges[1024];
   static uint64_t params[PARAM_WORDS];
   static unsigned char workspace_mem[WORKSPACE_BYTES];
   static unsigned char state_mem[STATE_BYTES];

   int main(void)
   {
       infr_kernel_init();
       if (USE_VENDOR) {
           infr_kernel_set_tier(INFR_TIER_VENDOR);
       }

       infr_blob_graph blob{};
       infr_blob_graph_open(graph_model_infr, graph_model_infr_len, &blob);
       infr_blob_plan plan{};
       infr_blob_graph_plan(&blob, &plan);
       infr_blob_graph_build(&blob, slots, plan.slot_count, nodes, plan.node_count,
                             edges, plan.edge_count, params, plan.param_bytes);

       infr_workspace ws{};
       infr_state_region state{};
       infr_workspace_init(&ws, workspace_mem, sizeof workspace_mem);
       infr_state_init(&state, state_mem, sizeof state_mem);

       infr_graph graph{};
       infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, plan.slot_count,
                       nodes, plan.node_count, &ws, nullptr, &state);
       infr_blob_graph_constants(&blob, &graph);
       infr_state_seal(&state);

       // copy the same fixed input into the input slot, then run
       infr_graph_forward(&graph);
       // read the same output slot and print a compact digest over UART/stdout
       printf("tier=%s\r\n", USE_VENDOR ? "vendor-or-fallback" : "default");
       for (;;) { /* periodically print the output digest */ }
   }

Build, flash, run
-----------------

1. Convert the artifact once: ``xxd -i graph_model.infr > graph_model.h``.
2. Build the scalar/default firmware:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 -DUSE_VENDOR=0 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm \
        -Wl,-T,linker.ld -o graph_scalar.elf

3. Build the vendor-enabled firmware against the SDK build that includes the vendor
   backend, with the same source and the same artifact:

   .. code-block:: sh

      arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -std=c11 -DUSE_VENDOR=1 \
        -I"$INFER_INCLUDE" main.c -L"$INFER_LIB_VENDOR" -linfinfer -lm \
        -Wl,-T,linker.ld -o graph_vendor.elf

4. Flash each image, collect its output digest over UART, and compare them. If a cell
   is not implemented by the requested tier, the dispatcher falls back to scalar for
   that cell; the output should still match the scalar reference.

What is proven today
--------------------

- **One correctness definition.** Every vector/DSP tier cell declared in the kernel
  matrix is compared with the scalar row: bit equality for elementwise/integer cells
  and a relative window for accumulating cells.
- **Cross-target parity evidence.** The public evidence records seven built targets and
  62 kernel-cell comparisons across Arm NEON, Cortex-M and RISC-V Vector tiers; every
  cell is exercised over a corpus of lengths, not a single shape.
- **Named-board boot.** Vendor board models boot the same image in an emulator and
  report their verdict; this is an emulated board model, not a silicon throughput
  measurement.
- **Fallback is explicit.** Asks for a tier this build cannot provide degrade per cell
  to the scalar reference rather than failing the graph.

Honest edge
-----------

- **Not a vendor-silicon parity claim.** Vendor backend parity on a physical part is
  **not yet** measured; the public tier-parity evidence covers the compiled platform
  tiers and the emulated target path.
- **Not a speedup claim.** This page publishes no internal benchmark ratio and no
  wall-clock acceleration number. The reason to choose a tier is policy and measured
  parity on the target you care about; benchmark numbers must be measured on that part
  under a stated workload.
- **Not every operator in every backend.** A backend may implement a subset of the
  matrix; missing cells fall back to scalar. Check the capability matrix for the
  declared cells.
- **Not a runtime CPU probe.** The default tier comes from what the build compiled, not
  from probing a CPU. A build that disables an ISA registers no row for it.
- **Not a replacement for your own acceptance test.** Run the same artifact and the
  same input through the chosen tier on the actual board and compare against the
  scalar reference.

Deep dive
---------

- The abstract tier/dispatch design is in
  :doc:`../architecture/kernels-and-adaptation`.
- Build a scalar port first, then bring up a platform or vendor tier with the
  acceptance checklist in :doc:`../guides/build-port-board`.
- Read the parity and evidence-level rules in
  :doc:`../guides/verify-measure-claim`; the generated record is in
  :doc:`../evidence/evidence`.
