First run: load one artifact and run one pass
=============================================

.. admonition:: Scope of this page

   **Answers:** the smallest C program that opens a ``.infr`` artifact, plans a graph,
   runs one forward pass and reads an output tensor.
   **Not here:** installing the package (see :doc:`install`), porting a board (see
   :doc:`../guides/build-port-board`) or model conversion (see
   :doc:`../guides/model-to-infr-runtime`).

This is the "blink LED" check for the runtime: one artifact, one input, one forward pass,
one output. If this works on the host, a later board failure is a port/build question
rather than a model-format question.

Prepare an artifact
-------------------

Use any supported ``.infr`` artifact (a small known-good graph is best). Embed the
bytes in the firmware or host program so there is no filesystem dependency:

.. code-block:: sh

   xxd -i model.infr > model.h

The generated header exposes `model_infr` and `model_infr_len`.

Minimal C program
-----------------

.. code-block:: c

   #include <infinfer/infinfer.h>
   #include <stdio.h>
   #include "model.h"                // xxd -i model.infr > model.h

   static infr_graph_slot slots[INFR_GRAPH_MAX_SLOTS];
   static infr_graph_node nodes[INFR_GRAPH_MAX_NODES];
   static uint32_t edges[512];
   static uint64_t params[PARAM_WORDS];
   static unsigned char workspace_mem[WORKSPACE_BYTES];
   static unsigned char state_mem[STATE_BYTES];

   int main(void)
   {
       infr_blob_graph blob;
       infr_blob_plan plan;
       if (infr_blob_graph_open(model_infr, model_infr_len, &blob) != INFR_OK) {
           return 1;
       }
       if (infr_blob_graph_plan(&blob, &plan) != INFR_OK) {
           return 2;
       }
       if (infr_blob_graph_build(&blob, slots, plan.slot_count,
                                 nodes, plan.node_count,
                                 edges, plan.edge_count,
                                 params, plan.param_bytes) != INFR_OK) {
           return 3;
       }

       infr_workspace workspace;
       infr_state_region state;
       infr_workspace_init(&workspace, workspace_mem, sizeof workspace_mem);
       infr_state_init(&state, state_mem, sizeof state_mem);
       infr_kernel_init();

       infr_graph graph;
       if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, plan.slot_count,
                           nodes, plan.node_count, &workspace, 0, &state) != INFR_OK) {
           return 4;
       }
       if (infr_blob_graph_constants(&blob, &graph) < 0) {
           return 5;
       }
       infr_state_seal(&state);

       uint32_t input_slot = 0;
       uint32_t output_slot = 0;
       infr_blob_graph_slot_index(&blob, "input", &input_slot);
       infr_blob_graph_slot_index(&blob, "out", &output_slot);
       float *input = (float *)infr_graph_slot_data(&graph, input_slot);
       /* fill input from your sensor / sample here */
       (void)input;

       if (infr_graph_forward(&graph) != INFR_OK) {
           return 6;
       }
       const float *out = (const float *)infr_graph_slot_data(&graph, output_slot);
       printf("out[0] = %g\n", (double)out[0]);
       return 0;
   }

The names `input` and `out` above are slot names in this example artifact; inspect
your artifact's slot table and use its names. `PARAM_WORDS`, `WORKSPACE_BYTES` and
`STATE_BYTES` should be sized from the plan floors for your artifact and board.

Build and run on the host
-------------------------

.. code-block:: sh

   cc -O2 -std=c11 -I"$INFER_INCLUDE" main.c -L"$INFER_LIB" -linfinfer -lm -o first_run
   ./first_run

The return codes tell you which boundary refused the artifact: 1 open, 2 plan, 3 build,
4 graph init, 5 constants, 6 forward.

Next steps
----------

- Understand the objects you just used: :doc:`../architecture/graph-and-memory` and
  :doc:`../guides/model-to-infr-runtime`.
- Move the same program to a board: :doc:`../guides/build-port-board`.
- Pick a full application story: :doc:`../showcase/application-stories`.
