Build, port and accept on a board
==================================

.. admonition:: Scope of this page

   **Answers:** how to build the library for a target, how to consume it without a
   package manager, how to port it to a new CPU or board, how to bring up a backend
   tier, and what a board acceptance run must record.
   **Not here:** model conversion and quantization (see
   :doc:`model-to-infr-runtime`), or how to turn an instruction count into a silicon
   claim (see :doc:`verify-measure-claim`).

This is the hardcore build and bring-up guide. It assumes you have a board, a
cross-toolchain, a way to flash it and a way to see a byte on a UART or debugger. The
goal is a deterministic acceptance loop: prove the scalar reference first, then add
optimisations one at a time, and keep the artifact unchanged.

1. Choose the integration shape
-------------------------------

There are two honest ways to consume infinfer:

**Package-managed build.** Use the Conan/CMake package when it matches your
toolchain. It provides the public include directory, a compiled library and the
package options for the target; keep the generated toolchain file with the firmware
project so the build is reproducible.

**Self-contained build.** When a package manager is not available or not allowed,
compile the library's C sources into a static archive for the target and add the
public include directory to the application. Keep the compiler flags, the
``.infr`` artifact format version and the kernel matrix in the same source revision.
A static archive is usually the simplest thing to fit into a bare-metal linker
script.

The core runtime is C11-compatible and has no required OS, dynamic loader or heap.
The public header is designed to be the only include a consumer needs:

.. code-block:: c

   #include <infinfer/infinfer.h>

   int main(void)
   {
       if (infr_kernel_init() != INFR_OK) {
           return 1;
       }
       return 0;
   }

Whatever integration you pick, make the **tier policy** explicit in the application.
A build that compiles a SIMD tier does not make that tier the correctness definition;
the scalar reference is the definition, and the tier is selected policy.

2. Build for a bare-metal target
--------------------------------

A Cortex-M build needs at least a CPU/ABI choice, the public include path, the archive
and the linker script. The following is a template; substitute the exact part flags
and paths for your board:

.. code-block:: sh

   arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 \
     -O2 -std=c11 -ffunction-sections -fdata-sections \
     -I"$INFER_INCLUDE" \
     app.c \
     -L"$INFER_LIB" -linfinfer -lm \
     -Wl,--gc-sections -Wl,-T,linker.ld \
     -o firmware.elf

Three details matter more than they look:

- **Use the same artifact format version** as the library you link. The public
  decoder validates the graph image and refuses unsupported records instead of
  silently skipping them. An image that requires the bounded shape-table feature
  (``shape_table@1``) needs a runtime that supports the shape-bound plan/build path.
- **Do not assume a heap.** The graph, workspace, activation, state and parameter
  buffers are caller-owned. Place them in static RAM or designated linker sections,
  and leave margin above the plan floors.
- **Keep the build reproducible.** Record the compiler version, flags, optimizer
  level, target ABI and kernel tier policy next to the acceptance result. "It ran on a
  board" is not reproducible without those five fields.

A host build is a useful first step because it removes the flash, clock and linker
variables:

.. code-block:: sh

   cc -O2 -std=c11 -I"$INFER_INCLUDE" app.c -L"$INFER_LIB" -linfinfer -lm -o app
   ./app

Build profiles
--------------

`metadata.json` is the single source for build profiles. `default_build_profile`
selects the profile a clean checkout builds with, and `build_profiles` holds named
entries whose generic fields are `extends`, `defines`, `cflags`, `cxxflags`,
`cmake_variables` and an opaque `metadata` object owned by the project. The recipe
resolves the `extends` chain deterministically, exposes a `build_profile` option
when profiles exist, computes a content-addressed profile hash, and applies the
selected profile's defines to the library and its installed CMake targets. The
repo's `profile_gate.py` reads the same metadata source, validates the project-owned
structure and prints the effective profile:

.. code-block:: sh

   python3 .github/project/profile_gate.py --dump-effective cortex-m23-32k
   conan create . -s build_type=Debug -o '&:build_profile=cortex-m23-32k'

A consumer can read the compiled profile identity, limits, budgets and feature
snapshot at run time with `infr_runtime_limits` (`infr_runtime_profile.profile_id`,
`profile_hash`, `graph_max_slots`, `graph_max_nodes`, kernel-table capacity and
tensor rank, plus `arena_budget_bytes`, `stack_budget_bytes`, `flash_budget_bytes`,
`feature_tier`, `feature_backends`, `feature_isa` and `feature_vlen_bits`).  The
budget/feature lookup is generated from `metadata.json:build_profiles` into
`src/runtime/profile_table_generated.inc`; `profile_gate.py` fails when that
generated table drifts from the committed profiles.  Profiles own only non-wire
capacities, budgets and feature choices: ABI/wire constants (`INFR_TENSOR_MAX_RANK`,
`INFR_BLOB_MAX_DIMS`, `INFR_BLOB_MAX_REFS`, container stride/header/section limits
and contract version constants) stay fixed and `profile_gate.py` rejects profile
defines that try to override them. Format capabilities such as `shape_table@1` are
checked through container requirements rather than the profile feature snapshot; a
shape-table image should be planned with `infr_blob_graph_plan_shape` and its floors
compared with the profile limits before allocation.
`infr_graph_init_profile` verifies the caller's compile-time
`HET_PROFILE_ID`/`HET_PROFILE_HASH` against the library before touching the graph
or its memory legs, so a header/library profile mismatch is refused at init and a
failed allocation leaves the legs and graph unchanged.

3. Consume without Conan
------------------------

When no package manager is available, use a small SDK tree with three things:
the public header(s), the compiled static archive for the target, and the format/
matrix declaration for that source revision. The consumer build needs only the
include path and the archive.

The important rule is **one library build per target ABI**, not one per model. The
same archive can load every compatible ``.infr`` artifact. Do not compile the model
into the library; the model is data. The application can embed the artifact with
``xxd -i model.infr > model.h`` or stream it from flash.

For a cross-build, verify the archive's ABI before flashing:

.. code-block:: sh

   arm-none-eabi-readelf -h libinfinfer.a | grep -E "Machine|Class|Flags"
   arm-none-eabi-size firmware.elf

If the archive reports the wrong machine or ABI, stop here. A board that boots and
miscomputes is worse than a build that fails early.

4. Port to a new CPU or board
-----------------------------

A new target is accepted in layers, and each layer has a clear failure mode.

Step 1 — boot and output
   Prove the toolchain can build, flash and run a minimal program that prints over
   UART or debugger. If this fails, nothing in the runtime can be tested.

Step 2 — scalar reference
   Build with the scalar tier available and run a known small artifact. Compare the
   output against a host reference with an explicit tolerance. The scalar row is the
   correctness witness; do not begin with a vendor or hand-written SIMD kernel.

Step 3 — memory legs
   Print `plan.workspace_bytes`, `plan.state_bytes`, `plan.param_bytes`
   and the slot counts for your artifact on the host. Add the board's stack and
   peripheral budget, then reserve buffers with margin. The plan values are floors,
   not a complete firmware memory map.

Step 4 — platform tier
   Add one platform SIMD/DSP tier at a time. For each kernel cell, compare against the
   scalar row using the same corpus and tolerance rule. A tier that only works on
   one shape is not a tier; it is a special case that will fail on the next model.

Step 5 — runtime loop
   Only after the graph runs in isolation, connect it to the real sensor/control
   loop. Measure period, jitter and worst-case execution separately from average
   throughput.

What a port must be able to refuse
   The runtime should return ``INFR_ERR_UNSUPPORTED`` for an undeclared operator,
   dtype/quantization pair or graph record, and ``INFR_ERR_BUFFER_TOO_SMALL`` for an
   undersized leg or a bound shape whose workspace exceeds the profile. A shape-table
   image refuses unbound plan/build entry points and an out-of-table shape index with
   ``INFR_ERR_INVALID_ARGUMENT``. A port that silently skips a node or truncates a
   buffer is not a port; it is an undocumented model change.

5. Bring up a platform or vendor tier
--------------------------------------

The kernel matrix is a closed declaration. Before writing an optimised body, identify
the exact cell you are implementing: operator name, operand dtype, quantization kind
and tier. The tier policy is chosen in application code:

.. code-block:: c

   infr_kernel_init();
   if (use_vendor_backend) {
       infr_kernel_set_tier(INFR_TIER_VENDOR);
   }

`infr_kernel_set_tier` is a **preference**. If the requested tier has no implementation
for a cell, dispatch falls back per cell to the scalar reference. That is a deliberate
safety property for bring-up: a partially implemented backend still produces a
defined result, and the policy records what you asked for.

The acceptance sequence for a tier is:

1. build the library with the tier enabled and confirm the registry contains the
   expected rows;
2. run the scalar and selected-tier outputs on the same input and compare per the
   cell rule — bit equality for integer/elementwise cells, a declared relative window
   for accumulating cells;
3. repeat on the actual target or an emulator model, not only on the host that
   compiled the body;
4. record the comparison count, the worst difference and the fallback cells;
5. only then measure timing, with the workload and clock stated.

A vendor backend (for example CMSIS-NN or XNNPACK) follows the same sequence. Vendor
SDK availability on a host does not prove parity on silicon; the parity result must
name the target that produced it. For the public evidence boundary and tier model, see
:doc:`../showcase/vendor-backend` and :doc:`../architecture/kernels-and-adaptation`.

6. Board acceptance checklist
------------------------------

Use the same record shape for every board and every artifact. A useful acceptance row
contains:

.. list-table:: Minimum board acceptance record
   :header-rows: 1
   :widths: 26 74

   * - Field
     - What to record
   * - Target
     - Board/part, CPU core, ABI, flash/RAM size and clock setup
   * - Toolchain
     - Compiler version, optimization level, target flags and linker script revision
   * - Library
     - Source revision and tier policy; backend build options
   * - Artifact
     - Model identity/version, byte length, hash, format version and required format
       features (for example ``shape_table@1``)
   * - Memory
     - Planned floors vs allocated workspace, activation, state and parameter regions
   * - Correctness
     - Reference used, number of compared outputs, tolerance/bit rule and worst error
   * - Behavior
     - One forward result, repeatability across runs and any fallback cells observed
   * - Limit
     - What was not measured: latency, power, camera/ADC front-end, accuracy, etc.

If the record has no explicit "not measured" field, it will be read as a claim for
everything omitted. The record should fit on one page; long tables belong in an
appendix.

7. Common bring-up failures
----------------------------

**The board runs but the output drifts.**
Check the memory alignment first: the parameter and per-channel scale storage must
satisfy the planner's alignment, and the buffer must outlive the graph. Check the
artifact format version and the compiler ABI next. Do not "fix" the model before
proving a known small artifact passes byte for byte.

**A build with a tier enabled still falls back.**
That can be correct. Query the registry for the exact operator × dtype × quant × tier
cell; a vector tier may not implement every cell in the matrix. Record the fallback
cells rather than assuming the build flag changed every operator.

**The plan fits on host but not on the board.**
The plan values are floors for forward buffers. Add the stack, peripheral DMA buffers,
graph tables, parameter arena and any persistent state; then measure the linker map.
Also check whether a `GRAD`/`STEP` build requires the activation leg: `EVAL` puts
non-parameter slots on `workspace`, while `GRAD`/`STEP` put retained values on
`activation`, and the current bump allocator does not reuse either leg.

**A shape-table image is refused by plan or build.**
An image that declares `shape_table@1` must use `infr_blob_graph_shape_count`,
`infr_blob_graph_plan_shape` and `infr_blob_graph_build_shape` with one allowed shape
index. The unbound entry points refuse the image rather than guessing the base
geometry. Check the bound workspace floor against the board budget; for example a
shape whose workspace exceeds a small MCU profile is refused by capacity.

**A vendor header or library is needed to compile.**
Keep vendor headers out of the public include tree. Vendor backends are optional build
dependencies; a scalar-only consumer must still compile and link without them.

**A new board claims a result nobody can reproduce.**
Freeze the toolchain, flags, artifact hash and board model in the acceptance record.
An instruction count from one emulator model is a useful signal, not a silicon
measurement; see :doc:`verify-measure-claim` for how to label it.

Next steps
----------

- Turn a model into a portable artifact: :doc:`model-to-infr-runtime`.
- Validate determinism and target cost: :doc:`verify-measure-claim`.
- Add a bounded structure extension: :doc:`../development/add-a-structure-extension`.
- See the abstraction behind the build layers: :doc:`../architecture/principles`.
