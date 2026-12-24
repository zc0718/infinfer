# qa/measure — the harnesses behind every performance number

Every throughput number quoted in `workspace/audit/gaps.md` came from one of these
files. They live here rather than in `workspace/` because `workspace/qa/**` was
moved into the repository on 2026-11-27 (gaps G-105) — a harness that only exists
on one machine makes its own numbers unverifiable.

These are **heavy checks**: they need a machine with the host toolchain, the
Conan cache and (for two of them) the XNNPACK package, so they are declared in
`toolchains.json:heavy_checks` and never run from `ci.sh` (rule Y5).

| file | what it answers | needs |
|---|---|---|
| `measure_tier_ab.cxx` | scalar vs this build's vector tier, per convolution layer | nothing but the library |
| `measure_xnnpack_ab.cxx` | fp32 conv: this library vs XNNPACK, one thread | `xnnpack/cci.20241203`, `pthreadpool`, `cpuinfo` |
| `measure_xnnpack_i8.cxx` | int8 conv: this library vs XNNPACK qs8/qc8w | same |
| `measure_xnnpack_instr.cxx` | **XNNPACK's side counted in instructions**, not timed: `mode 0` builds the runtime and stops, `mode 1` adds `reps` invokes, so the difference of the two `qemu -d exec` traces contains the invoke and nothing else. Same shape and same data as `measure_instr_ab.c` (16x16x64, 3x3, 64 out, 9,437,184 MACs), which is what makes "0.498 / 0.128 per MAC" a number that can be re-derived instead of remembered (G-625) | the XNNPACK package only, cross-built for aarch64 from the Conan cache |
| `measure_pool_bits.cxx` | does the pool change the output **bits**? one operator, four arrangements, byte comparison | the XNNPACK package only — it links nothing of ours |
| `provision_policy.cxx` | measures the pool crossover **on this device** and mints the policy blob (S3.7b) | the XNNPACK package + clean library objects (it calls `infr_backend_policy_mint`) |
| `mcu/run_mcu_instr.sh` | the same question for a **real Cortex-M image**: one kernel inside a vector table + reset handler + semihosting exit, counted on `qemu-system-arm -M mps2-an386`. Three arguments pick what is measured: `N_MACS`, `soft`/`hard` float ABI, and the **body** — `scalar`, `arm_m` (the DSP tier) or `cmsis` (CMSIS-NN 8.0.0, compiled from the Conan cache's source tree into the same image with the same compiler, as the tier-1 opponent column). Variants are `base`/`dot`/`fc`/`fc8`/`both` and the kernel cost is a subtraction, with an additivity check so the parts have to sum; every count runs twice, so a non-deterministic count is visible instead of averaged. The `conv` body links the runtime and compares **one whole int8 convolution** against CMSIS-NN's `arm_convolve_s8` with the same compiler and the same shape (it drops `xnnpack_policy.c`, which needs `sysconf`). A fourth argument picks the requant encoding (`fixed` uses the Q31 pair the operators execute, `portable` uses the double path a float-only quant takes). Instructions only, never time (ADR-008) | house `arm-none-eabi` (resolved under `~/.conan2/p/b/arm-t*/p/bin`) + `qemu-system-arm`; the `cmsis` column additionally needs a CMSIS-NN source tree under `~/.conan2/p/cmsis*/s` and **skips loudly, measuring nothing**, when it is absent |
| `measure_fused_conv_i8.c` | **a spike, not a library shape**: the whole int8 convolution (staging, window gather, `sdot`, requantisation off the accumulators) in one body, priced before anyone touches INV-3. Measured 0.14726 against the shipped layers' 0.14628, i.e. the three-pass boundaries are work rather than slack -- so the invariant stays (G-640) | nothing but the arm toolchain and `qemu-aarch64` |
| `measure_a7_dot_i8_shape.c` | the same question for the **int8** dot body on ARMv7: four rows
(shipped), eight rows with the weight loads batched, eight rows with each load consumed where it
is used, and the four-row body unrolled twice. Result: **0.4470 / 0.4996 / 0.4215 / 0.4931**
instructions per MAC -- batching the eight loads loses (the accumulators leave the register
bank, the failure G-594 recorded), consuming them where they are used wins and shipped (gaps
G-644). Two later arms price what is left: advancing pointers instead of `(WP)+i` **0.4133**
(-1.9%, not worth a verification cycle) and block-major weights read off one pointer with
immediate offsets **0.5157** (+22%, the same register-pressure failure). A sixth arm is the same
eight-row loop **in inline assembly** -- eight weight pointers in r4-r11, post-indexed loads, 43
instructions per 128 MACs -- and it measures **0.36495**, checked row by row against a scalar
reference before it was moved into `src/kernel/arm_neon/dot.c` (gaps G-646). Every arm computes
the same sum and prints the same checksum | the armv7hf toolchain + `qemu-arm -cpu cortex-a7` |
| `measure_a7_fc_shape.c` | **candidate shapes for the ARMv7 fp32 dense body**, priced before any of
them was written into `src/kernel/arm_neon/fc.c`: the shipped row-major body, a pointer-advancing
rewrite, a four-row block, and 4x4-packed weights read with `vld4q_f32`. Same arithmetic and the
same checksum in every arm; `mode 0` builds, `mode 1` runs one pass, and the difference is the
body. Result: 0.871 (row-major) / 0.871 (rewrite) / 0.945 (four rows) / **0.583 (packed)**
instructions per MAC -- two rejected on the number, the third shipped (gaps G-643). A fifth arm
unrolls the packed body two tiles wide: **0.5833**, i.e. nothing (gaps G-645). A sixth is the
packed body **in assembly** (three post-indexed pointers, 15 instructions per 32 MACs):
**0.49676**, every row checked against a scalar reference, and shipped (gaps G-647) | the armv7hf
toolchain from the Conan cache + `qemu-arm -cpu cortex-a7` |
| `measure_instr_ab.c` | **instructions per call and per MAC**, scalar vs this build's vector tier, on a target ISA under qemu (no silicon; ADR-008); `dw` adds the depthwise shape and `dt`/`wq`/`dc` add int8, the weight scheme and the dense channel count | the ARM toolchain from the Conan cache + `qemu-arm` |
| `measure_elem_ab.c` + `run_elem_ab.sh` | **逐元素/超越函数行**（M0-e）：`exp`/`tanh`/`rsqrt`/`sub`/`maximum`/`minimum`/`div`/`leaky_relu`/`shift`/`copy`/`dwconv3x3` 与 int8 侧的同一批，按 `1 次 vs 4 次取差/3` 给条/元素；`i8:<name>` 选 int8 行。ARMv7/QEMU 记录在 `per_op_cost.json`（C-05 per-op 成本表，`measurement_gate.py` M5 校验） | 交叉工具链 + `qemu-aarch64` / `qemu-arm` / `qemu-riscv64` |
| `measure_int4_decode.c` | **C2（int4 权重）的解码增量**：int8 / int4 / fp32 三个体同一骨架、同一校验和，用来给 PLAN-G7-BATCH §7 的 R-b 判据供数（实测 +24.5%）。**mode 3** 量的是**出货形状**——先把打包矩阵解进 f32 缓冲、再跑 f32 点积（= `dequantize_i4` 节点 + `fc` 节点）：a55 实测 **15.52 条/MAC，是 int8 的 20.3×、f32 的 10.2×**，其中解码那一趟 **14.0 条/权重**（batch 1 时权重只被用一次）；mode 0/2 复现出 §3.5 的 0.7658 / 1.5192，仪器自证 | 同上 |
| `measure_dtype_specialization.py` + `measure_dtype_specialization.cxx` | **A2.5 / C-05**: three hotspots (add/fc/conv) in three code shapes — `generic` runtime dtype branch inside the loop, `if constexpr` template with an outer switch, and `split` shipped per-dtype bodies. Checks checksums match across variants, compiles with house ARMv7 and counts net instructions under `qemu-arm -d exec -singlestep`, plus ARM `.text` bytes, host compile median and host ns/rep. Record: `a2_5_dtype_specialization.json` (engineering note below L4/L5) | house ARMv7 toolchain + `qemu-arm` + host `c++` |
| `../prep/measure_capability_flash.py` | **G-872/A2 MCU flash**: compiles the generated `kernel_capability_generated.inc` table plus its string literals in isolation with the house Cortex-M toolchain and records the `.rodata`/`.data` footprint for M23 and M4 (1382 B: 1088 B table + 294 B strings). Record: `capability_flash.json`, checked by `measurement_gate.py` M6; object-section evidence only, no runtime/throughput claim | house `arm-none-eabi-gcc`/`arm-none-eabi-size` from the Conan cache |
| `../prep/minimind_plan_probe.py` | **D-08/real MiniMind plan**: reads the local `minimind-3` config and safetensors header, builds a v8 container with 90 payload-less F16 external weight slots, and runs the product preflight/plan/bind/graph-init path under the default and `soc-aarch64-linux` profiles. Record: `minimind_plan.json`, checked by `measurement_gate.py` M7; structural plan only, no forward pass/runtime/throughput claim | local `workspace/models/minimind-3` checkpoint + host C/C++ compiler |
| `../prep/minimind_forward_probe.py` | **D-08/real MiniMind F16 forward**: builds the real Qwen3 prompt graph with real token IDs and RoPE tables, binds the 90 external F16 weights, runs `infr_graph_forward` under `soc-aarch64-linux`, and compares logits with the HuggingFace float32 reference. Record: `minimind_forward.json`, checked by `measurement_gate.py` M8; host accuracy only, no decode-with-cache or chip performance claim | local `workspace/models/minimind-3` checkpoint + `torch`/`transformers` + host C/C++ compiler |
| `../prep/minimind_int4_probe.py` | **D-05/real MiniMind INT4 forward**: quantises the real MiniMind-3 checkpoint to packed group-32 offset-8 INT4 weights (low nibble first), inserts `dequantize_i4` boundary nodes before the F32 `fc` nodes, runs `infr_graph_forward` under `soc-aarch64-linux`, and compares logits with the HuggingFace float32 reference computed on the same decoded weights. Record: `minimind_int4.json`, checked by `measurement_gate.py` M9; weight-only INT4 storage with F32 activations, host accuracy/memory only, no chip timing claim; the file also records host harness wall time as local-only evidence, and the committed three-step decode-loop shape is `minimind_i4_decode` | local `workspace/models/minimind-3` checkpoint + `torch`/`transformers` + host C/C++ compiler |
| `../prep/minimind_soc_run_probe.py` | **D-08/real MiniMind SoC target forward**: cross-compiles `minimind_plan_harness.cpp` with the house `arm-toolchain/11.3.rel1` AArch64 compiler as a static binary and runs the same real F16 v8 prompt graph under `qemu-aarch64 -cpu cortex-a55`, comparing logits with the torch float32 reference. Record: `minimind_soc_run.json`, checked by `measurement_gate.py` M10; emulator correctness only, no silicon timing or L4/L5 claim | local `workspace/models/minimind-3` checkpoint + house arm-toolchain + `qemu-aarch64` + `torch`/`transformers` |
| `op_census.py` | which ONNX operators real exported models need, checked against `matrix.yml` | `torch`, `torchvision`, `onnx`, `pyyaml` |

## Running them

The two A/B harnesses link against a **clean, uninstrumented** build of the
library, because the Conan `conan create` archive carries gcov counters and those
distort the timings. Build the objects yourself and pass them on the command line:

```sh
mkdir -p /tmp/cleanlib
for f in $(find src -name '*.c'); do
    gcc -O2 -std=c11 -Iinclude -ffp-contract=off -c "$f" -o "/tmp/cleanlib/$(echo "$f" | tr '/' '_').o"
done
for f in $(find src -name '*.cpp' | grep -vE 'src/(cpptest|etl)'); do
    g++ -O2 -std=c++17 -Iinclude -ffp-contract=off -fno-exceptions -fno-rtti -c "$f" -o "/tmp/cleanlib/$(echo "$f" | tr '/' '_').o"
done
```

Then link one harness against those objects (plus XNNPACK for the two comparisons):
```shg++ -O2 -std=c++17 -Iinclude -I$XNN/include -I$PP/include -I$CPU/include \
    .github/project/qa/measure/measure_xnnpack_ab.cxx $(ls /tmp/cleanlib/*.o | grep -vE 'src_(ctest|doctest|cpptest|etl)') \
    $XNN/lib/libXNNPACK.a $XNN/lib/libmicrokernels-prod.a $PP/lib/libpthreadpool.a \
    $(find $CPU -name 'libcpuinfo*.a' | head -1) -lm -lpthread -o /tmp/measure_xnn
```

`measure_pool_bits.cxx` is the exception: it links **nothing of ours** — the question is what
XNNPACK does with and without a `threadpool` argument, so our objects could only blur it. It also
takes the worker count as its first argument (`0` = one per online CPU), because "the pool" at 1
worker and at 128 workers are two different arrangements, and a verdict has to say which one it
came from:

```sh
g++ -O2 -std=c++17 -I$XNN/include -I$PP/include -I$CPU/include -I$FP16/include -I$FXDIV/include \
    .github/project/qa/measure/measure_pool_bits.cxx \
    $XNN/lib/libXNNPACK.a $XNN/lib/libmicrokernels-prod.a $PP/lib/libpthreadpool.a \
    $(find $CPU -name 'libcpuinfo*.a' | head -1) -lm -lpthread -ldl -o /tmp/pool-bits
for n in 1 8 128; do /tmp/pool-bits $n; done
```

`provision_policy.cxx` is the producer half of the device-adaptive policy: it times the pool against
no pool here, applies the noise band (5%), and asks the library to mint the 40-byte blob from the
bracket -- the library owns the rule, this tool owns the clock. It refuses to mint when the sweep has
no loser or no winner, or when the bracket is tighter than the rule allows, and in that case the
device keeps the compiled-in policy. `--repeat` matters: a point counts for a side only when
**every** sweep agrees (its whole min..max ratio outside the 5% band), so a point that straddles
1.0 is excluded from the bracket instead of being decided by a coin flip that would then be
written into a file outliving the run. Run it on the device, in the state the device will be used in
(same CPU quota, same governor, quiet):

```sh
g++ -O2 -std=c++17 -Iinclude -I$XNN/include -I$PP/include -I$CPU/include \
    .github/project/qa/measure/provision_policy.cxx $(ls /tmp/cleanlib/*.o | grep -vE 'src_(ctest|doctest|cpptest|etl)') \
    $XNN/lib/libXNNPACK.a $XNN/lib/libmicrokernels-prod.a $PP/lib/libpthreadpool.a \
    $(find $CPU -name 'libcpuinfo*.a' | head -1) -lm -lpthread -ldl -o /tmp/provision_policy
/tmp/provision_policy /tmp/policy.bin 8      # 8 = the pool width to measure at
/tmp/provision_policy /tmp/policy.bin 8 --repeat 5 --json /tmp/policy-agg.json   # the form a real
                                              # provision should use: five sweeps, spread recorded
```

`INFR_MB_REPS=1` reduces the repetition count, which the emulator comparisons need
because emulated runs are orders of magnitude slower.

The census needs no build:

```sh
python3 .github/project/qa/measure/op_census.py
```

The A2.5 dtype-specialization experiment needs the house ARMv7 compiler and `qemu-arm`; it
prints the engineering-note table and refreshes the committed JSON record:

```sh
python3 .github/project/qa/measure/measure_dtype_specialization.py --available
python3 .github/project/qa/measure/measure_dtype_specialization.py --write
```

The capability-table MCU footprint probe needs the house Cortex-M compiler and
size tool; it refreshes `capability_flash.json` without building a full image:

```sh
python3 .github/project/qa/prep/measure_capability_flash.py --available
python3 .github/project/qa/prep/measure_capability_flash.py --write
```

The MiniMind plan probe needs the local HuggingFace checkpoint and a host C/C++
compiler; it writes the full structural record to
`workspace/audit/minimind-plan-report.json` and the committed summary input is
`minimind_plan.json`:

```sh
python3 .github/project/qa/prep/minimind_plan_probe.py --available
python3 .github/project/qa/prep/minimind_plan_probe.py --write
python3 .github/project/qa/prep/minimind_plan_probe.py --selftest
```

The real MiniMind F16 forward probe needs the same checkpoint plus `torch` and
`transformers` (the local `~/.venvs/foc-tools` environment); it writes the full
record to `workspace/audit/minimind-forward-report.json` and the committed
summary input is `minimind_forward.json`:

```sh
$HOME/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_forward_probe.py --available
$HOME/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_forward_probe.py --write
python3 .github/project/qa/prep/minimind_forward_probe.py --selftest
```

The real MiniMind INT4 weight-forward probe uses the same checkpoint and oracle
environment; it writes `workspace/audit/minimind-int4-forward-report.json` and
the committed summary input is `minimind_int4.json`. The three-step decode-loop
fixture is regenerated from the committed tiny MiniMind fixture:

```sh
$HOME/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_int4_probe.py --available
$HOME/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_int4_probe.py --write
$HOME/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_int4_probe.py --selftest
python3 .github/project/qa/prep/emit_minimind_blob.py --decode-steps 3 --int4 --out test_package/resources/kat/minimind_i4_decode

Real MiniMind SoC target forward (qemu-aarch64, house arm-toolchain) writes
`workspace/audit/minimind-soc-run-report.json` and the committed summary input is
`minimind_soc_run.json`:

```bash
$HOME/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_soc_run_probe.py --available
$HOME/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_soc_run_probe.py --write
python3 .github/project/qa/prep/minimind_soc_run_probe.py --selftest
```
```

**A denominator for an architecture the cache does not cover** (e.g. the
armv7hf/RK3506 leg) is built from the cached XNNPACK *source* with the same compiler that
built our side, and is only quoted once an aarch64 rebuild of the same recipe reproduces
the already-published denominator — see `opponent-recipes.md` (gaps G-642).

## What these numbers are not

**`measure_instr_ab.c` needs a unique trace file per run, or its numbers are worthless.** `qemu-arm -d
exec` writes the trace to stderr; redirecting that to a fixed path (`2>/tmp/tr.log`) lets two concurrent
runs append to one file, and `grep -c '^Trace'` then counts both processes' lines. On 2026-12-08 two
sessions did exactly that and one configuration reported 306,761 and 2,029,916 instructions with an
identical checksum. Use `f=$(mktemp /tmp/trXXXXXX.log)`, count, then `rm -f "$f"`.

Second, determinism is scoped to **one binary in one environment**. Rebuilding the harness moves the
*startup* term by a few hundred instructions (measured +792 when the int8 path was added), so what
compares across builds is the **net** count (total minus the `k == 0` run) and the fit (`a`, `b`) --
not the absolute total. That is the basis G-514 and G-516 were reconciled on.

Absolute throughput is only meaningful on the machine that produced it, and on a
host with `avx512_vnni` / `amx_int8` the XNNPACK comparison is measuring an ISA
gap as much as a code-quality gap (gaps G-128/G-130). Read
`workspace/PLAN-2026-11-25.md` §3.11 (ADR-008) before quoting a number from here:
direction claims need two instruments agreeing, magnitude claims need an
instrument calibrated against ground truth.
