# Building the opponent column for an architecture the cache does not cover

Every ratio in the dashboard is `ours ÷ XNNPACK`, so a leg without an XNNPACK
build has **no ratio at all** — only an absolute number that says nothing about
how far behind tier-1 it is. The ARMv7 leg sat like that until 2026-12-10
(gaps G-642).

The cache can cover it without any network access: the Conan recipe's **source
tree** is already there (`~/.conan2/p/xnnpa*/s/src`), and cpuinfo /
pthreadpool / FXdiv sources come with the RVV build's dependency checkouts. What
is missing is only a build for the architecture in question.

## The recipe (armv7hf shown; swap the compiler and `-march` for others)

```sh
SRC=~/.conan2/p/xnnpa16b6dc89d63a4/s/src          # the cached cci.20241203 tree
TC=~/.conan2/p/b/arm-tbfc425d0b6a3c/p/bin         # the SAME compiler that built our side
B=/tmp/xnn7/build

cmake -S "$SRC" -B "$B" \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=armv7l \
  -DCMAKE_C_COMPILER=$TC/arm-none-linux-gnueabihf-gcc \
  -DCMAKE_C_FLAGS="-march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard" \
  -DCMAKE_BUILD_TYPE=Release \
  -DXNNPACK_BUILD_TESTS=OFF -DXNNPACK_BUILD_BENCHMARKS=OFF \
  -DXNNPACK_BUILD_ALL_MICROKERNELS=ON \
  -DXNNPACK_ENABLE_KLEIDIAI=OFF \
  -DCPUINFO_SOURCE_DIR="$B/cpuinfo-source" \
  -DPTHREADPOOL_SOURCE_DIR="$B/pthreadpool-source" \
  -DFXDIV_SOURCE_DIR="$B/FXdiv-source"
cmake --build "$B" -j"$(nproc)"
```

Then link the instrument against it and count exactly as for aarch64 — the
harness does not change:

```sh
$TC/arm-none-linux-gnueabihf-g++ -O2 -std=c++17 -static \
  -march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard \
  -I"$SRC/include" -I"$B/pthreadpool-source/include" -I"$B/cpuinfo-source/include" \
  .github/project/qa/measure/measure_xnnpack_instr.cxx \
  "$B/libXNNPACK.a" "$B/libmicrokernels-prod.a" \
  "$B/pthreadpool/libpthreadpool.a" "$B/cpuinfo/libcpuinfo.a" \
  -lm -lpthread -o /tmp/xni7

for dt in 0 1; do for mode in 0 1; do
  f=$(mktemp /tmp/xni7_XXXX.log)
  qemu-arm -cpu cortex-a7 -d exec -singlestep -D "$f" /tmp/xni7 $dt $mode 1
  grep -c '^Trace' "$f"; rm -f "$f"
done; done
```

## Two things that are not obvious

* **`XNNPACK_ENABLE_KLEIDIAI=OFF` is what upstream does anyway** for anything
  that is not `arm64` (`CMakeLists.txt:266`). The Conan *recipe* instead decides
  on `"arm" in str(arch)`, so a 32-bit ARM host graph pulls `kleidiai/1.18.0`
  and its build fails on aarch64-only intrinsics (`vzip2q_u16`). That is a
  recipe defect; do not read it as “XNNPACK cannot be built for armv7”.
* **A new denominator needs a control.** Build the *same source with the same
  switches* for aarch64 as well and run the same instrument: it must reproduce
  the already-quoted number. Measured 2026-12-10: **0.49846 fp32 / 0.12802
  int8**, against the ledger's 0.49846 / 0.12803 — a recipe that cannot
  reproduce a quoted denominator cannot be trusted to mint a new one.

## What the two builds gave

| | fp32 | int8 |
|---|---|---|
| aarch64 control (`-O3`, the recipe's own) | 0.49846 | 0.12802 |
| armv7hf (`-O3`) | **0.47289** | **0.37349** |
| armv7hf (`-O2`, same level as our own build) | 0.47289 (Δ 53 instr) | 0.37350 (Δ 53 instr) |

The `-O2` row exists to kill one explanation: the 1.9×/1.6× gap on ARMv7 is
**not** an optimisation-level artefact (0.002% between the two levels). It is
hand-written AArch32 assembly (`mlal` kernels) against our intrinsics.

A cross-check that costs nothing: this a7 build's int8 number (0.37349) lands within 3% of the
**a53** number already in the dashboard (0.36185). Two 32-bit-class NEON targets without `sdot`
should land close, and they do — which is what a denominator has to do before anyone divides by it.
