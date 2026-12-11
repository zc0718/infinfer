#!/usr/bin/env bash
# Driver for measure_elem_ab.c: build the row set for one ISA and print instructions per element.
#
# Usage: run_elem_ab.sh <aarch64|armv7hf|rv64> <qemu-cpu> [rows...]
#   rows default to every row this script knows; a row whose requested tier has no cell is
#   reported as `missing` rather than being quietly measured at a lower tier.
#
# Why a script and not a pasted command list: every number in the audit has to be re-derivable by
# someone else, and the three things that silently differ between runs are the toolchain path, the
# `-march` and the trace file. All three live here.
set -euo pipefail

ARCH=${1:?arch}
# `CPU` may be `default`: rv64 needs the full `-cpu rv64,v=true,vext_spec=v1.0` string, and passing
# a bare `rv64` makes qemu refuse every run, which the driver reports as `missing` -- that cost one
# debugging round on 2026-12-11.
# `CPU` 可以写 `default`：rv64 必须给完整的 `-cpu rv64,v=true,vext_spec=v1.0`，只写 `rv64` 会让
# qemu 拒绝每一次运行，而驱动把拒绝报成 `missing`——2026-12-11 因此多绕了一圈。
CPU=${2:?qemu cpu or "default"}
case "$ARCH:$CPU" in
rv64:default) CPU="rv64,v=true,vext_spec=v1.0" ;;
aarch64:default) CPU="cortex-a55" ;;
armv7hf:default) CPU="cortex-a7" ;;
esac
shift 2
ROWS=${*:-"add sub mul div maximum minimum leaky_relu relu scale shift exp tanh sigmoid rsqrt sum max copy dwconv3x3"}

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
HARNESS="$ROOT/.github/project/qa/measure/measure_elem_ab.c"
LIB=/tmp/elemlib-$ARCH

case "$ARCH" in
aarch64)
    TC=$(ls -d "$HOME"/.conan2/p/b/arm-tc*/p/bin 2>/dev/null | head -1)
    CC="$TC/aarch64-none-linux-gnu-gcc"
    CXX="$TC/aarch64-none-linux-gnu-g++"
    QEMU="qemu-aarch64"
    FLAGS="-O2 -std=c11 -march=armv8-a -ffp-contract=off"
    CXXFLAGS="-O2 -std=c++17 -fno-exceptions -fno-rtti -ffp-contract=off"
    TIERS="0 3"
    ;;
armv7hf)
    TC=$(ls -d "$HOME"/.conan2/p/b/arm-tbf*/p/bin 2>/dev/null | head -1)
    CC="$TC/arm-none-linux-gnueabihf-gcc"
    CXX="$TC/arm-none-linux-gnueabihf-g++"
    QEMU="qemu-arm"
    FLAGS="-O2 -std=c11 -march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard -ffp-contract=off"
    CXXFLAGS="-O2 -std=c++17 -fno-exceptions -fno-rtti -march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard -ffp-contract=off"
    TIERS="0 3"
    ;;
rv64)
    # Two `rv-to*` toolchains live in the cache (the Linux one and the elf one); pick the one that
    # actually carries the Linux compiler instead of the first glob hit.
    # 缓存里有两个 `rv-to*` 工具链（Linux 的与 elf 的）；选真正带 Linux 编译器的那一个，而不是第一个。
    CC=$(ls "$HOME"/.conan2/p/b/rv-to*/p/bin/riscv64-buildroot-linux-gnu-gcc 2>/dev/null | head -1)
    TC=$(dirname "$CC")
    CXX="$TC/riscv64-buildroot-linux-gnu-g++"
    QEMU="qemu-riscv64"
    FLAGS="-O2 -std=c11 -march=rv64gcv -mabi=lp64d -ffp-contract=off"
    CXXFLAGS="-O2 -std=c++17 -fno-exceptions -fno-rtti -march=rv64gcv -mabi=lp64d -ffp-contract=off"
    TIERS="0 5"
    ;;
*)
    echo "unknown arch $ARCH" >&2
    exit 2
    ;;
esac

if [ ! -x "$CC" ]; then
    echo "compiler not found: $CC" >&2
    exit 2
fi

if [ ! -d "$LIB" ] || [ -z "$(ls -A "$LIB" 2>/dev/null)" ]; then
    mkdir -p "$LIB"
    (cd "$ROOT" && find src -name '*.c' -print0 | while IFS= read -r -d '' f; do
        "$CC" $FLAGS -Iinclude -c "$f" -o "$LIB/$(printf '%s' "$f" | tr '/' '_').o"
    done)
    (cd "$ROOT" && find src -name '*.cpp' -print0 | while IFS= read -r -d '' f; do
        "$CXX" $CXXFLAGS -Iinclude -c "$f" -o "$LIB/$(printf '%s' "$f" | tr '/' '_').o"
    done)
fi

"$CC" $FLAGS -I"$ROOT/include" "$HARNESS" "$LIB"/*.o -static -lm -o "/tmp/elem_ab_$ARCH" 2>/dev/null ||
    "$CXX" $CXXFLAGS -I"$ROOT/include" "$HARNESS" "$LIB"/*.o -static -lm -o "/tmp/elem_ab_$ARCH"

count() { # <name> <tier> <reps> <n> <dtype> -> instructions, or `missing`
    local f
    f=$(mktemp /tmp/elemXXXXXX.log)
    if ! "$QEMU" -cpu "$CPU" -d exec -singlestep -D "$f" "/tmp/elem_ab_$ARCH" "$1" "$2" "$3" "$4" "$5" \
        >/dev/null 2>&1; then
        rm -f "$f"
        echo missing
        return
    fi
    grep -c '^Trace' "$f"
    rm -f "$f"
}

for row in $ROWS; do
    for dt in f32; do
        n=4096
        # `i8:<name>` selects the int8 row of a kernel that has both; `softmax_row` has no fp32
        # row at all, so it is spelled out here.
        # `i8:<name>` 选择同时有两档 dtype 的内核的 int8 行；`softmax_row` 干脆没有 fp32 行，
        # 所以在这里直接写死。
        case "$row" in
        i8:*) dt=i8; row=${row#i8:} ;;
        esac
        case "$row" in
        dwconv3x3) n=1024 ;;
        softmax_row) dt=i8; n=32 ;;
        esac
        for tier in $TIERS; do
            a=$(count "$row" "$tier" 1 "$n" "$dt")
            b=$(count "$row" "$tier" 4 "$n" "$dt")
            if [ "$a" = missing ] || [ "$b" = missing ]; then
                echo "$row $dt tier=$tier missing"
                continue
            fi
            python3 -c "
a=$a; b=$b; n=$n
print('$row $dt tier=$tier n=%d instr_per_elem=%.4f' % (n, (b-a)/3.0/n))"
        done
    done
done
