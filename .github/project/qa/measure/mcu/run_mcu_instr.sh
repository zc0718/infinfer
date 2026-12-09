#!/usr/bin/env bash
# Instruction counts for one scalar kernel inside a real Cortex-M image.
#
# Why this exists at all: every other number in `qa/measure` is a host or a `qemu-arm`
# user-mode number, and none of them says anything about a Cortex-M. This one runs on
# `qemu-system-arm -M mps2-an386` (ADR-008: no silicon, so instructions -- never time).
#
# 为什么要有这个：`qa/measure` 里别的数字都是宿主或 `qemu-arm` 用户态的数字，对 Cortex-M
# 什么都说明不了。这一个跑在 `qemu-system-arm -M mps2-an386` 上（ADR-008：无硅，所以只报
# 指令数，绝不报时间）。
#
# Usage / 用法:
#   bash .github/project/qa/measure/mcu/run_mcu_instr.sh            # 576 MAC, soft float
#   bash .github/project/qa/measure/mcu/run_mcu_instr.sh 64         # 64 MAC
#   bash .github/project/qa/measure/mcu/run_mcu_instr.sh 576 hard   # enable the FPU, hard float
set -u

N_MACS=${1:-576}
FLOAT_ABI=${2:-soft}
CPU=${CPU:-cortex-m4}
BOARD=${BOARD:-mps2-an386}

ROOT=$(cd "$(dirname "$0")/../../../../.." && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/tmp/infr_mcu_instr}
OBJ="$OUT/obj_$FLOAT_ABI"

if [ "$FLOAT_ABI" = "hard" ]; then
    FP_FLAGS=(-mfloat-abi=hard -mfpu=fpv4-sp-d16)
else
    FP_FLAGS=()
fi

# The toolchain is resolved the way `qa/kat/run_kat.py` resolves it: hand the **build folder** of
# the Conan cache the glob `p/b/arm-t*`, not `p/arm-t*`. That difference cost three wrong
# conclusions in one session (gaps G-530/G-532), so it is written down here.
#
# 工具链按 `qa/kat/run_kat.py` 的口径解析：给 Conan 缓存的**构建目录**用 `p/b/arm-t*` 的 glob，
# 不是 `p/arm-t*`。这个差别在一个会话里换来三次错结论（gaps G-530/G-532），所以写在这里。
EABI_BIN=${ARM_EABI_BIN:-$(ls -d "$HOME"/.conan2/p/b/arm-t*/p/bin 2>/dev/null | while read -r d; do
    [ -x "$d/arm-none-eabi-gcc" ] && echo "$d" && break
done)}
if [ -z "${EABI_BIN:-}" ] || [ ! -x "$EABI_BIN/arm-none-eabi-gcc" ]; then
    echo "run_mcu_instr: no arm-none-eabi-gcc in the Conan cache under p/b/arm-t*/p/bin" >&2
    echo "               (set ARM_EABI_BIN to its bin dir)" >&2
    exit 2
fi

CC="$EABI_BIN/arm-none-eabi-gcc"
VER=$($CC --version | head -1)

mkdir -p "$OBJ"
CFLAGS=(-mcpu="$CPU" -mthumb -O2 -std=c11 -I"$ROOT/include" -I"$ROOT/src/kernel/scalar" "${FP_FLAGS[@]}")

# Every `register_*` is called unconditionally by `infr_kernel_init`, so a scalar-only image still
# needs the other tiers' registration units and the `arm_m` bodies to link. That is a real source
# level dependency of a scalar build, worth knowing for INV-6.
#
# `infr_kernel_init` 无条件调用每个 `register_*`，所以只带标量的镜像仍然要链接其它档位的注册单
# 元与 `arm_m` 的内核体。这是"标量构建"在源码层面的真实依赖，对 INV-6 有意义。
SOURCES=("$ROOT"/src/kernel/scalar/*.c "$ROOT"/src/kernel/*.c
    "$ROOT"/src/kernel/arm_neon/register.c "$ROOT"/src/kernel/x86/register.c
    "$ROOT"/src/kernel/arm_m/*.c "$ROOT"/src/kernel/rvv/register.c
    "$ROOT"/src/kernel/vendor/register.c)

build_objects() {
    local f base
    for f in "${SOURCES[@]}"; do
        base=$(echo "${f#"$ROOT"/}" | tr '/' '_' | sed 's/\.c$//')
        "$CC" "${CFLAGS[@]}" -c "$f" -o "$OBJ/$base.o" || return 1
    done
}

count() {
    local elf=$1 trace
    trace=$(mktemp /tmp/infr_mcu_instr_XXXXXX.log)
    # `-d exec -singlestep` works in system emulation too, and is deterministic there as well.
    # `-d exec -singlestep` 在系统模式下同样可用，而且同样确定。
    timeout 300 qemu-system-arm -M "$BOARD" -nographic -semihosting -kernel "$elf" \
        -d exec -singlestep >/dev/null 2>"$trace"
    local rc=$?
    local n
    n=$(grep -c '^Trace' "$trace")
    rm -f "$trace"
    if [ "$rc" -ne 0 ]; then
        echo "run_mcu_instr: $elf exited $rc after $n instructions" >&2
        return 1
    fi
    echo "$n"
}

echo "run_mcu_instr: $VER"
echo "run_mcu_instr: board=$BOARD cpu=$CPU float=$FLOAT_ABI macs=$N_MACS"

build_objects || { echo "run_mcu_instr: object build failed" >&2; exit 3; }

build_variant() {
    local name=$1 defs=$2 elf="$OUT/${FLOAT_ABI}_$1.elf"
    # shellcheck disable=SC2086
    "$CC" -mcpu="$CPU" -mthumb -O2 -std=c11 -I"$ROOT/include" -I"$ROOT/src/kernel/scalar" \
        "${FP_FLAGS[@]}" $defs -DN_MACS="$N_MACS" -T "$HERE/link.ld" -nostartfiles \
        --specs=nosys.specs "$HERE/bench.c" "$OBJ"/*.o -lm -lgcc -o "$elf" 2>"$OUT/$name.build.log"
    if [ $? -ne 0 ]; then
        echo "run_mcu_instr: link failed for $name, see $OUT/$name.build.log" >&2
        return 1
    fi
    echo "$elf"
}

ok=0
for variant in base:NO_KERNEL fc:ONLY_DOT dot:ONLY_FC both:; do
    name=${variant%%:*}
    defs=${variant#*:}
    elf=$(build_variant "$name" "${defs:+-D$defs}") || { ok=1; continue; }
    a=$(count "$elf") || { ok=1; continue; }
    b=$(count "$elf") || { ok=1; continue; }
    if [ "$a" != "$b" ]; then
        echo "  $name: $a vs $b  *** NOT DETERMINISTIC ******" >&2
        ok=1
        continue
    fi
    printf '  %-5s %10s\n' "$name" "$a"
done

exit "$ok"
