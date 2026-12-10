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
#   bash .github/project/qa/measure/mcu/run_mcu_instr.sh                  # 576 MAC, soft, scalar
#   bash .github/project/qa/measure/mcu/run_mcu_instr.sh 64               # 64 MAC
#   bash .github/project/qa/measure/mcu/run_mcu_instr.sh 576 hard         # enable the FPU, hard float
#   bash .github/project/qa/measure/mcu/run_mcu_instr.sh 576 soft arm_m   # the DSP tier instead
#
# The third argument picks **which tier's bodies** fill the same harness. Both tiers link into the
# same image either way (`infr_kernel_init` registers every tier unconditionally), so what changes is
# only which symbol the bench calls -- same board, same compiler, same source tree.
#
# 第三个参数选择**哪个档位的内核体**填充同一个 harness。两种情况下两个档位都链进同一张镜像
# （`infr_kernel_init` 无条件登记每个档位），变的只是 bench 调哪个符号——同板、同编译器、同源树。
set -u

N_MACS=${1:-576}
FLOAT_ABI=${2:-soft}
TIER_KNOB=${3:-scalar}
Q8_KIND=${4:-fixed}
# `FMA=1` turns on the opt-in fused accumulate (`-DINFR_FMA`) in `src/kernel/scalar/fc.c`. It is an
# option, not a default, because the fused body answers exit 11 on every whole-model chain that bakes
# its expectation on the host (measured on `k2m`/`m4-an386:fpv4`, gaps G-650). Two bodies, two price
# lists: `FMA=0` is the shipped definition, `FMA=1` is what a build buys when it accepts that.
#
# `FMA=1` 打开 `src/kernel/scalar/fc.c` 里可选的融合累加（`-DINFR_FMA`）。它是**开关而不是默认**，
# 因为融合体在每个「期望在宿主烘焙」的整网链上都会回答 exit 11（`k2m`/`m4-an386:fpv4` 实测，
# gaps G-650）。两个体、两张价目表：`FMA=0` 是出货定义，`FMA=1` 是接受代价的构建买到的那个。
FMA=${FMA:-0}
CPU=${CPU:-cortex-m4}
BOARD=${BOARD:-mps2-an386}

case "$Q8_KIND" in
fixed) Q8_DEFS=() ;;
portable) Q8_DEFS=(-DQ8_PORTABLE) ;;
*)
    echo "run_mcu_instr: unknown requant encoding '$Q8_KIND' (fixed|portable)" >&2
    exit 2
    ;;
esac

case "$TIER_KNOB" in
scalar)
    # `fc` is the fp32 cell (soft/hard is a float-ABI question) and `fc8` is the int8 cell that has a
    # body in both tiers -- that pair is what makes a tier comparison possible at all.
    # `fc` 是 fp32 格（soft/hard 是浮点 ABI 问题），`fc8` 是两档都有内核体的 int8 格——正是这一对让
    # 档位比较成为可能。
    VARIANT_LIST=(base:NO_KERNEL dot:BENCH_SET=1 fc:BENCH_SET=2 both:BENCH_SET=0 fc8:BENCH_SET=3 init:BENCH_SET=5 dotq:BENCH_SET=6)
    TIER_DEFS=()
    SUM_LABEL=both
    SUM_PARTS="dot fc"
    ;;
arm_m)
    # The DSP tier has no fp32 body (by design: `src/kernel/arm_m/` is dot/fc/relu on int8/int16), so
    # its row set is the int8 one. `both8` is the additivity partner.
    # DSP 档位没有 fp32 内核体（这是设计：`src/kernel/arm_m/` 是 int8/int16 上的 dot/fc/relu），所以
    # 它的行集合是 int8 那一套。`both8` 是additivity 的对家。
    # `split8` is the shape the operator used to have -- accumulator to memory, then a second call to
    # requantise -- so `fc8 - split8` prices fusing them, which is the decision the convolution
    # operator is waiting on (gaps G-568). It sits beside `both8`, which is **two dot-shaped
    # calls**, not a split: that pair answers a different question and was misread as this one once.
    #
    # `split8` 是算子**过去**的形状——累加器落内存、第二次调用做再量化——所以 `fc8 - split8`
    # 给出的正是"合成一次"的价钱，也就是卷积算子当前在等的那个裁定（gaps G-568）。它与 `both8`
    # 并列，而 `both8` 是**两次点积形状的调用**、不是拆分：那一对回答的是另一个问题，曾被当成这
    # 个问题读过一次。
    # `packed` prices the one layout change the kernels cannot express today: weights stored in
    # the 16-bit lanes `SMLAD` wants, so the two `SXTB16` per four MACs disappear from the inner
    # loop and one extra load takes their place. It is a harness-only body and it checks its sum
    # against the shipped row before the counter runs (gaps G-575).
    #
    # `packed` 给"今天内核表达不了的唯一布局改动"定价：权重按 `SMLAD` 要的 16 位车道存放，
    # 于是内层循环每 4 个 MAC 的那两条 `SXTB16` 消失、换一次额外加载。它只存在于 harness，
    # 并且在计数器开跑之前先与出货行核对和（gaps G-575）。
    VARIANT_LIST=(base:NO_KERNEL dot:BENCH_SET=1 fc8:BENCH_SET=3 both8:BENCH_SET=4
                  split8:BENCH_SET=6 packed:BENCH_SET=11
                  packedfill:BENCH_SET=12 packedcall:BENCH_SET=13 relu8:BENCH_SET=14)
    TIER_DEFS=(-DBENCH_ARM_M)
    SUM_LABEL=both8
    SUM_PARTS="dot fc8"
    ;;
cmsis)
    # The opponent column. CMSIS-NN 8.0.0 is compiled **into the same image** with the same house
    # compiler and the same flags, so the comparison is one number against another and not one
    # build against another. Two rows only: CMSIS-NN publishes no int8 dot product, so there is no
    # opponent for the `dot` row and no additivity partner -- the bench refuses BENCH_SET 1/4 with a
    # `#error` rather than measuring something else under the wrong name.
    #
    # 对手列。CMSIS-NN 8.0.0 用**同一个 house 编译器、同一套开关**编进**同一张镜像**，所以比较是一个数
    # 对另一个数，而不是一次构建对另一次构建。只有两行：CMSIS-NN 不提供 int8 点积，因此 `dot` 行没有
    # 对手、也没有 additivity 对家——bench 用 `#error` 拒绝 BENCH_SET 1/4，而不是换个东西顶着这个名
    # 字去量。
    VARIANT_LIST=(base:NO_KERNEL fc8:BENCH_SET=3)
    TIER_DEFS=(-DBENCH_CMSIS_NN)
    SUM_LABEL=""
    SUM_PARTS=""
    NEED_CMSIS=1
    ;;
conv)
    # Whole-operator rows: one int8 convolution, ours against CMSIS-NN's. These need the **runtime**
    # linked (the operator lives in src/runtime, which is C++), so this tier builds and links the
    # runtime and the backend as well -- and drops `xnnpack_policy.c`, which calls `sysconf` and is
    # exactly the link error the KAT runner records for the vendor tier.
    #
    # 整算子行：一次 int8 卷积，我们 对 CMSIS-NN。它们要链 **runtime**（算子在 src/runtime，是 C++），
    # 所以这个档位连 runtime 与 backend 一起编译链接——并丢掉 `xnnpack_policy.c`（它要 `sysconf`，
    # 正是 KAT 里厂商档记录的那条链接错误）。
    # `CONV_DEFS` appends defines to the `ours` variant only, so one image can price a shape term
    # (`CONV_DEFS=-DCONV_K=1`) without a switch inside the operator. Empty by default: the row
    # stays the same measurement it was (gaps G-566).
    #
    # `CONV_DEFS` 只给 `ours` 变体追加宏，于是同一张镜像能给某个形状项定价
    # （`CONV_DEFS=-DCONV_K=1`），而**不必在算子里加开关**。默认空：这一行仍是原来那次测量
    # （gaps G-566）。
    # The shape belongs to the measurement, not to either implementation, so `CONV_DEFS` goes to
    # both variants: a ratio between two different shapes would be a ratio between two different
    # questions (gaps G-566).
    #
    # 形状属于**测量**而不属于任何一方，所以 `CONV_DEFS` 同时给两个变体：两个不同形状的比值，
    # 就是两个不同问题的比值（gaps G-566）。
    # `ours32` is the fp32 twin. It has **no opponent column**: CMSIS-NN 8.0.0's `_f32` files do not
    # compile under this package's options, so the row answers "cost per MAC of our own fp32
    # operator", not "how far behind tier-1" (gaps G-571).
    #
    # `ours32` 是 fp32 孪生行。它**没有对手列**：CMSIS-NN 8.0.0 的 `_f32` 文件在本包选项下编不过，
    # 所以这一行回答的是"我们自己的 fp32 整算子每个 MAC 多少条"，不是"落后 tier-1 多少"（gaps G-571）。
    VARIANT_LIST=(base:NO_KERNEL ours:"BENCH_SET=7 ${CONV_DEFS:-}"
                  ours32:"BENCH_SET=10 ${CONV_DEFS:-}"
                  theirs:"BENCH_SET=8 -DBENCH_CMSIS_NN ${CONV_DEFS:-}")
    TIER_DEFS=()
    SUM_LABEL=""
    SUM_PARTS=""
    NEED_CMSIS=1
    NEED_RUNTIME=1
    ;;
*)
    echo "run_mcu_instr: unknown tier '$TIER_KNOB' (scalar|arm_m|cmsis)" >&2
    exit 2
    ;;
esac

ROOT=$(cd "$(dirname "$0")/../../../../.." && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/tmp/infr_mcu_instr}
OBJ="$OUT/obj_${FLOAT_ABI}_fma$FMA"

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
if [ "$FMA" = "1" ]; then
    CFLAGS+=(-DINFR_FMA)
fi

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
    # The argv shape is copied from `qa/qemu/run_kat.py`, the only counter on this box that is
    # known to work: `-display/-monitor/-serial none` plus
    # `-semihosting-config enable=on,target=native`.
    #
    # The first version of this script used bare `-nographic` + `-semihosting` and hung for the
    # whole `timeout` while the trace stayed **empty** -- QEMU never executed a single block. A
    # hang with zero traces is not a slow emulator, it is an emulator that never started working:
    # `-nographic` muxes the monitor onto stdio, and the stdin of a background terminal never
    # reaches EOF. The ELFs from that run execute 7935 blocks in under a second today with the
    # argv below, so the image was never the problem.
    #
    # argv 形状抄自 `qa/qemu/run_kat.py`（本机唯一确认可用的计数器）：
    # `-display/-monitor/-serial none` 配 `-semihosting-config enable=on,target=native`。
    #
    # 本脚本第一版用裸 `-nographic` + `-semihosting`，结果整整耗完 `timeout` 而 trace 是**空的**
    # ——QEMU 一条块都没执行。"卡住且零 trace" 不是模拟器慢，是模拟器从没开始干活：
    # `-nographic` 会把 monitor 复用到 stdio 上，而后台终端的 stdin 永远等不到 EOF。那批 ELF 用
    # 下面的 argv 今天一秒内就跑完 7935 个块，所以镜像从来不是问题所在。
    #
    # `-D` sends the `-d` log into a file of our choosing instead of stderr, so a QEMU that dies
    # before executing anything leaves its own explanation in the same file we are about to read.
    # `-D` 把 `-d` 日志写进我们指定的文件而不是 stderr，于是"还没执行就死掉"的 QEMU 会把它的解释
    # 留在我们紧接着要读的那个文件里。
    #
    # `-singlestep` is not decoration: without it `-d exec` logs one line per **translated block**,
    # and the same base image reads 542 instead of 7935. That is a 14.6x undercount that no
    # determinism check can catch, because it is stable. Measured, on purpose, both ways.
    # `-singlestep` 不是装饰：不给它，`-d exec` 每**翻译块**只记一行，同一张 base 镜像读出 542 而不是
    # 7935——一个 14.6 倍的少算，而且任何"两次一致"的检查都抓不到，因为它稳定。这个对比是特意量的。
    timeout "${TIME_LIMIT:-120}" qemu-system-arm -M "$BOARD" \
        -display none -monitor none -serial none \
        -semihosting-config enable=on,target=native \
        -kernel "$elf" -d exec -singlestep -D "$trace" >/dev/null 2>&1
    local rc=$?
    local n
    n=$(grep -c '^Trace' "$trace" 2>/dev/null)
    n=${n:-0}
    if [ "$rc" -ne 0 ]; then
        echo "run_mcu_instr: $elf exited $rc after $n instructions" >&2
        # Keep the trace and show everything that is not a block: that is where QEMU says why.
        # 保留 trace 并显示所有非块行：QEMU 的原因就写在那里。
        echo "run_mcu_instr: trace kept at $trace; non-Trace lines follow:" >&2
        grep -v '^Trace' "$trace" 2>/dev/null | head -20 >&2
        return 1
    fi
    rm -f "$trace"
    echo "$n"
}

echo "run_mcu_instr: $VER"
echo "run_mcu_instr: board=$BOARD cpu=$CPU float=$FLOAT_ABI tier=$TIER_KNOB q8=$Q8_KIND macs=$N_MACS"

build_objects || { echo "run_mcu_instr: object build failed" >&2; exit 3; }

TIER_OBJS=()
TIER_INCS=()
if [ "${NEED_RUNTIME:-0}" = 1 ]; then
    RT_OBJ="$OUT/runtime_obj_${FLOAT_ABI}"
    if [ ! -f "$RT_OBJ/.complete" ]; then
        rm -rf "$RT_OBJ"
        mkdir -p "$RT_OBJ"
        CXX="${CC%gcc}g++"
        for f in "$ROOT"/src/runtime/*.cpp; do
            "$CXX" -mcpu="$CPU" -mthumb -O2 -std=c++17 -fno-exceptions -fno-rtti \
                -fno-threadsafe-statics -ffp-contract=off "${FP_FLAGS[@]}" -I"$ROOT/include" \
                -c "$f" -o "$RT_OBJ/$(basename "${f%.cpp}").o" || {
                echo "run_mcu_instr: runtime object failed: $f" >&2
                exit 5
            }
        done
        for f in "$ROOT"/src/backend/*.c "$ROOT"/src/format/*.c; do
            case "$f" in
            *xnnpack_policy.c) continue ;;
            esac
            "$CC" -mcpu="$CPU" -mthumb -O2 -std=c11 -ffp-contract=off "${FP_FLAGS[@]}" \
                -I"$ROOT/include" -c "$f" -o "$RT_OBJ/$(basename "${f%.c}").o" || {
                echo "run_mcu_instr: backend object failed: $f" >&2
                exit 5
            }
        done
        : >"$RT_OBJ/.complete"
    fi
    TIER_OBJS=("$RT_OBJ"/*.o)
fi
if [ "${NEED_CMSIS:-0}" = 1 ]; then
    # Resolve the opponent's **sources** the same way the toolchain is resolved: by globbing the
    # Conan cache. A checkout is what the comparison needs -- CMSIS-NN is portable C, and the point
    # is to measure it with *this* compiler and *this* `-mcpu`, which the host package cannot do.
    #
    # When the tree is absent the run **skips loudly and measures nothing**: a missing opponent is
    # not a zero-cost opponent, and a table that silently loses its third column is worse than no
    # table (INV-6 pattern: `workspace/`-dependent steps must skip with their reason printed).
    #
    # 对手的**源码**按解析工具链的同一口径解析：在 Conan 缓存里 glob。比较需要源码——CMSIS-NN 是可移植
    # C，要的是用**这个**编译器、**这个** `-mcpu` 去量它，宿主包做不到这件事。
    #
    # 这棵树不在时，运行**响亮地跳过、什么都不量**：缺对手不等于零成本对手，一张安静地丢掉第三列的
    # 表比没有表更糟（INV-6 的模式：依赖 `workspace/` 的步骤必须打印理由后跳过）。
    CMSIS_SRC=""
    for d in "$HOME"/.conan2/p/cmsis*/s; do
        if [ -f "$d/Source/FullyConnectedFunctions/arm_fully_connected_s8.c" ] \
            && [ -f "$d/Include/arm_nnfunctions.h" ]; then
            CMSIS_SRC=$d
            break
        fi
    done
    if [ -z "$CMSIS_SRC" ]; then
        echo "run_mcu_instr: SKIP tier=cmsis: no CMSIS-NN source tree under ~/.conan2/p/cmsis*/s" >&2
        echo "run_mcu_instr:              nothing was measured; install cmsis-nn or point the cache at one" >&2
        exit 0
    fi
    TIER_INCS=(-I"$CMSIS_SRC/Include")
    CMSIS_OBJ="$OUT/cmsisnn_obj_${FLOAT_ABI}"
    if [ ! -f "$CMSIS_OBJ/.complete" ]; then
        rm -rf "$CMSIS_OBJ"
        mkdir -p "$CMSIS_OBJ"
        n=0
        for f in "$CMSIS_SRC"/Source/*/*.c; do
            # The float families do not compile without the package's f16/f32 options -- measured:
            # exactly the 38 files whose names end in `_f16`/`_f32` fail, with "unknown type name
            # cmsis_nn_conv_params_f32". Skipping them by name is the same set the options gate,
            # and anything else that fails is still a hard error below.
            #
            # 浮点家族在没有包的 f16/f32 选项时编不过——实测：恰好是名字以 `_f16`/`_f32` 结尾的那 38 个
            # 文件失败，报 "unknown type name cmsis_nn_conv_params_f32"。按名字跳过它们，正是选项门控的
            # 那个集合；而**别的**任何失败仍然会在下面成为硬错误。
            case "$f" in
            *_f16.c | *_f32.c) continue ;;
            esac
            base=$(echo "${f#"$CMSIS_SRC"/}" | tr '/' '_' | sed 's/\.c$//')
            "$CC" -mcpu="$CPU" -mthumb -O2 -std=c11 "${FP_FLAGS[@]}" "${TIER_INCS[@]}" \
                -c "$f" -o "$CMSIS_OBJ/$base.o" || {
                echo "run_mcu_instr: CMSIS-NN object failed: $f" >&2
                exit 4
            }
            n=$((n + 1))
        done
        : >"$CMSIS_OBJ/.complete"
        echo "run_mcu_instr: CMSIS-NN objects: $n (from $CMSIS_SRC)"
    fi
    TIER_OBJS+=("$CMSIS_OBJ"/*.o)
fi

build_variant() {
    local name=$1 defs=$2 elf="$OUT/${FLOAT_ABI}_${TIER_KNOB}_${Q8_KIND}_$1.elf"
    # shellcheck disable=SC2086
    # `src/kernel/arm_m` is on the include path because the `packed` prototype reuses the shipped
    # DSP row's lane helpers instead of restating them: the point of pricing a layout change is to
    # measure the same arithmetic behind it.
    #
    # `src/kernel/arm_m` 在包含路径上，是因为 `packed` 样机复用了出货 DSP 行的车道助手而不是
    # 重述一遍：给布局改定价时，要量的是同一个算术。
    "$CC" -mcpu="$CPU" -mthumb -O2 -std=c11 -I"$ROOT/include" -I"$ROOT/src/kernel/scalar" \
        -I"$ROOT/src/kernel/arm_m" \
        "${TIER_INCS[@]}" "${FP_FLAGS[@]}" "${TIER_DEFS[@]}" "${Q8_DEFS[@]}" $defs -DN_MACS="$N_MACS" \
        -T "$HERE/link.ld" -nostartfiles --specs=nosys.specs "$HERE/bench.c" "$OBJ"/*.o "${TIER_OBJS[@]}" \
        -lm -lgcc -o "$elf" 2>"$OUT/$name.build.log"
    if [ $? -ne 0 ]; then
        echo "run_mcu_instr: link failed for $name, see $OUT/$name.build.log" >&2
        return 1
    fi
    echo "$elf"
}

ok=0
# Label == what it keeps. The first version had `fc:ONLY_DOT dot:ONLY_FC`, i.e. the printed label
# named the kernel that was **excluded**; a label that lies is the same class of defect as a
# measurement that lies, so the pairing is asserted by the only-dot / only-fc rows summing to
# `both`.
# 标签 == 它保留的那个内核。第一版写的是 `fc:ONLY_DOT dot:ONLY_FC`，即标签指的是被**排除**的内核；
# 标签说谎和测量说谎是同一类缺陷，所以这里的配对由"两条单跑之和等于合并那次"来兜底。
declare -A RESULT=()
for variant in "${VARIANT_LIST[@]}"; do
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
    RESULT[$name]=$a
    printf '  %-5s %10s\n' "$name" "$a"
done

# The subtraction is only legitimate if the parts add up: the base run shares the fills and the
# exit path with every variant, so `both - base` must equal `(dot - base) + (fc - base)`.
#
# Measured residual: **+2** (both is 2 instructions *cheaper* than the sum of the parts), at
# N_MACS=64 and again at 576 -- the size does not follow N, so it is not a per-element effect. The
# two calls sit next to each other in one basic block and share the argument setup (array address
# and the null `quant` pointer), which the compiler computes once. That is why the check carries a
# tolerance instead of demanding equality: a strict 0 would fire on correct code, and "make it
# equal" would mean defeating the compiler.
#
# 相减只有在"部分能合起来"时才合法：base 与每个变体共享填充与退出路径，所以
# `both - base` 必须等于 `(dot - base) + (fc - base)`。
#
# 实测残差：**+2**（both 比两部分之和少 2 条），N_MACS=64 与 576 都是 2——它不随 N 变，所以不是
# 逐元素效应。两个调用在同一个基本块里相邻，共享实参准备（数组地址与空 `quant` 指针），编译器只算
# 一次。所以这条检查带容差而不是要求严格相等：严格 0 会在正确代码上误报，而"让它相等"等于跟编译器
# 对着干。
if [ -n "${SUM_LABEL:-}" ] && [ -n "${RESULT[base]:-}" ] && [ -n "${RESULT[$SUM_LABEL]:-}" ]; then
    delta=$(( RESULT[$SUM_LABEL] - RESULT[base] ))
    parts=$(( 0 ))
    for name in $SUM_PARTS; do
        if [ -n "${RESULT[$name]:-}" ]; then parts=$(( parts + RESULT[$name] - RESULT[base] )); fi
    done
    nparts=$(printf '%s\n' $SUM_PARTS | wc -l)
    printf '  %-5s %10s  (%s - base; %s - %s*base = %s, residual %s)\n' \
        net "$delta" "$SUM_LABEL" "$SUM_PARTS" "$(( 1 + nparts ))" "$parts" "$(( delta - parts ))"
    if [ $(( delta - parts )) -gt 8 ] || [ $(( parts - delta )) -gt 8 ]; then
        echo "run_mcu_instr: additivity broken: $SUM_LABEL-base=$delta, parts sum=$parts" >&2
        ok=1
    fi
fi

exit "$ok"
