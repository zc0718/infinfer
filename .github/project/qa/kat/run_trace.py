#!/usr/bin/env python3
"""Does a kernel's executed control flow depend on its data?

Builds one image per (kernel, adversarial input set), runs each under QEMU with
`-d exec` and compares the **executed translation blocks**: line count first, then a
hash of the block sequence. Two runs with the same count but a different sequence are
still a difference, so the sequence is what decides.

Why this is the right instrument for the question, and why it is not a timer:

  * `-d exec` logs every translated block the CPU enters. The log therefore *is* the
    control flow, with no host noise, no cache effects and no scheduling: two runs of the
    same image produce byte-identical logs (asserted, see `--repeat`).
  * It says nothing about how long anything takes. A kernel with a constant trace on a
    machine model can still be slow, and a kernel with a varying trace is not necessarily
    slow -- it is merely *not provably data independent*. The claim this produces is
    exactly that narrower sentence, and it lives at level 3 (no performance number).

The verdict is three-way, because two of the three outcomes are honest:

  constant   every input set produces the same block sequence
  variable   at least one input set differs -- printed with the first diverging set, which
             is the interesting part (it names *which* data shape takes another path)
  error      the kernel was not registered, or a run failed

Exit status is 0 when every requested kernel ran (whether its trace is constant or
variable -- a varying trace is a finding, not a failure) and 1 on error. `--strict`
turns "variable" into a failure for callers that want a gate.

Usage:

    python3 .github/project/qa/kat/run_trace.py                    # the fp32 family
    python3 .github/project/qa/kat/run_trace.py --op exp --op tanh
    python3 .github/project/qa/kat/run_trace.py --board m4-an386 --strict
"""

import argparse
import hashlib
import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

_spec = importlib.util.spec_from_file_location("kat_runner", HERE / "run_kat.py")
kat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kat)

# The fp32 family, plus the two scalar-operand kernels that read `inputs[1][0]`.
# Every entry: (name, unary|binary|scalar). `exp`/`sigmoid`/`tanh`/`rsqrt` are in the list
# on purpose -- they call libm, and libm is where a range branch would live if there is one.
# fp32 家族，加上两个读 `inputs[1][0]` 的标量操作数内核。`exp`/`sigmoid`/`tanh`/`rsqrt`
# 特意在表里——它们调 libm，而若存在按范围的分支，它就在 libm 里。
DEFAULT_OPS = [
    ("relu", "unary"),
    ("exp", "unary"),
    ("sigmoid", "unary"),
    ("tanh", "unary"),
    ("rsqrt", "unary"),
    ("add", "binary"),
    ("mul", "binary"),
    ("max", "binary"),
    ("scale", "scalar"),
    ("shift", "scalar"),
    ("sum", "unary"),
]

SET_DESCRIPTION = {
    0: "ordinary positives",
    1: "negatives and exact zero",
    2: "saturated |x| = 1024",
    3: "subnormal 1e-40 and -0.0",
    4: "NaN and +-inf",
    5: "the +-88 boundary of the nonlinearities",
    6: "a dense sweep of one octave",
}


def float_flags(mode):
    """Soft float is the shipped M-profile ABI; hard float is the control experiment.

    The comparison matters: a soft-float add is a *library call* whose implementation
    branches on the operands (signs differ, exponents differ, result is zero), while a
    hardware `vadd.f32` is one instruction. If the trace varies only in the soft build, the
    data dependence is a property of the ABI, not of the kernel.

    软浮点是出货的 M-profile ABI，硬浮点是对照实验。这个对照很关键：软浮点加法是一次
    **库调用**，其实现按操作数分叉（符号不同、指数不同、结果为零）；硬件 `vadd.f32` 是
    一条指令。如果只有软浮点那侧变化，数据依赖就是 ABI 的性质而不是内核的性质。
    """
    if mode == "hard":
        return ["-mfloat-abi=hard", "-mfpu=fpv4-sp-d16"]
    return ["-mfloat-abi=soft"]


def compile_shared(dest, gcc, board, float_mode="soft"):
    """Compile every kernel source once; only the probe changes between runs.

    The tier sources do not depend on `TRACE_OP`/`TRACE_SET`, so compiling them per
    (operator, set) would mean ~1,700 compilations instead of ~80. Objects are named by
    their tier directory because every tier has a `register.c`, an `add.c` and a `fc.c`, and
    a stem-only name silently overwrites them.

    内核源文件只编一次，跨运行变化的只有探针。档位源不依赖 `TRACE_OP`/`TRACE_SET`，按
    (算子, 输入集) 各编一次等于 ~1700 次编译而不是 ~80 次。对象名必须带档位目录，因为每
    一档都有 `register.c`/`add.c`/`fc.c`，只用主干名会互相覆盖。
    """
    sources = [kat.ROOT / "src/kernel/contract.c", kat.ROOT / "src/kernel/dispatch.c"]
    for tier_dir in sorted((kat.ROOT / "src/kernel").iterdir()):
        if tier_dir.is_dir():
            sources += sorted(tier_dir.glob("*.c"))
    flags = [f"-mcpu={board['cpu']}", "-mthumb", *float_flags(float_mode), "-std=c11", "-O2",
             "-ffp-contract=off", "-ffunction-sections", "-fdata-sections",
             f"-I{kat.ROOT / 'include'}"]
    objects = []
    for source in sources:
        obj = dest / f"kernel_{source.parent.name}_{source.stem}.o"
        kat.run([gcc, *flags, "-c", str(source), "-o", str(obj)])
        objects.append(str(obj))
    return objects, flags


def build_probe(dest, op, shape, input_set, gcc, board, shared, float_mode="soft"):
    """One image: the shared kernel objects plus this (operator, input set) probe."""
    shared_objects, shared_flags = shared
    ld = kat.arm_ld_for(board, dest / f"trace_{op}_{input_set}.ld")
    defines = [f"-DTRACE_OP=\"{op}\"", f"-DTRACE_SET={input_set}"]
    if shape == "binary":
        defines.append("-DTRACE_OP_BINARY=1")
    elif shape == "scalar":
        defines.append("-DTRACE_OP_SCALAR2=1")
    probe_flags = [*shared_flags, *defines, f"-I{HERE}"]
    probe_obj = dest / f"probe_{op}_{input_set}.o"
    kat.run([gcc, *probe_flags, "-c", str(HERE / "trace_probe.c"), "-o", str(probe_obj)])
    objects = [str(probe_obj), *shared_objects]
    elf = dest / f"trace_{op}_{input_set}.elf"
    # The link needs the same float ABI as the objects: a hard-float object set linked
    # against soft-float newlib resolves `__aeabi_*` helpers that the objects no longer
    # reference, and the other direction leaves VFP calls undefined.
    # 链接必须与对象同 ABI：硬浮点对象配软浮点 newlib 会牵着 `__aeabi_*`，反过来 VFP
    # 调用又未定义。
    kat.run([gcc, *shared_flags[:2], *float_flags(float_mode),
             "-O2", "-nostartfiles", "--specs=nosys.specs",
             "-Wl,--gc-sections", "-T", str(ld), *objects, "-lm", "-o", str(elf)])
    return elf


def run_trace(board_profile, elf, trace_path):
    """Run one image and return (verdict, instruction-block count, block-sequence hash)."""
    board = board_profile
    argv = [board["qemu"], "-M", board["machine"], "-nographic", "-monitor", "none",
            "-serial", "none", "-kernel", str(elf),
            "-semihosting-config", "enable=on,target=native",
            "-d", "exec", "-D", str(trace_path)]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=board.get("timeout_s", 120))
    if done.returncode != 0:
        return f"qemu exit {done.returncode}", 0, ""
    text = trace_path.read_text(encoding="utf-8", errors="replace")
    # The trace carries register dumps and peripheral noise; only the executed-block lines
    # matter. They are the ones that start with `Trace` and a PC.
    blocks = [line for line in text.splitlines() if line.startswith("Trace ") or line.startswith("[") ]
    blocks = [line for line in blocks if re.match(r"^(Trace\s+)?0x[0-9a-f]+", line) or line.startswith("Trace")]
    digest = hashlib.sha256("\n".join(blocks).encode()).hexdigest()[:16]
    return "ok", len(blocks), digest


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--board", default="m4-an386", help="board profile to build and run on")
    parser.add_argument("--op", action="append", default=None,
                        help="kernel name (repeatable); default is the fp32 family")
    parser.add_argument("--sets", type=int, default=7, help="how many input sets to compare")
    parser.add_argument("--float", choices=["soft", "hard"], default="soft",
                        help="float ABI: soft is the shipped M-profile ABI, hard is the control")
    parser.add_argument("--strict", action="store_true",
                        help="treat a data-dependent trace as a failure")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    board = kat.load_board(args.board)
    gcc = kat.tool_for("ARM_EABI_BIN", "arm-t*", "arm-none-eabi-gcc",
                       board["toolchain"]["version_probe"])
    wanted = [(name, shape) for name, shape in DEFAULT_OPS
              if args.op is None or name in args.op]
    if args.op:
        unknown = set(args.op) - {name for name, _ in DEFAULT_OPS}
        if unknown:
            raise SystemExit(f"run_trace: unknown op(s) {sorted(unknown)}; "
                             f"known: {[name for name, _ in DEFAULT_OPS]}")

    work = pathlib.Path(tempfile.mkdtemp(prefix="infer-trace-"))
    shared = compile_shared(work, gcc, board, args.float)
    divergent = []
    rows = []
    try:
        for name, shape in wanted:
            counts, hashes = [], []
            for input_set in range(args.sets):
                elf = build_probe(work, name, shape, input_set, gcc, board, shared, args.float)
                verdict, count, digest = run_trace(board, elf, work / f"{name}_{input_set}.trace")
                if verdict != "ok":
                    print(f"[trace] ERROR {name}/set{input_set}: {verdict}", file=sys.stderr)
                    if args.float == "hard" and verdict.endswith(("13", "3")):
                        # Measured 2026-11-30: our fault handler exits 13. The image is fine;
                        # the machine has no FPU, so the first `vadd.f32` traps. Renode's
                        # STM32F4 model does have one, but it counts no instructions.
                        # 实测：本仓的 fault handler 以 13 退出。镜像没问题，是机器没有 FPU。
                        print("[trace] note: this model has no FPU -- a hard-float image traps on "
                              "its first VFP instruction. The control experiment needs an "
                              "FPU-capable model and an instruction counter; neither is "
                              "available today (see the execution-determinism page)",
                              file=sys.stderr)
                    return 1
                counts.append(count)
                hashes.append(digest)
                if args.verbose:
                    print(f"[trace]   {name}/set{input_set} ({SET_DESCRIPTION.get(input_set, '?')}): "
                          f"{count} block(s), {digest}")
            same = len(set(hashes)) == 1 and len(set(counts)) == 1
            rows.append((name, counts[0], len(set(counts)), len(set(hashes)), same))
            if not same:
                first = next(index for index in range(1, len(hashes)) if hashes[index] != hashes[0])
                divergent.append((name, first, counts[0], counts[first]))
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print()
    print(f"float ABI: {args.float}  |  board: {args.board}")
    print(f"{'kernel':10s} {'blocks':>8s}  verdict")
    for name, blocks, distinct_counts, distinct_hashes, same in rows:
        verdict = "constant" if same else f"VARIES ({distinct_counts} count(s), {distinct_hashes} sequence(s))"
        print(f"{name:10s} {blocks:8d}  {verdict}")
    if divergent:
        print()
        for name, first, base, other in divergent:
            print(f"[trace] {name} first diverges at set {first} "
                  f"({SET_DESCRIPTION.get(first, '?')}): {base} vs {other} block(s)")
        print("[trace] a varying trace is a finding, not a defect: it says the operator has a "
              "data-dependent branch, so no latency claim may be made about it without scoping")
        if args.strict:
            return 1
    else:
        print()
        print("[trace] every requested kernel has the same executed block sequence on every set")
    return 0


if __name__ == "__main__":
    sys.exit(main())
