#!/usr/bin/env python3
"""A2.5 / C-05 -- measure the boundary of `if constexpr` dtype specialization.

Three variants of the same three hotspots are compiled from one source:

  generic     one loop body with a runtime dtype branch inside the hot loop;
  if_constexpr outer switch selects a `template<int D>` instance whose body uses
              `if constexpr` (the candidate shape);
  split       the shipped architecture: separate per-dtype bodies selected once
              outside the loop.

For each (workload, dtype) the driver checks that all variants produce the same
checksum, counts net ARMv7 instructions under qemu-arm (`-d exec -singlestep`,
reps=2 minus reps=1), measures host ns/rep, ARM object `.text` bytes and host
compile time. Results are engineering notes, not L4/L5 performance claims.

A2.5 / C-05：测 `if constexpr` dtype 特化的收益边界。同一份源生成三种变体：
generic（热循环内运行期 dtype 分支）、if_constexpr（外层 switch 选模板实例，体内
`if constexpr`）、split（本仓现行架构：按 dtype 拆开函数体、循环外选一次）。驱动校验
三变体校验和一致，并在 qemu-arm 下数净 ARMv7 指令数、量宿主 ns/rep、ARM 目标文件
`.text` 字节与宿主编译时间。结果只作工程笔记，不是 L4/L5 性能声明。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[4]
HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE / "measure_dtype_specialization.cxx"
DEFAULT_RESULT = HERE / "a2_5_dtype_specialization.json"
BOARD = ROOT / ".github" / "project" / "qa" / "boards" / "armv7hf-linux.json"

VARIANTS = ("generic", "if_constexpr", "split")
WORKLOADS = {
    "add": {"units": 4096, "host_reps": 20000, "unit_name": "element"},
    "fc": {"units": 16 * 64, "host_reps": 20000, "unit_name": "MAC"},
    "conv": {"units": 4 * 4 * 4 * 4 * 3 * 3, "host_reps": 1000, "unit_name": "nominal-MAC"},
}
DTYPES = ("f32", "i8")


def board_record():
    try:
        return json.loads(BOARD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def house_arm_tools():
    toolchain = board_record().get("toolchain") or {}
    probe = str(toolchain.get("version_probe") or "11.3")
    for cc in sorted(pathlib.Path.home().glob(".conan2/p/b/arm-*/p/bin/arm-none-linux-gnueabihf-gcc")):
        cxx = cc.with_name("arm-none-linux-gnueabihf-g++")
        if not cxx.is_file():
            continue
        done = subprocess.run([str(cc), "--version"], capture_output=True, text=True, check=False)
        first = (done.stdout.splitlines() or [""])[0]
        if probe in first:
            return cc, cxx
    return None


def available():
    tools = house_arm_tools()
    if tools is None:
        return "no house arm-none-linux-gnueabihf compiler reporting the board version probe"
    if shutil.which("qemu-arm") is None:
        return "qemu-arm is not on PATH"
    if shutil.which("c++") is None:
        return "c++ is not on PATH"
    return None


def variant_macro(name):
    return {"generic": 1, "if_constexpr": 2, "split": 3}[name]


def tool_version(cmd):
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (done.stdout.splitlines() or [""])[0]


def compile_host(name, outdir):
    exe = outdir / f"host_{name}"
    cmd = ["c++", "-O2", "-std=c++17", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti",
           f"-DVARIANT={variant_macro(name)}", str(SOURCE), "-o", str(exe)]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"host compile failed ({name}): {done.stderr[-1000:]}")
    return exe, cmd


def compile_arm(name, outdir, tools):
    _cc, cxx = tools
    exe = outdir / f"arm_{name}"
    obj = outdir / f"arm_{name}.o"
    flags = ["-O2", "-std=c++17", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti",
             "-march=armv7-a", "-mfpu=neon-vfpv4", "-mfloat-abi=hard",
             f"-DVARIANT={variant_macro(name)}"]
    done = subprocess.run([str(cxx), *flags, "-c", str(SOURCE), "-o", str(obj)],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"ARM compile failed ({name}): {done.stderr[-1000:]}")
    linked = subprocess.run([str(cxx), *flags, "-static", str(obj), "-lm", "-o", str(exe)],
                            capture_output=True, text=True, check=False)
    if linked.returncode != 0:
        raise RuntimeError(f"ARM link failed ({name}): {linked.stderr[-1000:]}")
    size_tool = cxx.with_name("arm-none-linux-gnueabihf-size")
    if not size_tool.is_file():
        size_tool = pathlib.Path(shutil.which("size") or "size")
    size = subprocess.run([str(size_tool), "-A", str(obj)], capture_output=True, text=True, check=False)
    text_bytes = 0
    for line in size.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith(".text"):
            text_bytes += int(parts[1])
    return exe, obj, text_bytes


def compile_time_ms(name, rounds=3):
    samples = []
    with tempfile.TemporaryDirectory(prefix="a25-cc-") as workdir:
        out = pathlib.Path(workdir) / f"{name}.o"
        cmd = ["c++", "-O2", "-std=c++17", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti",
               f"-DVARIANT={variant_macro(name)}", "-c", str(SOURCE), "-o", str(out)]
        for _ in range(rounds):
            start = time.perf_counter()
            done = subprocess.run(cmd, capture_output=True, text=True, check=False)
            samples.append((time.perf_counter() - start) * 1000.0)
            if done.returncode != 0:
                raise RuntimeError(f"compile time run failed ({name}): {done.stderr[-500:]}")
    samples.sort()
    return round(samples[len(samples) // 2], 2)


def run_checksum(exe, workload, dtype, reps=1):
    done = subprocess.run([str(exe), workload, dtype, str(reps)], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"run failed {exe.name} {workload}/{dtype}: {done.stderr[-500:]}")
    match = re.search(r"CHECKSUM=([0-9a-fA-F]+)", done.stdout)
    if not match:
        raise RuntimeError(f"no checksum from {exe.name}: {done.stdout!r} {done.stderr[-300:]}")
    return match.group(1).lower()


def run_host_time(exe, workload, dtype):
    reps = WORKLOADS[workload]["host_reps"]
    samples = []
    for _ in range(3):
        done = subprocess.run([str(exe), workload, dtype, str(reps), "time"], capture_output=True, text=True,
                              check=False)
        if done.returncode != 0:
            raise RuntimeError(f"timed run failed: {done.stderr[-500:]}")
        match = re.search(r"NS=([0-9.]+)", done.stdout)
        if not match:
            raise RuntimeError(f"no NS from timed run: {done.stdout!r}")
        samples.append(float(match.group(1)) / reps)
    samples.sort()
    return round(samples[len(samples) // 2], 2)


def count_qemu_instructions(exe, workload, dtype, reps):
    with tempfile.TemporaryFile() as trace:
        done = subprocess.run(
            ["qemu-arm", "-cpu", "cortex-a7", "-d", "exec", "-singlestep", str(exe), workload, dtype, str(reps)],
            stdout=subprocess.PIPE, stderr=trace, text=False, check=False,
        )
        trace.seek(0)
        count = 0
        for line in trace:
            if line.startswith(b"Trace"):
                count += 1
    if done.returncode != 0:
        raise RuntimeError(f"qemu failed: rc={done.returncode} stdout={done.stdout[-300:]!r}")
    return count


def measure():
    reason = available()
    if reason:
        print(f"[a2.5] SKIP {reason}")
        return 3
    tools = house_arm_tools()
    assert tools is not None
    result = {
        "schema": 1,
        "experiment": "A2.5 / C-05 if constexpr vs runtime-branch vs split per-dtype bodies",
        "claim_level": "engineering-note (below L4/L5; no silicon or throughput claim)",
        "host": {
            "compiler": tool_version(["c++", "--version"]),
            "flags": ["-O2", "-std=c++17", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti"],
        },
        "arm": {
            "compiler": tool_version([str(tools[1]), "--version"]),
            "flags": ["-O2", "-std=c++17", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti",
                      "-march=armv7-a", "-mfpu=neon-vfpv4", "-mfloat-abi=hard", "-static"],
            "qemu": tool_version(["qemu-arm", "--version"]),
        },
        "workloads": {name: {"units": info["units"], "unit_name": info["unit_name"],
                             "host_reps": info["host_reps"]} for name, info in WORKLOADS.items()},
        "variants": {},
        "rows": [],
    }
    with tempfile.TemporaryDirectory(prefix="a25-measure-") as workdir:
        out = pathlib.Path(workdir)
        host_exes = {}
        arm_exes = {}
        for name in VARIANTS:
            host_exes[name], _ = compile_host(name, out)
            arm_exes[name], _obj, text_bytes = compile_arm(name, out, tools)
            result["variants"][name] = {
                "arm_text_bytes": text_bytes,
                "host_compile_ms_median": compile_time_ms(name),
            }
        checksums_equal = True
        for workload in WORKLOADS:
            for dtype in DTYPES:
                reference = None
                for name in VARIANTS:
                    checksum = run_checksum(host_exes[name], workload, dtype)
                    if reference is None:
                        reference = checksum
                    elif checksum != reference:
                        checksums_equal = False
                        print(f"[a2.5] FAIL checksum mismatch {workload}/{dtype}: {name}={checksum} != {reference}")
                        return 1
                    c1 = count_qemu_instructions(arm_exes[name], workload, dtype, 1)
                    c2 = count_qemu_instructions(arm_exes[name], workload, dtype, 2)
                    instr = c2 - c1
                    units = WORKLOADS[workload]["units"]
                    result["rows"].append({
                        "workload": workload,
                        "dtype": dtype,
                        "variant": name,
                        "checksum": checksum,
                        "arm_instr_per_rep": instr,
                        "arm_instr_per_unit": round(instr / units, 4),
                        "host_ns_per_rep": run_host_time(host_exes[name], workload, dtype),
                        "arm_text_bytes": result["variants"][name]["arm_text_bytes"],
                        "host_compile_ms_median": result["variants"][name]["host_compile_ms_median"],
                    })
    result["checksums_equal"] = checksums_equal
    result["conclusion"] = (
        "if_constexpr removes an inner dtype branch only when a generic loop carries it; against the "
        "shipped split per-dtype bodies its instruction and code-size delta is the measured comparison "
        "in rows, so promotion requires the split candidate to lose on the same workload without "
        "exceeding the profile budget. This run is an engineering note, not an L4/L5 claim."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true", help="exit 0 when ARM/QEMU toolchain is available")
    parser.add_argument("--json", action="store_true", help="print the JSON record instead of the summary")
    parser.add_argument("--write", action="store_true", help=f"write {DEFAULT_RESULT.relative_to(ROOT)}")
    args = parser.parse_args()
    if args.available:
        reason = available()
        if reason:
            print(f"[a2.5] unavailable: {reason}")
            return 3
        print("[a2.5] available")
        return 0
    outcome = measure()
    if isinstance(outcome, int):
        return outcome
    text = json.dumps(outcome, indent=2) + "\n"
    if args.json:
        print(text, end="")
    else:
        print("[a2.5] engineering-note measurements (below L4/L5; no chip claim)")
        for variant, info in outcome["variants"].items():
            print(f"  {variant:12s} arm_text={info['arm_text_bytes']} B  "
                  f"host_compile_median={info['host_compile_ms_median']} ms")
        for row in outcome["rows"]:
            print(f"  {row['workload']:4s}/{row['dtype']:3s}/{row['variant']:12s} "
                  f"instr/unit={row['arm_instr_per_unit']:.4f} "
                  f"host_ns/rep={row['host_ns_per_rep']:.2f}")
    if args.write:
        DEFAULT_RESULT.write_text(text, encoding="utf-8")
        print(f"[a2.5] wrote {DEFAULT_RESULT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
