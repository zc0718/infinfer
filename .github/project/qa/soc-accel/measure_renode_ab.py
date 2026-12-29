#!/usr/bin/env python3
"""Face-level A/B on a board model: F0 against F1, same chain, same input.

What a "face" is here (see `baseline.json`): F0 is the build with every optional
dependency off; F1 is the same chain built with the target's vendor library on. The two
images differ in exactly that, and the harness refuses to report a ratio if they differ
anywhere else.

Three numbers come out of every run, and only two of them are rulers:

  ticks         the guest's SysTick, bracketed around `kat_run` by `-DKAT_TIME`
  instructions  the emulator's own counter, `sysbus.cpu GetCurrentInstructionsCount`
  virtual time  *not* a ruler: `RunFor` advances the full period regardless, so the
                elapsed virtual time is always the requested period (measured)

`DWT->CYCCNT` is what `boards/renode-m4-stm32f407.json` names as the instrument, and it
does not exist on this model: `DWT_CTRL` reads back 0 and `CYCCNT` never moves. SysTick
does, in exact proportion to the work (see the comment in `kat_driver.c`).

The image is built with `-DKAT_NO_VERIFY`: F1's arithmetic is expected to disagree in
the last bits, and a run that stopped at the first disagreement would time a truncated
chain. The chain that certifies the numbers is the same chain built *without* that
switch, and it still compares.

    python3 .github/project/qa/soc-accel/measure_renode_ab.py --case k2i8 --repeat 5
    python3 .github/project/qa/soc-accel/measure_renode_ab.py --case k2i8 --faces F0 --repeat 1
"""

import argparse
import importlib.util
import json
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents
            if (p / "metadata.json").is_file())
KAT_DIR = ROOT / ".github" / "project" / "qa" / "kat"
RENODE_DIR = ROOT / ".github" / "project" / "qa" / "renode"
CMSIS = ROOT / "workspace" / "referential_repos" / "CMSIS-NN"

#: The CMSIS-NN translation units `infr_backend_conv2d_i8` / `infr_backend_fc_i8` need,
#: the same measured set `prep/measure_cmsis_conv_i8.py` links (G-385). Written out
#: rather than globbed so a CMSIS-NN upgrade adding a dependency shows up as an undefined
#: symbol instead of quietly changing the measurement.
CMSIS_SOURCES = [
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_s8_s16.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_row_offset_s8_s16.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_s8_to_s16_unordered_with_offset.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_3x3_s8.c",
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_s8.c",
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_nn_vec_mat_mult_t_s8.c",
]

#: How much slower a `-O0` build of one face must measure before the instrument counts as
#: alive. Measured before it was written down (2026-12-04, `k2i8` F1@`-O0` against F1@`-O2`,
#: one round each): ticks 98,666/52,352 = 1.885x, instructions 153,536/78,974 = 1.944x. 1.3
#: sits below both and well above 1.0: it cannot pass by accident, and it does not redden
#: because a compiler got a little better at folding a loop.
#:
#: 同一个面的 `-O0` 构型必须测出明显更慢，仪器才算活着。阈值是先量后写的（2026-12-04，`k2i8`
#: 的 F1@`-O0` 对 F1@`-O2`，各一轮）：tick 98,666/52,352 = 1.885 倍、指令
#: 153,536/78,974 = 1.944 倍。1.3 低于两个实测值、又远高于 1.0：它不可能碰巧通过，也不会因为
#: 编译器把某个循环折好一点而变红。
CONTROL_MARGIN = 1.3

MEASURE_FLAGS = ["-DKAT_TIME=1", "-DKAT_NO_VERIFY=1"]
SYMBOLS = ("kat_time_start", "kat_time_end", "kat_time_wraps", "kat_time_state")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rk = load("kat_run_kat", KAT_DIR / "run_kat.py")
rr = load("renode_run_kat", RENODE_DIR / "run_kat.py")


def symbol_addresses(elf, nm):
    out = subprocess.run([str(nm), str(elf)], capture_output=True, text=True, check=True).stdout
    found = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] in SYMBOLS:
            found[parts[2]] = int(parts[0], 16)
    missing = [name for name in SYMBOLS if name not in found]
    if missing:
        raise SystemExit(f"measure_renode_ab: {elf.name} has no {', '.join(missing)} -- "
                         f"was it built without -DKAT_TIME?")
    return found


def read_word(monitor, address):
    out = monitor.cmd(f"sysbus ReadDoubleWord 0x{address:08x}")
    values = re.findall(r"0x([0-9a-fA-F]{8})", out)
    if not values:
        raise SystemExit(f"measure_renode_ab: no value read back from 0x{address:08x}: {out!r}")
    return int(values[-1], 16)


def run_once(board, image, addresses, label):
    """One Renode run: returns ticks, wraps, instructions, exit code, host seconds."""
    platform = rr.PLATFORMS / f"{board['platform']}.repl"
    launcher = rr.find_renode()
    port = rr.free_port()
    machine = "ab"
    log_file = tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", prefix=f"measure_renode_ab_{label}_",
                                           suffix=".log", delete=False)
    log = pathlib.Path(log_file.name)
    started = time.time()
    with log_file as handle:
        process = subprocess.Popen([launcher, "--disable-xwt", "--plain", "-P", str(port)],
                                   stdout=handle, stderr=subprocess.STDOUT, text=True)
        try:
            monitor = rr.Monitor(port, machine)
            monitor.cmd('mach create "%s"' % machine)
            out = monitor.cmd(f"machine LoadPlatformDescription @{platform}")
            if "There was an error" in out:
                raise SystemExit(f"measure_renode_ab: platform rejected: {out.strip()}")
            out = monitor.cmd(f"sysbus LoadELF @{image}")
            if "There was an error" in out:
                raise SystemExit(f"measure_renode_ab: image rejected: {out.strip()}")
            out = monitor.cmd('emulation RunFor "00:00:30"', timeout=board.get("timeout_s", 180))
            if "There was an error" in out:
                raise SystemExit(f"measure_renode_ab: emulation failed: {out.strip()}")
            start = read_word(monitor, addresses["kat_time_start"])
            end = read_word(monitor, addresses["kat_time_end"])
            wraps = read_word(monitor, addresses["kat_time_wraps"])
            state = read_word(monitor, addresses["kat_time_state"])
            instructions = monitor.cmd("sysbus.cpu GetCurrentInstructionsCount")
            monitor.close()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
    host_s = time.time() - started
    text = log.read_text(encoding="utf-8", errors="replace")
    log.unlink(missing_ok=True)
    exit_code = rr.semihost_exit(text)
    if exit_code is None:
        raise SystemExit(f"measure_renode_ab: {label} never exited (log: {log})")
    if state != 2:
        raise SystemExit(f"measure_renode_ab: {label} left the bracket at state {state} -- "
                         f"the chain did not run to completion")
    ticks = wraps * (0x1000000) + ((start - end) & 0x00FFFFFF)
    found = re.findall(r"0x([0-9a-fA-F]+)", instructions)
    return {
        "ticks": ticks,
        "wraps": wraps,
        "instructions": int(found[-1], 16) if found else None,
        "exit": exit_code,
        "host_s": round(host_s, 2),
        "_start": start,
        "_end": end,
    }


def build_face(board, chain, gcc, face, out_id, opt="-O2"):
    """Build one face's measurement image. F0: everything off. F1: the vendor library on."""
    flags = list(MEASURE_FLAGS)
    extra_sources = ()
    if face == "F1":
        flags += ["-DINFR_WITH_CMSIS_NN=1", "-I", str(CMSIS / "Include")]
        extra_sources = tuple(CMSIS_SOURCES)
    variant = {"id": out_id, "flags": flags, "opt": opt}
    return rk.build_target(board["id"], chain, gcc, None, variant=variant,
                           extra_sources=extra_sources)


def median_iqr(values):
    median = statistics.median(values)
    if len(values) < 2:
        return median, 0.0
    q = statistics.quantiles(values, n=4, method="inclusive")
    return median, q[2] - q[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="k2i8", help="chain id (see kat/run_kat.py --chain)")
    ap.add_argument("--board", default="renode-m4-stm32f407")
    ap.add_argument("--faces", default="F0,F1")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--band", type=float, default=0.10,
                    help="refuse a ratio whose IQR/median exceeds this (default 0.10)")
    ap.add_argument("--control", default=None, metavar="FACE@O0",
                    help="build this face at -O0 as a positive control: it must measure "
                         "slower than the same face at -O2, or the instrument is not alive")
    ap.add_argument("--control-margin", type=float, default=CONTROL_MARGIN)
    ap.add_argument("--out", default=None, help="results JSON (default: results/ab_<case>.json)")
    args = ap.parse_args()

    board = rr.load_board(args.board)
    if board.get("backend") != "renode":
        raise SystemExit(f"measure_renode_ab: {args.board} is not a renode board")
    probe = board["toolchain"]["version_probe"]
    gcc = rk.find_tool("ARM_EABI_BIN", "arm-*", "arm-none-eabi-gcc", probe)
    nm = gcc.parent / "arm-none-eabi-nm"

    faces = [face.strip() for face in args.faces.split(",") if face.strip()]
    if "F1" in faces and not CMSIS.is_dir():
        raise SystemExit(f"measure_renode_ab: no CMSIS-NN checkout at {CMSIS}")

    runs = {}
    for face in faces:
        print(f"[ab] building {args.case} {face} ...", flush=True)
        elf = build_face(board, args.case, gcc, face, f"ab_{face.lower()}")
        addresses = symbol_addresses(elf, nm)
        runs[face] = {"elf": str(elf), "samples": []}
        for i in range(args.repeat):
            sample = run_once(board, elf, addresses, f"{args.case}_{face}_{i}")
            print(f"[ab] {face} #{i}: ticks={sample['ticks']} "
                  f"instructions={sample['instructions']} exit={sample['exit']}", flush=True)
            runs[face]["samples"].append(sample)

    report = {"schema": 1, "case": args.case, "board": args.board,
              "faces": faces, "repeat": args.repeat, "band": args.band,
              "instrument": {"guest": "SysTick", "emulator": "GetCurrentInstructionsCount",
                             "dead": "DWT->CYCCNT reads 0 on this model"},
              "date": time.strftime("%Y-%m-%d"), "faces_detail": {}}

    control = None
    if args.control:
        # The half of the criterion that can fail. On this emulator the same image repeated
        # gives the same number every time, so "spread < 10%" can never redden -- and a check
        # that cannot fail is not a check. A `-O0` build of one face is a known-direction
        # change the ruler has to see: if it does not measure slower, nothing below is a
        # measurement.
        #
        # 判据里真能变红的那一半。这个模拟器上同一镜像重复得到同一个数，所以“离散度 <
        # 10%”永远红不了——一条不会失败的检查不是检查。同一个面的 `-O0` 构型是一个方向已知
        # 的变化，尺子必须看得见它：看不见，下面的一切都不是测量。
        face, _, opt = args.control.partition("@")
        opt = opt or "O0"
        print(f"[ab] control: building {args.case} {face} at -{opt} ...", flush=True)
        elf = build_face(board, args.case, gcc, face, f"ab_{face.lower()}_{opt.lower()}",
                         opt=f"-{opt}")
        addresses = symbol_addresses(elf, nm)
        control = {"face": face, "opt": f"-{opt}", "samples": []}
        for i in range(args.repeat):
            sample = run_once(board, elf, addresses, f"{args.case}_{face}_{opt}_{i}")
            print(f"[ab] control #{i}: ticks={sample['ticks']} "
                  f"instructions={sample['instructions']} exit={sample['exit']}", flush=True)
            control["samples"].append(sample)

    for face in faces:
        samples = runs[face]["samples"]
        ticks = [s["ticks"] for s in samples]
        instr = [s["instructions"] for s in samples if s["instructions"]]
        exits = sorted({s["exit"] for s in samples})
        report["faces_detail"][face] = {
            "elf": runs[face]["elf"],
            "ticks_median": median_iqr(ticks)[0],
            "ticks_iqr": median_iqr(ticks)[1],
            "instructions_median": median_iqr(instr)[0] if instr else None,
            "instructions_iqr": median_iqr(instr)[1] if instr else None,
            "exits": exits,
            "samples": [{k: v for k, v in s.items() if not k.startswith("_")} for s in samples],
        }
        print(f"[ab] {face}: ticks median={median_iqr(ticks)[0]} IQR={median_iqr(ticks)[1]} "
              f"instr median={median_iqr(instr)[0] if instr else None}", flush=True)

    verdict = {"ok": True, "why": []}
    if len(faces) == 2:
        f0 = report["faces_detail"]["F0"]
        f1 = report["faces_detail"]["F1"]
        s_ticks = [a["ticks"] / b["ticks"] for a, b in zip(runs["F0"]["samples"],
                                                           runs["F1"]["samples"])]
        s_instr = [a["instructions"] / b["instructions"]
                   for a, b in zip(runs["F0"]["samples"], runs["F1"]["samples"])
                   if a["instructions"] and b["instructions"]]
        med_ticks, iqr_ticks = median_iqr(s_ticks)
        med_instr, iqr_instr = median_iqr(s_instr) if s_instr else (None, None)
        report["ratio"] = {"tick_ratio_median": med_ticks, "tick_ratio_iqr": iqr_ticks,
                           "instruction_ratio_median": med_instr,
                           "instruction_ratio_iqr": iqr_instr}
        if not iqr_ticks / med_ticks <= args.band:
            verdict["ok"] = False
            verdict["why"].append(f"tick ratio spread {iqr_ticks / med_ticks:.3f} > band {args.band}")
        if med_instr is not None and not iqr_instr / med_instr <= args.band:
            verdict["ok"] = False
            verdict["why"].append(
                f"instruction ratio spread {iqr_instr / med_instr:.3f} > band {args.band}")
        if f0["instructions_median"] == f1["instructions_median"]:
            verdict["ok"] = False
            verdict["why"].append("F0 and F1 executed the same number of instructions: "
                                  "the vendor path never engaged")
        if med_instr is not None and (med_ticks - 1.0) * (med_instr - 1.0) < 0:
            verdict["ok"] = False
            verdict["why"].append(f"the two rulers disagree in direction: "
                                  f"ticks x{med_ticks:.3f} vs instructions x{med_instr:.3f}")
    if control is not None:
        base = runs[control["face"]]["samples"]
        slow = control["samples"]
        c_ticks = [b["ticks"] / a["ticks"] for a, b in zip(base, slow)]
        c_instr = [b["instructions"] / a["instructions"]
                   for a, b in zip(base, slow) if a["instructions"] and b["instructions"]]
        med_c, iqr_c = median_iqr(c_ticks)
        report["control"] = {"face": control["face"], "opt": control["opt"],
                            "tick_slowdown_median": med_c, "tick_slowdown_iqr": iqr_c,
                            "instruction_slowdown_median": median_iqr(c_instr)[0] if c_instr else None,
                            "margin": args.control_margin,
                            "samples": [{k: v for k, v in s.items() if not k.startswith("_")}
                                        for s in slow]}
        print(f"[ab] control: -{control['opt'].lstrip('-')} is x{med_c:.3f} slower "
              f"(margin {args.control_margin})", flush=True)
        if med_c < args.control_margin:
            verdict["ok"] = False
            verdict["why"].append(f"the -{control['opt'].lstrip('-')} control is only x{med_c:.3f} "
                                  f"slower (< margin {args.control_margin}): the instrument is "
                                  f"not responding to a change it has to see")
    report["verdict"] = verdict
    print(f"[ab] verdict: {'ok' if verdict['ok'] else 'REFUSED'} "
          f"{'; '.join(verdict['why'])}", flush=True)

    out = pathlib.Path(args.out) if args.out else (
        ROOT / "workspace" / "qa" / "soc-accel" / "results" / f"ab_{args.case}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ab] wrote {out}", flush=True)
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
