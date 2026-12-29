#!/usr/bin/env python3
"""measure_graph_fc_i8.py -- run a one-node int8 `fc` graph on a Cortex-M board and compare it with
the reference loop.

G-392's open item. The capability was measured against the reference; this measures the **graph seam**
that reaches for it. The image is self-contained: it computes the layer by the reference loop and by
`infr_graph_forward` in the same run, and compares all `rows * cols` outputs.

Two configurations:

  * plain   -- the backend is not compiled in, so the graph must fall back to the reference loop and
               agree with it exactly. This is the "the seam never breaks correctness" claim.
  * --bridge -- the backend is compiled in and `arm_fully_connected_s8` is wrapped at link time, so
               the run also proves the graph actually reached the vendor (zero calls exits 240).

Usage:
    python3 .github/project/qa/prep/measure_graph_fc_i8.py [--board m4-an386] [--bridge] [--selftest]

Exit codes (mirrors the image):
    0        identical on every output element
    1..127   differs; the value is the worst difference in int8 code points
    2xx      the image could not reach a verdict
    240      `--bridge` only: the vendor was never reached
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[4]
CMSIS = ROOT / "workspace" / "referential_repos" / "CMSIS-NN"
HARNESS = pathlib.Path(__file__).resolve().with_suffix(".c")

#: The graph runtime plus everything `infr_graph_init` and the `fc` dispatch touch. `activation.cpp`
#: and `state.cpp` are here because `infr_graph_init` calls their allocators even when the fixture
#: declares no parameter slot -- the call is what has to link, not the branch it takes.
#:
#: 图运行时，加上 `infr_graph_init` 与 `fc` 派发会碰到的一切。`activation.cpp` 与 `state.cpp` 在列
#: 表里，是因为即使夹具不声明参数槽，`infr_graph_init` 仍会引用它们的分配器——要链的是**那次调用**，
#: 不是它实际走的分支。
RUNTIME_SOURCES = [
    ROOT / "src" / "runtime" / "graph_exec.cpp",
    ROOT / "src" / "runtime" / "workspace.cpp",
    ROOT / "src" / "runtime" / "arena.cpp",
    ROOT / "src" / "runtime" / "tensor.cpp",
    ROOT / "src" / "runtime" / "activation.cpp",
    ROOT / "src" / "runtime" / "state.cpp",
    # `quant.c` is **not** listed here: the tier glob below already contains it, and naming it twice
    # produced "multiple definition of `infr_scalar_requant_i32'" -- measured, first build.
    #
    # `quant.c` 不在这里列：下面的档位 glob 已经包含它，写两遍会得到"符号重复定义"——实测，
    # 第一次构建。
    ROOT / "src" / "kernel" / "contract.c",
    ROOT / "src" / "kernel" / "dispatch.c",
    ROOT / "src" / "backend" / "cmsis_nn.c",
    ROOT / "src" / "backend" / "cmsis_nn_ops.c",
]

#: The backend unit carries three vendor families, so `--bridge` needs all of them even though this
#: fixture only reaches the fully-connected one.
#:
#: 后端单元带着三个厂商家族，所以 `--bridge` 需要全部三个，即使本夹具只碰到全连接那一个。
CMSIS_SOURCES = [
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_s8.c",
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_nn_vec_mat_mult_t_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_s8_s16.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_row_offset_s8_s16.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_3x3_s8.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_s8_to_s16_unordered_with_offset.c",
]

BOARDS = {"m4-an386": "cortex-m4", "m7-an500": "cortex-m7"}


def _tool() -> pathlib.Path:
    found = sorted(pathlib.Path.home().glob(".conan2/p/b/arm-*/p/bin/arm-none-eabi-g++"))
    if not found:
        raise SystemExit("measure_graph_fc_i8: no arm-none-eabi-g++ in the Conan cache")
    return found[0]


def _sources() -> list[pathlib.Path]:
    # Every tier's registry, because `infr_kernel_init` names all six register functions and the
    # guarded bodies compile to nothing on a target that does not carry them.
    #
    # 每个档的注册文件，因为 `infr_kernel_init` 会点名全部六个注册函数，而被守卫的主体在不带它们的
    # 目标上编译成空。
    tier = sorted((ROOT / "src" / "kernel").glob("*/*.c"))
    return [HARNESS, *RUNTIME_SOURCES, *tier, *CMSIS_SOURCES]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board", default="m4-an386", choices=sorted(BOARDS))
    ap.add_argument("--bridge", action="store_true",
                    help="compile the backend in and require the graph to reach the vendor")
    ap.add_argument("--selftest", action="store_true",
                    help="bias the graph's output zero point and require the image to see a difference")
    ap.add_argument("--keep", action="store_true", help="keep the ELF and print its path")
    args = ap.parse_args()

    # The selftest moves one constant on the **graph** side only: the reference loop keeps the honest
    # record, so a differing result proves the comparison reads two buffers.
    #
    # 自检只在**图**那一侧改一个常量：参考循环保持原记录，于是出现差异就证明比对读的是两块缓冲。
    harness_flags = [f"-DMEASURE_WRONG_ZERO_POINT={1}"] if args.selftest else []
    if args.bridge:
        harness_flags.append("-DMEASURE_BRIDGE=1")

    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        ld = work / "link.ld"
        sys.path.insert(0, str(ROOT / ".github" / "project" / "qa" / "kat"))
        import run_kat as rk  # noqa: PLC0415 -- the path has to be set first

        rk.arm_ld_for(rk.load_board(args.board), ld)

        elf = work / f"measure_graph_fc_{args.board}.elf"
        common = [
            "-mcpu=" + BOARDS[args.board], "-mthumb", "-O2",
            "-ffp-contract=off",
            "-I", str(ROOT / "include"),
            "-I", str(ROOT / "src" / "runtime"),
            "-I", str(ROOT / "src" / "kernel" / "scalar"),
            "-I", str(ROOT / "src" / "kernel" / "vendor"),
            "-I", str(CMSIS / "Include"),
        ]
        if args.bridge:
            common.append("-DINFR_WITH_CMSIS_NN=1")

        objects: list[str] = []
        for src in _sources():
            obj = work / ((str(src.relative_to(ROOT))).replace("/", "_").replace(".", "_") + ".o")
            driver = _tool() if src.suffix == ".cpp" else _tool().with_name("arm-none-eabi-gcc")
            lang = ["-std=c11"] if src.suffix == ".c" else ["-std=c++17", "-fno-exceptions", "-fno-rtti"]
            built_obj = subprocess.run([str(driver), *common, *lang, *(harness_flags if src == HARNESS else []),
                                        "-c", str(src), "-o", str(obj)],
                                       capture_output=True, text=True)
            if built_obj.returncode != 0:
                print(built_obj.stderr[-3000:], file=sys.stderr)
                raise SystemExit(f"measure_graph_fc_i8: compiling {src.name} failed")
            objects.append(str(obj))

        cmd = [
            str(_tool()),
            "-mcpu=" + BOARDS[args.board], "-mthumb", "-O2",
            "-nostartfiles", "--specs=nosys.specs", "-Wl,--gc-sections",
            *(["-Wl,--wrap=arm_fully_connected_s8"] if args.bridge else []),
            "-T", str(ld),
            *objects,
            "-lm", "-o", str(elf),
        ]
        built = subprocess.run(cmd, capture_output=True, text=True)
        if built.returncode != 0:
            print(built.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"measure_graph_fc_i8: build failed with {built.returncode}")

        runner = rk.runner_for(rk.load_board(args.board))
        done = subprocess.run([sys.executable, str(runner), args.board, str(elf), "measure-graph-fc"],
                              capture_output=True, text=True)
        print(done.stdout.strip()[-1200:])
        if done.stderr.strip():
            print(done.stderr.strip()[-800:], file=sys.stderr)

        code = done.returncode
        # The KAT runner reports a guest failure of its own as exit 1 and puts the guest's code in its
        # output; read the verdict from there.
        #
        # KAT 运行器把它自己的"镜像失败"报成退出 1、把镜像的码放在输出里；判定从输出里读。
        match = re.search(r"qemu exit (\d+)", done.stdout + done.stderr)
        if match:
            code = int(match.group(1))
        if code == 240:
            print("[measure-graph-fc:bridge] FAIL the graph never reached the vendor, so agreeing with "
                  "the reference says nothing about the seam", file=sys.stderr)
            return 1
        if args.selftest:
            if code == 0:
                print("[measure-graph-fc:selftest] FAIL a biased zero point still compared equal, so the "
                      "comparison is not reading two buffers", file=sys.stderr)
                return 1
            print(f"[measure-graph-fc:selftest] OK the harness reports a difference when one side is wrong "
                  f"(exit {code})")
            return 0
        if code == 0:
            print("[measure-graph-fc] VERDICT: the graph matches the reference loop on every output element")
        elif 1 <= code <= 127:
            print(f"[measure-graph-fc] VERDICT: they differ; worst difference {code} code point(s)")
        else:
            print(f"[measure-graph-fc] VERDICT: the image could not return a verdict (exit {code})")
        if args.keep:
            keep_to = pathlib.Path(tempfile.mkdtemp(prefix="infinfer-measure-keep-")) / elf.name
            keep_to.write_bytes(elf.read_bytes())
            print(f"[measure-graph-fc] kept {keep_to}")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
