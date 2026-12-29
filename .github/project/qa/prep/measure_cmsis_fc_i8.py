#!/usr/bin/env python3
"""measure_cmsis_fc_i8.py -- run the int8 fully-connected parity probe on a Cortex-M board.

S2.3's gate. The probe image (`measure_cmsis_fc_i8.c`) computes one 8x64 fully-connected layer
twice: once through `infr_scalar_fc_i8` (the body the registry hands out for `fc/int8/tensor`, called
once per output channel the way the graph layer calls it) and once through
`arm_fully_connected_s8`. The exit code is the verdict.

The reference body is linked directly rather than through the registry: `infr_kernel_init` names
every tier's register function, so going through it would drag six unrelated translation units into
a probe whose only question is arithmetic. What the registry adds over the direct call is a table
lookup, not a different computation.

Usage:
    python3 .github/project/qa/prep/measure_cmsis_fc_i8.py [--board m4-an386] [--selftest] [--keep]

Exit codes (mirrors the image):
    0        identical on every output element
    1..127   differs; the value is the worst difference in int8 code points
    2xx      the image could not reach a verdict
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

#: The int8 fully-connected needs exactly two translation units: the entry point and the
#: matrix-vector multiply it delegates to (`nm -u` on the first one names only the second, and the
#: second names nothing). The sizing function is a third -- it exists only because the caller has to
#: allocate the scratch, and it needs `arm_fully_connected_get_buffer_sizes_s8.c`.
#:
#: int8 全连接恰好要两个翻译单元：入口，和它委派的矩阵向量乘（第一个的 `nm -u` 只点出第二个，
#: 第二个不点出任何符号）。定尺寸函数是第三个——它存在只是因为调用方要自己分配缓冲。
CMSIS_SOURCES = [
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_s8.c",
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_nn_vec_mat_mult_t_s8.c",
    # The backend is one translation unit carrying three branches. `--bridge` compiles it in, so the
    # convolution and depthwise bodies have to be here even though this fixture never calls them.
    # Linking only what the fixture calls is what let a missing symbol hide until someone built the
    # other kind of call.
    #
    # 后端是一个翻译单元、带着三个分支。`--bridge` 会把它编进来，所以即使本夹具从不调卷积与深卷积体，
    # 它们也得在。只链夹具调到的东西，正是让缺失符号藏到有人构建另一类调用时才露头的做法。
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_s8_s16.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_row_offset_s8_s16.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_3x3_s8.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_s8_to_s16_unordered_with_offset.c",
]

#: `infr_scalar_fc_i8` lives here, and it needs the quantisation helper it shares with every other
#: int8 body.
REFERENCE_SOURCES = [
    ROOT / "src" / "kernel" / "scalar" / "fc.c",
    ROOT / "src" / "kernel" / "scalar" / "quant.c",
    # The capability lives here, and the same unit is the only definition of its symbols in every
    # configuration -- off it compiles to stubs, which is what lets the plain build exercise the
    # "no backend" path instead of failing to link.
    #
    # 能力就在这里，而且这个单元在每种配置下都是它那些符号的唯一定义——关掉时它编成桩，这正是 plain
    # 构建能跑"无后端"路径而不是链不上的原因。
    ROOT / "src" / "backend" / "cmsis_nn.c",
    ROOT / "src" / "backend" / "cmsis_nn_ops.c",
]

#: Board CPU flags come from the profile, like every other image in this repository.
BOARDS = {"m4-an386": "cortex-m4", "m7-an500": "cortex-m7"}


def _tool() -> pathlib.Path:
    found = sorted(pathlib.Path.home().glob(".conan2/p/b/arm-*/p/bin/arm-none-eabi-g++"))
    if not found:
        raise SystemExit("measure_cmsis_fc_i8: no arm-none-eabi-g++ in the Conan cache")
    return found[0]


def _sources() -> list[pathlib.Path]:
    # `scalar_internal.h` is found through its own directory rather than a search path, so the
    # include below is the one the translation unit itself uses.
    #
    # `scalar_internal.h` 由它自己的目录找到，而不是靠搜索路径，所以下面的 include 就是该翻译
    # 单元自己用的那个。
    return [HARNESS, *REFERENCE_SOURCES, *CMSIS_SOURCES]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board", default="m4-an386", choices=sorted(BOARDS))
    ap.add_argument("--selftest", action="store_true",
                    help="bias the CMSIS-NN output zero point and require the image to see a difference")
    ap.add_argument("--bridge", action="store_true",
                    help="compile the backend in, add the capability path, and require the shim to prove it engaged")
    ap.add_argument("--keep", action="store_true", help="keep the ELF and print its path")
    args = ap.parse_args()

    harness_flags = [f"-DMEASURE_WRONG_ZERO_POINT={1}"] if args.selftest else []
    if args.bridge:
        harness_flags.append("-DMEASURE_BRIDGE=1")

    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        ld = work / "link.ld"
        sys.path.insert(0, str(ROOT / ".github" / "project" / "qa" / "kat"))
        import run_kat as rk  # noqa: PLC0415 -- the path has to be set first

        rk.arm_ld_for(rk.load_board(args.board), ld)

        elf = work / f"measure_fc_{args.board}.elf"
        common = [
            "-mcpu=" + BOARDS[args.board], "-mthumb", "-O2",
            "-ffp-contract=off",  # the reference pins it; an FMA would be a different function
            "-I", str(ROOT / "include"),
            "-I", str(ROOT / "src" / "kernel" / "scalar"),
            "-I", str(CMSIS / "Include"),
        ]
        if args.bridge:
            # The option a real build would switch on. Without it the backend unit compiles to stubs
            # and the shim would count zero calls by construction.
            #
            # 真实构建会打开的那个开关。不传它，后端单元编成桩，下面的统计必然为 0。
            common.append("-DINFR_WITH_CMSIS_NN=1")
        objects: list[str] = []
        for src in _sources():
            # The object name keeps the directory: several tiers ship a `register.c`, and a name
            # built from the basename alone lets them overwrite each other in the temp dir.
            #
            # 目标文件名带目录：多个档各有一个 `register.c`，只按 basename 命名会让它们在临时目录里
            # 互相覆盖。
            obj = work / ((str(src.relative_to(ROOT))).replace("/", "_").replace(".", "_") + ".o")
            driver = _tool() if src.suffix == ".cpp" else _tool().with_name("arm-none-eabi-gcc")
            lang = ["-std=c11"] if src.suffix == ".c" else ["-std=c++17", "-fno-exceptions", "-fno-rtti"]
            built_obj = subprocess.run([str(driver), *common, *lang, *(harness_flags if src == HARNESS else []),
                                        "-c", str(src), "-o", str(obj)],
                                       capture_output=True, text=True)
            if built_obj.returncode != 0:
                print(built_obj.stderr[-3000:], file=sys.stderr)
                raise SystemExit(f"measure_cmsis_fc_i8: compiling {src.name} failed")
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
            raise SystemExit(f"measure_cmsis_fc_i8: build failed with {built.returncode}")

        runner = rk.runner_for(rk.load_board(args.board))
        done = subprocess.run([sys.executable, str(runner), args.board, str(elf), "measure-fc-i8"],
                              capture_output=True, text=True)
        print(done.stdout.strip()[-1200:])
        if done.stderr.strip():
            print(done.stderr.strip()[-800:], file=sys.stderr)

        code = done.returncode
        # The KAT runner reports a guest failure of its own as exit 1 and puts the guest's code in
        # its output, so the verdict has to be read from there rather than from the runner's own
        # status. Without this the first working run of this probe printed "worst difference 1"
        # whatever the image had actually said.
        #
        # KAT 运行器把它自己的"镜像失败"报成退出 1、把镜像的码放在输出里，所以判定要从输出里读，
        # 而不是看运行器自己的状态。没有这一段，本量具第一次正常运行时不论镜像说什么都打印
        # "worst difference 1"。
        match = re.search(r"qemu exit (\d+)", done.stdout + done.stderr)
        if match:
            code = int(match.group(1))
        if code == 240:
            print("[measure-fc-i8:bridge] FAIL the capability never called the vendor, so the two "
                  "buffers agreeing says nothing about the bridge", file=sys.stderr)
            return 1
        if args.selftest:
            if code == 0:
                print("[measure-fc-i8:selftest] FAIL a biased zero point still compared equal, so the "
                      "comparison is not reading two buffers", file=sys.stderr)
                return 1
            print(f"[measure-fc-i8:selftest] OK the harness reports a difference when one side is wrong "
                  f"(exit {code})")
            return 0
        if code == 0:
            print("[measure-fc-i8] VERDICT: bit-identical on every output element")
        elif 1 <= code <= 127:
            print(f"[measure-fc-i8] VERDICT: they differ; worst difference {code} code point(s)")
        else:
            print(f"[measure-fc-i8] VERDICT: the image could not return a verdict (exit {code})")
        if args.keep:
            keep_to = pathlib.Path(tempfile.mkdtemp(prefix="infinfer-measure-keep-")) / elf.name
            keep_to.write_bytes(elf.read_bytes())
            print(f"[measure-fc-i8] kept {keep_to}")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
