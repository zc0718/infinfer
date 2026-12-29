#!/usr/bin/env python3
"""measure_cmsis_dwconv_i8.py -- run the int8 depthwise-convolution parity probe on a Cortex-M board.

S2.2's gate. The image (`measure_cmsis_dwconv_i8.c`) computes the same 1x8x8x4 depthwise layer twice,
for two kernel sizes, and compares:

  * 3x3, padding 1 -- `arm_depthwise_conv_3x3_s8`, the path a 3x3 depthwise layer takes;
  * 5x5, padding 2 -- `arm_depthwise_conv_s8`, the general path.

The reference is `infr_conv2d_i8` with `groups == in_c`, which is how this runtime spells a depthwise
convolution. Both cases have to agree; the exit code carries the worst difference over both.

The wrapper (`arm_depthwise_conv_wrapper_s8`) is not linked: it references `arm_depthwise_conv_s8_opt`,
and that function's sizing TU references `arm_convolve_wrapper_s8_get_buffer_size_mve`, an MVE-only
symbol on a non-MVE build. The dispatch rule is read from the wrapper and reproduced here, and the
claim covers the two bodies it can reach.

Usage:
    python3 .github/project/qa/prep/measure_cmsis_dwconv_i8.py [--board m4-an386] [--selftest] [--keep]

Exit codes (mirrors the image):
    0        identical on every output element of both cases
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

#: The two depthwise implementations, plus -- for `--bridge` only -- what the backend's **dense**
#: branch needs. The backend is one translation unit: switching it on compiles both branches, so a
#: depthwise fixture still references `arm_convolve_s8`. Linking only the parts a fixture uses would
#: let a missing symbol hide until someone builds a dense call.
#:
#: 两个深度卷积实现，外加（仅 `--bridge`）后端**稠密**分支所需的东西。后端是一个翻译单元：打开它就
#: 两个分支都编进来，所以深卷积夹具仍会引用 `arm_convolve_s8`。只链夹具用到的那部分，会让缺失的符号
#: 藏到有人真的构建稠密调用时才露头。
CMSIS_SOURCES = [
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_3x3_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_s8_s16.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_row_offset_s8_s16.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_s8_to_s16_unordered_with_offset.c",
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_s8.c",
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_nn_vec_mat_mult_t_s8.c",
]

#: The runtime path the reference goes through, exactly as the convolution probe links it.
REFERENCE_SOURCES = [
    ROOT / "src" / "runtime" / "conv2d.cpp",
    ROOT / "src" / "runtime" / "workspace.cpp",
    ROOT / "src" / "runtime" / "arena.cpp",  # `infr_detail::bump_alloc`, which workspace.cpp calls
    ROOT / "src" / "runtime" / "tensor.cpp",
    ROOT / "src" / "kernel" / "contract.c",  # the registry
    ROOT / "src" / "kernel" / "dispatch.c",  # `infr_kernel_init` / `find_best`, which conv2d.cpp calls
    ROOT / "src" / "backend" / "cmsis_nn.c",      # the marker unit
    ROOT / "src" / "backend" / "cmsis_nn_ops.c",  # the int8 capabilities, a separate unit since S2.4
]

#: Board CPU flags come from the profile, like every other image in this repository.
BOARDS = {"m4-an386": "cortex-m4", "m7-an500": "cortex-m7"}


def _tool() -> pathlib.Path:
    found = sorted(pathlib.Path.home().glob(".conan2/p/b/arm-*/p/bin/arm-none-eabi-g++"))
    if not found:
        raise SystemExit("measure_cmsis_dwconv_i8: no arm-none-eabi-g++ in the Conan cache")
    return found[0]


def _sources() -> list[pathlib.Path]:
    # Every tier's registry, because `infr_kernel_init` names all six register functions, and the
    # guarded bodies compile to nothing on a target that does not carry them.
    #
    # 每个档的注册文件，因为 `infr_kernel_init` 会点名全部六个注册函数，而被守卫的主体在不带它们的
    # 目标上编译成空。
    tier = sorted((ROOT / "src" / "kernel").glob("*/*.c"))
    return [HARNESS, *REFERENCE_SOURCES, *tier, *CMSIS_SOURCES]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board", default="m4-an386", choices=sorted(BOARDS))
    ap.add_argument("--selftest", action="store_true",
                    help="bias the CMSIS-NN output zero point and require the image to see a difference")
    ap.add_argument("--bridge", action="store_true",
                    help="compile the backend in, so the reference side is the bridge and the shim proves it engaged")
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

        elf = work / f"measure_dwconv_{args.board}.elf"
        common = [
            "-mcpu=" + BOARDS[args.board], "-mthumb", "-O2",
            "-ffp-contract=off",  # the reference pins it; an FMA would be a different function
            "-I", str(ROOT / "include"),
            "-I", str(ROOT / "src" / "kernel" / "scalar"),
            "-I", str(ROOT / "src" / "kernel" / "vendor"),
            "-I", str(CMSIS / "Include"),
        ]
        if args.bridge:
            # The option a real build would switch on. Without it the backend unit compiles to stubs
            # and the shim below would count zero calls by construction.
            #
            # 真实构建会打开的那个开关。不传它，后端单元编成桩，下面的统计必然为 0。
            common.append("-DINFR_WITH_CMSIS_NN=1")
        objects: list[str] = []
        for src in _sources():
            # The object name keeps the directory: six tiers each ship a `register.c`, and a name
            # built from the basename alone lets them overwrite each other in the temp dir.
            #
            # 目标文件名带目录：六个档各有一个 `register.c`，只按 basename 命名会让它们在临时目录里
            # 互相覆盖。
            obj = work / ((str(src.relative_to(ROOT))).replace("/", "_").replace(".", "_") + ".o")
            driver = _tool() if src.suffix == ".cpp" else _tool().with_name("arm-none-eabi-gcc")
            lang = ["-std=c11"] if src.suffix == ".c" else ["-std=c++17", "-fno-exceptions", "-fno-rtti"]
            built_obj = subprocess.run([str(driver), *common, *lang, *(harness_flags if src == HARNESS else []),
                                        "-c", str(src), "-o", str(obj)],
                                       capture_output=True, text=True)
            if built_obj.returncode != 0:
                print(built_obj.stderr[-3000:], file=sys.stderr)
                raise SystemExit(f"measure_cmsis_dwconv_i8: compiling {src.name} failed")
            objects.append(str(obj))

        cmd = [
            str(_tool()),
            "-mcpu=" + BOARDS[args.board], "-mthumb", "-O2",
            "-nostartfiles", "--specs=nosys.specs", "-Wl,--gc-sections",
            *(["-Wl,--wrap=arm_depthwise_conv_s8", "-Wl,--wrap=arm_depthwise_conv_3x3_s8"] if args.bridge else []),
            "-T", str(ld),
            *objects,
            "-lm", "-o", str(elf),
        ]
        built = subprocess.run(cmd, capture_output=True, text=True)
        if built.returncode != 0:
            print(built.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"measure_cmsis_dwconv_i8: build failed with {built.returncode}")

        runner = rk.runner_for(rk.load_board(args.board))
        done = subprocess.run([sys.executable, str(runner), args.board, str(elf), "measure-dwconv-i8"],
                              capture_output=True, text=True)
        print(done.stdout.strip()[-1200:])
        if done.stderr.strip():
            print(done.stderr.strip()[-800:], file=sys.stderr)

        code = done.returncode
        # The KAT runner reports a guest failure of its own as exit 1 and puts the guest's code in
        # its output, so the verdict is read from there -- without this, every failing run looks like
        # "worst difference 1" (measured, in the fully-connected probe).
        #
        # KAT 运行器把它自己的"镜像失败"报成退出 1、把镜像的码放在输出里，所以判定从输出里读——
        # 没有这一段，每次失败都看起来像"最大差 1"（全连接量具上实测过）。
        match = re.search(r"qemu exit (\d+)", done.stdout + done.stderr)
        if match:
            code = int(match.group(1))
        if code == 240:
            print("[measure-dwconv-i8:bridge] FAIL the backend never called the vendor, so the two "
                  "buffers agreeing says nothing about the bridge", file=sys.stderr)
            return 1
        if args.selftest:
            if code == 0:
                print("[measure-dwconv-i8:selftest] FAIL a biased zero point still compared equal, so the "
                      "comparison is not reading two buffers", file=sys.stderr)
                return 1
            print(f"[measure-dwconv-i8:selftest] OK the harness reports a difference when one side is wrong "
                  f"(exit {code})")
            return 0
        if code == 0:
            print("[measure-dwconv-i8] VERDICT: bit-identical on every output element of both cases")
        elif 1 <= code <= 127:
            print(f"[measure-dwconv-i8] VERDICT: they differ; worst difference {code} code point(s)")
        else:
            print(f"[measure-dwconv-i8] VERDICT: the image could not return a verdict (exit {code})")
        if args.keep:
            keep_to = pathlib.Path(tempfile.mkdtemp(prefix="infinfer-measure-keep-")) / elf.name
            keep_to.write_bytes(elf.read_bytes())
            print(f"[measure-dwconv-i8] kept {keep_to}")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
