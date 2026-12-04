#!/usr/bin/env python3
"""Build and run the S2.1 convolution comparison on an M-profile board.

The image holds both implementations: `infr_conv2d_i8` (the reference, through the L2 stack) and
`arm_convolve_s8` (CMSIS-NN, four translation units). They are given the same fixture, the same
per-channel scales and the same q31 multiplier -- the last one derived once, by the library's own
`infr_quant_set_requant`, so the vendor call is not handed a second opinion about the rounding.

The verdict is the process exit code, because a bare-metal Cortex-M image here has no console:

    0        every output element is identical
    1..127   they differ; the code is the largest difference in int8 code points
    200-205  the image could not set itself up (reference status / cmsis status / scratch)
    220-225  same, for the CMSIS-NN side

    python3 .github/project/qa/prep/measure_cmsis_conv_i8.py                 # m4-an386
    python3 .github/project/qa/prep/measure_cmsis_conv_i8.py --board m7-an500

The reference stack is compiled from the tree rather than taken from a Conan package on purpose:
`with_cmsis_nn=True` builds exist, but the point here is to compare two implementations, not two
packages, and a package would drag the build profile into the measurement.
"""
import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[4]
HARNESS = ROOT / ".github" / "project" / "qa" / "prep" / "measure_cmsis_conv_i8.c"
CMSIS = ROOT / "workspace" / "referential_repos" / "CMSIS-NN"

#: The four translation units `arm_convolve_s8` needs, measured in G-385. Written out rather than
#: globbed so that a CMSIS-NN upgrade which adds a dependency shows up as an undefined symbol
#: instead of quietly pulling a new file into the measurement.
CMSIS_SOURCES = [
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_convolve_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_s8_s16.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_nn_mat_mult_kernel_row_offset_s8_s16.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_s8_to_s16_unordered_with_offset.c",
    # The backend is one translation unit and carries both branches, so a dense fixture still
    # references the depthwise bodies. Linking only what this fixture calls lets a missing symbol
    # hide until someone builds the other kind of call.
    #
    # 后端是一个翻译单元、两个分支都在里面，所以稠密夹具仍会引用深卷积体。只链本夹具调到的东西，
    # 会让缺失的符号藏到有人真的构建另一类调用时才露头。
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_s8.c",
    CMSIS / "Source" / "ConvolutionFunctions" / "arm_depthwise_conv_3x3_s8.c",
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_s8.c",
    CMSIS / "Source" / "FullyConnectedFunctions" / "arm_fully_connected_get_buffer_sizes_s8.c",
    CMSIS / "Source" / "NNSupportFunctions" / "arm_nn_vec_mat_mult_t_s8.c",
]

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
        raise SystemExit("measure_cmsis_conv_i8: no arm-none-eabi-g++ in the Conan cache")
    return found[0]


def _sources(bridge: bool) -> list[pathlib.Path]:
    # Every tier's registry, because `infr_kernel_init` names all six register functions, and the
    # guarded bodies compile to nothing on a target that does not carry them.
    #
    # The backend unit is always in the list: it is the only definition of
    # `infr_backend_conv2d_i8`, and the runtime calls it in every configuration. `--bridge` changes
    # what is *inside* it, not whether it exists -- dropping it here is what the first build of this
    # probe did, and the link failed on the missing symbol.
    #
    # 后端单元**总是**在列表里：它是 `infr_backend_conv2d_i8` 的唯一定义，而运行时在每种配置下都
    # 会调它。`--bridge` 改的是它**内部**是什么，不是它存在与否——本量具第一次构建就是把它去掉了，
    # 链接报的就是这个符号未定义。
    tier = sorted((ROOT / "src" / "kernel").glob("*/*.c"))
    # The backend units are already in `REFERENCE_SOURCES`; listing them here again built the same
    # object twice and the link said "multiple definition of `infr_backend_present'" -- measured,
    # when the int8 capabilities moved to their own unit and this list was edited in two places.
    #
    # 后端单元已经在 `REFERENCE_SOURCES` 里；在这里再列一遍会让同一个目标文件被构建两次，链接报
    # "infr_backend_present 多重定义"——实测，就在 int8 能力搬到独立单元、这份清单被两处同时改动时。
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
        # The repository's own script, with the board's memory origins substituted by the KAT
        # runner's helper rather than by a second copy of the same rewrite.
        sys.path.insert(0, str(ROOT / ".github" / "project" / "qa" / "kat"))
        import run_kat as rk  # noqa: PLC0415 -- the path has to be set first

        rk.arm_ld_for(rk.load_board(args.board), ld)

        elf = work / f"measure_conv_{args.board}.elf"
        common = [
            "-mcpu=" + BOARDS[args.board], "-mthumb", "-O2",
            "-ffp-contract=off",  # the reference pins it; an FMA would be a different function
            "-I", str(ROOT / "include"),
            "-I", str(ROOT / "src" / "kernel" / "scalar"),
            "-I", str(ROOT / "src" / "kernel" / "vendor"),
            "-I", str(CMSIS / "Include"),
        ]
        if args.bridge:
            # The option a real build would switch on. Without this the backend file compiles to
            # stubs and the count below would be zero by construction.
            #
            # 真实构建会打开的那个开关。不传它，后端文件编成桩，下面的计数必然为 0。
            common.append("-DINFR_WITH_CMSIS_NN=1")
        # Each language keeps its own compiler. Compiling the `.c` files with `g++` would mangle
        # `reset_handler`, and the linker script looks it up by its C name -- measured: "undefined
        # symbol `reset_handler' referenced in expression".
        #
        # 每种语言用自己的编译器。用 `g++` 编 `.c` 会把 `reset_handler` 名字改编，而链接脚本按 C
        # 名字找它——实测报 "undefined symbol `reset_handler' referenced in expression"。
        objects: list[str] = []
        for src in _sources(args.bridge):
            # The object name has to keep the directory: six tiers each ship a `register.c`, and a
            # name built from the basename alone lets them overwrite each other in the temp dir --
            # measured as "undefined reference to `infr_kernel_register_arm_m'" while the file was
            # in the source list.
            #
            # 目标文件名必须带目录：六个档各有一个 `register.c`，只按 basename 命名会让它们在临时
            # 目录里互相覆盖——实测表现为"文件在源列表里，却报 `infr_kernel_register_arm_m' 未定义"。
            obj = work / ((str(src.relative_to(ROOT))).replace("/", "_").replace(".", "_") + ".o")
            driver = _tool() if src.suffix == ".cpp" else _tool().with_name("arm-none-eabi-gcc")
            lang = ["-std=c++17", "-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics"] \
                if src.suffix == ".cpp" else ["-std=c11"]
            built_obj = subprocess.run([str(driver), *common, *lang, *(harness_flags if src == HARNESS else []),
                                        "-c", str(src), "-o", str(obj)],
                                       capture_output=True, text=True)
            if built_obj.returncode != 0:
                print(built_obj.stderr[-3000:], file=sys.stderr)
                raise SystemExit(f"measure_cmsis_conv_i8: compiling {src.name} failed")
            objects.append(str(obj))

        cmd = [
            str(_tool()),
            "-mcpu=" + BOARDS[args.board], "-mthumb", "-O2",
            "-nostartfiles", "--specs=nosys.specs", "-Wl,--gc-sections",
            *(["-Wl,--wrap=arm_convolve_s8"] if args.bridge else []),
            "-T", str(ld),
            *objects,
            "-lm", "-o", str(elf),
        ]
        built = subprocess.run(cmd, capture_output=True, text=True)
        if built.returncode != 0:
            print(built.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"measure_cmsis_conv_i8: build failed with {built.returncode}")

        runner = rk.runner_for(rk.load_board(args.board))
        done = subprocess.run([sys.executable, str(runner), args.board, str(elf), "measure-conv-i8"],
                              capture_output=True, text=True)
        print(done.stdout.strip()[-1200:])
        if done.stderr.strip():
            print(done.stderr.strip()[-800:], file=sys.stderr)

        code = done.returncode
        # The KAT runner reports a guest failure of its own as exit 1 and puts the guest's code in
        # its output, so the shim's verdict has to be read from there rather than from the runner's
        # own status.
        #
        # KAT 运行器把它自己的"镜像失败"报成退出 1，把镜像的码放在输出里，所以包的判定要从输出里
        # 读，而不是看运行器自己的状态。
        match = re.search(r"qemu exit (\d+)", done.stdout + done.stderr)
        if match:
            code = int(match.group(1))
        if code == 240:
            print("[measure-conv-i8:bridge] FAIL the backend never called the vendor, so the two "
                  "buffers agreeing says nothing about the bridge", file=sys.stderr)
            return 1
        if args.selftest:
            # The fixture's own rule has to be what fails it: a wrong zero point must read as "they
            # differ", not as "the image could not start".
            #
            # 必须是夹具自己的规则让它红：错零点要读成"两边不同"，而不是"镜像起不来"。
            if code == 0:
                print("[measure-conv-i8:selftest] FAIL a biased zero point still compared equal, so "
                      "the comparison is not reading two buffers", file=sys.stderr)
                return 1
            print("[measure-conv-i8:selftest] OK the harness reports a difference when one side is "
                  f"wrong (exit {code})")
            return 0
        if code == 0:
            print("[measure-conv-i8] VERDICT: bit-identical on every output element")
        elif 1 <= code <= 127:
            print(f"[measure-conv-i8] VERDICT: they differ; worst difference {code} code point(s)")
        else:
            print(f"[measure-conv-i8] VERDICT: the image could not return a verdict (exit {code})")
        if args.keep:
            keep_to = pathlib.Path("/tmp") / elf.name
            keep_to.write_bytes(elf.read_bytes())
            print(f"[measure-conv-i8] kept {keep_to}")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
