#!/usr/bin/env python3
"""Prove the library is usable **without Conan**: plain `cc`/`c++`, plain `-I`/`-L`, no generators.

Why this exists: everything else in this repository builds through `conan create`, so a break in the
"a downstream project includes the headers and links the archive" path would go unnoticed until a
user hit it. The check is deliberately the dumbest possible consumer -- two translation units, one C
and one C++, linked against the installed archive -- because that is what a template user does.

为什么需要它：本仓库其他所有构建都走 `conan create`，所以"下游项目包含头文件、链接静态库"这条路
断了也没人会发现，直到用户撞上。本检查刻意就是最笨的那种消费者——两个翻译单元、一个 C 一个 C++、
链上安装出来的库——因为模板用户干的就是这件事。

Usage::

    python3 .github/project/bare_consumer_gate.py            # check the package in the Conan cache
    python3 .github/project/bare_consumer_gate.py --selftest # prove the check can go red
"""
import argparse
import glob
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())

CONSUMER_C = r"""
#include <infinfer/infinfer.h>

int main(void) {
    /* The smallest thing that touches the ABI: initialise the registry and ask it for a kernel.
     * A header that only compiles is not evidence; this links and runs. */
    infr_kernel_desc const *relu;
    if (infr_kernel_init() != INFR_OK) {
        return 1;
    }
    relu = infr_kernel_find_best("relu", INFR_DTYPE_F32, INFR_QUANT_NONE);
    return relu == 0 ? 2 : 0;
}
"""

CONSUMER_CPP = r"""
#include <infinfer/infinfer.h>

int main() {
    /* A C++ consumer, and a real one: it calls into the C++ runtime layer rather than only the C
     * facade, so the archive has to contain the compiled runtime and not just the kernel tier.
     * The parameters are the ones `graph_conv2d_f32.cpp` uses for the same call -- copied from a
     * passing test instead of guessed, because a zero-initialised param set is refused and would
     * have made this check green while proving nothing.
     *
     * 真正的 C++ 消费者：它调的是 C++ 运行时层而不是只碰 C 门面，所以归档里必须有编好的运行时，
     * 而不只是内核层。参数照抄 `graph_conv2d_f32.cpp` 里同一次调用的写法——零初始化的参数会被
     * 拒，那会让本检查在"什么也没证明"的情况下变绿。 */
    const uint32_t in_dims[4] = {1U, 5U, 5U, 3U};
    infr_shape in_shape{};
    infr_conv2d_params params{};
    infr_shape out_shape{};
    if (infr_shape_init(&in_shape, 4U, in_dims) != INFR_OK) {
        return 1;
    }
    params.kernel_h = 3U;
    params.kernel_w = 3U;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = 1U;
    params.pad_w = 1U;
    params.in_channels = 3U;
    params.out_channels = 4U;
    params.groups = 1U;
    if (infr_conv2d_output_shape(&params, &in_shape, &out_shape) != INFR_OK) {
        return 2;
    }
    /* (5 + 2 - 3)/1 + 1 == 5, and the channel count is the filter count. */
    if (out_shape.dims[1] != 5U || out_shape.dims[2] != 5U || out_shape.dims[3] != 4U) {
        return 3;
    }
    return infr_kernel_init() == INFR_OK ? 0 : 4;
}
"""


# The two translation units under `src/` that a Conan-free build cannot compile, and why: they
# are the template's demonstration units, and their dependency is precisely what the package
# manager was buying. Everything else in the tree -- kernels, the C++ runtime, the backend
# adapters -- needs nothing but a compiler and `-Iinclude`.
#
# A plain `cc`/`c++` build of the *whole* tree was measured on 2026-12-01: 85 of 87 translation
# units compile, and the only two that do not are the two named here.
#
# `src/` 下唯一两个在无 Conan 构建里编不过的翻译单元，理由也在这里：它们是模板的演示单元，
# 而它们依赖的正是包管理器买来的东西。树里其余的一切——内核、C++ 运行时、后端适配——只需要
# 一个编译器和 `-Iinclude`。2026-12-01 实测：**整棵树 87 个翻译单元里 85 个能编**，编不过的
# 恰好就是下面这两个。
# Empty since 2026-12-08: the two demo units this exempted (`cpptest.cpp`, `etl.cpp`) are gone, so
# the rule is now the strong one -- **every** translation unit must compile without Conan. The set
# stays as the seam a future exemption has to declare itself in, rather than deleting the mechanism.
# 2026-12-08 起为空：它豁免的两个演示单元（`cpptest.cpp`、`etl.cpp`）已删除，于是规则变成强的那条
# ——**每个**翻译单元都必须能在没有 Conan 的情况下编过。集合本身留着，作为将来豁免必须自我声明的
# 接缝，而不是把机制删掉。
DEMO_UNITS = {}


def package_paths():
    """The `include/` and `lib/` of the most recently built `infinfer` package in the cache."""
    # `conan create` leaves the packaged payload under the **build** folder (`p/b/<hash>/p`), not
    # under the export folder (`p/<hash>/` with `e`/`s`/`d` inside). Globbing the wrong one silently
    # finds nothing, and "nothing" must never read as "passed" -- hence the message below.
    #
    # `conan create` 把打好的载荷留在**构建**目录（`p/b/<hash>/p`）下，而不是导出目录
    #（`p/<hash>/` 里放 `e`/`s`/`d`）。glob 错了就什么也找不到，而"找不到"绝不能读成"通过"——
    # 所以下面那句说明是必须的。
    found = []
    for candidate in glob.glob(str(pathlib.Path.home() / ".conan2/p/b" / "infin*" / "p")):
        include = pathlib.Path(candidate) / "include"
        lib = pathlib.Path(candidate) / "lib"
        if include.is_dir() and lib.is_dir():
            found.append((include, lib))
    if not found:
        return None
    # Newest first, then skip coverage-instrumented packages: a `--coverage` build needs the consumer
    # to link `--coverage` too, and a plain `cc` consumer is exactly the thing being checked. Picking
    # one of those would make the gate report a false failure about *how the package was built*
    # rather than about whether it can be consumed.
    #
    # 先按时间从新到旧，然后跳过插桩过的包：`--coverage` 构建要求消费者也链 `--coverage`，而"裸
    # `cc` 消费者"恰恰就是本门禁要检的东西。挑中它会报出一个关于"包是怎么构建的"的假失败，而不是
    # 关于"它能不能被消费"。
    found.sort(key=lambda pair: pair[1].stat().st_mtime, reverse=True)
    for include, lib in found:
        archive = next(iter(sorted(lib.glob("libinfinfer*"))), None)
        if archive is None:
            continue
        symbols = subprocess.run(["nm", str(archive)], capture_output=True, text=True).stdout
        if "__gcov" in symbols:
            continue
        return include, lib
    print("[bare] every package in the cache is coverage-instrumented; a plain `cc` consumer cannot "
          "link those by design. Run `conan create . -s build_type=Release` first.")
    return None


def build_from_source(tmp_path):
    """No package in the cache: build the archive with plain `cc`/`c++` and no build system at all.

    This is the stronger half of the claim -- a consumer needs neither Conan *nor* CMake -- and it is
    what makes the gate meaningful on a fresh runner, where the cache is empty. Every tier directory
    is compiled because `dispatch.c` calls all six `register_*` entries unconditionally and each is a
    no-op when its ISA guard is off.

    缓存里没有包时：用裸 `cc`/`c++`、不要任何构建系统地把归档建出来。这是更强的那一半主张——
    消费者既不需要 Conan 也不需要 CMake——也正是它让这道门禁在新 runner 上（缓存为空）仍然有意义。
    每个档位目录都要编，因为 `dispatch.c` 无条件调用六个 `register_*`，而它们在 ISA 守卫关闭时是
    空操作。
    """
    include = ROOT / "include"
    lib = tmp_path / "lib"
    lib.mkdir()
    objects = []
    sources = [s for s in sorted((ROOT / "src").rglob("*"))
               if s.suffix in (".c", ".cpp") and s.name not in DEMO_UNITS]
    for source in sources:
        obj = tmp_path / f"{source.parent.name}_{source.stem}.o"
        result = subprocess.run(["cc", "-O2", "-std=c11", "-I", str(include), "-c", str(source), "-o", str(obj)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[bare] FAIL compiling {source.name}: {result.stderr.strip().splitlines()[:2]}")
            return None
        objects.append(obj)
    archive = lib / "libinfinfer_c.a"
    if subprocess.run(["ar", "rcs", str(archive), *map(str, objects)], capture_output=True).returncode != 0:
        print("[bare] FAIL could not archive the objects")
        return None
    print(f"[bare] no package in the cache; built {archive.name} from {len(objects)} object(s) with plain cc")
    return include, lib


def check_source_tree() -> int:
    """The documented no-Conan path, checked on every run: the whole library from the tree.

    `build_from_source` used to be a fallback for an empty cache. That made the documented path
    depend on whether somebody had run `conan create` on this machine -- the one configuration in
    which it is *not* being used. It now runs unconditionally, and it covers the whole tree rather
    than the kernel layer alone, because "you can build this without Conan" is a claim about the
    library, not about one of its directories.

    `build_from_source` 原先是"缓存为空"时的兜底，于是"文档里写的那条路"取决于这台机器上
    有没有人跑过 `conan create`——恰好在**不用它**的那种配置下才不检查。现在它每次无条件跑，
    并且覆盖整棵树而不是只有内核层：**"不装 Conan 也能构建"是关于这个库的主张，不是关于它某
    个子目录的主张**。
    """
    with tempfile.TemporaryDirectory() as tmp:
        paths = build_from_source(pathlib.Path(tmp))
        if paths is None:
            return 1
        include, lib = paths
        archive = next(iter(sorted(lib.glob("libinfinfer*"))), None)
        if archive is None:
            print("[bare] FAIL the from-source build produced no archive")
            return 1
        with tempfile.TemporaryDirectory() as work:
            work_path = pathlib.Path(work)
            (work_path / "main.c").write_text(CONSUMER_C)
            (work_path / "main.cpp").write_text(CONSUMER_CPP)
            # Both dialects, because the library is both: the C consumer proves the facade links,
            # the C++ consumer proves the runtime layer is in the archive. Checking only the C one
            # would leave the larger half of the tree evidenced by nothing on this path.
            #
            # 两种方言都要：C 消费者证明门面链得上，C++ 消费者证明运行时层确实在归档里。只测 C 那
            # 一半，等于让这棵树里更大的一半在"无 Conan"这条路上没有任何证据。
            for source, compiler, standard, extra in (("main.c", "cc", "c11", ["-lstdc++"]),
                                                      ("main.cpp", "c++", "c++17", [])):
                exe = work_path / ("consumer_c" if source.endswith(".c") else "consumer_cpp")
                result = subprocess.run([compiler, "-std=" + standard, "-O2", "-I", str(include),
                                         str(work_path / source), str(archive), "-lm", *extra,
                                         "-o", str(exe)],
                                        capture_output=True, text=True)
                if result.returncode != 0:
                    print(f"[bare] FAIL linking {source} against the from-source archive: "
                          f"{result.stderr.strip().splitlines()[:3]}")
                    return 1
                run = subprocess.run([str(exe)], capture_output=True, text=True)
                if run.returncode != 0:
                    print(f"[bare] FAIL the from-source {source} consumer exited {run.returncode}")
                    return 1
    return 0


def check() -> int:
    if check_source_tree() != 0:
        return 1
    print("[bare] the whole library builds from the tree with plain cc/c++ and a consumer runs")
    paths = package_paths()
    tmp = None
    if paths is None:
        tmp = tempfile.TemporaryDirectory()
        paths = build_from_source(pathlib.Path(tmp.name))
        if paths is None:
            return 1
    include, lib = paths
    archives = sorted(p for p in lib.glob("libinfinfer*.a") if p.is_file()) + \
        sorted(p for p in lib.glob("infinfer*.a") if p.is_file())
    if not archives:
        print(f"[bare] FAIL {lib} has no static library to link against")
        return 1
    # The package split the C facade and C++ runtime into two archives. A C++ consumer
    # needs both, and the C++ archive must come first so the linker can resolve its C
    # references from the archive scanned after it; one archive remains valid for a
    # single-archive layout.
    #
    # 包把 C 门面与 C++ 运行时拆成两个归档。C++ 消费者需要两者，且 C++ 归档必须排在前面，
    # 这样链接器才能从随后扫描的归档里解析它对 C 的引用；单归档布局仍然兼容。
    archives.sort(key=lambda archive: (0 if "_cpp" in archive.name else 1, archive.name))
    # `work`, not `tmp`: the outer `tmp` above owns the directory the archive was built into, and
    # rebinding it here would let that directory be collected while the archive is still needed.
    #
    # 用 `work` 而不是 `tmp`：上面的 `tmp` 拥有归档所在的那个目录，在这里重绑会让它被回收，而归档
    # 还要用。
    with tempfile.TemporaryDirectory() as work:
        tmp_path = pathlib.Path(work)
        (tmp_path / "main.c").write_text(CONSUMER_C)
        (tmp_path / "main.cpp").write_text(CONSUMER_CPP)
        for source, compiler, exe in (("main.c", "cc", "consumer_c"), ("main.cpp", "c++", "consumer_cpp")):
            command = [compiler, "-std=" + ("c11" if source.endswith(".c") else "c++17"), "-O2",
                       "-I", str(include), str(tmp_path / source), *map(str, archives),
                       "-lm", "-o", str(tmp_path / exe)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"[bare] FAIL {exe}: {result.stderr.strip().splitlines()[:3]}")
                return 1
            run = subprocess.run([str(tmp_path / exe)], capture_output=True, text=True)
            if run.returncode != 0:
                print(f"[bare] FAIL {exe} exited {run.returncode}")
                return 1
    print(f"[bare] OK: a plain cc/c++ consumer links and runs against "
          f"{', '.join(archive.name for archive in archives)} in {lib.parent.name}")
    return 0


def selftest() -> int:
    """Break the thing being checked, on purpose: a header that does not exist must be red."""
    with tempfile.TemporaryDirectory() as tmp:
        source = pathlib.Path(tmp) / "main.c"
        source.write_text('#include <infinfer/definitely_not_a_header.h>\nint main(void) { return 0; }\n')
        result = subprocess.run(["cc", "-std=c11", "-fsyntax-only", str(source)], capture_output=True, text=True)
        if result.returncode == 0:
            print("[bare] FAIL selftest: a missing header compiled, so this gate proves nothing")
            return 1
    print("[bare] selftest: a consumer including a header that does not exist is refused")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    return selftest() if args.selftest else check()


if __name__ == "__main__":
    sys.exit(main())
