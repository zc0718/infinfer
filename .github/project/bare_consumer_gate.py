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
    /* The C++ side is where `extern "C"` and the module guards are actually exercised. */
    return infr_kernel_init() == INFR_OK ? 0 : 1;
}
"""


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
    sources = [*sorted((ROOT / "src/kernel").glob("*/[!_]*.c")),
               ROOT / "src/kernel/dispatch.c",
               ROOT / "src/kernel/contract.c"]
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


def check() -> int:
    paths = package_paths()
    tmp = None
    if paths is None:
        tmp = tempfile.TemporaryDirectory()
        paths = build_from_source(pathlib.Path(tmp.name))
        if paths is None:
            return 1
    include, lib = paths
    archives = sorted(lib.glob("libinfinfer*")) + sorted(lib.glob("infinfer*"))
    if not archives:
        print(f"[bare] FAIL {lib} has no library to link against")
        return 1
    archive = archives[0]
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
                       "-I", str(include), str(tmp_path / source), str(archive),
                       "-lm", "-o", str(tmp_path / exe)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"[bare] FAIL {exe}: {result.stderr.strip().splitlines()[:3]}")
                return 1
            run = subprocess.run([str(tmp_path / exe)], capture_output=True, text=True)
            if run.returncode != 0:
                print(f"[bare] FAIL {exe} exited {run.returncode}")
                return 1
    print(f"[bare] OK: a plain cc/c++ consumer links and runs against {archive.name} in {lib.parent.name}")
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
