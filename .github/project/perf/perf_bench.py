#!/usr/bin/env python3
"""Compile and run `bench_tiers.c`, then record the numbers as JSON under `workspace/qa/results/`.

The build is deliberately **not** `conan create`: the point is to measure one tier against another in
one process on one machine, and a package build would add the toolchain, the test package and the
coverage flags to the story without adding a number. The command line below is the same shape the
KAT harness uses for its host leg, so "measured" and "proved correct" run under comparable flags.

刻意**不用** `conan create`：这里要的是同一进程、同一台机器上两档之间的比值，而打包构建会把
工具链、测试包与覆盖率开关都拉进这个故事里，却不贡献任何数字。下面的命令行与 KAT 宿主腿同形，所以
"量过的"和"证过的"跑在可比的编译选项下。

Usage::

    python3 .github/project/perf/perf_bench.py            # measure and write the result
    python3 .github/project/perf/perf_bench.py --dry-run  # compile and print, do not write

The result file is `workspace/qa/results/perf-<host>-<compiler>.json`, which is where the plan says
raw evidence belongs (`workspace/` is gitignored on purpose: generation is not verification).
"""
import argparse
import json
import pathlib
import platform
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
OUT_DIR = ROOT / "workspace" / "qa" / "results"
BUILD_DIR = ROOT / "workspace" / "qa" / "build"

# Every tier directory, not just the ones this host can execute: `dispatch.c` calls all six
# `register_*` unconditionally and each tier's `register.c` is a no-op when its ISA guard is off, so
# the full set is what the real build compiles and what keeps this harness honest about which rows
# exist.
#
# 每个档位目录都要，而不只是本机能执行的那几个：`dispatch.c` 无条件调用六个 `register_*`，而每个
# 档位的 `register.c` 在 ISA 守卫关闭时是空操作，所以"全部"才是真实构建编的那一份，也才让本工具
# 对"哪些行存在"保持诚实。
SOURCES_C = [
    *sorted((ROOT / "src/kernel").glob("*/[!_]*.c")),
    ROOT / "src/kernel/dispatch.c",
    ROOT / "src/kernel/contract.c",
]
CC_FLAGS = ["-O2", "-std=c11", "-ffp-contract=off"]


def run(argv, **kwargs):
    print(f"[perf] $ {' '.join(str(a) for a in argv)}", flush=True)
    subprocess.run([str(a) for a in argv], check=True, **kwargs)


def compiler_version(cc):
    out = subprocess.run([cc, "--version"], capture_output=True, text=True, check=True)
    return out.stdout.splitlines()[0].strip()


def cpu_model():
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="measure, print, do not write the result file")
    parser.add_argument("--cc", default="cc")
    args = parser.parse_args()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    binary = BUILD_DIR / "bench_tiers"
    objects = []
    for source in SOURCES_C:
        obj = BUILD_DIR / f"perf_{source.stem}_{abs(hash(str(source))) % 10000}.o"
        run([args.cc, *CC_FLAGS, "-I", ROOT / "include", "-c", source, "-o", obj])
        objects.append(obj)
    driver_obj = BUILD_DIR / "perf_bench_tiers.o"
    run([args.cc, *CC_FLAGS, "-I", ROOT / "include", "-c", HERE / "bench_tiers.c", "-o", driver_obj])
    objects.append(driver_obj)
    run([args.cc, "-O2", *objects, "-lm", "-o", binary])

    out = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    measured = json.loads(out.stdout)

    # Ratios are computed here rather than in the page generator, so the JSON is the evidence and the
    # page is only a rendering of it. A tier with no scalar row to divide by gets no ratio instead of
    # a ratio against something else.
    #
    # 比值在这里算，而不是在页面生成器里算：JSON 是证据，页面只是它的渲染。没有 scalar 行可除的
    # 档位就没有比值，而不是拿别的东西当分母。
    by_kernel = {}
    for row in measured["cases"]:
        by_kernel.setdefault(row["kernel"], {})[row["tier"]] = row
    for kernel, tiers in by_kernel.items():
        base = tiers.get("scalar")
        if base is None:
            continue
        for tier, row in tiers.items():
            row["speedup_vs_scalar"] = round(base["ns"] / row["ns"], 3) if row["ns"] else None

    result = {
        "host": {
            "cpu": cpu_model(),
            "os": platform.platform(),
            "compiler": compiler_version(args.cc),
            "flags": CC_FLAGS,
            "measured": pathlib.Path("/proc/uptime").exists(),
        },
        "cases": measured["cases"],
    }
    if args.dry_run:
        print(json.dumps(result, indent=2))
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = f"perf-{platform.machine()}-{pathlib.Path(shutil.which(args.cc) or args.cc).name}.json"
    target = OUT_DIR / slug
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[perf] wrote {target.relative_to(ROOT)} ({len(result['cases'])} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
