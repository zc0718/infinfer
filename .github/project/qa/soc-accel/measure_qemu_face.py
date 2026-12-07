#!/usr/bin/env python3
"""The SoC face on a qemu-user board: correctness first, exactly as ADR-S7 says.

`measure_renode_ab.py` answers "how much faster", and only on Renode. This one answers the
question that comes *before* it: on a real RV64/ARM Linux target model, does the vendor face
produce the same numbers as the in-tree reference? It builds the same chain twice -- F0
without a vendor library, F1 with one -- and both images report their worst relative
deviation from the golden (`-DKAT_REPORT_DIFF`), so "they differ" becomes a number instead
of an exit code.

qemu-user timing is never admissible (`S=0.08` on RVV, ADR-008); this script does not print
a time and has no option to.

`measure_renode_ab.py` 回答"快多少"，而且只在 Renode 上。本脚本回答**在它之前**的那个问题：
在真实的 RV64/ARM Linux 目标模型上，厂商面算出的数与仓内参考是否一致。同一条链编两遍——
F0 不带厂商库、F1 带——两张镜像都报自己相对 golden 的最大偏差（`-DKAT_REPORT_DIFF`），
于是"不一致"变成一个数而不是一个退出码。

qemu-user 的时间永不采信（RVV 那次 `S=0.08`，ADR-008）；本脚本不打印任何时间，也没有这个选项。

    python3 .github/project/qa/soc-accel/measure_qemu_face.py --case k2 --board rv64-linux
"""

import argparse
import importlib.util
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents
            if (p / "metadata.json").is_file())
KAT_DIR = ROOT / ".github" / "project" / "qa" / "kat"

#: The vendor libraries the F1 face links, by package name. Each is found in the Conan cache
#: for the board's target architecture; a missing one is an error naming what was found.
VENDOR_LIBS = ("xnnpack", "pthreadpool", "cpuinfo", "XNNPACK")

DIFF_RE = re.compile(r"KAT_REPORT_DIFF count=(\d+) worst=([0-9.eE+-]+) at=(\d+) tol=([0-9.eE+-]+)")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rk = load("kat_run_kat", KAT_DIR / "run_kat.py")


def cache_packages(arch):
    """Every Conan package directory built for `arch` on a Linux host, keyed by name prefix."""
    found = []
    for info in sorted(pathlib.Path.home().glob(".conan2/p/b/*/p/conaninfo.txt")):
        text = info.read_text(encoding="utf-8", errors="ignore")
        if f"arch={arch}" not in text or "os=Linux" not in text:
            continue
        package = info.parent
        if (package / "lib").is_dir():
            found.append(package)
    return found


#: Archives in link order: XNNPACK references the microkernels, and both reference
#: pthreadpool/cpuinfo, so a static link needs them in this order. The conan package keeps
#: `libmicrokernels-prod.a` beside `libXNNPACK.a` for exactly this reason -- linking only
#: `libXNNPACK.a` leaves every kernel undefined (measured 2026-12-07).
#: 链接顺序：XNNPACK 引用微内核，二者又引用 pthreadpool/cpuinfo，所以静态链接必须按这个次序。
#: conan 包把 `libmicrokernels-prod.a` 与 `libXNNPACK.a` 放在一起正是为此——只链前者会让每个
#: 内核都未定义（2026-12-07 实测）。
VENDOR_ARCHIVES = ("libXNNPACK.a", "libmicrokernels-prod.a", "libpthreadpool.a", "libcpuinfo.a")


def vendor_flags(arch):
    """Include dirs and archives for the vendor stack, or an error naming what was found."""
    packages = cache_packages(arch)
    resolved = []
    for archive in VENDOR_ARCHIVES:
        found = next((package for package in packages
                      if (package / "lib" / archive).is_file()), None)
        if found is None:
            listed = "\n".join(f"  {package}" for package in packages) or "  (none)"
            raise SystemExit(f"measure_qemu_face: no {arch} build of {archive} in the Conan "
                             f"cache; packages found for that arch:\n{listed}")
        resolved.append(found)
    includes = []
    seen = set()
    for package in resolved:
        if package in seen:
            continue
        seen.add(package)
        includes += ["-I", str(package / "include")]
    libs = [str(package / "lib" / archive)
            for package, archive in zip(resolved, VENDOR_ARCHIVES)]
    return includes, libs


def run_board(board_name, image, label):
    """One run, plus the report the image leaves in its working directory.

    The image writes `kat_report.txt` (see `KAT_REPORT_DIFF`); each run gets a fresh directory
    so a stale file from the previous face can never be read as this one's.
    """
    runner = rk.runner_for(rk.load_board(board_name))
    work = pathlib.Path(tempfile.mkdtemp(prefix=f"qemu-face-{label}-"))
    try:
        done = subprocess.run([sys.executable, str(runner), board_name, str(image), label],
                              capture_output=True, text=True, cwd=work)
        match = DIFF_RE.search(done.stdout + done.stderr)
        if match:
            return done.returncode, float(match.group(2)), done.stdout + done.stderr
        report = work / "kat_report.txt"
        if report.is_file():
            fields = dict(part.split("=", 1) for part in report.read_text().split())
            return done.returncode, float(fields["worst"]), done.stdout + done.stderr
        return done.returncode, None, done.stdout + done.stderr
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build(board_name, chain, gcc_rv, face, arch):
    flags = ["-DKAT_REPORT_DIFF=1"]
    extra_libs = ()
    if face == "F1":
        includes, libs = vendor_flags(arch)
        flags += ["-DINFR_WITH_XNNPACK=1", *includes]
        extra_libs = (*libs, "-lpthread")
    variant = {"id": f"qemu_{face.lower()}", "flags": flags, "opt": "-O2"}
    return rk.build_target(board_name, chain, None, gcc_rv, variant=variant,
                           extra_libs=extra_libs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="k2", help="chain id")
    ap.add_argument("--board", default="rv64-linux")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    board = rk.load_board(args.board)
    if board.get("mode") != "userspace":
        raise SystemExit(f"measure_qemu_face: {args.board} is not a userspace board")
    probe = board["toolchain"]["version_probe"]
    gcc_rv = rk.find_tool("RV_ELF_BIN", "rv-*", f"{board['toolchain']['triplet']}-gcc", probe)
    arch = "riscv64" if str(board["toolchain"]["triplet"]).startswith("riscv") else "aarch64"

    results = {}
    for face in ("F0", "F1"):
        print(f"[qemu-face] building {args.case} {face} ...", flush=True)
        image = build(args.board, args.case, gcc_rv, face, arch)
        exc = 0
        worst = None
        for run in range(args.repeat):
            exc, worst, output = run_board(args.board, image, f"{args.case}-{face}-{run}")
            print(f"[qemu-face] {face} #{run}: exit={exc} worst_rel={worst}", flush=True)
        results[face] = {"image": str(image), "exit": exc, "worst_rel": worst}

    f0, f1 = results["F0"], results["F1"]
    ok = True
    if f0["worst_rel"] is None or f0["worst_rel"] > 1e-12:
        print(f"[qemu-face] REFUSED: F0 is the reference and must reproduce the golden exactly, "
              f"but reports worst_rel={f0['worst_rel']}", file=sys.stderr)
        ok = False
    if f1["worst_rel"] is None:
        print("[qemu-face] REFUSED: F1 did not report a deviation (built without the switch?)",
              file=sys.stderr)
        ok = False
    elif f1["worst_rel"] == 0.0:
        # The same trap the Renode harness refuses: a face that produced the reference's bytes
        # exactly has not demonstrated a vendor path -- it has demonstrated that the code path
        # did not change. An in-tree fixpoint (a kernel the vendor rewrites identically) would
        # have to flip this rule deliberately, with the measurement that shows it engaged.
        #
        # 与 Renode 量具拒绝的是同一个坑：产出了参考**一模一样**字节的面，没有证明厂商路径存在，
        # 只证明了代码路径没变。真出现“厂商重写得逐位相同”的内核时，要用实验翻转这条规则，而不是
        # 让它默默通过。
        print("[qemu-face] REFUSED: F1 is bit-identical to the reference; on this chain that means "
              "the vendor path never engaged", file=sys.stderr)
        ok = False
    elif f1["exit"] != 0:
        print(f"[qemu-face] REFUSED: F1 is outside the tolerance (worst_rel={f1['worst_rel']:.3e})",
              file=sys.stderr)
        ok = False

    out = ROOT / "workspace" / "qa" / "soc-accel" / "results" / f"qemu_face_{args.case}_{args.board}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": 1, "case": args.case, "board": args.board,
                               "instrument": "qemu-user (correctness only; ADR-S7)",
                               "faces": results}, indent=2) + "\n", encoding="utf-8")
    print(f"[qemu-face] {'ok' if ok else 'REFUSED'} -> {out.relative_to(ROOT)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
