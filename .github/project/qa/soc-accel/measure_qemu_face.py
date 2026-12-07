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

`--dtype i8` switches both the report mode and the verdict, because the two dtypes answer
different questions. A float face is judged by how far it deviates, and a deviation of
zero is refused as evidence that the vendor path never ran. An int8 face is judged byte for
byte, and there "identical" is the *expected* answer -- the vendor's requantisation was
measured to agree exactly -- so engagement is proved by a separate probe
(`probe_i8_seam.c`), linked into both faces, which must answer "stub" in F0 and "vendor
body" in F1.

`--dtype i8` 换掉报数模式与判定，因为两种 dtype 回答的是不同问题。float 面按偏了多少判，
而“偏差 0”会被拒绝，当作“厂商路径没跑”的证据。int8 面逐字节判，而那里“相同”正是**预期**
答案——厂商的再量化实测与参考完全一致——所以“是否在场”由另一个探针（`probe_i8_seam.c`）
证明：它同时链进两个面，必须在 F0 答“桩”、在 F1 答“厂商体”。

`measure_renode_ab.py` 回答"快多少"，而且只在 Renode 上。本脚本回答**在它之前**的那个问题：
在真实的 RV64/ARM Linux 目标模型上，厂商面算出的数与仓内参考是否一致。同一条链编两遍——
F0 不带厂商库、F1 带——两张镜像都报自己相对 golden 的最大偏差（`-DKAT_REPORT_DIFF`），
于是"不一致"变成一个数而不是一个退出码。

qemu-user 的时间永不采信（RVV 那次 `S=0.08`，ADR-008）；本脚本不打印任何时间，也没有这个选项。

    python3 .github/project/qa/soc-accel/measure_qemu_face.py --case k2 --board rv64-linux
    python3 .github/project/qa/soc-accel/measure_qemu_face.py --case k2i8 --board rv64-linux --dtype i8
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

DIFF_RE = re.compile(r"KAT_REPORT_DIFF count=(?P<count>\d+) worst=(?P<worst>[0-9.eE+-]+) "
                     r"at=(?P<at>\d+) tol=(?P<tol>[0-9.eE+-]+)")
BYTES_RE = re.compile(r"KAT_REPORT_BYTES count=(?P<count>\d+) mismatch=(?P<mismatch>\d+) "
                      r"worst=(?P<worst>-?\d+) at=(?P<at>\d+) tol=(?P<tol>-?\d+)")
PROBE_RE = re.compile(r"probe-i8\] cmsis_marker=(?P<marker>-?\d+) seam=(?P<seam>\d+) "
                      r"status=(?P<status>-?\d+) mismatch=(?P<mismatch>\d+) worst=(?P<worst>-?\d+)")

#: The seam probe, compiled twice: into an F0 image (the seam is a stub) and into an F1 image (the
#: vendor body). It is what makes "the vendor path engaged" an observation instead of a hope, and
#: it has to be a different observation from the fp32 one: on int8 the two faces are expected to
#: agree bit for bit, so "F1 differs from F0" is not available as the signal.
#: 接缝探针，编两次：一次进 F0 镜像（接缝是桩），一次进 F1 镜像（厂商体）。它把"厂商路径真的走了"
#: 从愿望变成观察，而且这个观察必须与 fp32 那条不同：int8 上两个面本来就该逐位一致，所以"F1 与 F0
#: 不同"不能当信号用。
PROBE_SOURCE = ROOT / ".github" / "project" / "qa" / "soc-accel" / "probe_i8_seam.c"


def report_fields(text, pattern, work, report_name):
    """The parsed line, from stdout when the runner forwarded it and from the file otherwise."""
    match = pattern.search(text)
    if match:
        return match.groupdict()
    report = work / report_name
    if report.is_file():
        return dict(part.split("=", 1) for part in report.read_text(encoding="utf-8").split())
    return None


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


def run_board(board_name, image, label, pattern, report_name):
    """One run, plus the report the image leaves in its working directory.

    The image writes that file because the runner forwards a guest's stdout only on failure (see
    `KAT_REPORT_DIFF`); each run gets a fresh directory so a stale file from the previous face can
    never be read as this one's.
    """
    runner = rk.runner_for(rk.load_board(board_name))
    work = pathlib.Path(tempfile.mkdtemp(prefix=f"qemu-face-{label}-"))
    try:
        done = subprocess.run([sys.executable, str(runner), board_name, str(image), label],
                              capture_output=True, text=True, cwd=work)
        text = done.stdout + done.stderr
        return done.returncode, report_fields(text, pattern, work, report_name), text
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build(board_name, chain, gcc_rv, face, arch, dtype):
    flags = ["-DKAT_REPORT_BYTES=1"] if dtype == "i8" else ["-DKAT_REPORT_DIFF=1"]
    extra_libs = ()
    if face == "F1":
        includes, libs = vendor_flags(arch)
        flags += ["-DINFR_WITH_XNNPACK=1", *includes]
        extra_libs = (*libs, "-lpthread")
    variant = {"id": f"qemu_{face.lower()}", "flags": flags, "opt": "-O2"}
    return rk.build_target(board_name, chain, None, gcc_rv, variant=variant,
                           extra_libs=extra_libs)


def build_probe(board_name, gcc_rv, face, arch):
    """The seam probe, linked from the same objects a chain image uses minus its driver.

    Reusing `objects_for` instead of listing sources here is deliberate: the source list is the
    thing that has been got wrong three times (G-94, the vendor tier, G-436), so a second copy of
    it would be a fourth chance to get it wrong.
    """
    flags = []
    extra_libs = ()
    if face == "F1":
        includes, libs = vendor_flags(arch)
        flags += ["-DINFR_WITH_XNNPACK=1", *includes]
        extra_libs = (*libs, "-lpthread")
    out_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"qemu-probe-{face.lower()}-"))
    cxx = rk.cxx_for(gcc_rv)
    # The chain's generated headers, for the same reason `build_target` emits them: `objects_for`
    # compiles the chain sources, which include those headers.
    # 这条链的生成头文件，理由与 `build_target` 发射它们相同：`objects_for` 会编链的源，
    # 而那些源包含它们。
    rk.emit_fixture_headers("k2i8")
    objects = [obj for obj in rk.objects_for("k2i8", gcc_rv, cxx, out_dir, flags)
               if "kat_driver" not in obj.name]
    probe_obj = out_dir / "probe_i8_seam.o"
    rk.run([gcc_rv, "-O2", "-std=c11", *flags, *rk.INCLUDES, "-c", str(PROBE_SOURCE),
            "-o", str(probe_obj)])
    elf = out_dir / "probe_i8_seam.elf"
    rk.run([cxx, "-static", "-O2", *flags, *rk.TRIM_LINK, str(probe_obj), *map(str, objects),
            *extra_libs, "-lm", "-o", str(elf)])
    return elf


def verdict_f32(f0, f1):
    """`k2`'s rule: the vendor arithmetic always differs in the last bits, so a face that matches
    the reference exactly has not engaged."""
    if f0["worst_rel"] is None or f0["worst_rel"] > 1e-12:
        print(f"[qemu-face] REFUSED: F0 is the reference and must reproduce the golden exactly, "
              f"but reports worst_rel={f0['worst_rel']}", file=sys.stderr)
        return False
    if f1["worst_rel"] is None:
        print("[qemu-face] REFUSED: F1 did not report a deviation (built without the switch?)",
              file=sys.stderr)
        return False
    if f1["worst_rel"] == 0.0:
        # The same trap the Renode harness refuses: a face that produced the reference's bytes
        # exactly has not demonstrated a vendor path -- it has demonstrated that the code path
        # did not change.
        #
        # 与 Renode 量具拒绝的是同一个坑：产出了参考**一模一样**字节的面，没有证明厂商路径存在，
        # 只证明了代码路径没变。
        print("[qemu-face] REFUSED: F1 is bit-identical to the reference; on this chain that means "
              "the vendor path never engaged", file=sys.stderr)
        return False
    if f1["exit"] != 0:
        print(f"[qemu-face] REFUSED: F1 is outside the tolerance (worst_rel={f1['worst_rel']:.3e})",
              file=sys.stderr)
        return False
    return True


def verdict_i8(f0, f1, probe0, probe1):
    """`k2i8`'s rule: **bit-identical is the expected answer**, so engagement comes from the seam
    probe instead.

    Measured before this rule was written: with the XNNPACK int8 body wired (G-439), the worst
    byte difference against an independent reference is 0 on four shapes -- dense 3x3 and 1x1,
    depthwise 3x3 and 5x5 -- so requiring a difference here would reject the correct result. What
    must differ is the probe: `seam=0` in F0 (the stub), `seam>0` and `status=0` in F1 (the vendor
    body).
    """
    ok = True
    if f0["mismatch"] is None or f0["mismatch"] != 0:
        print(f"[qemu-face] REFUSED: F0 must reproduce the golden byte for byte, but reports "
              f"mismatch={f0['mismatch']}", file=sys.stderr)
        ok = False
    if f1["mismatch"] is None:
        print("[qemu-face] REFUSED: F1 did not report a byte comparison", file=sys.stderr)
        ok = False
    elif f1["exit"] != 0:
        print(f"[qemu-face] REFUSED: F1 is outside the {f1['tol']} LSB window "
              f"(mismatch={f1['mismatch']}/{f1['count']} worst={f1['worst_delta']})",
              file=sys.stderr)
        ok = False
    elif f1["mismatch"]:
        # Recorded rather than gated a second time: the LSB window is the criterion, and the
        # fraction is the number a reader needs to judge whether the difference stayed rounding.
        # 只记录、不另设第二道闸：LSB 窗口就是判据，而这个比例是读者判断“差异是否仍属舍入”
        # 所需要的数。
        print(f"[qemu-face] F1 differs from the golden on {f1['mismatch']}/{f1['count']} bytes, "
              f"worst {f1['worst_delta']} LSB", flush=True)
    if probe0 is None or int(probe0["seam"]) != 0:
        print(f"[qemu-face] REFUSED: the F0 seam probe must see the stub (seam=0), saw {probe0}",
              file=sys.stderr)
        ok = False
    if probe1 is None or int(probe1["seam"]) <= 0 or int(probe1["status"]) != 0:
        print(f"[qemu-face] REFUSED: the F1 seam probe must see the vendor body (seam>0, "
              f"status=0), saw {probe1}", file=sys.stderr)
        ok = False
    elif int(probe1["mismatch"]) != 0 or int(probe1["worst"]) != 0:
        print(f"[qemu-face] REFUSED: the vendor body disagrees with the independent reference "
              f"(mismatch={probe1['mismatch']} worst={probe1['worst']})", file=sys.stderr)
        ok = False
    # The same two questions for the int8 fully-connected seam, which is what the graph layer calls
    # for `fc` nodes (G-440). A probe that only asked about the convolution would let a build where
    # the `fc` half is still a stub pass as "vendor face".
    # int8 全连接接缝问同样两个问题——它才是图层为 `fc` 节点调的那个（G-440）。只问卷积的探针会让
    # “`fc` 半边还是桩”的构建冒充“厂商面”。
    if "fc_seam" in (probe0 or {}):
        if int(probe0["fc_seam"]) != 0:
            print(f"[qemu-face] REFUSED: the F0 probe must see the fc stub (fc_seam=0), saw "
                  f"{probe0}", file=sys.stderr)
            ok = False
    if "fc_seam" in (probe1 or {}):
        if int(probe1["fc_seam"]) <= 0 or int(probe1["fc_status"]) != 0:
            print(f"[qemu-face] REFUSED: the F1 probe must see the fc vendor body (fc_seam>0, "
                  f"fc_status=0), saw {probe1}", file=sys.stderr)
            ok = False
        elif int(probe1["fc_mismatch"]) != 0 or int(probe1["fc_worst"]) != 0:
            print(f"[qemu-face] REFUSED: the fc vendor body disagrees with the independent "
                  f"reference (fc_mismatch={probe1['fc_mismatch']} "
                  f"fc_worst={probe1['fc_worst']})", file=sys.stderr)
            ok = False
    else:
        print("[qemu-face] WARNING: the probe did not answer for the fc seam (stale image?)",
              file=sys.stderr)
    return ok

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="k2", help="chain id")
    ap.add_argument("--board", default="rv64-linux")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--dtype", choices=("f32", "i8"), default="f32",
                    help="the chain's output dtype; it chooses the report mode")
    args = ap.parse_args()

    board = rk.load_board(args.board)
    if board.get("mode") != "userspace":
        raise SystemExit(f"measure_qemu_face: {args.board} is not a userspace board")
    probe = board["toolchain"]["version_probe"]
    gcc_rv = rk.find_tool("RV_ELF_BIN", "rv-*", f"{board['toolchain']['triplet']}-gcc", probe)
    arch = "riscv64" if str(board["toolchain"]["triplet"]).startswith("riscv") else "aarch64"
    pattern = BYTES_RE if args.dtype == "i8" else DIFF_RE

    results = {}
    for face in ("F0", "F1"):
        print(f"[qemu-face] building {args.case} {face} ...", flush=True)
        image = build(args.board, args.case, gcc_rv, face, arch, args.dtype)
        exc = 0
        fields = None
        for run in range(args.repeat):
            exc, fields, output = run_board(args.board, image, f"{args.case}-{face}-{run}",
                                            pattern, "kat_report.txt")
            print(f"[qemu-face] {face} #{run}: exit={exc} measured={fields}", flush=True)
        if fields is None:
            measured = {}
        elif args.dtype == "i8":
            measured = {"count": int(fields["count"]), "mismatch": int(fields["mismatch"]),
                        "worst_delta": int(fields["worst"]), "tol": int(fields["tol"])}
        else:
            measured = {"count": int(fields["count"]), "worst_rel": float(fields["worst"]),
                        "tol": float(fields["tol"]), "at": int(fields["at"])}
        results[face] = {"image": str(image), "exit": exc, **measured}

    ok = True
    probes = {}
    if args.dtype == "i8":
        for face in ("F0", "F1"):
            print(f"[qemu-face] probing the int8 seam in {face} ...", flush=True)
            elf = build_probe(args.board, gcc_rv, face, arch)
            pexc, pfields, _ = run_board(args.board, elf, f"probe-{face}", PROBE_RE, "probe.txt")
            print(f"[qemu-face] {face} seam: exit={pexc} {pfields}", flush=True)
            probes[face] = pfields
        ok = verdict_i8(results["F0"], results["F1"], probes["F0"], probes["F1"])
    else:
        ok = verdict_f32(results["F0"], results["F1"])

    out = ROOT / "workspace" / "qa" / "soc-accel" / "results" / \
        f"qemu_face_{args.case}_{args.board}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": 1, "case": args.case, "board": args.board,
                               "dtype": args.dtype,
                               "instrument": "qemu-user (correctness only; ADR-S7)",
                               "faces": results, "seam_probe": probes},
                              indent=2) + "\n", encoding="utf-8")
    print(f"[qemu-face] {'ok' if ok else 'REFUSED'} -> {out.relative_to(ROOT)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
