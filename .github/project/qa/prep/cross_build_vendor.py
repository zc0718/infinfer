#!/usr/bin/env python3
"""cross_build_vendor.py -- the arm_m half of S2.4: cross-compile the whole library for a Cortex-M
board with a vendor option on, and require the two answers the dependency policy promises.

Why this exists, and why it is not a Conan profile
--------------------------------------------------
`PLAN-2026-12-02-SOC-ACCEL-AND-INFR.md` S2.4 asks for two build proofs on an `arm_m` profile. This
repository has no such profile: Conan 2's `settings.yml` has no `os=baremetal`, and the recipe's
bare-metal path (`conanfile.py` drops every requirement outside `baremetal_white_list` when
`settings.os == "baremetal"`) only ever runs through the KAT harness, which compiles the sources
directly. Introducing a profile would mean a settings extension plus an arm-none-eabi toolchain file
-- infrastructure, not a proof.

So the proof is taken at the level the policy actually governs: **can every translation unit in the
library be compiled for the board with the option on?** That is what the whitelist decides, and it
is decidable offline. The two answers:

  * `cmsis-nn` -- IS in `metadata.json:baremetal_white_list`. Every TU must compile.
  * `xnnpack`  -- is NOT in the whitelist. A bare-metal build cannot have its header, so compiling
                  with `INFR_WITH_XNNPACK=1` must FAIL. `--expect-fail` asserts exactly that, and a
                  green build there is the failure: it would mean the whitelist and the source
                  disagree about what a bare-metal target can reach.

Usage:
    python3 .github/project/qa/prep/cross_build_vendor.py --with cmsis-nn [--board m4-an386]
    python3 .github/project/qa/prep/cross_build_vendor.py --with xnnpack --expect-fail

Exit codes: 0 = the expectation held, 1 = it did not, 3 = `--available` and it cannot run here.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[4]
BOARDS_DIR = ROOT / ".github" / "project" / "qa" / "boards"
#: The vendor header root. `INFR_CMSIS_NN_INC` wins, because `workspace/` is gitignored and a
#: clean checkout has no referential copy -- the same resolution `vendor_gate` V4 uses, and the
#: same reason: one env var, two consumers, no second convention.
#:
#: 厂商头文件的根。`INFR_CMSIS_NN_INC` 优先，因为 `workspace/` 被 gitignore、干净 checkout 没有
#: 参考副本——与 `vendor_gate` V4 同一套解析：一个环境变量、两个消费者、没有第二套约定。
CMSIS = pathlib.Path(os.environ["INFR_CMSIS_NN_INC"]) if os.environ.get("INFR_CMSIS_NN_INC") \
    else ROOT / "workspace" / "referential_repos" / "CMSIS-NN" / "Include"

#: Board CPU flags come from the board records; these fallbacks cover the two legacy board names.
BOARDS = {"m4-an386": "cortex-m4", "m7-an500": "cortex-m7", "renode-m23-gd32l233": "cortex-m23"}

#: The option each vendor family is switched by, and the include path its sources need. `xnnpack`
#: deliberately has no include here: on a bare-metal target there is none, which is the point.
VENDORS = {
    "cmsis-nn": ("INFR_WITH_CMSIS_NN", [CMSIS]),
    "xnnpack": ("INFR_WITH_XNNPACK", []),
    "none": (None, []),
}


_TOOL_CACHE: dict[tuple[str, str], pathlib.Path] = {}


def _board_record(board: str) -> dict:
    path = BOARDS_DIR / f"{board}.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _board_cpu(board: str) -> str:
    cpu = _board_record(board).get("cpu")
    if isinstance(cpu, str) and cpu:
        return cpu
    if board in BOARDS:
        return BOARDS[board]
    raise SystemExit(f"cross_build_vendor: unknown board '{board}'")


def _arm_nm(board: str) -> pathlib.Path:
    """The house ARM nm beside the compiler, for object-symbol proofs."""
    gcc = _tool(".c", board)
    candidate = gcc.parent / "arm-none-eabi-nm"
    if not candidate.is_file():
        raise SystemExit(f"cross_build_vendor: no arm-none-eabi-nm next to {gcc}")
    return candidate


def _option_defines(vendor: str) -> list[tuple[str, str]]:
    """The defines `metadata.json` says the vendor option puts in front of library sources.

    Keeping this read from the same optional-dependency entry as the Conan build stops the
    cross-build proof from quietly compiling a different macro set than `with_cmsis_nn` sets:
    the f32 body of CMSIS-NN is live only when the interface macro is really emitted.

    同一份 optional_dependencies 定义与 Conan 构建保持一致，避免交叉构建证明静默编译到另一套宏。
    """
    if vendor == "none":
        return []
    metadata = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
    spec = (metadata.get("optional_dependencies") or {}).get(vendor)
    option = (spec or {}).get("option") or {}
    defines = option.get("defines") or {}
    if not isinstance(defines, dict) or not defines:
        raise SystemExit(f"cross_build_vendor: metadata.json option for {vendor} has no defines")
    return [(str(name), "1" if not str(value) else str(value)) for name, value in sorted(defines.items())]


def _tool(suffix: str, board: str = "m4-an386") -> pathlib.Path:
    """Resolve the house ARM compiler by the board's declared version probe.

    Picking the first cached `arm-*` directory made the evidence depend on cache
    layout, and a different arm-toolchain train would compile a different target
    than the board record names.  The probe belongs to the board, so the compiler
    has to report it.
    """
    key = (suffix, board)
    if key in _TOOL_CACHE:
        return _TOOL_CACHE[key]
    name = "arm-none-eabi-g++" if suffix == ".cpp" else "arm-none-eabi-gcc"
    record = _board_record(board)
    toolchain = record.get("toolchain") if isinstance(record.get("toolchain"), dict) else {}
    probe = toolchain.get("version_probe")
    found = sorted(pathlib.Path.home().glob(f".conan2/p/b/arm-*/p/bin/{name}"))
    if not found:
        raise SystemExit(f"cross_build_vendor: no {name} in the Conan cache")
    tried = []
    for candidate in found:
        done = subprocess.run([str(candidate), "--version"], capture_output=True, text=True,
                              check=False)
        first = (done.stdout.splitlines() or [""])[0].strip()
        tried.append(f"{candidate}: {first}")
        if not probe or probe in first:
            _TOOL_CACHE[key] = candidate
            return candidate
    raise SystemExit(
        f"cross_build_vendor: no cached {name} reports {probe!r} for board {board}\n"
        + "\n".join(f"  {line}" for line in tried))


def _sources() -> list[pathlib.Path]:
    return sorted(p for p in (ROOT / "src").rglob("*") if p.suffix in {".c", ".cpp"})


def _cache_include(pattern: str) -> pathlib.Path | None:
    """A dependency's header root from the Conan cache, or None.

    `src/etl.cpp` and the test-framework units belong to the template's own dependencies, so they
    need ETL's and Eigen's headers to compile. Resolving them from the cache keeps the proof honest:
    every unit is compiled rather than quietly dropped when a header root is missing. When a root is
    absent the unit still fails, and the failure is reported -- a skipped unit would be the same
    "declared but not measured" shape this repository keeps catching.

    `src/etl.cpp` 与几个测试框架单元属于模板自带的依赖，编译它们需要 ETL 与 Eigen 的头。从缓存解析
    这些根，是为了让证明保真：每个单元都真编，而不是在某个头根缺失时悄悄跳过。根不在时该单元仍会
    失败并报出来——被跳过的单元正是本仓反复在抓的“声明了但没量”。
    """
    found = sorted(pathlib.Path.home().glob(pattern))
    return found[0] if found else None


def _profile_flags(profile_id: str) -> tuple[list[str], dict]:
    """Resolve a metadata.json build profile into compiler flags plus the effective record.

    The profile is read from the same `profile_gate` resolution the build and KAT use, so a
    profile that fails schema/extends/reference validation cannot reach a cross compilation.
    """
    project_dir = str(ROOT / ".github" / "project")
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)
    import profile_gate  # noqa: E402  (sibling project helper, loaded lazily)

    problems, resolved = profile_gate.check_profiles(ROOT)
    if problems:
        raise SystemExit("cross_build_vendor: profile data is invalid:\n  " + "\n  ".join(problems))
    effective = resolved.get(profile_id)
    if effective is None:
        raise SystemExit(f"cross_build_vendor: unknown build profile '{profile_id}'")
    metadata = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
    raw = metadata.get("build_profiles") or {}
    chain = []
    current = profile_id
    while isinstance(current, str):
        chain.append(current)
        entry = raw.get(current) or {}
        current = entry.get("extends")
    defines = {}
    for name in reversed(chain):
        entry = raw.get(name) or {}
        for key, value in (entry.get("defines") or {}).items():
            if isinstance(value, bool):
                defines[key] = "1" if value else "0"
            elif isinstance(value, (int, float)):
                defines[key] = str(value)
            else:
                defines[key] = f'"{value}"'
    flags = [f"-D{name}={value}" for name, value in sorted(defines.items())]
    flags.append(f'-DHET_PROFILE_ID="{effective["id"]}"')
    flags.append(f'-DHET_PROFILE_HASH="{effective["effective_sha256"]}"')
    return flags, effective


def available(vendor: str = "cmsis-nn", board: str = "m4-an386", profile: str | None = None) -> str | None:
    """None when the cross build can run here, else the sentence saying why not.

    The CI hook calls this instead of repeating the discovery: a leg that cannot run has to
    say so in the log, and it has to say it from one place, or the two places drift and one of
    them starts lying. Measured precedent in this hook: a check that was called
    unconditionally went red on every fresh runner from the commit that wired it in.

    CI 钩子调它而不是重复那套探测：跑不了的腿必须在日志里说清楚，而且只能从一处说，否则两处
    会漂移、其中一处开始说假话。钩子里有实测先例：一个无条件调用的检查，从接进来的那次提交
    起在全新 runner 上每次 push 都红。
    """
    try:
        _tool(".c", board)
    except SystemExit as exc:
        return str(exc)
    if profile:
        try:
            _profile_flags(profile)
        except SystemExit as exc:
            return str(exc)
    if vendor == "cmsis-nn" and not CMSIS.is_dir():
        return (f"no CMSIS-NN headers at {CMSIS} (set INFR_CMSIS_NN_INC; workspace/ is "
                "gitignored, so a clean checkout has none)")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with", dest="vendor", default="cmsis-nn", choices=sorted(VENDORS))
    ap.add_argument("--board", default=None, choices=sorted(BOARDS),
                    help="board record to compile for (default: profile board or m4-an386)")
    ap.add_argument("--profile", default=None,
                    help="metadata.json build profile whose defines/id/hash are compiled in")
    ap.add_argument("--available", action="store_true",
                    help="exit 0 when the cross build can run here, 3 when it cannot (reason printed)")
    ap.add_argument("--expect-fail", action="store_true",
                    help="require the cross build to FAIL (the answer the whitelist promises)")
    args = ap.parse_args()

    profile_flags: list[str] = []
    effective_profile = None
    if args.profile:
        profile_flags, effective_profile = _profile_flags(args.profile)
    board = args.board
    if board is None:
        ref_board = (effective_profile or {}).get("refs", {}).get("board")
        board = ref_board if isinstance(ref_board, str) and ref_board in BOARDS else "m4-an386"
    args.board = board

    if args.available:
        reason = available(args.vendor, args.board, args.profile)
        if reason is None:
            print("[cross] available")
            return 0
        print(f"[cross] NOT available: {reason}")
        return 3

    _define, includes = VENDORS[args.vendor]
    option_defines = _option_defines(args.vendor)
    sources = _sources()
    dep_includes = [p for p in (_cache_include(".conan2/p/etl*/p/include"),
                                _cache_include(".conan2/p/eigen*/p/include/eigen3")) if p]
    common = [
        "-mcpu=" + _board_cpu(args.board), "-mthumb", "-O2",
        "-ffp-contract=off",
        *profile_flags,
        "-I", str(ROOT / "include"),
        "-I", str(ROOT / "src" / "kernel" / "scalar"),
        "-I", str(ROOT / "src" / "kernel" / "vendor"),
        *[item for inc in (*includes, *dep_includes) for item in ("-I", str(inc))],
    ]
    for name, value in option_defines:
        common.append(f"-D{name}={value}")

    compiler = _tool(".c", args.board)
    compiler_version = (subprocess.run([str(compiler), "--version"], capture_output=True, text=True,
                                       check=False).stdout.splitlines() or [""])[0].strip()
    print(f"[cross] compiler: {compiler} ({compiler_version})")
    label = f"{args.vendor} on {args.board}"
    if args.profile:
        label += f" profile {args.profile}"
    label += f" ({len(sources)} translation unit(s))"
    failures: list[tuple[pathlib.Path, str]] = []
    f32_missing = False
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        for src in sources:
            # The object name keeps the directory: six tiers each ship a `register.c`.
            #
            # 目标文件名带目录：六个档各有一个 `register.c`。
            obj = work / ((str(src.relative_to(ROOT))).replace("/", "_").replace(".", "_") + ".o")
            driver = _tool(src.suffix, args.board)
            lang = ["-std=c11"] if src.suffix == ".c" else ["-std=c++17", "-fno-exceptions", "-fno-rtti"]
            done = subprocess.run([str(driver), *common, *lang, "-c", str(src), "-o", str(obj)],
                                  capture_output=True, text=True)
            if done.returncode != 0:
                failures.append((src, (done.stderr.strip().splitlines() or [""])[0]))
        if not failures and not args.expect_fail and args.vendor == "cmsis-nn":
            marker_obj = work / (str((ROOT / "src" / "backend" / "cmsis_nn.c").relative_to(ROOT))
                                 .replace("/", "_").replace(".", "_") + ".o")
            undone = subprocess.run([str(_arm_nm(args.board)), "-u", str(marker_obj)],
                                    capture_output=True, text=True, check=False)
            if undone.returncode != 0 or "arm_fully_connected_f32" not in undone.stdout:
                f32_missing = True
    if args.expect_fail:
        if failures:
            # The count matters as much as the verdict: "one unit failed and it is the option's own"
            # is a different fact from "everything fell over", and only the first one says the
            # whitelist is the reason.
            #
            # 数量与判定同样重要："只有一个单元失败、而且正是该选项自己的那个"与"全线崩"是两回事，
            # 只有前者说明原因是白名单。
            names = ", ".join(str(src.relative_to(ROOT)) for src, _ in failures[:5])
            print(f"[cross] OK expected failure: {label} does not build "
                  f"({len(failures)} of {len(sources)} unit(s): {names}), first: {failures[0][1][:120]}")
            return 0
        print(f"[cross] FAIL the build succeeded where the whitelist promises it cannot: {label}",
              file=sys.stderr)
        return 1
    if failures:
        for src, err in failures[:10]:
            print(f"[cross] {src.relative_to(ROOT)}: {err[:200]}", file=sys.stderr)
        print(f"[cross] FAIL {len(failures)} of {len(sources)} unit(s) did not compile: {label}",
              file=sys.stderr)
        return 1
    if f32_missing:
        print("[cross] FAIL cmsis-nn f32 body compiled to a stub: object "
              "`cmsis_nn.c` has no arm_fully_connected_f32 reference", file=sys.stderr)
        return 1
    print(f"[cross] OK {label} compiles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
