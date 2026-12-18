#!/usr/bin/env python3
"""V1/V2: a vendor backend is present when switched on and absent when switched off.

Why this gate exists
--------------------
A vendor backend is optional by construction: the library has to build without it, and the
*only* way to know the option really removed it -- rather than merely disabling a call site --
is to look at the object file's symbol table. A build that "supports" an option but still
carries the vendor's code is the failure this checks for, and it is invisible to every other
gate in the tree because the build is green either way.

What it checks
--------------
V1  with the option off, the object defines none of the backend's symbols
V2  with the option on, the object defines them

V1 is the rule that matters; V2 exists so that V1 cannot pass by the source being empty.

The stub header
---------------
V2 needs `arm_nnfunctions.h`, which only exists once the vendor's recipe does. The gate writes
its own stub into a temporary directory and compiles against that. The stub never enters the
repository, and the gate says so in its own output: what is proven here is the *guard*, not the
vendor library. Claiming otherwise would be the fabrication this project's rules forbid.

`--selftest` gives each rule its own fixture, and asserts on that rule's own wording, because an
assertion satisfied by a neighbouring fixture proves nothing (gaps G-115).

More than one vendor
--------------------
This gate used to be CMSIS-NN's: `src/backend/cmsis_nn.c`, the `infr_cmsis_nn` prefix and
`arm_nnfunctions.h` were literals in this file. A second vendor library would then have been
checked by rules written for the first, and the failure mode is quiet -- the gate keeps passing
while looking at a file that is not there. So the backend is now **data**: `deps.json` says which
package and which source file, `metadata.json` says which option and which define, and this file
joins them. A backend named in only one of the two is a declaration the build cannot honour, which
is V0's red.

`PENDING_BACKENDS` exists because "this backend lands later" and "nobody looked at this backend"
look identical from the outside, and only one of them may pass. A pending entry names where it
lands; an option that is neither covered nor pending is V0's red.

不止一个厂商
------------
这个门禁原先只属于 CMSIS-NN：`src/backend/cmsis_nn.c`、`infr_cmsis_nn` 前缀和 `arm_nnfunctions.h`
都是本文件里的字面量。加第二个厂商库时，它就会被**为第一个写的规则**检查，而失败方式是安静的
——门禁继续绿着，看的是一个并不存在的文件。所以后端现在是**数据**：`deps.json` 说包与源文件，
`metadata.json` 说选项与宏，本文件做连接。只在其中一边出现的后端是构建无法兑现的声明，这就是 V0。

`PENDING_BACKENDS` 存在的原因是：「这个后端起得晚」与「没人看过这个后端」从外面看完全一样，
而只有前者可以过。挂起项要写明落到哪里；既没被覆盖、也没挂起的选项是 V0 的红。
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEPS = ROOT / ".github" / "project" / "deps.json"
METADATA = ROOT / "metadata.json"
MATRIX = ROOT / "src" / "kernel" / "matrix.yml"

#: Optional dependencies whose backend is not in the tree yet. The value says where it lands, so a
#: reviewer can check the claim instead of trusting that somebody knew.
PENDING_BACKENDS = {
    # Empty since S1.4 (2026-12-03): `src/backend/xnnpack.c` is in the tree, so XNNPACK is covered
    # by V1/V2 the way CMSIS-NN is, instead of hanging on a promise. The per-op bridge still lands
    # at S3.3 -- but that is a matrix claim (`todo` cells), not a missing translation unit, and the
    # two must not be able to hide behind the same entry.
    #
    # 自 S1.4（2026-12-03）起为空：`src/backend/xnnpack.c` 已经在树里，所以 XNNPACK 像 CMSIS-NN
    # 一样由 V1/V2 覆盖，而不是挂在一句承诺上。逐算子桥仍落在 S3.3——但那是矩阵的主张（`todo`
    # 格），不是缺一个翻译单元，两者不能靠同一条挂起项互相掩护。
}

STUB_HEADER = """/* Written by vendor_gate.py -- not part of the repository. It exists so the
 * switched-on branch can be compiled without the vendor package, which proves the guard in
 * the backend source and nothing about the vendor library itself. */
#ifndef {guard}
#define {guard}
#endif
"""


def label(path):
    """`src/backend/cmsis_nn.c` for a path inside the tree, else the bare name (fixtures)."""
    path = pathlib.Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name


def load_backends(deps_path=None, metadata_path=None):
    """The optional dependencies that have a backend, **joined** across the two files.

    Returns `(backends, problems)`. Each backend carries `name`, `option`, `define`, `source`,
    `prefix`, `expected_on`, `stub_header` and `baremetal_ok` -- everything a rule needs, so that
    no rule has to know which vendor it is looking at.

    The paths are parameters so `--selftest` can point the same join at fixtures; a rule that can
    only be exercised on the real tree is a rule nobody can show failing.

    返回 `(backends, problems)`，各项字段够规则用而不必知道自己在看哪个厂商。路径做成参数，
    是为了让 `--selftest` 能把同一套连接指向 fixture。
    """
    deps_path = pathlib.Path(deps_path or DEPS)
    metadata_path = pathlib.Path(metadata_path or METADATA)
    deps = json.loads(deps_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    entries = deps.get("entries") or []
    optional = metadata.get("optional_dependencies") or {}
    whitelist = metadata.get("baremetal_white_list") or []
    problems = []

    backends = []
    covered = set()
    for entry in entries:
        spec = entry.get("vendor_gate")
        if spec is None:
            continue
        name = entry.get("conan", "?")
        covered.add(name)
        declaration = optional.get(name)
        if declaration is None:
            problems.append(
                f"V0 {name}: deps.json declares a backend but metadata.json has no "
                "optional_dependencies entry for it -- the define this gate compiles with would "
                "be one the build never sets")
            continue
        option = declaration.get("option") or {}
        defines = option.get("defines") or {}
        # One marker selects the translation unit; a vendor package may also export interface
        # macros (CMSIS-NN's `ARM_NN_ENABLE_F32`) that the same option must put in front of the
        # library's sources. The marker is the `INFR_WITH_*` macro so V2's stub compile can keep
        # isolating the guard; V4 compiles the real branch with every emitted define.
        #
        # 一个标记负责切换翻译单元；厂商包还可能有必须随同一选项传给库源码的接口宏（CMSIS-NN 的
        # `ARM_NN_ENABLE_F32`）。标记约定为 `INFR_WITH_*`，让 V2 的桩编译仍只验证守卫；V4 则用
        # 选项的全部宏编译真实分支。
        markers = [name for name in defines if str(name).startswith("INFR_WITH_")]
        if len(markers) != 1:
            problems.append(
                f"V0 {name}: its option carries {len(defines)} define(s) and {len(markers)} "
                "INFR_WITH_* marker(s); the gate needs exactly one marker to switch a "
                "translation unit")
            continue
        if entry.get("option") not in (None, option.get("name")):
            problems.append(
                f"V0 {name}: deps.json calls the option {entry.get('option')!r} and "
                f"metadata.json calls it {option.get('name')!r} -- one switch, two names")
            continue
        backends.append({
            "name": name,
            "option": option.get("name"),
            "define": markers[0],
            "defines": tuple(sorted(str(key) for key in defines)),
            "source": ROOT / spec["source"],
            # Every translation unit the option switches on. The int8 capabilities live in
            # their own unit, and a gate that only knew the marker would stop seeing them.
            #
            # 选项打开后会编进来的每一个翻译单元。int8 能力住在自己的单元里，只看标记的门禁
            # 会看不到它们。
            "sources": [ROOT / s for s in spec.get("sources", [spec["source"]])],
            "prefix": spec["prefix"],
            "expected_on": spec["expected_on"],
            "stub_header": spec["stub_header"],
            "baremetal_ok": bool(entry.get("baremetal_ok")),
        })

    for name in optional:
        if name in covered or name in PENDING_BACKENDS:
            continue
        problems.append(
            f"V0 {name}: metadata.json declares an option but deps.json gives it no vendor_gate "
            "block, and PENDING_BACKENDS does not say where its backend lands -- this gate would "
            "never look at it")
    for name in PENDING_BACKENDS:
        if name in covered:
            problems.append(
                f"V0 {name}: PENDING_BACKENDS still says the backend is missing, but deps.json "
                "declares one now -- the note is stale and has to go")

    # V3's fact half: the bare-metal whitelist is what a bare-metal build trusts, so it may not
    # name something we know cannot go there, nor something nothing describes.
    #
    # V3 的事实那一半：裸机白名单是裸机构建**信任**的东西，所以既不能写上我们已知上不去的，
    # 也不能写上没人描述过的。
    known = {entry.get("conan") for entry in entries}
    known |= {entry.get("metadata_key") for entry in entries}
    for name in whitelist:
        if name not in known:
            problems.append(
                f"V3 baremetal_white_list names {name}, which deps.json does not describe -- a "
                "whitelist entry nobody can look up is a promise with no evidence behind it")
    for backend in backends:
        if not backend["baremetal_ok"] and backend["name"] in whitelist:
            problems.append(
                f"V3 baremetal_white_list names {backend['name']} while deps.json marks it "
                "baremetal_ok: false")

    return backends, problems


def _run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kwargs)


def compile_object(source, workdir, defines=(), include_dirs=(), compiler="cc"):
    """Compile one translation unit to an object and return its path, or an error string."""
    obj = pathlib.Path(workdir) / (pathlib.Path(source).stem + ".o")
    cmd = [compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", str(source), "-o", str(obj)]
    for d in defines:
        cmd.append(f"-D{d}")
    for inc in include_dirs:
        cmd.append(f"-I{inc}")
    proc = _run(cmd)
    if proc.returncode != 0:
        return None, f"could not compile {pathlib.Path(source).name}: {proc.stderr.strip()[:400]}"
    return obj, None


def symbols(obj):
    """Defined symbols of an object, via nm."""
    nm = shutil.which("nm")
    if nm is None:
        return None, "nm is not installed, so the symbol table cannot be read"
    proc = _run([nm, "--defined-only", str(obj)])
    if proc.returncode != 0:
        return None, f"nm failed: {proc.stderr.strip()[:200]}"
    found = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            found.append(parts[2])
    return found, None


def check_off(backend, workdir):
    """V1: with no define, the object must carry none of the backend's symbols."""
    # Compiled the way the build compiles it: the backend may include public headers, and a gate
    # that only passes because a file happens to avoid them would stop mirroring the build.
    #
    # 按构建的方式编译：后端可以 include 公共头，而一个"因为文件恰好没用到公共头才通过"的门禁
    # 已经不再镜像构建了。
    # Every declared source is compiled, not just the marker unit: the int8 capabilities live in
    # their own unit, and a gate that only looked at the marker would stop noticing if switching the
    # option off stopped removing them.
    #
    # 每个声明的源文件都要编，不只标记单元：int8 能力住在自己的单元里，只看标记的门禁会看不到
    # "关掉选项之后它们没收走"。
    for source in backend.get("sources", [backend["source"]]):
        obj, error = compile_object(source, workdir, include_dirs=(ROOT / "include",))
        if error:
            return [error]
        found, error = symbols(obj)
        if error:
            return [error]
        leftover = [s for s in found if s.startswith(backend["prefix"])]
        if leftover:
            return [
                f"V1 {label(source)}: the {backend['option']} option is off but the object "
                f"still defines {', '.join(leftover)} -- switching a backend off has to remove it "
                "from the binary, not just stop calling it"
            ]
    return []


#: Where a real vendor header lives, per backend, when the machine has one. V4 needs the real
#: declarations: the capability bodies call vendor functions, so "the switched-on branch compiles" is
#: not a statement an empty stub can support. The environment variable wins, so a machine whose
#: package lives elsewhere can still run the check.
#:
#: 每块后端在机器上确实有头文件时它在哪里。V4 需要真声明：能力体会调厂商函数，所以"打开后的分支
#: 能编译"不是空桩能支持的说法。环境变量优先，于是包放在别处的机器也能跑这项检查。
VENDOR_INCLUDE = {
    "cmsis-nn": ("INFR_CMSIS_NN_INC", ROOT / "workspace" / "referential_repos" / "CMSIS-NN" / "Include"),
    # XNNPACK has no in-tree copy: its headers only exist inside the Conan package, whose path is
    # machine-specific. Environment only, and when it is unset V4 prints the skip sentence above
    # rather than passing silently -- the builds that carry the package compile this unit for real.
    #
    # XNNPACK 没有树内副本：它的头只在 Conan 包里，而那个路径因机器而异。只认环境变量；没设时 V4
    # 打印上面那句跳过说明，而不是静默通过——真正带包的构建会实编这个单元。
    "xnnpack": ("INFR_XNNPACK_INC", None),
}


def vendor_include(backend):
    """The real include directories for a backend's capabilities, or None.

    A vendor's public header may include its peers' headers -- `xnnpack.h` opens `pthreadpool.h` --
    so the variable may hold a path-separated list. One directory is the ordinary case and needs no
    notation.

    厂商的公开头可能 include 它同伴的头——`xnnpack.h` 一开头就 include `pthreadpool.h`——所以
    变量可以是用路径分隔符连起来的多个目录。单个目录是常规情况，不需要额外写法。
    """
    env_name, fallback = VENDOR_INCLUDE.get(backend["name"], (None, None))
    raw = os.environ.get(env_name or "", "")
    dirs = [pathlib.Path(_p) for _p in raw.split(os.pathsep) if _p.strip()]
    if dirs:
        return dirs
    if fallback is not None and pathlib.Path(fallback).is_dir():
        return [pathlib.Path(fallback)]
    return None


def check_ops_on(backend, workdir):
    """V4: the capability unit compiles against the **real** vendor declarations.

    Returns `(problems, skipped)`. `skipped` is a sentence to print, never a silent pass: a skipped V4
    is covered elsewhere, because the builds that actually carry the package compile this unit for
    real (S2.5) and a signature drift breaks them immediately.

    V4：能力单元对着**真实的**厂商声明编译。返回 `(problems, skipped)`；`skipped` 是一句要打印出来
    的话，绝不是静默通过——被跳过的 V4 另有覆盖：真正带包的构建会实编这个单元（S2.5），签名漂移会
    当场把它弄红。
    """
    sources = backend.get("sources", [backend["source"]])
    # Every source switched on by the option is compiled against the real headers, including the
    # marker unit and with every emitted interface macro: compiling the marker's real float body
    # (or an int8 capability) means a feature macro the option forgot to emit cannot silently
    # leave a stub in place.
    #
    # 选项打开后的每个翻译单元都对着真实头文件编译，且带上选项发出的全部接口宏：这样选项漏发的接口宏
    # 就不会静默留下一个桩。
    include_dir = vendor_include(backend)
    if include_dir is None:
        env_name = VENDOR_INCLUDE.get(backend["name"], (None, None))[0] or "its include path"
        return [], (
            f"V4 {backend['name']}: no vendor header on this machine (set {env_name}), so the "
            "backend units were not compiled against real declarations"
        )
    problems = []
    emitted = tuple(backend.get("defines", (backend["define"],)))
    for source in sources:
        _, error = compile_object(source, workdir, defines=emitted,
                                  include_dirs=tuple(include_dir) + (ROOT / "include",))
        if error:
            problems.append(
                f"V4 {label(source)}: does not compile against the real vendor headers in "
                f"{include_dir} -- {error}"
            )
    return problems, None


def check_on(backend, workdir):
    """V2: with the define and a stub header, the backend's marker symbol must be defined."""
    stub = pathlib.Path(workdir) / "stub"
    stub.mkdir(parents=True, exist_ok=True)
    guard = pathlib.Path(backend["stub_header"]).stem.upper() + "_H"
    (stub / backend["stub_header"]).write_text(STUB_HEADER.format(guard=guard))
    obj, error = compile_object(backend["source"], workdir, defines=(backend["define"],),
                                include_dirs=(stub, ROOT / "include"))
    if error:
        return [error]
    found, error = symbols(obj)
    if error:
        return [error]
    if backend["expected_on"] not in found:
        return [
            f"V2 {label(backend['source'])}: the {backend['option']} option is on but the object "
            f"does not define {backend['expected_on']} -- V1 would then pass for the wrong "
            "reason, because there would be nothing to find either way"
        ]
    return []


def check_backend_capabilities(backends, matrix_path=None):
    """V5: every vendor backend has a matrix capability section and its done cells
    agree with the matrix's vendor tier cells."""
    import yaml

    path = pathlib.Path(matrix_path or MATRIX)
    try:
        matrix = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, Exception) as error:  # noqa: BLE001 -- a broken matrix is a red, not a skip
        return [f"V5 cannot read {label(path)}: {error}"]
    section = matrix.get("backend_capabilities") if isinstance(matrix, dict) else None
    problems = []
    if not isinstance(section, dict) or not section:
        return ["V5 matrix.yml has no backend_capabilities map"]
    done_by_backend = {}
    for backend in backends:
        key = str(backend["name"]).replace("-", "_")
        cells = section.get(key)
        if not isinstance(cells, list) or not cells:
            problems.append(
                f"V5 backend '{backend['name']}' has no backend_capabilities.{key} declaration")
            continue
        done = []
        for row in cells:
            if isinstance(row, dict) and row.get("status") == "done":
                done.append((row.get("op"), row.get("dtype"), row.get("quant")))
        if not done:
            problems.append(
                f"V5 backend '{backend['name']}' declares no done capability cell")
        done_by_backend[key] = set(done)

    vendor_done = set()
    kernels = matrix.get("kernels") if isinstance(matrix, dict) else {}
    for name, entry in (kernels or {}).items():
        pairs = [tuple(pair) for pair in (entry.get("dtype_quant") or [])]
        for tier, claim in (entry.get("tiers") or {}).items():
            if tier != "vendor":
                continue
            if isinstance(claim, str):
                resolved = {pair: claim for pair in pairs}
            else:
                resolved = {tuple(k.split("/")): v for k, v in claim.items()}
            for pair, status in resolved.items():
                if status == "done":
                    vendor_done.add((name, pair[0], pair[1]))
    all_backend_done = set().union(*done_by_backend.values()) if done_by_backend else set()
    for cell in sorted(vendor_done):
        if cell not in all_backend_done:
            problems.append(
                f"V5 matrix vendor cell {cell} has no done backend_capabilities row")
    return problems


#: Guard macros a matrix capability condition needs in the owning option's defines.
#: `cmsis_f32` is the only build-condition cell today; the mapping lives here so V7 can catch a
#: `with_cmsis_nn` that stops emitting `ARM_NN_ENABLE_F32` while the matrix still advertises
#: fp32 `done` cells.
CONDITION_GUARDS = {
    "cmsis_f32": frozenset({"ARM_NN_ENABLE_F32"}),
}


def check_capability_guards(backends, matrix_path=None):
    """V7: every done capability row guarded by a condition must see that condition's macros.

    A `done` row in `backend_capabilities` that carries `requires: cmsis_f32` is a promise the
    shipped option can answer the query. If the option stops emitting `ARM_NN_ENABLE_F32`, the
    source still compiles through its `#else` stub, `vendor_query` answers `NOT_IMPLEMENTED`, and
    the matrix would keep claiming `done` -- a quiet false capability. This rule joins the matrix
    promise to the option's emitted defines.

    矩阵里的能力行声称 `done` 时，选项必须真的发出该条件所需的宏；否则源码会走 `#else` 桩，查询答
    `NOT_IMPLEMENTED`，而矩阵仍宣称 `done`。
    """
    import yaml

    path = pathlib.Path(matrix_path or MATRIX)
    try:
        matrix = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, Exception) as error:  # noqa: BLE001 -- a broken matrix is a red, not a skip
        return [f"V7 cannot read {label(path)}: {error}"]
    section = matrix.get("backend_capabilities") if isinstance(matrix, dict) else None
    if not isinstance(section, dict):
        return []
    problems = []
    for backend in backends:
        key = str(backend["name"]).replace("-", "_")
        cells = section.get(key)
        if not isinstance(cells, list):
            continue
        emitted = set(backend.get("defines", ()) or ())
        if not emitted and backend.get("define"):
            emitted = {backend["define"]}
        for row in cells:
            if not isinstance(row, dict) or row.get("status") != "done":
                continue
            condition = row.get("requires") or "none"
            if condition == "none":
                continue
            guard = CONDITION_GUARDS.get(condition)
            if guard is None:
                problems.append(
                    f"V7 backend '{backend['name']}' calls {row.get('op')}/{row.get('dtype')}/"
                    f"{row.get('quant')} done requiring unknown condition '{condition}'")
                continue
            missing = sorted(guard - emitted)
            if missing:
                problems.append(
                    f"V7 backend '{backend['name']}' calls {row.get('op')}/{row.get('dtype')}/"
                    f"{row.get('quant')} done requiring '{condition}', but option "
                    f"{backend.get('option')} does not emit {', '.join(missing)}")
    return problems


def check_dual_enable(workdir, source=None):
    """V6: compiling both vendor switches must fail with the readable policy error."""
    src = pathlib.Path(source or (ROOT / "src" / "backend" / "xnnpack_ops.c"))
    stub = pathlib.Path(workdir) / "dual_stub"
    stub.mkdir(parents=True, exist_ok=True)
    for header in ("xnnpack.h", "pthreadpool.h", "arm_nnfunctions.h"):
        (stub / header).write_text(STUB_HEADER.format(guard=header.upper().replace(".", "_")))
    _obj, error = compile_object(
        src, workdir, defines=("INFR_WITH_CMSIS_NN", "INFR_WITH_XNNPACK"),
        include_dirs=(stub, ROOT / "include"))
    if error is None:
        return [f"V6 {label(src)}: both vendor options compiled together without a refusal"]
    if "mutually exclusive" not in error:
        return [f"V6 {label(src)}: the dual-enable error is not readable: {error}"]
    return []


def check_tree():
    """`(backends, problems)` for the real tree: every declared backend, V1 and V2 each."""
    backends, problems = load_backends()
    skips = []
    if not backends:
        problems.append(
            "vendor: no optional dependency declares a backend, so this gate would pass while "
            "checking nothing")
    for backend in backends:
        if not backend["source"].is_file():
            problems.append(
                f"vendor: {label(backend['source'])} is missing, so {backend['option']} has "
                "nothing to switch off and this gate would pass while checking nothing")
            continue
        with tempfile.TemporaryDirectory() as workdir:
            off_dir = pathlib.Path(workdir) / "off"
            on_dir = pathlib.Path(workdir) / "on"
            off_dir.mkdir()
            on_dir.mkdir()
            problems.extend(check_off(backend, off_dir))
            problems.extend(check_on(backend, on_dir))
            ops_problems, skipped = check_ops_on(backend, on_dir)
            problems.extend(ops_problems)
            if skipped:
                skips.append(skipped)
    problems.extend(check_backend_capabilities(backends))
    problems.extend(check_capability_guards(backends))
    with tempfile.TemporaryDirectory() as workdir:
        problems.extend(check_dual_enable(workdir))
    return backends, problems, skips


def selftest():
    """Each rule gets a fixture that makes only that rule fail -- for **two** vendors."""
    failures = 0
    total = 0

    def expect(label, problems, prefix):
        nonlocal failures, total
        total += 1
        if problems and problems[0].startswith(prefix):
            failures += 1
            print(f"[vendor:selftest] PASS {label} ({problems[0][:64]}...)")
        else:
            print(f"[vendor:selftest] FAIL {label}, got {problems}")

    def expect_green(label, problems):
        nonlocal failures, total
        total += 1
        if problems:
            print(f"[vendor:selftest] FAIL {label}: {problems}")
        else:
            failures += 1
            print(f"[vendor:selftest] PASS {label}")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = pathlib.Path(tmp)

        # Two shapes that share nothing but the rules. The gate used to take `arm_nnfunctions.h`
        # and `infr_cmsis_nn` as literals, so the second vendor is what proves the generalisation
        # -- one shape alone is exactly the gate that was there before.
        #
        # 两种除了规则以外毫无共处的形状。门禁原先把 `arm_nnfunctions.h` 和 `infr_cmsis_nn` 写成
        # 字面量，所以第二个厂商才是泛化的证明——只测一种形状，那就是原来的门禁。
        shapes = [
            {"name": "cmsis-nn", "slug": "cmsis", "option": "with_cmsis_nn",
             "define": "INFR_WITH_CMSIS_NN",
             "prefix": "infr_cmsis_nn", "expected_on": "infr_cmsis_nn_backend_present",
             "stub_header": "arm_nnfunctions.h"},
            {"name": "xnnpack", "slug": "xnn", "option": "with_xnnpack",
             "define": "INFR_WITH_XNNPACK",
             "prefix": "infr_xnnpack", "expected_on": "infr_xnnpack_backend_present",
             "stub_header": "xnnpack.h"},
        ]
        for shape in shapes:
            slug = shape["slug"]
            backend = {"name": shape["name"], "option": shape["option"],
                       "define": shape["define"], "prefix": shape["prefix"],
                       "expected_on": shape["expected_on"],
                       "stub_header": shape["stub_header"], "baremetal_ok": True,
                       "source": tmpdir / f"{slug}_unguarded.c"}

            # V1's own failure: a source that defines the marker unconditionally.
            backend["source"].write_text(
                f'int {shape["expected_on"]}(void) {{ return 1; }}\n')
            work = tmpdir / f"{slug}_v1"
            work.mkdir()
            expect(f"V1 {shape['name']}: an unguarded definition is red",
                   check_off(backend, work), "V1")

            # V2's own failure: a source that never defines it.
            backend["source"] = tmpdir / f"{slug}_silent.c"
            backend["source"].write_text("typedef int not_the_backend_t;\n")
            work = tmpdir / f"{slug}_v2"
            work.mkdir()
            expect(f"V2 {shape['name']}: a branch that defines nothing is red",
                   check_on(backend, work), "V2")

            # And the positive: a guarded backend satisfies both, or "always red" would pass the
            # two fixtures above. The stub include sits **inside** the guard, the way the real
            # backend includes the vendor header.
            #
            # 还有反向的那一条：守卫正确的后端必须两条都过，否则「永远红」也能通过上面两个 fixture。
            # stub 的 include 放在守卫**里面**，与真实后端的写法一致。
            backend["source"] = tmpdir / f"{slug}_guarded.c"
            backend["source"].write_text(
                f'#ifdef {shape["define"]}\n'
                f'#include <{shape["stub_header"]}>\n'
                f'int {shape["expected_on"]}(void) {{ return 1; }}\n'
                f'int {shape["prefix"]}_helper(void) {{ return 0; }}\n'
                f'#endif\n')
            work = tmpdir / f"{slug}_ok"
            work.mkdir()
            expect_green(f"{shape['name']}: a guarded backend satisfies V1 and V2",
                         check_off(backend, work) + check_on(backend, work))

        # V0 -- the join itself. Four ways the two files can disagree, and one consistent pair.
        # V0——连接本身。两份文件四种对不上的方式，外加一对一致的。
        entry = lambda **over: {"conan": "cmsis-nn", "option": "with_cmsis_nn",
                                "baremetal_ok": True,
                                "vendor_gate": {"source": "src/backend/cmsis_nn.c",
                                                "prefix": "infr_cmsis_nn",
                                                "expected_on": "infr_cmsis_nn_backend_present",
                                                "stub_header": "arm_nnfunctions.h"}, **over}
        option = {"option": {"name": "with_cmsis_nn", "defines": {"INFR_WITH_CMSIS_NN": "1"}}}

        def joined(deps_entries, optional, whitelist):
            deps_file = tmpdir / "deps.json"
            meta_file = tmpdir / "metadata.json"
            deps_file.write_text(json.dumps({"entries": deps_entries}))
            meta_file.write_text(json.dumps({"optional_dependencies": optional,
                                             "baremetal_white_list": whitelist}))
            return load_backends(deps_file, meta_file)

        expect("V0 a backend without an option is red",
               joined([entry()], {}, [])[1], "V0")
        expect("V0 an option without a backend is red",
               joined([], {"cmsis-nn": option}, [])[1], "V0")
        expect("V0 one switch under two names is red",
               joined([entry(option="with_arm_nn")], {"cmsis-nn": option}, [])[1], "V0")
        expect("V3 a bare-metal whitelist entry nobody describes is red",
               joined([entry()], {"cmsis-nn": option}, ["cmsis-nn", "ghost"])[1], "V3")
        expect("V3 whitelisting a package marked not bare-metal is red",
               joined([entry(baremetal_ok=False)], {"cmsis-nn": option}, ["cmsis-nn"])[1], "V3")
        backends, problems = joined([entry()], {"cmsis-nn": option}, ["cmsis-nn"])
        expect_green("V0 a consistent pair joins into one backend", problems)
        total += 1
        if len(backends) == 1 and backends[0]["define"] == "INFR_WITH_CMSIS_NN":
            failures += 1
            print("[vendor:selftest] PASS V0 the joined backend carries the define from metadata")
        else:
            print(f"[vendor:selftest] FAIL V0 the joined backend is {backends}")

        # V5 -- the matrix capability declaration is the third party in the declaration/query
        # contract. A backend with no section, or a vendor done cell with no declaring backend,
        # must be red; a matching pair is green.
        # V5——矩阵能力声明是声明/查询契约里的第三方。无该段的后端或没有后端认领的
        # vendor done 格必须红；匹配时为绿。
        matrix_file = tmpdir / "matrix.yml"
        matrix_file.write_text(
            "schema: 1\n"
            "kernels:\n"
            "  add:\n"
            "    dtype_quant: [[fp32, none]]\n"
            "    tiers: {vendor: done}\n"
            "backend_capabilities:\n"
            "  cmsis_nn:\n"
            "    - {op: add, dtype: fp32, quant: none, rank: 0, layout: any, status: done}\n",
            encoding="utf-8")
        fixture_backends = [{"name": "cmsis-nn"}]
        expect_green("V5 a backend matrix declaration is green",
                     check_backend_capabilities(fixture_backends, matrix_file))
        matrix_file.write_text(
            "schema: 1\n"
            "kernels:\n"
            "  add:\n"
            "    dtype_quant: [[fp32, none]]\n"
            "    tiers: {vendor: done}\n"
            "backend_capabilities:\n"
            "  xnnpack:\n"
            "    - {op: mul, dtype: fp32, quant: none, rank: 0, layout: any, status: done}\n",
            encoding="utf-8")
        expect("V5 a backend without a done declaration is red",
               check_backend_capabilities(fixture_backends, matrix_file), "V5")

        # V7 -- a done row guarded by a build condition must see its guard macro in the option's
        # defines; otherwise the matrix advertises a capability the shipped option stubs out.
        # V7——带构建条件守卫的 done 行必须能在选项 defines 里看到守卫宏，否则厂商能力被桩掉。
        guard_matrix = tmpdir / "matrix_guard.yml"
        guard_matrix.write_text(
            "schema: 1\n"
            "backend_capabilities:\n"
            "  cmsis_nn:\n"
            "    - {op: fc, dtype: fp32, quant: none, rank: 1, layout: row_major,\n"
            "       status: done, requires: cmsis_f32}\n",
            encoding="utf-8")
        guard_backend = {"name": "cmsis-nn", "option": "with_cmsis_nn",
                         "define": "INFR_WITH_CMSIS_NN",
                         "defines": ("INFR_WITH_CMSIS_NN",)}
        expect("V7 a guarded done cell whose option omits the guard macro is red",
               check_capability_guards([guard_backend], guard_matrix), "V7")
        guard_backend = dict(guard_backend,
                             defines=("ARM_NN_ENABLE_F32", "INFR_WITH_CMSIS_NN"))
        expect_green("V7 a guarded done cell with the guard macro emitted is green",
                     check_capability_guards([guard_backend], guard_matrix))

        # V6 -- the two-vendor policy is only useful if asking for both is a red with a sentence.
        # V6——两厂商策略只有在同时要求两者会带一句话变红时才有用。
        dual_source = tmpdir / "dual.c"
        dual_source.write_text(
            '#if defined(INFR_WITH_CMSIS_NN) && defined(INFR_WITH_XNNPACK)\n'
            '#error "mutually exclusive: fixture"\n'
            '#endif\nint fixture_ok;\n', encoding="utf-8")
        work = tmpdir / "v6"
        work.mkdir()
        expect_green("V6 a readable dual-enable refusal is green",
                     check_dual_enable(work, dual_source))
        dual_source.write_text("int fixture_ok;\n", encoding="utf-8")
        work = tmpdir / "v6_bad"
        work.mkdir()
        expect("V6 a silently accepted dual enable is red",
               check_dual_enable(work, dual_source), "V6")

        # And the real tree, or every fixture above proves nothing about it.
        # 还有真实树，否则上面每个 fixture 都不能说明它任何事。
        real, problems, _skips = check_tree()
        expect_green(f"the real tree satisfies every rule ({len(real)} backend(s))", problems)

    if failures == total:
        print(f"[vendor:selftest] OK ({total} fixture(s))")
        return 0
    print(f"[vendor:selftest] FAIL ({total - failures} of {total} fixture(s))")
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    backends, problems, skips = check_tree()
    for skipped in skips:
        print(f"[vendor] {skipped}")
    if problems:
        for problem in problems:
            print(f"[vendor] {problem}")
        print(f"[vendor] FAIL ({len(problems)} problem(s))")
        return 1
    covered = {backend["name"] for backend in backends}
    pending = sorted(NAME for NAME in PENDING_BACKENDS if NAME not in covered)
    note = f"; pending: {', '.join(pending)}" if pending else ""
    print("[vendor] OK (" + ", ".join(sorted(covered)) +
          ": off removes the symbols, on defines the marker" + note + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
