#!/usr/bin/env python3
"""Which of a model's hot cells the vendor backend actually runs — generated, never typed.

R3 asks for `C = (hot cells the vendor runs) / (hot cells the model has)`. The number was
never computable, for a reason worth stating: the two places that know something about
vendor coverage disagree in kind. `src/kernel/matrix.yml` answers "is there a *kernel row*
at the vendor tier", and for the cells that matter to these models the answer is `na` — a
convolution has no row because its signature carries a shape (G-387), and `fc` is `na` for
the same reason (G-389). The work happens at the **capability** seam instead (`backend.h`,
reached from `conv2d.cpp` and `graph_exec.cpp`), and nothing recorded which capability
belongs to which model cell.

So the note is generated from four sources and compared byte for byte:

  matrix.yml              what the vendor *tier* says about each cell
  backend.h               which capabilities exist at all
  src/backend/*.c         which capabilities each vendor library *defines*, under which guard
  cases.json              each case's `hot_cells` and `dtype`

Two rules decide a cell, and both were learned by getting them wrong first:

  * a **capability** covers a model only when its dtype matches the model's and every macro
    in its guard is one the shipped option sets. The first version matched by name only, so
    an fp32 model's `fc` was counted against `infr_backend_fc_i8` (an int8 entry point);
  * a **vendor kernel row** covers a model only when its guard is live. `add`/`mul` are
    `done` in the matrix, and `src/kernel/vendor/register.c` guards its table on
    `ARM_NN_ENABLE_F32` plus `INFR_WITH_CMSIS_NN`; `with_cmsis_nn` now emits both (G-825),
    while losing the interface macro would make those rows absent again in the shipped build.

This is generated output: `--check` regenerates and refuses any difference, so a
hand-written second list cannot survive. `--selftest` proves that refusal on a fixture.

这是**生成**的覆盖表，不是手写的。R3 要的 `C` 一直算不出来，原因值得写下来：
`matrix.yml` 回答的是"厂商档有没有**内核行**"，而这些模型真正关心的格答案都是 `na`
——卷积没有行，因为它的签名带形状（G-387）；`fc` 同理（G-389）。真正干活的是
**能力接缝**（`backend.h`，由 `conv2d.cpp` 与 `graph_exec.cpp` 调用），而没有任何
数据结构记录"哪个能力对应模型的哪个格"。

两条判据都是先错后对的：能力必须 **dtype 一致**且守卫的宏全在 option 的 defines 里
（第一版只按名字匹配，把 fp32 模型的 `fc` 算到了 int8 入口点上）；厂商 kernel row
必须**守卫是开的**（`add`/`mul` 在矩阵里是 `done`，`register.c` 的表还要求
`ARM_NN_ENABLE_F32`；`with_cmsis_nn` 现在同时发出它（G-825），如果哪天漏发，
出厂构建里这些行会再次消失）。

    python3 .github/project/coverage_note_gate.py --check
    python3 .github/project/coverage_note_gate.py --write
    python3 .github/project/coverage_note_gate.py --selftest
"""

import argparse
import difflib
import json
import pathlib
import re
import shutil
import sys
import tempfile

import yaml

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents
            if (p / "metadata.json").is_file())
# The gate lives at `.github/project/` like every other gate; its data and the note it
# generates live with the rest of the SoC-ACCEL QA material.
# 门禁和其它门禁一样放在 `.github/project/`；它的数据与它生成的表住在 SoC-ACCEL 的
# QA 目录里。
DATA = ROOT / ".github/project/qa/soc-accel"
NOTE_NAME = "coverage.md"
CASES_NAME = "cases.json"

#: Which model cell each capability carries, and for which dtype. This mapping is the only
#: hand-written part, and it is a *name* mapping, not a fact: every fact it points at is
#: re-derived below. The dtype is part of the claim — see the module docstring.
#: 每个能力承载哪个模型格、什么 dtype。这是唯一手写的部分，而且只是**名字**映射、
#: 不是事实：它指向的每个事实都由下面重新推导。dtype 是声称的一部分。
CAPABILITY = {
    "conv2d": ("infr_backend_conv2d_i8", "conv2d.cpp", "int8"),
    "dwconv2d": ("infr_backend_conv2d_i8", "conv2d.cpp (grouped, G-390)", "int8"),
    "fc": ("infr_backend_fc_i8", "graph_exec.cpp", "int8"),
}

#: Cells whose capability exists but whose guard is off in the shipped configuration.
#: `infr_backend_fc_dot_f32` needs `ARM_NN_ENABLE_F32`; `with_cmsis_nn` emits it since G-825.
F32_CAPABILITY = {
    "fc": ("infr_backend_fc_dot_f32", "graph_exec.cpp", "fp32"),
}

#: The face the note is about. Cortex-M F1 is CMSIS-NN; the SoC face is XNNPACK.
FACE = "cmsis-nn"
BACKEND_SOURCES = {
    "cmsis-nn": ("src/backend/cmsis_nn.c", "src/backend/cmsis_nn_ops.c"),
    "xnnpack": ("src/backend/xnnpack_ops.c",),
}
MATRIX = "src/kernel/matrix.yml"
BACKEND_H = "include/infinfer/runtime/backend.h"
ROW_REGISTER = "src/kernel/vendor/register.c"


def _read(root, relative):
    return (pathlib.Path(root) / relative).read_text(encoding="utf-8")


def matrix_vendor(root):
    """Per cell, the vendor-tier status the matrix declares (or None when it says nothing)."""
    data = yaml.safe_load(_read(root, MATRIX))
    status = {}
    for section in ("kernels", "activation_i8", "elementwise_i8_requant", "composed"):
        block = data.get(section) or {}
        if not isinstance(block, dict):
            continue
        for name, spec in block.items():
            if isinstance(spec, dict):
                tiers = spec.get("tiers") or {}
                if "vendor" in tiers:
                    status[name] = tiers["vendor"]
    return status


def declared_capabilities(root):
    return set(re.findall(r"\b(infr_backend_[a-z0-9_]+)\s*\(", _read(root, BACKEND_H)))


def defined_capabilities(root, vendor):
    """Entry points the vendor's units define, with the full guard set each sits under.

    The full set, not the innermost `#if`: `infr_backend_fc_dot_f32` sits inside
    `#if defined(INFR_WITH_CMSIS_NN)` and then `#if defined(ARM_NN_ENABLE_F32)`; the shipped
    `with_cmsis_nn` emits both since G-825, and the gate reports the cell off again if the
    option drops either macro. The first version recorded just the innermost guard and made
    the function look live by accident.

    要**完整**守卫集合，而不是最内层那个 `#if`：`infr_backend_fc_dot_f32` 先在外层
    层 `#if defined(INFR_WITH_CMSIS_NN)` 里，又在 `#if defined(ARM_NN_ENABLE_F32)` 里；
    自 G-825 起 `with_cmsis_nn` 同时发出两者，漏发任一宏时门禁会把它重新标成 off。
    第一版只记最内层，于是它看起来是活的。

    `#else` branches define the *stubs*, and a stub is the opposite of a live capability: the
    first version blanked the frame there and let the stub overwrite the real definition, so
    every capability came out guard-less.
    `#else` 分支里定义的是**桩**，而桩是“活能力”的反面：第一版在那里清空帧，随后桩把真定义
    覆盖掉，于是每个能力都变成无守卫。
    """
    found = {}
    for relative in BACKEND_SOURCES[vendor]:
        stack = []
        for line in _read(root, relative).splitlines():
            stripped = line.strip()
            if stripped.startswith("#if"):
                stack.append({"macros": frozenset(re.findall(r"defined\(([A-Z0-9_]+)\)", stripped)),
                              "else": False})
            elif stripped.startswith("#elif"):
                if stack:
                    stack[-1] = {"macros": frozenset(re.findall(r"defined\(([A-Z0-9_]+)\)", stripped)),
                                 "else": False}
            elif stripped.startswith("#else"):
                if stack:
                    stack[-1] = {"macros": stack[-1]["macros"], "else": True}
            elif stripped.startswith("#endif"):
                if stack:
                    stack.pop()
            match = re.match(r"^(?:infr_status|int|uint32_t|size_t)\s+(infr_backend_[a-z0-9_]+)\s*\(",
                             stripped)
            if match and stack and not any(frame["else"] for frame in stack):
                found[match.group(1)] = frozenset().union(*(frame["macros"] for frame in stack))
    return found


def cases(root):
    # Next to the script in the real tree, at the fixture root in `--selftest`: the case table
    # moved in-tree with this gate, and the selftest builds its own.
    # 真树里在脚本旁边，`--selftest` 的夹具里在根上：案表随本门禁一起入仓，而自检自建夹具。
    candidate = pathlib.Path(root) / CASES_NAME
    path = candidate if candidate.is_file() else DATA / CASES_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    return [(case["id"], case.get("hot_cells") or [], case.get("dtype") or "")
            for case in data.get("cases", [])]


def option_defines(root, key=None):
    """The macros `metadata.json` says the option sets when it is switched on.

    With `key`, only that dependency's: a guard has to be tested against the option of the face it
    belongs to. The union of every optional dependency made an `INFR_WITH_XNNPACK` face look
    governed by CMSIS-NN's switches, which is the same class of mistake as matching capabilities by
    name (see the module docstring).
    给 `key` 时只取那一项的：守卫必须对着它所属那个面的选项比。“所有 optional dependency 的并集”
    会让 XNNPACK 面看起来受 CMSIS-NN 的开关支配，与按名字匹配能力是同一类错误。
    """
    meta = json.loads(_read(root, "metadata.json"))
    deps = meta.get("optional_dependencies") or {}
    if key is not None:
        deps = {key: deps.get(key, {})}
    defines = set()
    for dep in deps.values():
        defines |= set(((dep or {}).get("option") or {}).get("defines") or {})
    return defines


def vendor_row_guard(root):
    """The macros the vendor **kernel-row** table sits behind, or None if it is unconditional."""
    text = _read(root, ROW_REGISTER)
    marker = text.find("static const infr_kernel_desc builtins[]")
    if marker < 0:
        return None
    guard = None
    for line in text[:marker].splitlines():
        stripped = line.strip()
        if stripped.startswith("#if "):
            guard = stripped[4:]
        elif stripped.startswith("#endif"):
            guard = None
    if guard is None:
        return None
    return set(re.findall(r"defined\(([A-Z0-9_]+)\)", guard))


def dtype_of(text):
    lowered = (text or "").lower()
    if "int8" in lowered:
        return "int8"
    if "fp32" in lowered or "float" in lowered:
        return "fp32"
    return "unknown"


#: The two faces the note answers for. Cortex-M F1 is CMSIS-NN; SoC F1 is XNNPACK. They are
#: separate tables because they are separate builds: an option that is on in one is off in the
#: other, and the guard test has to be made against the defines of *that* option, not against the
#: union of every optional dependency (which is what the first version compared).
#: 两张表回答两个面：Cortex-M 的 F1 是 CMSIS-NN，SoC 的 F1 是 XNNPACK。分开是因为它们是两个构建：
#: 一个面开着的选项在另一个面是关的，而守卫必须对着**那个**选项的 defines 比，不是对着所有 optional
#: dependency 的并集（第一版比的就是并集）。
CM_FACE = {
    "vendor": "cmsis-nn", "option": "cmsis-nn",
    "title": "# 厂商覆盖率 · Cortex-M F1 = CMSIS-NN（生成件，不要手改）",
    "capabilities": CAPABILITY, "f32": F32_CAPABILITY,
}
#: The SoC face carries the float convolution as well, because `xnnpack_ops.c` implements both —
#: which is exactly why the fp32 models stop reading 0/10 on this face.
#: SoC 面还带 fp32 卷积，因为 `xnnpack_ops.c` 两个都实现了——这正是 fp32 模型在这个面上不再是 0/10
#: 的原因。
SOC_FACE = {
    "vendor": "xnnpack", "option": "xnnpack",
    "title": "# 厂商覆盖率 · SoC F1 = XNNPACK（生成件，不要手改）",
    "capabilities": {
        "conv2d": ("infr_backend_conv2d_f32", "conv2d.cpp", "fp32"),
        "dwconv2d": ("infr_backend_conv2d_f32", "conv2d.cpp (grouped)", "fp32"),
    },
    "f32": {},
    "i8": {
        "conv2d": ("infr_backend_conv2d_i8", "conv2d.cpp", "int8"),
        "dwconv2d": ("infr_backend_conv2d_i8", "conv2d.cpp (grouped, G-390)", "int8"),
        "fc": ("infr_backend_fc_i8", "graph_exec.cpp", "int8"),
    },
}


def render_face(root, spec):
    root = pathlib.Path(root)
    vendor_rows = matrix_vendor(root)
    declared = declared_capabilities(root)
    defined = defined_capabilities(root, spec["vendor"])
    row_guard = vendor_row_guard(root)
    shipped = option_defines(root, spec.get("option"))
    row_live = row_guard is not None and row_guard <= shipped
    # Bands are consulted in order and a cell exists once per dtype: `fc` is an int8 capability on
    # this face and an fp32 one on the other, so merging the bands into one dict would silently
    # keep only the last spelling of a shared name. That is how `detector_i8` lost a covered cell
    # the first time this was written.
    # band 按顺序查，一个格在每个 dtype 下各有一条：`fc` 在这个面是 int8 能力、在另一个面是 fp32，
    # 合并成一个 dict 会静默地只留下同名的那一条——第一次写这里时 `detector_i8` 就是这样少了一格。
    bands = [spec["capabilities"], spec.get("i8", {}), spec.get("f32", {})]
    problems = []

    for cell, (entry, where, _dtype) in {entry: item for entry in bands for entry, item in entry.items()}.items():
        if entry not in declared:
            problems.append(f"coverage: '{entry}' (for cell '{cell}', called from {where}) is not "
                            f"declared in {BACKEND_H}")
        elif entry not in defined:
            problems.append(f"coverage: '{entry}' (for cell '{cell}') is declared but no unit of "
                            f"the {spec['vendor']} backend defines it under a vendor guard")

    lines = [
        spec["title"],
        "",
        "> 由 `.github/project/qa/soc-accel/coverage_note_gate.py` 从 `src/kernel/matrix.yml` /",
        "> `include/infinfer/runtime/backend.h` / `src/backend/*.c` / `cases.json` 生成；",
        "> `--check` 逐字节比对（`ci.sh` 每轮跑），手写的第二份清单过不了。",
        f"> 面：**{spec['vendor']}**（本表的 `C` 只对这个面成立；另一个面是同一份脚本的另一张表）。",
        "",
        "`C = 被厂商接管的格数 / 模型热点格数`，按 case 计算。`capability` 指 `backend.h` 的能力",
        "接缝，`row` 指 kernel row，`reference` 指回到仓内参考实现。**两条读数规则**：",
        "①能力必须 dtype 一致且守卫在出厂构建里是开的；②`C` 按格的**种类**计数、不按时间加权，",
        "所以 `C=1/11` 可以同时是 `S=2.02`——两者必须并排读。",
        "",
        ("**厂商 kernel row 在出厂构建里是关的**："
         f"`{ROW_REGISTER}` 的表受 `{'` + `'.join(sorted(row_guard))}` 保护，"
         f"而 `{spec.get('option')}` 只设 `{'` + `'.join(sorted(shipped))}`——行只在某些构建里存在，"
         "表里把它们记成 `row(..., not live)` 且不计入 `C`。"
         if row_guard and not row_live else
         "**厂商 kernel row 在出厂构建里是开的**（守卫的宏全在 option 的 defines 里）。"),
        "",
        "| case | dtype | hot cells | covered | C | 逐格 |",
        "|---|---|---|---|---|---|",
    ]
    for case_id, hot, dtype_text in cases(root):
        dtype = dtype_of(dtype_text)
        cells = []
        covered = 0
        for cell in hot:
            verdict = None
            # The dtype filter is part of the **lookup**, not of the test: a cell that has an fp32
            # capability must keep looking for its int8 one instead of falling through to the
            # matrix. Measured on the SoC face: `detector_i8`'s conv2d read `reference` because the
            # fp32 band answered first and the mismatch was treated as "no capability".
            # dtype 过滤属于**查找**而不是判定：一个格有 fp32 能力时，必须继续去找它的 int8 那条，
            # 而不是掉到矩阵里。SoC 面上实测到：`detector_i8` 的 conv2d 读成 `reference`，就是因为
            # fp32 那条先答了、而 dtype 不符被当成了“没有能力”。
            spec_entry = None
            for band in bands:
                candidate = band.get(cell)
                if candidate is not None and candidate[2] == dtype:
                    spec_entry = candidate
                    break
            if spec_entry is not None:
                entry, _where, _cap_dtype = spec_entry
                guard = defined.get(entry, frozenset())
                live = bool(guard) and guard <= shipped
                verdict = (f"{cell}=capability" if live
                           else f"{cell}=reference(capability {entry}, guard off)")
                if live:
                    covered += 1
            if verdict is not None:
                cells.append(verdict)
                continue
            status = vendor_rows.get(cell)
            if isinstance(status, dict):
                flat = "/".join(f"{k}:{v}" for k, v in sorted(status.items()))
                pair = next((v for k, v in sorted(status.items()) if k.startswith(dtype)), None)
                covered_now = pair == "done" and row_live
                cells.append(f"{cell}=row({flat})" if covered_now
                             else f"{cell}=reference(row: {flat}, not live for {dtype})")
                covered += 1 if covered_now else 0
                continue
            if status == "done":
                cells.append(f"{cell}=row" if row_live else f"{cell}=reference(row: done, guard off)")
                covered += 1 if row_live else 0
                continue
            if status in ("na", None):
                cells.append(f"{cell}=reference" + ("(na)" if status == "na" else ""))
                continue
            cells.append(f"{cell}=reference({status})")
        total = len(hot)
        ratio = f"{covered}/{total}" if total else "—"
        cells_text = ", ".join(cells) if cells else "—"
        lines.append(f"| {case_id} | {dtype} | {total} | {covered} | {ratio} | {cells_text} |")

    lines += [
        "",
        f"## 每一格为什么是它（{spec['vendor']}）",
        "",
        "| 模型格 | 机制 | 依据 |",
        "|---|---|---|",
    ]
    listed = {}
    for band in bands:
        for cell, spec_entry in band.items():
            listed.setdefault((cell, spec_entry[2]), spec_entry)
    for (cell, cap_dtype), (entry, where, _d) in sorted(listed.items()):
        guard = defined.get(entry, frozenset())
        live = bool(guard) and guard <= shipped
        state = "live" if live else "**off**（守卫的宏不在 option 的 defines 里）"
        lines.append(f"| {cell} ({cap_dtype}) | capability `{entry}` | `{where}`，守卫 "
                     f"`{' + '.join(sorted(guard))}`：{state} |")
    for cell in sorted(vendor_rows):
        if any(cell in band for band in bands):
            continue
        status = vendor_rows[cell]
        flat = ("/".join(f"{k}:{v}" for k, v in sorted(status.items()))
                if isinstance(status, dict) else status)
        lines.append(f"| {cell} | kernel row | 矩阵：{flat} |")

    lines += [
        "",
        "`na` 不是缺口：卷积与 `fc` 没有 kernel row 是**结构性**的（签名不带形状，G-387/G-389），",
        "它们的工作在能力接缝上；表里 `capability` 那一行才是它们的答案。",
        "",
    ]
    return "\n".join(lines), problems


def render(root):
    """Both faces, one note. A tree without the SoC units gets a line saying so instead of a
    second table -- the selftest fixtures are such trees, and a face that does not exist is not a
    failure.
    两个面、一份表。没有 SoC 单元的树得到一句说明而不是第二张表——自检的夹具就是这种树，
    不存在的面不算失败。"""
    root = pathlib.Path(root)
    text, problems = render_face(root, CM_FACE)
    if all((root / source).is_file() for source in BACKEND_SOURCES[SOC_FACE["vendor"]]):
        soc_text, soc_problems = render_face(root, SOC_FACE)
        text = text + "\n" + soc_text
        problems = problems + soc_problems
    else:
        text = text + ("\n> SoC 面（XNNPACK）没有表：这棵树没有 "
                       f"`{'`、`'.join(BACKEND_SOURCES[SOC_FACE['vendor']])}`。\n")
    return text, problems


def check(root, note):
    """Problems plus the generated text when it differs from `note` (empty when it matches)."""
    text, problems = render(root)
    note = pathlib.Path(note)
    if not note.is_file():
        problems.append(f"coverage: {note.name} does not exist (run --write)")
        return problems, ""
    current = note.read_text(encoding="utf-8")
    return problems, ("" if current == text else text)


def selftest():
    """A fixture tree where each rule can be shown to fail, and where the good case is green."""
    matrix = (
        "kernels:\n"
        "  conv:\n"
        "    tiers: {scalar: done, vendor: na}\n"
        "  mul:\n"
        "    tiers: {scalar: done, vendor: done}\n"
        "activation_i8: []\n"
        "elementwise_i8_requant: []\n"
        "composed: []\n"
    )
    backend_h = (
        "infr_status infr_backend_conv2d_i8(const void *a);\n"
        "infr_status infr_backend_fc_dot_f32(const void *a);\n"
    )
    backend_c = (
        "#if defined(INFR_WITH_CMSIS_NN)\n"
        "infr_status infr_backend_conv2d_i8(const void *a) { (void)a; return 0; }\n"
        "#if defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32\n"
        "infr_status infr_backend_fc_dot_f32(const void *a) { (void)a; return 0; }\n"
        "#else\n"
        "infr_status infr_backend_fc_dot_f32(const void *a) { (void)a; return 1; }\n"
        "#endif\n"
        "#else\n"
        "infr_status infr_backend_conv2d_i8(const void *a) { (void)a; return 1; }\n"
        "#endif\n"
    )
    register = (
        "#if defined(INFR_WITH_CMSIS_NN) && defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32\n"
        "static const int builtins[] = {0};\n"
        "#endif\n"
    )
    metadata = json.dumps({"optional_dependencies": {
        "cmsis-nn": {"option": {"defines": {"INFR_WITH_CMSIS_NN": "1"}}}}})
    cases_doc = json.dumps({"cases": [
        {"id": "a", "dtype": "int8 (per-tensor)", "hot_cells": ["conv", "mul"]},
        {"id": "b", "dtype": "fp32", "hot_cells": ["conv", "mul"]},
    ]})

    def fixture():
        root = pathlib.Path(tempfile.mkdtemp(prefix="coverage-selftest-"))
        files = {
            "metadata.json": metadata,
            "src/kernel/matrix.yml": matrix,
            "include/infinfer/runtime/backend.h": backend_h,
            "src/backend/cmsis_nn.c": backend_c,
            "src/backend/cmsis_nn_ops.c": "",
            "src/kernel/vendor/register.c": register,
            CASES_NAME: cases_doc,
        }
        for relative, text in files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        text, problems = render(root)
        assert not problems, problems
        (root / NOTE_NAME).write_text(text, encoding="utf-8")
        return root

    failures = 0
    root = fixture()
    try:
        problems, drift = check(root, root / NOTE_NAME)
        if problems or drift:
            print(f"[coverage:selftest] FAIL: the fixture is not green ({problems})", file=sys.stderr)
            failures += 1
        # 1. A hand-written number must be refused.
        note = root / NOTE_NAME
        original = note.read_text(encoding="utf-8")
        note.write_text(original + "\n<!-- typed by hand -->\n", encoding="utf-8")
        problems, drift = check(root, root / NOTE_NAME)
        if not drift:
            print("[coverage:selftest] FAIL: a hand edit to the note was accepted", file=sys.stderr)
            failures += 1
        note.write_text(original, encoding="utf-8")
        # 2. A capability that the header does not declare must be refused.
        real = dict(CAPABILITY)
        CAPABILITY["ghost"] = ("infr_backend_ghost_i8", "nowhere.cpp", "int8")
        try:
            problems, _drift = check(root, root / NOTE_NAME)
            if not any("infr_backend_ghost_i8" in problem for problem in problems):
                print("[coverage:selftest] FAIL: a phantom capability was accepted", file=sys.stderr)
                failures += 1
        finally:
            CAPABILITY.clear()
            CAPABILITY.update(real)
        # 3. A hot cell that changes must move the note (the note is the derived object).
        data = json.loads(cases_doc)
        data["cases"][0]["hot_cells"] = ["conv"]
        (root / CASES_NAME).write_text(json.dumps(data), encoding="utf-8")
        problems, drift = check(root, root / NOTE_NAME)
        if not drift:
            print("[coverage:selftest] FAIL: a changed hot cell did not move the note", file=sys.stderr)
            failures += 1
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if failures:
        print(f"[coverage:selftest] FAIL ({failures} case(s))", file=sys.stderr)
        return 1
    print("[coverage:selftest] 4 case(s) behave as specified")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="regenerate and refuse any difference")
    ap.add_argument("--write", action="store_true", help="write the note")
    ap.add_argument("--selftest", action="store_true", help="prove each rule on a fixture")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    text, problems = render(ROOT)
    if problems:
        for problem in problems:
            print(f"::error:: {problem}", file=sys.stderr)
        print(f"[coverage] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    note_path = DATA / NOTE_NAME
    if args.write and not args.check:
        note_path.write_text(text, encoding="utf-8")
        print(f"[coverage] wrote {note_path.relative_to(ROOT)}")
        return 0
    if not note_path.is_file():
        print(f"[coverage] FAIL: {note_path.relative_to(ROOT)} does not exist (run --write)",
              file=sys.stderr)
        return 1
    current = note_path.read_text(encoding="utf-8")
    if current != text:
        diff = list(difflib.unified_diff(current.splitlines(), text.splitlines(),
                                         fromfile="on disk", tofile="generated", lineterm=""))
        print("\n".join(diff[:40]), file=sys.stderr)
        print("[coverage] FAIL: the note is not what its sources say (it is generated; "
              "run --write)", file=sys.stderr)
        return 1
    print(f"[coverage] OK ({len(cases(ROOT))} case(s), "
          f"{len({**CAPABILITY, **F32_CAPABILITY})} Cortex-M cell(s), "
          f"{len({**SOC_FACE['capabilities'], **SOC_FACE['i8']})} SoC cell(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
