"""Emit the capability surface page from `src/kernel/matrix.yml`.

Why this exists
---------------
The library's support surface is a fact that already lives in ONE place (`matrix.yml`: every kernel
cell and every composed operator, with the tiers that implement them and the front-end ops they
answer to). A hand-written "what we support" page is a second copy of that fact, and second copies
drift. So the page is generated, and the generator is the only thing that reads the matrix for
documentation purposes.

That also settles a process question: the documentation surface is the **requirement intake**. A
capability that is not on this page is not owed to a customer, and a capability that is on it is —
so "what should the backend do next" is answered by reading this page, not by asking anyone.

为什么要有这个脚本
------------------
本库的支持面是一个**已经只存在于一处**的事实（`matrix.yml`：每个内核格、每个组合算子，以及它们
落在哪些档位、对应哪些前端算子）。手写一份"我们支持什么"等于把这个事实抄第二遍，而副本会漂。
所以这一页是生成的，这个脚本是文档侧唯一读矩阵的地方。

它同时定下一件流程上的事：**文档面就是需求入口**。不在这页上的能力不欠客户，在这页上的就欠——
于是"后端下一步做什么"由读这一页回答，而不是由谁临场裁定。

Usage: ``python3 .github/project/docs/capability_surface.py`` (writes ``docs/sphinx/source/evidence/capability.rst``).
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - the message is the point
    sys.exit(".github/project/docs/capability_surface.py needs PyYAML (pip install pyyaml)")

# Walk up to the marker rather than counting parents: the generator moved out of `docs/` into the
# project tooling tier so that the published tree carries no measurement scripts, and a parent
# count would have broken silently on the way.
#
# 走到标记文件而不是数父目录：生成器为了"已发布的树里不带测量脚本"从 `docs/` 搬进了项目工具层，
# 而数父目录的写法会在搬家时静默坏掉。
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "metadata.json").is_file())
MATRIX = ROOT / "src" / "kernel" / "matrix.yml"
# The vocabulary is the matrix header's own list (`dtype tokens:` / `quant tokens:`), repeated here as
# data because this file has to refuse a token the generators could not build.
#
# 词表就是矩阵头部自己列的那份（`dtype tokens:` / `quant tokens:`），在这里作为数据重复一遍，
# 因为本文件必须拒绝一个"生成器造不出来"的 token。
DTYPES = ("fp32", "int8", "int16", "u8", "i32", "fp16", "bf16")
QUANTS = ("none", "tensor", "channel")
CENSUS = ROOT / ".github" / "project" / "census.json"
TARGET = ROOT / "docs" / "sphinx" / "source" / "evidence" / "capability.rst"

TIERS = ("scalar", "autovec", "x86", "arm_neon", "arm_m", "rvv", "vendor")
MARK = {"done": "✅", "todo": "…", "na": "—"}


def neutral(text: str) -> str:
    """Public display name: internal matrix/claim ids stay untouched."""
    text = str(text)
    text = text.replace("minimind_q8", "int8_decoder_graph")
    text = text.replace("minimindq8", "int8_decoder_chain")
    text = re.sub(r"minimind[_ -]?3?", "decoder", text, flags=re.IGNORECASE)
    text = re.sub(r"qwen", "decoder", text, flags=re.IGNORECASE)
    return text


def load_support() -> tuple[dict, dict]:
    matrix = yaml.safe_load(MATRIX.read_text(encoding="utf-8"))
    census = json.loads(CENSUS.read_text(encoding="utf-8"))
    cells = census["cells"] if isinstance(census, dict) and "cells" in census else census
    return matrix, cells


def evidence(kernel: str, dtype: str, quant: str, cells: dict) -> str:
    """The test ids that judge one kernel cell across its tiers, or an explicit gap.

    Census keys are four-part (`kernel/dtype/quant/tier`), while the matrix row
    names only the first three; matching the old two-part spelling silently
    hid every test behind **no test named yet**.
    """
    matches = []
    for tier in TIERS:
        names = cells.get(f"{kernel}/{dtype}/{quant}/{tier}") or []
        for name in names:
            matches.append(f"{tier}: ``{name}``")
    if not matches:
        return "**no test named yet**"
    return "; ".join(matches)


def _onnx_names(items) -> list:
    """The ONNX op spellings a row claims, whatever extra conditions it carries."""
    names = []
    for item in items or []:
        names.append(item.get("op", "?") if isinstance(item, dict) else str(item))
    return names


def render() -> str:
    matrix, cells = load_support()
    lines: list[str] = []
    add = lines.append

    def row(*cells_text):
        """Append one list-table row: first cell ``* -``, the rest ``  -``."""
        add(f"   * - {cells_text[0]}")
        for cell in cells_text[1:]:
            add(f"     - {cell}")


    add("Capability surface (generated)")
    add("===============================")
    add("")
    add(".. admonition:: Scope of this page")
    add("")
    add("   **Answers:** which kernel cells, composed operators and differentiability rows this")
    add("   library declares, and which test judges each cell.")
    add("   **Not here:** how to call an operator, what it costs, or task walk-throughs; those live")
    add("   in the guides and in :doc:`performance`.")
    add("")
    add(".. warning::")
    add("")
    add("   Generated by ``.github/project/docs/capability_surface.py`` from ``src/kernel/matrix.yml``. Edit the")
    add("   matrix, not this page -- a second copy of the surface is a copy that drifts.")
    add("")
    add("   This page is the **requirement intake**: what is here is owed, what is not here is not.")
    add("")
    add("Kernel cells")
    add("------------")
    add("")
    add("Legend: ✅ implemented and judged by the named test, … declared but not implemented,")
    add("— not offered at that tier (with the reason in the matrix).")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 12 10 6 7 5 7 6 5 6 10 12 14")
    add("")
    row("kernel", "dtype / quant", *TIERS, "TFLite op", "ONNX op", "judged by")
    add("")
    for name, entry in sorted((matrix.get("kernels") or {}).items()):
        tiers = entry.get("tiers") or {}
        for dtype, quant in entry.get("dtype_quant") or []:
            values = [f"``{name}``", f"{dtype} / {quant}"]
            for tier in TIERS:
                state = tiers.get(tier, "—")
                # A tier may carry one status for all its cells, or a map keyed `dtype/quant` when
                # the cells of one kernel differ per dtype. Both spellings are legal in the matrix.
                #
                # 一个档位可以对所有格共用同一个状态，也可以按 `dtype/quant` 分别给出——矩阵里两种
                # 写法都合法。
                if isinstance(state, dict):
                    state = state.get(f"{dtype}/{quant}", "—")
                values.append(MARK.get(state, state))
            values.extend([
                ", ".join(entry.get("tflite") or []) or "—",
                ", ".join(_onnx_names(entry.get("onnx"))) or "—",
                evidence(name, dtype, quant, cells),
            ])
            row(*values)
    add("")

    add("Composed operators")
    add("------------------")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 16 24 16 14 16 14")
    add("")
    row("operator", "composed from", "dtype / quant", "TFLite op", "ONNX op", "on-target chain")
    add("")
    for name, entry in sorted((matrix.get("composed") or {}).items()):
        tflite = ", ".join(entry.get("tflite") or []) or "—"
        onnx = ", ".join(
            item.get("op", "?") if isinstance(item, dict) else str(item) for item in (entry.get("onnx") or [])
        ) or "—"
        uses = ", ".join(f"``{u}``" for u in (entry.get("uses") or [])) or "—"
        # The pair the caller writes, which is the activation side; a filter may carry its own scheme
        # on top and the row's comment in the matrix says so.
        #
        # 调用方写下的那一对，也就是激活这一侧；滤波器可以另有自己的方案，矩阵里该行的注释写明了。
        pairs = ", ".join("/".join(str(token) for token in pair) for pair in (entry.get("dtype_quant") or []))
        row(f"``{name}``", uses, pairs or "—", tflite, onnx, entry.get("kat") or "—")
    add("")

    # The differentiability surface belongs on this page for the same reason the tiers do: the plan
    # promises three execution modes (`EVAL`/`GRAD`/`STEP`) and an invariant that a kernel without
    # a gradient says so, and until this section existed neither promise had a reader-facing
    # count. The numbers are derived, so the M6 work list cannot drift from the matrix.
    #
    # 可微面也要上这一页，理由和档位一样：计划承诺了三种执行模式（`EVAL`/`GRAD`/`STEP`）与
    # "没有梯度的内核必须显式声明"这条不变量，而在本节出现之前，这两个承诺都没有一个面向读者的
    # 计数。数字是推导出来的，所以 M6 的工作清单不可能与矩阵各说各话。
    graded = []
    for section, rows in (("kernel", matrix.get("kernels") or {}), ("composed", matrix.get("composed") or {})):
        for name, entry in sorted(rows.items()):
            graded.append((section, name, entry))
    counts = {token: sum(1 for _, _, e in graded if e.get("grad") == token) for token in ("done", "todo", "no-grad")}

    add("Differentiability")
    add("-----------------")
    add("")
    add("Legend: ``done`` names the test that pins the derivative, ``todo`` is work nobody has")
    add("started, ``no-grad`` is a written decision that the derivative is not this operator's job.")
    add("INV-9 applies to both surfaces: a row that does not provide a gradient says so, and one")
    add("that does names its evidence. ``todo`` is not a claim -- it is the size of the work left.")
    add("")
    add(f"**Now**: ``done`` {counts['done']} · ``todo`` {counts['todo']} · ``no-grad`` {counts['no-grad']}")
    add(f"({len(matrix.get('kernels') or {})} kernels + {len(matrix.get('composed') or {})} composed operators).")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 18 10 10 62")
    add("")
    row("operator", "surface", "grad", "evidence, or the reason there is none")
    add("")
    for section, name, entry in graded:
        token = entry.get("grad") or "—"
        if token == "done":
            detail = ", ".join(f"``{t}``" for t in (entry.get("grad_tests") or [])) or "—"
        elif token == "no-grad":
            # The matrix writes these in two languages; the first sentence is the decision itself.
            why = " ".join(str(entry.get("grad_why") or "").split())
            detail = (why.split(". ")[0] or "—")[:160]
        else:
            detail = "—"
        row(f"``{name}``", section, token, detail)
    add("")

    # Capabilities come last and are **checked**, not narrated: every kernel cell a row names must be
    # declared in the matrix and judged by a named test in the census, and every composed operator it
    # names must exist above. A row that names a cell nobody built is exactly the kind of claim this
    # page exists to make impossible, so the generator refuses instead of printing it.
    #
    # 能力排在最后，而且是**被校验**的，不是被叙述的：一行点名的每个内核格都必须在矩阵里声明、并且
    # 在普查里有具名测试，点名的每个组合算子都必须存在于上表。点名一个没人造过的格子，正是这一页
    # 存在就是为了让它不可能的声称——所以生成器是拒绝，而不是把它印出来。
    capabilities = matrix.get("capabilities") or {}
    if capabilities:
        add("Capabilities (derived)")
        add("----------------------")
        add("")
        add("Legend: a row here is a **question a reader asks**, not a cell this library builds. Each")
        add("one names the cells it stands on and the KAT that judges it end to end; the generator")
        add("refuses a row whose cells are undeclared or unjudged, so a capability cannot be claimed")
        add("ahead of the code under it.")
        add("")
        add(".. list-table::")
        add("   :header-rows: 1")
        add("   :widths: 12 32 24 16 16")
        add("")
        row("capability", "what it means", "kernel cells it stands on",
            "composed operators it uses", "judged end to end by")
        add("")
        for name, entry in sorted(capabilities.items()):
            what = " ".join(str(entry.get("what") or "").split())
            cells_named = []
            for item in entry.get("requires") or []:
                kernel, dtype, quant = (list(item) + [None, None, None])[:3]
                cells_named.append(f"``{kernel}`` {dtype}/{quant}")
            uses = ", ".join(f"``{u}``" for u in (entry.get("composed") or [])) or "—"
            row(f"``{name}``", what, "; ".join(cells_named) or "—", uses,
                f"``{entry.get('kat')}`` on the host and on the emulated targets")
        add("")

    # The training boundary is a policy statement, not per-operator data, so it is authored here
    # rather than derived from the matrix -- but it still lives in the generator, so the page has
    # one source like every other claim on it.
    #
    # 训练边界是一条**政策陈述**，不是逐算子数据，所以写在这里而不是从矩阵推导；但它仍然住在
    # 生成器里，于是这一页和它的其它主张一样只有一个来源。
    heading = "Training: what the reverse pass does and does not reach"
    add(heading)
    add("-" * len(heading))
    add("")
    add("``infr_graph_backward`` walks the **node table** once, from the last node to the first. Three")
    add("consequences follow, and they are limits of the design rather than items on a backlog --")
    add("reading them as \"not implemented yet\" would eventually produce a model that trains and is")
    add("silently wrong.")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 26 37 37")
    add("")
    add("   * - boundary")
    add("     - what it means")
    add("     - what it does not reach")
    # One line per cell: a wrapped cell has to be indented to its own text column, and a
    # misaligned one is a docutils error that only appears in a full documentation build.
    #
    # 每个格一行：折行的格必须缩进到它自己那一列，而缩进错了只会在完整的文档构建里报错。
    add("   * - **no backpropagation through time**")
    add("     - the reverse pass has no notion of a time index, so state carried across steps (an LSTM cell, a key/value cache) receives no gradient from the step before")
    add("     - fine-tuning the body of a stateful model; adapting a head that reads the state is unaffected, and that is the shape this library targets")
    add("   * - **no quantisation-aware training**")
    add("     - every reverse body is fp32; a quantised graph trains through boundary nodes with float activations")
    add("     - training an int8 graph in place. Inference is int8; training is not")
    add("   * - **operators a graph node cannot dispatch**")
    add("     - a node is dispatched by asking the kernel registry for a body by name, and a ``composed`` row has no body of its own")
    add("     - a graph containing ``conv2d``, ``mean``, ``softmax`` or any other composed row, unless the caller expands it into kernel nodes by hand")
    add("")
    add("``grad_coverage_gate.py`` measures the third row: it reports both what the matrix covers and")
    add("what a graph can actually run, because the difference between those two numbers is how a")
    add("claim of coverage becomes an overstatement.")
    add("")

    # What a segmentation head reaches, and what it does not. Three statements, each one measured
    # rather than projected: the chain is a committed fixture (`kat/seg_head`), the mask product is
    # upstream source that is not in the graph, and the acceleration column is a **cell
    # availability** statement, not a speed claim -- there is no silicon behind it.
    #
    # 分割头能到哪一步、以及到不了哪一步。三句话，每一句都是量出来的而不是推出来的：那条链是一份
    # 已提交的夹具（`kat/seg_head`），mask 乘法是一段不在图里的上游源码，加速那一列是**格子可用性**
    # 的陈述而不是速度主张——它背后没有硅。
    heading = "Segmentation heads: how far the library takes one"
    add(heading)
    add("-" * len(heading))
    add("")
    add("A segmentation head is a detection head plus a prototype branch, and the branch is a")
    add("``Conv -> ConvTranspose -> Conv`` chain whose result is a second graph output. All three")
    add("operators existed before the chain did; what the fixture proves is the **composition**,")
    add("because an operator can be right on its own and wrong once its output is another node's")
    add("input.")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 30 35 35")
    add("")
    add("   * - question")
    add("     - answer")
    add("     - evidence")
    add("   * - does the chain run?")
    add("     - yes, two declared outputs in the head's own order; both compared element for element")
    add("     - ``test_package/resources/kat/seg_head`` and ``GraphBlobSegHead``")
    add("   * - is the mask assembled?")
    add("     - no, and not by accident: the coefficient-by-prototype product lives in upstream's ``process_mask``, outside the graph")
    add("     - the ONNX export carries no ``MatMul``; the library answers the two tensors the way the exporter does")
    add("   * - does it accelerate on Cortex-A / RV64?")
    add("     - the convolution and the prototype branch do (``fc`` and ``add`` are ``done`` on both); the upsampling is ``copy``, which is ``memcpy``")
    add("     - the matrix's tier cells; ``copy`` declares ``scalar`` only because ``memcpy`` already takes the widest move the target has")
    add("   * - what stays scalar?")
    add("     - the activations (``sigmoid``, ``exp``, ``shift``, ``softmax_row``), and ``requant``")
    add("     - no tier claims a vector body for them; the first three would need a parity rule that does not exist yet")
    add("")
    add("The last two rows are the reason this page says \"accelerates\" and not \"fully vectorised\".")
    add("A reader who needs the whole chain in vector code has to read those rows before believing")
    add("otherwise.")
    add("")
    return "\n".join(lines)


def problems(matrix=None, cells=None) -> list:
    """Every capability row that names something that is not there, or not judged.

    每一个点名了"不存在"或"没被判过"的东西的能力行。"""
    if matrix is None or cells is None:
        matrix, cells = load_support()
    kernels = matrix.get("kernels") or {}
    composed = matrix.get("composed") or {}
    report = []
    # Every composed row must say which pairs it accepts, and in the vocabulary a kernel cell uses.
    # Leaving the field out made the page silent about the one thing §12.3 named as missing ("a
    # reader cannot tell from the page that attention is fp32 only"), and an invented token would
    # put a dtype on the page that no operator is instantiated for.
    #
    # 每个组合行都必须说明它接受哪些对，且用内核格同一套词表。把字段省掉，页面就对 §12.3 点名缺的
    # 那件事保持沉默（"读者无法从页面看出 attention 只有 fp32"）；而自造一个 token，会把一个没有
    # 任何算子实例化的 dtype 印到页面上。
    for name, entry in sorted(composed.items()):
        pairs = entry.get("dtype_quant")
        if not pairs:
            report.append(f"composed operator '{name}' declares no dtype_quant, so the page cannot "
                          "say which dtypes it serves")
            continue
        for pair in pairs:
            if len(list(pair)) != 2:
                report.append(f"composed operator '{name}' has a dtype_quant pair of {len(list(pair))} "
                              "tokens, not two")
                continue
            dtype, quant = list(pair)
            if dtype not in DTYPES:
                report.append(f"composed operator '{name}' names unknown dtype token '{dtype}'")
            if quant not in QUANTS:
                report.append(f"composed operator '{name}' names unknown quant token '{quant}'")
    for name, entry in sorted((matrix.get("capabilities") or {}).items()):
        if not entry.get("kat"):
            report.append(f"capability '{name}' names no KAT, so nothing judges it end to end")
        for item in entry.get("requires") or []:
            triple = list(item) + [None, None, None]
            kernel, dtype, quant = triple[0], triple[1], triple[2]
            row = kernels.get(kernel)
            if row is None:
                report.append(f"capability '{name}' requires kernel '{kernel}', which is not in the matrix")
                continue
            if [dtype, quant] not in [list(pair) for pair in (row.get("dtype_quant") or [])]:
                report.append(f"capability '{name}' requires '{kernel}' at {dtype}/{quant}, "
                              "which the kernel does not declare")
                continue
            if not cells.get(f"{kernel}/{dtype}/{quant}/scalar"):
                report.append(f"capability '{name}' requires '{kernel}' at {dtype}/{quant}, "
                              "which no test judges")
        for operator in entry.get("composed") or []:
            if operator not in composed:
                report.append(f"capability '{name}' uses composed operator '{operator}', "
                              "which is not in the matrix")
    return report


def selftest() -> int:
    """Prove the three refusals fire, and that a good row does not.

    证明三条拒绝都打得响，而一行好的不会被打。

    The fixture is deliberately tiny and in memory: a capability row is checked against the cells a
    matrix declares and the tests the census names, so both halves of each rule need a matrix that
    is wrong in exactly one way. A selftest that used the real matrix would only prove that today's
    tree happens to be consistent.

    夹具刻意小且在内存里：一行能力是对着"矩阵声明了哪些格"与"普查点名了哪些测试"校验的，所以每条
    规则的两半都需要一张只在**一处**错的矩阵。用真矩阵做自检只能证明今天的树恰好自洽。"""
    matrix = {
        "kernels": {
            "fc": {"dtype_quant": [["fp32", "none"]]},
            "dequantize": {"dtype_quant": [["int8", "tensor"]]},
        },
        "composed": {"rms_norm": {"dtype_quant": [["fp32", "none"]]}},
        "capabilities": {
            "good": {"what": "x", "requires": [["fc", "fp32", "none"]], "composed": ["rms_norm"],
                     "kat": "some_chain"},
        },
    }
    cells = {"fc/fp32/none/scalar": ["SomeTest/IsNamed"]}
    failures = []

    if problems(matrix, cells):
        failures.append("a capability whose cell exists and is judged was refused")
    if "SomeTest/IsNamed" not in evidence("fc", "fp32", "none", cells):
        failures.append("a four-part census key was not shown by the capability page")
    if "no test named yet" not in evidence("fc", "int8", "tensor", cells):
        failures.append("an unjudged kernel cell did not say no test named yet")

    undeclared = json.loads(json.dumps(matrix))
    undeclared["capabilities"]["good"]["requires"] = [["fc", "int8", "channel"]]
    if not any("does not declare" in p for p in problems(undeclared, cells)):
        failures.append("a pair the kernel does not declare was accepted")

    unjudged = json.loads(json.dumps(matrix))
    unjudged["capabilities"]["good"]["requires"] = [["dequantize", "int8", "tensor"]]
    if not any("no test judges" in p for p in problems(unjudged, cells)):
        failures.append("a cell that no test judges was accepted")

    ghost = json.loads(json.dumps(matrix))
    ghost["capabilities"]["good"]["composed"] = ["reshape"]
    if not any("not in the matrix" in p for p in problems(ghost, cells)):
        failures.append("a composed operator that does not exist was accepted")

    # The composed table's own rule: every row declares the pairs it accepts, in the kernel
    # vocabulary. Both halves are exercised, because "no field" and "a token nobody can build" fail
    # for different reasons and the second one is the one that would print a lie on the page.
    #
    # 组合表自己的规则：每行都声明它接受的对，且用内核词表。两半都要走到，因为"没有字段"与
    # "一个谁都造不出来的 token"错的原因不同，而后者正是会在页面上印出一句假话的那半。
    declared = json.loads(json.dumps(matrix))
    declared["composed"]["rms_norm"] = {"dtype_quant": [["fp32", "none"]]}
    if problems(declared, cells):
        failures.append("a composed row that does declare its pairs was refused")
    quiet = json.loads(json.dumps(matrix))
    quiet["composed"]["rms_norm"] = {}
    if not any("declares no dtype_quant" in p for p in problems(quiet, cells)):
        failures.append("a composed row with no dtype_quant was accepted")
    invented = json.loads(json.dumps(matrix))
    invented["composed"]["rms_norm"] = {"dtype_quant": [["float16", "none"]]}
    if not any("unknown dtype token" in p for p in problems(invented, cells)):
        failures.append("a dtype token outside the vocabulary was accepted")

    for line in failures:
        print(f"[capability:selftest] FAIL {line}")
    if failures:
        return 1
    print("[capability:selftest] OK (a judged row passes; an undeclared pair, an unjudged cell, a "
          "ghost operator, a composed row with no dtype_quant and an invented dtype token are "
          "each refused)")
    return 0


def main() -> int:
    if "--selftest" in sys.argv[1:]:
        return selftest()
    check_only = "--check" in sys.argv[1:]
    broken = problems()
    if broken:
        for line in broken:
            print(f"[capability] FAIL {line}")
        print("[capability] a capability may only name cells that exist and are judged by a test")
        return 1
    text = neutral(render())
    current = TARGET.read_text(encoding="utf-8") if TARGET.is_file() else None
    if current == text:
        print(f"[capability] {TARGET.relative_to(ROOT)} matches the matrix")
        return 0
    if check_only:
        # A generated page that is allowed to be stale is worse than a hand-written one: it looks
        # authoritative and is wrong. This mode is what keeps "the documentation surface is the
        # requirement intake" true rather than aspirational.
        #
        # 允许过期的生成页比手写的更糟：它看起来权威，却是错的。这个模式才是让「文档面就是需求
        # 入口」成立的东西，而不是让它停留在口号上。
        print(f"[capability] FAIL {TARGET.relative_to(ROOT)} does not match src/kernel/matrix.yml -- "
              "run: python3 .github/project/docs/capability_surface.py")
        return 1
    TARGET.write_text(text, encoding="utf-8")
    print(f"[capability] wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
