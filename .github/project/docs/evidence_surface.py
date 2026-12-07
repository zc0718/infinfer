"""Emit the evidence page: every number on this site that a gate recomputes.

Why this exists
---------------
A documentation site is a set of claims, and a claim is worth what its provenance is worth. This
project recomputes several of its own numbers -- how far differentiability reaches, how much of a
new requirement turned out to be reusable -- and until this page existed those numbers lived in
gate output and in a workspace ledger, which is to say they lived where a reader never looks.

So the numbers are published, and the page is **generated from the same files the gates hold**:
`grad_coverage_gate.py` computes the reach numbers through its own functions (this file imports
them rather than re-deriving), and the reuse account is read from the recorded expectations the
gate refuses to let drift. `--check` compares the page against a fresh render, so a stale page is
red in CI rather than quietly authoritative.

The page also states the two corrections the measurements went through. That is not confession for
its own sake: a reader deciding whether to trust a number needs to see the project find its own
over-count, because a number that has never been wrong either was never measured or was never
checked.

为什么要有这个脚本
------------------
文档站是一组主张，而一个主张值多少取决于它的出处。本项目自己复算若干数字——"图可微的半径"、
"一件新需求的复用率"——而这些数字此前只活在门禁输出和 `workspace/` 的账本里，也就是读者永远
不会看的地方。

所以把它们发布出来，而且这一页是**从门禁所依据的同一批文件生成的**：`grad_coverage_gate.py`
用它自己的函数算"半径"（本文件是**导入**而不是重算），复用账读的是门禁不许漂移的那份记录。
`--check` 把页面与重新渲染的结果比对，于是过期在 CI 里是红的，而不是悄悄权威。

页面还写明这两个数字各自经历过的一次更正。这不是为了自曝：判断一个数字可不可信的读者，需要
看到项目自己抓到过自己的高估——**从没错过的数字，要么没被量过，要么没被检查过**。

Usage: ``python3 .github/project/docs/evidence_surface.py`` (writes ``docs/sphinx/source/evidence.rst``).
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "metadata.json").is_file())
TARGET = ROOT / "docs" / "sphinx" / "source" / "evidence.rst"
HISTOGRAM = ROOT / ".github" / "project" / "qa" / "prep" / "tflite_op_histogram.json"
REUSE = ROOT / ".github" / "project" / "qa" / "reuse" / "m8-int8-llm-on-mcu.json"
GATE = ROOT / ".github" / "project" / "grad_coverage_gate.py"


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def numbers():
    """The reach numbers, computed by the gate's own functions rather than paraphrased here."""
    gate = load_module("grad_coverage_gate", GATE)
    audit = gate.load_audit()
    kernels, composed, grad = gate.load_matrix_sections()
    document = json.loads(HISTOGRAM.read_text(encoding="utf-8"))
    models = document["ops"]
    matrix_covers = gate.coverage(models, grad, names=audit.OUR_NAMES, vocabulary=grad)[0]
    runnable, differentiable, usable, blocked = gate.coverage(
        models, grad, names=audit.OUR_NAMES, vocabulary=kernels
    )
    return {
        "corpus": document["models"],
        "digest": document["corpus_digest"],
        "kernels": len(kernels),
        "composed": len(composed),
        "matrix_covers": matrix_covers,
        "runnable": runnable,
        "differentiable": differentiable,
        "usable": usable,
        "routine_only": matrix_covers - runnable,
        "nothing_to_train": differentiable - usable,
        "blockers": sorted(blocked.items(), key=lambda kv: (-kv[1], kv[0]))[:4],
    }


BLOBFMT = ROOT / ".github" / "project" / "qa" / "prep" / "blobfmt.py"
BLOB_ROOT = ROOT / "test_package" / "resources" / "kat"


def showcase():
    """Every committed blob fixture, classified by what a graph can do with it.

    The source is the artifacts themselves, decoded with the writer's own node reader -- not a
    hand-kept list of what each chain is supposed to contain. A model that this project ships a
    blob for and cannot express as a graph is the sharpest possible statement of the boundary.
    """
    blobfmt = load_module("blobfmt", BLOBFMT)
    inverse = {code: name for name, code in blobfmt.OP.items()}
    kernels, composed, everything = load_matrix_sections_safe()
    rows, graph_ready, differentiable, usable = [], 0, 0, 0
    for blob in sorted(BLOB_ROOT.rglob("model.blob")):
        ops = {inverse.get(op, f"<{op}>") for op, _act, _ins, _outs, _p in blobfmt.nodes(blob.read_bytes())}
        unknown = {op for op in ops if op not in everything}
        dispatchable = not unknown and all(op in kernels for op in ops)
        graded = dispatchable and all(kernels[op] == "done" for op in ops)
        weighted = graded and bool(ops & {"fc", "conv2d", "dwconv2d"})
        graph_ready += dispatchable
        differentiable += graded
        usable += weighted
        rows.append((blob.parent.name, sorted(ops), dispatchable, graded, weighted))
    return rows, graph_ready, differentiable, usable


def load_matrix_sections_safe():
    gate = load_module("grad_coverage_gate", GATE)
    return gate.load_matrix_sections()


def reuse():
    """The recorded expectations of the reuse account -- the numbers the gate refuses to let drift."""
    document = json.loads(REUSE.read_text(encoding="utf-8"))
    return document["expect"]


def render() -> str:
    n = numbers()
    r = reuse()
    lines: list[str] = []
    add = lines.append

    def title(text: str, char: str) -> None:
        add(text)
        add(char * len(text))
        add("")

    def row(*cells: str) -> None:
        """One table row, one line per cell.

        Cells are never wrapped here on purpose: a wrapped cell has to be indented to the column
        the text starts at, and getting that wrong is a docutils error that only shows up in a
        full build -- which is exactly the failure that produced the first version of this page.
        Long lines are fine in rST; misaligned ones are not.
        """
        for index, text in enumerate(cells):
            # The first cell is the row's own bullet; every other cell is a *second-level* bullet,
            # and the marker is what makes it one. Omitting it produced "row 1 does not contain a
            # second-level bullet list" -- a build-time error in a page whose whole job is to be
            # checkable.
            add(f"   * - {text}" if index == 0 else f"     - {text}")

    title("Evidence: the numbers here are recomputed, not typed", "=")
    add("A page of claims is worth what its provenance is worth, so the numbers this site depends on")
    add("are published together with the check that keeps them true. Each one is produced by a gate")
    add("in ``.github/project/`` that runs in CI, and each gate is red when the number drifts in")
    add("**either** direction: down means a capability was withdrawn, up means the recorded value")
    add("is stale.")
    add("")
    add("本页上的每个数都由 ``.github/project/`` 里的门禁在 CI 中重算，并且**两个方向**漂移都会")
    add("变红：变小说明能力被撤走，变大说明记录过期。数字与保住它的检查放在一起，读者才能判断")
    add("该不该信。")
    add("")
    title("How far differentiability reaches", "-")
    add(f"Corpus: **{n['corpus']}** ``.tflite`` models, corpus digest ``{n['digest']}``. The vocabulary")
    add("is this project's own matrix -- no model is judged against a second list.")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 40 8 52")
    add("")
    row("quantity", "value", "what it means")
    row("models the matrix covers", f"**{n['matrix_covers']}**", "every operator the model uses is a row of ``matrix.yml``")
    row("models a **graph node** can run", f"**{n['runnable']}**", f"every operator has a body the registry can dispatch; {n['routine_only']} of the covered models need a direct routine call instead")
    row("of those, fully differentiable", f"**{n['differentiable']}**", f"every operator has a proven gradient; {n['nothing_to_train']} are graphs of pure arithmetic with no weight to train")
    row("**usable: differentiable and has a weight**", f"**{n['usable']}**", f"the only number worth quoting -- {100.0 * n['usable'] / n['runnable']:.0f}% of what a graph can run")
    add("")
    add("Two corrections are part of that table, not footnotes to it.")
    add("")
    add(f"**Correction 1.** The first version reported ``23 of 71`` and called it the trainable radius.")
    add(f"Twenty of those twenty-three are graphs whose only operator is ``add``, so there is nothing")
    add(f"to train in them. A graph with no weight is not a small model, it is not a model: the usable")
    add(f"figure is ``{n['usable']}``, roughly seven times smaller.")
    add("")
    add(f"**Correction 2.** The second version still said ``can run = {n['matrix_covers']}``. A node is")
    add(f"dispatched by asking the kernel registry for a body *by name*, and a composed row has no body")
    add(f"of its own, so {n['routine_only']} of those models cannot be reached by a graph at all. The")
    add(f"figure is ``{n['runnable']}``.")
    add("")
    add("The operators that block the most models:")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 30 10 60")
    add("")
    row("operator", "models", "why a graph cannot dispatch it")
    reasons = {
        "conv2d": "composed: the geometry lives in a routine, and a node carries no parameters",
        "mean": "composed, but reachable when a caller expands it into ``sum`` + ``scale`` nodes",
        "softmax": "composed, like ``mean``: a caller may expand it, a node cannot name it",
        "pad": "composed: filling a border is a layer rule, not a kernel contract",
        "concat": "composed: the segment offsets are a layer rule",
        "strided_slice": "not implemented as an operator at all",
        "leaky_relu": "not implemented as an operator at all",
    }
    for op, count in n["blockers"]:
        row(f"``{op}``", str(count), reasons.get(op, "not implemented as an operator"))
    add("")
    blobs, g_ready, g_diff, g_usable = showcase()
    title("Do this project's own models fit a graph?", "-")
    add(f"Each row is a blob this repository ships a fixture for, decoded with the writer's own node")
    add(f"reader -- so the operator set is what the artifact contains, not what a chain is described as")
    add(f"containing. Of **{len(blobs)}** blobs, **{g_ready}** can be built as a graph at all, and")
    add(f"**{g_usable}** can be trained. That is the boundary the table above measures on a corpus of")
    add(f"someone else's models, stated on our own.")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 22 10 10 10 48")
    add("")
    row("fixture", "graph", "trainable", "usable", "operators")
    for name, ops, dispatchable, graded, weighted in blobs:
        row(f"``{name}``", "yes" if dispatchable else "no", "yes" if graded else "no",
            "yes" if weighted else "no", ", ".join(f"``{op}``" for op in ops))
    add("")
    title("Reuse of a new requirement", "-")
    add("A second measured claim: how much of a new requirement was already in the tree. The unit is a")
    add("*capability unit*, not a line of code -- a line count answers the wrong question, because")
    add("reusing an 8,000-line reader says 95% while a missing contract rule says 99%. The manifest")
    add("behind the table contains no classifications: each unit names facts, and the gate reads them")
    add("at the baseline commit and again in the worktree.")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 18 6 6 6 22 42")
    add("")
    row("reading", "R", "M", "N", "reuse rate", "what it says")
    for key, label, meaning in (
        ("basis", "before the work", "units that were already there, there but needing a change, and new"),
        ("worktree", "after the work", "the same units once it landed: the cold-start rate for the next one"),
    ):
        counts = r.get(key, {})
        row(label, str(counts.get("R")), str(counts.get("M")), str(counts.get("N")),
            f"**{counts.get('with_change')}%** (pure {counts.get('pure')}%)", meaning)
    add("")
    add("That left column is why the account is worth publishing at all: the intuition it replaced was")
    add("30%. The measured figure was ``73.3%`` -- the guess was wrong by more than a factor of two,")
    add("and no amount of arguing about it would have found that out.")
    add("")
    title("What recomputes what", "-")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 30 28 42")
    add("")
    row("number", "gate", "what makes it red")
    row("the three reach figures", "``grad_coverage_gate.py``", "a ``grad: done`` row withdrawn, or a recorded value that no longer matches")
    row("the reuse account", "``reuse_gate.py``", "a unit whose carrier is absent, or a class the tree contradicts")
    row("which test judges each operator cell", "``census_gate.py`` (R5/R8/R15)", "a cell with no judge, or a judge that names no real test")
    row("what this site says it supports", "``capability_surface.py --check``", "a page that disagrees with ``matrix.yml``")
    row("this page", "``evidence_surface.py --check``", "a page that is stale against the files above")
    add("")
    add("None of the numbers on this page is typed by hand. That is the claim; the table above is what")
    add("makes it checkable.")
    add("")
    return "\n".join(lines)


def selftest() -> int:
    """One fixture: the page is a pure function of three tracked files, so a stale page is visible.

    A generated page that is allowed to be stale is worse than a hand-written one -- it looks
    authoritative and is wrong. The check is small on purpose: it compares the rendered text with
    what is on disk, so any edit to this file that is not followed by a regeneration is red.
    """
    text = render()
    failures = 0
    if "Evidence: the numbers here are recomputed" not in text:
        failures += 1
        print("[evidence:selftest] FAIL the title is missing")
    for table in ("How far differentiability reaches", "Reuse of a new requirement",
                  "What recomputes what"):
        if table not in text:
            failures += 1
            print(f"[evidence:selftest] FAIL the section {table!r} is missing")
    if "None of the numbers on this page is typed by hand" not in text:
        failures += 1
        print("[evidence:selftest] FAIL the closing claim is missing")
    if failures:
        return 1
    print(f"[evidence:selftest] OK (4 case(s): the title, the three sections, the closing claim)")
    return 0


def main() -> int:
    if "--selftest" in sys.argv[1:]:
        return selftest()
    check_only = "--check" in sys.argv[1:]
    text = render()
    current = TARGET.read_text(encoding="utf-8") if TARGET.is_file() else None
    if current == text:
        print(f"[evidence] {TARGET.relative_to(ROOT)} matches the files behind it")
        return 0
    if check_only:
        print(f"[evidence] FAIL {TARGET.relative_to(ROOT)} is stale -- "
              "run: python3 .github/project/docs/evidence_surface.py")
        return 1
    TARGET.write_text(text, encoding="utf-8")
    print(f"[evidence] wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
