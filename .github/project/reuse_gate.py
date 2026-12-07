#!/usr/bin/env python3
"""The reuse account (R/M/N) is computed from a requirement manifest, never typed.

ADR-012 says the first deliverable of any new requirement is a **reuse account** --
how much of what
it needs is already in the tree -- and that the account must be recomputed by a
gate, because the
intuition it replaces was wrong by more than a factor of two (30% guessed versus
73% measured for M8).

A ledger that a human fills in is a wish. So a manifest here contains **no classif
ications**: each
capability unit names facts about the tree, and the gate reads them at the manifes
t's `basis` commit
and again in the worktree:

  artifact probe fails   -> the carrier of the capability does not exist  -> N (m
ust be built)
  artifact ok, target fails -> the carrier exists, the requirement does not -> M
(exists, needs change)
  everything holds       -> R (exists, unchanged)

The rate then falls out of counting: `(R+M)/(R+M+N)`.

What is *not* mechanical, and is therefore one visible word per probe: whether a
probe is the
`artifact` (the thing must already be there) or the `target` (the thing must alre
ady hold). That is
where §13.3's judgement lives -- "an existing reader gaining an arm" is M, "a tabl
e gaining a column
nobody has authored" is N -- and pretending the tree can decide it would be the sa
me wish in a
different costume. The gate's contribution is that the judgement cannot be *wrong
about the tree*: a
unit called M whose carrier is absent is reported N, and the recorded expectation
goes red.

Two readings, on purpose. `basis` is history and reproduces the account the plan
recorded before the
work started (M8: R 7 / M 4 / N 4 -> 46.7% / 73.3% / 26.7%). `worktree` is today
and is what makes
this a living gate: delete a capability and its unit stops being R. In a shallow c
lone the basis is
absent, so that reading is skipped by name rather than silently passing.

ADR-012 说任何新需求的第一个交付物是**复用账**（R/M/N），且必须由门禁复算——因为
它要替代的
直觉错了一倍多（M8 猜 30%、实测 73%）。人手填的账是愿望。所以这里的清单**不含归类
**：
每个能力单元只声明关于树的事实，门禁在 `basis` 提交上读一遍、在工作树上再读一遍：
artifact 探针不过 = 载体不存在 = N；artifact 过而 target 不过 = 载体在、要求没满足
= M；全过 = R。
复用率由计数得出：`(R+M)/(R+M+N)`。

**不**机械、因而每个探针上占一个可见词的东西：这个探针是 `artifact`（载体必须已在
）还是
`target`（要求必须已成立）。§13.3 的判断就住在那里——"既有读取器多一条臂"是 M，
"一张表多一列、而那一列没人写过"是 N——声称树能自己决定它，只是换个包装的同一个
愿望。
门禁的贡献是：这个判断**不可能关于树说错**——自称 M 而载体不存在的单元会被报成 N，
记录的期望值当场变红。

两个读数是有意的：`basis` 复现计划在动工前记下的账（M8：R 7 / M 4 / N 4 →
46.7% / 73.3% / 26.7%）；`worktree` 是今天，也是本门禁活着的原因——删掉一件能力，
它的单元就不再是 R。浅克隆里没有 basis，那就**按名字跳过**并说出来，而不是静默通过。

Usage:
    python3 .github/project/reuse_gate.py                     # every manifest
    python3 .github/project/reuse_gate.py --verbose           # per-unit evidence
    python3 .github/project/reuse_gate.py --manifest PATH     # one manifest
    python3 .github/project/reuse_gate.py --selftest          # prove each rule can fail
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REUSE_DIR = Path(__file__).resolve().parent / "qa" / "reuse"

R, M, N = "R", "M", "N"


def git_show(commit: str, path: str) -> str | None:
    """The text of `path` at `commit`, or None when it was not there.

    返回 `commit` 上的文件内容；不在那个提交里就返回 None（"不存在"与"读不到"必须分
    得开，
    否则浅克隆会把一整排单元误判成 N）。
    """
    result = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{commit}:{path}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout


def worktree_text(path: str) -> str | None:
    candidate = ROOT / path
    if not candidate.is_file():
        return None
    return candidate.read_text(encoding="utf-8", errors="replace")


def has_commit(commit: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def probe_holds(probe: dict, text: str | None) -> bool:
    """One probe against one file's text. Absent file = nothing holds."""
    if text is None:
        return False
    test = probe.get("test", "exists")
    if test == "exists":
        return True
    if test == "has":
        return probe["has"] in text
    if test == "count":
        found = len(re.findall(probe["matching"], text, re.M))
        if "equals" in probe:
            return found == probe["equals"]
        return found >= probe.get("at_least", 1)
    if test == "json_length":
        try:
            document = json.loads(text)
        except json.JSONDecodeError:
            return False
        node = document
        for step in probe["path"].split("."):
            if not isinstance(node, dict) or step not in node:
                return False
            node = node[step]
        if not isinstance(node, list):
            return False
        if "equals" in probe:
            return len(node) == probe["equals"]
        return len(node) >= probe.get("at_least", 1)
    raise ValueError(f"unknown probe test {test!r}")


def matrix_cell(matrix: str, op: str, dtype: str, quant: str, tier: str) -> str:
    """Resolve one (op,dtype,quant,tier) cell against `matrix.yml`'s text.

    Returns "declared" / "pair-only" / "absent". Text rather than YAML on purpose
    -- the gate then
    runs anywhere the tree is, with no parser to disagree with the one `census_gat
    e` uses.

    按文本解析而不是 YAML：门禁因此不需要解析器，也就不会和 `census_gate` 用的那个
    分歧。
    """
    lines = matrix.splitlines()
    block: list[str] | None = None
    for index, line in enumerate(lines):
        if re.match(rf"^  {re.escape(op)}:\s*$", line):
            block = []
            for follow in lines[index + 1 :]:
                if follow.strip() and not follow.startswith("    "):
                    break
                block.append(follow)
            break
    if block is None:
        return "absent"

    pairs: list[str] = []
    tiers: dict[str, str] = {}
    in_tiers = False
    for line in block:
        stripped = line.strip()
        if stripped.startswith("#") or not stripped:
            continue
        if stripped.startswith("dtype_quant:"):
            pairs = re.findall(r"\[\s*([a-z0-9_]+)\s*,\s*([a-z0-9_]+)\s*\]", stripped)
            in_tiers = False
            continue
        if stripped.startswith("tiers:"):
            in_tiers = True
            continue
        if in_tiers:
            entry = re.match(r"^([a-z0-9_]+):\s*(.*)$", stripped)
            if entry:
                tiers[entry.group(1)] = entry.group(2)
            continue
        if re.match(r"^[a-z0-9_]+:\s*\[", stripped):
            in_tiers = False
    if [dtype, quant] not in [[a, b] for a, b in pairs]:
        return "absent"
    if tier not in tiers:
        return "pair-only"
    return "declared"


def classify(units: list[dict], reader) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Per-unit class at one reading, plus the evidence lines that produced it."""
    classes: dict[str, str] = {}
    evidence: dict[str, list[str]] = {}
    for unit in units:
        lines: list[str] = []
        kind = unit.get("kind", "probe")
        if kind == "cell":
            matrix = reader("src/kernel/matrix.yml") or ""
            census = reader(".github/project/census.json") or ""
            key = f"{unit['op']}/{unit['dtype']}/{unit['quant']}/{unit['tier']}"
            declaration = matrix_cell(matrix, unit["op"], unit["dtype"], unit["quant"], unit["tier"])
            judged = f'"{key}"' in census
            if judged:
                verdict = R
                lines.append(f"{key}: judged by a census cell")
            elif declaration == "declared":
                verdict = M
                lines.append(f"{key}: matrix declares the tier, no census cell")
            elif declaration == "pair-only":
                verdict = N
                lines.append(f"{key}: matrix declares the pair, not this tier")
            else:
                verdict = N
                lines.append(f"{key}: matrix does not declare the pair")
        else:
            missing_artifact = False
            failed_target = False
            for probe in unit["probes"]:
                held = probe_holds(probe, reader(probe["file"]))
                weight = probe.get("weight", "artifact")
                if held:
                    lines.append(f"ok   {weight:8} {probe['file']}")
                    continue
                lines.append(f"MISS {weight:8} {probe['file']}  {probe.get('says', '')}")
                if weight == "artifact":
                    missing_artifact = True
                else:
                    failed_target = True
            if missing_artifact:
                verdict = N
            elif failed_target:
                verdict = M
            else:
                verdict = R
        classes[unit["id"]] = verdict
        evidence[unit["id"]] = lines
    return classes, evidence


def rate_of(classes: dict[str, str]) -> dict[str, object]:
    counts = {R: 0, M: 0, N: 0}
    for verdict in classes.values():
        counts[verdict] += 1
    total = len(classes) or 1
    return {
        R: counts[R],
        M: counts[M],
        N: counts[N],
        "pure": f"{100.0 * counts[R] / total:.1f}",
        "with_change": f"{100.0 * (counts[R] + counts[M]) / total:.1f}",
        "new": f"{100.0 * counts[N] / total:.1f}",
    }


def check_manifest(document: dict, verbose: bool) -> list[str]:
    problems: list[str] = []
    name = document.get("id", "<unnamed>")
    units = document.get("units", [])
    if not units:
        return [f"{name}: no units"]
    seen: set[str] = set()
    for unit in units:
        if unit["id"] in seen:
            problems.append(f"{name}: duplicate unit id {unit['id']!r}")
        seen.add(unit["id"])
        if unit.get("kind", "probe") == "probe" and not unit.get("probes"):
            problems.append(f"{name}/{unit['id']}: no probes, so nothing is checkable")
        for probe in unit.get("probes", []):
            if probe.get("weight", "artifact") not in ("artifact", "target"):
                problems.append(f"{name}/{unit['id']}: weight must be artifact or target")

    expected = document.get("expect", {})
    basis = document.get("basis")
    readings: list[tuple[str, dict]] = []

    if basis and has_commit(basis):
        classes, evidence = classify(units, lambda path: git_show(basis, path))
        readings.append((f"@ {basis}", rate_of(classes)))
        if verbose:
            for unit in units:
                print(f"[reuse]   {unit['id']} {classes[unit['id']]}  {unit.get('what', '')}")
                for line in evidence[unit["id"]]:
                    print(f"[reuse]      {line}")
    elif basis:
        print(f"[reuse] basis {basis} is not in this checkout (shallow clone?) -- that reading is")
        print("[reuse]   skipped by name, not passed: the worktree reading below is still checked")

    classes, evidence = classify(units, worktree_text)
    readings.append(("@ worktree", rate_of(classes)))
    if verbose:
        for unit in units:
            print(f"[reuse]   {unit['id']} {classes[unit['id']]}  {unit.get('what', '')}")
            for line in evidence[unit["id"]]:
                print(f"[reuse]      {line}")

    for label, measured in readings:
        key = "basis" if label.startswith("@ 5") or label == f"@ {basis}" else "worktree"
        want = expected.get(key)
        if want is None:
            continue
        print(
            f"[reuse] {name} {label}: R {measured[R]} M {measured[M]} N {measured[N]}"
            f"  |  pure {measured['pure']}%  with small change {measured['with_change']}%"
            f"  new {measured['new']}%"
        )
        for field in (R, M, N, "pure", "with_change", "new"):
            if field in want and want[field] != measured[field]:
                problems.append(
                    f"{name} {label}: {field} is {measured[field]}, the manifest records {want[field]}"
                )

    if len(readings) == 2 and not problems:
        print(
            f"[reuse] OK ({len(units)} unit(s); the account is counted, and the recorded"
            " reading still holds)"
        )
    elif not problems:
        print(f"[reuse] OK ({len(units)} unit(s); worktree reading only)")
    return problems


def selftest() -> int:
    """Prove the three outcomes and the expectation check can each fail.

    自检要能证明四种结局都会发生：全复用 100%、缺 target → M、缺载体 → N，
    以及"账记错了"必须红。
    """
    cases: list[tuple[str, dict, bool]] = []

    all_reuse = {
        "id": "selftest-all-reuse",
        "basis": None,
        "expect": {"worktree": {R: 1, M: 0, N: 0, "pure": "100.0", "with_change": "100.0", "new": "0.0"}},
        "units": [
            {
                "id": "u1",
                "what": "something that is already here",
                "probes": [{"weight": "artifact", "file": "package.json"}],
            }
        ],
    }
    cases.append(("all reused -> 100%", all_reuse, True))

    missing_target = json.loads(json.dumps(all_reuse))
    missing_target["id"] = "selftest-needs-change"
    missing_target["expect"]["worktree"] = {R: 0, M: 1, N: 0, "pure": "0.0", "with_change": "100.0", "new": "0.0"}
    missing_target["units"][0]["probes"].append(
        {"weight": "target", "file": "package.json", "test": "has", "has": "this string is not in package.json"}
    )
    cases.append(("carrier there, requirement not -> M", missing_target, True))

    missing_carrier = json.loads(json.dumps(all_reuse))
    missing_carrier["id"] = "selftest-missing-cell"
    missing_carrier["expect"]["worktree"] = {R: 0, M: 0, N: 1, "pure": "0.0", "with_change": "0.0", "new": "100.0"}
    missing_carrier["units"] = [
        {
            "id": "u1",
            "what": "a capability nobody built",
            "probes": [{"weight": "artifact", "file": "no/such/file/exists.here"}],
        }
    ]
    cases.append(("carrier absent -> N, and the cell that is missing is named", missing_carrier, True))

    wrong_expectation = json.loads(json.dumps(all_reuse))
    wrong_expectation["id"] = "selftest-wrong-expectation"
    wrong_expectation["expect"]["worktree"] = {R: 3, M: 4, N: 5, "pure": "25.0", "with_change": "58.3", "new": "41.7"}
    cases.append(("a ledger that records the wrong number -> red", wrong_expectation, False))

    failures = 0
    for label, document, should_pass in cases:
        problems = check_manifest(document, verbose=False)
        passed = not problems
        if passed != should_pass:
            failures += 1
            print(f"[reuse:selftest] FAIL {label}: expected {'pass' if should_pass else 'red'}")
        else:
            print(f"[reuse:selftest] ok   {label}")

    if failures:
        print(f"[reuse:selftest] {failures} case(s) did not behave")
        return 1
    print(f"[reuse:selftest] OK ({len(cases)} case(s): a rate that is counted, and a rate that is wrong)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Recompute the reuse account from a manifest.")
    parser.add_argument("--manifest", default=None, help="one manifest instead of every manifest")
    parser.add_argument("--verbose", action="store_true", help="print the evidence behind each unit")
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    args = parser.parse_args(argv[1:])

    if args.selftest:
        return selftest()

    if args.manifest:
        manifests = [Path(args.manifest)]
    else:
        manifests = sorted(REUSE_DIR.glob("*.json"))
    if not manifests:
        print(f"[reuse] no manifest under {REUSE_DIR.relative_to(ROOT)}")
        return 1

    problems: list[str] = []
    for path in manifests:
        document = json.loads(path.read_text(encoding="utf-8"))
        problems.extend(check_manifest(document, args.verbose))

    if problems:
        for problem in problems:
            print(f"[reuse] FAIL {problem}")
        print(f"[reuse] {len(problems)} problem(s): the account no longer matches the tree")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
