#!/usr/bin/env python3
"""B1-B4 -- the RAM budget table, reconciled with the sizes the tests actually use.

**Why this gate exists.** `P4.4` asked for a memory budget table and the entry sat deferred with
the trigger "when the per-target memory table lands, the gate reconciles it with the arena sizes
the tests use". A table alone would be a document: the failure mode is a number that was true when
it was typed and is not true now, in the one place an integrator looks before choosing a part. So
the table (`.github/project/budget.json`) carries the figures and this gate holds them to three
independent things:

  B1 shape: unique `(id, mode)` pairs, a known mode, the byte fields present.
  B2 evidence: every `evidence` name resolves to a test in `test_package/test` or a KAT chain the
     runner knows; and where the row names a KAT fixture, the fixture's manifest has to agree with
     the row -- the same bytes an image asserts on the target.
  B3 arithmetic: `persist == 4 x parameters` (the only thing that can round up is an alignment,
     and the legs are float-aligned), and a training row splits exactly into
     `activation + gradient + scratch`, while an inference row retains nothing.
  B4 pairs: each model has one `train` and one `eval` row, and the two agree on `parameters` and
     `activation_bytes` -- an inference figure that disagrees with the training figure for the
     same model is one of the two being wrong.

B1–B4 存在的理由：`P4.4` 要一张内存预算表，而那条目一直是 deferred，trigger 写着"表落地后，门
禁把它与测试实际用的 arena 尺寸对账"。只有一张表就是一份文档：失效模式是一个数字在写下时是真的、
现在不是了，而它恰好在集成方选型前要看的那一处。所以表（`.github/project/budget.json`）携带数字，
本门禁把它钉在三件独立的东西上：

  B1 形状：`(id, mode)` 唯一、mode 已知、字节字段齐全。
  B2 证据：每个 `evidence` 都能解析到 `test_package/test` 里的测试或运行器认识的 KAT 链；行里
     点了 KAT 夹具时，夹具的 manifest 必须与行一致——那就是目标上被断言的那批字节。
  B3 算术：`persist == 4 × parameters`（唯一可能向上取整的是对齐，而两条腿都是 float 对齐的），
     训练行恰好拆成 `activation + gradient + scratch`，推理行不保留任何东西。
  B4 配对：每个模型各有一条 `train` 与一条 `eval`，两者在 `parameters` 与 `activation_bytes` 上
     一致——同一模型的两个数字不一致，说明其中一个是错的。

Usage: ``python3 .github/project/budget_gate.py`` / ``--selftest``.
"""

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
TABLE = ROOT / ".github" / "project" / "budget.json"
TESTS = ROOT / "test_package" / "test"
KAT = ROOT / ".github" / "project" / "qa" / "kat"
FIXTURES = ROOT / "test_package" / "resources" / "kat"

# `TEST(Suite, Name)` / `TEST_F(...)` -- the same shape `census_gate` collects, re-implemented for
# the same reason `grad_gate` does: a sibling script is not a module on any path.
TEST_RE = re.compile(r"\bTEST(?:_F|_P)?\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")
MODES = {"train", "eval"}
BYTES = ("persist_bytes", "retain_bytes", "activation_bytes", "gradient_bytes", "scratch_bytes", "workspace_bytes")


def test_ids():
    """`suite/name` for every gtest in the tree."""
    found = set()
    for path in TESTS.rglob("*.cpp"):
        for match in TEST_RE.finditer(path.read_text(encoding="utf-8", errors="replace")):
            found.add(f"{match.group(1)}/{match.group(2)}")
    return found


def chains():
    """KAT chain ids: `k7_adapt` and friends, read from the runner's own table."""
    text = (KAT / "run_kat.py").read_text(encoding="utf-8")
    return set(re.findall(r'"k\d+\w*":\s*"(k\d+_\w+)"', text))


def fixture_of(chain):
    """The committed fixture a chain runs, or None. Only `k7` has one this gate ties to."""
    return FIXTURES / "k7_adapt" if chain == "k7_adapt" else None


def check(table, ids, chain_ids):
    problems = []
    rows = table.get("rows") if isinstance(table, dict) else None
    if table.get("schema") != 1:
        problems.append("budget: the table must declare `schema: 1`")
    if not rows:
        problems.append("budget: the table has no rows -- a budget that budgets nothing is green by accident")
        return problems

    # B1 -- shape.
    seen = set()
    for row in rows:
        where = f"{row.get('id', '?')}/{row.get('mode', '?')}"
        if row.get("mode") not in MODES:
            problems.append(f"budget: {where} has mode {row.get('mode')!r}, which is neither train nor eval")
        if where in seen:
            problems.append(f"budget: {where} appears twice; one of them will be read as the other")
        seen.add(where)
        missing = [field for field in BYTES if not isinstance(row.get(field), int)]
        if missing:
            problems.append(f"budget: {where} is missing byte field(s) {missing}")
            continue
        if not isinstance(row.get("parameters"), int) or row["parameters"] <= 0:
            problems.append(f"budget: {where} does not say how many parameters the model has")

        # B2 -- evidence.
        evidence = row.get("evidence") or []
        if not evidence:
            problems.append(f"budget: {where} cites no evidence -- a figure with no measurement behind it")
        for name in evidence:
            if name in ids or name in chain_ids:
                continue
            problems.append(f"budget: {where} cites '{name}', which is neither a test in the tree nor a KAT chain")
            continue
            # (unreachable; kept out of the loop below for clarity)
        for name in evidence:
            fixture = fixture_of(name)
            if fixture is None:
                continue
            manifest_path = fixture / "manifest.json"
            if not manifest_path.is_file():
                problems.append(f"budget: {where} cites {name} but its manifest is missing")
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            declared = manifest.get("bytes") or {}
            for field, key in (("persist_bytes", "persist"), ("retain_bytes", "retain")):
                if declared.get(key) != row[field]:
                    problems.append(
                        f"budget: {where} says {field}={row[field]} but the {name} manifest says "
                        f"{declared.get(key)} -- the image asserts the manifest, so the table would be the "
                        "one that is wrong"
                    )

        # B3 -- arithmetic.
        if row["persist_bytes"] != 4 * row["parameters"]:
            problems.append(
                f"budget: {where} persists {row['persist_bytes']} B for {row['parameters']} parameters; "
                f"a float32 model is {4 * row['parameters']} B and the legs are float-aligned"
            )
        if row["mode"] == "train":
            total = row["activation_bytes"] + row["gradient_bytes"] + row["scratch_bytes"]
            if row["retain_bytes"] != total:
                problems.append(
                    f"budget: {where} retains {row['retain_bytes']} B but activation + gradient + scratch "
                    f"is {total} -- one of the three is wrong, and the retain figure is the one that runs"
                )
            if row["workspace_bytes"] != 0:
                problems.append(f"budget: {where} is a training row with a workspace; training slots are retained")
        else:
            if row["retain_bytes"] != 0:
                problems.append(
                    f"budget: {where} is an inference row that retains {row['retain_bytes']} B -- if that "
                    "is a gradient buffer, the trimming claim is false on this model"
                )
            if row["gradient_bytes"] != 0 or row["scratch_bytes"] != 0:
                problems.append(f"budget: {where} is an inference row with gradient or scratch bytes")
            if row["workspace_bytes"] != row["activation_bytes"]:
                problems.append(
                    f"budget: {where} works out of {row['workspace_bytes']} B but its activations are "
                    f"{row['activation_bytes']} B -- an inference graph reuses the workspace for exactly them"
                )

    # B4 -- pairs.
    by_id = {}
    for row in rows:
        by_id.setdefault(row.get("id"), set()).add(row.get("mode"))
    for model, modes in sorted(by_id.items()):
        if modes != MODES:
            problems.append(f"budget: {model} has row(s) for {sorted(modes)} -- an integrator needs both modes")
    for model, modes in sorted(by_id.items()):
        if modes != MODES:
            continue
        train = next(r for r in rows if r.get("id") == model and r["mode"] == "train")
        infer = next(r for r in rows if r.get("id") == model and r["mode"] == "eval")
        if train["parameters"] != infer["parameters"]:
            problems.append(f"budget: {model} declares two parameter counts ({train['parameters']} and {infer['parameters']})")
        if train["activation_bytes"] != infer["activation_bytes"]:
            problems.append(
                f"budget: {model} activates {train['activation_bytes']} B in training and "
                f"{infer['activation_bytes']} B in inference -- same graph, so one of them is wrong"
            )
    return problems


def selftest():
    base_rows = [
        {"id": "m", "mode": "train", "parameters": 2, "persist_bytes": 8, "retain_bytes": 12,
         "activation_bytes": 4, "gradient_bytes": 4, "scratch_bytes": 4, "workspace_bytes": 0,
         "evidence": ["AdaptKat/OneStepMatchesTheIndependentReferenceBitForBit"]},
        {"id": "m", "mode": "eval", "parameters": 2, "persist_bytes": 8, "retain_bytes": 0,
         "activation_bytes": 4, "gradient_bytes": 0, "scratch_bytes": 0, "workspace_bytes": 4,
         "evidence": ["AdaptKat/EvalModeNeedsAWorkspaceInsteadOfGradients"]},
    ]
    ids = test_ids()
    chain_ids = chains()
    cases = []

    def mutate(**changes):
        rows = [dict(row) for row in base_rows]
        for index, key, value in changes.get("set", []):
            rows[index][key] = value
        return {"schema": 1, "rows": rows}

    cases.append(("a consistent table is green", {"schema": 1, "rows": base_rows}, None))
    cases.append(("no rows is red", {"schema": 1, "rows": []}, "no rows"))
    cases.append(("persist that is not 4 per parameter is red",
                  mutate(set=[(0, "persist_bytes", 9)]), "float32 model is 8 B"))
    cases.append(("a retain figure that does not add up is red",
                  mutate(set=[(0, "retain_bytes", 99)]), "activation + gradient + scratch"))
    cases.append(("an inference row that retains is red",
                  mutate(set=[(1, "retain_bytes", 4)]), "inference row that retains"))
    cases.append(("an evidence name that resolves to nothing is red",
                  mutate(set=[(0, "evidence", ["Nowhere/AtAll"])]), "neither a test"))
    cases.append(("a model missing its eval row is red",
                  {"schema": 1, "rows": [base_rows[0]]}, "needs both modes"))
    cases.append(("two modes that disagree on activations are red",
                  mutate(set=[(1, "activation_bytes", 8)]), "same graph"))

    failures = 0
    for name, table, expected in cases:
        problems = check(table, ids, chain_ids)
        joined = "\n".join(problems)
        ok = (not problems) if expected is None else expected in joined
        print(f"[budget:selftest] {'PASS' if ok else 'FAIL'} {name}")
        if not ok:
            failures += 1
            print(f"[budget:selftest]   expected: {expected!r}\n[budget:selftest]   got: {problems}")
    if failures:
        print(f"[budget:selftest] {failures} case(s) FAILED", file=sys.stderr)
        return 1
    print(f"[budget:selftest] {len(cases)} case(s) behave as specified")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", default=str(TABLE), help="budget.json to read")
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    table = json.loads(pathlib.Path(args.table).read_text(encoding="utf-8"))
    problems = check(table, test_ids(), chains())
    for problem in problems:
        print(f"[budget] {problem}")
    rows = len(table.get("rows") or [])
    print(f"[budget] {'FAIL' if problems else 'OK'} ({rows} row(s), {len(problems)} problem(s))")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
