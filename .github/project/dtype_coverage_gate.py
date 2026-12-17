#!/usr/bin/env python3
"""Model x dtype coverage is a ledger, not a feeling.

Why this gate exists:

`landing.json` answers "which application models exist and which operators do
they need"; `matrix.yml` answers "which dtype/quant pairs an operator declares".
Neither answers "for which model and dtype is the end-to-end chain actually
proven". Without a separate ledger, the answer drifts into prose: a dtype being
declared in the matrix is not the same thing as a model running end to end in
that dtype.

`dtype-coverage.json` is that sixth face. It names the family of every landing
model, the target dtype set of each family, and the evidence state of every
(model, dtype) cell. The rules are deliberately about honesty rather than
enthusiasm:

  C1 schema and shape are present
  C2 every landing model appears in exactly one family; no unknown models
  C3 every family has a target decision for all five dtype columns
  C4 every target cell (`required`/`should`) exists; `na` has no cell
  C5 a `proven` cell carries both a claim id that exists in `claim-basis.json`
     and a non-empty proof (chain/test/gate)
  C6 every non-proven cell states its `gap` -- a planned or partial cell with
     no gap is a wish without a work item
  C7 every `proven` cell has an `evidence` entry naming the same claim, a KAT
     chain/test, the claim's host and date, and at least one structural quantity
     (blob bytes, arena/stack/workspace bytes, nodes, slots, tensors); stale
     evidence for a non-proven cell is red

`--selftest` gives each rule its own fixture and asserts on that rule's report.

Usage:

    python3 .github/project/dtype_coverage_gate.py             # check
    python3 .github/project/dtype_coverage_gate.py --selftest  # prove it can fail
"""

import argparse
import copy
import json
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ".github/project/dtype-coverage.json"
LANDING = ".github/project/landing.json"
CLAIMS = ".github/project/claim-basis.json"
DTYPES = ("f32", "f16", "bf16", "int8", "int4")
TARGETS = ("required", "should", "na")
STATUSES = ("proven", "partial", "planned", "gap")
STRUCTURE_KEYS = ("blob_bytes", "arena_bytes", "stack_bytes", "workspace_bytes",
                  "state_bytes", "nodes", "slots", "tensors", "parameters", "records")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def read_inputs(root, data_path=None, landing_path=None, claims_path=None):
    root = pathlib.Path(root)
    data = load_json(data_path or root / DATA)
    landing = load_json(landing_path or root / LANDING)
    claims = load_json(claims_path or root / CLAIMS)
    return data, landing, claims


def check(root, data_path=None, landing_path=None, claims_path=None):
    problems = []
    reported = []
    try:
        data, landing, claims = read_inputs(root, data_path, landing_path, claims_path)
    except (OSError, ValueError) as exc:
        return [f"dtype-coverage: cannot read its inputs: {exc}"], reported

    if data.get("schema") != 1:
        problems.append("dtype-coverage: schema is not 1")
        return problems, reported

    model_ids = [item.get("id") for item in landing.get("models", []) if item.get("id")]
    if not model_ids:
        problems.append("dtype-coverage: landing.json lists no models")
        return problems, reported
    claim_ids = {item.get("id") for item in claims.get("claims", []) if item.get("id")}
    claims_by_id = {item.get("id"): item for item in claims.get("claims", []) if item.get("id")}
    evidence = data.get("evidence")
    if evidence is not None and not isinstance(evidence, dict):
        problems.append("dtype-coverage: 'evidence' must be an object")
        evidence = None

    families = data.get("families")
    targets = data.get("targets")
    cells = data.get("cells")
    if not isinstance(families, dict) or not families:
        problems.append("dtype-coverage: 'families' must be a non-empty object")
        return problems, reported
    if not isinstance(targets, dict):
        problems.append("dtype-coverage: 'targets' must be an object")
        return problems, reported
    if not isinstance(cells, dict):
        problems.append("dtype-coverage: 'cells' must be an object")
        return problems, reported

    seen_models = {}
    for family, members in families.items():
        if not isinstance(members, list) or not members:
            problems.append(f"dtype-coverage: family '{family}' has no model list")
            continue
        for model in members:
            if model not in model_ids:
                problems.append(
                    f"dtype-coverage: family '{family}' names model '{model}', "
                    f"which is not in landing.json"
                )
            if model in seen_models:
                problems.append(
                    f"dtype-coverage: model '{model}' appears in more than one family "
                    f"('{seen_models[model]}' and '{family}')"
                )
            else:
                seen_models[model] = family
    for model in model_ids:
        if model not in seen_models:
            problems.append(f"dtype-coverage: landing model '{model}' is not in any family")

    for family in families:
        row = targets.get(family)
        if not isinstance(row, dict):
            problems.append(f"dtype-coverage: family '{family}' has no targets row")
            continue
        for dtype in DTYPES:
            if dtype not in row:
                problems.append(
                    f"dtype-coverage: family '{family}' targets missing dtype '{dtype}'"
                )
            elif row[dtype] not in TARGETS:
                problems.append(
                    f"dtype-coverage: family '{family}' has target '{row[dtype]}' "
                    f"for '{dtype}', expected one of {TARGETS}"
                )
    for family in targets:
        if family not in families:
            problems.append(f"dtype-coverage: targets names unknown family '{family}'")

    for model, row in cells.items():
        if model not in model_ids:
            problems.append(f"dtype-coverage: cells names unknown model '{model}'")
            continue
        if not isinstance(row, dict):
            problems.append(f"dtype-coverage: cells for '{model}' must be an object")
            continue
        family = seen_models.get(model)
        family_targets = targets.get(family, {}) if family else {}
        for dtype, cell in row.items():
            dtype = str(dtype)
            if dtype not in DTYPES:
                problems.append(
                    f"dtype-coverage: model '{model}' has unknown dtype column '{dtype}'"
                )
                continue
            target = family_targets.get(dtype)
            if target == "na":
                problems.append(
                    f"dtype-coverage: model '{model}' has a cell for '{dtype}' "
                    f"but its family target is 'na'"
                )
            if not isinstance(cell, dict):
                problems.append(
                    f"dtype-coverage: model '{model}' cell '{dtype}' must be an object"
                )
                continue
            status = cell.get("status")
            if status not in STATUSES:
                problems.append(
                    f"dtype-coverage: model '{model}' cell '{dtype}' has status "
                    f"'{status}', expected one of {STATUSES}"
                )
                continue
            if status == "proven":
                claim = cell.get("claim")
                proof = cell.get("proof")
                if not isinstance(claim, str) or not claim.strip():
                    problems.append(
                        f"dtype-coverage: proven cell '{model}/{dtype}' has no claim"
                    )
                elif claim not in claim_ids:
                    problems.append(
                        f"dtype-coverage: proven cell '{model}/{dtype}' cites claim "
                        f"'{claim}', which is not in claim-basis.json"
                    )
                if not isinstance(proof, str) or not proof.strip():
                    problems.append(
                        f"dtype-coverage: proven cell '{model}/{dtype}' has no proof"
                    )
                key = f"{model}/{dtype}"
                item = evidence.get(key) if isinstance(evidence, dict) else None
                if not isinstance(item, dict):
                    problems.append(
                        f"dtype-coverage: proven cell '{key}' has no evidence entry"
                    )
                else:
                    if item.get("claim") != claim:
                        problems.append(
                            f"dtype-coverage: evidence '{key}' claim {item.get('claim')!r} "
                            f"does not match cell claim {claim!r}"
                        )
                    claim_obj = claims_by_id.get(claim, {}) if isinstance(claim, str) else {}
                    for field in ("kat", "host", "date"):
                        value = item.get(field)
                        if not isinstance(value, str) or not value.strip():
                            problems.append(
                                f"dtype-coverage: evidence '{key}' has no {field}"
                            )
                    if isinstance(item.get("date"), str) and not DATE_RE.match(item["date"]):
                        problems.append(
                            f"dtype-coverage: evidence '{key}' date {item['date']!r} is not YYYY-MM-DD"
                        )
                    if claim_obj.get("host") and item.get("host") != claim_obj.get("host"):
                        problems.append(
                            f"dtype-coverage: evidence '{key}' host differs from claim '{claim}'"
                        )
                    if claim_obj.get("date") and item.get("date") != claim_obj.get("date"):
                        problems.append(
                            f"dtype-coverage: evidence '{key}' date differs from claim '{claim}'"
                        )
                    structure = item.get("structure")
                    if not isinstance(structure, dict) or not structure.get("kind"):
                        problems.append(
                            f"dtype-coverage: evidence '{key}' has no structure kind"
                        )
                    elif not any(
                        key_name in structure
                        and not (isinstance(structure[key_name], str) and not structure[key_name].strip())
                        and structure[key_name] is not None
                        for key_name in STRUCTURE_KEYS
                    ):
                        problems.append(
                            f"dtype-coverage: evidence '{key}' has no structural quantity "
                            f"(one of {', '.join(STRUCTURE_KEYS)})"
                        )
            else:
                gap = cell.get("gap")
                if not isinstance(gap, str) or not gap.strip():
                    problems.append(
                        f"dtype-coverage: non-proven cell '{model}/{dtype}' "
                        f"({status}) has no gap"
                    )

    if isinstance(evidence, dict):
        proven_keys = {
            f"{model}/{dtype}"
            for model, row in cells.items()
            if isinstance(row, dict)
            for dtype, cell in row.items()
            if isinstance(cell, dict) and cell.get("status") == "proven"
        }
        for key in sorted(evidence):
            if key not in proven_keys:
                problems.append(
                    f"dtype-coverage: evidence entry '{key}' does not name a proven cell"
                )

    for model in model_ids:
        family = seen_models.get(model)
        if family is None:
            continue
        row = cells.get(model, {})
        family_targets = targets.get(family, {})
        for dtype in DTYPES:
            target = family_targets.get(dtype)
            if target in ("required", "should") and dtype not in row:
                problems.append(
                    f"dtype-coverage: model '{model}' target '{dtype}' ({target}) "
                    f"has no cell"
                )
            if target == "na" and dtype in row:
                continue

    proven = 0
    open_cells = 0
    for row in cells.values():
        if not isinstance(row, dict):
            continue
        for cell in row.values():
            if isinstance(cell, dict) and cell.get("status") == "proven":
                proven += 1
            else:
                open_cells += 1
    reported.append(
        f"{len(model_ids)} model(s), {len(families)} family(ies), "
        f"{proven} proven cell(s), {open_cells} open cell(s)"
    )
    return problems, reported


def selftest():
    failures = 0
    with tempfile.TemporaryDirectory(prefix="dtype-coverage-selftest-") as workdir:
        root = pathlib.Path(workdir)
        project = root / ".github/project"
        project.mkdir(parents=True)
        landing = {"schema": 3, "models": [{"id": "m1"}, {"id": "m2"}]}
        claims = {"schema": 1, "claims": [{"id": "c1", "host": "host-A", "date": "2026-12-17"}]}
        good = {
            "schema": 1,
            "families": {"f1": ["m1"], "f2": ["m2"]},
            "targets": {
                "f1": {"f32": "required", "f16": "na", "bf16": "na", "int8": "na", "int4": "na"},
                "f2": {"f32": "required", "f16": "na", "bf16": "na", "int8": "na", "int4": "na"},
            },
            "cells": {
                "m1": {"f32": {"status": "proven", "claim": "c1", "proof": "test/m1"}},
                "m2": {"f32": {"status": "planned", "gap": "not started"}},
            },
            "evidence": {
                "m1/f32": {
                    "claim": "c1",
                    "kat": "k1",
                    "host": "host-A",
                    "date": "2026-12-17",
                    "structure": {"kind": "block", "nodes": 1, "slots": 2},
                }
            },
        }
        (project / "landing.json").write_text(json.dumps(landing), encoding="utf-8")
        (project / "claim-basis.json").write_text(json.dumps(claims), encoding="utf-8")

        def run(mutate):
            data = copy.deepcopy(good)
            mutate(data)
            path = project / "dtype-coverage.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return check(root)[0]

        problems = run(lambda _: None)
        if not problems:
            print("[dtype-coverage:selftest] PASS C1..C7 a complete ledger is green")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL expected a clean run, got {problems}")

        def unknown_claim(data):
            data["cells"]["m1"]["f32"]["claim"] = "ghost"

        problems = run(unknown_claim)
        if any("not in claim-basis.json" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C5 an unknown claim id is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C5 expected the claim report, got {problems}")

        def missing_proof(data):
            data["cells"]["m1"]["f32"]["proof"] = " "

        problems = run(missing_proof)
        if any("has no proof" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C5 a proven cell without proof is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C5 expected the proof report, got {problems}")

        def missing_gap(data):
            data["cells"]["m2"]["f32"]["gap"] = ""

        problems = run(missing_gap)
        if any("has no gap" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C6 a non-proven cell without gap is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C6 expected the gap report, got {problems}")

        def missing_cell(data):
            del data["cells"]["m2"]["f32"]

        problems = run(missing_cell)
        if any("has no cell" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C4 a required cell missing is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C4 expected the missing-cell report, got {problems}")

        def duplicate_model(data):
            data["families"]["f2"].append("m1")

        problems = run(duplicate_model)
        if any("appears in more than one family" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C2 a model in two families is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C2 expected the duplicate-model report, got {problems}")

        def missing_family_model(data):
            data["families"]["f2"] = []

        problems = run(missing_family_model)
        if any("is not in any family" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C2 a landing model missing from the families is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C2 expected the missing-model report, got {problems}")

        def na_cell(data):
            data["cells"]["m1"]["f16"] = {"status": "planned", "gap": "nope"}

        problems = run(na_cell)
        if any("target is 'na'" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C4 a cell on an na target is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C4 expected the na-cell report, got {problems}")

        def missing_dtype_target(data):
            del data["targets"]["f1"]["int4"]

        problems = run(missing_dtype_target)
        if any("targets missing dtype 'int4'" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C3 a missing dtype target is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C3 expected the missing-target report, got {problems}")

        def missing_evidence(data):
            del data["evidence"]["m1/f32"]

        problems = run(missing_evidence)
        if any("has no evidence entry" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C7 a proven cell without evidence is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C7 expected the missing-evidence report, got {problems}")

        def evidence_claim_mismatch(data):
            data["evidence"]["m1/f32"]["claim"] = "c2"

        problems = run(evidence_claim_mismatch)
        if any("does not match cell claim" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C7 evidence claim mismatch is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C7 expected the claim-mismatch report, got {problems}")

        def evidence_bad_date(data):
            data["evidence"]["m1/f32"]["date"] = "17/12/2026"

        problems = run(evidence_bad_date)
        if any("is not YYYY-MM-DD" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C7 a malformed evidence date is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C7 expected the date report, got {problems}")

        def evidence_host_mismatch(data):
            data["evidence"]["m1/f32"]["host"] = "other-host"

        problems = run(evidence_host_mismatch)
        if any("host differs from claim" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C7 evidence host mismatch is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C7 expected the host-mismatch report, got {problems}")

        def evidence_no_structure(data):
            data["evidence"]["m1/f32"]["structure"] = {"kind": "block", "note": "none"}

        problems = run(evidence_no_structure)
        if any("has no structural quantity" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C7 evidence without a structural quantity is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C7 expected the structural report, got {problems}")

        def stale_evidence(data):
            data["cells"]["m1"]["f32"]["status"] = "planned"
            data["cells"]["m1"]["f32"].pop("claim")
            data["cells"]["m1"]["f32"].pop("proof")
            data["cells"]["m1"]["f32"]["gap"] = "downgraded"

        problems = run(stale_evidence)
        if any("does not name a proven cell" in p for p in problems):
            print("[dtype-coverage:selftest] PASS C7 stale evidence is red")
        else:
            failures += 1
            print(f"[dtype-coverage:selftest] FAIL C7 expected the stale-evidence report, got {problems}")

    if failures:
        print(f"[dtype-coverage:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[dtype-coverage:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default=str(ROOT / DATA), help="dtype coverage ledger")
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    problems, reported = check(ROOT, data_path=args.data)
    if problems:
        for problem in problems:
            print(f"[dtype-coverage] {problem}", file=sys.stderr)
        print(f"[dtype-coverage] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print("[dtype-coverage] OK")
    for line in reported:
        print(f"[dtype-coverage]   {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
