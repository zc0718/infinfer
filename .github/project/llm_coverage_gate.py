#!/usr/bin/env python3
"""D-08 LLM landing coverage and scope gate.

D-08 is a scope decision, not a defect.  This gate keeps the decision
machine-checked so it cannot drift back into prose:

  L1 schema, D-08 decision and the in/out scope split are present.
  L2 the canonical LLM landing is `minimind-decode`, mapped to a real landing
     model and dtype-coverage family.
  L3 every model has size/dtype metadata consistent with its bytes (F16/BF16 =
     2 bytes per parameter), and the canonical model supports every required
     modern decoder feature.
  L4 Pythia-14m stays an optional secondary probe; its GPTNeoX-only features
     are marked as needing work instead of silently becoming canonical work.
  L5 BF16 stays untriggered until a genuine BF16 consumer is chosen; the
     canonical MiniMind-3 is F16 and its BF16 dtype cell is not proven.
  L6 target-class policy: a model larger than the MCU ceiling must be `soc`
     and must not claim `mcu_fit`; `soc_profile` names the capacity profile.
  L7 the tracked architecture page exists and records the same decision terms.

Usage:
    python3 .github/project/llm_coverage_gate.py
    python3 .github/project/llm_coverage_gate.py --selftest
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / ".github" / "project" / "llm-coverage.json"
LANDING = ROOT / ".github" / "project" / "landing.json"
DTYPE = ROOT / ".github" / "project" / "dtype-coverage.json"
REQUIRED_SCOPE_OUT = {"tokenizer", "chat template", "sampler",
                      "dynamic shapes", "control flow", "training framework"}
ALLOWED_FEATURE_STATUS = {"supported", "needs_op", "needs_lowering",
                          "not_used", "not_assessed"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DOC_TOKENS = ("minimind-3", "Pythia-14m", "tokenizer",
              "training framework", "SoC")


def _load(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(data: dict, landing: dict, dtype: dict, doc_text: str) -> list[str]:
    problems: list[str] = []
    if not isinstance(data, dict) or data.get("schema") != 1:
        return ["L1 llm-coverage: missing schema 1 record"]

    decision = data.get("decision")
    if not isinstance(decision, dict):
        problems.append("L1 llm-coverage: decision object is missing")
        decision = {}
    if decision.get("id") != "D-08":
        problems.append("L1 llm-coverage: decision id must be D-08")
    if decision.get("status") != "accepted":
        problems.append("L1 llm-coverage: D-08 status must be accepted")
    if not isinstance(decision.get("date"), str) or not DATE_RE.match(decision["date"]):
        problems.append("L1 llm-coverage: decision date must be YYYY-MM-DD")
    scope_out = decision.get("scope_out")
    if not isinstance(scope_out, list):
        problems.append("L1 llm-coverage: decision.scope_out must be a list")
        scope_out = []
    missing_out = sorted(REQUIRED_SCOPE_OUT - {str(item).lower() for item in scope_out})
    if missing_out:
        problems.append(f"L1 llm-coverage: scope_out is missing {missing_out}")
    if not isinstance(decision.get("scope_in"), list) or not decision["scope_in"]:
        problems.append("L1 llm-coverage: decision.scope_in must be a non-empty list")
    if not isinstance(decision.get("public_abi"), str) or not decision["public_abi"].strip():
        problems.append("L1 llm-coverage: decision.public_abi must state the non-ABI boundary")

    models_list = data.get("models")
    if not isinstance(models_list, list) or not models_list:
        return problems + ["L2 llm-coverage: models must be a non-empty list"]
    models = {}
    for model in models_list:
        if not isinstance(model, dict) or not isinstance(model.get("id"), str):
            problems.append("L2 llm-coverage: every model needs a string id")
            continue
        if model["id"] in models:
            problems.append(f"L2 llm-coverage: duplicate model '{model['id']}'")
        models[model["id"]] = model

    canonical_id = data.get("canonical_model")
    canonical = models.get(canonical_id) if isinstance(canonical_id, str) else None
    if canonical is None:
        problems.append("L2 llm-coverage: canonical_model must name a listed model")
    elif canonical.get("role") != "canonical":
        problems.append("L2 llm-coverage: canonical model must have role canonical")
    canonical_landing = data.get("canonical_landing")
    landing_ids = {item.get("id"): item for item in (landing.get("models") or [])
                   if isinstance(item, dict)}
    if not isinstance(canonical_landing, str) or canonical_landing not in landing_ids:
        problems.append("L2 llm-coverage: canonical_landing must exist in landing.json")
    elif landing_ids[canonical_landing].get("status") != "proven":
        problems.append("L2 llm-coverage: canonical_landing must be proven in landing.json")
    if canonical is not None and canonical.get("landing") != canonical_landing:
        problems.append("L2 llm-coverage: canonical model landing must equal canonical_landing")
    families = dtype.get("families") if isinstance(dtype, dict) else {}
    llm_members = families.get("llm") if isinstance(families, dict) else None
    if not isinstance(llm_members, list) or canonical_landing not in llm_members:
        problems.append("L2 llm-coverage: canonical_landing must be in dtype-coverage family llm")

    policy = data.get("size_policy")
    if not isinstance(policy, dict):
        problems.append("L6 llm-coverage: size_policy is missing")
        policy = {}
    max_mcu = policy.get("mcu_max_weight_bytes")
    if not isinstance(max_mcu, int) or max_mcu <= 0:
        problems.append("L6 llm-coverage: mcu_max_weight_bytes must be a positive integer")
        max_mcu = 0

    for model_id, model in sorted(models.items()):
        role = model.get("role")
        dtype_name = model.get("dtype")
        parameters = model.get("parameters")
        weight_bytes = model.get("weight_bytes")
        target_class = model.get("target_class")
        mcu_fit = model.get("mcu_fit")
        if not isinstance(role, str) or not role:
            problems.append(f"L3 llm-coverage: {model_id} has no role")
        if dtype_name not in ("f16", "bf16"):
            problems.append(f"L3 llm-coverage: {model_id} dtype must be f16 or bf16")
        if not isinstance(parameters, int) or parameters <= 0:
            problems.append(f"L3 llm-coverage: {model_id} parameters must be positive")
        elif not isinstance(weight_bytes, int) or weight_bytes != parameters * 2:
            problems.append(f"L3 llm-coverage: {model_id} weight_bytes must equal 2 * parameters")
        if target_class not in ("mcu", "soc"):
            problems.append(f"L6 llm-coverage: {model_id} target_class must be mcu or soc")
        if not isinstance(mcu_fit, bool):
            problems.append(f"L6 llm-coverage: {model_id} mcu_fit must be boolean")
        if (max_mcu and isinstance(weight_bytes, int) and weight_bytes > max_mcu and
                (target_class != "soc" or mcu_fit is not False)):
            problems.append(f"L6 llm-coverage: {model_id} exceeds MCU weight budget, must be soc/mcu_fit=false")
        if (target_class == "mcu" and max_mcu and isinstance(weight_bytes, int) and
                (weight_bytes > max_mcu or mcu_fit is not True)):
            problems.append(f"L6 llm-coverage: {model_id} claims mcu but violates the size policy")
        features = model.get("features")
        if not isinstance(features, dict):
            problems.append(f"L3 llm-coverage: {model_id} features must be an object")
            continue
        for feature, status in sorted(features.items()):
            if status not in ALLOWED_FEATURE_STATUS:
                problems.append(f"L3 llm-coverage: {model_id} feature '{feature}' has unknown status '{status}'")

    if canonical is None:
        return problems
    if canonical.get("dtype") != "f16":
        problems.append("L5 llm-coverage: canonical model must remain F16 (BF16 is a separate trigger)")
    required = data.get("required_canonical_features")
    if not isinstance(required, list) or not required:
        problems.append("L3 llm-coverage: required_canonical_features must be a non-empty list")
        required = []
    canonical_features = canonical.get("features") if isinstance(canonical.get("features"), dict) else {}
    for feature in required:
        if canonical_features.get(feature) != "supported":
            problems.append(f"L3 llm-coverage: canonical model feature '{feature}' must be supported")
    if max_mcu and isinstance(canonical.get("weight_bytes"), int) and canonical["weight_bytes"] <= max_mcu:
        problems.append("L6 llm-coverage: canonical MiniMind model cannot fit the MCU weight budget")

    pythia = models.get("pythia-14m")
    if pythia is None:
        problems.append("L4 llm-coverage: pythia-14m probe record is missing")
    else:
        if pythia.get("role") != "secondary-probe":
            problems.append("L4 llm-coverage: pythia-14m must remain a secondary-probe")
        if canonical_id == "pythia-14m":
            problems.append("L4 llm-coverage: pythia-14m cannot be the canonical model")
        features = pythia.get("features") if isinstance(pythia.get("features"), dict) else {}
        if features.get("gelu") != "needs_op":
            problems.append("L4 llm-coverage: pythia-14m gelu must be marked needs_op")
        if features.get("partial_rope") not in ("needs_op", "needs_lowering"):
            problems.append("L4 llm-coverage: pythia-14m partial_rope must be marked as needing work")
    rule = data.get("secondary_probe_rule")
    if not isinstance(rule, str) or not rule.strip():
        problems.append("L4 llm-coverage: secondary_probe_rule must explain the Pythia boundary")

    bf16 = data.get("bf16_boundary")
    if not isinstance(bf16, dict):
        problems.append("L5 llm-coverage: bf16_boundary is missing")
    else:
        if bf16.get("triggered") is not False:
            problems.append("L5 llm-coverage: bf16_boundary.triggered must stay false until the real trigger")
        candidate = models.get(bf16.get("candidate")) if isinstance(bf16.get("candidate"), str) else None
        if candidate is None or candidate.get("dtype") != "bf16":
            problems.append("L5 llm-coverage: bf16_boundary candidate must be a listed BF16 model")
        if not isinstance(bf16.get("reason"), str) or not bf16["reason"].strip():
            problems.append("L5 llm-coverage: bf16_boundary.reason must say what would trigger BF16")
    cells = dtype.get("cells") if isinstance(dtype, dict) else {}
    canonical_cells = cells.get(canonical_landing) if isinstance(cells, dict) else {}
    if isinstance(canonical_cells, dict):
        bf16_cell = canonical_cells.get("bf16")
        if isinstance(bf16_cell, dict) and bf16_cell.get("status") == "proven":
            problems.append("L5 llm-coverage: canonical landing BF16 cell cannot be proven while untriggered")
    if not isinstance(policy.get("soc_profile"), str) or not policy["soc_profile"].strip():
        problems.append("L6 llm-coverage: size_policy.soc_profile must name the SoC profile")

    doc_path = decision.get("doc")
    if not isinstance(doc_path, str) or not doc_path.strip():
        problems.append("L7 llm-coverage: decision.doc must name the tracked architecture page")
    else:
        path = ROOT / doc_path
        if not path.is_file():
            problems.append(f"L7 llm-coverage: decision doc {doc_path} is missing")
        elif not isinstance(doc_text, str) or not doc_text.strip():
            problems.append("L7 llm-coverage: decision doc is empty")
        else:
            missing = [token for token in DOC_TOKENS if token not in doc_text]
            if missing:
                problems.append(f"L7 llm-coverage: decision doc lacks {missing}")
    return problems


def _inputs():
    data = _load(DATA)
    landing = _load(LANDING)
    dtype = _load(DTYPE)
    doc_path = ROOT / str((data.get("decision") or {}).get("doc", ""))
    doc_text = doc_path.read_text(encoding="utf-8") if doc_path.is_file() else ""
    return data, landing, dtype, doc_text


def audit() -> int:
    data, landing, dtype, doc_text = _inputs()
    problems = check(data, landing, dtype, doc_text)
    for problem in problems:
        print(f"[llm-coverage] {problem}")
    print(f"[llm-coverage] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s))")
    return 0 if not problems else 1


def selftest() -> int:
    data, landing, dtype, doc_text = _inputs()
    failures = 0

    def expect(label, mutated, phrase):
        problems = check(*mutated)
        if phrase is None:
            ok = not problems
        else:
            ok = any(phrase in problem for problem in problems)
        if ok:
            print(f"[llm-coverage:selftest] PASS {label}")
            return 0
        print(f"[llm-coverage:selftest] FAIL {label}: {problems}")
        return 1

    def base():
        return (copy.deepcopy(data), copy.deepcopy(landing), copy.deepcopy(dtype), doc_text)

    failures += expect("the accepted D-08 record is green", base(), None)
    bad = base()
    bad[0]["decision"]["scope_out"] = [x for x in bad[0]["decision"]["scope_out"] if x != "tokenizer"]
    failures += expect("removing tokenizer from scope_out is red", bad, "scope_out is missing")
    bad = base()
    bad[0]["canonical_model"] = "pythia-14m"
    failures += expect("promoting Pythia to canonical is red", bad, "pythia-14m cannot be the canonical")
    bad = base()
    bad[0]["models"][0]["features"]["gqa"] = "not_used"
    failures += expect("dropping a required canonical feature is red", bad, "must be supported")
    bad = base()
    bad[0]["models"][0]["weight_bytes"] -= 1
    failures += expect("a wrong weight-byte count is red", bad, "must equal 2 * parameters")
    bad = base()
    bad[0]["models"][0]["mcu_fit"] = True
    failures += expect("claiming an MCU fit for MiniMind is red", bad, "must be soc/mcu_fit=false")
    bad = base()
    bad[0]["bf16_boundary"]["triggered"] = True
    failures += expect("triggering BF16 without a real consumer is red", bad, "triggered must stay false")
    bad = base()
    bad[0]["models"][2]["features"]["gelu"] = "supported"
    failures += expect("hiding Pythia's GELU gap is red", bad, "gelu must be marked needs_op")
    bad = base()
    bad = (bad[0], bad[1], bad[2], bad[3].replace("Pythia-14m", "removed"))
    failures += expect("a decision doc missing Pythia is red", bad, "decision doc lacks")

    print(f"[llm-coverage:selftest] {'OK' if not failures else 'FAIL'} ({failures} failure(s))")
    return int(failures != 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    return selftest() if args.selftest else audit()


if __name__ == "__main__":
    raise SystemExit(main())
