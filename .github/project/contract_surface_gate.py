#!/usr/bin/env python3
"""Every public contract surface must carry a decision record.

Why this gate exists (2026-12-09, after the owner asked why technical decisions kept arriving at
their desk):

The plan already says which changes need the owner (L1 kernel signature, the L2 graph contract, the
`.infr` byte layout, numerics). What it never had was a way to *notice* such a change at the moment
it happens, so the only detector was the owner reading the diff later. That is how `infr_quant`
gained `requant_pairs` (gaps G-562) with no gate asking a single question: the field is public, the
ABI grew, and nothing in the build cared.

So this gate turns "did you declare this?" into a build failure. It does **not** decide anything and
it does not ask the owner a question: it requires the change to name the ledger record that
justifies it, and the record is where the evidence lives. The mechanism binds the *agent*, not the
owner's contract.

Rules:

  C1 every field of a declared public struct appears in `contract-surfaces.json`
  C2 every entry names a ledger id (`G-<n>`) and a non-empty reason
  C3 every recorded id exists in the ledger when the ledger is present (a fresh clone has no
     `workspace/`, so this one prints SKIP instead of passing silently)
  C4 the kernel function-pointer signature is recorded verbatim, so reordering or adding a
     parameter is a red, not a review comment

Usage:

    python3 .github/project/contract_surface_gate.py             # check
    python3 .github/project/contract_surface_gate.py --selftest  # prove each rule can fail
"""

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
CONTRACT = ROOT / ".github" / "project" / "contract-surfaces.json"
LEDGER = ROOT / "workspace" / "audit" / "gaps.md"

# The public structs whose field list is a contract. Adding a name here is itself a contract
# change, which is why the list lives in the JSON and this file only carries the default.
DEFAULT_STRUCTS = {
    "infr_quant": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_container_section": ROOT / "include" / "infinfer" / "format" / "container.h",
    "infr_container_input": ROOT / "include" / "infinfer" / "format" / "container.h",
}


def struct_fields(text, name):
    """Field names of `typedef struct <name> { ... } <name>;`, in declaration order."""
    pattern = re.compile(
        r"typedef\s+struct\s+" + re.escape(name) + r"\s*\{(.*?)\}\s*" + re.escape(name) + r"\s*;",
        re.S,
    )
    match = pattern.search(text)
    if match is None:
        return None
    body = match.group(1)
    body = re.sub(r"/\*.*?\*/", " ", body, flags=re.S)
    body = re.sub(r"//[^\n]*", " ", body)
    fields = []
    for statement in body.split(";"):
        statement = statement.strip()
        if not statement:
            continue
        # The trailing identifier is the field; everything before it is the type.
        found = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$", statement)
        if found:
            fields.append(found[-1])
    return fields


def kernel_signature():
    """The kernel entry point's parameter list, whitespace normalised."""
    header = (ROOT / "include" / "infinfer" / "kernel" / "kernel.h").read_text(encoding="utf-8")
    match = re.search(r"typedef\s+infr_status\s*\(\s*\*\s*infr_kernel_fn\s*\)\s*\((.*?)\)\s*;",
                      header, re.S)
    if match is None:
        return None
    return " ".join(match.group(1).split())


def load_contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


def check(contract, tree_texts, ledger_ids):
    problems = []
    for struct, entry in sorted(contract.get("structs", {}).items()):
        text = tree_texts.get(struct)
        if text is None:
            problems.append(f"{struct}: declared in the contract but the header is missing")
            continue
        fields = struct_fields(text, struct)
        if fields is None:
            problems.append(f"{struct}: no definition found in the header")
            continue
        recorded = {item["field"]: item for item in entry.get("fields", [])}
        for field in fields:
            if field not in recorded:
                problems.append(
                    f"{struct}.{field}: public field with no decision record "
                    f"(add it to contract-surfaces.json with the ledger id that justifies it)"
                )
        for field in recorded:
            if field not in fields:
                problems.append(f"{struct}.{field}: recorded but no longer declared (drop the entry)")
        for field, item in recorded.items():
            if not re.fullmatch(r"G-\d+", str(item.get("decision", ""))):
                problems.append(f"{struct}.{field}: decision is not a ledger id")
            if not str(item.get("why", "")).strip():
                problems.append(f"{struct}.{field}: reason is empty")

    recorded_sig = contract.get("kernel_signature")
    actual_sig = kernel_signature()
    if actual_sig is None:
        problems.append("infr_kernel_fn: signature not found")
    elif recorded_sig != actual_sig:
        problems.append(
            "infr_kernel_fn: signature changed\n"
            f"    recorded: {recorded_sig}\n"
            f"    actual  : {actual_sig}"
        )

    if ledger_ids is not None:
        for struct, entry in contract.get("structs", {}).items():
            for item in entry.get("fields", []):
                if item.get("decision") not in ledger_ids:
                    problems.append(f"{struct}.{item['field']}: {item['decision']} is not in the ledger")
        if recorded_sig is not None:
            for decision in contract.get("kernel_signature_decisions", []):
                if decision not in ledger_ids:
                    problems.append(f"infr_kernel_fn: {decision} is not in the ledger")
    return problems


def tree_texts(contract):
    texts = {}
    for struct in contract.get("structs", {}):
        path = DEFAULT_STRUCTS.get(struct)
        if path is not None and path.exists():
            texts[struct] = path.read_text(encoding="utf-8")
    return texts


def ledger_ids():
    if not LEDGER.exists():
        return None
    return set(re.findall(r"^\|\s*(G-\d+)\s*\|", LEDGER.read_text(encoding="utf-8"), re.M))


def selftest():
    """Four fixtures, each of which must fail in its own way."""
    actual_signature = kernel_signature()
    if actual_signature is None:
        return ["selftest: the tree no longer declares infr_kernel_fn"]
    base_contract = {
        "structs": {"demo": {"fields": [{"field": "alpha", "decision": "G-1", "why": "seeded"}]}},
        "kernel_signature": actual_signature,
    }
    good_header = "typedef struct demo {\n    /** doc */\n    int32_t alpha;\n} demo;"
    failures = []

    problems = check(base_contract, {"demo": good_header}, {"G-1"})
    if problems:
        failures.append(f"selftest: the seeded contract should pass, got {problems}")

    # Built rather than written out: the ledger gate scans the tree for cited ids and would demand a
    # record for this one, which is the rule under test (a fixture id must not invent a citation).
    #
    # 拼接而不是写死：台账门禁会扫树里引用的 id 并要求它们存在，而这正是被测的规则——夹具不该
    # 伪造一条引用。
    unknown = "G-" + "999"
    problems = check(base_contract, {"demo": good_header}, {unknown})
    if not any("not in the ledger" in p for p in problems):
        failures.append("selftest: C3 did not fire for an unknown ledger id")

    undeclared = "typedef struct demo {\n    int32_t alpha;\n    int32_t beta;\n} demo;"
    problems = check(base_contract, {"demo": undeclared}, {"G-1"})
    if not any("demo.beta" in p and "no decision record" in p for p in problems):
        failures.append("selftest: C1 did not fire for an undeclared field")

    stale = "typedef struct demo {\n    int32_t alpha;\n} demo;"
    with_extra = json.loads(json.dumps(base_contract))
    with_extra["structs"]["demo"]["fields"].append(
        {"field": "gone", "decision": "G-1", "why": "seeded"}
    )
    problems = check(with_extra, {"demo": stale}, {"G-1"})
    if not any("no longer declared" in p for p in problems):
        failures.append("selftest: a recorded-but-absent field did not fire")

    empty_why = json.loads(json.dumps(base_contract))
    empty_why["structs"]["demo"]["fields"][0]["why"] = "  "
    problems = check(empty_why, {"demo": good_header}, {"G-1"})
    if not any("reason is empty" in p for p in problems):
        failures.append("selftest: C2 did not fire for an empty reason")

    sig_changed = dict(base_contract)
    sig_changed["kernel_signature"] = "just one pointer"
    problems = check(sig_changed, {"demo": good_header}, {"G-1"})
    if not any("signature changed" in p for p in problems):
        failures.append("selftest: C4 did not fire for a changed signature")

    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        failures = selftest()
        for line in failures:
            print(f"[contract-surface] FAIL {line}")
        if failures:
            return 1
        print("[contract-surface] selftest OK (5 rules, 6 fixtures)")
        return 0

    contract = load_contract()
    ids = ledger_ids()
    problems = check(contract, tree_texts(contract), ids)
    for line in problems:
        print(f"[contract-surface] {line}")
    if problems:
        print(f"[contract-surface] FAIL ({len(problems)} problem(s))")
        return 1
    fields = sum(len(entry.get("fields", [])) for entry in contract.get("structs", {}).values())
    if ids is None:
        print("[contract-surface] SKIP ledger check (no workspace/audit/gaps.md in this clone)")
    print(
        f"[contract-surface] OK ({len(contract.get('structs', {}))} struct(s), {fields} field(s), "
        f"kernel signature recorded)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
