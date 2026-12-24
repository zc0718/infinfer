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
  C6 the legacy `infr_quant` field set is frozen: new kernel-cell options must use an explicit
     parameter record or a versioned contract instead of widening the quantization record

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
    "infr_dtype_info": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_quant_kind_info": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_op_descriptor": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_attr_descriptor": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_group_size_params": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_kernel_params": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_kernel_desc_v2": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_kernel_capability_info": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_extension_descriptor": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_extension_decision": ROOT / "include" / "infinfer" / "kernel" / "kernel.h",
    "infr_blob_plan": ROOT / "include" / "infinfer" / "format" / "blob_graph.h",
    "infr_plan_preflight": ROOT / "include" / "infinfer" / "format" / "blob_graph.h",
    "infr_plan_options": ROOT / "include" / "infinfer" / "format" / "blob_graph.h",
    "infr_plan_report": ROOT / "include" / "infinfer" / "format" / "blob_graph.h",
    "infr_plan_decision": ROOT / "include" / "infinfer" / "format" / "blob_graph.h",
    "infr_blob_graph": ROOT / "include" / "infinfer" / "format" / "blob_graph.h",
    "infr_blob_slot": ROOT / "include" / "infinfer" / "format" / "blob_graph.h",
    "infr_graph_slot": ROOT / "include" / "infinfer" / "runtime" / "graph_exec.h",
    "infr_attr_record": ROOT / "include" / "infinfer" / "runtime" / "graph_exec.h",
    "infr_op_attrs": ROOT / "include" / "infinfer" / "runtime" / "graph_exec.h",
    "infr_op_handler": ROOT / "include" / "infinfer" / "runtime" / "graph_exec.h",
    "infr_meta_record": ROOT / "include" / "infinfer" / "format" / "container.h",
    "infr_capability_gap": ROOT / "include" / "infinfer" / "format" / "container.h",
    "infr_plan_hint": ROOT / "include" / "infinfer" / "format" / "container.h",
    "infr_external_weight": ROOT / "include" / "infinfer" / "format" / "container.h",
    "infr_container_section": ROOT / "include" / "infinfer" / "format" / "container.h",
    "infr_container_input": ROOT / "include" / "infinfer" / "format" / "container.h",
    "infr_kv_cache": ROOT / "include" / "infinfer" / "runtime" / "kv_cache.h",
    "infr_backend_query": ROOT / "include" / "infinfer" / "runtime" / "backend.h",
    "infr_backend_call": ROOT / "include" / "infinfer" / "runtime" / "backend.h",
    "infr_backend_descriptor": ROOT / "include" / "infinfer" / "runtime" / "backend.h",
    "infr_backend_platform_info": ROOT / "include" / "infinfer" / "runtime" / "backend.h",
    "infr_runtime_profile": ROOT / "include" / "infinfer" / "runtime" / "profile.h",
    "infr_conv2d_trace": ROOT / "include" / "infinfer" / "runtime" / "graph.h",
}

# A2 acceptance froze this list: legacy readers stay compatible, but new
# per-cell options go through `infr_kernel_params` / versioned contracts.
FROZEN_STRUCT_FIELDS = {
    "infr_quant": (
        "kind",
        "scale",
        "zero_point",
        "requant_multiplier",
        "requant_multiplier_q31",
        "requant_shift",
        "requant_pairs",
        "channel_scales",
        "channel_zero_points",
        "channel_count",
        "axis",
        "pixel_count",
        "weight_layout",
    ),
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

    for struct, expected in FROZEN_STRUCT_FIELDS.items():
        text = tree_texts.get(struct)
        if text is None:
            continue
        fields = struct_fields(text, struct)
        if fields is None:
            continue
        extra = [field for field in fields if field not in expected]
        missing = [field for field in expected if field not in fields]
        if extra or missing:
            problems.append(
                f"{struct}: field set is frozen (extra={extra}, missing={missing}); "
                "use an explicit kernel parameter record or a versioned contract instead"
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

    quant_path = DEFAULT_STRUCTS["infr_quant"]
    if quant_path.is_file():
        quant_header = quant_path.read_text(encoding="utf-8")
        widened = quant_header.replace(
            "} infr_quant;", "    int32_t new_overloaded_option;\n} infr_quant;")
        problems = check({"structs": {}}, {"infr_quant": widened}, {"G-1"})
        if not any("field set is frozen" in p for p in problems):
            failures.append("selftest: C6 did not fire for a widened infr_quant")
    else:
        failures.append("selftest: infr_quant header is missing")

    return failures


CHECKLIST = ROOT / ".github" / "project" / "CONTRACT-CHECKLIST.md"


def render_checklist(contract):
    """Render the contract surface as questions the owner can answer yes/no.

    Why a checklist and not just the JSON: the gate can prove a field is *declared*, but it cannot
    decide whether a field should *exist*. That decision needs a human, and it should arrive as one
    narrow question -- "does this line change?" -- rather than as a design discussion. Everything
    else about the surface is machine-checked, so it never has to be asked.

    为什么是清单而不是只看 JSON：门禁能证明一个字段被**登记**了，但决定不了它该不该**存在**。
    那个决定需要人，而且应该以一个问题到达——"这一行要不要改？"——而不是一场设计讨论。
    """
    out = []
    out.append("# 契约面清单 / Contract surface checklist")
    out.append("")
    out.append("> Generated by `.github/project/contract_surface_gate.py --emit-checklist`.")
    out.append("> Do not edit by hand; `--check-checklist` (wired into `ci.sh`) fails on drift.")
    out.append("> 由 `--emit-checklist` 生成，手改会被 `--check-checklist` 挡下（已接进 `ci.sh`）。")
    out.append("")
    out.append("**每个格子只问一件事：这一行要不要改？** 其余（是否登记、是否有决策号、")
    out.append("决策号是否在台账里、内核签名是否被改过）全由门禁机检，不会问到你头上。")
    out.append("**One question per row: does this line change?** Everything else is machine-checked.")
    out.append("")
    out.append("## 内核签名 / Kernel signature")
    out.append("")
    out.append("```c")
    out.append(contract.get("kernel_signature", ""))
    out.append("```")
    out.append("")
    decisions = contract.get("kernel_signature_decisions") or []
    if decisions:
        out.append("Decisions: " + ", ".join(f"`{d}`" for d in decisions))
        out.append("")
    for name in sorted(contract.get("structs", {})):
        entry = contract["structs"][name]
        out.append(f"## `{name}`")
        out.append("")
        if entry.get("decision"):
            out.append(f"Struct decision: `{entry['decision']}`")
            out.append("")
        out.append("| # | 字段 / field | 决策 / decided by | 它为什么在那儿 / why it exists | 要改吗 / change? |")
        out.append("|---|---|---|---|---|")
        for k, f in enumerate(entry.get("fields", []), 1):
            why = str(f.get("why", "")).replace("|", "\\|")
            out.append(f"| {k} | `{f.get('field', '')}` | `{f.get('decision', '')}` | {why} | ☐ |")
        out.append("")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--emit-checklist", action="store_true", help="write CONTRACT-CHECKLIST.md")
    parser.add_argument("--check-checklist", action="store_true", help="fail if it has drifted")
    args = parser.parse_args()

    if args.emit_checklist or args.check_checklist:
        want = render_checklist(load_contract())
        if args.emit_checklist:
            CHECKLIST.write_text(want, encoding="utf-8")
            print(f"[contract-surface] wrote {CHECKLIST.relative_to(ROOT)}")
            return 0
        have = CHECKLIST.read_text(encoding="utf-8") if CHECKLIST.is_file() else ""
        if have != want:
            print("[contract-surface] FAIL CONTRACT-CHECKLIST.md is stale; run --emit-checklist")
            return 1
        print("[contract-surface] checklist OK (in step with contract-surfaces.json)")
        return 0

    if args.selftest:
        failures = selftest()
        for line in failures:
            print(f"[contract-surface] FAIL {line}")
        if failures:
            return 1
        print("[contract-surface] selftest OK (6 rules, 7 fixtures)")
        return 0

    contract = load_contract()
    ids = ledger_ids()
    problems = check(contract, tree_texts(contract), ids)
    # C5: the checklist is a rendering of the JSON, so it cannot drift from it.
    # C5：清单是 JSON 的渲染结果，所以不能与它不同步。
    want = render_checklist(contract)
    have = CHECKLIST.read_text(encoding="utf-8") if CHECKLIST.is_file() else ""
    if have != want:
        problems.append("CONTRACT-CHECKLIST.md is stale; run --emit-checklist (C5)")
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
