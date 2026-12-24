#!/usr/bin/env python3
"""C-05 -- keep the budget/stack/specialization evidence ledger present and honest.

Rules:
  M1 budget.json covers at least three landing models, each with train and eval.
  M2 stack_usage.json records its host measurement recipe and positive limits.
  M3 the A2.5 record has all 3 workloads x 2 dtypes x 3 variants, equal checksums,
     positive instruction/host/code-size/compile-time fields, and a claim level
     explicitly below L4/L5 (engineering note only).
  M4 README names the specialization harness and the product tests still reconcile
     the plan report with actual workspace/state/constants leg usage.
  M5 the per-op cost record covers the default f32 ops and selected i8 ops for
     scalar and arm_neon tiers, and its claim stays instruction counts only.
  M6 the capability-table flash record matches the generated include digest and
     contains positive Cortex-M23/M4 object-section measurements below L4/L5.
  M7 the MiniMind plan record names the real model digest and probe digest,
     proves the default profile deficit vs the SoC profile fit, and keeps the
     bound-workspace arithmetic honest below L4/L5.
  M8 the MiniMind forward record proves the real F16 prompt forward ran under
     the SoC profile and matched the torch float32 reference within tolerance
     with matching argmax, below L4/L5.
  M9 the MiniMind INT4 record proves the real weights-only INT4 prompt forward
     ran through dequantize_i4 boundary nodes, kept packed/scales/dequantized
     byte accounting honest, matched the torch float32 reference on the same
     decoded weights, and stayed below L4/L5.
  M10 the MiniMind SoC run record proves the same real F16 prompt forward ran
     in a static AArch64 house-toolchain binary under qemu-aarch64, matched the
     torch reference within tolerance, and stayed below L4/L5 with no chip
     performance claim.

C-05：让预算、栈与编译期特化证据台账存在且诚实。M1 预算至少覆盖三个落地
模型且各有 train/eval；M2 栈记录宿主量法与正上限；M3 A2.5 记录覆盖全矩阵、校验和
一致、指标为正且分级明确低于 L4/L5；M4 README 点名特化夹具，产品测试仍对账
plan report 与实际 workspace/state/constants 腿用量；M5 per-op 成本记录覆盖
default f32 行与选定的 i8 行、scalar/arm_neon 两档，并保持只作指令计数的分级；
M6 能力表 flash 记录；M7 MiniMind 真实结构 plan 记录；M8 真实 F16 前向；
M9 真实 INT4 权重前向（dequantize_i4 边界、打包字节账与精度）；M10 真实 F16 前向在
house AArch64 静态工具链 + qemu-aarch64 上的目标侧运行证据。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUDGET = ROOT / ".github/project/budget.json"
STACK = ROOT / ".github/project/stack_usage.json"
A25 = ROOT / ".github/project/qa/measure/a2_5_dtype_specialization.json"
PEROP = ROOT / ".github/project/qa/measure/per_op_cost.json"
CAPFLASH = ROOT / ".github/project/qa/measure/capability_flash.json"
CAPFLASH_SOURCE = ROOT / "src" / "kernel" / "kernel_capability_generated.inc"
MINIMIND_PLAN = ROOT / ".github/project/qa/measure/minimind_plan.json"
MINIMIND_PROBE = ROOT / ".github/project/qa/prep/minimind_plan_probe.py"
MINIMIND_FORWARD = ROOT / ".github/project/qa/measure/minimind_forward.json"
MINIMIND_FORWARD_PROBE = ROOT / ".github/project/qa/prep/minimind_forward_probe.py"
MINIMIND_INT4 = ROOT / ".github/project/qa/measure/minimind_int4.json"
MINIMIND_INT4_PROBE = ROOT / ".github/project/qa/prep/minimind_int4_probe.py"
MINIMIND_SOC = ROOT / ".github/project/qa/measure/minimind_soc_run.json"
MINIMIND_SOC_PROBE = ROOT / ".github/project/qa/prep/minimind_soc_run_probe.py"
MINIMIND_MODEL_SHA = "3adf69402b5d22e693151cabadc12528f923c4ba6bf343738aaf13f0892162e8"
MEASURE_README = ROOT / ".github/project/qa/measure/README.md"
BRIDGE_TEST = ROOT / "test_package/test/unit/graph_blob_bridge.cpp"
EXTERNAL_TEST = ROOT / "test_package/test/unit/external_weights.cpp"

WORKLOADS = {"add", "fc", "conv"}
DTYPES = {"f32", "i8"}
VARIANTS = {"generic", "if_constexpr", "split"}
PEROP_F32 = {
    "add", "sub", "mul", "div", "maximum", "minimum", "leaky_relu", "relu",
    "scale", "shift", "exp", "tanh", "sigmoid", "rsqrt", "sum", "max", "copy",
    "dwconv3x3",
}
PEROP_I8 = {"add", "sub", "relu", "max", "copy", "softmax_row"}
PEROP_TIERS = {"scalar", "arm_neon"}


def check_budget(budget):
    problems = []
    rows = budget.get("rows") if isinstance(budget, dict) else None
    if not isinstance(rows, list) or not rows:
        return ["M1 budget: no rows"]
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            problems.append("M1 budget: row is not an object")
            continue
        by_id.setdefault(row.get("id"), set()).add(row.get("mode"))
    if len(by_id) < 3:
        problems.append(f"M1 budget: fewer than 3 landing models ({len(by_id)})")
    for model, modes in sorted(by_id.items()):
        if modes != {"train", "eval"}:
            problems.append(f"M1 budget: {model} lacks both train and eval rows ({sorted(modes)})")
    return problems


def check_stack(stack):
    problems = []
    if not isinstance(stack, dict):
        return ["M2 stack_usage: not an object"]
    measured = stack.get("measured_with")
    limits = stack.get("limits")
    if not isinstance(measured, dict) or not measured.get("cc") or not measured.get("optimisation"):
        problems.append("M2 stack_usage: missing measured_with cc/optimisation")
    if not isinstance(limits, dict) or not all(
        isinstance(limits.get(k), int) and limits[k] > 0 for k in ("per_function_bytes", "per_tu_bytes")
    ):
        problems.append("M2 stack_usage: limits must be positive integers")
    return problems


def check_a25(record):
    problems = []
    if not isinstance(record, dict) or record.get("schema") != 1:
        return ["M3 a2.5: missing schema 1 record"]
    claim = str(record.get("claim_level", ""))
    if "below L4/L5" not in claim:
        problems.append("M3 a2.5: claim_level must stay below L4/L5")
    if record.get("checksums_equal") is not True:
        problems.append("M3 a2.5: checksums_equal must be true")
    variants = record.get("variants")
    if not isinstance(variants, dict) or set(variants) != VARIANTS:
        problems.append("M3 a2.5: variants must be generic/if_constexpr/split")
    rows = record.get("rows")
    if not isinstance(rows, list):
        return problems + ["M3 a2.5: no rows"]
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            problems.append("M3 a2.5: non-object row")
            continue
        seen.add((row.get("workload"), row.get("dtype"), row.get("variant")))
        for key in ("arm_instr_per_unit", "host_ns_per_rep", "arm_text_bytes", "host_compile_ms_median"):
            value = row.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                problems.append(f"M3 a2.5: {row.get('workload')}/{row.get('dtype')}/{row.get('variant')} "
                                f"missing positive {key}")
    expected = {(w, d, v) for w in WORKLOADS for d in DTYPES for v in VARIANTS}
    if seen != expected:
        missing = sorted(expected - seen)
        problems.append(f"M3 a2.5: row matrix incomplete, missing {missing[:4]}")
    # Steady-state template vs split codegen must agree on instruction counts when the same
    # template bodies are compiled; a drift means the harness stopped comparing like with like.
    by_key = {(r.get("workload"), r.get("dtype"), r.get("variant")): r for r in rows if isinstance(r, dict)}
    for workload in sorted(WORKLOADS):
        for dtype in sorted(DTYPES):
            ic = by_key.get((workload, dtype, "if_constexpr"))
            sp = by_key.get((workload, dtype, "split"))
            if ic and sp and abs(float(ic.get("arm_instr_per_unit", 0)) - float(sp.get("arm_instr_per_unit", 0))) > 1e-6:
                problems.append(f"M3 a2.5: {workload}/{dtype} if_constexpr and split instruction counts diverged")
    return problems


def check_per_op(record):
    problems = []
    if not isinstance(record, dict) or record.get("schema") != 1:
        return ["M5 per_op: missing schema 1 record"]
    claim = str(record.get("claim_level", ""))
    if "below L4/L5" not in claim or "no timing" not in claim:
        problems.append("M5 per_op: claim_level must stay below L4/L5 and make no timing claim")
    for key in ("target", "cpu", "toolchain", "qemu", "source", "harness"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            problems.append(f"M5 per_op: missing provenance field {key}")
    commands = record.get("commands")
    if not isinstance(commands, list) or not all(isinstance(c, str) and c.strip() for c in commands):
        problems.append("M5 per_op: missing commands")
    rows = record.get("rows")
    if not isinstance(rows, list):
        return problems + ["M5 per_op: no rows"]
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            problems.append("M5 per_op: non-object row")
            continue
        key = (row.get("op"), row.get("dtype"), row.get("tier"))
        if key in seen:
            problems.append(f"M5 per_op: duplicate row {key}")
        seen.add(key)
        if row.get("tier") not in PEROP_TIERS or row.get("dtype") not in DTYPES:
            problems.append(f"M5 per_op: invalid tier/dtype in {key}")
        has_metric = "instr_per_elem" in row
        is_missing = row.get("missing") is True
        if has_metric and is_missing:
            problems.append(f"M5 per_op: {key} has both metric and missing")
        elif not has_metric and not is_missing:
            problems.append(f"M5 per_op: {key} must have either instr_per_elem or missing=true")
        if has_metric:
            value = row.get("instr_per_elem")
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                problems.append(f"M5 per_op: {key} missing positive instr_per_elem")
    expected = {(op, "f32", tier) for op in PEROP_F32 for tier in PEROP_TIERS}
    expected |= {(op, "i8", tier) for op in PEROP_I8 for tier in PEROP_TIERS}
    if seen != expected:
        missing = sorted(expected - seen)
        problems.append(f"M5 per_op: row matrix incomplete, missing {missing[:4]}")
    return problems


def check_capability_flash(record):
    problems = []
    if not isinstance(record, dict) or record.get("schema") != 1:
        return ["M6 capability_flash: missing schema 1 record"]
    if record.get("metric") != "kernel_capability_table_flash":
        problems.append("M6 capability_flash: metric must be kernel_capability_table_flash")
    claim = str(record.get("claim_level", ""))
    if "below L4/L5" not in claim or "no runtime" not in claim:
        problems.append("M6 capability_flash: claim_level must stay below L4/L5 with no runtime claim")
    if record.get("source") != "src/kernel/kernel_capability_generated.inc":
        problems.append("M6 capability_flash: source must name the generated include")
    if CAPFLASH_SOURCE.is_file():
        actual = hashlib.sha256(CAPFLASH_SOURCE.read_bytes()).hexdigest()
        if record.get("source_sha256") != actual:
            problems.append("M6 capability_flash: source_sha256 does not match the generated include")
    if record.get("table_rows") != 34:
        problems.append("M6 capability_flash: table_rows must be 34")
    targets = record.get("targets")
    if not isinstance(targets, dict):
        return problems + ["M6 capability_flash: targets must be an object"]
    for name in ("cortex-m23", "cortex-m4"):
        target = targets.get(name)
        if not isinstance(target, dict):
            problems.append(f"M6 capability_flash: missing target {name}")
            continue
        bytes_value = target.get("table_and_strings_bytes")
        if not isinstance(bytes_value, int) or bytes_value <= 0:
            problems.append(f"M6 capability_flash: {name} table_and_strings_bytes must be positive")
        sections = target.get("sections")
        if not isinstance(sections, dict) or not isinstance(
                sections.get(".rodata.kKernelCapabilityRows"), int) or sections[".rodata.kKernelCapabilityRows"] <= 0:
            problems.append(f"M6 capability_flash: {name} lacks generated table section")
        if isinstance(sections, dict):
            total = sum(value for section, value in sections.items()
                        if isinstance(value, int) and (section.startswith(".rodata") or section.startswith(".data")))
            probe = sections.get(".rodata.infr_capability_flash_probe", 0)
            if isinstance(bytes_value, int) and total - probe != bytes_value:
                problems.append(f"M6 capability_flash: {name} section arithmetic disagrees with table_and_strings_bytes")
    return problems


def check_minimind_plan(record):
    problems = []
    if not isinstance(record, dict) or record.get("schema") != 1:
        return ["M7 minimind_plan: missing schema 1 record"]
    if record.get("metric") != "minimind_plan_structure":
        problems.append("M7 minimind_plan: metric must be minimind_plan_structure")
    claim = str(record.get("claim_level", ""))
    if "below L4/L5" not in claim or "no execution" not in claim:
        problems.append("M7 minimind_plan: claim_level must stay below L4/L5 with no execution claim")
    if record.get("source_script") != ".github/project/qa/prep/minimind_plan_probe.py":
        problems.append("M7 minimind_plan: source_script must name the probe")
    if MINIMIND_PROBE.is_file():
        actual = hashlib.sha256(MINIMIND_PROBE.read_bytes()).hexdigest()
        if record.get("source_sha256") != actual:
            problems.append("M7 minimind_plan: source_sha256 does not match the probe")
    model = record.get("model")
    if not isinstance(model, dict):
        return problems + ["M7 minimind_plan: model must be an object"]
    for key, expected in (
            ("id", "minimind-3"), ("source", "jingyaogong/minimind-3"),
            ("architecture", "Qwen3ForCausalLM"), ("dtype", "f16"),
            ("model_sha256", MINIMIND_MODEL_SHA), ("tensor_count", 90),
            ("parameter_count", 63912192), ("weight_bytes", 127824384)):
        if model.get(key) != expected:
            problems.append(f"M7 minimind_plan: model.{key} must be {expected!r}")
    if model.get("tensor_dtypes") != {"F16": 90}:
        problems.append("M7 minimind_plan: tensor_dtypes must be exactly {F16: 90}")
    graph = record.get("graph")
    profiles = record.get("profiles")
    if not isinstance(graph, dict) or not isinstance(profiles, dict):
        return problems + ["M7 minimind_plan: graph/profiles must be objects"]
    if graph.get("slot_count") != 273 or graph.get("node_count") != 179:
        problems.append("M7 minimind_plan: source graph must be 273 slots / 179 nodes")
    if graph.get("external_count") != 90 or graph.get("external_bytes") != 127824384:
        problems.append("M7 minimind_plan: external table must be 90 records / 127824384 B")
    default = profiles.get("default")
    soc = profiles.get("soc-aarch64-linux")
    if not isinstance(default, dict) or not isinstance(soc, dict):
        return problems + ["M7 minimind_plan: default and SoC profiles must be present"]
    if default.get("fits") is not False or default.get("preflight_rc") != 3 or \
            not isinstance(default.get("deficit_slots"), int) or default.get("deficit_slots", 0) <= 0:
        problems.append("M7 minimind_plan: default profile must report a capacity deficit")
    if soc.get("fits") is not True or soc.get("preflight_rc") != 0:
        problems.append("M7 minimind_plan: SoC profile must fit")
    if soc.get("translated_slots") != 289 or soc.get("translated_nodes") != 195 or soc.get("edge_count") != 569:
        problems.append("M7 minimind_plan: translated SoC plan must be 289 slots / 195 nodes / 569 edges")
    if soc.get("p0_rc") != 0 or soc.get("p1_rc") != 0:
        problems.append("M7 minimind_plan: SoC P0/P1 plan reports must succeed")
    if soc.get("external_count") != 90 or soc.get("external_bytes") != 127824384:
        problems.append("M7 minimind_plan: SoC plan external declaration drifted")
    if soc.get("prepack_bytes") != 0:
        problems.append("M7 minimind_plan: prepack_bytes must stay zero for F16 linear weights")
    floor = soc.get("workspace_floor")
    external = soc.get("external_bytes")
    bound = soc.get("bound_workspace_used")
    if not all(isinstance(value, int) for value in (floor, external, bound)):
        problems.append("M7 minimind_plan: workspace arithmetic fields must be integers")
    elif bound <= 0 or bound != floor - external:
        problems.append("M7 minimind_plan: bound_workspace_used must equal workspace_floor - external_bytes")
    if soc.get("bound_state_used") != soc.get("state_floor"):
        problems.append("M7 minimind_plan: bound_state_used must equal state_floor")
    if record.get("target_class") != "soc" or record.get("mcu_fit") is not False:
        problems.append("M7 minimind_plan: MiniMind must be soc with mcu_fit false")
    if record.get("soc_profile") != "soc-aarch64-linux":
        problems.append("M7 minimind_plan: soc_profile must be soc-aarch64-linux")
    caveat = str(record.get("plan_report_caveat", ""))
    if "external" not in caveat:
        problems.append("M7 minimind_plan: plan_report_caveat must name the external-slot workspace caveat")
    return problems


def check_minimind_forward(record):
    problems = []
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        return ["M8 minimind_forward: missing schema 1 record"]
    if record.get("metric") != "minimind_forward_f16":
        problems.append("M8 minimind_forward: metric must be minimind_forward_f16")
    claim = str(record.get("claim_level", ""))
    if "below L4/L5" not in claim or "no chip performance claim" not in claim:
        problems.append("M8 minimind_forward: claim_level must stay below L4/L5 with no chip performance claim")
    if record.get("source_script") != ".github/project/qa/prep/minimind_forward_probe.py":
        problems.append("M8 minimind_forward: source_script must name the forward probe")
    if MINIMIND_FORWARD_PROBE.is_file():
        actual = hashlib.sha256(MINIMIND_FORWARD_PROBE.read_bytes()).hexdigest()
        if record.get("source_script_sha256") != actual:
            problems.append("M8 minimind_forward: source_script_sha256 does not match the probe")
    model = record.get("model")
    if not isinstance(model, dict):
        return problems + ["M8 minimind_forward: model must be an object"]
    for key, expected in (
            ("id", "minimind-3"), ("source", "jingyaogong/minimind-3"),
            ("architecture", "Qwen3ForCausalLM"), ("dtype", "f16"),
            ("model_sha256", MINIMIND_MODEL_SHA), ("parameter_count", 63912192),
            ("weight_bytes", 127824384), ("tokens", [1, 5, 9, 3]), ("positions", 4)):
        if model.get(key) != expected:
            problems.append(f"M8 minimind_forward: model.{key} must be {expected!r}")
    graph = record.get("graph")
    accuracy = record.get("accuracy")
    if not isinstance(graph, dict) or not isinstance(accuracy, dict):
        return problems + ["M8 minimind_forward: graph/accuracy must be objects"]
    for key, expected in (
            ("node_count", 179), ("slot_count", 273), ("external_count", 90),
            ("external_bytes", 127824384), ("profile", "soc-aarch64-linux"),
            ("leaf_elements", 25600), ("forward_rc", 0), ("forward_leaf_dtype", 6)):
        if graph.get(key) != expected:
            problems.append(f"M8 minimind_forward: graph.{key} must be {expected!r}")
    if not isinstance(graph.get("forward_constants"), int) or graph.get("forward_constants") <= 0:
        problems.append("M8 minimind_forward: forward_constants must be positive")
    for key in ("bound_workspace_used", "bound_state_used", "container_bytes"):
        if not isinstance(graph.get(key), int) or graph.get(key) <= 0:
            problems.append(f"M8 minimind_forward: graph.{key} must be positive")
    tolerance = accuracy.get("tolerance_max_abs")
    max_abs = accuracy.get("max_abs")
    if not isinstance(tolerance, (int, float)) or tolerance <= 0:
        problems.append("M8 minimind_forward: tolerance_max_abs must be positive")
    if not isinstance(max_abs, (int, float)) or max_abs < 0:
        problems.append("M8 minimind_forward: max_abs must be non-negative")
    elif isinstance(tolerance, (int, float)) and max_abs > tolerance:
        problems.append("M8 minimind_forward: max_abs exceeds tolerance")
    if accuracy.get("argmax_match") is not True or accuracy.get("accepted") is not True:
        problems.append("M8 minimind_forward: argmax_match and accepted must be true")
    if accuracy.get("argmax_actual") != accuracy.get("argmax_reference"):
        problems.append("M8 minimind_forward: argmax lists must match")
    if not isinstance(accuracy.get("argmax_actual"), list) or len(accuracy.get("argmax_actual")) != 4:
        problems.append("M8 minimind_forward: argmax must cover 4 positions")
    if not str(record.get("not_claimed", "")).strip():
        problems.append("M8 minimind_forward: not_claimed must name the boundary")
    return problems


def check_minimind_int4(record):
    problems = []
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        return ["M9 minimind_int4: missing schema 1 record"]
    if record.get("metric") != "minimind_int4_forward":
        problems.append("M9 minimind_int4: metric must be minimind_int4_forward")
    claim = str(record.get("claim_level", ""))
    if "below L4/L5" not in claim or "no chip performance claim" not in claim:
        problems.append("M9 minimind_int4: claim_level must stay below L4/L5 with no chip performance claim")
    if record.get("source_script") != ".github/project/qa/prep/minimind_int4_probe.py":
        problems.append("M9 minimind_int4: source_script must name the INT4 probe")
    if MINIMIND_INT4_PROBE.is_file():
        actual = hashlib.sha256(MINIMIND_INT4_PROBE.read_bytes()).hexdigest()
        if record.get("source_script_sha256") != actual:
            problems.append("M9 minimind_int4: source_script_sha256 does not match the probe")
    model = record.get("model")
    if not isinstance(model, dict):
        return problems + ["M9 minimind_int4: model must be an object"]
    for key, expected in (
            ("id", "minimind-3"), ("source", "jingyaogong/minimind-3"),
            ("architecture", "Qwen3ForCausalLM"), ("dtype", "f16"),
            ("model_sha256", MINIMIND_MODEL_SHA), ("parameter_count", 63912192),
            ("weight_bytes", 127824384), ("tokens", [1, 5, 9, 3]), ("positions", 4)):
        if model.get(key) != expected:
            problems.append(f"M9 minimind_int4: model.{key} must be {expected!r}")
    quant = record.get("quantization")
    if not isinstance(quant, dict):
        return problems + ["M9 minimind_int4: quantization must be an object"]
    for key, expected in (
            ("format", "int4-group32-offset8-nibbles"), ("group_size", 32),
            ("offset", 8), ("quantized_tensors", 56),
            ("packed_weight_bytes", 29491200), ("scale_bytes", 7372800),
            ("dequantized_f32_bytes", 235929600)):
        if quant.get(key) != expected:
            problems.append(f"M9 minimind_int4: quantization.{key} must be {expected!r}")
    graph = record.get("graph")
    accuracy = record.get("accuracy")
    if not isinstance(graph, dict) or not isinstance(accuracy, dict):
        return problems + ["M9 minimind_int4: graph/accuracy must be objects"]
    for key, expected in (
            ("node_count", 235), ("slot_count", 385), ("external_count", 0),
            ("external_bytes", 0), ("profile", "soc-aarch64-linux"),
            ("leaf_elements", 25600), ("forward_rc", 0), ("forward_leaf_dtype", 1)):
        if graph.get(key) != expected:
            problems.append(f"M9 minimind_int4: graph.{key} must be {expected!r}")
    if not isinstance(graph.get("forward_constants"), int) or graph.get("forward_constants") <= 0:
        problems.append("M9 minimind_int4: forward_constants must be positive")
    for key in ("bound_workspace_used", "bound_state_used", "container_bytes",
                "workspace_bytes", "state_bytes"):
        if not isinstance(graph.get(key), int) or graph.get(key) <= 0:
            problems.append(f"M9 minimind_int4: graph.{key} must be positive")
    if graph.get("bound_workspace_used") != graph.get("workspace_bytes"):
        problems.append("M9 minimind_int4: bound_workspace_used must equal workspace_bytes")
    if graph.get("bound_state_used") != graph.get("state_bytes"):
        problems.append("M9 minimind_int4: bound_state_used must equal state_bytes")
    if isinstance(quant.get("packed_weight_bytes"), int) and isinstance(graph.get("container_bytes"), int):
        if graph["container_bytes"] <= quant["packed_weight_bytes"]:
            problems.append("M9 minimind_int4: container must include more than the packed payload")
    tolerance = accuracy.get("tolerance_max_abs")
    max_abs = accuracy.get("max_abs")
    if not isinstance(tolerance, (int, float)) or tolerance <= 0:
        problems.append("M9 minimind_int4: tolerance_max_abs must be positive")
    if not isinstance(max_abs, (int, float)) or max_abs < 0:
        problems.append("M9 minimind_int4: max_abs must be non-negative")
    elif isinstance(tolerance, (int, float)) and max_abs > tolerance:
        problems.append("M9 minimind_int4: max_abs exceeds tolerance")
    if accuracy.get("argmax_match") is not True or accuracy.get("accepted") is not True:
        problems.append("M9 minimind_int4: argmax_match and accepted must be true")
    if accuracy.get("argmax_actual") != accuracy.get("argmax_reference"):
        problems.append("M9 minimind_int4: argmax lists must match")
    if not isinstance(accuracy.get("argmax_actual"), list) or len(accuracy.get("argmax_actual")) != 4:
        problems.append("M9 minimind_int4: argmax must cover 4 positions")
    host_measurement = record.get("host_measurement")
    if not isinstance(host_measurement, dict):
        problems.append("M9 minimind_int4: host_measurement must be an object")
    else:
        elapsed = host_measurement.get("harness_elapsed_ms")
        if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed <= 0:
            problems.append("M9 minimind_int4: harness_elapsed_ms must be positive")
        scope = host_measurement.get("scope")
        if not isinstance(scope, str) or "not a chip" not in scope:
            problems.append("M9 minimind_int4: host measurement scope must state it is not a chip claim")
    if not str(record.get("not_claimed", "")).strip():
        problems.append("M9 minimind_int4: not_claimed must name the boundary")
    return problems


def check_minimind_soc(record):
    problems = []
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        return ["M10 minimind_soc: missing schema 1 record"]
    if record.get("metric") != "minimind_soc_run_f16":
        problems.append("M10 minimind_soc: metric must be minimind_soc_run_f16")
    claim = str(record.get("claim_level", ""))
    if "below L4/L5" not in claim or "no silicon timing" not in claim:
        problems.append("M10 minimind_soc: claim_level must stay below L4/L5 with no chip timing claim")
    if record.get("source_script") != ".github/project/qa/prep/minimind_soc_run_probe.py":
        problems.append("M10 minimind_soc: source_script must name the SoC run probe")
    if MINIMIND_SOC_PROBE.is_file():
        actual = hashlib.sha256(MINIMIND_SOC_PROBE.read_bytes()).hexdigest()
        if record.get("source_script_sha256") != actual:
            problems.append("M10 minimind_soc: source_script_sha256 does not match the probe")
    target = record.get("target")
    if not isinstance(target, dict):
        return problems + ["M10 minimind_soc: target must be an object"]
    for key, expected in (("board", "aarch64-linux"), ("runner", "qemu-aarch64"),
                          ("cpu", "cortex-a55"), ("static", True)):
        if target.get(key) != expected:
            problems.append(f"M10 minimind_soc: target.{key} must be {expected!r}")
    toolchain = str(target.get("toolchain", ""))
    if "Arm GNU Toolchain" not in toolchain:
        problems.append("M10 minimind_soc: target.toolchain must name the house Arm GNU Toolchain")
    model = record.get("model")
    if not isinstance(model, dict):
        return problems + ["M10 minimind_soc: model must be an object"]
    for key, expected in (
            ("id", "minimind-3"), ("source", "jingyaogong/minimind-3"),
            ("architecture", "Qwen3ForCausalLM"), ("dtype", "f16"),
            ("model_sha256", MINIMIND_MODEL_SHA), ("parameter_count", 63912192),
            ("weight_bytes", 127824384), ("tokens", [1, 5, 9, 3]), ("positions", 4)):
        if model.get(key) != expected:
            problems.append(f"M10 minimind_soc: model.{key} must be {expected!r}")
    graph = record.get("graph")
    accuracy = record.get("accuracy")
    if not isinstance(graph, dict) or not isinstance(accuracy, dict):
        return problems + ["M10 minimind_soc: graph/accuracy must be objects"]
    for key, expected in (
            ("node_count", 179), ("slot_count", 273), ("external_count", 90),
            ("external_bytes", 127824384), ("profile", "soc-aarch64-linux"),
            ("leaf_elements", 25600), ("forward_rc", 0), ("forward_leaf_dtype", 6)):
        if graph.get(key) != expected:
            problems.append(f"M10 minimind_soc: graph.{key} must be {expected!r}")
    if not isinstance(graph.get("forward_constants"), int) or graph.get("forward_constants") <= 0:
        problems.append("M10 minimind_soc: forward_constants must be positive")
    for key in ("bound_workspace_used", "bound_state_used", "container_bytes"):
        if not isinstance(graph.get(key), int) or graph.get(key) <= 0:
            problems.append(f"M10 minimind_soc: graph.{key} must be positive")
    tolerance = accuracy.get("tolerance_max_abs")
    max_abs = accuracy.get("max_abs")
    if not isinstance(tolerance, (int, float)) or tolerance <= 0:
        problems.append("M10 minimind_soc: tolerance_max_abs must be positive")
    if not isinstance(max_abs, (int, float)) or max_abs < 0:
        problems.append("M10 minimind_soc: max_abs must be non-negative")
    elif isinstance(tolerance, (int, float)) and max_abs > tolerance:
        problems.append("M10 minimind_soc: max_abs exceeds tolerance")
    if accuracy.get("argmax_match") is not True or accuracy.get("accepted") is not True:
        problems.append("M10 minimind_soc: argmax_match and accepted must be true")
    if accuracy.get("argmax_actual") != accuracy.get("argmax_reference"):
        problems.append("M10 minimind_soc: argmax lists must match")
    if not isinstance(accuracy.get("argmax_actual"), list) or len(accuracy.get("argmax_actual")) != 4:
        problems.append("M10 minimind_soc: argmax must cover 4 positions")
    if not str(record.get("not_claimed", "")).strip():
        problems.append("M10 minimind_soc: not_claimed must name the boundary")
    return problems


def check_refs(readme, bridge_text, external_text):
    problems = []
    if "measure_dtype_specialization.py" not in readme:
        problems.append("M4 measurement: README lacks measure_dtype_specialization.py")
    if "report.workspace_peak" not in bridge_text or "infr_workspace_used(&workspace)" not in bridge_text:
        problems.append("M4 measurement: graph_blob_bridge lacks report/workspace_used reconciliation")
    if "infr_blob_graph_constants_plan" not in external_text or "infr_state_used" not in external_text:
        problems.append("M4 measurement: external_weights lacks state/constants reconciliation")
    return problems


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit():
    problems = []
    problems += check_budget(_load(BUDGET))
    problems += check_stack(_load(STACK))
    problems += check_a25(_load(A25))
    problems += check_per_op(_load(PEROP))
    problems += check_capability_flash(_load(CAPFLASH))
    problems += check_minimind_plan(_load(MINIMIND_PLAN))
    problems += check_minimind_forward(_load(MINIMIND_FORWARD))
    problems += check_minimind_int4(_load(MINIMIND_INT4))
    problems += check_minimind_soc(_load(MINIMIND_SOC))
    problems += check_refs(
        MEASURE_README.read_text(encoding="utf-8"),
        BRIDGE_TEST.read_text(encoding="utf-8"),
        EXTERNAL_TEST.read_text(encoding="utf-8"),
    )
    for problem in problems:
        print(f"[measurement] {problem}")
    print(f"[measurement] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s))")
    return 0 if not problems else 1


def selftest():
    failures = 0
    budget = _load(BUDGET)
    stack = _load(STACK)
    a25 = _load(A25)
    perop = _load(PEROP)
    minimind_plan = _load(MINIMIND_PLAN)
    minimind_forward = _load(MINIMIND_FORWARD)
    minimind_int4 = _load(MINIMIND_INT4)
    minimind_soc = _load(MINIMIND_SOC)
    capflash = _load(CAPFLASH)
    readme = MEASURE_README.read_text(encoding="utf-8")
    bridge = BRIDGE_TEST.read_text(encoding="utf-8")
    external = EXTERNAL_TEST.read_text(encoding="utf-8")

    def expect(label, problems, phrase):
        nonlocal failures
        ok = (not problems) if phrase is None else any(phrase in p for p in problems)
        if ok:
            print(f"[measurement:selftest] PASS {label}")
        else:
            failures += 1
            print(f"[measurement:selftest] FAIL {label}: {problems}")

    good_budget = copy.deepcopy(budget)
    expect("a consistent budget is green", check_budget(good_budget), None)
    bad = copy.deepcopy(budget)
    bad["rows"] = [r for r in bad["rows"] if r.get("mode") != "eval"]
    expect("a missing eval row is red", check_budget(bad), "lacks both train and eval")
    bad = copy.deepcopy(budget)
    only_one = "mlp3-adapt"
    bad["rows"] = [r for r in bad["rows"] if r.get("id") == only_one]
    expect("fewer than three models is red", check_budget(bad), "fewer than 3 landing models")

    bad = copy.deepcopy(stack)
    bad["limits"] = {"per_function_bytes": 0, "per_tu_bytes": -1}
    expect("non-positive stack limits are red", check_stack(bad), "limits must be positive")
    bad = copy.deepcopy(stack)
    bad.pop("measured_with", None)
    expect("missing stack recipe is red", check_stack(bad), "missing measured_with")

    expect("a complete A2.5 record is green", check_a25(copy.deepcopy(a25)), None)
    bad = copy.deepcopy(a25)
    bad["claim_level"] = "L4 silicon throughput claim"
    expect("an L4/L5 claim level is red", check_a25(bad), "below L4/L5")
    bad = copy.deepcopy(a25)
    bad["checksums_equal"] = False
    expect("a checksum mismatch is red", check_a25(bad), "checksums_equal")
    bad = copy.deepcopy(a25)
    bad["rows"] = bad["rows"][:-1]
    expect("a missing matrix row is red", check_a25(bad), "row matrix incomplete")
    bad = copy.deepcopy(a25)
    for row in bad["rows"]:
        if row.get("variant") == "generic":
            row["arm_instr_per_unit"] = 0
            break
    expect("a non-positive metric is red", check_a25(bad), "missing positive")

    expect("a complete per-op record is green", check_per_op(copy.deepcopy(perop)), None)
    bad = copy.deepcopy(perop)
    bad["rows"] = [r for r in bad["rows"] if not (r.get("op") == "add" and r.get("dtype") == "f32"
                                                 and r.get("tier") == "arm_neon")]
    expect("a missing per-op row is red", check_per_op(bad), "row matrix incomplete")
    bad = copy.deepcopy(perop)
    for row in bad["rows"]:
        if row.get("op") == "copy" and row.get("missing"):
            row["instr_per_elem"] = 1.0
            break
    expect("a row with both metric and missing is red", check_per_op(bad), "both metric and missing")
    bad = copy.deepcopy(perop)
    bad["claim_level"] = "L4 silicon throughput"
    expect("a per-op L4/L5 timing claim is red", check_per_op(bad), "below L4/L5")
    bad = copy.deepcopy(perop)
    bad.pop("qemu", None)
    expect("a per-op record without provenance is red", check_per_op(bad), "provenance field qemu")

    expect("a complete capability-flash record is green",
           check_capability_flash(copy.deepcopy(capflash)), None)
    bad = copy.deepcopy(capflash)
    bad["targets"].pop("cortex-m4", None)
    expect("a capability-flash record without cortex-m4 is red",
           check_capability_flash(bad), "missing target cortex-m4")
    bad = copy.deepcopy(capflash)
    bad["source_sha256"] = "0" * 64
    expect("a stale capability-flash digest is red",
           check_capability_flash(bad), "source_sha256 does not match")
    bad = copy.deepcopy(capflash)
    bad["claim_level"] = "L4 silicon throughput claim"
    expect("a capability-flash L4 claim is red",
           check_capability_flash(bad), "below L4/L5")
    bad = copy.deepcopy(capflash)
    bad["targets"]["cortex-m23"]["table_and_strings_bytes"] += 1
    expect("a capability-flash arithmetic mismatch is red",
           check_capability_flash(bad), "section arithmetic disagrees")
    expect("a complete MiniMind plan record is green",
           check_minimind_plan(copy.deepcopy(minimind_plan)), None)
    bad = copy.deepcopy(minimind_plan)
    bad["model"]["weight_bytes"] -= 2
    expect("a MiniMind weight-byte drift is red",
           check_minimind_plan(bad), "model.weight_bytes")
    bad = copy.deepcopy(minimind_plan)
    bad["profiles"]["default"]["deficit_slots"] = 0
    expect("a MiniMind default profile that claims fit is red",
           check_minimind_plan(bad), "default profile must report a capacity deficit")
    bad = copy.deepcopy(minimind_plan)
    bad["profiles"]["soc-aarch64-linux"]["bound_workspace_used"] += 1
    expect("MiniMind bound workspace arithmetic mismatch is red",
           check_minimind_plan(bad), "bound_workspace_used must equal")
    bad = copy.deepcopy(minimind_plan)
    bad["claim_level"] = "L4 silicon throughput claim"
    expect("a MiniMind plan L4 claim is red",
           check_minimind_plan(bad), "below L4/L5")
    bad = copy.deepcopy(minimind_plan)
    bad["plan_report_caveat"] = "no caveat"
    expect("a MiniMind caveat without external-slot wording is red",
           check_minimind_plan(bad), "plan_report_caveat")

    expect("a complete MiniMind forward record is green",
           check_minimind_forward(copy.deepcopy(minimind_forward)), None)
    bad = copy.deepcopy(minimind_forward)
    bad["source_script_sha256"] = "0" * 64
    expect("a stale MiniMind forward probe digest is red",
           check_minimind_forward(bad), "source_script_sha256 does not match")
    bad = copy.deepcopy(minimind_forward)
    bad["accuracy"]["max_abs"] = bad["accuracy"]["tolerance_max_abs"] + 1.0
    expect("a MiniMind forward over-tolerance result is red",
           check_minimind_forward(bad), "max_abs exceeds tolerance")
    bad = copy.deepcopy(minimind_forward)
    bad["accuracy"]["argmax_match"] = False
    expect("a MiniMind forward argmax mismatch is red",
           check_minimind_forward(bad), "argmax_match and accepted")
    bad = copy.deepcopy(minimind_forward)
    bad["claim_level"] = "L4 silicon throughput claim"
    expect("a MiniMind forward L4 claim is red",
           check_minimind_forward(bad), "below L4/L5")

    expect("a complete MiniMind INT4 record is green",
           check_minimind_int4(copy.deepcopy(minimind_int4)), None)
    bad = copy.deepcopy(minimind_int4)
    bad["source_script_sha256"] = "0" * 64
    expect("a stale MiniMind INT4 probe digest is red",
           check_minimind_int4(bad), "source_script_sha256 does not match")
    bad = copy.deepcopy(minimind_int4)
    bad["quantization"]["packed_weight_bytes"] += 2
    expect("a MiniMind INT4 packed-byte drift is red",
           check_minimind_int4(bad), "packed_weight_bytes")
    bad = copy.deepcopy(minimind_int4)
    bad["accuracy"]["max_abs"] = bad["accuracy"]["tolerance_max_abs"] + 1.0
    expect("a MiniMind INT4 over-tolerance result is red",
           check_minimind_int4(bad), "max_abs exceeds tolerance")
    bad = copy.deepcopy(minimind_int4)
    bad["accuracy"]["argmax_match"] = False
    expect("a MiniMind INT4 argmax mismatch is red",
           check_minimind_int4(bad), "argmax_match and accepted")
    bad = copy.deepcopy(minimind_int4)
    bad["claim_level"] = "L4 silicon throughput claim"
    expect("a MiniMind INT4 L4 claim is red",
           check_minimind_int4(bad), "below L4/L5")
    bad = copy.deepcopy(minimind_int4)
    bad["host_measurement"]["scope"] = "chip timing"
    expect("a MiniMind INT4 host measurement without boundary is red",
           check_minimind_int4(bad), "not a chip")
    bad = copy.deepcopy(minimind_int4)
    bad["graph"]["bound_workspace_used"] += 1
    expect("a MiniMind INT4 workspace reconciliation mismatch is red",
           check_minimind_int4(bad), "bound_workspace_used must equal workspace_bytes")

    expect("a complete MiniMind SoC record is green",
           check_minimind_soc(copy.deepcopy(minimind_soc)), None)
    bad = copy.deepcopy(minimind_soc)
    bad["source_script_sha256"] = "0" * 64
    expect("a stale MiniMind SoC probe digest is red",
           check_minimind_soc(bad), "source_script_sha256 does not match")
    bad = copy.deepcopy(minimind_soc)
    bad["target"]["board"] = "host"
    expect("a MiniMind SoC record without the aarch64 target is red",
           check_minimind_soc(bad), "target.board")
    bad = copy.deepcopy(minimind_soc)
    bad["target"]["toolchain"] = "host gcc"
    expect("a MiniMind SoC record without the house toolchain is red",
           check_minimind_soc(bad), "house Arm GNU Toolchain")
    bad = copy.deepcopy(minimind_soc)
    bad["accuracy"]["max_abs"] = bad["accuracy"]["tolerance_max_abs"] + 1.0
    expect("a MiniMind SoC over-tolerance result is red",
           check_minimind_soc(bad), "max_abs exceeds tolerance")
    bad = copy.deepcopy(minimind_soc)
    bad["accuracy"]["argmax_match"] = False
    expect("a MiniMind SoC argmax mismatch is red",
           check_minimind_soc(bad), "argmax_match and accepted")
    bad = copy.deepcopy(minimind_soc)
    bad["claim_level"] = "L4 silicon throughput claim"
    expect("a MiniMind SoC L4 claim is red",
           check_minimind_soc(bad), "below L4/L5")

    expect("a clean reference set is green", check_refs(readme, bridge, external), None)
    expect("a README without the harness is red",
           check_refs(readme.replace("measure_dtype_specialization.py", "removed"), bridge, external),
           "README lacks measure_dtype_specialization.py")
    expect("a bridge without workspace reconciliation is red",
           check_refs(readme, bridge.replace("report.workspace_peak", "removed"), external),
           "graph_blob_bridge lacks")
    expect("external weights without state reconciliation is red",
           check_refs(readme, bridge, external.replace("infr_state_used", "removed")),
           "external_weights lacks")

    print(f"[measurement:selftest] {'OK' if not failures else 'FAIL'} ({failures} failure(s))")
    return 0 if not failures else 1


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    return selftest() if args.selftest else audit()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
