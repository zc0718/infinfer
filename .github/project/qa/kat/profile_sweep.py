#!/usr/bin/env python3
"""profile_sweep.py -- local-only profile build/run sweep with house toolchains.

For each selected metadata build profile that references a board, this heavy check:

  1. validates the profile through `profile_gate.py` (single source of limits/id/hash);
  2. cross-compiles the whole library for that board profile with the board's house
     `arm-toolchain`/`rv-toolchain` compiler (version-probe resolved) when the board
     is an ARM bare-metal board;
  3. builds and runs the self-comparing `profile` KAT chain on the board through
     `run_kat.py --profile <id>`, which checks `infr_runtime_limits()`, the
     `HET_PROFILE_ID/HASH` identity, and over-capacity graph rejection on target;
  4. reads the target ELF section sizes (`.text/.rodata/.data/.bss`) and target
     `-fstack-usage` max static frame with the same house toolchain and records
     PASS/FAIL, predicted profile budgets vs observed sections, and a
     recommendation without editing repository profile data.  Each record also
     folds the A2.5 specialization measurement against the profile's
     ``template_flash_bytes``/``template_compile_ms`` budgets.  ``--grid-slots``
     additionally runs target parameter-grid candidates with overridden
     ``INFR_GRAPH_MAX_SLOTS/NODES`` defines; ``--selftest`` proves the
     template-budget verdicts and missing-record cases can fail.

``--plan-demand`` closes the A6.5 demand-driven search: it reads a traceable product
plan/preflight demand record (or a committed MiniMind plan summary), evaluates the
committed profile and the slot/node candidate grid, marks the structural fits and
deficits, runs the target ``profile`` KAT chain and section/stack measurements for
each board-backed candidate, applies the profile's flash/arena/stack/template
budgets, and writes the feasible region, Pareto frontier, minimum feasible candidate
and a proposed profile overlay into the JSON record.  It never writes back to
``metadata.json`` and does not add runtime auto-selection or automatic profile
ownership.

The output is a JSON record (default `workspace/audit/profile-sweep.json`).  It is
local-only heavy evidence: it is not part of `ci.sh`, does not run in the project-gates
job, and does not claim L4/L5 performance.  The host emit/check inside `run_kat.py`
remains x86_64-native; target compilation and execution always resolve house toolchains
through the board record.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
PROJECT = ROOT / ".github" / "project"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))
import profile_gate  # noqa: E402
import run_kat  # noqa: E402


def _cache_build() -> pathlib.Path:
    cache = (pathlib.Path(os.environ.get("INFRINFER_QA_CACHE",
                                         pathlib.Path.home() / ".cache" / "infinfer" / "qa"))
             / hashlib.sha256(str(ROOT).encode("utf-8")).hexdigest()[:8])
    return cache / "build"


def _size_tool(board: dict) -> pathlib.Path | None:
    toolchain = board.get("toolchain") if isinstance(board.get("toolchain"), dict) else {}
    triplet = str(toolchain.get("triplet") or "")
    probe = str(toolchain.get("version_probe") or "")
    if not triplet:
        return None
    if triplet == "arm-none-eabi":
        gcc = run_kat.tool_for("ARM_EABI_BIN", "arm-*", "arm-none-eabi-gcc", probe)
        size_name = "arm-none-eabi-size"
    elif triplet.startswith("riscv"):
        gcc = run_kat.tool_for("RV_ELF_BIN", "rv-*", f"{triplet}-gcc", probe)
        size_name = f"{triplet}-size"
    else:
        gcc = run_kat.tool_for("ARM_LINUX_BIN", "arm-t*", f"{triplet}-gcc", probe)
        size_name = f"{triplet}-size"
    tool = gcc.parent / size_name
    return tool if tool.is_file() else None


def _sections(size_tool: pathlib.Path | None, elf: pathlib.Path) -> dict:
    if size_tool is None or not elf.is_file():
        return {}
    done = subprocess.run([str(size_tool), "-A", str(elf)], capture_output=True, text=True,
                          check=False)
    if done.returncode != 0:
        return {}
    sections = {}
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("."):
            try:
                sections[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return sections


def _run(cmd: list[str]) -> tuple[int, str]:
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    return done.returncode, (done.stdout + done.stderr)[-4000:]


SU_LINE = re.compile(r"^(?P<path>.*):(?P<line>\d+):(?P<col>\d+):(?P<function>.*)\t"
                     r"(?P<bytes>\d+)\t(?P<qual>.*)$")


def _stack_usage() -> dict:
    records = []
    for su in sorted(_cache_build().glob("profile_*.su")):
        for raw in su.read_text(encoding="utf-8", errors="replace").splitlines():
            match = SU_LINE.match(raw)
            if match:
                records.append({
                    "function": match.group("function"),
                    "line": int(match.group("line")),
                    "bytes": int(match.group("bytes")),
                })
    if not records:
        return {
            "stack_bytes": 0,
            "stack_frames": 0,
            "stack_basis": "target -fstack-usage found no .su records",
        }
    top = max(records, key=lambda record: record["bytes"])
    return {
        "stack_bytes": top["bytes"],
        "stack_frames": len(records),
        "stack_max_frame_function": top["function"],
        "stack_max_frame_line": top["line"],
        "stack_basis": "target -fstack-usage max static frame (not a call-graph total)",
    }


def _parse_grid(text: str) -> tuple[int, ...]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise ValueError("grid limits must be positive")
        values.append(value)
    return tuple(values)


def _board_stem(board_id: str) -> str:
    for path in sorted((HERE.parent / "boards").glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("id") == board_id:
            return path.stem
    return board_id


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _nonnegative_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _input_path(text: str) -> pathlib.Path:
    path = pathlib.Path(text)
    return path if path.is_absolute() else ROOT / path


def _display_path(path: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def parse_plan_demand(document: dict, source_label: str, source_sha256: str = "") -> dict:
    """Normalise a product plan/preflight demand record or MiniMind summary."""
    if not isinstance(document, dict):
        raise ValueError("plan demand must be a JSON object")
    method = document.get("method")
    claim_level = document.get("claim_level")
    if "required_slots" in document or "required_nodes" in document:
        slots = document.get("required_slots")
        nodes = document.get("required_nodes")
        if not _positive_int(slots) or not _positive_int(nodes):
            raise ValueError("plan demand required_slots/required_nodes must be positive integers")
        if not isinstance(method, str) or not method.strip():
            raise ValueError("plan demand must declare non-empty 'method' provenance")
        workspace = document.get("workspace_bytes")
        state = document.get("state_bytes")
        if workspace is not None and not _nonnegative_int(workspace):
            raise ValueError("plan demand workspace_bytes must be a non-negative integer")
        if state is not None and not _nonnegative_int(state):
            raise ValueError("plan demand state_bytes must be a non-negative integer")
        name = document.get("name")
        return {
            "name": name if isinstance(name, str) and name else source_label,
            "required_slots": slots,
            "required_nodes": nodes,
            "workspace_bytes": workspace,
            "state_bytes": state,
            "method": method.strip(),
            "claim_level": claim_level if isinstance(claim_level, str) else None,
            "source": source_label,
            "source_sha256": source_sha256,
        }
    profiles = document.get("profiles")
    if document.get("metric") == "minimind_plan_structure" or isinstance(profiles, dict):
        translated = []
        if isinstance(profiles, dict):
            for pid, record in sorted(profiles.items()):
                if not isinstance(record, dict):
                    continue
                if "translated_slots" not in record or "translated_nodes" not in record:
                    continue
                slots = record.get("translated_slots")
                nodes = record.get("translated_nodes")
                if not _positive_int(slots) or not _positive_int(nodes):
                    raise ValueError(
                        f"plan demand profile '{pid}' translated counts must be positive integers")
                translated.append((pid, record, slots, nodes))
        if not translated:
            raise ValueError(
                "plan demand has no translated_slots/translated_nodes product preflight summary")
        pairs = {(slots, nodes) for _, _, slots, nodes in translated}
        if len(pairs) != 1:
            raise ValueError("plan demand profiles disagree on translated slot/node counts")
        pid, record, slots, nodes = translated[0]
        workspace = record.get("bound_workspace_used")
        state = record.get("bound_state_used")
        if workspace is not None and not _nonnegative_int(workspace):
            raise ValueError(
                f"plan demand profile '{pid}' bound_workspace_used must be a non-negative integer")
        if state is not None and not _nonnegative_int(state):
            raise ValueError(
                f"plan demand profile '{pid}' bound_state_used must be a non-negative integer")
        provenance = method if isinstance(method, str) and method.strip() \
            else document.get("source_script")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError(
                "plan demand summary must declare method or source_script provenance")
        graph = document.get("graph") if isinstance(document.get("graph"), dict) else {}
        source_graph = {
            key: graph[key] for key in (
                "slot_count", "node_count", "external_count", "external_bytes", "container_bytes")
            if key in graph
        }
        return {
            "name": str(document.get("metric") or source_label),
            "required_slots": slots,
            "required_nodes": nodes,
            "workspace_bytes": workspace,
            "state_bytes": state,
            "method": provenance.strip(),
            "claim_level": claim_level if isinstance(claim_level, str) else None,
            "source": source_label,
            "source_sha256": source_sha256,
            "provenance_profile": pid,
            "source_graph": source_graph,
            "caveat": document.get("plan_report_caveat")
            if isinstance(document.get("plan_report_caveat"), str) else None,
        }
    raise ValueError(
        "unsupported plan demand document; expected required_slots/required_nodes "
        "or a product plan summary with translated_slots/translated_nodes")


def load_plan_demand(path_text: str) -> dict:
    path = _input_path(path_text)
    if not path.is_file():
        raise ValueError(f"plan demand file not found: {path}")
    raw = path.read_bytes()
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"plan demand is not valid JSON: {exc}") from exc
    return parse_plan_demand(document, _display_path(path), hashlib.sha256(raw).hexdigest())


def _parse_candidate_pairs(values: list[str]) -> tuple[tuple[int, int], ...]:
    pairs = []
    for text in values:
        left, sep, right = text.partition(":")
        if not sep:
            raise ValueError("--candidate expects SLOTS:NODES")
        try:
            slots = int(left)
            nodes = int(right)
        except ValueError as exc:
            raise ValueError("--candidate values must be integers") from exc
        if slots <= 0 or nodes <= 0:
            raise ValueError("--candidate values must be positive")
        pairs.append((slots, nodes))
    return tuple(pairs)


def _first_fit(values, required: int) -> int | None:
    """Smallest value in the sorted grid at or above ``required`` (binary search)."""
    ordered = sorted({int(value) for value in values})
    lo = 0
    hi = len(ordered)
    while lo < hi:
        mid = (lo + hi) // 2
        if ordered[mid] >= required:
            hi = mid
        else:
            lo = mid + 1
    return ordered[lo] if lo < len(ordered) else None


def candidate_pairs_for_profile(effective: dict, grid_slots: tuple[int, ...],
                                grid_nodes: tuple[int, ...],
                                candidate_pairs: tuple[tuple[int, int], ...],
                                allow_grid: bool = True) -> list[dict]:
    limits = effective.get("limits") or {}
    base_slots = int(limits.get("graph_max_slots") or 0)
    base_nodes = int(limits.get("graph_max_nodes") or 0)
    pairs = [{"graph_max_slots": base_slots, "graph_max_nodes": base_nodes,
              "kind": "committed"}]
    if not allow_grid:
        return pairs
    generated = []
    if candidate_pairs:
        generated = list(candidate_pairs)
    else:
        slots_values = tuple(grid_slots) if grid_slots else ()
        nodes_values = tuple(grid_nodes) if grid_nodes else ()
        if slots_values and nodes_values:
            generated = [(slots, nodes) for slots in slots_values for nodes in nodes_values]
        elif slots_values:
            generated = [(slots, slots) for slots in slots_values]
        elif nodes_values:
            generated = [(base_slots, nodes) for nodes in nodes_values]
    seen = {(base_slots, base_nodes)}
    for slots, nodes in sorted(set(generated)):
        if (slots, nodes) in seen:
            continue
        seen.add((slots, nodes))
        pairs.append({"graph_max_slots": slots, "graph_max_nodes": nodes, "kind": "grid"})
    return pairs


def _budget_check(limit, observed, basis: str) -> dict:
    limit = int(limit or 0)
    if limit <= 0:
        return {"limit": limit, "observed": observed, "verdict": "BUDGET_UNSET",
                "basis": basis}
    if observed is None:
        return {"limit": limit, "observed": None, "verdict": "NO_MEASUREMENT",
                "basis": basis}
    observed = int(observed)
    return {"limit": limit, "observed": observed,
            "verdict": "OVER_BUDGET" if observed > limit else "WITHIN_BUDGET",
            "basis": basis}


def budget_report(budget: dict | None, measured: dict | None, demand: dict) -> dict:
    budget = budget or {}
    measured = measured or {}
    target_pass = measured.get("status") == "PASS"
    workspace = demand.get("workspace_bytes")
    checks = {
        "flash": _budget_check(
            budget.get("flash_bytes"),
            measured.get("flash_bytes") if target_pass else None,
            "ELF .text+.rodata+.data vs profile flash_bytes"),
        "static_ram": _budget_check(
            budget.get("arena_bytes"),
            measured.get("ram_bytes") if target_pass else None,
            "ELF .data+.bss vs profile arena_bytes (legacy sweep basis; KAT image includes chain fixtures)"),
        "plan_workspace": _budget_check(
            budget.get("arena_bytes"), workspace,
            "plan bound workspace_bytes vs profile arena_bytes"),
        "stack": _budget_check(
            budget.get("stack_bytes"),
            measured.get("stack_bytes") if target_pass else None,
            "target -fstack-usage max static frame vs profile stack_bytes (not a call-graph total)"),
    }
    over = []
    for name, check in checks.items():
        if check["verdict"] == "OVER_BUDGET":
            over.append(f"{name} {check['observed']} > budget {check['limit']}")
    verdicts = [check["verdict"] for check in checks.values()]
    if over:
        overall = "OVER_BUDGET"
    elif "WITHIN_BUDGET" in verdicts:
        overall = "WITHIN_BUDGET"
    elif "BUDGET_UNSET" in verdicts:
        overall = "BUDGET_UNSET"
    else:
        overall = "NO_MEASUREMENT"
    return {"checks": checks, "over_budget": over, "verdict": overall}


def evaluate_candidate(demand: dict, profile_id: str, slots: int, nodes: int,
                       budget: dict, target: dict, kind: str = "grid",
                       template_verdict: str | None = None) -> dict:
    required_slots = int(demand["required_slots"])
    required_nodes = int(demand["required_nodes"])
    fits = slots >= required_slots and nodes >= required_nodes
    budgets = budget_report(budget, target, demand)
    reasons = []
    if not fits:
        reasons.append(
            f"capacity deficit slots={max(0, required_slots - slots)} "
            f"nodes={max(0, required_nodes - nodes)}")
    if target.get("status") != "PASS":
        reasons.append(f"target profile KAT status {target.get('status', 'SKIP')}")
    if budgets["over_budget"]:
        reasons.extend(budgets["over_budget"])
    workspace = demand.get("workspace_bytes")
    arena_limit = int((budget or {}).get("arena_bytes") or 0)
    headroom = None
    if workspace is not None and arena_limit > 0:
        headroom = arena_limit - int(workspace)
    return {
        "id": f"{profile_id}:{slots}x{nodes}:{kind}",
        "profile": profile_id,
        "candidate": kind,
        "graph_max_slots": slots,
        "graph_max_nodes": nodes,
        "required_slots": required_slots,
        "required_nodes": required_nodes,
        "available_slots": slots,
        "available_nodes": nodes,
        "deficit_slots": max(0, required_slots - slots),
        "deficit_nodes": max(0, required_nodes - nodes),
        "fits": fits,
        "target_status": target.get("status", "SKIP"),
        "kat_rc": target.get("kat_rc"),
        "target": target,
        "flash_bytes": target.get("flash_bytes") if target.get("status") == "PASS" else None,
        "ram_bytes": target.get("ram_bytes") if target.get("status") == "PASS" else None,
        "stack_bytes": target.get("stack_bytes") if target.get("status") == "PASS" else None,
        "budget": budgets,
        "plan_workspace_headroom_bytes": headroom,
        "template_specialization_verdict": template_verdict,
        "feasible": not reasons,
        "rejection_reasons": reasons,
    }


def candidate_summary(candidate: dict) -> dict:
    keys = (
        "id", "profile", "candidate", "graph_max_slots", "graph_max_nodes",
        "required_slots", "required_nodes", "deficit_slots", "deficit_nodes",
        "fits", "target_status", "feasible", "flash_bytes", "ram_bytes",
        "stack_bytes", "plan_workspace_headroom_bytes",
    )
    summary = {key: candidate.get(key) for key in keys}
    summary["budget_verdict"] = (candidate.get("budget") or {}).get("verdict")
    summary["over_budget"] = (candidate.get("budget") or {}).get("over_budget", [])
    return summary


def select_min_candidate(candidates: list[dict], feasible_only: bool) -> dict | None:
    pool = [candidate for candidate in candidates
            if candidate.get("fits") and (candidate.get("feasible") or not feasible_only)]
    if not pool:
        return None
    return min(pool, key=lambda c: (
        c["graph_max_slots"], c["graph_max_nodes"], c["profile"], c["candidate"]))


def select_min_feasible(candidates: list[dict]) -> dict | None:
    return select_min_candidate(candidates, feasible_only=True)


def pareto_frontier(candidates: list[dict]) -> list[dict]:
    feasible = [candidate for candidate in candidates if candidate.get("feasible")]

    def dims(candidate: dict) -> tuple[int, int, int, int, int]:
        return (
            int(candidate["graph_max_slots"]),
            int(candidate["graph_max_nodes"]),
            int(candidate.get("flash_bytes") or 0),
            int(candidate.get("ram_bytes") or 0),
            int(candidate.get("stack_bytes") or 0),
        )

    frontier = []
    for candidate in feasible:
        vector = dims(candidate)
        dominated = False
        for other in feasible:
            if other is candidate:
                continue
            other_vector = dims(other)
            if all(a <= b for a, b in zip(other_vector, vector)) and any(
                    a < b for a, b in zip(other_vector, vector)):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return sorted(frontier, key=lambda c: (dims(c), c["profile"], c["candidate"]))


def _target_from_sweep_entry(entry: dict) -> dict:
    status = entry.get("status", "SKIP")
    target = {
        "status": status,
        "kat_rc": entry.get("kat_rc"),
        "elf": entry.get("elf"),
        "sections": entry.get("sections", {}),
        "flash_bytes": entry.get("flash_bytes"),
        "ram_bytes": entry.get("ram_bytes"),
        "stack_bytes": entry.get("stack_bytes"),
        "stack_frames": entry.get("stack_frames"),
        "stack_max_frame_function": entry.get("stack_max_frame_function"),
        "stack_max_frame_line": entry.get("stack_max_frame_line"),
        "stack_basis": entry.get("stack_basis"),
        "reason": entry.get("reason", ""),
        "tail": entry.get("kat_tail", []),
    }
    if status != "PASS":
        for key in ("flash_bytes", "ram_bytes", "stack_bytes"):
            target[key] = None
    return target


def _sweep_grid_target(profile_id: str, board_stem: str | None, board: dict | None,
                       slots: int, nodes: int, base_entry: dict) -> dict:
    if not board_stem or not isinstance(board, dict):
        return {"status": "SKIP", "kat_rc": None, "reason": "profile has no board reference"}
    chains = board.get("chains")
    if isinstance(chains, list) and "profile" not in chains:
        return {"status": "SKIP", "kat_rc": None,
                "reason": f"board '{board_stem}' does not declare the profile chain"}
    if base_entry.get("status") == "FAIL":
        return {"status": "SKIP", "kat_rc": None,
                "reason": "base profile sweep failed; candidate target build skipped"}
    for stale in _cache_build().glob("profile_*.su"):
        stale.unlink(missing_ok=True)
    rc, tail = _run([
        sys.executable, str(HERE / "run_kat.py"), "--chain", "profile",
        "--boards", board_stem, "--profile", profile_id, "--no-variants",
        "--stack-usage", "--define", f"INFR_GRAPH_MAX_SLOTS={slots}",
        "--define", f"INFR_GRAPH_MAX_NODES={nodes}",
    ])
    elf = _cache_build() / f"profile_{board_stem.replace('-', '_')}.elf"
    sections = _sections(_size_tool(board), elf)
    stack = _stack_usage()
    target = {
        "status": "PASS" if rc == 0 else "FAIL",
        "kat_rc": rc,
        "elf": str(elf),
        "sections": sections,
        "flash_bytes": sum(sections.get(name, 0) for name in (".text", ".rodata", ".data")),
        "ram_bytes": sum(sections.get(name, 0) for name in (".data", ".bss")),
        "tail": tail.splitlines()[-2:],
        "measurement_basis": "target profile KAT image with base profile identity plus "
                             "INFR_GRAPH_MAX_SLOTS/NODES compile-time defines",
    }
    target.update(stack)
    if rc != 0:
        target["flash_bytes"] = None
        target["ram_bytes"] = None
        target["stack_bytes"] = None
    return target


def profile_overlay(profile_id: str, slots: int, nodes: int, raw_profiles: dict,
                    boards: dict, toolchains: dict) -> tuple[dict | None, str, list[str]]:
    proposed_id = f"{profile_id}-plan-{slots}x{nodes}"
    candidate_id = proposed_id
    suffix = 2
    while candidate_id in raw_profiles:
        candidate_id = f"{proposed_id}-{suffix}"
        suffix += 1
    raw = copy.deepcopy(raw_profiles)
    raw[candidate_id] = {
        "extends": profile_id,
        "defines": {
            "INFR_GRAPH_MAX_SLOTS": slots,
            "INFR_GRAPH_MAX_NODES": nodes,
        },
    }
    effective, problems = profile_gate.resolve_profile(candidate_id, raw, boards, toolchains)
    if problems or effective is None:
        return None, candidate_id, problems
    return effective, candidate_id, []


def sweep_plan_demand(demand: dict, selected: list[str], resolved: dict,
                      records: list[dict], grid_slots: tuple[int, ...] = (),
                      grid_nodes: tuple[int, ...] = (),
                      candidate_pairs: tuple[tuple[int, int], ...] = (),
                      raw_profiles: dict | None = None,
                      boards: dict | None = None,
                      toolchains: dict | None = None) -> dict:
    records_by_profile = {record["profile"]: record for record in records}
    raw_profiles = raw_profiles or {}
    boards = boards or {}
    toolchains = toolchains or {}
    candidates = []
    per_profile = {}
    for profile_id in selected:
        effective = resolved[profile_id]
        base_entry = records_by_profile.get(profile_id, {})
        refs = effective.get("refs") or {}
        board_id = refs.get("board")
        board_stem = _board_stem(board_id) if isinstance(board_id, str) and board_id else None
        board = run_kat.load_board(board_stem) if board_stem else None
        pairs = candidate_pairs_for_profile(
            effective, grid_slots, grid_nodes, candidate_pairs,
            allow_grid=isinstance(board_id, str) and bool(board_id))
        profile_candidates = []
        for pair in pairs:
            slots = int(pair["graph_max_slots"])
            nodes = int(pair["graph_max_nodes"])
            kind = str(pair["kind"])
            if kind == "committed":
                target = _target_from_sweep_entry(base_entry)
            else:
                target = _sweep_grid_target(
                    profile_id, board_stem, board, slots, nodes, base_entry)
            template_verdict = ((base_entry.get("template_specialization") or {})
                                .get("verdict"))
            candidate = evaluate_candidate(
                demand, profile_id, slots, nodes, effective.get("budgets", {}), target,
                kind=kind, template_verdict=template_verdict)
            profile_candidates.append(candidate)
            candidates.append(candidate)
        tested_slots = sorted({c["graph_max_slots"] for c in profile_candidates})
        tested_nodes = sorted({c["graph_max_nodes"] for c in profile_candidates})
        minimum_fit = select_min_candidate(profile_candidates, feasible_only=False)
        minimum_feasible = select_min_feasible(profile_candidates)
        per_profile[profile_id] = {
            "board": board_id,
            "limits": effective.get("limits", {}),
            "candidates": [c["id"] for c in profile_candidates],
            "slots_grid": tested_slots,
            "nodes_grid": tested_nodes,
            "binary_first_fit_slots": _first_fit(
                tested_slots, int(demand["required_slots"])),
            "binary_first_fit_nodes": _first_fit(
                tested_nodes, int(demand["required_nodes"])),
            "minimum_fit": candidate_summary(minimum_fit) if minimum_fit else None,
            "minimum_feasible": candidate_summary(minimum_feasible)
            if minimum_feasible else None,
        }
    minimum_fit = select_min_candidate(candidates, feasible_only=False)
    minimum_feasible = select_min_feasible(candidates)
    structural = [candidate_summary(c) for c in candidates if c.get("fits")]
    verified = [candidate_summary(c) for c in candidates if c.get("feasible")]
    frontier = pareto_frontier(candidates)
    suggestion = {"feasible": False, "auto_apply": False,
                  "required": {"slots": demand["required_slots"],
                               "nodes": demand["required_nodes"],
                               "workspace_bytes": demand.get("workspace_bytes"),
                               "state_bytes": demand.get("state_bytes")},
                  "reason": "no candidate fits the plan demand with target PASS and no "
                            "over-budget check"}
    if minimum_feasible is not None:
        chosen = minimum_feasible
        profile_id = chosen["profile"]
        effective = resolved[profile_id]
        base_limits = effective.get("limits") or {}
        is_committed = (
            chosen["graph_max_slots"] == int(base_limits.get("graph_max_slots") or 0)
            and chosen["graph_max_nodes"] == int(base_limits.get("graph_max_nodes") or 0)
        )
        suggestion = {
            "feasible": True,
            "auto_apply": False,
            "profile": profile_id,
            "candidate_id": chosen["id"],
            "graph_max_slots": chosen["graph_max_slots"],
            "graph_max_nodes": chosen["graph_max_nodes"],
            "headroom": {
                "slots": chosen["graph_max_slots"] - int(demand["required_slots"]),
                "nodes": chosen["graph_max_nodes"] - int(demand["required_nodes"]),
            },
            "target_status": chosen.get("target_status"),
            "budget_verdict": (chosen.get("budget") or {}).get("verdict"),
            "proposed_profile_id": profile_id,
            "proposed_profile": None,
            "effective_sha256": effective.get("effective_sha256"),
            "effective_limits": effective.get("limits", {}),
            "effective_budgets": effective.get("budgets", {}),
            "note": "uses committed profile limits; target identity is pinned",
        }
        if not is_committed:
            effective_overlay, proposed_id, overlay_problems = profile_overlay(
                profile_id, chosen["graph_max_slots"], chosen["graph_max_nodes"],
                raw_profiles, boards, toolchains)
            suggestion.update({
                "proposed_profile_id": proposed_id,
                "proposed_profile": {
                    "extends": profile_id,
                    "defines": {
                        "INFR_GRAPH_MAX_SLOTS": chosen["graph_max_slots"],
                        "INFR_GRAPH_MAX_NODES": chosen["graph_max_nodes"],
                    },
                },
                "note": "grid candidate: target build used the base profile identity with "
                        "compile-time capacity defines; commit the proposed profile and "
                        "re-sweep to pin HET_PROFILE_ID/HASH",
            })
            if effective_overlay is not None:
                suggestion.update({
                    "effective_sha256": effective_overlay.get("effective_sha256"),
                    "effective_limits": effective_overlay.get("limits", {}),
                    "effective_budgets": effective_overlay.get("budgets", {}),
                })
            else:
                suggestion["proposed_profile_error"] = overlay_problems
    return {
        "demand": demand,
        "candidates": candidates,
        "feasible_region": {"structural": structural, "verified": verified},
        "pareto": [candidate_summary(c) for c in frontier],
        "minimum_fit": candidate_summary(minimum_fit) if minimum_fit else None,
        "minimum_feasible": candidate_summary(minimum_feasible)
        if minimum_feasible else None,
        "per_profile": per_profile,
        "suggestion": suggestion,
        "caveats": [
            "candidate grid target builds use the base profile identity (HET_PROFILE_ID/HASH) "
            "plus compile-time INFR_GRAPH_MAX_SLOTS/NODES defines; the proposed profile "
            "overlay hash is computed separately and must be committed and re-swept for a "
            "pinned identity",
            "ELF sections are measured on the profile KAT image; KAT fixtures contribute "
            "static arrays and the stack figure is the max static frame, not a call-graph "
            "total; these are structural evidence, not library-only footprint or L4/L5 claims",
            "plan_workspace is compared with profile arena_bytes when the demand record "
            "provides a bound workspace; unset budgets are reported as BUDGET_UNSET rather "
            "than green",
        ],
    }


TEMPLATE_RECORD = PROJECT / "qa" / "measure" / "a2_5_dtype_specialization.json"
MINIMIND_PLAN_SUMMARY = PROJECT / "qa" / "measure" / "minimind_plan.json"


def template_budget_report(budget: dict, record: dict | None) -> dict:
    """Fold the A2.5 specialization measurement into a profile's template budget.

    The template candidate is ``if_constexpr``; ``split`` is the shipped body and
    ``generic`` is the pre-specialization baseline.  A zero budget means the profile
    has not set a template policy (the defaults before any target measurement), so
    the report says ``BUDGET_UNSET`` rather than implying a green gate.
    """
    report = {
        "source": TEMPLATE_RECORD.relative_to(ROOT).as_posix(),
        "candidate": "if_constexpr",
        "baseline": "split",
        "claim_level": None,
        "variants": {},
        "budget": {
            "template_flash_bytes": int((budget or {}).get("template_flash_bytes") or 0),
            "template_compile_ms": int((budget or {}).get("template_compile_ms") or 0),
        },
        "over_budget": [],
        "verdict": "NO_MEASUREMENT",
    }
    if not isinstance(record, dict):
        return report
    report["claim_level"] = record.get("claim_level")
    variants = record.get("variants") if isinstance(record.get("variants"), dict) else {}
    for name in ("generic", "if_constexpr", "split"):
        item = variants.get(name)
        if isinstance(item, dict):
            report["variants"][name] = {
                "arm_text_bytes": int(item.get("arm_text_bytes") or 0),
                "host_compile_ms_median": float(item.get("host_compile_ms_median") or 0.0),
            }
    candidate = report["variants"].get("if_constexpr")
    if candidate is None:
        return report
    over = report["over_budget"]
    flash_limit = report["budget"]["template_flash_bytes"]
    compile_limit = report["budget"]["template_compile_ms"]
    if flash_limit > 0 and candidate["arm_text_bytes"] > flash_limit:
        over.append(f"template flash {candidate['arm_text_bytes']} > budget {flash_limit}")
    if compile_limit > 0 and candidate["host_compile_ms_median"] > compile_limit:
        over.append(
            f"template compile {candidate['host_compile_ms_median']:.2f} ms > budget {compile_limit} ms")
    if flash_limit <= 0 and compile_limit <= 0:
        report["verdict"] = "BUDGET_UNSET"
    elif over:
        report["verdict"] = "REJECT_OR_NARROW"
    else:
        report["verdict"] = "WITHIN_BUDGET"
    return report


def _load_template_record() -> dict | None:
    try:
        return json.loads(TEMPLATE_RECORD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _apply_template_recommendation(entry: dict) -> None:
    report = entry.get("template_specialization") or {}
    if report.get("verdict") != "REJECT_OR_NARROW":
        return
    note = "reject/narrow if_constexpr specialization: " + "; ".join(report.get("over_budget", []))
    current = entry.get("recommendation") or "no change"
    entry["recommendation"] = note if current == "no change" else f"{current}; {note}"


def sweep_profile(profile_id: str, effective: dict, grid_slots: tuple[int, ...] = ()) -> dict:
    refs = effective.get("refs") or {}
    board_id = refs.get("board")
    entry = {
        "profile": profile_id,
        "profile_hash": effective.get("effective_sha256"),
        "board": board_id,
        "budget": effective.get("budgets", {}),
        "predicted_limits": effective.get("limits", {}),
        "status": "SKIP",
        "reason": "",
        "cross_build_rc": None,
        "kat_rc": None,
        "sections": {},
        "parameter_grid": [],
        "recommendation": "no change",
    }
    entry["template_specialization"] = template_budget_report(
        entry["budget"], _load_template_record())
    if not isinstance(board_id, str) or not board_id:
        entry["reason"] = "profile has no board reference; host-only profile"
        _apply_template_recommendation(entry)
        return entry
    board_stem = _board_stem(board_id)
    entry["board_stem"] = board_stem
    board = run_kat.load_board(board_stem)
    chains = board.get("chains")
    if isinstance(chains, list) and "profile" not in chains:
        entry["reason"] = f"board '{board_id}' does not declare the profile chain"
        _apply_template_recommendation(entry)
        return entry
    triplet = str((board.get("toolchain") or {}).get("triplet") or "")

    if triplet == "arm-none-eabi":
        rc, tail = _run([sys.executable, str(PROJECT / "qa" / "prep" / "cross_build_vendor.py"),
                         "--with", "none", "--profile", profile_id, "--board", board_stem])
        entry["cross_build_rc"] = rc
        entry["cross_build_tail"] = tail.splitlines()[-3:]
        if rc != 0:
            entry["status"] = "FAIL"
            entry["reason"] = "house arm-toolchain cross build failed"
            entry["recommendation"] = "reject profile until cross build is green"
            _apply_template_recommendation(entry)
            return entry
    else:
        entry["cross_build_rc"] = "SKIP (no arm bare-metal cross builder for this triplet)"

    for stale in _cache_build().glob("profile_*.su"):
        stale.unlink(missing_ok=True)
    rc, tail = _run([sys.executable, str(HERE / "run_kat.py"), "--chain", "profile",
                     "--boards", board_stem, "--profile", profile_id, "--no-variants",
                     "--stack-usage"])
    entry["kat_rc"] = rc
    entry["kat_tail"] = tail.splitlines()[-4:]
    elf = _cache_build() / f"profile_{board_stem.replace('-', '_')}.elf"
    sections = _sections(_size_tool(board), elf)
    entry["elf"] = str(elf)
    entry["sections"] = sections
    entry["flash_bytes"] = sum(sections.get(name, 0) for name in (".text", ".rodata", ".data"))
    entry["ram_bytes"] = sum(sections.get(name, 0) for name in (".data", ".bss"))
    entry.update(_stack_usage())
    if rc == 0:
        entry["status"] = "PASS"
        budget = entry["budget"]
        flash_limit = int(budget.get("flash_bytes") or 0)
        arena_limit = int(budget.get("arena_bytes") or 0)
        stack_limit = int(budget.get("stack_bytes") or 0)
        notes = []
        if flash_limit and entry["flash_bytes"] > flash_limit:
            notes.append(f"flash {entry['flash_bytes']} > budget {flash_limit}")
        if arena_limit and entry["ram_bytes"] > arena_limit:
            notes.append(f"ram {entry['ram_bytes']} > arena budget {arena_limit}")
        if stack_limit and entry.get("stack_bytes", 0) > stack_limit:
            notes.append(f"stack frame {entry['stack_bytes']} > stack budget {stack_limit}")
        if notes:
            entry["recommendation"] = "; ".join(notes)
        else:
            entry["recommendation"] = "keep profile; target profile-chain and cross build passed"
    else:
        entry["status"] = "FAIL"
        entry["reason"] = "target profile KAT chain failed"
        entry["recommendation"] = "inspect kat_tail; do not promote this profile"
    if rc == 0 and grid_slots:
        grid_records = []
        for slots in grid_slots:
            g_rc, g_tail = _run([sys.executable, str(HERE / "run_kat.py"), "--chain",
                                 "profile", "--boards", board_stem, "--profile", profile_id,
                                 "--no-variants", "--define",
                                 f"INFR_GRAPH_MAX_SLOTS={slots}", "--define",
                                 f"INFR_GRAPH_MAX_NODES={slots}"])
            grid_records.append({
                "graph_max_slots": slots,
                "kat_rc": g_rc,
                "status": "PASS" if g_rc == 0 else "FAIL",
                "tail": g_tail.splitlines()[-2:],
            })
        entry["parameter_grid"] = grid_records
        failed = [record["graph_max_slots"] for record in grid_records if record["kat_rc"] != 0]
        if failed:
            entry["status"] = "FAIL"
            entry["reason"] = f"parameter grid candidate(s) failed: {failed}"
            entry["recommendation"] = "inspect parameter_grid tails; do not promote these limits"
    _apply_template_recommendation(entry)
    return entry


def selftest() -> int:
    failures = 0
    record = {
        "claim_level": "engineering-note",
        "variants": {
            "generic": {"arm_text_bytes": 1740, "host_compile_ms_median": 120.83},
            "if_constexpr": {"arm_text_bytes": 1924, "host_compile_ms_median": 131.75},
            "split": {"arm_text_bytes": 1916, "host_compile_ms_median": 128.19},
        },
    }
    baseline = template_budget_report(
        {"template_flash_bytes": 1916, "template_compile_ms": 129}, record)
    if baseline["verdict"] != "REJECT_OR_NARROW" or len(baseline["over_budget"]) != 2:
        failures += 1
        print(f"[sweep:selftest] FAIL baseline should reject if_constexpr, got {baseline}")
    else:
        print("[sweep:selftest] PASS baseline rejects if_constexpr for flash and compile")
    generous = template_budget_report(
        {"template_flash_bytes": 2000, "template_compile_ms": 140}, record)
    if generous["verdict"] != "WITHIN_BUDGET" or generous["over_budget"]:
        failures += 1
        print(f"[sweep:selftest] FAIL generous budget should accept candidate, got {generous}")
    else:
        print("[sweep:selftest] PASS generous template budget accepts candidate")
    unset = template_budget_report({}, record)
    if unset["verdict"] != "BUDGET_UNSET":
        failures += 1
        print(f"[sweep:selftest] FAIL zero template budget must be explicit, got {unset}")
    else:
        print("[sweep:selftest] PASS unset template budget is not reported green")
    missing = template_budget_report({"template_flash_bytes": 1916}, None)
    if missing["verdict"] != "NO_MEASUREMENT":
        failures += 1
        print(f"[sweep:selftest] FAIL missing A2.5 record must not be green, got {missing}")
    else:
        print("[sweep:selftest] PASS missing A2.5 record is not reported green")
    committed = _load_template_record()
    if template_budget_report(
            {"template_flash_bytes": 1916, "template_compile_ms": 129}, committed)["verdict"] != "REJECT_OR_NARROW":
        failures += 1
        print("[sweep:selftest] FAIL committed A2.5 record no longer rejects baseline")
    else:
        print("[sweep:selftest] PASS committed A2.5 record rejects baseline if_constexpr")

    demand = {
        "name": "selftest-demand",
        "required_slots": 289,
        "required_nodes": 195,
        "workspace_bytes": 433664,
        "state_bytes": 5252,
    }

    def make_candidate(slots: int, nodes: int, *, flash: int = 1000,
                       ram: int = 2000, stack: int = 100, flash_budget: int = 0,
                       arena_budget: int = 524288, stack_budget: int = 0,
                       target_status: str = "PASS", kind: str = "grid") -> dict:
        target = {
            "status": target_status,
            "kat_rc": 0 if target_status == "PASS" else 1,
            "flash_bytes": flash if target_status == "PASS" else None,
            "ram_bytes": ram if target_status == "PASS" else None,
            "stack_bytes": stack if target_status == "PASS" else None,
        }
        budget = {"flash_bytes": flash_budget, "arena_bytes": arena_budget,
                  "stack_bytes": stack_budget}
        return evaluate_candidate(
            demand, "fixture-profile", slots, nodes, budget, target, kind=kind,
            template_verdict="WITHIN_BUDGET")

    try:
        committed_demand = load_plan_demand(
            str(MINIMIND_PLAN_SUMMARY.relative_to(ROOT)))
        demand_ok = (
            committed_demand["required_slots"] == 289
            and committed_demand["required_nodes"] == 195
            and committed_demand["workspace_bytes"] == 433664
            and committed_demand["state_bytes"] == 5252
            and len(committed_demand["source_sha256"]) == 64
            and bool(committed_demand["method"])
        )
    except (OSError, ValueError):
        committed_demand = None
        demand_ok = False
    if not demand_ok:
        failures += 1
        print(f"[sweep:selftest] FAIL committed MiniMind demand extraction, got {committed_demand}")
    else:
        print("[sweep:selftest] PASS committed MiniMind plan summary extracts 289/195 "
              "and bound workspace 433,664")

    with tempfile.TemporaryDirectory() as tmp:
        fixture_path = pathlib.Path(tmp) / "demand.json"
        fixture_path.write_text(json.dumps({
            "name": "fixture-demand",
            "required_slots": 4,
            "required_nodes": 3,
            "workspace_bytes": 64,
            "state_bytes": 8,
            "method": "selftest fixture",
        }), encoding="utf-8")
        try:
            fixture = load_plan_demand(str(fixture_path))
            fixture_ok = (
                fixture["required_slots"] == 4
                and fixture["required_nodes"] == 3
                and fixture["workspace_bytes"] == 64
                and len(fixture["source_sha256"]) == 64
            )
        except ValueError:
            fixture_ok = False
    if not fixture_ok:
        failures += 1
        print("[sweep:selftest] FAIL normalized fixture demand did not load")
    else:
        print("[sweep:selftest] PASS normalized demand fixture loads with provenance")

    try:
        parse_plan_demand({"required_slots": 1, "required_nodes": 1}, "fixture", "")
        provenance_rejected = False
    except ValueError:
        provenance_rejected = True
    if not provenance_rejected:
        failures += 1
        print("[sweep:selftest] FAIL demand without provenance must be rejected")
    else:
        print("[sweep:selftest] PASS demand without provenance is rejected")

    below = make_candidate(256, 256)
    at = make_candidate(289, 195)
    if (below["fits"] or below["deficit_slots"] != 33 or below["deficit_nodes"] != 0
            or below["feasible"]):
        failures += 1
        print(f"[sweep:selftest] FAIL deficit candidate should fail with 33 slots, got {below}")
    else:
        print("[sweep:selftest] PASS deficit candidate reports 33 slots and is not feasible")
    if (not at["fits"] or at["deficit_slots"] != 0 or at["deficit_nodes"] != 0
            or not at["feasible"]):
        failures += 1
        print(f"[sweep:selftest] FAIL fitting candidate should be feasible, got {at}")
    else:
        print("[sweep:selftest] PASS fitting candidate has zero deficit and is feasible")

    no_fit = select_min_feasible([below])
    target_failed = make_candidate(289, 195, target_status="FAIL")
    if no_fit is not None or select_min_feasible([target_failed]) is not None:
        failures += 1
        print("[sweep:selftest] FAIL no-fit or failed-target candidates must not be feasible")
    else:
        print("[sweep:selftest] PASS no-fit and target-failed candidates select no feasible profile")

    over_flash = make_candidate(289, 195, flash=2000, flash_budget=1000)
    over_workspace = make_candidate(289, 195, arena_budget=100000)
    over_stack = make_candidate(289, 195, stack=500, stack_budget=100)
    budget_rejected = (
        not over_flash["feasible"]
        and any(item.startswith("flash ") for item in over_flash["budget"]["over_budget"])
        and not over_workspace["feasible"]
        and any(item.startswith("plan_workspace ")
                for item in over_workspace["budget"]["over_budget"])
        and not over_stack["feasible"]
        and any(item.startswith("stack ") for item in over_stack["budget"]["over_budget"])
    )
    if not budget_rejected:
        failures += 1
        print("[sweep:selftest] FAIL over-budget candidates must be rejected")
    else:
        print("[sweep:selftest] PASS flash/workspace/stack budget overruns reject candidates")

    candidates = [
        make_candidate(512, 512),
        make_candidate(320, 256),
        at,
        make_candidate(288, 195),
    ]
    min_feasible = select_min_feasible(candidates)
    if (min_feasible is None or min_feasible["graph_max_slots"] != 289
            or min_feasible["graph_max_nodes"] != 195):
        failures += 1
        print(f"[sweep:selftest] FAIL minimum feasible selection, got {min_feasible}")
    else:
        print("[sweep:selftest] PASS minimum feasible candidate is 289x195")

    pairs = candidate_pairs_for_profile(
        {"limits": {"graph_max_slots": 512, "graph_max_nodes": 512}},
        (288, 289), (194, 195), ())
    combos = {(pair["graph_max_slots"], pair["graph_max_nodes"]) for pair in pairs}
    if (combos != {(512, 512), (288, 194), (288, 195), (289, 194), (289, 195)}
            or pairs[0]["kind"] != "committed"):
        failures += 1
        print(f"[sweep:selftest] FAIL candidate grid expansion, got {pairs}")
    else:
        print("[sweep:selftest] PASS candidate grid keeps committed profile and cross-product pairs")

    first_slots = _first_fit([512, 289, 288], 289)
    first_nodes = _first_fit([194], 195)
    if first_slots != 289 or first_nodes is not None:
        failures += 1
        print(f"[sweep:selftest] FAIL binary first-fit search: slots={first_slots} nodes={first_nodes}")
    else:
        print("[sweep:selftest] PASS binary first-fit search finds 289 and rejects missing node grid")

    small = make_candidate(289, 195, flash=1000, ram=2000, stack=100)
    large = make_candidate(320, 256, flash=1500, ram=2500, stack=200)
    frontier = pareto_frontier([large, small])
    if [item["graph_max_slots"] for item in frontier] != [289]:
        failures += 1
        print(f"[sweep:selftest] FAIL Pareto frontier should keep the smaller candidate, got {frontier}")
    else:
        print("[sweep:selftest] PASS Pareto frontier drops the dominated candidate")

    raw_problems: list[str] = []
    raw_profiles, _default = profile_gate.load_raw_profiles(ROOT, raw_problems)
    boards, toolchains = profile_gate.load_references(ROOT, raw_problems)
    overlay, proposed_id, overlay_problems = profile_overlay(
        "soc-aarch64-linux", 289, 195, raw_profiles, boards, toolchains)
    if (raw_problems or overlay_problems or overlay is None
            or overlay["limits"].get("graph_max_slots") != 289
            or overlay["limits"].get("graph_max_nodes") != 195
            or len(str(overlay.get("effective_sha256", ""))) != 64):
        failures += 1
        print(f"[sweep:selftest] FAIL candidate profile overlay, problems={overlay_problems}")
    else:
        print(f"[sweep:selftest] PASS candidate profile overlay {proposed_id} resolves with hash")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profiles", nargs="*", default=None,
                    help="profile ids to sweep (default: all committed profiles)")
    ap.add_argument("--output", default="workspace/audit/profile-sweep.json",
                    help="JSON record path; use '-' for stdout")
    ap.add_argument("--grid-slots", default="",
                    help="comma-separated INFR_GRAPH_MAX_SLOTS target grid candidates "
                         "(legacy mode pairs slots=nodes)")
    ap.add_argument("--grid-nodes", default="",
                    help="comma-separated INFR_GRAPH_MAX_NODES target grid candidates "
                         "with --plan-demand")
    ap.add_argument("--candidate", action="append", default=[],
                    metavar="SLOTS:NODES",
                    help="explicit candidate pair with --plan-demand; repeatable")
    ap.add_argument("--plan-demand",
                    help="path to a product plan/preflight demand record or MiniMind summary")
    ap.add_argument("--available", action="store_true",
                    help="exit 0 when the selected profiles' house toolchains/runners are present")
    ap.add_argument("--selftest", action="store_true",
                    help="prove demand search, budget rejection and template-budget verdicts")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    problems, resolved = profile_gate.check_profiles(ROOT)
    if problems:
        print("profile_sweep: profile data is invalid:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    selected = args.profiles or sorted(resolved)
    missing = [pid for pid in selected if pid not in resolved]
    if missing:
        print(f"profile_sweep: unknown profile(s): {', '.join(missing)}", file=sys.stderr)
        return 1

    if args.available:
        worst = 0
        for pid in selected:
            eff = resolved[pid]
            board_id = (eff.get("refs") or {}).get("board")
            if not isinstance(board_id, str) or not board_id:
                print(f"[sweep] SKIP {pid}: no board reference")
                continue
            board = run_kat.load_board(_board_stem(board_id))
            ok, why = run_kat.board_runnable(board)
            print(f"[sweep] {'OK' if ok else 'UNAVAILABLE'} {pid} ({board_id})"
                  f"{'' if ok else ': ' + why}")
            if not ok:
                worst = 3
        return worst

    if (args.grid_nodes or args.candidate) and not args.plan_demand:
        print("profile_sweep: --grid-nodes/--candidate require --plan-demand", file=sys.stderr)
        return 2
    try:
        grid_slots = _parse_grid(args.grid_slots)
        grid_nodes = _parse_grid(args.grid_nodes)
        candidate_pairs = _parse_candidate_pairs(args.candidate)
    except ValueError as exc:
        print(f"profile_sweep: invalid grid/candidate: {exc}", file=sys.stderr)
        return 2

    demand = None
    if args.plan_demand:
        try:
            demand = load_plan_demand(args.plan_demand)
        except ValueError as exc:
            print(f"profile_sweep: invalid --plan-demand: {exc}", file=sys.stderr)
            return 2

    records = [sweep_profile(pid, resolved[pid], () if demand else grid_slots)
               for pid in selected]
    demand_report = None
    if demand is not None:
        raw_problems: list[str] = []
        raw_profiles, _default = profile_gate.load_raw_profiles(ROOT, raw_problems)
        boards, toolchains = profile_gate.load_references(ROOT, raw_problems)
        if raw_problems:
            print("profile_sweep: profile references are invalid:\n  "
                  + "\n  ".join(raw_problems), file=sys.stderr)
            return 1
        demand_report = sweep_plan_demand(
            demand, selected, resolved, records, grid_slots, grid_nodes,
            candidate_pairs, raw_profiles, boards, toolchains)
        document = {"schema_version": 1, "profiles": records, "plan_demand": demand_report}
    else:
        document = {"schema_version": 1, "profiles": records}
    text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    if args.output == "-":
        print(text, end="")
    else:
        out = pathlib.Path(args.output)
        if not out.is_absolute():
            out = ROOT / out
        if not out.parent.is_dir():
            print(f"profile_sweep: output directory missing: {out.parent}", file=sys.stderr)
            return 2
        out.write_text(text, encoding="utf-8")
        print(f"[sweep] wrote {out}")
    for record in records:
        print(f"[sweep] {record['status']} {record['profile']} ({record['board']}): "
              f"kat_rc={record['kat_rc']} cross_rc={record['cross_build_rc']} "
              f"flash={record.get('flash_bytes')} ram={record.get('ram_bytes')} "
              f"rec={record['recommendation']}")
    if demand_report is not None:
        suggestion = demand_report["suggestion"]
        print(f"[sweep] plan-demand {demand_report['demand']['name']}: "
              f"required slots={demand_report['demand']['required_slots']} "
              f"nodes={demand_report['demand']['required_nodes']} "
              f"feasible={suggestion.get('feasible')} "
              f"min={suggestion.get('graph_max_slots')}x{suggestion.get('graph_max_nodes')} "
              f"profile={suggestion.get('profile')}")
    return 0 if all(record["status"] in {"PASS", "SKIP"} for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
