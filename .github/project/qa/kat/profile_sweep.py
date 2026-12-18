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
     recommendation without editing repository profile data.  ``--grid-slots``
     additionally runs target parameter-grid candidates with overridden
     `INFR_GRAPH_MAX_SLOTS/NODES` defines.

The output is a JSON record (default `workspace/audit/profile-sweep.json`).  It is
local-only heavy evidence: it is not part of `ci.sh`, does not run in the project-gates
job, and does not claim L4/L5 performance.  The host emit/check inside `run_kat.py`
remains x86_64-native; target compilation and execution always resolve house toolchains
through the board record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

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
    if triplet != "arm-none-eabi":
        return None
    gcc = run_kat.tool_for("ARM_EABI_BIN", "arm-*", "arm-none-eabi-gcc", probe)
    tool = gcc.parent / "arm-none-eabi-size"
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
            raise ValueError("grid slot limits must be positive")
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
    if not isinstance(board_id, str) or not board_id:
        entry["reason"] = "profile has no board reference; host-only profile"
        return entry
    board_stem = _board_stem(board_id)
    entry["board_stem"] = board_stem
    board = run_kat.load_board(board_stem)
    chains = board.get("chains")
    if isinstance(chains, list) and "profile" not in chains:
        entry["reason"] = f"board '{board_id}' does not declare the profile chain"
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
                                 "profile", "--boards", board_id, "--profile", profile_id,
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
    return entry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profiles", nargs="*", default=None,
                    help="profile ids to sweep (default: all committed profiles)")
    ap.add_argument("--output", default="workspace/audit/profile-sweep.json",
                    help="JSON record path; use '-' for stdout")
    ap.add_argument("--grid-slots", default="",
                    help="comma-separated INFR_GRAPH_MAX_SLOTS/NODES target grid candidates")
    ap.add_argument("--available", action="store_true",
                    help="exit 0 when the selected profiles' house toolchains/runners are present")
    args = ap.parse_args()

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

    try:
        grid_slots = _parse_grid(args.grid_slots)
    except ValueError as exc:
        print(f"profile_sweep: invalid --grid-slots: {exc}", file=sys.stderr)
        return 2
    records = [sweep_profile(pid, resolved[pid], grid_slots) for pid in selected]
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
    return 0 if all(record["status"] in {"PASS", "SKIP"} for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
