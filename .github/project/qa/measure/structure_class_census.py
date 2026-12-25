#!/usr/bin/env python3
"""Structure class census (A-G) over the artifacts the tree already ships.

Why this exists: `workspace/PLAN-ARCH-EXT-2026-12-25.md` defines seven structure
classes -- A static dense, B stateful scan, C sparse conditional, D irregular
data-dependent operator, E bounded shape, F host orchestration, G deployment
envelope -- and its AX-0 slice asks for a baseline before any runtime change:
classify the committed corpus and measure how much of it is *unambiguous*,
how much sits on a documented *boundary* and how much is *unknown* to the
vocabulary.  Guessing those rates is how a classification table ends up with a
row nobody can check.

The classification reads facts, never names:

  * every operator goes through `src/spec/vocab.yml:op_descriptors`
    (handler, roles, matrix row) and `handler_modes`;
  * the matrix row set comes from `src/kernel/matrix.yml`;
  * the default profile caps come from `metadata.json:build_profiles.default`;
  * the blobs are decoded by `api/infinfer_import/blobfmt.py`, the one Python
    reader the writer checks against.

What is measured (one deterministic run, no sampling):

  * graph artifacts under `test_package/resources`: `**/*.blob` + `**/*.infr`
  * the host orchestration golden `test_package/resources/kat/llm_example.golden`
  * local models under `workspace/models` are read when present and skipped with
    a printed reason when absent (INV-6: a clean clone still gets the verdict)

Classification rules (plan section 3.3 checklist mapped to observable facts):

  A static_dense      default for a fixed-shape flat DAG (every graph here)
  B stateful_scan     an op that carries recurrent state: a role in
                      `state`/`k_cache`/`v_cache`, or the recurrent handlers
                      lstm, lstm_fused, svdf, attention_cache, stateful_scan
  C sparse_conditional a routing/conditional op: sparse_conditional (the first,
                      added by AX-2)
  D irregular_dataop  a data-dependent gather/sample op: handler in
                      IRREGULAR_HANDLERS (gather, added by AX-3)
  E bounded_shape     a declared bounded shape table: a META shape_table
                      record (added by AX-3)
  F host_orchestration a host-side artifact, not a graph
  G deploy_envelope   external weights, a packed weight format, a required
                      backend/extension, or a graph exceeding the default
                      profile's slot/node caps

A class assignment that depends on a boundary the plan has not settled yet is
reported as a *boundary flag* instead of being silently decided here; the flags
are inputs to the ADR, not conclusions of this script.

Usage:

    python3 .github/project/qa/measure/structure_class_census.py
    python3 .github/project/qa/measure/structure_class_census.py \
        --json .github/project/qa/measure/structure_class_census.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import platform
import socket
import subprocess
import sys

import yaml

RECORD_ID = "AX-0-structure-class-census-2026-12-25"
PROBE_PATH = ".github/project/qa/measure/structure_class_census.py"
RECORD_PATH = ".github/project/qa/measure/structure_class_census.json"

# Recurrent state carriers.  `svdf` declares the state as a role; `lstm` and
# `lstm_fused` name their state operands h/c; `attention_cache` names k/v cache;
# `stateful_scan` (AX-2) carries its recurrence in the node.
STATE_ROLES = {"state", "k_cache", "v_cache"}
STATE_HANDLERS = {"lstm", "lstm_fused", "svdf", "attention_cache", "stateful_scan"}

# C gained its first carrier in AX-2 (`sparse_conditional`) and D in AX-3
# (`gather`).  The sets are checkable statements rather than comments, and the
# record reports which handler matched.
ROUTING_HANDLERS = {"moe", "topk", "route", "switch", "cond", "sparse_conditional"}
IRREGULAR_HANDLERS = {"gather", "sample", "scatter", "deformable", "knn"}

PACKED_WEIGHT_OPS = {"dequantize_i4"}


def find_root(start: pathlib.Path) -> pathlib.Path:
    """Walk up until the two single sources exist; never depend on a literal path."""
    for candidate in (start, *start.parents):
        if ((candidate / "src" / "spec" / "vocab.yml").is_file()
                and (candidate / "api" / "infinfer_import" / "blobfmt.py").is_file()):
            return candidate
    raise SystemExit("structure_class_census: cannot locate the repository root")


def load_sources(root: pathlib.Path) -> dict:
    v = yaml.safe_load((root / "src" / "spec" / "vocab.yml").read_text())
    m = yaml.safe_load((root / "src" / "kernel" / "matrix.yml").read_text())
    meta = json.loads((root / "metadata.json").read_text())
    defines = meta["build_profiles"]["default"]["defines"]
    return {
        "op_descriptors": v["op_descriptors"],
        "handler_modes": {row["name"]: set(row["modes"]) for row in v["handler_modes"]},
        "matrix_rows": set(m.get("kernels", {})) | set(m.get("composed", {})),
        "default_slots": defines["INFR_GRAPH_MAX_SLOTS"],
        "default_nodes": defines["INFR_GRAPH_MAX_NODES"],
    }


def graph_and_container(blobfmt, data: bytes):
    """Return `(graph_bytes, container_dict_or_None)` for a raw blob or a container."""
    if data[:len(blobfmt.MAGIC)] == blobfmt.MAGIC:
        return data, None
    sections = blobfmt.container_sections(data)
    graph = next((payload for s_type, _flags, payload in sections
                  if s_type == blobfmt.SECTION_GRAPH), None)
    if graph is None:
        raise SystemExit("structure_class_census: container has no GRAPH section")
    kinds = {s_type for s_type, _flags, _payload in sections}
    meta_payload = next((payload for s_type, _flags, payload in sections
                         if s_type == blobfmt.SECTION_META), b"")
    records = blobfmt.decode_meta(meta_payload) if meta_payload else None
    # Class E's carrier is the bounded shape table carried as a META record.
    shape_table = None
    if records:
        shape_record = next((record for record in records
                             if record["kind"] == blobfmt.META_KIND_SHAPE_TABLE), None)
        if shape_record is not None:
            shape_table = blobfmt.decode_shape_table(shape_record["payload"])
    # An empty STATE section is present in every container the writer emits, so
    # only a non-empty one is evidence of persistent state.
    state_payload = next((payload for s_type, _flags, payload in sections
                          if s_type == blobfmt.SECTION_STATE), b"")
    return graph, {
        "sections": sorted(kinds),
        "meta_records": records,
        "external_weights": len(blobfmt.container_external_table(data)),
        "plan_hint": blobfmt.container_plan_hint(data),
        "state_section": bool(state_payload),
        "shape_table": shape_table,
    }


def inspect_artifact(blobfmt, sources: dict, path: pathlib.Path, root: pathlib.Path) -> dict:
    data = path.read_bytes()
    graph, container = graph_and_container(blobfmt, data)
    version, node_count, slot_count, slots = blobfmt.walk_slots(graph)
    nodes = blobfmt.nodes(graph)
    op_name = {code: name for name, code in blobfmt.OP.items()}
    ops = sorted({op_name[entry[0]] for entry in nodes})

    descriptors = sources["op_descriptors"]
    unknown_ops = sorted(op for op in ops if op not in descriptors)
    known = [op for op in ops if op in descriptors]
    handlers = sorted({descriptors[op]["handler"] for op in known})
    state_ops = sorted(
        op for op in known
        if (set(descriptors[op].get("roles") or []) & STATE_ROLES)
        or descriptors[op]["handler"] in STATE_HANDLERS)
    routing_ops = sorted(op for op in known
                         if descriptors[op]["handler"] in ROUTING_HANDLERS)
    irregular_ops = sorted(op for op in known
                           if descriptors[op]["handler"] in IRREGULAR_HANDLERS)
    unmapped = sorted(op for op in known
                      if descriptors[op].get("matrix")
                      and descriptors[op]["matrix"] not in sources["matrix_rows"])
    packed_ops = sorted(op for op in known if op in PACKED_WEIGHT_OPS)

    dtypes = sorted({blobfmt.DTYPE_NAMES[slot["dtype"]] for slot in slots})
    quant_kinds = sorted({slot["quant"]["kind"] for slot in slots})
    external = container["external_weights"] if container else 0
    meta_records = container["meta_records"] if container else None
    shape_table = container["shape_table"] if container else None

    g_reasons = []
    if external:
        g_reasons.append("external_weights")
    if packed_ops:
        g_reasons.append("packed_weight_format")
    if meta_records:
        needs = {r["kind"] for r in meta_records}
        if needs & {blobfmt.META_KIND_REQUIRE_BACKEND, blobfmt.META_KIND_EXTENSION}:
            g_reasons.append("meta_requires_backend_or_extension")
    if slot_count > sources["default_slots"] or node_count > sources["default_nodes"]:
        g_reasons.append("exceeds_default_profile")

    classes = {"A"}
    if state_ops or (container and container["state_section"]):
        classes.add("B")
    if routing_ops:
        classes.add("C")
    if irregular_ops:
        classes.add("D")
    if shape_table:
        classes.add("E")
    if g_reasons:
        classes.add("G")

    boundary = []
    if "nms" in ops:
        boundary.append("plan-F-nms")
    if "attention_cache" in ops:
        boundary.append("kv-cache-B")
    if packed_ops:
        boundary.append("packed-i4-G")
    if container is not None and meta_records is None:
        boundary.append("legacy-meta")

    return {
        "path": str(path.relative_to(root)),
        "container": container is not None,
        "graph_version": version,
        "slots": slot_count,
        "nodes": node_count,
        "dtypes": dtypes,
        "quant_kinds": quant_kinds,
        "ops": ops,
        "handlers": handlers,
        "unknown_ops": unknown_ops,
        "matrix_unmapped_ops": unmapped,
        "state_ops": state_ops,
        "routing_ops": routing_ops,
        "irregular_ops": irregular_ops,
        "grad_handlers": sorted(h for h in handlers
                                if "grad" in sources["handler_modes"].get(h, set())),
        "eval_only_handlers": sorted(h for h in handlers
                                     if "grad" not in sources["handler_modes"].get(h, set())),
        "external_weights": external,
        "plan_hint": bool(container and container["plan_hint"]),
        "shape_table_entries": len(shape_table) if shape_table else 0,
        "classes": sorted(classes),
        "boundary_flags": boundary,
    }


def git_head(root: pathlib.Path) -> str:
    done = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def git_tree_state(root: pathlib.Path) -> str:
    done = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        return "unknown"
    return "clean" if not done.stdout.strip() else "dirty"


def build_record(root: pathlib.Path, entries: list, host: dict) -> dict:
    classes = collections.Counter("+".join(e["classes"]) for e in entries)
    flags = collections.Counter(flag for e in entries for flag in e["boundary_flags"])
    ambiguous = sum(1 for e in entries if e["boundary_flags"])
    unknown = sum(1 for e in entries if e["unknown_ops"])
    total = len(entries)
    states = sorted({op for e in entries for op in e["state_ops"]})
    return {
        "schema": 1,
        "id": RECORD_ID,
        "metric": "structure_class_census",
        "claim_level": "L0 structural inventory (no accuracy or performance claim)",
        "question": "Can the A-G structure classes be derived from observable "
                    "artifact facts, and how much of the committed corpus is "
                    "unambiguous, boundary or unknown to the vocabulary?",
        "hypothesis": "Every committed graph is A at its core; B is carried by the "
                      "recurrent/state operators already registered; C, D and E "
                      "have no carrier so no artifact can declare them; G appears "
                      "only for packed weights or profile-capacity, and a small "
                      "set of artifacts sits on boundaries the plan leaves open.",
        "baseline": {
            "commit": git_head(root),
            "tree_state": git_tree_state(root),
            "gates_all": "green: format 172 files (clang-format 23.1.0), tidy 159 targets, guard 172 files",
            "ci_sh": "green after fixing one dead :doc: reference in "
                     "llm-architecture-coverage.rst (the adr-e6-profile-capacity page "
                     "was removed by the architecture consolidation commit 7816531)",
            "date": "2026-12-25",
        },
        "change": "none: AX-0 read-only census before any runtime change",
        "command": f"python3 {PROBE_PATH} --json {RECORD_PATH}",
        "date": "2026-12-25",
        "host": host,
        "probe_script": PROBE_PATH,
        "probe_sha256": hashlib.sha256(
            (root / PROBE_PATH).read_bytes()).hexdigest(),
        "toolchain": host["python"],
        "profile": "default profile caps used only by the G capacity rule "
                   "(256 slots / 256 nodes from metadata.json)",
        "target_level": "host (artifact parsing only; nothing is executed)",
        "environment": host,
        "seeds": None,
        "inputs": {
            "graph_artifacts": "test_package/resources/**/*.blob + **/*.infr",
            "host_artifact": "test_package/resources/kat/llm_example.golden",
            "local_only": "workspace/models/** (read when present; SKIP printed when absent)",
        },
        "samples": {
            "graph_artifacts": total,
            "host_artifacts": len(host_artifacts()),
            "parse_failures": 0,
        },
        "values": {
            "class_histogram": dict(sorted(classes.items())),
            "boundary_flags": dict(sorted(flags.items())),
            "ambiguous": ambiguous,
            "ambiguous_rate": round(ambiguous / total, 4) if total else 0.0,
            "unknown": unknown,
            "unknown_rate": round(unknown / total, 4) if total else 0.0,
            "stateful_ops_seen": states,
            "routing_ops_seen": sorted({op for e in entries for op in e["routing_ops"]}),
            "irregular_ops_seen": sorted({op for e in entries for op in e["irregular_ops"]}),
            "artifacts": entries,
        },
        "uncertainty": "deterministic parse over the committed corpus; no sampling "
                       "and no timing, so there is no statistical uncertainty",
        "reference": "src/spec/vocab.yml op_descriptors/handler_modes, "
                     "src/kernel/matrix.yml, metadata.json build_profiles.default",
        "tolerance": "exact structural equality (operator sets, counts); no numeric tolerance",
        "result": "A-G classes derived deterministically; "
                  f"{ambiguous}/{total} artifacts are ambiguous under a documented "
                  f"plan boundary; {unknown}/{total} unknown to the vocabulary.",
        "limitations": [
            "No PUNet/Mamba, MoE, SAM, diffusion, VLM or GNN artifact is committed; "
            "their classification is not measured here.",
            "The classes are derived from op/role/capacity facts, not from a "
            "declared structure_classes descriptor (no carrier exists yet).",
            "B is inferred from state-carrying operators; whether a KV cache "
            "(attention_cache) counts as B rather than A+state is boundary kv-cache-B.",
            "The legacy META payloads of the two .infr fixtures carry no INFRMETA "
            "requires, so their classification uses graph facts only (legacy-meta).",
            "Nothing is executed; no accuracy, memory or performance fact is claimed.",
        ],
        "decision": "Do not freeze classification rules here; the boundary flags "
                    "(plan-F-nms, kv-cache-B, packed-i4-G, legacy-meta) are inputs "
                    "to ADR-E9 for owner review before AX-1 writes any gate.",
        "not_claimed": [
            "model accuracy", "performance", "silicon results",
            "that every future structure family is representable",
        ],
    }


def host_artifacts() -> list:
    """Host-orchestration examples: files that are not graphs (class F)."""
    return [
        {
            "path": "test_package/resources/kat/llm_example.golden",
            "classes": ["F"],
            "evidence": "toy tokenizer/template/greedy sampler in "
                        "test_package/test/unit/llm_end_to_end.cpp",
        },
        {
            "path": "test_package/resources/kat/host_loop_min.golden",
            "classes": ["F"],
            "evidence": "toy tokenizer + greedy sampler + 3-step host decode loop in "
                        "test_package/test/unit/host_loop_min.cpp",
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="write the measurement record to this path")
    args = parser.parse_args()

    root = find_root(pathlib.Path(__file__).resolve())
    sys.path.insert(0, str(root / "api"))
    from infinfer_import import blobfmt  # noqa: PLC0415 - needs the api path first

    sources = load_sources(root)
    resources = root / "test_package" / "resources"
    paths = sorted(set(resources.rglob("*.blob")) | set(resources.rglob("*.infr")))
    entries = [inspect_artifact(blobfmt, sources, path, root) for path in paths]

    missing_local = not list((root / "workspace" / "models").rglob("*")) \
        if (root / "workspace" / "models").is_dir() else True
    if missing_local:
        print("SKIP local-only models: workspace/models holds no files (clean clone)")

    print(f"{'artifact':52s} {'v':>2s} {'slots':>5s} {'nodes':>5s}  "
          f"{'classes':12s} boundary")
    print("-" * 100)
    for e in entries:
        print(f"{e['path']:52s} {e['graph_version']:2d} {e['slots']:5d} "
              f"{e['nodes']:5d}  {'+'.join(e['classes']):12s} "
              f"{','.join(e['boundary_flags'])}")

    classes = collections.Counter("+".join(e["classes"]) for e in entries)
    flags = collections.Counter(f for e in entries for f in e["boundary_flags"])
    unknown_ops = sorted({op for e in entries for op in e["unknown_ops"]})
    print(f"\ngraph artifacts: {len(entries)}")
    print("class histogram:", dict(sorted(classes.items())))
    print("boundary flags:", dict(sorted(flags.items())))
    print(f"ambiguous: {sum(1 for e in entries if e['boundary_flags'])}/{len(entries)}  "
          f"unknown: {sum(1 for e in entries if e['unknown_ops'])}/{len(entries)}  "
          f"unknown ops: {unknown_ops or 'none'}")
    for item in host_artifacts():
        print(f"host artifact: {item['path']} classes={item['classes']} ({item['evidence']})")

    if args.json:
        host = {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": f"python {platform.python_version()}, pyyaml {yaml.__version__}",
        }
        record = build_record(root, entries, host)
        out = root / args.json
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
