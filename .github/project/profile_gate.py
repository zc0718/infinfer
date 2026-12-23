#!/usr/bin/env python3
"""Layered build/runtime profiles read from `metadata.json` as the single
source, with explicit inheritance, a deterministic merge and a content-addressed
effective result.

The profile layer owns only project facts that do not already live in the tree's
board or toolchain records: non-wire capacities, budgets and feature choices.
A profile references `qa/boards/*.json` and `toolchains.json` instead of copying
them.  The generic fields (`extends`, `defines`, `cflags`, `cxxflags`,
`cmake_variables`) are the same ones the template recipe/build reads; project
structure stays under `metadata`, which the template hashes but never
interprets.  The gate validates the schema, resolves `extends` chains with
cycle detection, rejects unknown keys and bad references, and exposes the
effective result (plus its shared profile sha256) through `--dump-effective`
and `--emit-header`.

Rules:
  P1 every committed profile is schema-valid and its key matches the profile id
  P2 `extends` resolves to a committed profile; cycles are named and rejected
  P3 unknown keys, wrong types, negative/zero non-wire capacities and unknown
     board/toolchain references are rejected per profile
  P4 merge is deterministic and matches the template recipe: mappings merge
     recursively, `cflags`/`cxxflags` append, later scalars/lists replace, and
     explicit null clears an optional value
  P5 the effective object has a stable `effective_sha256` equal to the
     template recipe's profile hash; the default profile exists and at least
     one smaller profile is committed alongside it
  P6 a generated configuration header is available from the same effective
     object (`--emit-header`), with no second copy of the values

Usage:
    python3 .github/project/profile_gate.py
    python3 .github/project/profile_gate.py --selftest
    python3 .github/project/profile_gate.py --dump-effective cortex-m23-32k
    python3 .github/project/profile_gate.py --emit-header default
    python3 .github/project/profile_gate.py --emit-runtime-table
"""

import argparse
import copy
import hashlib
import json
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
METADATA = pathlib.Path("metadata.json")
BOARDS_DIR = pathlib.Path(".github/project/qa/boards")
TOOLCHAINS = pathlib.Path(".github/project/toolchains.json")
RUNTIME_TABLE = pathlib.Path("src/runtime/profile_table_generated.inc")
SCHEMA_VERSION = 1
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

PROFILE_KEYS = {
    "extends", "defines", "cflags", "cxxflags", "cmake_variables", "metadata",
}
PROJECT_META_KEYS = {
    "schema_version", "description", "refs", "features", "budgets", "plan",
}
LIMIT_MIN = {
    "graph_max_slots": 1,
    "graph_max_nodes": 1,
    "kernel_registry_extra_rows": 0,
}
DEFINE_LIMITS = {
    "INFR_GRAPH_MAX_SLOTS": "graph_max_slots",
    "INFR_GRAPH_MAX_NODES": "graph_max_nodes",
    "INFR_KERNEL_REGISTRY_EXTRA_ROWS": "kernel_registry_extra_rows",
}
BUDGET_KEYS = (
    "arena_bytes", "stack_bytes", "flash_bytes",
    "template_flash_bytes", "template_compile_ms",
)
REFS_KEYS = ("board", "toolchain")
PLAN_KEYS = ("reuse_workspace",)
FEATURE_KEYS = {"tier", "backends", "isa", "vlen"}
# Profiles own non-wire capacities and feature choices, never fixed ABI/wire or
# identity constants: those change struct layouts/byte formats and must be
# versioned, not rerouted through a profile define.
ABI_WIRE_RESERVED_DEFINES = {
    "INFR_TENSOR_MAX_RANK",
    "INFR_BLOB_MAX_DIMS",
    "INFR_BLOB_MAX_REFS",
    "INFR_CONTAINER_SECTION_STRIDE",
    "INFR_CONTAINER_HEADER_FIXED",
    "INFR_CONTAINER_MAX_SECTIONS",
    "INFR_OP_HANDLER_VERSION",
    "INFR_RUNTIME_PROFILE_VERSION",
    "INFR_PLAN_PREFLIGHT_VERSION",
}
ABI_WIRE_RESERVED_PREFIXES = (
    "INFR_CONTAINER_",
    "INFR_PROFILE_",
    "HET_PROFILE_",
    "HET_BUILD_PROFILE_",
)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def validate_scalar(value, where, problems):
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return
    if isinstance(value, str):
        if ";" in value or "\n" in value or "\r" in value:
            problems.append(
                f"profile: {where} string values must not contain ';' or newlines")
        return
    problems.append(f"profile: {where} must be a string, number or boolean")


def validate_metadata_partial(meta, where, problems):
    if not isinstance(meta, dict):
        problems.append(f"profile: {where} must be an object")
        return
    for key in sorted(set(meta) - PROJECT_META_KEYS):
        problems.append(f"profile: {where} has unknown key '{key}'")
    if "schema_version" in meta:
        value = meta["schema_version"]
        if not is_int(value) or value != SCHEMA_VERSION:
            problems.append(f"profile: {where}.schema_version must be {SCHEMA_VERSION}")
    if "description" in meta and not isinstance(meta["description"], str):
        problems.append(f"profile: {where}.description must be a string")
    if "refs" in meta:
        refs = meta["refs"]
        if not isinstance(refs, dict):
            problems.append(f"profile: {where}.refs must be an object")
        else:
            for key in sorted(set(refs) - set(REFS_KEYS)):
                problems.append(f"profile: {where}.refs has unknown key '{key}'")
            for key in REFS_KEYS:
                value = refs.get(key)
                if value is not None and (not isinstance(value, str) or not value):
                    problems.append(
                        f"profile: {where}.refs.{key} must be null or a non-empty string")
    if "features" in meta:
        features = meta["features"]
        if not isinstance(features, dict):
            problems.append(f"profile: {where}.features must be an object")
        else:
            for key in sorted(set(features) - FEATURE_KEYS):
                problems.append(f"profile: {where}.features has unknown key '{key}'")
            if "tier" in features and (not isinstance(features["tier"], str)
                                       or not features["tier"]):
                problems.append(f"profile: {where}.features.tier must be a non-empty string")
            if "backends" in features:
                value = features["backends"]
                if (not isinstance(value, list) or not value
                        or any(not isinstance(item, str) or not item for item in value)
                        or len(value) != len(set(value))):
                    problems.append(
                        f"profile: {where}.features.backends must be a non-empty list of unique strings")
            if "isa" in features:
                value = features["isa"]
                if (not isinstance(value, list)
                        or any(not isinstance(item, str) or not item for item in value)
                        or len(value) != len(set(value))):
                    problems.append(
                        f"profile: {where}.features.isa must be a list of unique strings")
            if "vlen" in features and (not is_int(features["vlen"]) or features["vlen"] < 0):
                problems.append(f"profile: {where}.features.vlen must be an integer >= 0")
    if "budgets" in meta:
        budgets = meta["budgets"]
        if not isinstance(budgets, dict):
            problems.append(f"profile: {where}.budgets must be an object")
        else:
            for key in sorted(set(budgets) - set(BUDGET_KEYS)):
                problems.append(f"profile: {where}.budgets has unknown key '{key}'")
            for key in BUDGET_KEYS:
                if key in budgets and (not is_int(budgets[key]) or budgets[key] < 0):
                    problems.append(f"profile: {where}.budgets.{key} must be an integer >= 0")
    if "plan" in meta:
        plan = meta["plan"]
        if not isinstance(plan, dict):
            problems.append(f"profile: {where}.plan must be an object")
        else:
            for key in sorted(set(plan) - set(PLAN_KEYS)):
                problems.append(f"profile: {where}.plan has unknown key '{key}'")
            if "reuse_workspace" in plan and not isinstance(plan["reuse_workspace"], bool):
                problems.append(f"profile: {where}.plan.reuse_workspace must be a boolean")


def validate_profile_entry(entry, where, problems):
    if not isinstance(entry, dict):
        problems.append(f"profile: {where} must be a JSON object")
        return
    for key in sorted(set(entry) - PROFILE_KEYS):
        problems.append(f"profile: {where} has unknown key '{key}'")
    if "extends" in entry:
        value = entry["extends"]
        if value is not None and (not isinstance(value, str) or not value):
            problems.append(f"profile: {where}.extends must be null or a profile id")
    if "defines" in entry:
        defines = entry["defines"]
        if not isinstance(defines, dict):
            problems.append(f"profile: {where}.defines must be an object")
        else:
            for key, value in defines.items():
                if not isinstance(key, str) or not key:
                    problems.append(f"profile: {where}.defines keys must be non-empty strings")
                else:
                    if key in ABI_WIRE_RESERVED_DEFINES or key.startswith(ABI_WIRE_RESERVED_PREFIXES):
                        problems.append(
                            f"profile: {where}.defines.{key} is a fixed ABI/wire or identity constant "
                            "and cannot be overridden by a profile; version the contract instead")
                    validate_scalar(value, f"{where}.defines.{key}", problems)
    if "cflags" in entry:
        value = entry["cflags"]
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            problems.append(f"profile: {where}.cflags must be an array of strings")
    if "cxxflags" in entry:
        value = entry["cxxflags"]
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            problems.append(f"profile: {where}.cxxflags must be an array of strings")
    if "cmake_variables" in entry:
        variables = entry["cmake_variables"]
        if not isinstance(variables, dict):
            problems.append(f"profile: {where}.cmake_variables must be an object")
        else:
            for key, value in variables.items():
                if not isinstance(key, str) or not key:
                    problems.append(
                        f"profile: {where}.cmake_variables keys must be non-empty strings")
                else:
                    validate_scalar(value, f"{where}.cmake_variables.{key}", problems)
    if "metadata" in entry:
        validate_metadata_partial(entry["metadata"], f"{where}.metadata", problems)


def deep_merge(base, child):
    """Match the template recipe's deterministic merge: mappings recurse,
    `cflags`/`cxxflags` append, and every other value is replaced (null clears)."""
    if isinstance(base, dict) and isinstance(child, dict):
        out = {key: copy.deepcopy(value) for key, value in base.items()}
        for key, value in child.items():
            if key in ("cflags", "cxxflags") and isinstance(value, list):
                previous = out.get(key)
                out[key] = list(previous) + copy.deepcopy(value) if isinstance(previous, list) \
                    else copy.deepcopy(value)
            elif isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = deep_merge(out[key], value)
            else:
                out[key] = copy.deepcopy(value)
        return out
    return copy.deepcopy(child)


def load_raw_profiles(root, problems):
    metadata_path = pathlib.Path(root) / METADATA
    raw = {}
    default = ""
    if not metadata_path.is_file():
        problems.append(f"profile: {METADATA} is missing")
        return raw, default
    try:
        document = load_json(metadata_path)
    except (OSError, ValueError) as exc:
        problems.append(f"profile: {METADATA} cannot be parsed: {exc}")
        return raw, default
    if not isinstance(document, dict):
        problems.append(f"profile: {METADATA} must be a JSON object")
        return raw, default
    default = document.get("default_build_profile", "")
    if default is None:
        default = ""
    if not isinstance(default, str):
        problems.append("profile: metadata.json default_build_profile must be a string")
        default = ""
    profiles = document.get("build_profiles", {})
    if profiles is None:
        profiles = {}
    if not isinstance(profiles, dict):
        problems.append("profile: metadata.json build_profiles must be an object")
        return raw, default
    for name, entry in profiles.items():
        where = f"build_profiles.{name}"
        if not isinstance(name, str) or not ID_RE.match(name):
            problems.append(f"profile: {where} profile id must match {ID_RE.pattern}")
        validate_profile_entry(entry, where, problems)
        if isinstance(entry, dict):
            raw[name] = entry
    if default and default not in raw:
        problems.append(
            f"profile: default_build_profile '{default}' is not in metadata.json build_profiles")
    return raw, default


def load_references(root, problems):
    boards = {}
    boards_dir = pathlib.Path(root) / BOARDS_DIR
    if boards_dir.is_dir():
        for path in sorted(boards_dir.glob("*.json")):
            try:
                board = load_json(path)
            except (OSError, ValueError) as exc:
                problems.append(f"profile: board record {path.name} cannot be parsed: {exc}")
                continue
            if isinstance(board, dict) and isinstance(board.get("id"), str):
                boards[board["id"]] = board
    toolchains = {}
    toolchain_path = pathlib.Path(root) / TOOLCHAINS
    if toolchain_path.is_file():
        try:
            document = load_json(toolchain_path)
            house = document.get("house") if isinstance(document, dict) else None
            if isinstance(house, dict):
                toolchains = house
        except (OSError, ValueError) as exc:
            problems.append(f"profile: {TOOLCHAINS} cannot be parsed: {exc}")
    else:
        problems.append(f"profile: {TOOLCHAINS} is missing")
    return boards, toolchains


def resolve_profile(profile_id, raw, boards, toolchains):
    problems = []
    chain = []
    current = profile_id
    while current is not None:
        if current in chain:
            cycle = " -> ".join(chain + [current])
            problems.append(f"profile: '{profile_id}' has an extends cycle: {cycle}")
            return None, problems
        if current not in raw:
            problems.append(f"profile: '{profile_id}' references unknown parent '{current}'")
            return None, problems
        entry = raw[current]
        if not isinstance(entry, dict):
            problems.append(f"profile: '{current}' must be a JSON object")
            return None, problems
        chain.append(current)
        parent = entry.get("extends")
        current = parent if isinstance(parent, str) else None

    chain = list(reversed(chain))
    merged = {}
    for pid in chain:
        payload = {key: value for key, value in raw[pid].items() if key != "extends"}
        merged = deep_merge(merged, payload)

    defines = merged.get("defines")
    if not isinstance(defines, dict):
        problems.append(f"profile: '{profile_id}' effective defines must be an object")
        defines = {}
    limits = {}
    for macro, key in DEFINE_LIMITS.items():
        if macro not in defines:
            problems.append(f"profile: '{profile_id}' effective limits.{key} is missing")
            continue
        value = defines[macro]
        minimum = LIMIT_MIN[key]
        if not is_int(value) or value < minimum:
            problems.append(
                f"profile: '{profile_id}' limits.{key} must be an integer >= {minimum}")
        else:
            limits[key] = value

    profile_meta = merged.get("metadata")
    if not isinstance(profile_meta, dict):
        problems.append(f"profile: '{profile_id}' effective metadata must be an object")
        profile_meta = {}
    if not is_int(profile_meta.get("schema_version")) or profile_meta["schema_version"] != SCHEMA_VERSION:
        problems.append(
            f"profile: '{profile_id}' metadata.schema_version must be {SCHEMA_VERSION}")
    features = profile_meta.get("features")
    if not isinstance(features, dict):
        problems.append(f"profile: '{profile_id}' effective features are missing")
        features = {}
    for key in ("tier", "backends"):
        if key not in features:
            problems.append(f"profile: '{profile_id}' effective features.{key} is missing")
    refs = profile_meta.get("refs")
    if refs is None:
        refs = {"board": None, "toolchain": None}
    elif not isinstance(refs, dict):
        problems.append(f"profile: '{profile_id}' effective refs must be an object")
        refs = {"board": None, "toolchain": None}
    board_id = refs.get("board")
    toolchain_id = refs.get("toolchain")
    if board_id is not None:
        board = boards.get(board_id)
        if board is None:
            problems.append(f"profile: '{profile_id}' references unknown board '{board_id}'")
        else:
            derived = board.get("toolchain", {}).get("package") \
                if isinstance(board.get("toolchain"), dict) else None
            if toolchain_id is None:
                toolchain_id = derived
    if toolchain_id is not None and toolchain_id not in toolchains:
        problems.append(f"profile: '{profile_id}' references unknown toolchain '{toolchain_id}'")

    budgets = profile_meta.get("budgets")
    if not isinstance(budgets, dict):
        budgets = {}
    plan = profile_meta.get("plan")
    if not isinstance(plan, dict):
        plan = {}
    effective = {
        "schema_version": SCHEMA_VERSION,
        "id": profile_id,
        "chain": chain,
        "description": profile_meta.get("description", ""),
        "refs": {"board": board_id, "toolchain": toolchain_id},
        "limits": {key: limits.get(key, LIMIT_MIN[key]) for key in LIMIT_MIN},
        "features": {
            "tier": features.get("tier", "scalar"),
            "backends": copy.deepcopy(features.get("backends", ["scalar"])),
        },
        "budgets": {key: budgets.get(key, 0) for key in BUDGET_KEYS},
        "plan": {"reuse_workspace": bool(plan.get("reuse_workspace", False))},
    }
    if "isa" in features:
        effective["features"]["isa"] = copy.deepcopy(features["isa"])
    if "vlen" in features:
        effective["features"]["vlen"] = features["vlen"]
    identity = {"id": profile_id, "profile": merged}
    digest = hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()
    effective["effective_sha256"] = digest
    return effective, problems


def check_profiles(root=ROOT, check_generated=False):
    problems = []
    raw, default = load_raw_profiles(root, problems)
    boards, toolchains = load_references(root, problems)
    if not default:
        problems.append("profile: default_build_profile must select the default profile")
    if "default" not in raw:
        problems.append("profile: the default profile is missing")
    if len(raw) < 2:
        problems.append("profile: at least two profiles are required (default + a smaller target profile)")
    resolved = {}
    for profile_id in sorted(raw):
        effective, errors = resolve_profile(profile_id, raw, boards, toolchains)
        problems.extend(errors)
        if effective is not None:
            resolved[profile_id] = effective
    if check_generated:
        table = pathlib.Path(root) / RUNTIME_TABLE
        expected = emit_runtime_table(resolved)
        if not table.is_file():
            problems.append(
                f"profile: missing generated runtime table {RUNTIME_TABLE}; run --emit-runtime-table")
        elif table.read_text(encoding="utf-8") != expected:
            problems.append(
                f"profile: generated runtime table {RUNTIME_TABLE} is out of date; "
                "run --emit-runtime-table")
    return problems, resolved


def c_string(value):
    return json.dumps(str(value), ensure_ascii=True)


def emit_runtime_table(resolved):
    lines = [
        "/* Generated from metadata.json build_profiles by .github/project/profile_gate.py.",
        " * Do not edit by hand; run `.github/project/profile_gate.py --emit-runtime-table`. */",
        "#ifndef INFR_PROFILE_TABLE_GENERATED_INC",
        "#define INFR_PROFILE_TABLE_GENERATED_INC",
        "",
        "static const infr_runtime_profile_entry kRuntimeProfileTable[] = {",
    ]
    for profile_id in sorted(resolved):
        effective = resolved[profile_id]
        budgets = effective.get("budgets") or {}
        features = effective.get("features") or {}
        backends = ",".join(str(item) for item in features.get("backends", ["scalar"]))
        isa = ",".join(str(item) for item in features.get("isa", []))
        entry = [
            c_string(effective["id"]),
            c_string(effective["effective_sha256"]),
            f"{int(budgets.get('arena_bytes', 0))}U",
            f"{int(budgets.get('stack_bytes', 0))}U",
            f"{int(budgets.get('flash_bytes', 0))}U",
            c_string(features.get("tier", "scalar")),
            c_string(backends),
            c_string(isa),
            f"{int(features.get('vlen', 0))}U",
        ]
        lines.append("    {")
        for item in entry:
            lines.append(f"        {item},")
        lines.append("    },")
    lines.extend(["};", "", "#endif", ""])
    return "\n".join(lines)


def emit_header(effective):
    ident = re.sub(r"[^A-Za-z0-9]", "_", effective["id"]).upper()
    features = effective["features"]
    backends = ",".join(str(item) for item in features.get("backends", ["scalar"]))
    isa = ",".join(str(item) for item in features.get("isa", []))
    lines = [
        "/* Generated from the effective profile by .github/project/profile_gate.py.",
        f" * profile: {effective['id']}",
        f" * effective-sha256: {effective['effective_sha256']}",
        " * Do not edit by hand; change the profile and re-emit. */",
        "#ifndef INFR_PROFILE_GENERATED_INC",
        "#define INFR_PROFILE_GENERATED_INC",
        f'#define INFR_PROFILE_ID "{effective["id"]}"',
        f'#define INFR_PROFILE_HASH "{effective["effective_sha256"]}"',
        f"#define INFR_PROFILE_{ident}_ID \"{effective['id']}\"",
        f"#define INFR_GRAPH_MAX_SLOTS {effective['limits']['graph_max_slots']}U",
        f"#define INFR_GRAPH_MAX_NODES {effective['limits']['graph_max_nodes']}U",
        f"#define INFR_KERNEL_REGISTRY_EXTRA_ROWS {effective['limits']['kernel_registry_extra_rows']}U",
        f"#define INFR_PROFILE_ARENA_BYTES {effective['budgets']['arena_bytes']}U",
        f"#define INFR_PROFILE_STACK_BYTES {effective['budgets']['stack_bytes']}U",
        f"#define INFR_PROFILE_FLASH_BYTES {effective['budgets']['flash_bytes']}U",
        f"#define INFR_PROFILE_TEMPLATE_FLASH_BYTES {effective['budgets']['template_flash_bytes']}U",
        f"#define INFR_PROFILE_TEMPLATE_COMPILE_MS {effective['budgets']['template_compile_ms']}U",
        f'#define INFR_PROFILE_TIER "{features["tier"]}"',
        f'#define INFR_PROFILE_BACKENDS "{backends}"',
        f'#define INFR_PROFILE_ISA "{isa}"',
        f"#define INFR_PROFILE_VLEN_BITS {int(features.get('vlen', 0))}U",
        "#endif",
        "",
    ]
    return "\n".join(lines)


def selftest():
    failures = []
    with tempfile.TemporaryDirectory(prefix="infer-profile-") as tmp:
        root = pathlib.Path(tmp)
        boards_dir = root / BOARDS_DIR
        boards_dir.mkdir(parents=True)
        (root / TOOLCHAINS.parent).mkdir(parents=True, exist_ok=True)
        (boards_dir / "board-a.json").write_text(json.dumps({
            "id": "board-a",
            "toolchain": {"package": "house-a/1.0"},
        }), encoding="utf-8")
        (root / TOOLCHAINS).write_text(json.dumps({
            "house": {"house-a/1.0": {"targets": ["arm-none-eabi"]}},
        }), encoding="utf-8")

        base = {
            "defines": {
                "INFR_GRAPH_MAX_SLOTS": 64,
                "INFR_GRAPH_MAX_NODES": 64,
                "INFR_KERNEL_REGISTRY_EXTRA_ROWS": 0,
            },
            "metadata": {
                "schema_version": 1,
                "description": "base",
                "refs": {"board": None, "toolchain": None},
                "features": {"tier": "scalar", "backends": ["scalar"]},
                "budgets": {"arena_bytes": 0, "stack_bytes": 0, "flash_bytes": 0,
                            "template_flash_bytes": 0, "template_compile_ms": 0},
                "plan": {"reuse_workspace": False},
            },
        }
        child = {
            "extends": "default",
            "defines": {"INFR_GRAPH_MAX_SLOTS": 16},
            "metadata": {
                "schema_version": 1,
                "refs": {"board": "board-a"},
                "budgets": {"template_flash_bytes": 1916, "template_compile_ms": 129},
            },
        }

        def write_metadata(profiles, default="default"):
            (root / METADATA).write_text(json.dumps({
                "default_build_profile": default,
                "build_profiles": profiles,
            }), encoding="utf-8")

        write_metadata({"default": base, "child": child})
        problems, resolved = check_profiles(root)
        if problems:
            failures.append(f"good hierarchy was rejected: {problems}")
        else:
            effective = resolved["child"]
            if effective["limits"]["graph_max_slots"] != 16:
                failures.append("child override did not replace the inherited limit")
            if effective["limits"]["graph_max_nodes"] != 64:
                failures.append("child lost the inherited node limit")
            if effective["refs"]["toolchain"] != "house-a/1.0":
                failures.append("board reference did not derive the toolchain package")
            if effective["chain"] != ["default", "child"]:
                failures.append("effective chain is not root-to-leaf")
            if (effective["budgets"]["template_flash_bytes"] != 1916
                    or effective["budgets"]["template_compile_ms"] != 129):
                failures.append("template specialization budgets were not inherited")
            if len(effective["effective_sha256"]) != 64:
                failures.append("effective hash is not a sha256 hex digest")
            raw, _ = load_raw_profiles(root, [])
            again, errors = resolve_profile("child", raw, {
                "board-a": {"id": "board-a", "toolchain": {"package": "house-a/1.0"}},
            }, {"house-a/1.0": {}})
            if errors or again["effective_sha256"] != effective["effective_sha256"]:
                failures.append("effective hash is not deterministic")
            header = emit_header(effective)
            for needle in ("INFR_PROFILE_ID", "INFR_PROFILE_HASH", "INFR_GRAPH_MAX_SLOTS 16U",
                           "INFR_GRAPH_MAX_NODES 64U", "INFR_PROFILE_TIER",
                           "INFR_PROFILE_TEMPLATE_FLASH_BYTES 1916U",
                           "INFR_PROFILE_TEMPLATE_COMPILE_MS 129U"):
                if needle not in header:
                    failures.append(f"generated header is missing {needle}")
            if emit_header(effective) != header:
                failures.append("generated header is not deterministic")
            table = emit_runtime_table(resolved)
            if emit_runtime_table(resolved) != table:
                failures.append("generated runtime table is not deterministic")
            table_path = root / RUNTIME_TABLE
            table_path.parent.mkdir(parents=True, exist_ok=True)
            table_path.write_text(table, encoding="utf-8")
            table_problems, _ = check_profiles(root, check_generated=True)
            if table_problems:
                failures.append(f"fresh generated runtime table was rejected: {table_problems}")
            table_path.write_text(table + "/* drift */\n", encoding="utf-8")
            drift_problems, _ = check_profiles(root, check_generated=True)
            if not any("out of date" in problem for problem in drift_problems):
                failures.append("stale runtime table was not reported")
            else:
                print("[profile:selftest] PASS stale runtime table is named")
            print("[profile:selftest] PASS good hierarchy resolves deterministically and emits a header")

        def with_bad(name, mutate, needle):
            bad = copy.deepcopy(child)
            bad["extends"] = "default"
            mutate(bad)
            write_metadata({"default": base, name: bad})
            probs, _ = check_profiles(root)
            write_metadata({"default": base, "child": child})
            if not any(needle in p for p in probs):
                failures.append(f"case '{name}' did not report '{needle}': {probs}")
            else:
                print(f"[profile:selftest] PASS {needle}")

        with_bad("unknown-key", lambda p: p.update({"mystery": 1}), "unknown key 'mystery'")
        with_bad("bad-slot", lambda p: p["defines"].update({"INFR_GRAPH_MAX_SLOTS": 0}),
                 "limits.graph_max_slots must be an integer >= 1")
        with_bad("bad-define",
                 lambda p: p["defines"].update({"INFR_GRAPH_MAX_SLOTS": "bad;value"}),
                 "must not contain ';' or newlines")
        with_bad("bad-cflags", lambda p: p.update({"cflags": "-Wall"}),
                 "cflags must be an array of strings")
        with_bad("fixed-abi", lambda p: p["defines"].update({"INFR_TENSOR_MAX_RANK": 8}),
                 "fixed ABI/wire or identity constant")
        with_bad("fixed-version",
                 lambda p: p["defines"].update({"INFR_RUNTIME_PROFILE_VERSION": "2"}),
                 "fixed ABI/wire or identity constant")
        with_bad("negative-budget",
                 lambda p: p.setdefault("metadata", {}).setdefault("budgets", {}).update(
                     {"arena_bytes": -1}),
                 "budgets.arena_bytes must be an integer >= 0")
        with_bad("negative-template-budget",
                 lambda p: p.setdefault("metadata", {}).setdefault("budgets", {}).update(
                     {"template_compile_ms": -1}),
                 "budgets.template_compile_ms must be an integer >= 0")
        with_bad("bad-board",
                 lambda p: p.setdefault("metadata", {}).setdefault("refs", {}).update(
                     {"board": "ghost-board"}),
                 "unknown board 'ghost-board'")
        with_bad("bad-toolchain",
                 lambda p: p.setdefault("metadata", {}).setdefault("refs", {}).update(
                     {"toolchain": "ghost/0"}),
                 "unknown toolchain 'ghost/0'")

        ghost = copy.deepcopy(child)
        ghost["extends"] = "missing-parent"
        write_metadata({"default": base, "child": child, "ghost-parent": ghost})
        probs, _ = check_profiles(root)
        if not any("unknown parent 'missing-parent'" in p for p in probs):
            failures.append("unknown parent was not reported")
        else:
            print("[profile:selftest] PASS unknown parent is named")

        cyc_a = copy.deepcopy(child)
        cyc_b = copy.deepcopy(base)
        cyc_a.update({"extends": "cyc-b"})
        cyc_b.update({"extends": "cyc-a"})
        write_metadata({"default": base, "child": child, "cyc-a": cyc_a, "cyc-b": cyc_b})
        probs, _ = check_profiles(root)
        if not any("extends cycle" in p for p in probs):
            failures.append("extends cycle was not reported")
        else:
            print("[profile:selftest] PASS extends cycle is named")

        write_metadata({"default": base, "child": child}, default="")
        probs, _ = check_profiles(root)
        if not any("default_build_profile must select" in p for p in probs):
            failures.append("empty default_build_profile was not reported")
        else:
            print("[profile:selftest] PASS empty default_build_profile is named")

    # The committed profile set is part of the proof too: a selftest that only
    # exercises temp fixtures would stay green while the real default profile
    # was broken.
    real_problems, real_resolved = check_profiles(ROOT, check_generated=True)
    if real_problems:
        failures.append(f"committed profiles are invalid: {real_problems}")
    elif "default" not in real_resolved or len(real_resolved) < 2:
        failures.append("committed profile set lacks default or a second profile")
    else:
        small = real_resolved.get("cortex-m23-32k")
        if small is None:
            failures.append("committed profile set lacks cortex-m23-32k")
        elif (small["limits"]["graph_max_slots"] != 32
              or small["limits"]["graph_max_nodes"] != 32
              or small["limits"]["kernel_registry_extra_rows"] != 0):
            failures.append("committed cortex-m23-32k limits changed")
        print(f"[profile:selftest] PASS committed profiles ({len(real_resolved)}) resolve")

    if failures:
        for failure in failures:
            print(f"[profile:selftest] FAIL {failure}")
        return 1
    print(f"[profile:selftest] OK ({len(failures)} failure(s))")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="prove each profile rule can fail")
    parser.add_argument("--dump-effective", metavar="ID", help="print the resolved effective profile JSON")
    parser.add_argument("--emit-header", metavar="ID", help="print a generated C header for the effective profile")
    parser.add_argument("--emit-runtime-table", action="store_true",
                        help="print the generated runtime profile table for all committed profiles")
    parser.add_argument("--check", action="store_true", help="validate committed profiles (default)")
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    check_generated = not (args.dump_effective or args.emit_header or args.emit_runtime_table)
    problems, resolved = check_profiles(ROOT, check_generated=check_generated)
    if args.emit_runtime_table:
        if problems:
            for problem in problems:
                print(f"[profile] {problem}", file=sys.stderr)
            return 1
        print(emit_runtime_table(resolved), end="")
        return 0
    if args.dump_effective:
        effective = resolved.get(args.dump_effective)
        if effective is None:
            for problem in problems:
                print(f"[profile] {problem}", file=sys.stderr)
            print(f"[profile] unknown or invalid profile '{args.dump_effective}'", file=sys.stderr)
            return 2
        print(json.dumps(effective, indent=2, sort_keys=True))
        return 0
    if args.emit_header:
        effective = resolved.get(args.emit_header)
        if effective is None:
            for problem in problems:
                print(f"[profile] {problem}", file=sys.stderr)
            print(f"[profile] unknown or invalid profile '{args.emit_header}'", file=sys.stderr)
            return 2
        print(emit_header(effective), end="")
        return 0
    if problems:
        for problem in problems:
            print(f"[profile] {problem}")
        print(f"[profile] FAIL ({len(problems)} problem(s))")
        return 1
    print(f"[profile] OK ({len(resolved)} profile(s): "
          + ", ".join(sorted(resolved)) + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
