#!/usr/bin/env python3
"""AX-1 structure extension gate: classify the extension surface and hold it
fail-closed.

Why this gate exists: `PLAN-ARCH-EXT-2026-12-25.md` splits future model
structures into the classes A-G (ADR-E9) and requires that each class can be
declared, negotiated and (where unsupported) refused by name.  A ledger that no
gate reads drifts into prose, so this gate pins the AX-1 rules:

  G1 classification and coverage: every class A-G has a minimum fixture or a
     planned slice with a reason; every extension names valid classes (A is the
     baseline whenever B-E are declared); unknown or empty classes are red.
  G2 descriptor completeness: each extension declares its carrier, requires,
     shape, state, budget, dtype/quant cells, handlers, scalar reference, grad
     contract and evidence; the evidence pointer resolves to a real test and the
     declared shape matches the committed fixture bytes.
  G3 fail-closed / capability negotiation: the ledger names the refusal cases
     (unknown op/dtype/feature/backend, required extension, version too high,
     capacity deficit) and each pointer resolves to a test that contains the
     named capability token.
  G4 profile / budget: the declared deploy matrix is recomputed from
     `metadata.json` effective profiles (via `profile_gate.py --dump-effective`)
     and must match, and the library core must contain no heap allocation call.
  G7 on-device adaptation: the grad contract is explicit; `limited`/`trainable`
     claims are only green when every named handler has a `grad` mode.
  G8 compatibility: the committed artifact corpus digest is unchanged and the
     generated structure-class table equals `src/spec/vocab.yml` (one source).

G5 dtype/quant cells are checked against the handler's declared cells (G2); G6
now also covers the F-class host contract (host carrier, example location, the
contract tokens in the example source) and scans the public surface for F-layer
structural symbols. Performance and vendor-hook claims stay outside this gate.

Usage:
    python3 .github/project/structure_extension_gate.py
    python3 .github/project/structure_extension_gate.py --selftest
    python3 .github/project/structure_extension_gate.py --dump-matrix
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ".github/project/structure-extensions.json"
VOCAB = "src/spec/vocab.yml"
GENERATED_PY = "api/infinfer_import/vocab_py_generated.py"
PROFILE_GATE = ".github/project/profile_gate.py"
REQUIRED_PROFILES = ("default", "cortex-m23-32k", "cortex-m4-qemu", "soc-aarch64-linux")
CARRIERS = {"envelope", "capsule", "region", "host"}
SHAPE_KINDS = {"fixed", "bounded"}
STATE_KINDS = {"none", "temporary", "persistent"}
GRAD_VALUES = {"none", "limited", "trainable"}
REFUSAL_KINDS = {"require_op", "require_dtype", "require_feature", "require_backend",
                 "extension", "capacity"}
REQUIRED_REFUSALS = {"require_feature", "require_backend", "extension", "capacity"}
HEAP_PATTERN = re.compile(
    r"(?<![\w-])(malloc|calloc|realloc|free)\s*\(|operator\s+new\b|std::make_(unique|shared)\b")
SCAN_SUFFIXES = (".c", ".h", ".cpp", ".hpp", ".inc", ".ixx", ".cppm")
# F-layer structural names must stay out of the public matrix/ABI surface; the
# host example is the only place a tokenizer/sampler/loop name may appear.
F_LEAK_PATTERN = re.compile(r"tokenizer|sampler|chat_template|host_loop|detokenize", re.IGNORECASE)
F_LEAK_ROOTS = ("include", "src/spec", "src/kernel", "src/runtime", "src/format")
F_CONTRACT_TOKENS = ("host contract", "preprocess", "sampler", "stop", "loop state", "post-process")


def _load_vocab_classes(root: pathlib.Path) -> dict:
    import yaml

    vocab = yaml.safe_load((root / VOCAB).read_text(encoding="utf-8"))
    classes = {}
    for row in vocab.get("structure_classes") or []:
        classes[row["label"]] = {
            "name": row["name"], "code": row["code"], "scope": row["scope"]}
    return classes


def _load_generated(root: pathlib.Path) -> dict:
    sys.path.insert(0, str(root / "api"))
    from infinfer_import import vocab_py_generated as generated  # noqa: PLC0415

    return {
        "classes": dict(getattr(generated, "STRUCTURE_CLASSES", {})),
        "descriptors": dict(generated.OP_DESCRIPTORS),
    }


def _load_handler_modes(root: pathlib.Path) -> dict:
    import yaml

    vocab = yaml.safe_load((root / VOCAB).read_text(encoding="utf-8"))
    return {row["name"]: set(row["modes"]) for row in vocab.get("handler_modes") or []}


def _effective_profile(root: pathlib.Path, profile_id: str) -> dict:
    done = subprocess.run(
        [sys.executable, str(root / PROFILE_GATE), "--dump-effective", profile_id],
        capture_output=True, text=True, cwd=root)
    if done.returncode != 0:
        raise SystemExit(f"structure-ext: profile_gate --dump-effective {profile_id} failed: {done.stderr.strip()}")
    data = json.loads(done.stdout)
    return {
        "slots": data["limits"]["graph_max_slots"],
        "nodes": data["limits"]["graph_max_nodes"],
        "arena_bytes": data["budgets"].get("arena_bytes", 0),
        "stack_bytes": data["budgets"].get("stack_bytes", 0),
        "flash_bytes": data["budgets"].get("flash_bytes", 0),
    }


def _profile_verdict(effective: dict, budget: dict) -> tuple[str, list[str]]:
    reasons = []
    if int(budget.get("slots", 0)) > effective["slots"]:
        reasons.append(f"slots {budget.get('slots', 0)} > {effective['slots']}")
    if int(budget.get("nodes", 0)) > effective["nodes"]:
        reasons.append(f"nodes {budget.get('nodes', 0)} > {effective['nodes']}")
    for key in ("arena_bytes", "stack_bytes", "flash_bytes"):
        need = int(budget.get(key, 0))
        have = int(effective.get(key, 0))
        # 0 in a profile means "not declared" (unset), so it constrains nothing.
        if need > 0 and have > 0 and need > have:
            reasons.append(f"{key} {need} > {have}")
    return ("accept" if not reasons else "reject"), reasons


def _parse_fixture(root: pathlib.Path, rel: str) -> dict | None:
    path = root / rel
    if not path.is_file():
        return None
    sys.path.insert(0, str(root / "api"))
    from infinfer_import import blobfmt  # noqa: PLC0415

    data = path.read_bytes()
    container = data[:4] == blobfmt.CONTAINER_MAGIC and data[:8] != blobfmt.MAGIC
    if container:
        sections = blobfmt.container_sections(data)
        graph = next((payload for s_type, _flags, payload in sections
                      if s_type == blobfmt.SECTION_GRAPH), None)
        if graph is None:
            return None
        external = blobfmt.container_external_table(data)
        meta_payload = next((payload for s_type, _flags, payload in sections
                             if s_type == blobfmt.SECTION_META), b"")
        records = blobfmt.decode_meta(meta_payload) if meta_payload else None
    else:
        graph = data
        external = []
        records = None
    version, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    ops = [{code: name for name, code in blobfmt.OP.items()}[entry[0]]
           for entry in blobfmt.nodes(graph)]
    features = []
    if records:
        features = [(r["name"], r["version"]) for r in records
                    if r["kind"] == blobfmt.META_KIND_REQUIRE_FEATURE]
    return {
        "container": container,
        "version": version,
        "slots": slot_count,
        "nodes": node_count,
        "external": len(external),
        "features": sorted(features),
        "ops": sorted(set(ops)),
    }


def _corpus_digest(root: pathlib.Path, rel_root: str) -> str:
    base = root / rel_root
    digest = hashlib.sha256()
    files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in (".blob", ".infr"))
    for path in files:
        digest.update(str(path.relative_to(base)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _heap_hits(root: pathlib.Path) -> list[str]:
    hits = []
    for folder in ("src", "include"):
        for path in sorted((root / folder).rglob("*")):
            if path.suffix not in SCAN_SUFFIXES or not path.is_file():
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if HEAP_PATTERN.search(line):
                    hits.append(f"{path.relative_to(root)}:{number}")
    return hits


def _read_text(root: pathlib.Path, rel: str) -> str | None:
    path = root / rel
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8", errors="ignore")


def _f_leak_hits(root: pathlib.Path) -> list[str]:
    hits = []
    for folder in F_LEAK_ROOTS:
        base = root / folder
        paths = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
        for path in paths:
            if path.suffix in (".png", ".jpg", ".bin", ".blob", ".infr", ".golden"):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                match = F_LEAK_PATTERN.search(line)
                if match:
                    hits.append(f"{path.relative_to(root)}:{number} ({match.group(0)})")
    return hits


def context(root: pathlib.Path = ROOT) -> dict:
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    profiles = {pid: _effective_profile(root, pid)
                for pid in sorted(meta.get("build_profiles") or {})}
    return {
        "root": root,
        "classes": _load_vocab_classes(root),
        "generated": _load_generated(root),
        "handler_modes": _load_handler_modes(root),
        "profiles": profiles,
        "fixtures": {},
        "corpus_sha256": _corpus_digest(root, "test_package/resources"),
        "heap_hits": _heap_hits(root),
        "f_leak_hits": _f_leak_hits(root),
        "read": (lambda rel: _read_text(root, rel)),
    }


def _test_pointer_problems(ctx: dict, spec, prefix: str) -> list[str]:
    if not isinstance(spec, str) or "::" not in spec:
        return [f"{prefix} test pointer {spec!r} must be path::Suite.Test"]
    path, name = spec.split("::", 1)
    text = ctx["read"](path)
    if text is None:
        return [f"{prefix} test file {path} does not exist"]
    suite, dot, case = name.partition(".")
    if not dot:
        return [f"{prefix} test name {name!r} must be Suite.Test"]
    if f"TEST({suite}, {case})" not in text and f"TEST_F({suite}, {case})" not in text:
        return [f"{prefix} test {spec} names no TEST({suite}, {case}) in {path}"]
    return []


def _fixture(ctx: dict, rel: str) -> dict | None:
    if rel not in ctx["fixtures"]:
        ctx["fixtures"][rel] = _parse_fixture(ctx["root"], rel)
    return ctx["fixtures"][rel]


def check(data: dict, ctx: dict) -> list[str]:
    problems: list[str] = []
    if not isinstance(data, dict) or data.get("schema") != 1:
        return ["G1 structure-extensions.json: missing schema 1 record"]

    classes = ctx["classes"]
    coverage = data.get("class_coverage")
    if not isinstance(coverage, dict):
        problems.append("G1 class_coverage must be a mapping")
        coverage = {}
    missing = sorted(set(classes) - set(coverage))
    extra = sorted(set(coverage) - set(classes))
    if missing:
        problems.append(f"G1 class_coverage is missing class(es) {missing}")
    if extra:
        problems.append(f"G1 class_coverage names unknown class(es) {extra}")
    for label in sorted(coverage):
        entry = coverage[label]
        if not isinstance(entry, dict):
            problems.append(f"G1 class_coverage.{label} must be a mapping")
            continue
        status = entry.get("status")
        if status == "mvp":
            fixture = entry.get("fixture")
            if not isinstance(fixture, str) or not fixture:
                problems.append(f"G1 class_coverage.{label} mvp entry has no fixture")
            elif not (ctx["root"] / fixture).is_file():
                problems.append(f"G1 class_coverage.{label}.fixture {fixture} does not exist")
            problems.extend(_test_pointer_problems(ctx, entry.get("test"), f"G1 class_coverage.{label}"))
        elif status == "planned":
            for field in ("slice", "why"):
                if not isinstance(entry.get(field), str) or not entry[field].strip():
                    problems.append(f"G1 class_coverage.{label} planned entry has no {field}")
        else:
            problems.append(f"G1 class_coverage.{label}.status {status!r} must be mvp or planned")

    extensions = data.get("extensions")
    if not isinstance(extensions, list) or not extensions:
        problems.append("G1 extensions must be a non-empty list")
        extensions = []
    seen_ids = set()
    for index, entry in enumerate(extensions):
        if not isinstance(entry, dict):
            problems.append(f"G1 extensions[{index}] must be a mapping")
            continue
        label = str(entry.get("id") or f"extensions[{index}]")
        if not isinstance(entry.get("id"), str) or not entry["id"]:
            problems.append(f"G1 extensions[{index}] has no id")
        elif entry["id"] in seen_ids:
            problems.append(f"G1 duplicate extension id {entry['id']!r}")
        else:
            seen_ids.add(entry["id"])
        declared = entry.get("structure_classes")
        if not isinstance(declared, list) or not declared:
            problems.append(f"G1 {label}.structure_classes must be a non-empty list")
            declared = []
        unknown = sorted({c for c in declared if c not in classes})
        if unknown:
            problems.append(f"G1 {label}.structure_classes names unknown class(es) {unknown}")
        if len(set(declared)) != len(declared):
            problems.append(f"G1 {label}.structure_classes has duplicates")
        if any(c in ("B", "C", "D", "E") for c in declared) and "A" not in declared:
            problems.append(f"G1 {label}.structure_classes must include A when it declares B-E")
        is_host = "F" in declared

        # ---- G2: descriptor completeness -------------------------------------
        for field in ("carrier", "requires", "shape", "state", "budget", "dtype_quant_cells",
                      "handlers", "backend", "grad", "grad_reason", "evidence"):
            if field not in entry:
                problems.append(f"G2 {label} is missing field {field}")
        if entry.get("carrier") not in CARRIERS:
            problems.append(f"G2 {label}.carrier {entry.get('carrier')!r} is not one of {sorted(CARRIERS)}")
        requires = entry.get("requires")
        if not isinstance(requires, dict) or not requires:
            problems.append(f"G2 {label}.requires must be a non-empty mapping")
            requires = {}
        features = requires.get("features")
        if not isinstance(features, list) or any(not isinstance(item, str) or "@" not in item
                                                 for item in features):
            problems.append(f"G2 {label}.requires.features must be name@version strings")
            features = []
        shape = entry.get("shape")
        if not isinstance(shape, dict) or shape.get("kind") not in SHAPE_KINDS:
            problems.append(f"G2 {label}.shape.kind must be fixed or bounded")
            shape = {}
        for field in ("slots", "nodes"):
            if not isinstance(shape.get(field), int) or isinstance(shape.get(field), bool) \
                    or shape.get(field) <= 0:
                problems.append(f"G2 {label}.shape.{field} must be a positive integer")
        state = entry.get("state")
        if not isinstance(state, dict) or state.get("kind") not in STATE_KINDS:
            problems.append(f"G2 {label}.state.kind must be none, temporary or persistent")
            state = {}
        if not isinstance(state.get("bytes"), int) or isinstance(state.get("bytes"), bool) \
                or state.get("bytes", -1) < 0:
            problems.append(f"G2 {label}.state.bytes must be a non-negative integer")
        budget = entry.get("budget")
        if not isinstance(budget, dict):
            problems.append(f"G2 {label}.budget must be a mapping")
            budget = {}
        for field in ("slots", "nodes", "arena_bytes", "stack_bytes", "flash_bytes"):
            value = budget.get(field, 0)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                problems.append(f"G2 {label}.budget.{field} must be a non-negative integer")
        cells = entry.get("dtype_quant_cells")
        if not isinstance(cells, list) or not cells:
            problems.append(f"G2 {label}.dtype_quant_cells must be a non-empty list")
            cells = []
        handlers = entry.get("handlers")
        if not isinstance(handlers, list) or not handlers:
            problems.append(f"G2 {label}.handlers must be a non-empty list")
            handlers = []
        for handler in handlers:
            if handler not in ctx["handler_modes"]:
                problems.append(f"G2 {label}.handlers names unknown handler {handler!r}")
        backend = entry.get("backend")
        if not isinstance(backend, dict) or not isinstance(backend.get("scalar_reference"), str) \
                or not backend.get("scalar_reference"):
            problems.append(f"G2 {label}.backend.scalar_reference must name a handler")
            backend = {}
        scalar = backend.get("scalar_reference")
        if scalar and scalar not in ctx["handler_modes"]:
            problems.append(f"G2 {label}.backend.scalar_reference {scalar!r} has no handler mode row")
        # dtype/quant cells must be declared by at least one operator served by the scalar reference.
        if scalar and cells:
            served = [desc for desc in ctx["generated"]["descriptors"].values()
                      if desc.get("handler") == scalar]
            known_cells = sorted({cell for desc in served for cell in desc.get("dtype_quant") or []})
            missing_cells = [cell for cell in cells if cell not in known_cells]
            if missing_cells:
                problems.append(
                    f"G2 {label}.dtype_quant_cells {missing_cells} are not declared for handler {scalar!r} "
                    f"(declared: {known_cells})")

        evidence = entry.get("evidence")
        if not isinstance(evidence, dict) or not evidence:
            problems.append(f"G2 {label}.evidence must be a mapping")
            evidence = {}
        for field in (("fixture", "test") if is_host else ("fixture", "emitter", "test")):
            if not isinstance(evidence.get(field), str) or not evidence[field]:
                problems.append(f"G2 {label}.evidence.{field} is required")
        fixture_rel = evidence.get("fixture")
        parsed = None
        if isinstance(fixture_rel, str) and fixture_rel:
            if is_host and fixture_rel.endswith((".blob", ".infr")):
                problems.append(
                    f"G2 {label}.evidence.fixture {fixture_rel} must be a host artifact, not a graph blob")
            elif not (ctx["root"] / fixture_rel).is_file():
                problems.append(f"G2 {label}.evidence.fixture {fixture_rel} does not exist")
            elif not is_host:
                parsed = _fixture(ctx, fixture_rel)
                if parsed is None:
                    problems.append(f"G2 {label}.evidence.fixture {fixture_rel} cannot be parsed")
        emitter_rel = evidence.get("emitter")
        if isinstance(emitter_rel, str) and emitter_rel and not (ctx["root"] / emitter_rel).is_file():
            problems.append(f"G2 {label}.evidence.emitter {emitter_rel} does not exist")
        problems.extend(_test_pointer_problems(ctx, evidence.get("test"), f"G2 {label}.evidence"))
        if parsed is not None:
            if isinstance(shape.get("slots"), int) and shape.get("slots") != parsed["slots"]:
                problems.append(
                    f"G2 {label}.shape.slots {shape.get('slots')} disagrees with fixture {parsed['slots']}")
            if isinstance(shape.get("nodes"), int) and shape.get("nodes") != parsed["nodes"]:
                problems.append(
                    f"G2 {label}.shape.nodes {shape.get('nodes')} disagrees with fixture {parsed['nodes']}")
            declared_features = {item.split("@", 1)[0] for item in features}
            actual_features = {name for name, _version in parsed["features"]}
            undeclared = sorted(actual_features - declared_features)
            if undeclared:
                problems.append(
                    f"G2 {label}.requires.features omits fixture feature(s) {undeclared}")

        # ---- G7: grad contract -----------------------------------------------
        grad = entry.get("grad")
        if grad not in GRAD_VALUES:
            problems.append(f"G7 {label}.grad {grad!r} must be none, limited or trainable")
        if not isinstance(entry.get("grad_reason"), str) or not entry["grad_reason"].strip():
            problems.append(f"G7 {label}.grad_reason must state why")
        if grad in ("limited", "trainable"):
            for handler in handlers:
                modes = ctx["handler_modes"].get(handler, set())
                if "grad" not in modes:
                    problems.append(
                        f"G7 {label} claims grad {grad!r} but handler {handler!r} has no grad mode")

        # ---- G4: profile matrix ----------------------------------------------
        matrix = entry.get("profile_matrix")
        if not isinstance(matrix, dict):
            problems.append(f"G4 {label}.profile_matrix must be a mapping")
            matrix = {}
        absent = [pid for pid in REQUIRED_PROFILES if pid not in matrix]
        if absent:
            problems.append(f"G4 {label}.profile_matrix is missing profile(s) {absent}")
        for pid, declared in sorted(matrix.items()):
            if pid not in ctx["profiles"]:
                problems.append(f"G4 {label}.profile_matrix names unknown profile {pid!r}")
                continue
            computed, reasons = _profile_verdict(ctx["profiles"][pid], budget)
            if declared != computed:
                detail = f" ({'; '.join(reasons)})" if reasons else ""
                problems.append(
                    f"G4 {label}.profile_matrix[{pid}] says {declared!r} but the profile facts say {computed!r}{detail}")

        # ---- G6: F-class host contract / ABI leak boundary -------------------
        if is_host:
            if entry.get("carrier") != "host":
                problems.append(
                    f"G6 {label} declares F but carrier {entry.get('carrier')!r} must be host")
            test_rel = evidence.get("test")
            if isinstance(test_rel, str) and test_rel and not test_rel.startswith("test_package/test/"):
                problems.append(f"G6 {label} F example test {test_rel} must live under test_package/test/")
            if (isinstance(fixture_rel, str) and fixture_rel
                    and not fixture_rel.startswith("test_package/resources/")):
                problems.append(
                    f"G6 {label} F example fixture {fixture_rel} must live under test_package/resources/")
            if isinstance(test_rel, str) and "::" in test_rel:
                text = (ctx["read"](test_rel.split("::", 1)[0]) or "").lower()
                missing_tokens = [token for token in F_CONTRACT_TOKENS if token not in text]
                if missing_tokens:
                    problems.append(
                        f"G6 {label} F example source must document the host contract "
                        f"(missing {missing_tokens})")

    # ---- G6: F-layer structural symbols must not leak into the public surface --
    for hit in ctx.get("f_leak_hits") or []:
        problems.append(f"G6 F-layer structural symbol leaked into the public surface: {hit}")

    # ---- G3: fail-closed evidence -------------------------------------------
    refusals = data.get("refusals")
    if not isinstance(refusals, list) or not refusals:
        problems.append("G3 refusals must be a non-empty list")
        refusals = []
    seen_kinds = set()
    for index, entry in enumerate(refusals):
        if not isinstance(entry, dict):
            problems.append(f"G3 refusals[{index}] must be a mapping")
            continue
        case = str(entry.get("case") or f"refusals[{index}]")
        kind = entry.get("kind")
        if kind not in REFUSAL_KINDS:
            problems.append(f"G3 {case}.kind {kind!r} is not a declared refusal kind")
        else:
            seen_kinds.add(kind)
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            problems.append(f"G3 {case}.name is required")
        spec = entry.get("test")
        problems.extend(_test_pointer_problems(ctx, spec, f"G3 {case}"))
        if isinstance(spec, str) and "::" in spec and isinstance(name, str) and name:
            text = ctx["read"](spec.split("::", 1)[0]) or ""
            if name not in text:
                problems.append(f"G3 {case} names {name!r} but its test {spec.split('::', 1)[0]} never mentions it")
    missing_kinds = sorted(REQUIRED_REFUSALS - seen_kinds)
    if missing_kinds:
        problems.append(f"G3 refusals do not cover {missing_kinds}")

    accepts = data.get("accepts")
    if not isinstance(accepts, list) or not accepts:
        problems.append("G3 accepts must be a non-empty list")
        accepts = []
    for index, entry in enumerate(accepts):
        if not isinstance(entry, dict):
            problems.append(f"G3 accepts[{index}] must be a mapping")
            continue
        case = str(entry.get("case") or f"accepts[{index}]")
        problems.extend(_test_pointer_problems(ctx, entry.get("test"), f"G3 accepts {case}"))

    # ---- G4: no heap in the library core --------------------------------------
    for hit in ctx["heap_hits"]:
        problems.append(f"G4 heap allocation call in the library core: {hit}")

    # ---- G7 (continued): state contract sanity -------------------------------
    # (`state.kind == none` with a non-zero byte count is contradictory.)
    for entry in extensions:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("id") or "extensions[]")
        state = entry.get("state") if isinstance(entry.get("state"), dict) else {}
        if state.get("kind") == "none" and state.get("bytes", 0):
            problems.append(f"G7 {label}.state.kind none contradicts state.bytes {state.get('bytes')}")
        if state.get("kind") in ("temporary", "persistent") and not state.get("bytes"):
            problems.append(f"G7 {label}.state.kind {state.get('kind')!r} needs a positive state.bytes")

    # ---- G8: compatibility ----------------------------------------------------
    compat = data.get("compat")
    if not isinstance(compat, dict):
        problems.append("G8 compat must be a mapping")
        compat = {}
    if compat.get("corpus_sha256") != ctx["corpus_sha256"]:
        problems.append(
            f"G8 compat.corpus_sha256 {compat.get('corpus_sha256')!r} does not match the committed corpus "
            f"{ctx['corpus_sha256']}")
    if ctx["generated"]["classes"] != ctx["classes"]:
        problems.append("G8 generated STRUCTURE_CLASSES differs from src/spec/vocab.yml (run vocab_gen.py --write)")

    return problems


def _matrix_report(data: dict, ctx: dict) -> dict:
    out = {}
    for entry in data.get("extensions") or []:
        if not isinstance(entry, dict):
            continue
        budget = entry.get("budget") or {}
        out[str(entry.get("id"))] = {
            pid: dict(zip(("verdict", "reasons"), _profile_verdict(eff, budget)),
                      slots=eff["slots"], nodes=eff["nodes"],
                      arena_bytes=eff["arena_bytes"], stack_bytes=eff["stack_bytes"],
                      flash_bytes=eff["flash_bytes"])
            for pid, eff in ctx["profiles"].items()
        }
    return out


def _load_data(root: pathlib.Path = ROOT) -> dict:
    return json.loads((root / DATA).read_text(encoding="utf-8"))


def audit() -> int:
    ctx = context()
    data = _load_data()
    problems = check(data, ctx)
    if problems:
        for problem in problems:
            print(f"[structure-ext] FAIL {problem}")
        return 1
    print(f"[structure-ext] OK (7 classes, {len(data['extensions'])} extension(s), "
          f"{len(data['refusals'])} refusal(s), {len(data['accepts'])} accept case(s); "
          f"corpus sha256 {ctx['corpus_sha256'][:16]}...)")
    return 0


def selftest() -> int:
    ctx = context()
    base = _load_data()
    failures = 0

    def expect(label: str, mutated: dict, phrase: str | None) -> None:
        nonlocal failures
        problems = check(mutated, ctx)
        ok = (not problems) if phrase is None else any(phrase in problem for problem in problems)
        if ok:
            print(f"[structure-ext:selftest] PASS {label}")
        else:
            failures += 1
            print(f"[structure-ext:selftest] FAIL {label}: {problems}")

    expect("the committed ledger is green", copy.deepcopy(base), None)

    bad = copy.deepcopy(base)
    bad["class_coverage"]["A"]["status"] = "future"
    expect("an unknown class status is red", bad, "must be mvp or planned")

    bad = copy.deepcopy(base)
    del bad["class_coverage"]["G"]
    expect("a class missing from coverage is red", bad, "is missing class(es)")

    bad = copy.deepcopy(base)
    bad["class_coverage"]["D"] = {"status": "planned", "slice": "AX-3"}
    expect("a planned class with no reason is red", bad, "planned entry has no why")

    bad = copy.deepcopy(base)
    bad["extensions"][0]["structure_classes"] = ["H"]
    expect("an unknown structure class is red", bad, "unknown class(es)")

    bad = copy.deepcopy(base)
    bad["extensions"][0]["structure_classes"] = ["B"]
    expect("B without the A baseline is red", bad, "must include A")

    bad = copy.deepcopy(base)
    bad["extensions"][0].pop("grad")
    expect("a descriptor without grad is red", bad, "missing field grad")

    bad = copy.deepcopy(base)
    bad["extensions"][0]["dtype_quant_cells"] = ["fp64/none"]
    expect("a dtype/quant cell the matrix does not declare is red", bad, "are not declared for handler")

    bad = copy.deepcopy(base)
    bad["extensions"][0]["shape"]["slots"] = 64
    expect("a shape that disagrees with the fixture bytes is red", bad, "disagrees with fixture")

    bad = copy.deepcopy(base)
    bad["extensions"][0]["evidence"]["test"] = "test_package/test/unit/nope.cpp::Nope.Missing"
    expect("an evidence test that does not exist is red", bad, "test file")

    bad = copy.deepcopy(base)
    bad["extensions"][0]["handlers"] = ["softmax"]
    bad["extensions"][0]["grad"] = "trainable"
    expect("a trainable claim on a handler without grad is red", bad, "has no grad mode")

    bad = copy.deepcopy(base)
    bad["extensions"][0]["profile_matrix"]["cortex-m23-32k"] = "accept"
    expect("a flipped profile matrix entry is red", bad, "profile_matrix[cortex-m23-32k]")

    shape_index = next(i for i, entry in enumerate(base["extensions"]) if entry.get("id") == "shape_min")
    host_index = next(i for i, entry in enumerate(base["extensions"]) if entry.get("id") == "host_loop_min")

    bad = copy.deepcopy(base)
    bad["extensions"][shape_index]["requires"]["features"].remove("shape_table@1")
    expect("a shape-table feature omitted from the ledger is red", bad, "omits fixture feature")

    bad = copy.deepcopy(base)
    bad["extensions"][shape_index]["profile_matrix"]["cortex-m23-32k"] = "accept"
    expect("claiming the small MCU accepts the large shape is red", bad, "profile_matrix[cortex-m23-32k]")

    bad = copy.deepcopy(base)
    bad["extensions"][host_index]["carrier"] = "capsule"
    expect("an F extension without the host carrier is red", bad, "must be host")

    bad = copy.deepcopy(base)
    bad["extensions"][host_index]["evidence"]["fixture"] = "test_package/resources/format/sample_min.infr"
    expect("an F fixture pointing at a graph blob is red", bad, "must be a host artifact")

    bad = copy.deepcopy(base)
    bad["extensions"][host_index]["evidence"]["test"] = (
        "src/format/shape_binding.cpp::HostLoopMin.ThreeStepLoopIsDeterministicAndMatchesGolden")
    expect("an F example outside test_package/test is red", bad, "must live under test_package/test/")

    bad = copy.deepcopy(base)
    bad["refusals"] = [entry for entry in bad["refusals"] if entry.get("kind") != "capacity"]
    expect("dropping the capacity refusal is red", bad, "do not cover")

    bad = copy.deepcopy(base)
    bad["refusals"][0]["name"] = "not_in_the_test"
    expect("a refusal naming a token its test never mentions is red", bad, "never mentions it")

    bad = copy.deepcopy(base)
    bad["compat"]["corpus_sha256"] = "0" * 64
    expect("a stale artifact corpus digest is red", bad, "does not match the committed corpus")

    # The no-heap rule, the host-contract rule and the one-source rule need a context mutation,
    # not a ledger one.
    heap_ctx = dict(ctx)
    heap_ctx["heap_hits"] = ["src/fake.c:7"]
    problems = check(copy.deepcopy(base), heap_ctx)
    if any("heap allocation call" in problem for problem in problems):
        print("[structure-ext:selftest] PASS a heap allocation call in src/ is red")
    else:
        failures += 1
        print("[structure-ext:selftest] FAIL a heap allocation call in src/ is red")

    leak_ctx = dict(ctx)
    leak_ctx["f_leak_hits"] = ["include/infinfer/runtime/graph.h:42 (tokenizer)"]
    problems = check(copy.deepcopy(base), leak_ctx)
    if any("leaked into the public surface" in problem for problem in problems):
        print("[structure-ext:selftest] PASS an F-layer structural symbol in include/ is red")
    else:
        failures += 1
        print("[structure-ext:selftest] FAIL an F-layer structural symbol in include/ is red")

    contract_ctx = dict(ctx)
    base_read = ctx["read"]
    contract_ctx["read"] = (lambda rel: "" if rel.endswith("host_loop_min.cpp") else base_read(rel))
    problems = check(copy.deepcopy(base), contract_ctx)
    if any("must document the host contract" in problem for problem in problems):
        print("[structure-ext:selftest] PASS an F example without the host contract tokens is red")
    else:
        failures += 1
        print("[structure-ext:selftest] FAIL an F example without the host contract tokens is red")
    gen_ctx = dict(ctx)
    gen_ctx["generated"] = dict(ctx["generated"])
    gen_ctx["generated"]["classes"] = {"A": {"name": "static_dense", "code": 0, "scope": "graph"}}
    problems = check(copy.deepcopy(base), gen_ctx)
    if any("differs from src/spec/vocab.yml" in problem for problem in problems):
        print("[structure-ext:selftest] PASS a hand-edited generated class table is red")
    else:
        failures += 1
        print("[structure-ext:selftest] FAIL a hand-edited generated class table is red")

    print(f"[structure-ext:selftest] {'OK' if not failures else 'FAIL'} ({failures} failure(s))")
    return 0 if not failures else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--dump-matrix", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.dump_matrix:
        ctx = context()
        print(json.dumps(_matrix_report(_load_data(), ctx), indent=2, sort_keys=True))
        return 0
    return audit()


if __name__ == "__main__":
    raise SystemExit(main())
