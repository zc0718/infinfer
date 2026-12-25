#!/usr/bin/env python3
"""Generate format vocabulary and wire-shape tables from `src/spec/*.yml`.

`vocab.yml` and `format.yml` are the L0 sources for the stable numeric words
and record shapes shared by the `.infr` writer and its readers.  This script is
both the generator (`--write`) and the drift gate (`--check`, the default);
`--selftest` proves both directions on a throwaway tree.  Generated files carry
the manifest digest and must not be edited by hand.

Usage:
    python3 .github/project/vocab_gen.py --write
    python3 .github/project/vocab_gen.py
    python3 .github/project/vocab_gen.py --selftest
"""

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = pathlib.Path("src/spec/vocab.yml")
CPP_OUT = pathlib.Path("src/format/vocab_generated.inc")
PY_OUT = pathlib.Path("api/infinfer_import/vocab_py_generated.py")
DTYPE_FACTS_OUT = pathlib.Path("src/runtime/dtype_generated.inc")
FORMAT_MANIFEST = pathlib.Path("src/spec/format.yml")
MATRIX_MANIFEST = pathlib.Path("src/kernel/matrix.yml")
OP_DESCRIPTOR_KEYS = {
    "handler", "lowering", "arity_min", "arity", "outputs", "accepts_activation",
    "roles", "attrs", "layout", "backend", "matrix",
}
OP_LOWERINGS = {"declaration", "direct", "activated", "declined"}
OP_LAYOUTS = {"any", "nhwc", "row_major"}
STRUCTURE_CLASS_SCOPES = {"graph", "boundary"}
HANDLER_MODE_TOKENS = {
    "eval": "INFR_OP_MODE_EVAL",
    "grad": "INFR_OP_MODE_GRAD",
    "step": "INFR_OP_MODE_STEP",
}
HANDLER_MODE_ORDER = ("eval", "grad", "step")
FORMAT_CPP_OUT = pathlib.Path("src/format/format_generated.inc")
FORMAT_C_OUT = pathlib.Path("src/format/format_c_generated.h")
FORMAT_PY_OUT = pathlib.Path("api/infinfer_import/format_py_generated.py")
OP_FACTS_OUT = pathlib.Path("src/kernel/op_generated.inc")
KAT_CODES_OUT = pathlib.Path(".github/project/qa/kat/vocab_generated_kat.h")
TEST_CODES_OUT = pathlib.Path("test_package/test/unit/vocab_generated_test.hpp")
HANDLER_MODES_OUT = pathlib.Path("src/runtime/handler_modes_generated.inc")
ATTR_SCHEMA_TYPES = {
    "u32", "i32", "f32", "bool", "u32x2", "u32x4", "u32x8", "i64x4", "activation", "enum",
}
ATTR_VECTOR_LENGTHS = {"u32x2": 2, "u32x4": 4, "u32x8": 8, "i64x4": 4}


def load_yaml(path: pathlib.Path):
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def canonical_digest(data: dict) -> str:
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def matrix_rows(matrix: dict) -> dict:
    """Flatten `kernels` and `composed` rows keyed by operator name."""
    rows = {}
    if not isinstance(matrix, dict):
        return rows
    for section in ("kernels", "composed"):
        for name, row in (matrix.get(section) or {}).items():
            if isinstance(row, dict):
                rows[name] = dict(row, _section=section)
    return rows


def matrix_summary(row):
    """The fields an H-01 descriptor links from `matrix.yml`."""
    if row is None:
        return {"dtype_quant": [], "onnx": [], "tflite": [], "grad": "none", "tests": []}
    dtype_quant = []
    for pair in row.get("dtype_quant") or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            dtype_quant.append(f"{pair[0]}/{pair[1]}")
    onnx = []
    for item in row.get("onnx") or []:
        onnx.append(item.get("op") if isinstance(item, dict) else str(item))
    tflite = [str(item) for item in (row.get("tflite") or [])]
    tests = []
    kat = row.get("kat")
    if isinstance(kat, str) and kat and kat != "pending":
        tests.append(kat)
    tests.extend(str(item) for item in (row.get("grad_tests") or []))
    for landing in row.get("landing") or []:
        if not isinstance(landing, dict):
            continue
        for key in ("kat", "claim", "unit"):
            value = landing.get(key)
            if isinstance(value, str) and value:
                tests.append(value)
    return {
        "dtype_quant": dtype_quant,
        "onnx": [item for item in onnx if item],
        "tflite": tflite,
        "grad": str(row.get("grad") or "none"),
        "tests": sorted(set(tests)),
    }


def validate_matrix_links(data: dict, matrix: dict) -> list:
    problems = []
    rows = matrix_rows(matrix)
    descriptors = data.get("op_descriptors")
    if not isinstance(descriptors, dict):
        return problems
    for name, descriptor in descriptors.items():
        if not isinstance(descriptor, dict):
            continue
        matrix_key = descriptor.get("matrix")
        if matrix_key is None:
            continue
        row = rows.get(matrix_key)
        if row is None:
            problems.append(
                f"M42 op_descriptors.{name}.matrix {matrix_key!r} has no row in matrix.yml")
            continue
        if descriptor.get("handler") != matrix_key:
            problems.append(
                f"M43 op_descriptors.{name}.handler {descriptor.get('handler')!r} disagrees with matrix key {matrix_key!r}")
        if descriptor.get("backend") != matrix_key:
            problems.append(
                f"M44 op_descriptors.{name}.backend {descriptor.get('backend')!r} disagrees with matrix key {matrix_key!r}")
        if not matrix_summary(row)["dtype_quant"]:
            problems.append(
                f"M45 op_descriptors.{name}.matrix {matrix_key!r} has no dtype_quant capabilities")
    return problems


def validate(data: dict) -> list:
    problems = []
    if not isinstance(data, dict) or data.get("schema") != 1:
        problems.append("M0 manifest must be a mapping with schema: 1")
        return problems

    def unique(items, field, label):
        seen = {}
        for index, item in enumerate(items):
            if not isinstance(item, dict) or field not in item:
                problems.append(f"M1 {label}[{index}] has no '{field}'")
                continue
            value = item[field]
            if value in seen:
                problems.append(f"M2 {label} duplicate {field} {value!r} at {index} and {seen[value]}")
            seen[value] = index
        return seen

    def require_names(items, label):
        for index, item in enumerate(items):
            name = item.get("name") if isinstance(item, dict) else None
            if not isinstance(name, str) or not name or any(
                    not (ch.isalnum() or ch == "_") for ch in name):
                problems.append(f"M3 {label}[{index}] has invalid name {name!r}")
            elif name != name.lower():
                problems.append(f"M3 {label}[{index}] name {name!r} must be lowercase")

    ops = data.get("ops")
    if not isinstance(ops, list) or not ops:
        problems.append("M4 ops must be a non-empty list")
        ops = []
    require_names(ops, "ops")
    unique(ops, "name", "ops")
    codes = unique(ops, "code", "ops")
    for code, index in codes.items():
        if not isinstance(code, int) or isinstance(code, bool) or not 0 <= code <= 255:
            problems.append(f"M5 ops[{index}] code {code!r} is outside uint8")
    if len(codes) != len(ops):
        problems.append("M5 ops must have unique numeric codes")
    op_codes = sorted(code for code in codes if isinstance(code, int) and not isinstance(code, bool))
    if op_codes != list(range(len(ops))):
        problems.append("M49 ops codes must be contiguous from 0 (published codes are append-only)")

    if data.get("op_schema_version") != 1:
        problems.append("M33 op_schema_version must be 1")
    descriptors = data.get("op_descriptors")
    if not isinstance(descriptors, dict) or not descriptors:
        problems.append("M34 op_descriptors must be a non-empty mapping")
        descriptors = {}
    op_names = {item.get("name") for item in ops if isinstance(item, dict)}
    for name in sorted(op_names - set(descriptors)):
        problems.append(f"M35 op {name!r} has no op_descriptors entry")
    for name in sorted(set(descriptors) - op_names):
        problems.append(f"M35 op_descriptors.{name} names an op absent from ops")
    for name, descriptor in descriptors.items():
        if not isinstance(descriptor, dict):
            problems.append(f"M36 op_descriptors.{name} must be a mapping")
            continue
        unknown = sorted(set(descriptor) - OP_DESCRIPTOR_KEYS)
        if unknown:
            problems.append(f"M37 op_descriptors.{name} has unknown field(s) {unknown}")
        missing = sorted(OP_DESCRIPTOR_KEYS - set(descriptor))
        if missing:
            problems.append(f"M38 op_descriptors.{name} is missing field(s) {missing}")
        handler = descriptor.get("handler")
        if not isinstance(handler, str) or not handler:
            problems.append(f"M39 op_descriptors.{name}.handler must be a non-empty string")
        lowering = descriptor.get("lowering")
        lowered_ok = isinstance(lowering, str) and (
            lowering in OP_LOWERINGS or (lowering.startswith("alias:") and len(lowering) > 6))
        if not lowered_ok:
            problems.append(f"M40 op_descriptors.{name}.lowering {lowering!r} is not a declared rule")
        for field in ("arity_min", "arity", "outputs"):
            value = descriptor.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 16:
                problems.append(f"M41 op_descriptors.{name}.{field} {value!r} must be in 0..16")
        amin = descriptor.get("arity_min")
        amax = descriptor.get("arity")
        if isinstance(amin, int) and isinstance(amax, int) and amin > amax:
            problems.append(f"M41 op_descriptors.{name}.arity_min {amin} exceeds arity {amax}")
        if not isinstance(descriptor.get("accepts_activation"), bool):
            problems.append(f"M41 op_descriptors.{name}.accepts_activation must be a bool")
        if descriptor.get("layout") not in OP_LAYOUTS:
            problems.append(f"M41 op_descriptors.{name}.layout {descriptor.get('layout')!r} is unknown")
        backend = descriptor.get("backend")
        if not isinstance(backend, str) or not backend:
            problems.append(f"M41 op_descriptors.{name}.backend must be a non-empty string")
        for field in ("roles", "attrs"):
            values = descriptor.get(field)
            if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
                problems.append(f"M41 op_descriptors.{name}.{field} must be a list of non-empty strings")
            elif len(set(values)) != len(values):
                problems.append(f"M41 op_descriptors.{name}.{field} has duplicates")
        matrix_key = descriptor.get("matrix")
        if matrix_key is not None and (not isinstance(matrix_key, str) or not matrix_key):
            problems.append(f"M41 op_descriptors.{name}.matrix must be a matrix row name or null")
        if matrix_key is None and lowered_ok and (
                lowering in ("direct",) or (isinstance(lowering, str) and lowering.startswith("alias:"))):
            problems.append(f"M46 op_descriptors.{name} lowers to a matrix row but has matrix: null")

    acts = data.get("activations")
    if not isinstance(acts, list) or not acts:
        problems.append("M6 activations must be a non-empty list")
        acts = []
    require_names(acts, "activations")
    unique(acts, "name", "activations")
    act_codes = unique(acts, "code", "activations")
    unique(acts, "kind", "activations")
    act_sorted = sorted(
        (item.get("code"), item.get("name")) for item in acts if isinstance(item, dict)
        and isinstance(item.get("code"), int))
    if [code for code, _ in act_sorted] != list(range(len(acts))):
        problems.append("M7 activation codes must be contiguous from 0 (rows are indexed by code)")
    for index, item in enumerate(acts):
        if not isinstance(item, dict) or not isinstance(item.get("needs_f32"), bool):
            problems.append(f"M8 activations[{index}] needs_f32 must be a bool")
        kind = item.get("kind") if isinstance(item, dict) else None
        if not isinstance(kind, str) or not kind.startswith("k") or not kind[1:].isalnum():
            problems.append(f"M9 activations[{index}] kind {kind!r} is not a C++ enumerator")

    if data.get("attr_schema_version") != 1:
        problems.append("M50 attr_schema_version must be 1")
    attr_schema = data.get("attr_schema")
    if not isinstance(attr_schema, dict) or not attr_schema:
        problems.append("M51 attr_schema must be a non-empty mapping")
        attr_schema = {}
    activation_names = {item.get("name") for item in acts if isinstance(item, dict)}
    for attr_name, attr in attr_schema.items():
        if not isinstance(attr_name, str) or not attr_name or attr_name != attr_name.lower() or any(
                not (ch.isalnum() or ch == "_") for ch in attr_name):
            problems.append(f"M52 attr_schema has invalid attribute name {attr_name!r}")
            continue
        if not isinstance(attr, dict):
            problems.append(f"M53 attr_schema.{attr_name} must be a mapping")
            continue
        unknown = sorted(set(attr) - {"type", "default", "values"})
        if unknown:
            problems.append(f"M53 attr_schema.{attr_name} has unknown field(s) {unknown}")
        typ = attr.get("type")
        if typ not in ATTR_SCHEMA_TYPES:
            problems.append(f"M54 attr_schema.{attr_name}.type {typ!r} is not a declared type")
            continue
        if "default" not in attr:
            problems.append(f"M55 attr_schema.{attr_name} must declare default (null when required)")
            continue
        default = attr.get("default")
        values = attr.get("values")
        if typ == "activation":
            if values is not None:
                problems.append(f"M56 attr_schema.{attr_name} activation values are derived from activations")
            if default is not None and default not in activation_names:
                problems.append(f"M55 attr_schema.{attr_name}.default {default!r} is not an activation")
        elif typ == "enum":
            if not isinstance(values, list) or not values or any(
                    not isinstance(item, str) or not item for item in values):
                problems.append(f"M56 attr_schema.{attr_name}.values must be a non-empty string list")
            elif len(set(values)) != len(values):
                problems.append(f"M56 attr_schema.{attr_name}.values has duplicates")
            elif default is not None and default not in values:
                problems.append(f"M55 attr_schema.{attr_name}.default {default!r} is not in values")
        else:
            if values is not None:
                problems.append(f"M56 attr_schema.{attr_name} cannot declare values for type {typ}")
            if default is not None:
                if typ in ATTR_VECTOR_LENGTHS:
                    length = ATTR_VECTOR_LENGTHS[typ]
                    if not isinstance(default, list) or len(default) != length or any(
                            not isinstance(item, int) or isinstance(item, bool) for item in default):
                        problems.append(
                            f"M55 attr_schema.{attr_name}.default must be {length} integers or null")
                    elif typ.startswith("u32") and any(item < 0 for item in default):
                        problems.append(f"M55 attr_schema.{attr_name}.default must be non-negative")
                elif typ == "bool":
                    if not isinstance(default, bool):
                        problems.append(f"M55 attr_schema.{attr_name}.default must be a bool or null")
                elif typ in ("u32", "i32"):
                    if not isinstance(default, int) or isinstance(default, bool):
                        problems.append(f"M55 attr_schema.{attr_name}.default must be an integer or null")
                    elif typ == "u32" and default < 0:
                        problems.append(f"M55 attr_schema.{attr_name}.default must be non-negative")
                elif typ == "f32":
                    if not isinstance(default, (int, float)) or isinstance(default, bool):
                        problems.append(f"M55 attr_schema.{attr_name}.default must be a number or null")
    for name, descriptor in descriptors.items():
        if not isinstance(descriptor, dict):
            continue
        for attr_name in descriptor.get("attrs") or []:
            if isinstance(attr_name, str) and attr_name not in attr_schema:
                problems.append(f"M57 op_descriptors.{name}.attrs names undeclared attribute {attr_name!r}")

    dtypes = data.get("dtypes")
    if not isinstance(dtypes, list) or not dtypes:
        problems.append("M10 dtypes must be a non-empty list")
        dtypes = []
    require_names(dtypes, "dtypes")
    unique(dtypes, "name", "dtypes")
    wire_codes = unique(dtypes, "wire_code", "dtypes")
    for index, item in enumerate(dtypes):
        if not isinstance(item, dict):
            continue
        width = item.get("width")
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            problems.append(f"M11 dtypes[{index}] width {width!r} must be positive")
        mapped = item.get("mapped")
        if not isinstance(mapped, str) or not mapped.startswith("INFR_DTYPE_"):
            problems.append(f"M12 dtypes[{index}] mapped {mapped!r} must start with INFR_DTYPE_")
        since = item.get("since_version")
        if not isinstance(since, int) or isinstance(since, bool) or since < 1:
            problems.append(f"M13 dtypes[{index}] since_version {since!r} must be >= 1")
    dtype_sorted = sorted(
        (item.get("wire_code"), item.get("name")) for item in dtypes if isinstance(item, dict)
        and isinstance(item.get("wire_code"), int))
    if [code for code, _ in dtype_sorted] != list(range(1, len(dtypes) + 1)):
        problems.append("M14 dtype wire_code values must be contiguous from 1 (the decoder indexes stored-1)")

    builtin = data.get("builtin_dtypes")
    if not isinstance(builtin, list) or not builtin:
        problems.append("M18 builtin_dtypes must be a non-empty list")
        builtin = []
    require_names(builtin, "builtin_dtypes")
    unique(builtin, "name", "builtin_dtypes")
    unique(builtin, "mapped", "builtin_dtypes")
    stored_by_code = {
        item.get("wire_code"): item for item in dtypes
        if isinstance(item, dict) and isinstance(item.get("wire_code"), int)
    }
    seen_stored = {}
    seen_onnx = {}
    seen_tflite = {}
    for index, item in enumerate(builtin):
        if not isinstance(item, dict):
            continue
        width = item.get("width")
        if width not in (1, 2, 4):
            problems.append(f"M19 builtin_dtypes[{index}] width {width!r} must be 1, 2 or 4")
        mapped = item.get("mapped")
        if not isinstance(mapped, str) or not mapped.startswith("INFR_DTYPE_"):
            problems.append(f"M20 builtin_dtypes[{index}] mapped {mapped!r} must start with INFR_DTYPE_")
        for flag in ("float", "signed"):
            if not isinstance(item.get(flag), bool):
                problems.append(f"M21 builtin_dtypes[{index}] {flag} must be a bool")
        for field in ("numpy", "onnx", "tflite"):
            value = item.get(field)
            if not isinstance(value, str) or not value:
                problems.append(f"M22 builtin_dtypes[{index}] {field} must be a non-empty string")
        for field, seen in (("onnx_code", seen_onnx), ("tflite_code", seen_tflite)):
            code = item.get(field)
            if not isinstance(code, int) or isinstance(code, bool) or code < 0 or code > 255:
                problems.append(f"M26 builtin_dtypes[{index}] {field} {code!r} must be an integer in 0..255")
            elif code in seen:
                problems.append(f"M27 builtin_dtypes {field} {code} appears at {seen[code]} and {index}")
            else:
                seen[code] = index
        stored_code = item.get("stored_code")
        if stored_code is not None:
            if not isinstance(stored_code, int) or isinstance(stored_code, bool) or stored_code < 1:
                problems.append(f"M23 builtin_dtypes[{index}] stored_code {stored_code!r} must be >= 1")
            elif stored_code in seen_stored:
                problems.append(f"M24 builtin_dtypes stored_code {stored_code} appears at {seen_stored[stored_code]} and {index}")
            else:
                seen_stored[stored_code] = index
                wire = stored_by_code.get(stored_code)
                if wire is None:
                    problems.append(f"M23 builtin_dtypes[{index}] stored_code {stored_code} has no matching wire dtype")
                else:
                    for field in ("name", "width", "mapped"):
                        if item.get(field) != wire.get(field):
                            problems.append(
                                f"M24 builtin_dtypes[{index}] {field} disagrees with dtypes wire code {stored_code}")
    for wire in dtypes:
        if not isinstance(wire, dict):
            continue
        if not any(isinstance(item, dict) and item.get("stored_code") == wire.get("wire_code")
                   for item in builtin):
            problems.append(
                f"M25 dtype {wire.get('name')!r} is missing from builtin_dtypes with stored_code {wire.get('wire_code')}")

    quants = data.get("quant_kinds")
    if not isinstance(quants, list) or not quants:
        problems.append("M15 quant_kinds must be a non-empty list")
        quants = []
    require_names(quants, "quant_kinds")
    unique(quants, "name", "quant_kinds")
    q_codes = unique(quants, "code", "quant_kinds")
    unique(quants, "mapped", "quant_kinds")
    for code, index in q_codes.items():
        if not isinstance(code, int) or isinstance(code, bool) or not 0 <= code <= 255:
            problems.append(f"M16 quant_kinds[{index}] code {code!r} is outside uint8")
    if len(q_codes) != len(quants):
        problems.append("M17 quant_kinds must have unique numeric codes")
    q_names = set()
    for index, item in enumerate(quants):
        if not isinstance(item, dict):
            continue
        q_names.add(item.get("name"))
        mapped = item.get("mapped")
        if not isinstance(mapped, str) or not mapped.startswith("INFR_QUANT_"):
            problems.append(f"M28 quant_kinds[{index}] mapped {mapped!r} must start with INFR_QUANT_")
        for flag in ("uses_scale", "uses_zero_point", "per_channel", "per_group"):
            if not isinstance(item.get(flag), bool):
                problems.append(f"M29 quant_kinds[{index}] {flag} must be a bool")
    for index, item in enumerate(builtin):
        if not isinstance(item, dict):
            continue
        kinds = item.get("quant_kinds")
        if not isinstance(kinds, list) or not kinds:
            problems.append(f"M30 builtin_dtypes[{index}] quant_kinds must be a non-empty list")
            continue
        seen_kinds = set()
        for kind in kinds:
            if not isinstance(kind, str) or kind not in q_names:
                problems.append(f"M31 builtin_dtypes[{index}] unknown quant kind {kind!r}")
            elif kind in seen_kinds:
                problems.append(f"M32 builtin_dtypes[{index}] duplicate quant kind {kind!r}")
            else:
                seen_kinds.add(kind)

    if data.get("handler_modes_version") != 1:
        problems.append("M58 handler_modes_version must be 1")
    handler_modes = data.get("handler_modes")
    if not isinstance(handler_modes, list) or not handler_modes:
        problems.append("M59 handler_modes must be a non-empty list")
        handler_modes = []
    seen_handlers = {}
    for index, row in enumerate(handler_modes):
        if not isinstance(row, dict):
            problems.append(f"M60 handler_modes[{index}] must be a mapping")
            continue
        unknown = sorted(set(row) - {"name", "modes"})
        if unknown:
            problems.append(f"M60 handler_modes[{index}] has unknown field(s) {unknown}")
        name = row.get("name")
        if not isinstance(name, str) or not name or any(not (ch.isalnum() or ch == "_") for ch in name):
            problems.append(f"M61 handler_modes[{index}] has invalid name {name!r}")
        elif name != name.lower():
            problems.append(f"M61 handler_modes[{index}] name {name!r} must be lowercase")
        elif name in seen_handlers:
            problems.append(f"M62 handler_modes duplicate name {name!r} at {index} and {seen_handlers[name]}")
        else:
            seen_handlers[name] = index
        modes = row.get("modes")
        if not isinstance(modes, list) or not modes:
            problems.append(f"M63 handler_modes[{index}].modes must be a non-empty list")
            continue
        tokens = []
        for token in modes:
            if not isinstance(token, str) or token not in HANDLER_MODE_TOKENS:
                problems.append(f"M64 handler_modes[{index}].modes has unknown token {token!r}")
            elif token in tokens:
                problems.append(f"M64 handler_modes[{index}].modes duplicates {token!r}")
            else:
                tokens.append(token)
        if "eval" not in tokens:
            problems.append(f"M65 handler_modes[{index}] must include eval")
        if "step" in tokens and "grad" not in tokens:
            problems.append(f"M65 handler_modes[{index}] step requires grad")
        canonical = [token for token in HANDLER_MODE_ORDER if token in tokens]
        if tokens and tokens != canonical:
            problems.append(f"M65 handler_modes[{index}] modes must be in canonical order eval, grad, step")

    if data.get("structure_classes_version") != 1:
        problems.append("M66 structure_classes_version must be 1")
    structure_classes = data.get("structure_classes")
    if not isinstance(structure_classes, list) or not structure_classes:
        problems.append("M66 structure_classes must be a non-empty list")
        structure_classes = []
    seen_labels = {}
    seen_class_names = {}
    seen_class_codes = {}
    for index, row in enumerate(structure_classes):
        if not isinstance(row, dict):
            problems.append(f"M67 structure_classes[{index}] must be a mapping")
            continue
        unknown = sorted(set(row) - {"label", "name", "code", "scope"})
        if unknown:
            problems.append(f"M67 structure_classes[{index}] has unknown field(s) {unknown}")
        label = row.get("label")
        if not isinstance(label, str) or len(label) != 1 or not ("A" <= label <= "Z"):
            problems.append(
                f"M68 structure_classes[{index}] label {label!r} must be one uppercase ASCII letter")
        elif label in seen_labels:
            problems.append(
                f"M68 structure_classes duplicate label {label!r} at {index} and {seen_labels[label]}")
        else:
            seen_labels[label] = index
        name = row.get("name")
        if not isinstance(name, str) or not name or any(not (ch.isalnum() or ch == "_") for ch in name):
            problems.append(f"M69 structure_classes[{index}] has invalid name {name!r}")
        elif name != name.lower():
            problems.append(f"M69 structure_classes[{index}] name {name!r} must be lowercase")
        elif name in seen_class_names:
            problems.append(
                f"M69 structure_classes duplicate name {name!r} at {index} and {seen_class_names[name]}")
        else:
            seen_class_names[name] = index
        code = row.get("code")
        if not isinstance(code, int) or isinstance(code, bool) or code < 0:
            problems.append(f"M70 structure_classes[{index}] code {code!r} must be a non-negative integer")
        elif code in seen_class_codes:
            problems.append(
                f"M70 structure_classes duplicate code {code} at {index} and {seen_class_codes[code]}")
        else:
            seen_class_codes[code] = index
        scope = row.get("scope")
        if scope not in STRUCTURE_CLASS_SCOPES:
            problems.append(f"M71 structure_classes[{index}] scope {scope!r} must be graph or boundary")
    ordered = sorted(
        (row.get("code"), row.get("label")) for row in structure_classes
        if isinstance(row, dict) and isinstance(row.get("code"), int) and not isinstance(row.get("code"), bool))
    if [code for code, _ in ordered] != list(range(len(structure_classes))):
        problems.append("M70 structure_classes codes must be contiguous from 0 (append-only ordinals)")
    baseline_index = seen_labels.get("A")
    if (baseline_index is None or not isinstance(structure_classes[baseline_index], dict)
            or structure_classes[baseline_index].get("name") != "static_dense"
            or structure_classes[baseline_index].get("scope") != "graph"):
        problems.append("M72 structure_classes must contain label A = static_dense with scope graph")
    if not any(isinstance(row, dict) and row.get("scope") == "graph" for row in structure_classes):
        problems.append("M72 structure_classes must declare at least one graph-scope class")

    return problems


def render_cpp(data: dict, digest: str, matrix: dict = None) -> str:
    ops = sorted(data["ops"], key=lambda item: item["code"])
    acts = sorted(data["activations"], key=lambda item: item["code"])
    dtypes = sorted(data["dtypes"], key=lambda item: item["wire_code"])
    v6_count = sum(1 for item in dtypes if item["since_version"] <= 6)
    rows = matrix_rows(matrix or {})
    descriptors = data.get("op_descriptors") or {}

    lines = [
        "// Generated from src/spec/vocab.yml by .github/project/vocab_gen.py.",
        f"// manifest-sha256: {digest}",
        "// Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.",
        "",
        "struct DtypeRow {",
        "    uint32_t stored;",
        "    uint32_t width;",
        "    infr_dtype mapped;",
        "};",
        "",
        "constexpr DtypeRow kDtypes[] = {",
    ]
    for item in dtypes:
        lines.append("    {%dU, %dU, %s}," % (item["wire_code"], item["width"], item["mapped"]))
    lines.extend([
        "};",
        "",
        "constexpr uint32_t kDtypeCount = sizeof(kDtypes) / sizeof(kDtypes[0]);",
        f"constexpr uint32_t kDtypeCountV6 = {v6_count}U;",
        "",
        "struct QuantRow {",
        "    uint8_t code;",
        "    infr_quant_kind mapped;",
        "};",
        "",
        "constexpr QuantRow kQuantRows[] = {",
    ])
    for item in sorted(data["quant_kinds"], key=lambda item: item["code"]):
        lines.append("    {%dU, %s}," % (item["code"], item["mapped"]))
    lines.extend([
        "};",
        "",
        "constexpr uint32_t kQuantCount = sizeof(kQuantRows) / sizeof(kQuantRows[0]);",
        "",
        "struct OpRow {",
        "    uint8_t code;",
        "    const char* name;",
        "    const char* handler;",
        "    const char* lowering;",
        "    uint8_t arity_min;",
        "    uint8_t arity;",
        "    uint8_t outputs;",
        "    uint8_t accepts_activation;",
        "    const char* roles;",
        "    const char* attrs;",
        "    const char* layout;",
        "    const char* backend;",
        "    const char* matrix;",
        "    const char* dtype_quant;",
        "    const char* onnx;",
        "    const char* tflite;",
        "    const char* grad;",
        "    const char* tests;",
        "};",
        "",
        "constexpr OpRow kOps[] = {",
    ])
    for item in ops:
        descriptor = descriptors.get(item["name"], {})
        row = rows.get(descriptor.get("matrix")) if descriptor.get("matrix") else None
        summary = matrix_summary(row)
        lines.append(
            '    {%dU, "%s", "%s", "%s", %dU, %dU, %dU, %dU, "%s", "%s", "%s", "%s", "%s", "%s", "%s", "%s", "%s", "%s"},' % (
                item["code"], item["name"], descriptor.get("handler", ""), descriptor.get("lowering", ""),
                descriptor.get("arity_min", 0), descriptor.get("arity", 0), descriptor.get("outputs", 0),
                1 if descriptor.get("accepts_activation") else 0,
                ",".join(descriptor.get("roles") or []), ",".join(descriptor.get("attrs") or []),
                descriptor.get("layout", "any"), descriptor.get("backend", item["name"]),
                descriptor.get("matrix") or "", ",".join(summary["dtype_quant"]),
                ",".join(summary["onnx"]), ",".join(summary["tflite"]),
                summary["grad"], ",".join(summary["tests"])))
    lines.extend([
        "};",
        "",
        "constexpr uint32_t kOpCount = sizeof(kOps) / sizeof(kOps[0]);",
        f"constexpr uint32_t kOpSchemaVersion = {data.get('op_schema_version', 0)}U;",
        "",
        "enum class ActKind : uint8_t {",
    ])
    for item in acts:
        lines.append("    %s = %dU," % (item["kind"], item["code"]))
    lines.extend([
        "};",
        "",
        "struct ActRow {",
        "    ActKind kind;",
        "    const char* name;",
        "    bool needs_f32;",
        "};",
        "",
        "constexpr ActRow kActRows[] = {",
    ])
    for item in acts:
        lines.append('    {ActKind::%s, "%s", %s},' % (
            item["kind"], item["name"], "true" if item["needs_f32"] else "false"))
    lines.extend([
        "};",
        "",
        "constexpr uint32_t kActCount = sizeof(kActRows) / sizeof(kActRows[0]);",
        "",
    ])
    return "\n".join(lines)


def render_python(data: dict, digest: str, matrix: dict = None) -> str:
    ops = sorted(data["ops"], key=lambda item: item["code"])
    acts = sorted(data["activations"], key=lambda item: item["code"])
    dtypes = sorted(data["dtypes"], key=lambda item: item["wire_code"])
    quants = sorted(data["quant_kinds"], key=lambda item: item["code"])
    rows = matrix_rows(matrix or {})
    descriptors = data.get("op_descriptors") or {}

    def mapping(name: str, items: list, key: str, value: str) -> list:
        lines = [f"{name} = {{"]
        for item in items:
            lines.append(f'    "{item[key]}": {item[value]},')
        lines.append("}")
        return lines

    lines = [
        "# Generated from src/spec/vocab.yml by .github/project/vocab_gen.py.",
        f"# manifest-sha256: {digest}",
        "# Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.",
        "",
    ]
    lines.extend(mapping("OP", ops, "name", "code"))
    lines.append("")
    lines.append(f"OP_SCHEMA_VERSION = {data.get('op_schema_version', 0)}")
    lines.append("OP_DESCRIPTORS = {")
    for item in ops:
        descriptor = descriptors.get(item["name"], {})
        row = rows.get(descriptor.get("matrix")) if descriptor.get("matrix") else None
        summary = matrix_summary(row)
        lines.append(
            f'    "{item["name"]}": {{'
            f'"code": {item["code"]}, "handler": "{descriptor.get("handler", "")}", '
            f'"lowering": "{descriptor.get("lowering", "")}", '
            f'"arity_min": {descriptor.get("arity_min", 0)}, "arity": {descriptor.get("arity", 0)}, '
            f'"outputs": {descriptor.get("outputs", 0)}, '
            f'"accepts_activation": {"True" if descriptor.get("accepts_activation") else "False"}, '
            f'"roles": {descriptor.get("roles") or []!r}, "attrs": {descriptor.get("attrs") or []!r}, '
            f'"layout": "{descriptor.get("layout", "any")}", '
            f'"backend": "{descriptor.get("backend", item["name"])}", '
            f'"matrix": {descriptor.get("matrix")!r}, '
            f'"dtype_quant": {summary["dtype_quant"]!r}, "onnx": {summary["onnx"]!r}, '
            f'"tflite": {summary["tflite"]!r}, "grad": "{summary["grad"]}", '
            f'"tests": {summary["tests"]!r}}},')
    lines.append("}")
    lines.append("")
    lines.append(f"ATTR_SCHEMA_VERSION = {data.get('attr_schema_version', 0)}")
    lines.append("ATTR_SCHEMA = {")
    attr_schema = data.get("attr_schema") or {}
    activation_names = [item["name"] for item in acts]
    for attr_name in sorted(attr_schema):
        attr = attr_schema[attr_name]
        values = activation_names if attr["type"] == "activation" else attr.get("values", [])
        lines.append(
            f'    "{attr_name}": {{"type": "{attr["type"]}", '
            f'"default": {attr.get("default")!r}, "values": {values!r}}},')
    lines.append("}")
    lines.append("")
    lines.extend(mapping("ACT", acts, "name", "code"))
    lines.append("")
    lines.append(f"STRUCTURE_CLASSES_VERSION = {data.get('structure_classes_version', 0)}")
    lines.append("STRUCTURE_CLASSES = {")
    for item in sorted(data.get("structure_classes") or [], key=lambda row: row["code"]):
        lines.append(
            f'    "{item["label"]}": {{"name": "{item["name"]}", '
            f'"code": {item["code"]}, "scope": "{item["scope"]}"}},')
    lines.append("}")
    lines.append("")
    lines.extend(mapping("QUANT", quants, "name", "code"))
    lines.append("")
    lines.append("QUANT_INFO = {")
    for item in quants:
        lines.append(
            f'    "{item["name"]}": {{"code": {item["code"]}, "mapped": "{item["mapped"]}", '
            f'"uses_scale": {"True" if item["uses_scale"] else "False"}, '
            f'"uses_zero_point": {"True" if item["uses_zero_point"] else "False"}, '
            f'"per_channel": {"True" if item["per_channel"] else "False"}, '
            f'"per_group": {"True" if item["per_group"] else "False"}}},'
        )
    lines.append("}")
    lines.append("")
    for item in dtypes:
        symbol = "DTYPE_" + item["name"].upper()
        lines.append(f"{symbol} = {item['wire_code']}")
    lines.append("")
    lines.append("ELEM_SIZE = {")
    for item in dtypes:
        lines.append(f"    {item['wire_code']}: {item['width']},")
    lines.append("}")
    lines.append("")
    lines.append("DTYPE_NAMES = {")
    for item in dtypes:
        lines.append(f'    {item["wire_code"]}: "{item["name"]}",')
    lines.append("}")
    lines.append("")
    lines.append("BUILTIN_DTYPES = {")
    for item in data["builtin_dtypes"]:
        stored = item.get("stored_code")
        stored_literal = str(stored) if isinstance(stored, int) else "None"
        lines.append(
            f'    "{item["name"]}": {{"mapped": "{item["mapped"]}", "width": {item["width"]}, '
            f'"float": {"True" if item["float"] else "False"}, '
            f'"signed": {"True" if item["signed"] else "False"}, '
            f'"stored_code": {stored_literal}, "numpy": "{item["numpy"]}", '
            f'"onnx": "{item["onnx"]}", "onnx_code": {item["onnx_code"]}, '
            f'"tflite": "{item["tflite"]}", "tflite_code": {item["tflite_code"]}, '
            f'"quant_kinds": {item["quant_kinds"]!r}}},'
        )
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def render_dtype_facts(data: dict, digest: str) -> str:
    since_by_stored = {item["wire_code"]: item["since_version"] for item in data["dtypes"]}
    quant_code = {item["name"]: item["code"] for item in data["quant_kinds"]}
    lines = [
        "/* Generated from src/spec/vocab.yml by .github/project/vocab_gen.py. */",
        f"/* manifest-sha256: {digest} */",
        "/* Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest. */",
        "",
        "static const infr_dtype_info kDtypeFacts[] = {",
    ]
    for item in data["builtin_dtypes"]:
        stored = item.get("stored_code")
        stored_code = stored if isinstance(stored, int) else 0
        stored_flag = 1 if isinstance(stored, int) else 0
        since_version = since_by_stored.get(stored, 0) if isinstance(stored, int) else 0
        quant_mask = 0
        for kind in item["quant_kinds"]:
            quant_mask |= 1 << quant_code[kind]
        lines.append(
            '    {%s, %dU, %dU, %dU, %dU, %dU, "%s", "%s", "%s", "%s", %dU, %dU, %dU, %dU},' % (
                item["mapped"], item["width"], stored_code,
                1 if item["float"] else 0, 1 if item["signed"] else 0, stored_flag,
                item["name"], item["numpy"], item["onnx"], item["tflite"],
                since_version, quant_mask, item["onnx_code"], item["tflite_code"]))
    lines.extend(["};", "", "static const infr_quant_kind_info kQuantKindFacts[] = {"])
    for item in sorted(data["quant_kinds"], key=lambda item: item["code"]):
        lines.append(
            '    {%s, %dU, %dU, %dU, %dU, "%s"},' % (
                item["mapped"],
                1 if item["uses_scale"] else 0,
                1 if item["uses_zero_point"] else 0,
                1 if item["per_channel"] else 0,
                1 if item["per_group"] else 0,
                item["name"]))
    lines.extend(["};", ""])
    return "\n".join(lines)


FIELD_TYPES = {"u8": 1, "u16": 2, "u32": 4, "u64": 8, "i32": 4, "f32": 4, "bytes": None}
REQUIRED_META_KINDS = {
    "producer", "require_op", "require_dtype", "require_feature", "require_backend", "extension", "hint",
}


def camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_"))


def field_layout_problems(fields, limit: int, label: str, problems: list) -> dict:
    """Validate one field list and return `{name: field}`.

    A field has to stay inside its record, have a width consistent with its
    declared atomic type/count, and not overlap a neighbour.  These are the
    checks that turn a typo in a schema edit into a red gate instead of a
    silently shifted field.
    """
    by_name = {}
    spans = []
    if not isinstance(fields, list) or not fields:
        problems.append(f"F10 {label}.fields must be a non-empty list")
        return by_name
    for index, item in enumerate(fields):
        if not isinstance(item, dict):
            problems.append(f"F11 {label}.fields[{index}] must be a mapping")
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name or any(not (ch.isalnum() or ch == "_") for ch in name):
            problems.append(f"F12 {label}.fields[{index}] has invalid name {name!r}")
            continue
        if name != name.lower():
            problems.append(f"F12 {label}.fields[{index}] name {name!r} must be lowercase")
        if name in by_name:
            problems.append(f"F13 {label} duplicate field name {name!r}")
            continue
        by_name[name] = item
        offset = item.get("offset")
        width = item.get("width")
        typ = item.get("type")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            problems.append(f"F14 {label}.{name} offset {offset!r} must be a non-negative integer")
            continue
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            problems.append(f"F15 {label}.{name} width {width!r} must be a positive integer")
            continue
        if offset + width > limit:
            problems.append(f"F16 {label}.{name} [offset {offset}, width {width}] escapes the {limit}-byte record")
        if typ not in FIELD_TYPES:
            problems.append(f"F17 {label}.{name} type {typ!r} is not one of {sorted(FIELD_TYPES)}")
        else:
            element = FIELD_TYPES[typ]
            count = item.get("count", 1)
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                problems.append(f"F18 {label}.{name} count {count!r} must be a positive integer")
            elif typ == "bytes":
                if count != 1 and width != count:
                    problems.append(f"F18 {label}.{name} bytes width {width} disagrees with count {count}")
            elif width != element * count:
                problems.append(
                    f"F19 {label}.{name} type {typ} x{count} needs width {element * count}, got {width}")
        spans.append((offset, offset + width, name))
    spans.sort()
    for (start_a, end_a, name_a), (start_b, _end_b, name_b) in zip(spans, spans[1:]):
        if end_a > start_b:
            problems.append(f"F20 {label} fields {name_a} and {name_b} overlap")
    return by_name


def validate_format(data: dict) -> list:
    problems = []
    if not isinstance(data, dict) or data.get("schema") != 1:
        problems.append("F0 format manifest must be a mapping with schema: 1")
        return problems

    def hex_magic(value, expected: int, label: str):
        try:
            magic = bytes.fromhex(value) if isinstance(value, str) else b""
        except ValueError:
            magic = b""
        if len(magic) != expected:
            problems.append(f"F2 {label}.magic_hex must encode exactly {expected} bytes")
        return magic

    container = data.get("container")
    if not isinstance(container, dict):
        problems.append("F21 container must be a mapping")
        container = {}
    hex_magic(container.get("magic_hex"), 4, "container")
    header = container.get("header") if isinstance(container.get("header"), dict) else {}
    entry = container.get("entry") if isinstance(container.get("entry"), dict) else {}
    header_size = header.get("size")
    if not isinstance(header_size, int) or isinstance(header_size, bool) or header_size <= 0:
        problems.append("F22 container.header.size must be a positive integer")
        header_size = 0
    field_layout_problems(header.get("fields"), header_size, "container.header", problems)
    stride = entry.get("stride")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
        problems.append("F23 container.entry.stride must be a positive integer")
        stride = 0
    field_layout_problems(entry.get("fields"), stride, "container.entry", problems)
    align = container.get("align")
    if not isinstance(align, int) or isinstance(align, bool) or align <= 0 or (align & (align - 1)) != 0:
        problems.append("F24 container.align must be a positive power of two")
    max_sections = container.get("max_sections")
    if not isinstance(max_sections, int) or isinstance(max_sections, bool) or max_sections <= 0:
        problems.append("F25 container.max_sections must be a positive integer")
    section_types = container.get("section_types")
    if not isinstance(section_types, list) or not section_types:
        problems.append("F26 container.section_types must be a non-empty list")
        section_types = []
    seen_sections = {}
    for index, item in enumerate(section_types):
        name = item.get("name") if isinstance(item, dict) else None
        code = item.get("code") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            problems.append(f"F27 container.section_types[{index}] has invalid name {name!r}")
        elif name in seen_sections:
            problems.append(f"F28 container duplicate section name {name!r}")
        if not isinstance(code, int) or isinstance(code, bool) or code <= 0:
            problems.append(f"F27 container.section_types[{index}] code {code!r} must be positive")
        elif code in seen_sections.values():
            problems.append(f"F28 container duplicate section code {code}")
        if isinstance(name, str):
            seen_sections[name] = code

    graph = data.get("graph")
    if not isinstance(graph, dict):
        problems.append("F1 graph must be a mapping")
        return problems
    hex_magic(graph.get("magic_hex"), 8, "graph")
    graph_header_size = graph.get("header_size")
    if not isinstance(graph_header_size, int) or isinstance(graph_header_size, bool) or graph_header_size <= 0:
        problems.append("F3 graph.header_size must be a positive integer")
        graph_header_size = 0
    field_layout_problems(graph.get("header_fields"), graph_header_size, "graph.header", problems)

    node_layouts = graph.get("node_layouts")
    slot_layouts = graph.get("slot_layouts")
    if not isinstance(node_layouts, dict) or not node_layouts:
        problems.append("F29 graph.node_layouts must be a non-empty mapping")
        node_layouts = {}
    if not isinstance(slot_layouts, dict) or not slot_layouts:
        problems.append("F30 graph.slot_layouts must be a non-empty mapping")
        slot_layouts = {}
    node_fields = {}
    for name, layout in node_layouts.items():
        fields = layout.get("fields") if isinstance(layout, dict) else None
        node_fields[name] = field_layout_problems(fields, 1 << 30, f"graph.node_layouts.{name}", problems)
    slot_fields = {}
    for name, layout in slot_layouts.items():
        fields = layout.get("fields") if isinstance(layout, dict) else None
        slot_fields[name] = field_layout_problems(fields, 1 << 30, f"graph.slot_layouts.{name}", problems)
    common_slot_shape = {}
    for layout_name, fields in slot_fields.items():
        for field_name, field in fields.items():
            key = (field.get("offset"), field.get("width"), field.get("type"), field.get("count", 1))
            if field_name in common_slot_shape and common_slot_shape[field_name] != key:
                problems.append(
                    f"F31 graph.slot_layouts.{layout_name}.{field_name} disagrees with another slot layout")
            common_slot_shape[field_name] = key

    default_version = graph.get("default_version")
    versions = graph.get("versions")
    if not isinstance(versions, list) or not versions:
        problems.append("F4 graph.versions must be a non-empty list")
        return problems
    seen = {}
    for index, item in enumerate(versions):
        if not isinstance(item, dict):
            problems.append(f"F5 graph.versions[{index}] must be a mapping")
            continue
        for field in ("version", "node_size", "ref_max", "slot_header"):
            value = item.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                problems.append(f"F6 graph.versions[{index}].{field} must be a positive integer")
        version = item.get("version")
        if isinstance(version, int):
            if version in seen:
                problems.append(f"F7 duplicate graph version {version}")
            seen[version] = index
        node_layout = item.get("node_layout")
        slot_layout = item.get("slot_layout")
        if node_layout not in node_fields:
            problems.append(f"F32 graph.versions[{index}].node_layout {node_layout!r} is not declared")
        if slot_layout not in slot_fields:
            problems.append(f"F33 graph.versions[{index}].slot_layout {slot_layout!r} is not declared")
        if isinstance(item.get("node_size"), int) and node_layout in node_fields:
            field_layout_problems(list(node_fields[node_layout].values()), item["node_size"],
                                  f"graph.versions[{index}].node", problems)
            refs = node_fields[node_layout].get("refs")
            if refs is not None and refs.get("width") != item.get("ref_max", 0) * 4:
                problems.append(
                    f"F34 graph.versions[{index}].ref_max {item.get('ref_max')} disagrees with refs width {refs.get('width')}")
            for field_name in ("dilation_h", "dilation_w"):
                if field_name in node_fields[node_layout] and item["version"] < 6:
                    problems.append(
                        f"F35 graph.versions[{index}] carries {field_name} before v6")
            if item["version"] >= 6 and not {"dilation_h", "dilation_w"} <= set(node_fields[node_layout]):
                problems.append(f"F35 graph.versions[{index}] is v6+ but its node layout lacks dilation fields")
        if isinstance(item.get("slot_header"), int) and slot_layout in slot_fields:
            field_layout_problems(list(slot_fields[slot_layout].values()), item["slot_header"],
                                  f"graph.versions[{index}].slot", problems)
    numbers = sorted(seen)
    if numbers and numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        problems.append("F8 graph versions must be contiguous")
    if numbers and numbers[0] < 2:
        problems.append("F36 graph versions must start at v2 or later")
    if default_version not in seen:
        problems.append("F9 graph.default_version must name a declared version")

    meta = data.get("meta")
    if not isinstance(meta, dict):
        problems.append("F37 meta must be a mapping")
        meta = {}
    hex_magic(meta.get("magic_hex"), 8, "meta")
    meta_schema = meta.get("schema_version")
    if not isinstance(meta_schema, int) or isinstance(meta_schema, bool) or meta_schema <= 0:
        problems.append("F38 meta.schema_version must be a positive integer")
    meta_header = meta.get("header") if isinstance(meta.get("header"), dict) else {}
    meta_header_size = meta_header.get("size")
    if not isinstance(meta_header_size, int) or isinstance(meta_header_size, bool) or meta_header_size <= 0:
        problems.append("F39 meta.header.size must be a positive integer")
        meta_header_size = 0
    field_layout_problems(meta_header.get("fields"), meta_header_size, "meta.header", problems)
    meta_record = meta.get("record") if isinstance(meta.get("record"), dict) else {}
    meta_record_size = meta_record.get("header_size")
    if not isinstance(meta_record_size, int) or isinstance(meta_record_size, bool) or meta_record_size <= 0:
        problems.append("F40 meta.record.header_size must be a positive integer")
        meta_record_size = 0
    field_layout_problems(meta_record.get("fields"), meta_record_size, "meta.record", problems)
    ext_desc = meta.get("extension_descriptor")
    if not isinstance(ext_desc, dict):
        problems.append("F46 meta.extension_descriptor must be a mapping")
        ext_desc = {}
    ext_desc_size = ext_desc.get("size")
    if not isinstance(ext_desc_size, int) or isinstance(ext_desc_size, bool) or ext_desc_size <= 0:
        problems.append("F47 meta.extension_descriptor.size must be a positive integer")
        ext_desc_size = 0
    ext_fields = field_layout_problems(ext_desc.get("fields"), ext_desc_size,
                                       "meta.extension_descriptor", problems)
    capability = ext_fields.get("capability")
    if capability is not None and capability.get("width", 0) <= 0:
        problems.append("F48 meta.extension_descriptor.capability must have positive width")
    shape_table = meta.get("shape_table")
    if not isinstance(shape_table, dict):
        problems.append("F64 meta.shape_table must be a mapping")
        shape_table = {}
    hex_magic(shape_table.get("magic_hex"), 8, "meta.shape_table")
    shape_schema = shape_table.get("schema_version")
    if not isinstance(shape_schema, int) or isinstance(shape_schema, bool) or shape_schema <= 0:
        problems.append("F65 meta.shape_table.schema_version must be a positive integer")
    shape_max = shape_table.get("max_entries")
    if not isinstance(shape_max, int) or isinstance(shape_max, bool) or shape_max <= 0:
        problems.append("F66 meta.shape_table.max_entries must be a positive integer")
    shape_header = shape_table.get("header") if isinstance(shape_table.get("header"), dict) else {}
    shape_header_size = shape_header.get("size")
    if (not isinstance(shape_header_size, int) or isinstance(shape_header_size, bool)
            or shape_header_size <= 0):
        problems.append("F67 meta.shape_table.header.size must be a positive integer")
        shape_header_size = 0
    shape_header_fields = field_layout_problems(shape_header.get("fields"), shape_header_size,
                                                "meta.shape_table.header", problems)
    if shape_header_fields.get("magic") is not None and shape_header_fields["magic"].get("width") != 8:
        problems.append("F68 meta.shape_table.header.magic must have width 8")
    for required in ("schema_version", "header_size", "entry_count"):
        if required not in shape_header_fields:
            problems.append(f"F69 meta.shape_table.header is missing {required}")
    shape_entry = shape_table.get("entry") if isinstance(shape_table.get("entry"), dict) else {}
    shape_count_width = shape_entry.get("count_width")
    if (not isinstance(shape_count_width, int) or isinstance(shape_count_width, bool)
            or shape_count_width <= 0):
        problems.append("F70 meta.shape_table.entry.count_width must be a positive integer")
    shape_override = shape_table.get("override") if isinstance(shape_table.get("override"), dict) else {}
    shape_stride = shape_override.get("stride")
    if not isinstance(shape_stride, int) or isinstance(shape_stride, bool) or shape_stride <= 0:
        problems.append("F71 meta.shape_table.override.stride must be a positive integer")
        shape_stride = 0
    shape_override_fields = field_layout_problems(shape_override.get("fields"), shape_stride,
                                                  "meta.shape_table.override", problems)
    for required in ("slot_index", "rank", "dims"):
        if required not in shape_override_fields:
            problems.append(f"F72 meta.shape_table.override is missing {required}")
    kinds = meta.get("kinds")
    if not isinstance(kinds, list) or not kinds:
        problems.append("F41 meta.kinds must be a non-empty list")
        kinds = []
    kind_names = set()
    kind_codes = set()
    for index, item in enumerate(kinds):
        name = item.get("name") if isinstance(item, dict) else None
        code = item.get("code") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            problems.append(f"F42 meta.kinds[{index}] has invalid name {name!r}")
        elif name in kind_names:
            problems.append(f"F43 meta duplicate kind name {name!r}")
        else:
            kind_names.add(name)
        if not isinstance(code, int) or isinstance(code, bool) or not 1 <= code <= 255:
            problems.append(f"F42 meta.kinds[{index}] code {code!r} must be in 1..255")
        elif code in kind_codes:
            problems.append(f"F43 meta duplicate kind code {code}")
        else:
            kind_codes.add(code)
    missing_kinds = sorted(REQUIRED_META_KINDS - kind_names)
    if missing_kinds:
        problems.append(f"F44 meta.kinds is missing {missing_kinds}")
    producer = meta.get("producer")
    if not isinstance(producer, dict) or not isinstance(producer.get("name"), str) or not producer.get("name"):
        problems.append("F45 meta.producer.name must be a non-empty string")
    if not isinstance(producer.get("version"), int) if isinstance(producer, dict) else True:
        problems.append("F45 meta.producer.version must be an integer")
    features = meta.get("features", [])
    if not isinstance(features, list):
        problems.append("F46 meta.features must be a list")
        features = []
    seen_features = set()
    for index, item in enumerate(features):
        name = item.get("name") if isinstance(item, dict) else None
        version = item.get("version") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            problems.append(f"F47 meta.features[{index}] has invalid name {name!r}")
        elif name in seen_features or name == "graph":
            problems.append(f"F48 meta feature {name!r} is duplicated or reserved")
        else:
            seen_features.add(name)
        if not isinstance(version, int) or isinstance(version, bool) or version <= 0:
            problems.append(f"F47 meta.features[{index}] version {version!r} must be positive")
    backends = meta.get("backends", [])
    if not isinstance(backends, list):
        problems.append("F49 meta.backends must be a list")
        backends = []
    seen_backends = set()
    for index, item in enumerate(backends):
        name = item.get("name") if isinstance(item, dict) else None
        version = item.get("version") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            problems.append(f"F50 meta.backends[{index}] has invalid name {name!r}")
        elif name in seen_backends:
            problems.append(f"F51 meta backend {name!r} is duplicated")
        else:
            seen_backends.add(name)
        if not isinstance(version, int) or isinstance(version, bool) or version <= 0:
            problems.append(f"F50 meta.backends[{index}] version {version!r} must be positive")
    tensors = data.get("tensors")
    if not isinstance(tensors, dict):
        problems.append("F52 tensors must be a mapping")
        tensors = {}
    hex_magic(tensors.get("magic_hex"), 8, "tensors")
    tensor_schema = tensors.get("schema_version")
    if not isinstance(tensor_schema, int) or isinstance(tensor_schema, bool) or tensor_schema <= 0:
        problems.append("F53 tensors.schema_version must be a positive integer")
    tensor_flag = tensors.get("record_flag_external")
    if not isinstance(tensor_flag, int) or isinstance(tensor_flag, bool) or tensor_flag <= 0:
        problems.append("F54 tensors.record_flag_external must be a positive integer")
    tensor_max = tensors.get("max_records")
    if not isinstance(tensor_max, int) or isinstance(tensor_max, bool) or tensor_max <= 0:
        problems.append("F54 tensors.max_records must be a positive integer")
    tensor_header = tensors.get("header") if isinstance(tensors.get("header"), dict) else {}
    tensor_header_size = tensor_header.get("size")
    if not isinstance(tensor_header_size, int) or isinstance(tensor_header_size, bool) or tensor_header_size <= 0:
        problems.append("F55 tensors.header.size must be a positive integer")
        tensor_header_size = 0
    tensor_header_fields = field_layout_problems(
        tensor_header.get("fields"), tensor_header_size, "tensors.header", problems)
    tensor_record = tensors.get("record") if isinstance(tensors.get("record"), dict) else {}
    tensor_stride = tensor_record.get("stride")
    if not isinstance(tensor_stride, int) or isinstance(tensor_stride, bool) or tensor_stride <= 0:
        problems.append("F56 tensors.record.stride must be a positive integer")
        tensor_stride = 0
    tensor_record_fields = field_layout_problems(
        tensor_record.get("fields"), tensor_stride, "tensors.record", problems)
    magic_field = tensor_header_fields.get("magic")
    if magic_field is not None and magic_field.get("width") != 8:
        problems.append("F57 tensors.header.magic must have width 8")
    for required in ("slot_index", "flags", "offset", "length", "crc32", "reserved"):
        if required not in tensor_record_fields:
            problems.append(f"F58 tensors.record is missing {required}")
    plan = data.get("plan")
    if not isinstance(plan, dict):
        problems.append("F59 plan must be a mapping")
        plan = {}
    hex_magic(plan.get("magic_hex"), 8, "plan")
    plan_schema = plan.get("schema_version")
    if not isinstance(plan_schema, int) or isinstance(plan_schema, bool) or plan_schema <= 0:
        problems.append("F60 plan.schema_version must be a positive integer")
    plan_header = plan.get("header") if isinstance(plan.get("header"), dict) else {}
    plan_header_size = plan_header.get("size")
    if not isinstance(plan_header_size, int) or isinstance(plan_header_size, bool) or plan_header_size <= 0:
        problems.append("F61 plan.header.size must be a positive integer")
        plan_header_size = 0
    plan_fields = field_layout_problems(plan_header.get("fields"), plan_header_size, "plan.header", problems)
    if plan_fields.get("magic") is not None and plan_fields["magic"].get("width") != 8:
        problems.append("F62 plan.header.magic must have width 8")
    for required in ("schema_version", "header_size", "flags", "slot_count", "node_count",
                     "workspace_bytes", "reserved"):
        if required not in plan_fields:
            problems.append(f"F63 plan.header is missing {required}")
    return problems


def _field_map(fields) -> dict:
    return {item["name"]: item for item in fields}


def _layout_field(layouts: dict, layout_name: str, field_name: str):
    return _field_map(layouts[layout_name]["fields"]).get(field_name)


def render_format_cpp(data: dict, digest: str) -> str:
    graph = data["graph"]
    magic = bytes.fromhex(graph["magic_hex"])
    versions = sorted(graph["versions"], key=lambda item: item["version"])
    first = versions[0]
    by_version = {item["version"]: item for item in versions}
    node_layouts = graph["node_layouts"]
    slot_layouts = graph["slot_layouts"]
    lines = [
        "// Generated from src/spec/format.yml by .github/project/vocab_gen.py.",
        f"// manifest-sha256: {digest}",
        "// Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.",
        "",
        "constexpr uint8_t kMagic[8] = {" + ", ".join("0x%02XU" % byte for byte in magic) + "};",
        f"constexpr uint32_t kHeaderSize = {graph['header_size']}U;",
    ]
    for field in _field_map(graph["header_fields"]).values():
        lines.append(f"constexpr uint32_t kGraph{camel(field['name'])}Offset = {field['offset']}U;")
    lines.extend([
        f"constexpr uint32_t kVersionMin = {versions[0]['version']}U;",
        f"constexpr uint32_t kVersionMax = {versions[-1]['version']}U;",
    ])
    for item in versions:
        v = item["version"]
        lines.append(f"constexpr uint32_t kNodeSizeV{v} = {item['node_size']}U;")
        lines.append(f"constexpr uint32_t kRefMaxV{v} = {item['ref_max']}U;")
        lines.append(f"constexpr uint32_t kSlotHeaderV{v} = {item['slot_header']}U;")
    lines.append(f"constexpr uint32_t kRefMax = kRefMaxV{first['version']};")
    if 5 not in by_version:
        lines.append("constexpr uint32_t kRefMaxV5 = kRefMax;")
    lines.append("")
    node_field_offsets = {}
    node_field_disagreed = set()
    for layout in node_layouts.values():
        for name, field in _field_map(layout["fields"]).items():
            offset = field["offset"]
            if name in node_field_offsets and node_field_offsets[name] != offset:
                node_field_disagreed.add(name)
            node_field_offsets[name] = offset
    for name in sorted(set(node_field_offsets) - node_field_disagreed):
        lines.append(f"constexpr uint32_t kNode{camel(name)}Offset = {node_field_offsets[name]}U;")
    slot_field_shapes = {}
    for layout_name, layout in sorted(slot_layouts.items()):
        for name, field in _field_map(layout["fields"]).items():
            shape = (field["offset"], field["width"], field["type"], field.get("count", 1))
            if name in slot_field_shapes and slot_field_shapes[name] != shape:
                raise ValueError(f"slot layout field {name} disagrees across layouts")
            slot_field_shapes[name] = shape
    for name, shape in sorted(slot_field_shapes.items()):
        lines.append(f"constexpr uint32_t kSlot{camel(name)}Offset = {shape[0]}U;")
    lines.append("")
    lines.extend([
        "struct VersionShape {",
        "    uint32_t version;",
        "    uint32_t node_size;",
        "    uint32_t ref_max;",
        "    uint32_t slot_header;",
        "    uint32_t node_refs_offset;",
        "    uint32_t node_params_offset;",
        "    uint32_t node_dilation_offset;",
        "    uint32_t node_dilation_w_offset;",
        "    uint32_t slot_quant_offset;",
        "    bool variadic;",
        "};",
        "",
        "constexpr VersionShape kVersionShapes[] = {",
    ])
    for item in versions:
        node_layout = node_layouts[item["node_layout"]]
        slot_layout = slot_layouts[item["slot_layout"]]
        node_map = _field_map(node_layout["fields"])
        slot_map = _field_map(slot_layout["fields"])
        refs = node_map.get("refs")
        params = node_map.get("params")
        dilation = node_map.get("dilation_h")
        dilation_w = node_map.get("dilation_w")
        quant_offset = slot_map.get("quant_kind", {}).get("offset", 0)
        lines.append(
            "    {%dU, %dU, %dU, %dU, %dU, %dU, %dU, %dU, %dU, %s}," % (
                item["version"], item["node_size"], item["ref_max"], item["slot_header"],
                refs["offset"] if refs else 0, params["offset"], dilation["offset"] if dilation else 0,
                dilation_w["offset"] if dilation_w else 0, quant_offset,
                "true" if "in_count" in node_map else "false"))
    lines.extend([
        "};",
        "",
        "constexpr uint32_t kVersionShapeCount = sizeof(kVersionShapes) / sizeof(kVersionShapes[0]);",
        "",
    ])
    return "\n".join(lines)


def render_format_c(data: dict, fmt_digest: str, vocab_data: dict, vocab_digest: str) -> str:
    container = data["container"]
    graph = data["graph"]
    meta = data["meta"]
    tensors = data["tensors"]
    plan = data["plan"]
    shape_table = meta["shape_table"]
    versions = sorted(graph["versions"], key=lambda item: item["version"])
    cmagic = bytes.fromhex(container["magic_hex"])
    gmagic = bytes.fromhex(graph["magic_hex"])
    mmagic = bytes.fromhex(meta["magic_hex"])
    tmagic = bytes.fromhex(tensors["magic_hex"])
    pmagic = bytes.fromhex(plan["magic_hex"])
    stmagic = bytes.fromhex(shape_table["magic_hex"])

    def defines(prefix: str, fields, table: dict):
        for name, field in _field_map(fields).items():
            table[f"{prefix}{name.upper()}_OFFSET"] = field["offset"]
            table[f"{prefix}{name.upper()}_WIDTH"] = field["width"]

    values = {
        "INFR_FMT_CONTAINER_VERSION": container["version"],
        "INFR_FMT_CONTAINER_HEADER_SIZE": container["header"]["size"],
        "INFR_FMT_CONTAINER_ENTRY_STRIDE": container["entry"]["stride"],
        "INFR_FMT_CONTAINER_ALIGN": container["align"],
        "INFR_FMT_CONTAINER_MAX_SECTIONS": container["max_sections"],
        "INFR_FMT_SECTION_FLAG_REQUIRED": container["section_flag_required"],
        "INFR_FMT_GRAPH_HEADER_SIZE": graph["header_size"],
        "INFR_FMT_GRAPH_VERSION_MIN": versions[0]["version"],
        "INFR_FMT_GRAPH_VERSION_MAX": versions[-1]["version"],
        "INFR_FMT_META_SCHEMA_VERSION": meta["schema_version"],
        "INFR_FMT_META_HEADER_SIZE": meta["header"]["size"],
        "INFR_FMT_META_RECORD_HEADER_SIZE": meta["record"]["header_size"],
        "INFR_FMT_META_FLAG_REQUIRED": meta["record_flag_required"],
        "INFR_FMT_EXT_DESC_SIZE": meta["extension_descriptor"]["size"],
        "INFR_FMT_TENSORS_SCHEMA_VERSION": tensors["schema_version"],
        "INFR_FMT_TENSORS_MAX_RECORDS": tensors["max_records"],
        "INFR_FMT_TENSORS_HEADER_SIZE": tensors["header"]["size"],
        "INFR_FMT_TENSORS_RECORD_STRIDE": tensors["record"]["stride"],
        "INFR_FMT_TENSORS_FLAG_EXTERNAL": tensors["record_flag_external"],
        "INFR_FMT_PLAN_SCHEMA_VERSION": plan["schema_version"],
        "INFR_FMT_PLAN_HEADER_SIZE": plan["header"]["size"],
        "INFR_FMT_SHAPE_TABLE_SCHEMA_VERSION": shape_table["schema_version"],
        "INFR_FMT_SHAPE_TABLE_MAX_ENTRIES": shape_table["max_entries"],
        "INFR_FMT_SHAPE_TABLE_HEADER_SIZE": shape_table["header"]["size"],
        "INFR_FMT_SHAPE_TABLE_ENTRY_COUNT_WIDTH": shape_table["entry"]["count_width"],
        "INFR_FMT_SHAPE_TABLE_OVERRIDE_STRIDE": shape_table["override"]["stride"],
    }
    defines("INFR_FMT_CONTAINER_HEADER_", container["header"]["fields"], values)
    defines("INFR_FMT_CONTAINER_ENTRY_", container["entry"]["fields"], values)
    defines("INFR_FMT_GRAPH_HEADER_", graph["header_fields"], values)
    defines("INFR_FMT_META_HEADER_", meta["header"]["fields"], values)
    defines("INFR_FMT_META_RECORD_", meta["record"]["fields"], values)
    defines("INFR_FMT_EXT_DESC_", meta["extension_descriptor"]["fields"], values)
    defines("INFR_FMT_TENSORS_HEADER_", tensors["header"]["fields"], values)
    defines("INFR_FMT_TENSORS_RECORD_", tensors["record"]["fields"], values)
    defines("INFR_FMT_PLAN_HEADER_", plan["header"]["fields"], values)
    defines("INFR_FMT_SHAPE_TABLE_HEADER_", shape_table["header"]["fields"], values)
    defines("INFR_FMT_SHAPE_TABLE_OVERRIDE_", shape_table["override"]["fields"], values)
    for item in container["section_types"]:
        values[f"INFR_FMT_SECTION_{item['name'].upper()}"] = item["code"]
    for item in meta["kinds"]:
        values[f"INFR_FMT_META_KIND_{item['name'].upper()}"] = item["code"]
    ops = sorted(vocab_data["ops"], key=lambda item: item["code"])
    dtypes = sorted(vocab_data["dtypes"], key=lambda item: item["wire_code"])
    features = [("graph", versions[-1]["version"])] + [
        (item["name"], item["version"]) for item in meta.get("features", [])
    ]
    backends = [(item["name"], item["version"]) for item in meta.get("backends", [])]

    lines = [
        "/* Generated from src/spec/format.yml + src/spec/vocab.yml by",
        " * .github/project/vocab_gen.py. Do not edit by hand; run --write. */",
        "/* manifest-sha256(format): " + fmt_digest + " */",
        "/* manifest-sha256(vocab): " + vocab_digest + " */",
        "#ifndef INFR_FORMAT_C_GENERATED_H",
        "#define INFR_FORMAT_C_GENERATED_H",
        "",
        "#include <stdint.h>",
        "",
        "static const unsigned char kInfrFmtContainerMagic[4] = {" +
        ", ".join("0x%02XU" % byte for byte in cmagic) + "};",
        "static const unsigned char kInfrFmtGraphMagic[8] = {" +
        ", ".join("0x%02XU" % byte for byte in gmagic) + "};",
        "static const unsigned char kInfrFmtMetaMagic[8] = {" +
        ", ".join("0x%02XU" % byte for byte in mmagic) + "};",
        "static const unsigned char kInfrFmtTensorsMagic[8] = {" +
        ", ".join("0x%02XU" % byte for byte in tmagic) + "};",
        "static const unsigned char kInfrFmtPlanMagic[8] = {" +
        ", ".join("0x%02XU" % byte for byte in pmagic) + "};",
        "static const unsigned char kInfrFmtShapeTableMagic[8] = {" +
        ", ".join("0x%02XU" % byte for byte in stmagic) + "};",
        "",
    ]
    for name in sorted(values):
        lines.append(f"#define {name} {values[name]}U")
    lines.append("")
    lines.append("static const char *const kInfrFmtOpNames[] = {")
    for item in ops:
        lines.append(f'    "{item["name"]}",')
    lines.append("};")
    lines.append("static const uint32_t kInfrFmtOpCount = sizeof(kInfrFmtOpNames) / sizeof(kInfrFmtOpNames[0]);")
    lines.append("")
    lines.append("static const char *const kInfrFmtDtypeNames[] = {")
    lines.append("    " + " ".join(f'"{item["name"]}",' for item in dtypes))
    lines.append("};")
    lines.append("static const uint32_t kInfrFmtDtypeCount = sizeof(kInfrFmtDtypeNames) / sizeof(kInfrFmtDtypeNames[0]);")
    lines.append("")
    lines.append("typedef struct infr_fmt_feature_row {")
    lines.append("    const char *name;")
    lines.append("    uint16_t version;")
    lines.append("} infr_fmt_feature_row;")
    lines.append("")
    lines.append("static const infr_fmt_feature_row kInfrFmtFeatures[] = {")
    for name, version in features:
        lines.append(f'    {{"{name}", {version}U}},')
    lines.append("};")
    lines.append("static const uint32_t kInfrFmtFeatureCount = sizeof(kInfrFmtFeatures) / sizeof(kInfrFmtFeatures[0]);")
    lines.append("")
    lines.append("static const infr_fmt_feature_row kInfrFmtBackends[] = {")
    for name, version in backends:
        lines.append(f'    {{"{name}", {version}U}},')
    lines.append("};")
    lines.append("static const uint32_t kInfrFmtBackendCount = sizeof(kInfrFmtBackends) / sizeof(kInfrFmtBackends[0]);")
    lines.append("")
    lines.append("#endif /* INFR_FORMAT_C_GENERATED_H */")
    lines.append("")
    return "\n".join(lines)


def _field_struct_code(field: dict) -> str:
    if field["type"] == "bytes":
        return f"{field['width']}s"
    code = {"u8": "B", "u16": "H", "u32": "I", "u64": "Q", "i32": "i", "f32": "f"}[field["type"]]
    count = field.get("count", 1)
    return f"{count}{code}" if count != 1 else code


def _pack_format(fields, size: int) -> str:
    parts = []
    cursor = 0
    for field in sorted(fields, key=lambda item: item["offset"]):
        if field["offset"] > cursor:
            parts.append(f"{field['offset'] - cursor}x")
        parts.append(_field_struct_code(field))
        cursor = field["offset"] + field["width"]
    if cursor < size:
        parts.append(f"{size - cursor}x")
    return "<" + "".join(parts)


def render_format_python(data: dict, digest: str) -> str:
    graph = data["graph"]
    container = data["container"]
    meta = data["meta"]
    tensors = data["tensors"]
    plan = data["plan"]
    shape_table = meta["shape_table"]
    magic = bytes.fromhex(graph["magic_hex"])
    versions = sorted(graph["versions"], key=lambda item: item["version"])
    first = versions[0]
    default = graph["default_version"]
    lines = [
        "# Generated from src/spec/format.yml by .github/project/vocab_gen.py.",
        f"# manifest-sha256: {digest}",
        "# Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.",
        "",
        "MAGIC = bytes([" + ", ".join("0x%02X" % byte for byte in magic) + "])",
        f"HEADER_SIZE = {graph['header_size']}",
    ]
    for field in _field_map(graph["header_fields"]).values():
        lines.append(f"GRAPH_{field['name'].upper()}_OFFSET = {field['offset']}")
    for item in versions:
        v = item["version"]
        lines.append(f"VERSION_V{v} = {v}")
    lines.extend([
        f"VERSION = VERSION_V{default}",
        f"NODE_SIZE = {first['node_size']}",
        f"SLOT_HEADER_SIZE = {first['slot_header']}",
        f"REF_MAX = {first['ref_max']}",
        "",
    ])
    for item in versions:
        v = item["version"]
        lines.append(f"NODE_SIZE_V{v} = {item['node_size']}")
        lines.append(f"SLOT_HEADER_SIZE_V{v} = {item['slot_header']}")
        lines.append(f"REF_MAX_V{v} = {item['ref_max']}")
    lines.append("")
    lines.append("SUPPORTED_VERSIONS = (" + ", ".join(f"VERSION_V{item['version']}" for item in versions) + ")")
    lines.append("NODE_SIZE_BY_VERSION = {")
    for item in versions:
        lines.append(f"    {item['version']}: {item['node_size']},")
    lines.append("}")
    lines.append("VERSION_SHAPES = {")
    for item in versions:
        node_map = _field_map(graph["node_layouts"][item["node_layout"]]["fields"])
        refs = node_map.get("refs")
        params = node_map.get("params")
        dilation_h = node_map.get("dilation_h")
        dilation_w = node_map.get("dilation_w")
        lines.append(
            "    %d: {\"node_size\": %d, \"ref_max\": %d, \"slot_header\": %d, "
            "\"node_layout\": %r, \"slot_layout\": %r, \"variadic\": %s, "
            "\"node_refs_offset\": %d, \"node_params_offset\": %d, "
            "\"node_dilation_offset\": %d, \"node_dilation_w_offset\": %d}," % (
                item["version"], item["node_size"], item["ref_max"], item["slot_header"],
                item["node_layout"], item["slot_layout"], "in_count" in node_map,
                refs["offset"] if refs else 0, params["offset"],
                dilation_h["offset"] if dilation_h else 0,
                dilation_w["offset"] if dilation_w else 0))
    lines.append("}")
    lines.append("NODE_LAYOUTS = {")
    for layout_name, layout in graph["node_layouts"].items():
        node_fields = _field_map(layout["fields"])
        entries = []
        for field_name in ("op", "act", "in_count", "out_count", "refs", "params",
                           "dilation_h", "dilation_w", "in", "out", "w", "b"):
            if field_name in node_fields:
                item = node_fields[field_name]
                entries.append(f"{field_name!r}: ({item['offset']}, {item['width']})")
        lines.append(f"    {layout_name!r}: {{{', '.join(entries)}}},")
    lines.append("}")
    lines.append("NODE_LAYOUT_PACKS = {")
    for layout_name, layout in graph["node_layouts"].items():
        size = max(field["offset"] + field["width"] for field in layout["fields"])
        lines.append(f"    {layout_name!r}: {_pack_format(layout['fields'], size)!r},")
    lines.append("}")
    lines.append("")
    slot_shapes = {}
    for layout in graph["slot_layouts"].values():
        for name, field in _field_map(layout["fields"]).items():
            slot_shapes[name] = (field["offset"], field["width"])
    for name, shape in sorted(slot_shapes.items()):
        lines.append(f"SLOT_{name.upper()}_OFFSET = {shape[0]}")
        lines.append(f"SLOT_{name.upper()}_WIDTH = {shape[1]}")
    lines.append("SLOT_LAYOUT_PACKS = {")
    for layout_name, layout in graph["slot_layouts"].items():
        size = max(field["offset"] + field["width"] for field in layout["fields"])
        lines.append(f"    {layout_name!r}: {_pack_format(layout['fields'], size)!r},")
    lines.append("}")
    lines.append("")
    lines.append("CONTAINER_MAGIC = bytes([" + ", ".join("0x%02X" % byte for byte in bytes.fromhex(container["magic_hex"])) + "])")
    lines.append(f"CONTAINER_VERSION = {container['version']}")
    lines.append(f"CONTAINER_HEADER_FIXED = {container['header']['size']}")
    lines.append(f"CONTAINER_SECTION_STRIDE = {container['entry']['stride']}")
    lines.append(f"CONTAINER_ALIGN = {container['align']}")
    lines.append(f"CONTAINER_MAX_SECTIONS = {container['max_sections']}")
    lines.append(f"SECTION_FLAG_REQUIRED = {container['section_flag_required']}")
    lines.append("GRAPH_HEADER_PACK = " + repr(_pack_format(graph["header_fields"], graph["header_size"])))
    lines.append("CONTAINER_HEADER_PACK = " + repr(_pack_format(container["header"]["fields"], container["header"]["size"])))
    lines.append("CONTAINER_ENTRY_PACK = " + repr(_pack_format(container["entry"]["fields"], container["entry"]["stride"])))
    lines.append("META_HEADER_PACK = " + repr(_pack_format(meta["header"]["fields"], meta["header"]["size"])))
    lines.append("META_RECORD_PACK = " + repr(_pack_format(meta["record"]["fields"], meta["record"]["header_size"])))
    lines.append("TENSORS_HEADER_PACK = " + repr(_pack_format(tensors["header"]["fields"], tensors["header"]["size"])))
    lines.append("TENSORS_RECORD_PACK = " + repr(_pack_format(tensors["record"]["fields"], tensors["record"]["stride"])))
    lines.append("PLAN_MAGIC = bytes([" + ", ".join("0x%02X" % byte for byte in bytes.fromhex(plan["magic_hex"])) + "])")
    lines.append(f"PLAN_SCHEMA_VERSION = {plan['schema_version']}")
    lines.append(f"PLAN_HEADER_SIZE = {plan['header']['size']}")
    lines.append("PLAN_HEADER_PACK = " + repr(_pack_format(plan["header"]["fields"], plan["header"]["size"])))
    lines.append("SHAPE_TABLE_MAGIC = bytes([" + ", ".join(
        "0x%02X" % byte for byte in bytes.fromhex(shape_table["magic_hex"])) + "])")
    lines.append(f"SHAPE_TABLE_SCHEMA_VERSION = {shape_table['schema_version']}")
    lines.append(f"SHAPE_TABLE_MAX_ENTRIES = {shape_table['max_entries']}")
    lines.append(f"SHAPE_TABLE_HEADER_SIZE = {shape_table['header']['size']}")
    lines.append(f"SHAPE_TABLE_ENTRY_COUNT_WIDTH = {shape_table['entry']['count_width']}")
    lines.append(f"SHAPE_TABLE_OVERRIDE_STRIDE = {shape_table['override']['stride']}")
    lines.append("SHAPE_TABLE_HEADER_PACK = " + repr(
        _pack_format(shape_table["header"]["fields"], shape_table["header"]["size"])))
    lines.append("SHAPE_TABLE_OVERRIDE_PACK = " + repr(
        _pack_format(shape_table["override"]["fields"], shape_table["override"]["stride"])))
    for field in _field_map(shape_table["header"]["fields"]).values():
        lines.append(f"SHAPE_TABLE_HEADER_{field['name'].upper()}_OFFSET = {field['offset']}")
        lines.append(f"SHAPE_TABLE_HEADER_{field['name'].upper()}_WIDTH = {field['width']}")
    for field in _field_map(shape_table["override"]["fields"]).values():
        lines.append(f"SHAPE_TABLE_OVERRIDE_{field['name'].upper()}_OFFSET = {field['offset']}")
        lines.append(f"SHAPE_TABLE_OVERRIDE_{field['name'].upper()}_WIDTH = {field['width']}")
    for field in _field_map(plan["header"]["fields"]).values():
        lines.append(f"PLAN_HEADER_{field['name'].upper()}_OFFSET = {field['offset']}")
        lines.append(f"PLAN_HEADER_{field['name'].upper()}_WIDTH = {field['width']}")
    for field in _field_map(container["header"]["fields"]).values():
        lines.append(f"CONTAINER_{field['name'].upper()}_OFFSET = {field['offset']}")
    for field in _field_map(container["entry"]["fields"]).values():
        lines.append(f"CONTAINER_ENTRY_{field['name'].upper()}_OFFSET = {field['offset']}")
    for item in container["section_types"]:
        lines.append(f"SECTION_{item['name'].upper()} = {item['code']}")
    lines.append("")
    lines.append("META_MAGIC = bytes([" + ", ".join("0x%02X" % byte for byte in bytes.fromhex(meta["magic_hex"])) + "])")
    lines.append(f"META_SCHEMA_VERSION = {meta['schema_version']}")
    lines.append("TENSORS_MAGIC = bytes([" + ", ".join("0x%02X" % byte for byte in bytes.fromhex(tensors["magic_hex"])) + "])")
    lines.append(f"TENSORS_SCHEMA_VERSION = {tensors['schema_version']}")
    lines.append(f"TENSORS_MAX_RECORDS = {tensors['max_records']}")
    lines.append(f"TENSORS_HEADER_SIZE = {tensors['header']['size']}")
    lines.append(f"TENSORS_RECORD_STRIDE = {tensors['record']['stride']}")
    lines.append(f"TENSORS_FLAG_EXTERNAL = {tensors['record_flag_external']}")
    for field in _field_map(tensors["header"]["fields"]).values():
        lines.append(f"TENSORS_HEADER_{field['name'].upper()}_OFFSET = {field['offset']}")
        lines.append(f"TENSORS_HEADER_{field['name'].upper()}_WIDTH = {field['width']}")
    for field in _field_map(tensors["record"]["fields"]).values():
        lines.append(f"TENSORS_RECORD_{field['name'].upper()}_OFFSET = {field['offset']}")
        lines.append(f"TENSORS_RECORD_{field['name'].upper()}_WIDTH = {field['width']}")
    lines.append("")
    lines.append(f"META_HEADER_SIZE = {meta['header']['size']}")
    lines.append(f"META_RECORD_HEADER_SIZE = {meta['record']['header_size']}")
    lines.append(f"META_FLAG_REQUIRED = {meta['record_flag_required']}")
    lines.append(f"EXT_DESC_SIZE = {meta['extension_descriptor']['size']}")
    for field in _field_map(meta["extension_descriptor"]["fields"]).values():
        lines.append(f"EXT_DESC_{field['name'].upper()}_OFFSET = {field['offset']}")
        lines.append(f"EXT_DESC_{field['name'].upper()}_WIDTH = {field['width']}")
    lines.append(f"META_PRODUCER_NAME = {meta['producer']['name']!r}")
    lines.append(f"META_PRODUCER_VERSION = {meta['producer']['version']}")
    for field in _field_map(meta["header"]["fields"]).values():
        lines.append(f"META_{field['name'].upper()}_OFFSET = {field['offset']}")
    for field in _field_map(meta["record"]["fields"]).values():
        lines.append(f"META_RECORD_{field['name'].upper()}_OFFSET = {field['offset']}")
    for item in meta["kinds"]:
        lines.append(f"META_KIND_{item['name'].upper()} = {item['code']}")
    features = {"graph": versions[-1]["version"]}
    for item in meta.get("features", []):
        features[item["name"]] = item["version"]
    lines.append("META_FEATURES = {")
    for name, version in sorted(features.items()):
        lines.append(f'    "{name}": {version},')
    lines.append("}")
    lines.append("META_BACKENDS = {")
    for item in meta.get("backends", []):
        lines.append(f'    "{item["name"]}": {item["version"]},')
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def c_string(text: str) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def attr_default_text(attr: dict) -> str:
    value = attr.get("default")
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def attr_values_text(attr: dict, activations: list) -> str:
    if attr.get("type") == "activation":
        return ",".join(item["name"] for item in sorted(activations, key=lambda entry: entry["code"]))
    values = attr.get("values") or []
    return ",".join(values)


def render_op_facts(data: dict, digest: str, matrix: dict) -> str:
    """C11 facts for the public `infr_op_descriptor` / `infr_attr_descriptor` queries."""
    ops = sorted(data["ops"], key=lambda item: item["code"])
    acts = data["activations"]
    rows = matrix_rows(matrix)
    descriptors = data.get("op_descriptors") or {}
    type_macros = {
        "u32": "INFR_ATTR_U32", "i32": "INFR_ATTR_I32", "f32": "INFR_ATTR_F32",
        "bool": "INFR_ATTR_BOOL", "u32x2": "INFR_ATTR_U32X2", "u32x4": "INFR_ATTR_U32X4",
        "u32x8": "INFR_ATTR_U32X8", "i64x4": "INFR_ATTR_I64X4",
        "activation": "INFR_ATTR_ACTIVATION", "enum": "INFR_ATTR_ENUM",
    }
    lines = [
        "/* Generated from src/spec/vocab.yml by .github/project/vocab_gen.py." ,
        f" * manifest-sha256: {digest}",
        " * Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest. */",
        "",
        "static const infr_op_descriptor kOpFacts[] = {",
    ]
    for item in ops:
        descriptor = descriptors.get(item["name"], {})
        row = rows.get(descriptor.get("matrix")) if descriptor.get("matrix") else None
        summary = matrix_summary(row)
        flags = ["INFR_OP_DESCRIPTOR_FLAG_ACCEPTS_ACTIVATION"] if descriptor.get("accepts_activation") else []
        lines.append(
            "    {sizeof(infr_op_descriptor), %dU, %dU, %dU, %dU, %dU, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s}," % (
                data.get("op_schema_version", 0), item["code"], descriptor.get("arity_min", 0),
                descriptor.get("arity", 0), descriptor.get("outputs", 0),
                " | ".join(flags) if flags else "0U",
                c_string(item["name"]), c_string(descriptor.get("handler", "")),
                c_string(descriptor.get("lowering", "")),
                c_string(",".join(descriptor.get("roles") or [])),
                c_string(",".join(descriptor.get("attrs") or [])),
                c_string(descriptor.get("layout", "any")),
                c_string(descriptor.get("backend", item["name"])),
                c_string(descriptor.get("matrix") or ""),
                c_string(",".join(summary["dtype_quant"])), c_string(",".join(summary["onnx"])),
                c_string(",".join(summary["tflite"])), c_string(summary["grad"]),
                c_string(",".join(summary["tests"]))))
    lines.extend([
        "};",
        "static const uint32_t kOpFactCount = sizeof(kOpFacts) / sizeof(kOpFacts[0]);",
        "",
        "static const infr_attr_descriptor kAttrFacts[] = {",
    ])
    attr_schema = data.get("attr_schema") or {}
    for attr_name in sorted(attr_schema):
        attr = attr_schema[attr_name]
        flags = "INFR_ATTR_FLAG_REQUIRED" if attr.get("default") is None else "0U"
        lines.append(
            "    {sizeof(infr_attr_descriptor), %dU, %s, %s, %s, %s, %s}," % (
                data.get("attr_schema_version", 0), c_string(attr_name), type_macros[attr["type"]], flags,
                c_string(attr_default_text(attr)), c_string(attr_values_text(attr, acts))))
    lines.extend([
        "};",
        "static const uint32_t kAttrFactCount = sizeof(kAttrFacts) / sizeof(kAttrFacts[0]);",
        "",
    ])
    return "\n".join(lines)


def render_kat_codes(data: dict, digest: str) -> str:
    """C macros for the KAT target reader, generated from `vocab.yml`."""
    ops = sorted(data["ops"], key=lambda item: item["code"])
    dtypes = list(data["dtypes"])
    lines = [
        "/* Generated from src/spec/vocab.yml by .github/project/vocab_gen.py.",
        f" * manifest-sha256: {digest}",
        " * Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest. */",
        "#ifndef KAT_BLOB_VOCAB_GENERATED_H",
        "#define KAT_BLOB_VOCAB_GENERATED_H",
        "",
    ]
    for item in ops:
        lines.append(f"#define KAT_BLOB_OP_{item['name'].upper()} {item['code']}U")
    lines.append("")
    for item in sorted(dtypes, key=lambda entry: entry["wire_code"]):
        lines.append(f"#define KAT_BLOB_DTYPE_{item['name'].upper()} {item['wire_code']}U")
    lines.extend(["", "#endif /* KAT_BLOB_VOCAB_GENERATED_H */", ""])
    return "\n".join(lines)


def render_test_codes(data: dict, digest: str) -> str:
    """C++ constants for the host test reader, generated from `vocab.yml`."""
    ops = sorted(data["ops"], key=lambda item: item["code"])
    dtypes = [item for item in data["dtypes"] if item["name"] in ("f32", "i8", "i32")]
    lines = [
        "// Generated from src/spec/vocab.yml by .github/project/vocab_gen.py.",
        f"// manifest-sha256: {digest}",
        "// Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.",
        "#ifndef INFR_TEST_VOCAB_GENERATED_HPP",
        "#define INFR_TEST_VOCAB_GENERATED_HPP",
        "",
        "#include <cstdint>",
        "",
        "namespace infrb {",
        "",
    ]
    for item in ops:
        lines.append(f"constexpr std::uint8_t kOp{camel(item['name'])} = {item['code']};")
    lines.append("")
    for item in sorted(dtypes, key=lambda entry: entry["wire_code"]):
        lines.append(f"constexpr std::uint32_t kDtype{item['name'].upper()} = {item['wire_code']};")
    lines.extend(["", "} // namespace infrb", "", "#endif // INFR_TEST_VOCAB_GENERATED_HPP", ""])
    return "\n".join(lines)


def render_handler_modes(data: dict, digest: str) -> str:
    """The runtime capability table generated from `handler_modes` in `vocab.yml`."""
    lines = [
        "// Generated from src/spec/vocab.yml by .github/project/vocab_gen.py.",
        f"// manifest-sha256: {digest}",
        "// Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.",
        "",
        "inline constexpr op_mode_row kOpModes[] = {",
    ]
    for row in data.get("handler_modes") or []:
        bits = " | ".join(HANDLER_MODE_TOKENS[token] for token in row["modes"])
        lines.append(f'    {{"{row["name"]}", {bits}}},')
    lines.extend(["};", ""])
    return "\n".join(lines)


def render_all(root: pathlib.Path) -> tuple:
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        raise SystemExit(f"vocab_gen: manifest not found: {MANIFEST}")
    data = load_yaml(manifest_path)
    matrix_path = root / MATRIX_MANIFEST
    if not matrix_path.is_file():
        raise SystemExit(f"vocab_gen: manifest not found: {MATRIX_MANIFEST}")
    matrix_data = load_yaml(matrix_path)
    problems = validate(data) + validate_matrix_links(data, matrix_data)
    if problems:
        raise ValueError("\n".join(problems))
    digest = canonical_digest(data)
    format_path = root / FORMAT_MANIFEST
    if not format_path.is_file():
        raise SystemExit(f"vocab_gen: manifest not found: {FORMAT_MANIFEST}")
    format_data = load_yaml(format_path)
    format_problems = validate_format(format_data)
    if format_problems:
        raise ValueError("\n".join(format_problems))
    format_digest = canonical_digest(format_data)
    return (
        render_cpp(data, digest, matrix_data),
        render_python(data, digest, matrix_data),
        render_format_cpp(format_data, format_digest),
        render_format_c(format_data, format_digest, data, digest),
        render_format_python(format_data, format_digest),
        render_dtype_facts(data, digest),
        render_op_facts(data, digest, matrix_data),
        render_kat_codes(data, digest),
        render_test_codes(data, digest),
        render_handler_modes(data, digest),
        data,
    )


def check(root: pathlib.Path = ROOT) -> list:
    try:
        cpp, py, fmt_cpp, fmt_c, fmt_py, dtype_facts, op_facts, kat_codes, test_codes, handler_modes, data = render_all(root)
    except ValueError as error:
        return [f"M {line}" for line in str(error).splitlines()]
    problems = []
    for rel, expected in ((CPP_OUT, cpp), (PY_OUT, py), (FORMAT_CPP_OUT, fmt_cpp),
                          (FORMAT_C_OUT, fmt_c), (FORMAT_PY_OUT, fmt_py),
                          (DTYPE_FACTS_OUT, dtype_facts), (OP_FACTS_OUT, op_facts),
                          (KAT_CODES_OUT, kat_codes), (TEST_CODES_OUT, test_codes),
                          (HANDLER_MODES_OUT, handler_modes)):
        path = root / rel
        if not path.is_file():
            problems.append(f"G1 missing generated file {rel}; run vocab_gen.py --write")
        elif path.read_text(encoding="utf-8") != expected:
            problems.append(f"G1 {rel} differs from the manifest; run vocab_gen.py --write")
    return problems


def write(root: pathlib.Path = ROOT) -> list:
    cpp, py, fmt_cpp, fmt_c, fmt_py, dtype_facts, op_facts, kat_codes, test_codes, handler_modes, data = render_all(root)
    changed = []
    for rel, text in ((CPP_OUT, cpp), (PY_OUT, py), (FORMAT_CPP_OUT, fmt_cpp),
                      (FORMAT_C_OUT, fmt_c), (FORMAT_PY_OUT, fmt_py),
                      (DTYPE_FACTS_OUT, dtype_facts), (OP_FACTS_OUT, op_facts),
                      (KAT_CODES_OUT, kat_codes), (TEST_CODES_OUT, test_codes),
                      (HANDLER_MODES_OUT, handler_modes)):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            changed.append(str(rel))
    return changed


def selftest() -> int:
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        root = pathlib.Path(scratch)
        (root / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
        (root / MANIFEST).write_text((ROOT / MANIFEST).read_text(encoding="utf-8"), encoding="utf-8")
        (root / FORMAT_MANIFEST).write_text((ROOT / FORMAT_MANIFEST).read_text(encoding="utf-8"), encoding="utf-8")
        (root / MATRIX_MANIFEST).parent.mkdir(parents=True, exist_ok=True)
        (root / MATRIX_MANIFEST).write_text((ROOT / MATRIX_MANIFEST).read_text(encoding="utf-8"), encoding="utf-8")
        write(root)
        if check(root):
            failures.append("a freshly generated tree was refused")
        else:
            print("[vocab-gen:selftest] ok clean generated tree is green")

        py_path = root / PY_OUT
        good_py = py_path.read_text(encoding="utf-8")
        py_path.write_text(good_py.replace('"conv2d": 1,', '"conv2d": 99,', 1), encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated table was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited generated table is red")
        py_path.write_text(good_py, encoding="utf-8")

        fmt_cpp = root / FORMAT_CPP_OUT
        good_fmt = fmt_cpp.read_text(encoding="utf-8")
        fmt_cpp.write_text(good_fmt.replace("kHeaderSize = 24U", "kHeaderSize = 99U", 1), encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated format file was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited format table is red")
        fmt_cpp.write_text(good_fmt, encoding="utf-8")

        fmt_c = root / FORMAT_C_OUT
        good_fmt_c = fmt_c.read_text(encoding="utf-8")
        fmt_c.write_text(good_fmt_c.replace("#define INFR_FMT_GRAPH_HEADER_SIZE 24U",
                                            "#define INFR_FMT_GRAPH_HEADER_SIZE 99U", 1), encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated C format header was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited generated C header is red")
        fmt_c.write_text(good_fmt_c, encoding="utf-8")

        dtype_facts = root / DTYPE_FACTS_OUT
        good_dtype_facts = dtype_facts.read_text(encoding="utf-8")
        dtype_facts.write_text(
            good_dtype_facts.replace("{INFR_DTYPE_F32, 4U, 1U", "{INFR_DTYPE_F32, 8U, 1U", 1),
            encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated dtype facts table was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited dtype facts table is red")
        dtype_facts.write_text(good_dtype_facts, encoding="utf-8")

        op_facts = root / OP_FACTS_OUT
        good_op_facts = op_facts.read_text(encoding="utf-8")
        op_facts.write_text(
            good_op_facts.replace('"conv2d", "conv2d", "direct"', '"conv2d", "conv2d", "magic"', 1),
            encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated op facts table was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited op facts table is red")
        op_facts.write_text(good_op_facts, encoding="utf-8")

        kat_codes = root / KAT_CODES_OUT
        good_kat_codes = kat_codes.read_text(encoding="utf-8")
        kat_codes.write_text(good_kat_codes.replace("#define KAT_BLOB_OP_FC 4U", "#define KAT_BLOB_OP_FC 41U", 1),
                             encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated KAT codes header was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited KAT codes header is red")
        kat_codes.write_text(good_kat_codes, encoding="utf-8")

        test_codes = root / TEST_CODES_OUT
        good_test_codes = test_codes.read_text(encoding="utf-8")
        test_codes.write_text(good_test_codes.replace("kOpMul = 5", "kOpMul = 41", 1), encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated test codes header was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited test codes header is red")
        test_codes.write_text(good_test_codes, encoding="utf-8")

        handler_modes = root / HANDLER_MODES_OUT
        good_handler_modes = handler_modes.read_text(encoding="utf-8")
        handler_modes.write_text(
            good_handler_modes.replace('    {"relu", INFR_OP_MODE_EVAL', '    {"nope", INFR_OP_MODE_EVAL', 1),
            encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated handler mode table was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited handler mode table is red")
        handler_modes.write_text(good_handler_modes, encoding="utf-8")

        format_py = root / FORMAT_PY_OUT
        good_format_py = format_py.read_text(encoding="utf-8")
        format_py.write_text(good_format_py.replace("GRAPH_HEADER_PACK = '<8sIIII'", "GRAPH_HEADER_PACK = '<8sIIIQ'", 1),
                             encoding="utf-8")
        if not any("differs from the manifest" in p for p in check(root)):
            failures.append("a hand-edited generated format Python file was accepted")
        else:
            print("[vocab-gen:selftest] ok a hand-edited format Python pack table is red")
        format_py.write_text(good_format_py, encoding="utf-8")

        format_path = root / FORMAT_MANIFEST
        good_format = format_path.read_text(encoding="utf-8")
        format_path.write_text(good_format.replace(
            "        - {name: byte_len, offset: 40, width: 4, type: u32}",
            "        - {name: byte_len, offset: 57, width: 4, type: u32}", 1), encoding="utf-8")
        if not any("escapes" in p for p in check(root)):
            failures.append("a format field escaping its record was accepted")
        else:
            print("[vocab-gen:selftest] ok a field escaping its record is red")
        format_path.write_text(good_format.replace(
            "        - {name: params, offset: 20, width: 16, type: u32, count: 4}",
            "        - {name: params, offset: 16, width: 16, type: u32, count: 4}", 1), encoding="utf-8")
        if not any("overlap" in p for p in check(root)):
            failures.append("overlapping format fields were accepted")
        else:
            print("[vocab-gen:selftest] ok overlapping format fields are red")
        format_path.write_text(good_format.replace(
            "    - {name: hint, code: 7}", "    - {name: hint, code: 6}", 1), encoding="utf-8")
        if not any("duplicate kind code 6" in p for p in check(root)):
            failures.append("a duplicate metadata kind code was accepted")
        else:
            print("[vocab-gen:selftest] ok a duplicate metadata kind code is red")
        format_path.write_text(good_format, encoding="utf-8")

        manifest_path = root / MANIFEST
        good_manifest = manifest_path.read_text(encoding="utf-8")
        manifest_path.write_text(good_manifest.replace("  - {name: split, code: 36}", "  - {name: split, code: 36}\n  - {name: dup, code: 36}", 1), encoding="utf-8")
        if not any("duplicate code 36" in p for p in check(root)):
            failures.append("a duplicate op code was accepted")
        else:
            print("[vocab-gen:selftest] ok a duplicate code is red")
        manifest_path.write_text(good_manifest.replace("  - {name: none, code: 0, kind: kNone, needs_f32: false}", "  - {name: none, code: 1, kind: kNone, needs_f32: false}", 1), encoding="utf-8")
        if not any("activation codes must be contiguous" in p for p in check(root)):
            failures.append("non-contiguous activation codes were accepted")
        else:
            print("[vocab-gen:selftest] ok a non-contiguous activation table is red")
        manifest_path.write_text(good_manifest.replace(
            "  - {name: u8, mapped: INFR_DTYPE_U8, width: 1, float: false, signed: false, numpy: uint8",
            "  - {name: u8, mapped: INFR_DTYPE_I8, width: 1, float: false, signed: false, numpy: uint8", 1),
            encoding="utf-8")
        if not any("builtin_dtypes" in p and "duplicate mapped" in p for p in check(root)):
            failures.append("a builtin dtype reusing another enum was accepted")
        else:
            print("[vocab-gen:selftest] ok a duplicate builtin dtype mapping is red")
        manifest_path.write_text(good_manifest.replace(
            "onnx_code: 1, tflite: FLOAT32, tflite_code: 0",
            "onnx_code: 3, tflite: FLOAT32, tflite_code: 0", 1),
            encoding="utf-8")
        if not any("duplicate onnx_code" in p or "onnx_code 3 appears" in p for p in check(root)):
            failures.append("a duplicate ONNX dtype code was accepted")
        else:
            print("[vocab-gen:selftest] ok a duplicate ONNX dtype code is red")
        manifest_path.write_text(good_manifest.replace(
            "uses_scale: false, uses_zero_point: false, per_channel: false, per_group: false",
            "uses_scale: false, uses_zero_point: false, per_channel: false", 1),
            encoding="utf-8")
        if not any("quant_kinds" in p and "must be a bool" in p for p in check(root)):
            failures.append("a missing quant-kind semantic flag was accepted")
        else:
            print("[vocab-gen:selftest] ok a missing quant-kind flag is red")
        manifest_path.write_text(good_manifest.replace(
            "quant_kinds: [none, tensor]}", "quant_kinds: [none, bogus]}", 1),
            encoding="utf-8")
        if not any("unknown quant kind" in p for p in check(root)):
            failures.append("an unknown quant kind in a builtin dtype was accepted")
        else:
            print("[vocab-gen:selftest] ok an unknown builtin quant kind is red")
        manifest_path.write_text(good_manifest.replace(
            ", quant_kinds: [none, tensor]}", "}", 1),
            encoding="utf-8")
        if not any("quant_kinds must be a non-empty list" in p for p in check(root)):
            failures.append("a builtin dtype missing its quant_kinds column was accepted")
        else:
            print("[vocab-gen:selftest] ok a missing dtype quant_kinds column is red")
        # The probe op is appended at the next free code, so appending a new
        # operator to the manifest cannot turn this selftest into a duplicate
        # code that never reaches what it is testing.
        op_codes = [int(code) for code in re.findall(r"\{name: \w+, code: (\d+)\}", good_manifest)]
        probe_code = max(op_codes) + 1
        probe_count = len(op_codes) + 1
        manifest_path.write_text(good_manifest.replace(
            "  - {name: split, code: 36}",
            f"  - {{name: split, code: 36}}\n  - {{name: probe, code: {probe_code}}}", 1).replace(
            "op_descriptors:\n",
            "op_descriptors:\n  probe: {handler: probe, lowering: declined, arity_min: 1, arity: 1, "
            "outputs: 1, accepts_activation: false, roles: [input], attrs: [], layout: any, "
            "backend: probe, matrix: null}\n", 1), encoding="utf-8")
        write(root)
        probe_problems = check(root)
        if probe_problems:
            failures.append(f"a manifest-only test op was refused: {probe_problems}")
        elif "probe" not in (root / CPP_OUT).read_text(encoding="utf-8") or \
                "probe" not in (root / PY_OUT).read_text(encoding="utf-8") or \
                "KAT_BLOB_OP_PROBE" not in (root / KAT_CODES_OUT).read_text(encoding="utf-8") or \
                "kOpProbe" not in (root / TEST_CODES_OUT).read_text(encoding="utf-8"):
            failures.append("a manifest-only test op did not reach every generated table")
        else:
            print("[vocab-gen:selftest] ok a manifest-only test op appears in C++/Python/KAT/test tables")

        compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if compiler is None:
            print("[vocab-gen:selftest] skipped manifest-only compile/run probe: no C compiler found")
        else:
            probe_kernel = root / "src/kernel"
            probe_kernel.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "src/kernel/contract.c", probe_kernel / "contract.c")
            shutil.copyfile(ROOT / "src/kernel/registry_capacity_generated.inc",
                            probe_kernel / "registry_capacity_generated.inc")
            shutil.copyfile(ROOT / "src/kernel/kernel_capability_generated.inc",
                            probe_kernel / "kernel_capability_generated.inc")
            probe_main = root / "probe_main.c"
            probe_main.write_text(
                "#include <string.h>\n"
                "#include <infinfer/kernel/kernel.h>\n"
                "int main(void) {\n"
                "    const infr_op_descriptor *d = infr_op_get_info_by_name(\"probe\");\n"
                f"    if (d == 0 || d->code != {probe_code}U || strcmp(d->handler, \"probe\") != 0 ||\n"
                f"        strcmp(d->lowering, \"declined\") != 0 || infr_op_count() != {probe_count}U) {{\n"
                "        return 1;\n"
                "    }\n"
                "    return 0;\n"
                "}\n", encoding="utf-8")
            probe_bin = root / "probe_main"
            built = subprocess.run(
                [compiler, "-std=c11", "-I", str(ROOT / "include"), "-I", str(probe_kernel),
                 str(probe_kernel / "contract.c"), str(probe_main), "-o", str(probe_bin)],
                capture_output=True, text=True)
            if built.returncode != 0:
                failures.append(f"a manifest-only probe did not compile: {built.stderr.strip()}")
            else:
                ran = subprocess.run([str(probe_bin)], capture_output=True, text=True)
                if ran.returncode != 0:
                    failures.append("a compiled manifest-only probe did not expose op 'probe'")
                else:
                    print("[vocab-gen:selftest] ok a manifest-only probe compiles and runs through the C contract")
        manifest_path.write_text(good_manifest.replace(
            "  input: {handler: input", "  inputx: {handler: input", 1), encoding="utf-8")
        if not any("op 'input' has no op_descriptors entry" in p for p in check(root)):
            failures.append("an op without a descriptor was accepted")
        else:
            print("[vocab-gen:selftest] ok a missing op descriptor is red")
        manifest_path.write_text(good_manifest.replace(
            "conv2d: {handler: conv2d, lowering: direct",
            "conv2d: {handler: conv2d, lowering: magic", 1), encoding="utf-8")
        if not any("not a declared rule" in p for p in check(root)):
            failures.append("an undeclared op lowering rule was accepted")
        else:
            print("[vocab-gen:selftest] ok an undeclared op lowering rule is red")
        manifest_path.write_text(good_manifest.replace(
            "  conv2d: {handler: conv2d, lowering: direct, arity_min: 2, arity: 3, outputs: 1, accepts_activation: true, roles: [input, filter, bias], attrs: [stride, pad, groups, dilation]",
            "  conv2d: {handler: conv2d, lowering: direct, arity_min: 2, arity: 3, outputs: 1, accepts_activation: true, roles: [input, filter, bias], attrs: [stride, bogus]", 1),
            encoding="utf-8")
        if not any("names undeclared attribute" in p for p in check(root)):
            failures.append("an operator referencing an undeclared attribute was accepted")
        else:
            print("[vocab-gen:selftest] ok an undeclared operator attribute is red")
        manifest_path.write_text(good_manifest.replace(
            "  stride: {type: u32x2, default: [1, 1]}",
            "  stride: {type: bogus, default: [1, 1]}", 1), encoding="utf-8")
        if not any("is not a declared type" in p for p in check(root)):
            failures.append("an unknown attribute schema type was accepted")
        else:
            print("[vocab-gen:selftest] ok an unknown attribute schema type is red")
        manifest_path.write_text(good_manifest.replace(
            "  stride: {type: u32x2, default: [1, 1]}",
            "  stride: {type: u32x2}", 1), encoding="utf-8")
        if not any("must declare default" in p for p in check(root)):
            failures.append("an attribute schema entry without a default was accepted")
        else:
            print("[vocab-gen:selftest] ok an attribute schema entry without a default is red")
        manifest_path.write_text(good_manifest.replace(
            "  - {name: relu, modes: [eval, grad, step]}",
            "  - {name: relu, modes: [eval, grad, magic]}", 1), encoding="utf-8")
        if not any("unknown token" in p for p in check(root)):
            failures.append("an undeclared handler mode token was accepted")
        else:
            print("[vocab-gen:selftest] ok an unknown handler mode token is red")
        manifest_path.write_text(good_manifest.replace(
            "  - {name: relu, modes: [eval, grad, step]}",
            "  - {name: relu, modes: [eval, step]}", 1), encoding="utf-8")
        if not any("step requires grad" in p for p in check(root)):
            failures.append("a handler claiming step without grad was accepted")
        else:
            print("[vocab-gen:selftest] ok step without grad is red")
        manifest_path.write_text(good_manifest.replace(
            "  - {label: G, name: deploy_envelope, code: 6, scope: boundary}",
            "  - {label: G, name: deploy_envelope, code: 6, scope: magic}", 1), encoding="utf-8")
        if not any("must be graph or boundary" in p for p in check(root)):
            failures.append("a structure class with an unknown scope was accepted")
        else:
            print("[vocab-gen:selftest] ok an unknown structure class scope is red")
        manifest_path.write_text(good_manifest.replace(
            "  - {label: G, name: deploy_envelope, code: 6, scope: boundary}",
            "  - {label: F, name: deploy_envelope, code: 6, scope: boundary}", 1), encoding="utf-8")
        if not any("duplicate label" in p for p in check(root)):
            failures.append("a duplicate structure class label was accepted")
        else:
            print("[vocab-gen:selftest] ok a duplicate structure class label is red")
        manifest_path.write_text(good_manifest.replace(
            "  - {label: A, name: static_dense, code: 0, scope: graph}",
            "  - {label: A, name: dense_static, code: 0, scope: graph}", 1), encoding="utf-8")
        if not any("label A = static_dense" in p for p in check(root)):
            failures.append("a structure table without label A = static_dense was accepted")
        else:
            print("[vocab-gen:selftest] ok missing baseline label A is red")
        manifest_path.write_text(good_manifest, encoding="utf-8")
        write(root)

        if check(root):
            failures.append("restoring the manifest did not restore the green tree")

    if failures:
        for line in failures:
            print(f"[vocab-gen:selftest] FAIL {line}")
        return 1
    print("[vocab-gen:selftest] OK (clean, hand-edit, format hand-edit, C header hand-edit, "
          "dtype/op facts + KAT/test codes + handler mode hand-edit, field bounds/overlap, "
          "duplicate metadata kind, duplicate code, non-contiguous activation, duplicate builtin mapping, "
          "duplicate importer code, missing quant flag, missing quant column, unknown quant kind, "
          "unknown/step-without-grad handler mode cases, manifest-only test op, "
          "manifest-only compile/run probe, missing descriptor, undeclared lowering and attribute schema cases)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="regenerate the generated tables")
    parser.add_argument("--selftest", action="store_true", help="prove the gate can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.write:
        changed = write()
        if changed:
            print("[vocab-gen] wrote " + ", ".join(changed))
        else:
            print("[vocab-gen] generated files already up to date")
        return 0
    problems = check()
    for line in problems:
        print(f"[vocab-gen] FAIL {line}")
    if problems:
        return 1
    _, _, _, _, _, _, _, _, _, _, data = render_all(ROOT)
    print("[vocab-gen] OK (%d op(s), %d activation(s), %d dtype(s), %d quant kind(s), %d handler mode(s); "
          "generated tables match %s + %s)" % (
              len(data["ops"]), len(data["activations"]), len(data["dtypes"]), len(data["quant_kinds"]),
              len(data["handler_modes"]), MANIFEST, FORMAT_MANIFEST))
    return 0


if __name__ == "__main__":
    sys.exit(main())
