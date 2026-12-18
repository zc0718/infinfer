#!/usr/bin/env python3
"""Manifest-driven definition-of-done for every operator.

`src/spec/vocab.yml` is the operator declaration.  A declaration alone is not an implementation:
an operator added there must also have a handler path, a test that actually exercises it, a
rendered documentation row, and a landing/claim decision for its matrix row.  Without one gate
that asks all four questions, "declared in the manifest" drifts into "done" while a missing
handler, test, page or claim stays invisible.

Rules:

  D1 every `ops` entry has an `op_descriptors` entry and every descriptor names an op in `ops`
  D2 handler path: `direct` and `alias:*` must name a row in `kOps` and a builtin handler entry;
     `declined` must link a matrix row; `declaration`/`activated` need no runtime handler
  D3 test evidence: a kernel row needs at least one non-empty `census.json` cell naming a test;
     a composed row needs a non-pending `kat`, a landing `unit`/`proof`/`kat`, or an exact
     quoted op/row literal in the unit tests; a declaration op needs a quoted literal in tests
  D4 documentation: a matrix-backed op's row must be rendered in the generated capability page;
     a declaration op's name must appear in the Sphinx source
  D5 landing/claim: a matrix-backed row must state `landing` or `landing_why`; every `claim` it
     names must exist in `claim-basis.json`, and a `proven` landing entry must name a claim

`--selftest` proves a missing handler, test, documentation row and claim each turn the gate red.

本门禁按 manifest 逐算子核对 DoD：handler 路径、测试证据、生成文档行、landing/claim 决策。
`--selftest` 证明缺 handler/测试/文档/claim 时都会变红。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sys
import tempfile

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - the message is the point
    sys.exit("op_dod_gate.py needs PyYAML (pip install pyyaml)")

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = pathlib.Path("src/spec/vocab.yml")
MATRIX = pathlib.Path("src/kernel/matrix.yml")
ROW_TABLE = pathlib.Path("src/runtime/graph_internal.hpp")
EXECUTOR = pathlib.Path("src/runtime/graph_exec.cpp")
CENSUS = pathlib.Path(".github/project/census.json")
CLAIMS = pathlib.Path(".github/project/claim-basis.json")
CAPABILITY = pathlib.Path("docs/sphinx/source/evidence/capability.rst")
TESTS = pathlib.Path("test_package/test")
DOCS = pathlib.Path("docs/sphinx/source")
TEST_SUFFIXES = {".cpp", ".c", ".h", ".hpp", ".py"}
BUILTIN_BLOCK = "kBuiltinHandlers[]"


def load_yaml(path: pathlib.Path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def kops_names(text: str) -> set[str]:
    start = text.find("kOps[]")
    if start < 0:
        return set()
    brace = text.find("{", start)
    end = text.find("\n};", brace) if brace >= 0 else -1
    if brace < 0 or end < 0:
        return set()
    return set(re.findall(r'\{"([a-z0-9_]+)"', text[brace:end]))


def builtin_names(text: str) -> set[str]:
    start = text.find(BUILTIN_BLOCK)
    if start < 0:
        return set()
    brace = text.find("{", start)
    end = text.find("\n};", brace) if brace >= 0 else -1
    if brace < 0 or end < 0:
        return set()
    return set(re.findall(r'\{"([a-z0-9_]+)"', text[brace:end]))


def quoted(text: str, token: str) -> bool:
    return f'"{token}"' in text or f"'{token}'" in text


def word(text: str, token: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", text) is not None


def matrix_index(matrix: dict) -> dict[str, tuple[str, dict]]:
    rows: dict[str, tuple[str, dict]] = {}
    for kind, section in (("kernel", "kernels"), ("composed", "composed")):
        for name, row in (matrix.get(section) or {}).items():
            if isinstance(row, dict):
                rows[str(name)] = (kind, row)
    return rows


def test_text(root: pathlib.Path) -> str:
    base = root / TESTS
    if not base.is_dir():
        return ""
    chunks = []
    for path in base.rglob("*"):
        if path.is_file() and path.suffix in TEST_SUFFIXES:
            chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def docs_text(root: pathlib.Path) -> str:
    base = root / DOCS
    if not base.is_dir():
        return ""
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in base.rglob("*.rst")
        if path.is_file()
    )


def row_has_test(name: str, row_name: str, kind: str, row: dict, census_cells: dict, tests: str) -> bool:
    if kind == "kernel":
        prefix = f"{row_name}/"
        return any(
            str(key).startswith(prefix) and isinstance(value, list) and value
            for key, value in census_cells.items()
        )
    kat = row.get("kat")
    if isinstance(kat, str) and kat.strip() and kat.strip() != "pending":
        return True
    for landing in row.get("landing") or []:
        if not isinstance(landing, dict):
            continue
        if any(isinstance(landing.get(key), str) and landing.get(key).strip()
               for key in ("unit", "proof", "kat")):
            return True
    if row.get("grad_tests"):
        return True
    return quoted(tests, name) or quoted(tests, row_name)


def check(root: pathlib.Path = ROOT) -> list[str]:
    problems: list[str] = []
    try:
        manifest = load_yaml(root / MANIFEST)
        matrix = load_yaml(root / MATRIX)
        row_table = (root / ROW_TABLE).read_text(encoding="utf-8")
        executor = (root / EXECUTOR).read_text(encoding="utf-8")
        census = load_json(root / CENSUS)
        claims = load_json(root / CLAIMS)
        capability = (root / CAPABILITY).read_text(encoding="utf-8")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [f"op-dod: cannot read its inputs: {exc}"]

    cells = census.get("cells") if isinstance(census, dict) else {}
    if not isinstance(cells, dict):
        cells = {}
    claim_ids = {
        item.get("id")
        for item in (claims.get("claims") if isinstance(claims, dict) else [])
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    kops = kops_names(row_table)
    builtins = builtin_names(executor)
    rows = matrix_index(matrix)
    tests = test_text(root)
    docs = docs_text(root)

    ops_list = manifest.get("ops") or []
    ops = {
        item.get("name")
        for item in ops_list
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    descriptors = manifest.get("op_descriptors") or {}
    if not isinstance(descriptors, dict):
        descriptors = {}

    if not ops:
        problems.append("D1 manifest has no `ops` entries")
    if not descriptors:
        problems.append("D1 manifest has no `op_descriptors` entries")

    for name in sorted(ops - set(descriptors)):
        problems.append(f"D1 op '{name}' has no op_descriptors entry")
    for name in sorted(set(descriptors) - ops):
        problems.append(f"D1 op_descriptors.{name} names an op absent from ops")

    for name in sorted(ops & set(descriptors)):
        descriptor = descriptors.get(name)
        if not isinstance(descriptor, dict):
            problems.append(f"D1 op_descriptors.{name} must be a mapping")
            continue
        lowering = str(descriptor.get("lowering") or "")
        handler = str(descriptor.get("handler") or "")
        matrix_key = descriptor.get("matrix")
        is_matrix_op = isinstance(matrix_key, str) and bool(matrix_key)

        if lowering == "direct" or lowering.startswith("alias:"):
            if handler not in kops:
                problems.append(f"D2 op '{name}' handler '{handler}' has no row in kOps")
            if handler not in builtins:
                problems.append(f"D2 op '{name}' handler '{handler}' has no builtin handler entry")
        elif lowering == "declined":
            if not is_matrix_op:
                problems.append(f"D2 declined op '{name}' must link a matrix row")
            elif matrix_key not in rows:
                problems.append(f"D2 declined op '{name}' matrix row '{matrix_key}' does not exist")
        elif lowering in ("declaration", "activated"):
            if is_matrix_op and matrix_key not in rows:
                problems.append(f"D2 op '{name}' matrix row '{matrix_key}' does not exist")
        else:
            problems.append(f"D2 op '{name}' has undeclared lowering '{lowering}'")

        if is_matrix_op:
            if matrix_key not in rows:
                problems.append(f"D2 op '{name}' matrix row '{matrix_key}' does not exist")
                continue
            kind, row = rows[matrix_key]
            if not row_has_test(name, matrix_key, kind, row, cells, tests):
                problems.append(
                    f"D3 op '{name}' matrix row '{matrix_key}' has no test evidence "
                    "(census cell, non-pending kat, landing unit/proof/kat, or test literal)"
                )
            if f"``{matrix_key}``" not in capability:
                problems.append(
                    f"D4 op '{name}' matrix row '{matrix_key}' is not rendered in {CAPABILITY}"
                )
            landing = row.get("landing") or []
            why = row.get("landing_why")
            if not landing and not (isinstance(why, str) and why.strip()):
                problems.append(
                    f"D5 op '{name}' matrix row '{matrix_key}' has neither landing nor landing_why"
                )
            if isinstance(landing, list):
                for index, entry in enumerate(landing):
                    if not isinstance(entry, dict):
                        continue
                    claim = entry.get("claim")
                    if entry.get("status") == "proven" and not (isinstance(claim, str) and claim):
                        problems.append(
                            f"D5 op '{name}' matrix row '{matrix_key}' landing[{index}] is proven "
                            "but names no claim"
                        )
                    if isinstance(claim, str) and claim and claim not in claim_ids:
                        problems.append(
                            f"D5 op '{name}' matrix row '{matrix_key}' landing[{index}] names "
                            f"claim '{claim}', which is not in claim-basis.json"
                        )
        else:
            if lowering in ("declaration", "activated"):
                if not word(docs, name):
                    problems.append(f"D4 declaration op '{name}' has no name mention in Sphinx docs")
                if not quoted(tests, name):
                    problems.append(f"D3 declaration op '{name}' has no quoted test literal")
    return problems


def selftest() -> int:
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="op-dod-selftest-") as scratch:
        root = pathlib.Path(scratch)
        for rel in (MANIFEST, MATRIX, ROW_TABLE, EXECUTOR, CENSUS, CLAIMS, CAPABILITY):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
        for rel in (TESTS / "unit", DOCS):
            shutil.copytree(ROOT / rel, root / rel, dirs_exist_ok=True)

        if check(root):
            failures.append(f"the clean copy was refused: {check(root)[:3]}")
        else:
            print("[op-dod:selftest] PASS clean tree is green")

        manifest_file = root / MANIFEST
        good_manifest = manifest_file.read_text(encoding="utf-8")
        manifest_file.write_text(
            good_manifest.replace("conv2d: {handler: conv2d", "conv2d: {handler: ghost", 1),
            encoding="utf-8",
        )
        if not any("D2 op 'conv2d' handler 'ghost'" in p for p in check(root)):
            failures.append("a missing handler was accepted")
        else:
            print("[op-dod:selftest] PASS missing handler is red")
        manifest_file.write_text(good_manifest, encoding="utf-8")

        census_file = root / CENSUS
        good_census = json.loads(census_file.read_text(encoding="utf-8"))
        mutated = json.loads(json.dumps(good_census))
        mutated["cells"] = {
            key: value for key, value in mutated["cells"].items()
            if not str(key).startswith("fc/")
        }
        census_file.write_text(json.dumps(mutated, ensure_ascii=False), encoding="utf-8")
        if not any("D3 op 'fc'" in p for p in check(root)):
            failures.append("missing census test evidence was accepted")
        else:
            print("[op-dod:selftest] PASS missing test evidence is red")
        census_file.write_text(json.dumps(good_census, ensure_ascii=False), encoding="utf-8")

        capability_file = root / CAPABILITY
        good_capability = capability_file.read_text(encoding="utf-8")
        capability_file.write_text(
            good_capability.replace("``conv2d``", "``conv2d_removed``"), encoding="utf-8")
        if not any("D4 op 'conv2d'" in p for p in check(root)):
            failures.append("a missing generated documentation row was accepted")
        else:
            print("[op-dod:selftest] PASS missing documentation row is red")
        capability_file.write_text(good_capability, encoding="utf-8")

        matrix_file = root / MATRIX
        good_matrix = matrix_file.read_text(encoding="utf-8")
        matrix_file.write_text(
            good_matrix.replace("claim: mbv3-real-model-numerics", "claim: ghost-claim"),
            encoding="utf-8",
        )
        if not any("claim 'ghost-claim'" in p for p in check(root)):
            failures.append("a landing entry naming a missing claim was accepted")
        else:
            print("[op-dod:selftest] PASS missing landing claim is red")
        matrix_file.write_text(good_matrix, encoding="utf-8")

        if check(root):
            failures.append(f"restoring the inputs did not restore green: {check(root)[:3]}")

    for line in failures:
        print(f"[op-dod:selftest] FAIL {line}")
    if failures:
        return 1
    print("[op-dod:selftest] OK (clean + missing handler/test/doc/claim are each decided)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove each DoD rule can fail")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    problems = check(ROOT)
    for problem in problems:
        print(f"[op-dod] FAIL {problem}")
    if problems:
        print(f"[op-dod] FAIL ({len(problems)} problem(s))")
        return 1
    manifest = load_yaml(ROOT / MANIFEST)
    print(f"[op-dod] OK ({len(manifest.get('ops') or [])} op(s): handler, test, docs and landing/claim DoD all covered)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
