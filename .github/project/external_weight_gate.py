#!/usr/bin/env python3
"""C-02 external-weight and prepack gate: keep binding, evidence and docs together.

C-02 adds a public runtime slot field, two plan fields and a binding entry
point, plus zero-copy execution, constants refusal, payload-less external
slots and safe prepacked-filter consumption. Without one gate that checks all
surfaces together, a declaration or a refusal rule can disappear while the tree
still compiles.

Rules:

  G1 public API surface: ``infr_graph_slot`` carries ``external_data``,
     ``infr_blob_plan`` carries ``external_count``/``external_bytes`` and
     ``infr_blob_graph_bind_external`` is declared in its header.
  G2 implementation surface: the binding function, table summary helpers,
     CRC/range verification, payload-less slot checks, constants skip/refusal,
     graph-init zero-copy skip and conv2d prepack consumption/refusal are
     implemented in ``blob_graph.cpp``/``graph_exec.cpp``/``conv2d.cpp``.
  G3 evidence tests: the named external-weight and prepack tests exist in the
     unit suite.
  G4 binding evidence: the test corpus keeps plan, zero-copy, payload-less,
     unbound refusal, bad-input, runtime-slot, inline-regression and pretiled
     refusal checks.
  G5 documentation surface: ADR-E3 and the C API reference name the binding
     entry point, fields and zero-copy/refusal semantics.

``--selftest`` gives every rule a fixture that removes one required element and
asserts that the corresponding rule turns red.

本门禁把 C-02.1 外部权重绑定的公共 API、实现、证据测试和文档绑在一起；任一入口、
字段、测试名或证据检查缺失都会变红。``--selftest`` 为每条规则提供红色夹具。
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
GRAPH_HEADER = pathlib.Path("include/infinfer/runtime/graph_exec.h")
BLOB_HEADER = pathlib.Path("include/infinfer/format/blob_graph.h")
BLOB_SOURCE = pathlib.Path("src/format/blob_graph.cpp")
GRAPH_SOURCE = pathlib.Path("src/runtime/graph_exec.cpp")
CONV_SOURCE = pathlib.Path("src/runtime/conv2d.cpp")
ADR = pathlib.Path("docs/sphinx/source/architecture/adr-e3-v8-external-weights.rst")
CAPI = pathlib.Path("docs/sphinx/source/reference/c-api.rst")
UNIT_TESTS = pathlib.Path("test_package/test/unit")

GRAPH_HEADER_TOKENS = (
    "external_data",
)
BLOB_HEADER_TOKENS = (
    "infr_blob_graph_bind_external",
    "external_count",
    "external_bytes",
)

SOURCE_TOKENS = (
    ("infr_status\\s+infr_blob_graph_bind_external\\s*\\(", "G2 source does not define 'infr_blob_graph_bind_external'"),
)

BLOB_SOURCE_TOKENS = (
    "inspect_external_records",
    "infr_container_external_verify",
    "infr_container_external_at",
    "kVersionMax",
    "record.slot_index >= blob->slot_count",
    "byte_len == 0U",
    "node_at[kNodeInCountOffset]",
    "node_at[kNodeOutCountOffset]",
    "slots[record.slot_index].is_parameter = 1U",
    "element_width",
    "external_data != nullptr",
)

GRAPH_SOURCE_TOKENS = (
    "slots[s].external_data",
    "const_cast<void*>(slots[s].external_data)",
    "alignof(float)",
    "retains",
)

CONV_SOURCE_TOKENS = (
    "INFR_WEIGHT_K_MAJOR_TILE4",
    "packed_consumer",
    "packed_weights = weights",
    "pretiled",
    "INFR_ERR_UNSUPPORTED",
)

REQUIRED_TESTS = (
    "BlobPlanReportsExternalDeclaration",
    "BindingRunsZeroCopyFromExternalMemory",
    "PayloadlessExternalSlotBindsAndRunsZeroCopy",
    "UnboundExternalRefusesInlineCopy",
    "BindingRefusesBadMemoryAndGeometry",
    "RuntimeSlotRequiresEvalAndAlignedParameter",
    "InlineImageStillCopiesConstants",
    "PretiledFilterIsRefusedWithoutPackedConsumer",
    "StructuralBoundWeightFootprintMeasurement",
)

EVIDENCE_TOKENS = (
    "infr_blob_graph_bind_external",
    "infr_blob_graph_constants_plan",
    "infr_state_used",
    "infr_graph_slot_data",
    "payloadless_fixture_image",
    "is_parameter",
    "refused_output",
    "INFR_WEIGHT_K_MAJOR_TILE4",
    "INFR_ERR_BUFFER_TOO_SMALL",
    "INFR_ERR_UNSUPPORTED",
    "external[0] = 4.0F",
    "preflight.plan.external_count",
)

ADR_TOKENS = (
    "infr_blob_graph_bind_external",
    "external_data",
    "external_count",
    "external_bytes",
    "infr_state_used",
    "C-02.1",
    "C-02.3",
    "unbound",
    "Payload-less external slots",
    "prepack",
    "packed consumer",
    "INFR_WEIGHT_K_MAJOR_TILE4",
    "INFR_ERR_UNSUPPORTED",
    "EVAL",
    "cross_target_external_blob.py",
)

CAPI_TOKENS = (
    "infr_blob_graph_bind_external",
    "external_data",
    "external_count",
    "external_bytes",
)


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def test_text(root: pathlib.Path) -> str:
    base = root / UNIT_TESTS
    if not base.is_dir():
        return ""
    return "\n".join(
        read_text(path)
        for path in sorted(base.rglob("*.cpp"))
        if path.is_file()
    )


def check(root: pathlib.Path = ROOT) -> list[str]:
    problems: list[str] = []
    try:
        graph_header = read_text(root / GRAPH_HEADER)
        blob_header = read_text(root / BLOB_HEADER)
        blob_source = read_text(root / BLOB_SOURCE)
        graph_source = read_text(root / GRAPH_SOURCE)
        conv_source = read_text(root / CONV_SOURCE)
        adr = read_text(root / ADR)
        capi = read_text(root / CAPI)
        tests = test_text(root)
    except OSError as exc:
        return [f"external-weight-gate: cannot read its inputs: {exc}"]

    for token in GRAPH_HEADER_TOKENS:
        if token not in graph_header:
            problems.append(f"G1 graph_exec.h is missing '{token}'")
    for token in BLOB_HEADER_TOKENS:
        if token not in blob_header:
            problems.append(f"G1 blob_graph.h is missing '{token}'")

    for pattern, message in SOURCE_TOKENS:
        if re.search(pattern, blob_source) is None:
            problems.append(message)
    for token in BLOB_SOURCE_TOKENS:
        if token not in blob_source:
            problems.append(f"G2 blob_graph.cpp is missing '{token}'")
    for token in GRAPH_SOURCE_TOKENS:
        if token not in graph_source:
            problems.append(f"G2 graph_exec.cpp is missing '{token}'")
    for token in CONV_SOURCE_TOKENS:
        if token not in conv_source:
            problems.append(f"G2 conv2d.cpp is missing '{token}'")

    if not tests:
        problems.append("G3 no unit test source was found")
    for name in REQUIRED_TESTS:
        pattern = r"TEST\s*\([^,]+,\s*" + re.escape(name) + r"\s*\)"
        if re.search(pattern, tests) is None:
            problems.append(f"G3 required test '{name}' is missing")

    for token in EVIDENCE_TOKENS:
        if token not in tests:
            problems.append(f"G4 test evidence is missing '{token}'")

    for token in ADR_TOKENS:
        if token not in adr:
            problems.append(f"G5 ADR-E3 is missing '{token}'")
    for token in CAPI_TOKENS:
        if token not in capi:
            problems.append(f"G5 C API reference is missing '{token}'")

    return problems


def write_fixture(root: pathlib.Path) -> None:
    for path in (GRAPH_HEADER, BLOB_HEADER, BLOB_SOURCE, GRAPH_SOURCE, CONV_SOURCE, ADR, CAPI):
        (root / path.parent).mkdir(parents=True, exist_ok=True)
    (root / UNIT_TESTS).mkdir(parents=True, exist_ok=True)

    (root / GRAPH_HEADER).write_text("\n".join(f"/* {token} */" for token in GRAPH_HEADER_TOKENS) + "\n", encoding="utf-8")
    (root / BLOB_HEADER).write_text("\n".join(f"/* {token} */" for token in BLOB_HEADER_TOKENS) + "\n", encoding="utf-8")
    blob_source_lines = [
        "infr_status infr_blob_graph_bind_external(const void* blob) { (void)blob; return 0; }",
        "/* " + " ".join(BLOB_SOURCE_TOKENS) + " */",
    ]
    (root / BLOB_SOURCE).write_text("\n".join(blob_source_lines) + "\n", encoding="utf-8")
    graph_source_lines = ["/* " + " ".join(GRAPH_SOURCE_TOKENS) + " */"]
    (root / GRAPH_SOURCE).write_text("\n".join(graph_source_lines) + "\n", encoding="utf-8")
    conv_source_lines = ["/* " + " ".join(CONV_SOURCE_TOKENS) + " */"]
    (root / CONV_SOURCE).write_text("\n".join(conv_source_lines) + "\n", encoding="utf-8")

    tests = [f"TEST(ExternalWeights, {name}) {{}}" for name in REQUIRED_TESTS]
    tests.append("/* " + " ".join(EVIDENCE_TOKENS) + " */")
    (root / UNIT_TESTS / "external_weights_fixture.cpp").write_text("\n".join(tests) + "\n", encoding="utf-8")

    (root / ADR).write_text("\n".join(f"/* {token} */" for token in ADR_TOKENS) + "\n", encoding="utf-8")
    (root / CAPI).write_text("\n".join(f"/* {token} */" for token in CAPI_TOKENS) + "\n", encoding="utf-8")


def selftest() -> int:
    failures = 0
    total = 0

    def expect(name: str, root: pathlib.Path, prefix: str) -> None:
        nonlocal failures, total
        total += 1
        problems = check(root)
        if any(problem.startswith(prefix) for problem in problems):
            print(f"[external-weight-gate:selftest] PASS {name}")
            return
        failures += 1
        print(f"[external-weight-gate:selftest] FAIL {name}, got {problems}")

    with tempfile.TemporaryDirectory(prefix="external-weight-gate-selftest-") as workdir:
        base = pathlib.Path(workdir)
        write_fixture(base)
        total += 1
        clean = check(base)
        if clean:
            failures += 1
            print(f"[external-weight-gate:selftest] FAIL clean fixture, got {clean}")
        else:
            print("[external-weight-gate:selftest] PASS G1..G5 a complete fixture is green")

        mutations = (
            ("G1 missing graph slot field", GRAPH_HEADER, "external_data", "G1"),
            ("G1 missing bind declaration", BLOB_HEADER, "infr_blob_graph_bind_external", "G1"),
            ("G1 missing plan field", BLOB_HEADER, "external_bytes", "G1"),
            ("G2 missing bind definition", BLOB_SOURCE, "infr_status infr_blob_graph_bind_external(", "G2"),
            ("G2 missing table verification", BLOB_SOURCE, "infr_container_external_verify", "G2"),
            ("G2 missing prepack consumer", CONV_SOURCE, "packed_consumer", "G2"),
            ("G2 missing payload-less node scan", BLOB_SOURCE, "node_at[kNodeInCountOffset]", "G2"),
            ("G2 missing zero-copy skip", GRAPH_SOURCE, "const_cast<void*>(slots[s].external_data)", "G2"),
            ("G3 missing named test", UNIT_TESTS / "external_weights_fixture.cpp",
             "BindingRefusesBadMemoryAndGeometry", "G3"),
            ("G4 missing zero-copy evidence", UNIT_TESTS / "external_weights_fixture.cpp",
             "external[0] = 4.0F", "G4"),
            ("G5 missing ADR token", ADR, "Payload-less external slots", "G5"),
            ("G5 missing C API token", CAPI, "infr_blob_graph_bind_external", "G5"),
        )
        for index, (label, relative, token, prefix) in enumerate(mutations):
            case = base / f"case{index}"
            write_fixture(case)
            path = case / relative
            text = read_text(path)
            path.write_text(text.replace(token, "MISSING_TOKEN"), encoding="utf-8")
            expect(label, case, prefix)

    if failures:
        print(f"[external-weight-gate:selftest] FAIL ({failures} of {total} fixture(s))")
        return 1
    print(f"[external-weight-gate:selftest] OK ({total} fixture(s))")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate the C-02.1 external-weight binding contract, evidence and docs.")
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    problems = check()
    if problems:
        for problem in problems:
            print(f"[external-weight-gate] {problem}")
        print(f"[external-weight-gate] FAIL ({len(problems)} problem(s))")
        return 1
    print(f"[external-weight-gate] OK ({len(GRAPH_HEADER_TOKENS) + len(BLOB_HEADER_TOKENS)} public tokens, "
          f"{len(REQUIRED_TESTS)} evidence tests, {len(ADR_TOKENS)} ADR tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
