#!/usr/bin/env python3
"""A1.6 plan-stage gate: keep the Plan contract, its evidence and its docs together.

The Plan stage has several public entry points, five pass bits and a report/decision
vocabulary. Tests cover determinism and report/build reconciliation; the architecture
guide records the
contract. Without one gate that checks the three surfaces together, a public field or a
regression test can disappear while every remaining file still compiles.

Rules:

  G1 public API surface: the three Plan entry points, all pass/choice enums and the
     pointer-free report fields are declared in ``blob_graph.h``.
  G2 implementation surface: the three Plan functions are defined in ``blob_graph.cpp``,
     all five pass bits are referenced, the shared liveness helper is called by the
     report/emitter/constants paths, and P4 queries backend descriptors.
  G3 evidence tests: named deterministic/reconciliation and P0..P4 tests exist in
     ``test_package/test/unit``.
  G4 determinism/reconciliation evidence: the test corpus keeps the byte-wise repeat
     checks and the runtime/report reconciliation probes.
  G5 documentation surface: the architecture guide and the C API reference name the Plan
     entry points, passes, choices and report counters.
  G6 structural metric baseline: the C-01 tests keep the measured workspace reuse
     (floor/peak/reused slots), DCE dropped-node count and P3/P4 decision-count
     assertions, so the baseline cannot silently lose its pinned numbers.

``--selftest`` gives every rule a fixture that removes one required element and asserts
that the corresponding rule turns red.

本门禁把 Plan 阶段的公共 API、实现、证据测试和文档绑在一起；任一入口、pass、报告字段、
测试名、结构指标或证据检查缺失都会变红。``--selftest`` 为每条规则提供独立的红色夹具。
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HEADER = pathlib.Path("include/infinfer/format/blob_graph.h")
SOURCE = pathlib.Path("src/format/blob_graph.cpp")
ARCH = pathlib.Path("docs/sphinx/source/architecture/graph-and-memory.rst")
CAPI = pathlib.Path("docs/sphinx/source/reference/c-api.rst")
UNIT_TESTS = pathlib.Path("test_package/test/unit")

PUBLIC_TOKENS = (
    "infr_plan_options",
    "infr_plan_report",
    "infr_plan_decision",
    "infr_blob_graph_plan_report",
    "infr_blob_graph_build_plan",
    "infr_blob_graph_constants_plan",
    "INFR_PLAN_PASS_P0_CANONICALIZE",
    "INFR_PLAN_PASS_P1_LIVENESS_REUSE",
    "INFR_PLAN_PASS_P2_DCE_FOLD",
    "INFR_PLAN_PASS_P3_FUSE_DECISION",
    "INFR_PLAN_PASS_P4_VENDOR",
    "INFR_PLAN_DECISION_CHOICE_KEEP_LOWERED",
    "INFR_PLAN_DECISION_CHOICE_SCALAR_FALLBACK",
    "INFR_PLAN_DECISION_CHOICE_VENDOR",
    "prepack_bytes",
    "scratch_peak",
    "reused_slot_count",
    "dropped_node_count",
    "decision_count",
    "pass_mask",
    "hint_state",
    "hint_mismatch_mask",
)

PASS_TOKENS = (
    "INFR_PLAN_PASS_P0_CANONICALIZE",
    "INFR_PLAN_PASS_P1_LIVENESS_REUSE",
    "INFR_PLAN_PASS_P2_DCE_FOLD",
    "INFR_PLAN_PASS_P3_FUSE_DECISION",
    "INFR_PLAN_PASS_P4_VENDOR",
)

DEFINITIONS = (
    ("infr_blob_graph_plan_report", r"infr_status\s+infr_blob_graph_plan_report\s*\("),
    ("infr_blob_graph_build_plan", r"infr_status\s+infr_blob_graph_build_plan\s*\("),
    ("infr_blob_graph_constants_plan", r"int32_t\s+infr_blob_graph_constants_plan\s*\("),
)

REQUIRED_TESTS = (
    "PlanReportMatchesP0PlanAndIsDeterministic",
    "BuildPlanMatchesP0ReportAndRefusesBadStorage",
    "PlanReportP1ReusesNonOverlappingWorkspaceSlots",
    "RuntimeReuseMatchesP1WorkspacePeak",
    "PlanReportP2DropsUnreachableTranslatedNodes",
    "PlanReportP2FoldsConstantReluWithBudget",
    "PlanBuildDceKeepsLoweringConstantsAligned",
    "PlanReportP3RecordsLoweredFusionDecisions",
    "PlanReportP4RecordsVendorDecisionAndKeepsTables",
    "PlanReportExcludesAlreadyTiledWeightsFromPrepackBytes",
)

DETERMINISM_TOKENS = (
    "std::memcmp(&first, &second",
    "entries_again",
    "infr_workspace_used",
    "legacy.slot_count",
    "infr_blob_graph_build_plan",
    "infr_blob_graph_constants_plan",
    "prepack_bytes",
    "15872",
)

METRIC_TOKENS = (
    "EXPECT_EQ(16U, p1.workspace_floor);",
    "EXPECT_EQ(12U, p1.workspace_peak);",
    "EXPECT_EQ(1U, p1.reused_slot_count);",
    "EXPECT_EQ(3U, p2.dropped_node_count);",
    "EXPECT_EQ(2U, p3.decision_count);",
    "EXPECT_EQ(2U, p4.decision_count);",
)

ADOC_TOKENS = (
    "infr_plan_options",
    "infr_plan_report",
    "infr_plan_decision",
    "infr_blob_graph_plan_report",
    "infr_blob_graph_build_plan",
    "infr_blob_graph_constants_plan",
    "INFR_PLAN_PASS_P0_CANONICALIZE",
    "INFR_PLAN_PASS_P1_LIVENESS_REUSE",
    "INFR_PLAN_PASS_P2_DCE_FOLD",
    "INFR_PLAN_PASS_P3_FUSE_DECISION",
    "INFR_PLAN_PASS_P4_VENDOR",
    "SCALAR_FALLBACK",
    "VENDOR",
    "prepack_bytes",
    "scratch_peak",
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
        header = read_text(root / HEADER)
        source = read_text(root / SOURCE)
        arch = read_text(root / ARCH)
        capi = read_text(root / CAPI)
        tests = test_text(root)
    except OSError as exc:
        return [f"plan-gate: cannot read its inputs: {exc}"]

    for token in PUBLIC_TOKENS:
        if token not in header:
            problems.append(f"G1 public header is missing '{token}'")

    for name, pattern in DEFINITIONS:
        if re.search(pattern, source) is None:
            problems.append(f"G2 source does not define '{name}'")
    for token in PASS_TOKENS:
        if token not in source:
            problems.append(f"G2 source never references pass '{token}'")
    if source.count("plan_live_nodes") < 3:
        problems.append("G2 shared liveness helper is not referenced by report/emitter/constants")
    if "infr_backend_descriptor_query" not in source:
        problems.append("G2 P4 path does not call infr_backend_descriptor_query")

    if not tests:
        problems.append("G3 no unit test source was found")
    for name in REQUIRED_TESTS:
        pattern = r"TEST\s*\([^,]+,\s*" + re.escape(name) + r"\s*\)"
        if re.search(pattern, tests) is None:
            problems.append(f"G3 required test '{name}' is missing")

    for token in DETERMINISM_TOKENS:
        if token not in tests:
            problems.append(f"G4 test evidence is missing '{token}'")

    for token in METRIC_TOKENS:
        if token not in tests:
            problems.append(f"G6 C-01 metric baseline is missing '{token}'")

    for token in ADOC_TOKENS:
        if token not in arch:
            problems.append(f"G5 architecture guide is missing '{token}'")
    for token in ("infr_blob_graph_plan_report", "infr_blob_graph_build_plan", "infr_blob_graph_constants_plan"):
        if token not in capi:
            problems.append(f"G5 C API reference is missing '{token}'")

    return problems


def write_fixture(root: pathlib.Path) -> None:
    (root / HEADER.parent).mkdir(parents=True, exist_ok=True)
    (root / SOURCE.parent).mkdir(parents=True, exist_ok=True)
    (root / ARCH.parent).mkdir(parents=True, exist_ok=True)
    (root / CAPI.parent).mkdir(parents=True, exist_ok=True)
    (root / UNIT_TESTS).mkdir(parents=True, exist_ok=True)

    (root / HEADER).write_text("\n".join(f"/* {token} */" for token in PUBLIC_TOKENS) + "\n", encoding="utf-8")
    source_lines = [
        "infr_status infr_blob_graph_plan_report(const void* blob) { (void)blob; return 0; }",
        "infr_status infr_blob_graph_build_plan(const void* blob) { (void)blob; return 0; }",
        "int32_t infr_blob_graph_constants_plan(const void* blob) { (void)blob; return 0; }",
        "/* " + " ".join(PASS_TOKENS) + " */",
        "/* plan_live_nodes plan_live_nodes plan_live_nodes */",
        "/* infr_backend_descriptor_query */",
    ]
    (root / SOURCE).write_text("\n".join(source_lines) + "\n", encoding="utf-8")

    tests = [f"TEST(PlanGateFixture, {name}) {{}}" for name in REQUIRED_TESTS]
    tests.append("/* " + " ".join(DETERMINISM_TOKENS) + " */")
    tests.append("/* " + " ".join(METRIC_TOKENS) + " */")
    (root / UNIT_TESTS / "plan_gate_fixture.cpp").write_text("\n".join(tests) + "\n", encoding="utf-8")

    (root / ARCH).write_text("\n".join(f"/* {token} */" for token in ADOC_TOKENS) + "\n", encoding="utf-8")
    capi_tokens = (
        "infr_blob_graph_plan_report",
        "infr_blob_graph_build_plan",
        "infr_blob_graph_constants_plan",
    )
    (root / CAPI).write_text("\n".join(f"/* {token} */" for token in capi_tokens) + "\n", encoding="utf-8")


def selftest() -> int:
    failures = 0
    total = 0

    def expect(name: str, root: pathlib.Path, prefix: str) -> None:
        nonlocal failures, total
        total += 1
        problems = check(root)
        if any(problem.startswith(prefix) for problem in problems):
            print(f"[plan-gate:selftest] PASS {name}")
            return
        failures += 1
        print(f"[plan-gate:selftest] FAIL {name}, got {problems}")

    with tempfile.TemporaryDirectory(prefix="plan-gate-selftest-") as workdir:
        base = pathlib.Path(workdir)
        write_fixture(base)
        total += 1
        clean = check(base)
        if clean:
            failures += 1
            print(f"[plan-gate:selftest] FAIL clean fixture, got {clean}")
        else:
            print("[plan-gate:selftest] PASS G1..G6 a complete fixture is green")

        mutations = (
            ("G1 missing public function", HEADER, "infr_blob_graph_constants_plan", "G1"),
            ("G1 missing report field", HEADER, "dropped_node_count", "G1"),
            ("G2 missing definition", SOURCE, "infr_status infr_blob_graph_build_plan(", "G2"),
            ("G2 missing pass reference", SOURCE, "INFR_PLAN_PASS_P4_VENDOR", "G2"),
            ("G3 missing named test", UNIT_TESTS / "plan_gate_fixture.cpp",
             "PlanReportP4RecordsVendorDecisionAndKeepsTables", "G3"),
            ("G6 missing C-01 metric baseline", UNIT_TESTS / "plan_gate_fixture.cpp",
             "EXPECT_EQ(12U, p1.workspace_peak);", "G6"),
            ("G4 missing determinism evidence", UNIT_TESTS / "plan_gate_fixture.cpp", "entries_again", "G4"),
            ("G5 missing architecture token", ARCH, "infr_blob_graph_constants_plan", "G5"),
            ("G5 missing C API token", CAPI, "infr_blob_graph_build_plan", "G5"),
        )
        for index, (label, relative, token, prefix) in enumerate(mutations):
            case = base / f"case{index}"
            write_fixture(case)
            path = case / relative
            text = read_text(path)
            path.write_text(text.replace(token, "MISSING_TOKEN"), encoding="utf-8")
            expect(label, case, prefix)

    if failures:
        print(f"[plan-gate:selftest] FAIL ({failures} of {total} fixture(s))")
        return 1
    print(f"[plan-gate:selftest] OK ({total} fixture(s))")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate the Plan-stage contract, evidence and docs.")
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    problems = check()
    if problems:
        for problem in problems:
            print(f"[plan-gate] {problem}")
        print(f"[plan-gate] FAIL ({len(problems)} problem(s))")
        return 1
    print(f"[plan-gate] OK ({len(PUBLIC_TOKENS)} public tokens, {len(REQUIRED_TESTS)} evidence tests, "
          f"{len(ADOC_TOKENS)} architecture tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
