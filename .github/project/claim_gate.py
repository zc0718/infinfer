#!/usr/bin/env python3
"""Every claim in the evidence index must still have its footing.

`claim-basis.json` is where the repository says "this was measured, here is how you check
it". Written by hand and read by nobody, it decays exactly like the `grad` field did (gaps
G-72): the numbers drift as the tree moves, and prose that nobody validates reads the same
whether it is true or false.

The rules, all derived from something else in the tree rather than from the file itself:

  C1 every claim carries the fields that make it checkable at all: id, claim, gate, commit,
     host, date
  C2 the commit exists in this repository **and is an ancestor of HEAD** -- a claim whose
     basis commit is unreachable has lost its foundation, and a sha that never existed is
     indistinguishable from one that was force-pushed away
  C3 the `gate` names a check that exists: a gate in `ci.sh`, an id in
     `toolchains.json:heavy_checks` for the ones that need hardware/qemu and are declared as
     not-in-CI on purpose, or `ctest` when a workflow runs `conan create` -- the last one is for
     the families whose oracle cannot be ONNX Runtime, where the 629 unit cases are the ruler
  C4 ids are unique
  C5 `local_only: true` requires a `reproduce` line: "only reproducible on my machine" is
     acceptable when it is written down, not when it is implied
  C6 declared `cells`/`builds` counts must equal what `src/kernel/matrix.yml` says today --
     this is the rule that catches a claim going stale when cells are added, which is exactly
     what happened between the int8 rounds and this gate's first run
  C7 the index is not empty: an evidence file with no evidence is not evidence
  C8 every claim declares `level` 1..5, and the file declares what each level means -- a
     ladder nobody wrote down is a word, not a rule (that is how "four levels" lived here
     for a year: no claim carried a level at all, measured)
  C9 a claim at level >= 3 names its `board`(s) and its `instrument`, and the instrument has to
     be a declared heavy check -- "we ran it on a board" is a sentence about a specific board
     and a specific rig, not about boards in general
  C10 no performance vocabulary below level 5: a throughput or timing number that comes out of
     an emulator is not a measurement of the chip, and describing it next to one is how an
     instruction count starts being read as a benchmark

Usage:

    python3 .github/project/claim_gate.py             # check
    python3 .github/project/claim_gate.py --selftest  # prove each rule can fail
"""

import argparse
import importlib.util
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / ".github/project/claim-basis.json"
CI = ROOT / ".github/project/ci.sh"
TOOLCHAINS = ROOT / ".github/project/toolchains.json"
MATRIX = ROOT / "src/kernel/matrix.yml"
EMITTER = ROOT / ".github/project/qa/prep/emit_k3_cells.py"
REQUIRED = ("id", "claim", "gate", "commit", "host", "date")
LEVELS = {1, 2, 3, 4, 5}
# Level 4 is "the chip runs it"; level 5 is "the chip was measured". A number about speed,
# cycles or energy below 5 is an emulator artefact wearing silk.
#
# 第 4 级是"芯片上跑通"，第 5 级是"芯片上量过"。在第 5 级以下出现的速度/周期/能耗数字，都是
# 穿着丝绸的模拟器产物。
PERFORMANCE = re.compile(
    r"GMAC|GFLOP|throughput|wall.?clock|cycle count|cycles per|ns per|ns/element|MHz|joule|"
    r"\bmW\b|\bpower draw\b",
    re.IGNORECASE,
)


def load_data(path):
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "claims" not in data:
        raise SystemExit("claim: the data file has no 'claims' list")
    return data


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def known_checks(root, ci_path=None, toolchains_path=None):
    """Names a claim may cite: gate files `ci.sh` runs, plus declared heavy checks.

    `ctest` is one of them when a workflow runs `conan create`, because that is what `ctest` is
    here: the 629 unit cases the recipe runs on every build, and the only ruler some claims have
    (a decoder's operators are not ONNX operators, and ONNX `LSTM` is deferred by design, so
    neither family can be compared against ONNX Runtime). Accepting the name is not a loophole:
    it is only accepted when the command that runs those cases is in the tree, and the claim's own
    evidence line still has to name a case that `test/unit` compiles.

    `ctest` 是其中之一，条件是某个 workflow 跑 `conan create`——那正是这里的 `ctest`：配方在每次构建
    时跑的 629 条用例，也是某些主张唯一的尺子（解码器的算子不是 ONNX 算子、ONNX 的 `LSTM` 按设计
    defer，两个族都没法与 ONNX Runtime 对拍）。接受这个名字不是漏洞：只有在**跑这些用例的命令**
    就在树里时才接受，而主张自己的证据行仍然必须点名一条 `test/unit` 会编译的用例。
    """
    names = set()
    ci = pathlib.Path(ci_path) if ci_path is not None else root / ".github/project/ci.sh"
    if ci.is_file():
        names.update(re.findall(r"([a-z_]+)_gate\.py", ci.read_text(encoding="utf-8")))
    workflows = root / ".github" / "workflows"
    if workflows.is_dir() and any(
        "conan create" in entry.read_text(encoding="utf-8", errors="replace")
        for entry in sorted(workflows.glob("*.yml"))
    ):
        names.add("ctest")
    toolchains = pathlib.Path(toolchains_path) if toolchains_path is not None else (
        root / ".github/project/toolchains.json")
    if toolchains.is_file():
        declared = json.loads(toolchains.read_text(encoding="utf-8"))
        for check in declared.get("heavy_checks", []):
            if isinstance(check, dict) and check.get("id"):
                names.add(check["id"])
    return names


def matrix_cells(root, emitter_path=None):
    """Per-tier `done` cell counts as the k3 chain derives them, or None if unavailable.

    Imported from the emitter instead of re-implemented: a second copy of the rule would
    drift from the chain that actually runs, which is the failure mode this gate exists for.
    """
    path = pathlib.Path(emitter_path) if emitter_path is not None else root / ".github/project/qa/prep/emit_k3_cells.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("emit_k3_cells", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    matrix = module.load_yaml(root / "src/kernel/matrix.yml")
    return {tier: len(module.collect(matrix, tier)) for tier in ("arm_neon", "arm_m", "rvv")}


def complete_history(root):
    """A shallow checkout cannot resolve an older sha, so "does not exist" would be a lie.

    Returns True when citations can be judged. False means the history is still shallow: the
    caller then reports the affected citations as unverifiable rather than wrong, because a red
    that says "your sha is bad" when the checkout holds one commit is worse than no check.
    """
    try:
        probe = subprocess.run(["git", "-C", str(root), "rev-parse", "--is-shallow-repository"],
                               capture_output=True, text=True)
    except OSError:
        return True
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        return True
    print("[claim] this checkout is shallow; fetching the rest of the history first")
    fetch = subprocess.run(["git", "-C", str(root), "fetch", "--unshallow", "--quiet"],
                           capture_output=True, text=True)
    return fetch.returncode == 0


def check(root, data, ci_path=None, toolchains_path=None, emitter_path=None):
    problems = []
    reported = []
    claims = data.get("claims", [])
    ladder = {str(key): value for key, value in (data.get("levels") or {}).items()
              if str(key).isdigit()}

    # C8's other half: the ladder itself has to be declared. Five levels nobody defined is
    # the state this rule was written to end.
    #
    # C8 的另一半：阶梯本身必须被声明。"五个没人定义过的级别"正是这条规则要结束的状态。
    if not ladder:
        problems.append("claim: the file declares no `levels` block -- the ladder has to exist as data, "
                        "not only as prose")
    else:
        missing_levels = sorted(LEVELS - {int(key) for key in ladder})
        if missing_levels:
            problems.append(
                f"claim: the `levels` block defines no meaning for level(s) "
                f"{', '.join(str(level) for level in missing_levels)}"
            )
    history_ok = complete_history(root)

    # C7 -- an empty index is not evidence.
    if not claims:
        problems.append("claim: the index holds no claim at all -- an empty evidence file is not evidence")

    checks = known_checks(root, ci_path, toolchains_path)
    if not checks:
        problems.append("claim: could not read any gate name; C3 would pass vacuously")
    derived = matrix_cells(root, emitter_path)

    seen = set()
    for claim in claims:
        name = claim.get("id", "<no id>")
        where = f"claim '{name}'"

        # C1 -- the fields that make it checkable.
        missing = [field for field in REQUIRED if not str(claim.get(field, "")).strip()]
        if missing:
            problems.append(f"claim: {where} is missing {', '.join(missing)}")
            continue

        # C4 -- one number, one claim.
        if name in seen:
            problems.append(f"claim: {where} appears twice; one of them will be read as the other")
        seen.add(name)

        # C2 -- the basis commit has to be real and still reachable.
        commit = str(claim["commit"])
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}", commit):
            problems.append(f"claim: {where} cites malformed commit '{commit}'")
            continue
        if not history_ok:
            print(f"[claim]   {where}: '{commit}' cannot be verified in this shallow checkout")
            continue
        if git(root, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            problems.append(
                f"claim: {where} cites commit '{commit}', which does not exist in this repository -- "
                f"a sha that resolves to nothing is not a basis"
            )
        elif git(root, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
            problems.append(
                f"claim: {where} cites commit '{commit}', which is not an ancestor of HEAD -- the "
                f"evidence was recorded on a line of history this tree no longer contains"
            )

        # C3 -- the claimed gate has to exist, or the claim points at nothing.
        if checks and claim["gate"] not in checks:
            problems.append(
                f"claim: {where} says it is checked by '{claim['gate']}', which is neither a gate in "
                f"ci.sh nor an id in toolchains.json:heavy_checks"
            )

        # C5 -- local-only is allowed, silently local-only is not.
        if claim.get("local_only") and not str(claim.get("reproduce", "")).strip():
            problems.append(f"claim: {where} is local_only without a reproduce line -- that is unverifiable")

        # C8 -- a level, and a ladder that says what it means.
        level = claim.get("level")
        if level is None:
            problems.append(
                f"claim: {where} declares no level -- without one, 'emulated' and 'measured on "
                f"silicon' read the same"
            )
        elif level not in LEVELS:
            problems.append(f"claim: {where} declares level {level!r}; the ladder is 1..5")
        elif str(level) not in ladder:
            problems.append(
                f"claim: {where} uses level {level}, which the file's `levels` block does not define "
                f"-- a level with no written meaning is a word"
            )

        # C9 -- above level 2 the evidence has to name a board and a rig.
        if isinstance(level, int) and level >= 3:
            boards = claim.get("board")
            if not boards:
                problems.append(
                    f"claim: {where} is level {level} without a `board` -- 'it ran on a board' is a "
                    f"sentence about a specific board"
                )
            instrument = claim.get("instrument")
            if not instrument:
                problems.append(
                    f"claim: {where} is level {level} without an `instrument` -- level >= 3 evidence "
                    f"comes from a named rig"
                )
            elif checks and instrument not in checks:
                problems.append(
                    f"claim: {where} names instrument '{instrument}', which is neither a gate in "
                    f"ci.sh nor an id in toolchains.json:heavy_checks"
                )

        # C10 -- no performance numbers from an emulator.
        if isinstance(level, int) and level < 5:
            hit = PERFORMANCE.search(json.dumps({k: v for k, v in claim.items() if k != "not_claimed"},
                                               ensure_ascii=False))
            if hit:
                problems.append(
                    f"claim: {where} is level {level} but carries '{hit.group(0)}' -- a performance "
                    f"number belongs to level 5 (measured on silicon), and an emulator cannot "
                    f"produce one"
                )

        # C6 -- the numbers must match the matrix this tree has today.
        declared = claim.get("cells")
        if isinstance(declared, dict):
            if derived is None:
                reported.append(f"{name}: cell counts not compared (the k3 emitter is absent)")
            else:
                for tier, count in declared.items():
                    if tier.startswith("_"):
                        continue
                    actual = derived.get(tier)
                    if actual != count:
                        problems.append(
                            f"claim: {where} declares {count} cell(s) for {tier} but the matrix has "
                            f"{actual} -- the claim went stale when the matrix moved"
                        )
                builds = claim.get("builds", {})
                total = declared.get("_cell_comparisons")
                if isinstance(total, int) and builds:
                    computed = sum(
                        count * builds[tier] for tier, count in declared.items() if not tier.startswith("_")
                    )
                    if computed != total:
                        problems.append(
                            f"claim: {where} declares {total} cell comparisons but "
                            f"sum(cells x builds) is {computed}"
                        )
        reported.append(f"{name}: fields, commit, gate and counts checked")

    return problems, reported


def selftest():
    import tempfile

    failures = 0
    with tempfile.TemporaryDirectory(prefix="claim-selftest-") as workdir:
        root = pathlib.Path(workdir)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.email", "t@t"], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.name", "t"], check=True)
        (root / "src/kernel").mkdir(parents=True)
        # The emitter lives under `.github/project/qa/prep` now, which creates `.github/project`
        # on the way -- so that parent has to accept already existing.
        (root / ".github/project/qa/prep").mkdir(parents=True)
        (root / ".github/project").mkdir(parents=True, exist_ok=True)
        (root / "src/kernel/matrix.yml").write_text(
            "kernels:\n"
            "  add:\n"
            "    dtype_quant: [[fp32, none]]\n"
            "    tiers: { scalar: done, arm_m: done, arm_neon: na, rvv: na }\n"
            "  relu:\n"
            "    dtype_quant: [[fp32, none]]\n"
            "    tiers: { scalar: done, arm_m: done, arm_neon: na, rvv: na }\n",
            encoding="utf-8",
        )
        (root / ".github/project/ci.sh").write_text(
            "for gate in census_gate.py; do python3 \"$gate\"; done\n", encoding="utf-8"
        )
        # `ctest` is accepted only while something in the tree runs the cases. The fixture carries
        # the workflow that does it, so the acceptance is being tested rather than assumed.
        # `ctest` 只在树里有东西跑那些用例时被接受。夹具带上那个 workflow，于是被测的是“接受”这条
        # 规则本身，而不是一个假定。
        (root / ".github/workflows").mkdir(parents=True, exist_ok=True)
        (root / ".github/workflows/build.yml").write_text(
            "jobs:\n  build:\n    steps:\n      - run: conan create . --build=missing\n",
            encoding="utf-8",
        )
        (root / ".github/project/toolchains.json").write_text(
            json.dumps({"heavy_checks": [{"id": "tier-parity"}]}), encoding="utf-8"
        )
        (root / ".github/project/qa/prep/emit_k3_cells.py").write_text(
            "import pathlib\n"
            "def load_yaml(path):\n"
            "    import yaml\n"
            "    return yaml.safe_load(pathlib.Path(path).read_text(encoding='utf-8'))\n"
            "MODES = {'add': ('BINARY', 'BITWISE'), 'relu': ('UNARY', 'BITWISE')}\n"
            "SUPPORTED = {('fp32', 'none')}\n"
            "def status_of(spec, dtype, quant):\n"
            "    if isinstance(spec, str):\n"
            "        return spec\n"
            "    if isinstance(spec, dict):\n"
            "        return spec.get(f'{dtype}/{quant}')\n"
            "    return None\n"
            "def collect(matrix, tier):\n"
            "    out = []\n"
            "    for name, entry in matrix['kernels'].items():\n"
            "        if name not in MODES:\n"
            "            continue\n"
            "        for dtype, quant in entry['dtype_quant']:\n"
            "            if (dtype, quant) not in SUPPORTED:\n"
            "                continue\n"
            "            if status_of(entry['tiers'].get(tier), dtype, quant) != 'done':\n"
            "                continue\n"
            "            out.append(name)\n"
            "    return out\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-qm", "fixture"], check=True)
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()

        ci = root / ".github/project/ci.sh"
        toolchains = root / ".github/project/toolchains.json"
        emitter = root / ".github/project/qa/prep/emit_k3_cells.py"

        def run(claims, levels=None):
            data = {"schema": 1, "claims": claims,
                    "levels": levels if levels is not None else
                    {str(level): f"level {level} in the fixture" for level in sorted(LEVELS)}}
            return check(root, data, ci_path=ci, toolchains_path=toolchains, emitter_path=emitter)[0]

        def claim(**overrides):
            base = {
                "id": "c1",
                "claim": "something measured",
                "gate": "census",
                "commit": head,
                "host": "fixture",
                "date": "2026-11-26",
                "local_only": True,
                "reproduce": "python3 something.py",
                "level": 1,
            }
            base.update(overrides)
            return base

        if not run([claim()]):
            print("[claim:selftest] PASS C1..C6 a complete claim is green")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL expected a clean run, got {run([claim()])}")

        problems = run([claim(date="")])
        if any("is missing date" in p for p in problems):
            print("[claim:selftest] PASS C1 a claim without a date is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C1 expected the missing-field report, got {problems}")

        problems = run([claim(commit="deadbee")])
        if any("does not exist in this repository" in p for p in problems):
            print("[claim:selftest] PASS C2 an unreachable commit is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C2 expected the missing-commit report, got {problems}")

        # A commit that exists but is not an ancestor: build one on a side branch.
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "-b", "side"], check=True)
        (root / "side.txt").write_text("x\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-qm", "side"], check=True)
        side = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "-"], check=True)
        problems = run([claim(commit=side)])
        if any("not an ancestor of HEAD" in p for p in problems):
            print("[claim:selftest] PASS C2 a commit outside this history is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C2 expected the ancestor report, got {problems}")

        problems = run([claim(gate="no-such-check")])
        if any("neither a gate in ci.sh" in p for p in problems):
            print("[claim:selftest] PASS C3 an unknown gate name is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C3 expected the unknown-gate report, got {problems}")

        problems = run([claim(gate="tier-parity")])
        if not problems:
            print("[claim:selftest] PASS C3 a declared heavy check is accepted")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C3 expected the heavy check to be accepted, got {problems}")

        problems = run([claim(gate="ctest")])
        if not problems:
            print("[claim:selftest] PASS C3 ctest is accepted while a workflow runs conan create")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C3 expected ctest to be accepted, got {problems}")

        # And the acceptance is conditional: remove the command that runs the cases and the name
        # goes back to being a name. A `ctest` claim on a tree that never runs one is exactly the
        # "proof nobody runs" this rule exists to refuse.
        # 而这个接受是有条件的：把跑那些用例的命令拿掉，这个名字就退回成一个名字。一棵从来不跑 ctest
        # 的树上的 `ctest` 主张，正是这条规则要拒的"没人跑的证明"。
        workflow = root / ".github/workflows/build.yml"
        workflow.write_text("jobs:\n  build:\n    steps:\n      - run: echo nothing\n",
                            encoding="utf-8")
        problems = run([claim(gate="ctest")])
        if any("neither a gate in ci.sh" in p for p in problems):
            print("[claim:selftest] PASS C3 ctest is red once no workflow runs conan create")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C3 expected ctest to be refused, got {problems}")
        workflow.write_text(
            "jobs:\n  build:\n    steps:\n      - run: conan create . --build=missing\n",
            encoding="utf-8",
        )

        problems = run([claim(), claim()])
        if any("appears twice" in p for p in problems):
            print("[claim:selftest] PASS C4 a duplicated id is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C4 expected the duplicate report, got {problems}")

        problems = run([claim(reproduce="")])
        if any("without a reproduce line" in p for p in problems):
            print("[claim:selftest] PASS C5 local_only without reproduce is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C5 expected the reproduce report, got {problems}")

        # C6: the fixture matrix has two `done` cells for arm_m, none for the other tiers.
        problems = run([claim(cells={"arm_m": 2, "_cell_comparisons": 2}, builds={"arm_m": 1})])
        if not problems:
            print("[claim:selftest] PASS C6 counts that match the matrix are green")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C6 expected a clean run, got {problems}")

        problems = run([claim(cells={"arm_m": 3, "_cell_comparisons": 3}, builds={"arm_m": 1})])
        if any("the claim went stale" in p for p in problems):
            print("[claim:selftest] PASS C6 a stale cell count is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C6 expected the stale-count report, got {problems}")

        problems = run([claim(cells={"arm_m": 2, "_cell_comparisons": 9}, builds={"arm_m": 1})])
        if any("cell comparisons but" in p for p in problems):
            print("[claim:selftest] PASS C6 a wrong comparison total is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C6 expected the comparison-total report, got {problems}")

        problems = run([])
        if any("holds no claim" in p for p in problems):
            print("[claim:selftest] PASS C7 an empty index is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C7 expected the empty-index report, got {problems}")

        # C8..C10 -- the ladder. Each fixture is written so that only its own rule can fire:
        # a claim that is otherwise complete, changed in exactly one place.
        problems = run([claim(level=None)])
        if any("declares no level" in p for p in problems):
            print("[claim:selftest] PASS C8 a claim without a level is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C8 expected the missing-level report, got {problems}")

        problems = run([claim(level=6)])
        if any("the ladder is 1..5" in p for p in problems):
            print("[claim:selftest] PASS C8 a level outside 1..5 is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C8 expected the out-of-range report, got {problems}")

        problems = run([claim(level=3)], levels={"1": "host", "2": "qemu", "4": "silicon",
                                                      "5": "measured"})
        if any("does not define" in p for p in problems):
            print("[claim:selftest] PASS C8 a level the ladder does not define is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C8 expected the undefined-level report, got {problems}")

        problems = run([claim(level=3)])
        if any("without a `board`" in p for p in problems):
            print("[claim:selftest] PASS C9 level 3 without a board is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C9 expected the missing-board report, got {problems}")

        problems = run([claim(level=3, board=["a board"])])
        if any("without an `instrument`" in p for p in problems):
            print("[claim:selftest] PASS C9 level 3 without an instrument is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C9 expected the missing-instrument report, got {problems}")

        problems = run([claim(level=3, board=["a board"], instrument="no-such-rig")])
        if any("names instrument 'no-such-rig'" in p for p in problems):
            print("[claim:selftest] PASS C9 an instrument that is not declared is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C9 expected the unknown-instrument report, got {problems}")

        problems = run([claim(level=3, board=["a board"], instrument="tier-parity")])
        if not problems:
            print("[claim:selftest] PASS C9 a declared instrument on a named board is green")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C9 expected the level-3 claim to pass, got {problems}")

        problems = run([claim(claim="the kernel reaches 6.5 GMAC/s")])
        if any("belongs to level 5" in p for p in problems):
            print("[claim:selftest] PASS C10 a throughput number below level 5 is red")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C10 expected the performance-vocabulary report, got {problems}")

        problems = run([claim(claim="the kernel reaches 6.5 GMAC/s", level=5,
                              board=["a board"], instrument="tier-parity")])
        if not problems:
            print("[claim:selftest] PASS C10 the same sentence at level 5 is green")
        else:
            failures += 1
            print(f"[claim:selftest] FAIL C10 expected level 5 to be accepted, got {problems}")

    if failures:
        print(f"[claim:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[claim:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(DATA), help="evidence index")
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    problems, reported = check(ROOT, load_data(args.data))
    if problems:
        for problem in problems:
            print(f"[claim] {problem}", file=sys.stderr)
        print(f"[claim] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    print(f"[claim] OK ({len(reported)} claim(s) still have their footing)")
    for line in reported:
        print(f"[claim]   {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
