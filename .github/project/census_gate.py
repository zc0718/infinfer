#!/usr/bin/env python3
"""The kernel census: every legal (kernel, dtype, quant, tier) cell declared in
`src/kernel/matrix.yml` must name at least one test case in
`.github/project/census.json`.

**Why this gate exists.** A matrix that lists combinations is a claim; a census
that names the test pinning each cell turns the claim into something a machine
can check. The reference defect this repository was derived from had the opposite
property -- a platform table that said "supported" everywhere while no test named
anything -- which is why PLAN P1.2 makes the two files mutually accountable:

  R1 matrix.yml parses, declares `schema: 1`, and has a non-empty `kernels` map.
  R2 every kernel declares tflite / onnx / dtype_quant / tiers / grad, and every
     token comes from the closed sets at the top of this file.
  R2a a `tiers` entry is a status token (a kernel-level claim: it applies to every
     declared pair) or a mapping from `dtype/quant` to a status token (a claim
     about that pair only). The second form exists because a tier can be real for
     one pair and absent for another -- arm_m is a DSP dot product, so int8 has
     one and fp32 has no FPU on the Cortex-M profile (gaps G-48/G-51).
  R2b a per-pair mapping states exactly the kernel's declared pairs: a key that is
     not a declared pair is red (a typo must not silently become a different
     claim) and a declared pair left out is red (silence is not a status, or the
     difference between "we have it" and "we do not" would be an omission).
  R3 a kernel does not declare the same (dtype, quant) pair twice.
  R4 an ONNX op claimed by more than one row (kernel or composed) must carry
     `where` on every claiming entry (ONNX reuses `Conv` for conv and dwconv; see
     PLAN §3.7).
  R5 every cell whose tier is `done` has a census key with a test name; every
       census key is a matrix cell. Cells whose tier is `todo` are *pending*,
       not red -- a red cell has to mean "we claim this and cannot prove it", not
       "we have not written this tier yet" (that is PLAN P2.2's work list, and a
       permanently red gate stops being read). Cells whose tier is `na` are
       *decided*, not pending: `todo` is work nobody has done, `na` is a written
       decision that this tier is not a code tier for this kernel (for example
       `autovec`, which is the same bodies built with vectorising flags and is
       proven by `isa_gate.py` instead). Reporting both as pending would let a
       decision look like a backlog, and a backlog look like a decision.
  R6 a census entry is a non-empty list of non-empty test names; a declared cell
     with `[]` is "declared but unproven" and is red, not absent.
  R7 `composed` rows are operators the graph layer assembles from kernels: they
     declare tflite / onnx / uses / kat, every `uses` names an existing kernel,
     and no name appears in both sections (a convolution that claims to be a
     kernel body is exactly the defect this section exists to prevent). A row
     that declares `output: index` produces **metadata about a tensor** rather
     than a value computed from one, so it assembles nothing and may name no
     kernel -- the reason such an operator exists at all is that the kernel
     contract deliberately does not carry shapes. `output: view` is the second
     no-composition token: the row produces **the same tensor under another
     shape**, so it moves no bytes and needs no body either. The exemption is
     the declared field, not an empty list: any other row with `uses: []` is
     still red.
  R8 every test name in a census entry is a real GTest id in `test_package/test/`
     (`Suite/Name`, parsed from `TEST`/`TEST_F`/`TEST_P`). R5 only asked whether a
     cell had a name; this asks whether the name is real. When the rule was added
     (gaps G-70) 20 of the 36 entries named tests that did not exist: the cells
     were implemented, but the index pointed at nothing, so "which test proves
     this cell" had no answer -- and a rename could have produced that state with
     every other gate green.
  R9 `grad` is a claim with consequences: `no-grad` needs a written `grad_why`
     (otherwise it is indistinguishable from `todo`), `done` needs a `grad_tests`
     list naming tests that exist, and `grad_tests` on a non-`done` row is red
     (a test named for an unfinished claim is decoration).
  R13 the ONNX importer's vocabulary and the matrix's `onnx:` claims must name
     each other (gaps G-104): R13a a kernel claims an op the importer neither
     translates nor defers, R13b a deferral that outlives the work or carries no
     reason, R13c an importer target that the frozen blob tables do not have.
     The importer's tables are hand-written, so "what it accepts is what the
     matrix declares" is an assumption until something checks it.
  R14 `grad` is a claim on the composed surface too (gaps G-169): a composed row
     declares `todo` / `done` / `no-grad` under exactly R9's consequences. The
     column existed on `kernels` only, so eleven operators -- `conv2d`, `lstm`,
     `softmax`, every one a place where a gradient would be claimed first -- were
     outside INV-9's reach: "every kernel that does not provide a gradient is
     marked `no-grad` in the matrix" was true and said nothing about them. The
     difference is not cosmetic. A composed operator's derivative is not implied
     by its parts (max-pool's backward needs an index the forward does not emit),
     so leaving the cell empty reads as "no decision" while the operator surface
     is half the library.

  R15 a composed operator's declared pairs are cells too, and they must name their judge
     (gaps G-454, PLAN P4.11 ①). Until this rule existed, "which test judges `attention`"
     had no machine-checkable answer: `dtype_quant` on a composed row was a declaration
     with nothing on the other end, so the sentence "eighteen operators declare the dtypes
     they serve" was true and unbacked in the same breath. The judge may be a GTest id or
     `chain:<id>`, and the chain has to exist in `run_kat.py`'s table -- a composed cell is
     proven by a host test or by a target chain, and either way the name is checked. A pair
     whose judge genuinely does not exist yet goes in the row's `census_na` **with a
     reason**, which makes it pending rather than green: `pad` at one byte is the live
     example -- the kernel body is exercised by `Int8Requant`, but no *graph-level* test
     drives a pad node at that width, and the composed cell asks about the operator surface.

**What this gate cannot know yet.** It checks that the named test is *written*, not that it is
*green* or that it really compares the tier against the reference -- that is what running the
suite (and the parity harness, PLAN P1.1) is for. The gap is stated here so nobody mistakes a
green census for a green kernel.

Usage:

    python3 .github/project/census_gate.py                    # check
    python3 .github/project/census_gate.py --strict           # pending cells are red too
    python3 .github/project/census_gate.py --emit-census      # print the skeleton
    python3 .github/project/census_gate.py --emit-parity CELL # print a parity stub
    python3 .github/project/census_gate.py --selftest         # prove each rule fails
"""

import argparse
import itertools
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "src" / "kernel" / "matrix.yml"
CENSUS = Path(__file__).resolve().with_name("census.json")

DTYPES = ("fp32", "int8", "int16", "u8", "i32", "fp16", "bf16")
#: The quantisation readings a matrix row may name. `group` arrived with the four-bit decoder
#: (B-4) and was missing here for one round: `registry_gate.py` had learned the token (it needs it
#: to emit `INFR_QUANT_PER_GROUP`) while this list had not, so the two gates disagreed about the
#: same vocabulary -- and the matrix row was written `tensor` to satisfy the older list while the
#: registry row said per-group. One vocabulary, named once per gate that has to spell it.
#:
#: 矩阵行可以点名的量化读法。`group` 随四位解码器（B-4）一起来的，在这里缺席了一轮：
#: `registry_gate.py` 已经学会这个记号（它要用它发出 `INFR_QUANT_PER_GROUP`），而这个列表还没
#: 学会，于是两道门禁对同一份词汇各说各话——矩阵行为了迁就旧列表写成 `tensor`，注册行却写着
#: 逐组。一份词汇，每个必须拼它的门禁各写一次。
QUANTS = ("none", "tensor", "channel", "group")
# The order mirrors infr_tier in include/infinfer/kernel/kernel.h, so a row and the enum
# read the same way. A tier token the header does not define is not a legal claim.
TIERS = ("scalar", "autovec", "x86", "arm_neon", "arm_m", "rvv", "vendor")
STATUSES = ("todo", "done", "na")
GRADS = ("todo", "done", "no-grad")
KERNEL_FIELDS = ("tflite", "onnx", "dtype_quant", "tiers", "grad")
# `grad` is on this list for the same reason it is on the kernel one -- see R14.
COMPOSED_FIELDS = ("tflite", "onnx", "uses", "kat", "grad")


def load_yaml(path):
    """Parse a YAML file, turning a missing PyYAML into one actionable line."""
    try:
        import yaml
    except ImportError:
        raise SystemExit("census: PyYAML is required (`pip install pyyaml`)")
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"census: cannot read {path}: {exc}")
    except yaml.YAMLError as exc:
        raise SystemExit(f"census: {path} is not valid YAML: {exc}")


def collect_onnx_claims(name, entry, claims, problems, section):
    """Record one row's ONNX claims so R4 can look at them across sections."""
    ops = entry.get("onnx")
    for op in ops if isinstance(ops, list) else []:
        if not isinstance(op, dict) or "op" not in op:
            problems.append(f"matrix: {section} '{name}' onnx entries must carry an op name")
            continue
        claims.setdefault(op["op"], []).append((name, op))


def check_onnx_claims(claims, problems):
    """R4: an ONNX op with more than one claimant needs `where` on every claim."""
    for op, claimants in sorted(claims.items()):
        if len(claimants) < 2:
            continue
        owners = ", ".join(name for name, _ in claimants)
        for name, entry in claimants:
            if not str(entry.get("where", "")).strip():
                problems.append(
                    f"matrix: ONNX op '{op}' is claimed by {owners}; row '{name}' must carry a non-empty 'where'"
                )


def check_composed(composed, kernel_names, claims, problems):
    """R7: composed operators must be assembled from kernels that exist."""
    if composed is None:
        return
    if not isinstance(composed, dict):
        problems.append("matrix: composed must be a mapping")
        return
    for name, entry in sorted(composed.items()):
        if name in kernel_names:
            problems.append(
                f"matrix: '{name}' is declared as both a kernel and a composed operator; "
                "only one of them can be the truth"
            )
        if not isinstance(entry, dict):
            problems.append(f"matrix: composed '{name}' must be a mapping")
            continue
        missing = [field for field in COMPOSED_FIELDS if field not in entry]
        if missing:
            problems.append(f"matrix: composed '{name}' is missing {', '.join(missing)}")
            continue
        uses = entry["uses"]
        assembles_nothing = entry.get("output") in ("index", "view")
        if not isinstance(uses, list) or (not uses and not assembles_nothing):
            problems.append(
                f"matrix: composed '{name}' uses must be a non-empty list of kernel names "
                "(only a row declaring output: index or output: view may name none)"
            )
        elif uses:
            for used in uses:
                if used not in kernel_names:
                    problems.append(f"matrix: composed '{name}' uses '{used}', which is not a kernel in this file")
        if not str(entry["kat"]).strip():
            problems.append(f"matrix: composed '{name}' kat must be 'pending' or the KAT that judges it")
        check_grad(name, entry, problems, section="composed")
        collect_onnx_claims(name, entry, claims, problems, "composed")


def pair_key(dtype, quant):
    """The one spelling of a (dtype, quant) pair inside a `tiers` mapping."""
    return f"{dtype}/{quant}"


def resolve_tier(kernel, tier, spec, legal_pairs, problems):
    """R2a/R2b: turn one `tiers` entry into {pair_key: status}, or None when red.

    A status token is the original kernel-level claim and fans out to every
    declared pair. A mapping is a per-pair claim and has to name every declared
    pair, so the reader never has to guess whether an absent key means "todo" or
    was forgotten.
    """
    if isinstance(spec, str):
        if spec not in STATUSES:
            problems.append(f"matrix: kernel '{kernel}' tier '{tier}' has unknown status '{spec}'")
            return None
        return {pair_key(dtype, quant): spec for dtype, quant in legal_pairs}
    if not isinstance(spec, dict):
        problems.append(
            f"matrix: kernel '{kernel}' tier '{tier}' must be a status token or a (dtype, quant) mapping"
        )
        return None

    declared = {pair_key(dtype, quant) for dtype, quant in legal_pairs}
    resolved = {}
    for key, status in spec.items():
        if key not in declared:
            problems.append(
                f"matrix: kernel '{kernel}' tier '{tier}' names '{key}', which is not a declared pair of this kernel"
            )
            continue
        if status not in STATUSES:
            problems.append(
                f"matrix: kernel '{kernel}' tier '{tier}' names '{key}' with unknown status '{status}'"
            )
            continue
        resolved[key] = status

    missing = sorted(declared - set(resolved))
    if missing:
        problems.append(
            f"matrix: kernel '{kernel}' tier '{tier}' must state every declared (dtype, quant) pair; "
            f"missing {', '.join(missing)}"
        )
    return resolved if len(resolved) == len(declared) else None


def check_grad(name, entry, problems, section="kernel"):
    """R9/R14: `grad` is a claim, so it has to cost something.

    The field existed from the start and only R2 looked at it -- a token from a closed set. A
    token is not a decision, and the two ways this field can lie are opposite:

      R9a `no-grad` is a decision that the derivative is not part of this kernel's job (argmax
          has no unique one; requantisation needs a straight-through estimator, which is a
          graph-layer choice). Without a written reason it reads exactly like "nobody thought
          about it yet", which is what `todo` already means.
      R9b `done` is a claim that a gradient exists, so it must name the test that pins it. No
          kernel claims `done` today, which is the point of adding the rule now: the first
          gradient kernel (PLAN P6) meets the rule before it can be claimed, not after.
      R9c the reverse -- naming gradient tests on a row that does not claim `done` -- is red too,
          because a test listed for an unfinished claim is decoration, not evidence.

    R14 applies the same three consequences to a composed row, so `section` is the only thing
    that changes; the wording still names the row so the message says which surface is wrong.
    """
    grad = entry.get("grad")
    why = entry.get("grad_why")
    tests = entry.get("grad_tests")
    if "grad_why" in entry and not (isinstance(why, str) and why.strip()):
        problems.append(f"matrix: {section} '{name}' has a blank grad_why")
    if grad == "no-grad" and not (isinstance(why, str) and why.strip()):
        problems.append(
            f"matrix: {section} '{name}' claims grad: no-grad without a grad_why -- the difference "
            f"between 'not differentiable' and 'not considered' is the whole value of the token"
        )
    if grad == "done":
        if not isinstance(tests, list) or not [t for t in tests if isinstance(t, str) and t.strip()]:
            problems.append(
                f"matrix: {section} '{name}' claims grad: done without naming a grad test"
            )
    elif tests is not None:
        problems.append(
            f"matrix: {section} '{name}' lists grad_tests while grad is '{grad}' -- a test named "
            f"for an unfinished claim is decoration"
        )
    if grad == "todo":
        # R15: a TODO with no named scenario cannot be graded. The ruler this project pays rows with
        # is "how many named scenarios does this unlock", and `todo` is the one token that promises a
        # future payment -- so it has to say which scenario is waiting, or it is the same as `none`
        # with better manners.
        #
        # R15：没有点名场景的 TODO 无法被判分。本项目给行付款用的尺是"它解锁了几个具名场景"，而
        # `todo` 是唯一一个承诺**将来**付款的标记——所以它必须说出在等哪个场景，否则它就是措辞更好
        # 看的 `none`。
        unlock = entry.get("grad_unlocks")
        if not (isinstance(unlock, str) and unlock.strip()):
            problems.append(
                f"matrix: {section} '{name}' claims grad: todo without a grad_unlocks -- "
                f"which scenario is this row waiting for?"
            )


LANDING_GAP_STATES = ("paid", "pending", "conditional", "held", "refused")
# A roster id has to be readable on its own: the name a maintainer can search for, not a position in
# a plan that is not in this repository. `proven-family` means nothing to someone who opens `matrix.yml`
# without `workspace/`; `mobilenetv3-small` means the model.
LANDING_ID_RE = re.compile(r"^[a-z][a-z0-9-]{5,}$")
LANDING_ID_NUMBER = re.compile(r"^lm-?[0-9]+$", re.IGNORECASE)


def all_rows_in(data):
    """Every row name in the matrix, kernel and composed alike."""
    names = set()
    for section in ("kernels", "composed"):
        names.update((data.get(section) or {}).keys())
    return names


def _landing_ledger(root):
    """Read what `check_landing` judges against: the roster, the claims, the runnable chains, the queue.

    Split out so the self-test can hand the rules a ledger of its own instead of borrowing the real
    tree's -- otherwise every fixture would be green or red because of which models this repository
    happens to have proven, and the fixture would stop being about the rule.
    """
    import json as _json

    claims_path = Path(root) / ".github" / "project" / "claim-basis.json"
    roster_path = Path(root) / ".github" / "project" / "landing.json"
    kat_path = Path(root) / ".github" / "project" / "qa" / "kat" / "run_kat.py"
    claims = {}
    if claims_path.is_file():
        for entry in (_json.loads(claims_path.read_text(encoding="utf-8")).get("claims") or []):
            claims[entry.get("id")] = entry
    roster = []
    gaps = []
    models = []
    if roster_path.is_file():
        ledger = _json.loads(roster_path.read_text(encoding="utf-8"))
        models = [m for m in (ledger.get("models") or []) if isinstance(m, dict)]
        gaps = ledger.get("gaps") or []
    roster = [(m.get("id"), m.get("status")) for m in models]
    chains = set()
    if kat_path.is_file():
        text = kat_path.read_text(encoding="utf-8")
        block = text.split("CHAIN_IDS = {", 1)
        if len(block) == 2:
            for name, _ident in re.findall(r'"([a-z0-9_]+)":\s*"([a-z0-9_]+)"', block[1].split("\n}", 1)[0]):
                chains.add(_ident)
    return {"claims": claims, "roster": roster, "models": models, "chains": chains, "gaps": gaps}


def check_landing(data, root, problems, ledger=None):
    """R16: every row says **which top-level model it is for**, and the roster has teeth.

    The matrix answers "can it be translated", "at which tiers" and "is it differentiable". It did
    not answer "which application model is this row for", and that is the shape a library grows into
    when rows are added faster than the models that need them. `landing` is that sixth face.

      R16a a row with no landing entries must say **why** (`landing_why`). "Nobody thought about it"
          and "thought about it, no model needs it" have to be distinguishable -- the same reason
          R9a exists for `grad`.
      R16b `status: proven` must name a claim that exists in `claim-basis.json` **and** one kind of
          evidence that can actually run: a KAT chain `run_kat.py` can build, a `proof` script
          `ci.sh` runs, or a `unit` case ctest compiles. When the claim lists its own chains, the
          named one has to be among them. A name is not evidence (R9b's rule, one face over).
      R16c the roster's own status has to agree with the matrix: a model listed as `proven` must be
          claimed by at least one `proven` row, and one listed as `planned` must be named by at least
          one `planned` row. This is the rule with teeth: without it the roster is decoration -- in
          both directions, since a `planned` entry nothing waits for is the same lie as a `proven`
          one nothing proves.
      R16d the gap queue (`landing.json`'s `gaps`) is an **order**, not a list, and the row has to
          be able to read it back. Only `pending` items carry a rank; ranks are unique and contiguous
          from 1; a `pending` or `conditional` gap that names a row must be named by that same row's
          landing entry in turn -- which is the whole acceptance criterion of "this row is ranked for
          that model", made machine-checked instead of prose. A `paid` gap needs a receipt
          (`paid_by`), every other state needs a reason: "nobody owns it" is the one answer this
          file does not accept.

    R16a/R16b/R16c 存在的理由：矩阵的前五个面答的是"能不能翻译/在哪些档位/可不可微"，没有一个答"这一行
    为哪个顶层模型而存在"。`landing` 就是那第六个面。R16a 让"没想过"与"想过但没有模型"可区分；R16b 让
    "proven"必须有可跑的链与存在的 claim 作证；R16c 防止名册变成装饰。R16d 让 §7.6 的重排不是一段散文：
    只有 `pending` 带名次且从 1 连续，队列里有行号的缺口必须被那一行反过来点名，`paid` 要收据、其余要
    理由——否则"排第几"就退化成一张谁都能改的清单。
    """
    if ledger is None:
        ledger = _landing_ledger(root)
    claims = ledger.get("claims") or {}
    roster = ledger.get("roster") or []
    chains = ledger.get("chains") or set()
    gaps = ledger.get("gaps") or []
    models = [m for m in (ledger.get("models") or []) if isinstance(m, dict)]
    if models:
        # One source: the roster's ids and statuses come from the model records themselves, so a
        # caller cannot pass a shorthand list and skip the provenance rules by omission.
        # 只有一个来源：名册的 id 与状态取自模型记录本身，于是调用方无法用一份简写列表、靠遗漏跳过
        # 溯源规则。
        roster = [(m.get("id"), m.get("status")) for m in models]

    referenced = set()
    planned_referenced = set()
    gap_by_id = {}
    for gap in gaps:
        if not isinstance(gap, dict):
            problems.append("landing: a gap entry is not a mapping")
            continue
        gap_id = gap.get("id")
        if not isinstance(gap_id, str) or not gap_id.strip():
            problems.append("landing: a gap entry has no id -- a gap nobody can name cannot be ranked")
            continue
        if gap_id in gap_by_id:
            problems.append(f"landing: gap '{gap_id}' is declared twice")
            continue
        gap_by_id[gap_id] = gap
    # Which (row, model, gap) triples the matrix itself names. Collected in its own pass because
    # the row loop below `continue`s out of `planned` entries before the claim checks, and a
    # reference can sit on either status.
    # 矩阵自己点名了哪些 (行, 模型, 缺口)：单独一趟收集，因为下面的行循环在 claim 校验前就从
    # `planned` 分支 `continue` 了，而引用可以挂在两种状态上。
    named_gaps = set()
    for section in ("kernels", "composed"):
        for name, entry in sorted((data.get(section) or {}).items()):
            if not isinstance(entry, dict):
                continue
            for item in entry.get("landing") or []:
                if isinstance(item, dict) and item.get("gap") is not None:
                    named_gaps.add((name, item.get("model"), item.get("gap")))
    for section in ("kernels", "composed"):
        for name, entry in sorted((data.get(section) or {}).items()):
            if not isinstance(entry, dict):
                continue
            landing = entry.get("landing")
            why = entry.get("landing_why")
            if not landing:
                if not (isinstance(why, str) and why.strip()):
                    problems.append(
                        f"matrix: {section} '{name}' has no landing and no landing_why -- "
                        f"which top-level model is this row for?"
                    )
                continue
            if not isinstance(landing, list):
                problems.append(f"matrix: {section} '{name}' has a landing that is not a list")
                continue
            for item in landing:
                if not isinstance(item, dict):
                    problems.append(f"matrix: {section} '{name}' has a landing entry that is not a mapping")
                    continue
                status = item.get("status")
                model = item.get("model")
                if model not in [m for m, _s in roster]:
                    problems.append(
                        f"matrix: {section} '{name}' lands on '{model}', which is not in the roster "
                        f"(.github/project/landing.json)"
                    )
                if status not in ("proven", "planned"):
                    problems.append(
                        f"matrix: {section} '{name}' lands on '{model}' with status '{status}' -- "
                        f"the two answers are `proven` and `planned`"
                    )
                gap_id = item.get("gap")
                if gap_id is not None:
                    gap = gap_by_id.get(gap_id)
                    if gap is None:
                        problems.append(
                            f"matrix: {section} '{name}' points at gap '{gap_id}', which is not in "
                            f"landing.json's gap queue"
                        )
                    else:
                        if gap.get("model") != model:
                            problems.append(
                                f"matrix: {section} '{name}' lands on '{model}' and names gap "
                                f"'{gap_id}', which is about '{gap.get('model')}'"
                            )
                        own_row = gap.get("row")
                        if own_row is not None and own_row != name:
                            problems.append(
                                f"matrix: {section} '{name}' names gap '{gap_id}', which belongs to "
                                f"row '{own_row}' -- a row cannot borrow another row's rank"
                            )
                if status == "planned":
                    planned_referenced.add(model)
                    continue
                referenced.add(model)
                claim = item.get("claim")
                kat = item.get("kat")
                proof = item.get("proof")
                unit = item.get("unit")
                if claim not in claims:
                    problems.append(
                        f"matrix: {section} '{name}' claims `proven` on '{model}' through claim "
                        f"'{claim}', which does not exist in claim-basis.json"
                    )
                    continue
                if kat is None and proof is None and unit is None:
                    problems.append(
                        f"matrix: {section} '{name}' claims `proven` on '{model}' with neither a `kat` "
                        f"chain nor a `proof` script nor a `unit` case -- a name is not evidence"
                    )
                    continue
                if unit is not None:
                    # The third kind, and the reason it exists: when the oracle **cannot** be ONNX
                    # Runtime -- ONNX `LSTM` is deferred by design and a decoder's operators are
                    # not ONNX operators at all -- the honest evidence is a **ctest case that runs
                    # a committed fixture**, which `conan create` runs on every platform this tree
                    # ships to. It is written `<path under test/unit>::<Suite.Case>` and both halves
                    # are checked: the file has to exist where ctest globs (`test/unit/*.cpp`) and
                    # the case has to appear in it as `TEST(Suite, Case)`. A case nobody compiles is
                    # the same lie as a proof nobody runs.
                    #
                    # 第三种证据，它存在的理由：当裁判**不可能**是 ONNX Runtime 时——ONNX 的 `LSTM`
                    # 按设计 defer、解码器的算子根本不是 ONNX 算子——诚实的证据是**一条跑已提交夹具的
                    # ctest 用例**，而 `conan create` 在每块目标板上都会跑它。写法是
                    # `<test/unit 下的路径>::<Suite.Case>`，两半都查：文件必须在 ctest 收的目录里
                    # （`test/unit/*.cpp`），用例必须以 `TEST(Suite, Case)` 出现在其中。一个没人编译的
                    # 用例，与一个没人跑的证明是同一种谎。
                    where, _, case = str(unit).partition("::")
                    source = Path(root) / where
                    suite, _, case_name = case.partition(".")
                    if not where.endswith(".cpp") or "test/unit/" not in where.replace("\\", "/"):
                        problems.append(
                            f"matrix: {section} '{name}' cites unit '{unit}', which is not a "
                            f"`test_package/test/unit/*.cpp` file -- ctest would not compile it"
                        )
                        continue
                    if not (source.is_file()):
                        problems.append(
                            f"matrix: {section} '{name}' cites unit '{unit}', whose file is not in "
                            f"this tree"
                        )
                        continue
                    if not suite or not case_name:
                        problems.append(
                            f"matrix: {section} '{name}' cites unit '{unit}', which does not name a "
                            f"case -- write `<path>::<Suite.Case>`"
                        )
                        continue
                    text = source.read_text(encoding="utf-8", errors="replace")
                    if f"TEST({suite}, {case_name})" not in text:
                        problems.append(
                            f"matrix: {section} '{name}' cites unit '{unit}', but {where} has no "
                            f"`TEST({suite}, {case_name})` -- a case name nobody compiles proves nothing"
                        )
                        continue
                if proof is not None:
                    # A proof is a **script in this tree that ci.sh runs**. Both halves matter: a
                    # file nobody runs is a transcript, and a command nobody committed is a note.
                    # 证明是**本树里一个 ci.sh 会跑的脚本**。两半都要：没人跑的文件是记录，没提交的命令
                    # 是便条。
                    script = Path(root) / str(proof)
                    ci = Path(root) / ".github" / "project" / "ci.sh"
                    if not script.is_file():
                        problems.append(
                            f"matrix: {section} '{name}' cites proof '{proof}', which is not a file "
                            f"in this tree"
                        )
                        continue
                    run = ci.is_file() and script.name in ci.read_text(encoding="utf-8")
                    if not run:
                        problems.append(
                            f"matrix: {section} '{name}' cites proof '{proof}', which ci.sh does not "
                            f"run -- a proof nobody runs is a transcript"
                        )
                        continue
                if kat is not None and kat not in chains:
                    problems.append(
                        f"matrix: {section} '{name}' claims `proven` on '{model}' through chain "
                        f"'{kat}', which run_kat.py cannot run"
                    )
                    continue
                own = (claims.get(claim) or {}).get("chains")
                if own and kat is not None and kat not in own:
                    problems.append(
                        f"matrix: {section} '{name}' cites chain '{kat}' for claim '{claim}', which "
                        f"lists its own chains and that one is not among them"
                    )
    for model, status in roster:
        if status == "proven" and model not in referenced:
            problems.append(
                f"landing: roster model '{model}' is listed as `proven` but no row claims it -- "
                f"a roster nobody proves is decoration"
            )
        if status == "planned" and model not in planned_referenced:
            problems.append(
                f"landing: roster model '{model}' is listed as `planned` and no row names it -- "
                f"a roster entry nothing waits for is decoration too"
            )

    # R16e: a roster entry has to say **why it is registered** and **where the shape was read
    # from**. "We heard of this family" and "we read its published architecture" are different
    # claims, and without the second one `planned` is indistinguishable from a wish -- the same
    # distinction R16a draws for rows and R9a draws for `grad`.
    # R16e：名册条目必须说清**为什么登记它**与**形状是从哪里读来的**。"听说过这个族"与"读过它的公开
    # 架构"是两个不同的主张，没有后者，`planned` 与愿望无从区分——与 R16a 对行、R9a 对 `grad` 同一个
    # 区分。
    for model in models:
        model_id = model.get("id")
        if not (isinstance(model.get("why"), str) and model.get("why").strip()):
            problems.append(
                f"landing: roster model '{model_id}' carries no `why` -- what would make it proven, "
                f"and why is it registered before that?"
            )
        sources = model.get("sources")
        if not (
            isinstance(sources, list)
            and sources
            and all(isinstance(s, str) and s.strip() for s in sources)
        ):
            problems.append(
                f"landing: roster model '{model_id}' carries no `sources` -- a shape read from "
                f"nowhere is a shape somebody imagined"
            )

    # R16g: the id itself has to be readable in the file that uses it. A numbering scheme is only
    # legible to whoever holds the plan that defined it, and that plan is not in this tree -- so
    # every landing entry in `matrix.yml` would point at a name nobody can resolve.
    # R16g：id 本身必须在**用到它的文件里**就读得懂。编号体系只对拿着定义它的那份计划的人可读，而那份
    # 计划不在本仓库——于是 `matrix.yml` 里的每一条落点都指向一个没人能解析的名字。
    for model in models:
        model_id = model.get("id")
        # The number check comes first: `LM-1` fails the slug pattern too, and the specific reason
        # ("this is a plan-local number") is the one that tells a maintainer what to do about it.
        # 先查编号：`LM-1` 也过不了 slug 规则，而具体的理由（"这是计划内的编号"）才是能告诉维护者该
        # 怎么改的那一句。
        if isinstance(model_id, str) and LANDING_ID_NUMBER.match(model_id):
            problems.append(
                f"landing: roster id '{model_id}' is a plan-local number -- whoever reads matrix.yml "
                f"without the plan cannot tell which model this is"
            )
        elif not isinstance(model_id, str) or not LANDING_ID_RE.match(model_id):
            problems.append(
                f"landing: roster id '{model_id}' is not a readable slug -- lowercase, at least six "
                f"characters, hyphens allowed; the model's own name, so a reader of matrix.yml can "
                f"search for it"
            )

    # R16f: the pattern a model needs must be **loadable today**, or the debt must be a ranked gap.
    # This is the rule that answers "can this library accept that family as it stands", and it is
    # the reason a family cannot be registered with an operator nobody owns.
    # R16f：一个模型需要的算子必须**今天就能装**，否则欠账必须是一条带名次的缺口。这条规则回答
    # "本库现在能不能接这个族"，也是"登记一个没人拥有的算子"不可能通过的原因。
    row_names = set(all_rows_in(data))
    for model in models:
        model_id = model.get("id")
        pattern = model.get("pattern")
        if not (isinstance(pattern, list) and pattern):
            problems.append(
                f"landing: roster model '{model_id}' names no `pattern` -- the operator set its "
                f"architecture needs is the thing this rule can check"
            )
            continue
        for op in pattern:
            if not isinstance(op, str) or not op.strip():
                problems.append(f"landing: roster model '{model_id}' has an empty pattern entry")
                continue
            if op in row_names:
                continue
            gap = gap_by_id.get(op)
            if gap is not None and gap.get("state") == "pending":
                continue
            if gap is not None:
                problems.append(
                    f"landing: roster model '{model_id}' needs '{op}', and the gap that carries it "
                    f"is '{gap.get('state')}' -- only a pending gap can stand for a missing row"
                )
                continue
            problems.append(
                f"landing: roster model '{model_id}' needs '{op}', which is neither a row in the "
                f"matrix nor a pending gap -- the family cannot be loaded and nobody is paying"
            )

    # R16d: the queue. Every rule here exists because a ranked list decays into a wish list the
    # moment one of these stops being true.
    # R16d：队列。这里的每条规则都因为下面任何一条失效时，排名清单会退化成愿望清单。
    all_rows = all_rows_in(data)
    ranks = {}
    for gap_id, gap in sorted(gap_by_id.items()):
        state = gap.get("state")
        model = gap.get("model")
        row = gap.get("row")
        rank = gap.get("rank")
        if state not in LANDING_GAP_STATES:
            problems.append(
                f"landing: gap '{gap_id}' has state '{state}' -- the answers are "
                f"{', '.join(LANDING_GAP_STATES)}"
            )
            continue
        if row is not None and row not in all_rows:
            problems.append(f"landing: gap '{gap_id}' names row '{row}', which is not in the matrix")
        if model is not None and model not in [m for m, _s in roster]:
            problems.append(
                f"landing: gap '{gap_id}' names model '{model}', which is not in the roster -- "
                f"a gap chasing a model nobody registered is a note, not a target"
            )
        if state in ("pending", "conditional") and model is None:
            problems.append(
                f"landing: gap '{gap_id}' is '{state}' and names no model -- if no model is "
                f"waiting for it, the word is 'held' or 'refused', not '{state}'"
            )
        if state == "paid":
            receipt = gap.get("paid_by")
            if not (isinstance(receipt, str) and receipt.strip()):
                problems.append(
                    f"landing: gap '{gap_id}' says 'paid' and carries no receipt -- `paid` without "
                    f"`paid_by` is the same claim as `pending` with better manners"
                )
        elif not (isinstance(gap.get("why"), str) and gap.get("why").strip()):
            problems.append(
                f"landing: gap '{gap_id}' is '{state}' and carries no `why` -- nobody owns it"
            )
        if state == "pending":
            if not (isinstance(rank, int) and not isinstance(rank, bool) and rank >= 1):
                problems.append(
                    f"landing: gap '{gap_id}' is pending and holds no rank -- a queue entry "
                    f"without a position is an entry nobody agreed to do next"
                )
            elif rank in ranks:
                problems.append(
                    f"landing: gaps '{ranks[rank]}' and '{gap_id}' both hold rank {rank} -- "
                    f"two items at one position is not an order"
                )
            else:
                ranks[rank] = gap_id
        elif rank is not None:
            # A number is how an item silently becomes next: `conditional`/`held` must not carry
            # one, or the queue has an entry nobody counted as queued.
            # 名次是"某事悄悄变成下一个"的方式：`conditional`/`held` 不许带名次，否则队列里就有
            # 一个谁都没算进队的位置。
            problems.append(
                f"landing: gap '{gap_id}' is '{state}' and carries rank {rank} -- only a pending "
                f"gap holds a position in the queue"
            )
        if state in ("pending", "conditional") and row is not None:
            if (row, model, gap_id) not in named_gaps:
                problems.append(
                    f"landing: gap '{gap_id}' waits on row '{row}' and that row's landing does not "
                    f"name it -- the queue has to be readable from the row, not only from the ledger"
                )
    if ranks:
        holes = [n for n in range(1, max(ranks) + 1) if n not in ranks]
        if holes:
            problems.append(
                f"landing: the gap queue's ranks are {sorted(ranks)} -- rank {holes[0]} is missing, "
                f"and a hole is an item dropped without a record"
            )


def check_grad_evidence(data, tests, problems):
    """R9b, second half: a named gradient test has to exist.

    Same reasoning as R8 -- a name is not evidence. Kept separate from `check_grad` because only
    this half needs the parsed test ids, and `check_matrix` is also called by the emitters, which
    must work without reading the test tree.
    """
    for section in ("kernels", "composed"):
        for name, entry in sorted((data.get(section) or {}).items()):
            if not isinstance(entry, dict) or entry.get("grad") != "done":
                continue
            for test in entry.get("grad_tests") or []:
                if isinstance(test, str) and test.strip() and test not in tests:
                    kind = "kernel" if section == "kernels" else "composed"
                    problems.append(
                        f"matrix: {kind} '{name}' names grad test '{test}', which does not exist in "
                        f"test_package/test/"
                    )


def check_matrix(data):
    """R1-R4, R7.

    Returns (problems, cells, status_by_key, kernel_names): `cells` maps a kernel
    name to its declared (dtype, quant, tier) rows, and `status_by_key` maps a
    cell key to that tier's status so the census can tell "unproven claim" from
    "not built yet".
    """
    problems = []
    if not isinstance(data, dict):
        return ["matrix: root must be a mapping"], {}, {}, set()
    if data.get("schema") != 1:
        problems.append("matrix: schema must be 1")
    kernels = data.get("kernels")
    if not isinstance(kernels, dict) or not kernels:
        problems.append("matrix: kernels must be a non-empty mapping")
        return problems, {}, {}, set()

    claims = {}
    cells = {}
    status_by_key = {}
    for name, entry in sorted(kernels.items()):
        if not isinstance(entry, dict):
            problems.append(f"matrix: kernel '{name}' must be a mapping")
            continue
        missing = [field for field in KERNEL_FIELDS if field not in entry]
        if missing:
            problems.append(f"matrix: kernel '{name}' is missing {', '.join(missing)}")
            continue

        pairs = entry["dtype_quant"]
        seen = set()
        legal_pairs = []
        for pair in pairs if isinstance(pairs, list) else []:
            if not isinstance(pair, list) or len(pair) != 2:
                problems.append(f"matrix: kernel '{name}' dtype_quant entries must be [dtype, quant]")
                continue
            dtype, quant = pair
            if dtype not in DTYPES:
                problems.append(f"matrix: kernel '{name}' has unknown dtype token '{dtype}'")
                continue
            if quant not in QUANTS:
                problems.append(f"matrix: kernel '{name}' has unknown quant token '{quant}'")
                continue
            if (dtype, quant) in seen:
                problems.append(f"matrix: kernel '{name}' declares ({dtype}, {quant}) twice")
                continue
            seen.add((dtype, quant))
            legal_pairs.append((dtype, quant))
        if not legal_pairs:
            problems.append(f"matrix: kernel '{name}' declares no legal dtype_quant pair")
            continue

        tiers = entry["tiers"]
        if not isinstance(tiers, dict) or not tiers:
            problems.append(f"matrix: kernel '{name}' tiers must be a non-empty mapping")
            continue
        resolved_tiers = {}
        for tier, spec in sorted(tiers.items()):
            if tier not in TIERS:
                problems.append(f"matrix: kernel '{name}' has unknown tier '{tier}'")
                continue
            resolved = resolve_tier(name, tier, spec, legal_pairs, problems)
            if resolved is not None:
                resolved_tiers[tier] = resolved
        if entry["grad"] not in GRADS:
            problems.append(f"matrix: kernel '{name}' has unknown grad '{entry['grad']}'")
        check_grad(name, entry, problems)

        legal_tiers = [tier for tier in TIERS if tier in resolved_tiers]
        cells[name] = [(dtype, quant, tier) for (dtype, quant) in legal_pairs for tier in legal_tiers]
        for dtype, quant, tier in cells[name]:
            status_by_key[cell_key(name, dtype, quant, tier)] = resolved_tiers[tier][pair_key(dtype, quant)]

        collect_onnx_claims(name, entry, claims, problems, "kernel")

    check_onnx_claims(claims, problems)
    check_composed(data.get("composed"), set(kernels), claims, problems)
    check_onnx_claims(claims, problems)
    check_scalar_reference(status_by_key, problems)
    check_tier_chain_coverage(data, status_by_key, problems)
    return problems, cells, status_by_key, set(kernels)


# The tiers `.github/project/qa/kat/run_kat.py` builds a chain for. A `done` cell on one of them
# is supposed to be compared against the scalar row **on the target**; a cell the cell
# generator cannot express is never compared anywhere but on the host.
TIER_CHAIN_TIERS = ("arm_neon", "arm_m", "rvv")


def check_tier_chain_coverage(data, status_by_key, problems):
    """R11: a `done` cell on a chain tier must be derivable by `emit_k3_cells`.

    Why this rule exists: the generator keeps a hand-written `MODES` map from kernel name
    to the call/comparison shape k3 uses. A kernel added to `matrix.yml` and marked `done`
    on `rvv` is therefore *silently* absent from the on-target chain unless somebody also
    edits that map -- and `claim_gate`'s count check cannot see it either, because both
    sides of that check derive from the same filtered list. The result would be an
    `arm_neon`/`rvv` cell whose only evidence is a host test, presented as if it had
    cross-target evidence. `mul` was added exactly that way (gaps G-94).
    """
    prep = ROOT / ".github" / "project" / "qa" / "prep"
    if not (prep / "emit_k3_cells.py").is_file():
        problems.append(
            "R11: .github/project/qa/prep/emit_k3_cells.py is missing, so no vector-tier cell can "
            "be checked against the chain that is supposed to prove it"
        )
        return
    if str(prep) not in sys.path:
        sys.path.insert(0, str(prep))
    import emit_k3_cells  # noqa: E402  (path is set up above, on purpose)

    for tier in TIER_CHAIN_TIERS:
        derived = {(name, dtype, quant) for name, dtype, quant, _call, _cmp in emit_k3_cells.collect(data, tier)}
        for key, status in sorted(status_by_key.items()):
            kernel, dtype, quant, cell_tier = key.split("/")
            if cell_tier != tier or status != "done":
                continue
            if (kernel, dtype, quant) not in derived:
                problems.append(
                    f"matrix: '{key}' is done but the k3 cell generator cannot express it -- a "
                    f"kernel reaches the on-target parity chain only through "
                    f"emit_k3_cells.MODES, so this cell would never be compared off the host"
                )


def check_scalar_reference(status_by_key, problems):
    """R10 (PLAN `gate/ports`): a tier cell is only a cell if the scalar reference covers it.

    The parity story of this repository is "compare the tier against the scalar row on the same
    target" -- k3 does exactly that. A `done` cell in a vector/DSP tier whose scalar counterpart is
    not `done` has nothing to be compared with: the claim would rest on a reference that does not
    exist, and the chain would either skip it silently or fail for the wrong reason.
    """
    for key, status in sorted(status_by_key.items()):
        kernel, dtype, quant, tier = key.split("/")
        if tier == "scalar" or status != "done":
            continue
        reference = status_by_key.get(cell_key(kernel, dtype, quant, "scalar"))
        if reference != "done":
            problems.append(
                f"matrix: '{key}' is done but the scalar reference is '{reference}' -- a tier cell "
                f"with no reference has nothing to be parity-checked against"
            )


def check_blob_activation_table(problems, header_text=None, act_map=None):
    """R12: the blob format's frozen activation table must mirror `kernel.h`.

    `.github/project/qa/prep/blobfmt.py` freezes the activation codes on purpose: a blob already
    in the tree must keep its meaning even if somebody renumbers the enum. The price of
    freezing is a second copy, and a second copy drifts. It did: `mul` landed with
    hard-sigmoid in the header while the blob table still stopped at hard-swish, so the
    first generated MobileNetV3 blob died on `KeyError: 'hard_sigmoid'` (gaps G-96). The
    check is two-way -- a code the header declares and the table lacks, an extra code the
    table invents, and a code both have at different numbers are all red.
    """
    if header_text is None or act_map is None:
        prep = ROOT / ".github" / "project" / "qa" / "prep"
        header = ROOT / "include" / "infinfer" / "kernel" / "kernel.h"
        if not (prep / "blobfmt.py").is_file() or not header.is_file():
            problems.append(
                "R12: .github/project/qa/prep/blobfmt.py or include/infinfer/kernel/kernel.h is "
                "missing, so the blob's activation table cannot be checked against the header"
            )
            return
        if str(prep) not in sys.path:
            sys.path.insert(0, str(prep))
        import blobfmt  # noqa: E402  (path is set up above, on purpose)

        header_text = header.read_text(encoding="utf-8")
        act_map = blobfmt.ACT

    declared = {}
    for name, code in re.findall(r"INFR_ACT_([A-Z0-9_]+)\s*=\s*(\d+)", header_text):
        if name == "COUNT":
            continue
        declared[name.lower()] = int(code)
    if not declared:
        problems.append(
            "R12: no INFR_ACT_<NAME> = <n> rows found in the header, so this rule would pass "
            "by scanning nothing"
        )
        return
    if declared != dict(act_map):
        missing = sorted(set(declared) - set(act_map))
        extra = sorted(set(act_map) - set(declared))
        renumbered = sorted(name for name in set(declared) & set(act_map) if declared[name] != act_map[name])
        problems.append(
            f"R12: blobfmt.ACT and kernel.h disagree (missing {missing}, extra {extra}, "
            f"renumbered {renumbered}) -- the blob codes are frozen, but frozen does not mean "
            f"allowed to lag: a code the format does not know is a blob nobody can emit"
        )


def matrix_onnx_ops(data):
    """Every ONNX op the matrix claims, as `{op: [kernel, ...]}`.

    `composed` rows are included on purpose. R13a used to read `kernels` only, and seven
    composed rows were claiming ONNX ops the importer has never heard of -- `Pad`, `Slice`,
    `Transpose`, `Concat`, `Resize`, `Softmax`, `LayerNormalization`. Nothing was red, because
    the rule never looked, which is the same failure mode R13a exists to prevent one section up.
    A claim is a claim wherever the matrix writes it.

    `composed` 行是**故意**一起读的。R13a 原先只看 `kernels`，而七行 composed 一直在声称导入器
    从没听过的 ONNX 算子——`Pad`、`Slice`、`Transpose`、`Concat`、`Resize`、`Softmax`、
    `LayerNormalization`。当时什么都不红，因为规则根本没看；这与 R13a 存在的理由只隔一个 section。
    声称就是声称，矩阵写在哪儿都算。
    """
    ops = {}
    for section in ("kernels", "composed"):
        for name, entry in sorted((data.get(section) or {}).items()):
            for item in entry.get("onnx") or []:
                op = item.get("op") if isinstance(item, dict) else None
                if op:
                    ops.setdefault(op, []).append(name)
    return ops


class SkipVocabulary(Exception):
    """Raised when the importer vocabulary cannot be read on this host."""


def importer_tables():
    """The importer's vocabulary as plain data, so a fixture can stand in for it."""
    prep = ROOT / ".github" / "project" / "qa" / "prep"
    if str(prep) not in sys.path:
        sys.path.insert(0, str(prep))
    import blobfmt  # noqa: E402  (path is set up above, on purpose)
    try:
        import onnx_subset  # noqa: E402
    except ModuleNotFoundError as missing:
        # The vocabulary check is an enrichment, not one of the rules about this tree: it reads
        # a helper that needs numpy. On a host without it there is nothing to compare, so say so
        # and skip -- the same rule the ISA gate follows for a host without SSE2. A traceback
        # that names an import is not a finding about the repository.
        raise SkipVocabulary(f"onnx_subset needs {missing.name}, which this host does not have")

    return {
        "translated": (set(onnx_subset.NODE_OPS) | set(onnx_subset.PASSTHROUGH)
                       | set(onnx_subset.ACTIVATIONS)
                       | set(getattr(onnx_subset, "SPECIAL", set()))),
        "deferred": dict(onnx_subset.DEFERRED),
        "node_targets": set(onnx_subset.NODE_OPS.values()),
        "act_targets": set(onnx_subset.ACTIVATIONS.values()),
        "op_codes": set(blobfmt.OP),
        "act_codes": set(blobfmt.ACT),
    }


def matrix_tflite_ops(data):
    """Every `.tflite` op the matrix claims, as `{op: [kernel, ...]}`.

    The same rule as `matrix_onnx_ops`, on the second front end. It exists because R13 could only
    see one door: the matrix has claimed `RELU`, `QUANTIZE`, `SOFTMAX`, `CONCATENATION` and others
    on the `tflite:` side since the front end landed, and whether the importer serves them was
    nobody's question. A claim the only path from a model cannot honour is a claim that will be
    discovered by a user, not by this repository.

    与 `matrix_onnx_ops` 同一条规则，换第二扇门。它存在的理由正是 R13 原来看不见第二扇门：自从
    `.tflite` 前端落地，矩阵的 `tflite:` 一侧就一直声称着 `RELU`、`QUANTIZE`、`SOFTMAX`、
    `CONCATENATION` 等算子，而"导入器是否服务它们"不是任何人的问题。一条模型唯一的入口做不到的
    声称，最终会被使用者发现，而不是被本仓发现。
    """
    ops = {}
    for section in ("kernels", "composed"):
        for name, entry in sorted((data.get(section) or {}).items()):
            for op in entry.get("tflite") or []:
                if op:
                    ops.setdefault(str(op), []).append(name)
    return ops


def tflite_tables():
    """The `.tflite` importer's vocabulary as plain data, skipping when it cannot be read."""
    prep = ROOT / ".github" / "project" / "qa" / "prep"
    if str(prep) not in sys.path:
        sys.path.insert(0, str(prep))
    try:
        import blobfmt  # noqa: E402
        import tflite_subset  # noqa: E402  (path is set up above, on purpose)
    except ModuleNotFoundError as missing:
        raise SkipVocabulary(f"tflite_subset needs {missing.name}, which this host does not have")

    return {
        "translated": (set(tflite_subset.BUILTINS) | set(tflite_subset.PASSTHROUGH)
                       | set(getattr(tflite_subset, "FOLDED", set()))
                       | set(getattr(tflite_subset, "LOWERED", set()))
                       | set(getattr(tflite_subset, "SPECIAL", set()))),
        "deferred": dict(tflite_subset.DEFERRED),
        "node_targets": set(tflite_subset.BUILTINS.values()),
        "act_targets": set(tflite_subset.FUSED_ACTIVATIONS.values()),
        "op_codes": set(blobfmt.OP),
        "act_codes": set(blobfmt.ACT),
    }


# Every `.tflite` op the matrix claims and the importer does not serve yet, with what removes the
# entry. The gate is a ratchet, not a waiver: an unserved claim that is not listed here is red, a
# listed op that becomes served is red (a debt that outlives the work reads as current), and a
# listed op nobody claims any more is red too. Each entry is either "translate: ..." with the asset
# that makes it cheap, or "not served: ..." with the reason -- and "not served" is a decision, not
# a backlog item.
#
# 矩阵声称、而导入器还不服务的每个 `.tflite` 算子，以及"什么能消掉这一条"。这道门是**棘轮**不是
# 豁免：没列在这里的未服务声称是红的，列着却已经服务了也是红的（活过头的欠条读起来像现状），列着
# 却没人再声称了同样红。每条要么是"translate: ..."并点明让它变便宜的那个既有资产，要么是
# "not served: ..."并给出理由——而"不服务"是裁定，不是待办。
TFLITE_CLAIM_PLAN = {
    "QUANTIZE": "not served: the blob is a typed graph, so a conversion node has no dtype to convert "
                "into; a model whose boundary is fp32 runs on the fp32 path instead",
    "DEQUANTIZE": "not served: the same reason as QUANTIZE, seen from the other direction",
    "SUM": "not served: the blob has no reduction op -- `sum` is a kernel a composed row can use, "
           "not a node the format can express",
    "REDUCE_MAX": "not served for the same reason as SUM: kernel `max` really *is* a reduction (its "
                  "matrix note says it returns the value and not the index), but the blob has no "
                  "reduction node, so no `.tflite` graph carrying REDUCE_MAX can be emitted today",
}


def check_tflite_vocabulary(problems, data=None, tables=None, plan=None):
    """R13d: the `.tflite` importer's vocabulary and the matrix's `tflite:` claims must name each
    other.

    Three failures, the same three the ONNX half checks: a claim the importer neither translates
    nor defers, a deferral that outlives the work or carries no reason, and a target the frozen
    blob tables do not contain. The third is what turns "the importer is optimistic" into "the
    importer would emit a blob nobody can execute", which is the only one of the three that would
    fail at run time rather than at import time.

    R13d 三条失败与 ONNX 那半边同构：声称了但既不翻译也不登记的、登记了却早已做完或没有理由的、
    以及映射到冻结 blob 表里不存在的目标的。第三条把"导入器过于乐观"变成"导入器会产出没人能执行的
    blob"——三者中唯一会在运行期而不是导入期暴露的。
    """
    if data is None or tables is None:
        prep = ROOT / ".github" / "project" / "qa" / "prep"
        if not (prep / "tflite_subset.py").is_file() or not MATRIX.is_file():
            problems.append(
                "R13d: .github/project/qa/prep/tflite_subset.py or src/kernel/matrix.yml is "
                "missing, so the .tflite importer's vocabulary cannot be checked against the matrix"
            )
            return
        data = load_yaml(MATRIX)
        try:
            tables = tflite_tables()
        except SkipVocabulary as reason:
            print(f"[census] .tflite importer vocabulary: skipped -- {reason}")
            return

    claims = matrix_tflite_ops(data)
    if not claims:
        problems.append(
            "R13d: the matrix claims no .tflite op at all, so this rule would pass by scanning "
            "nothing -- R13a is red for the same reason on the other front end"
        )
        return

    translated = tables["translated"]
    deferred = tables["deferred"]
    plan = TFLITE_CLAIM_PLAN if plan is None else plan
    for op, kernels in sorted(claims.items()):
        if op in translated or op in deferred:
            continue
        plan_entry = plan.get(op)
        if plan_entry is None:
            problems.append(
                f"R13d: {', '.join(kernels)} claims .tflite '{op}', which the importer neither "
                f"translates nor defers -- the matrix says we serve it and the only path from a "
                f".tflite model into this library cannot; translate it, say why in "
                f"tflite_subset.DEFERRED, or record it in census_gate.TFLITE_CLAIM_PLAN"
            )
        elif not plan_entry.strip():
            problems.append(
                f"R13d: TFLITE_CLAIM_PLAN['{op}'] has no reason, which is how a plan becomes "
                f"folklore"
            )
    # The ratchet's other two teeth: an entry that is now served, and an entry nobody claims.
    for op in sorted(plan):
        if op in translated:
            problems.append(
                f"R13d: TFLITE_CLAIM_PLAN still lists '{op}', which the importer now translates "
                f"-- remove the entry, because a debt that outlives the work reads as current"
            )
        elif op not in claims:
            problems.append(
                f"R13d: TFLITE_CLAIM_PLAN lists '{op}', which no matrix row claims any more -- the "
                f"entry describes a hole that is not there"
            )
    for op in sorted(deferred):
        if op in translated:
            problems.append(
                f"R13d: tflite_subset.DEFERRED lists '{op}', which the importer translates -- a "
                f"backlog entry that outlives the work reads as current while it is not"
            )
        if not str(deferred[op]).strip():
            problems.append(
                f"R13d: tflite_subset.DEFERRED['{op}'] has no reason, which is how a deferral "
                f"becomes folklore"
            )
    for target in sorted(tables["node_targets"] - tables["op_codes"]):
        problems.append(
            f"R13d: the importer maps a node to op '{target}', which is not in blobfmt.OP -- the "
            f"translation would emit a blob no executor can read"
        )
    for target in sorted(tables["act_targets"] - tables["act_codes"]):
        problems.append(f"R13d: the importer maps an activation to '{target}', which is not in blobfmt.ACT")


def check_importer_vocabulary(problems, data=None, tables=None):
    """R13: the importer's vocabulary and the matrix's `onnx:` claims must name each other.

    The importer's tables are hand-written, so "what the importer accepts is what the matrix
    declares" was an assumption nobody checked (gaps G-104). Three failures are red: a kernel
    claiming an op the importer neither translates nor defers; a deferral that outlives the
    work (or carries no reason, which is the same disease as a debt entry without an exit);
    and an importer target that the frozen blob tables do not contain -- that last one would
    translate a model into a blob nobody can execute, and it is the only one of the three that
    would fail at run time instead of at import time.
    """
    if data is None or tables is None:
        prep = ROOT / ".github" / "project" / "qa" / "prep"
        if not (prep / "onnx_subset.py").is_file() or not MATRIX.is_file():
            problems.append(
                "R13: .github/project/qa/prep/onnx_subset.py or src/kernel/matrix.yml is "
                "missing, so the importer's vocabulary cannot be checked against the matrix"
            )
            return
        data = load_yaml(MATRIX)
        try:
            tables = importer_tables()
        except SkipVocabulary as reason:
            print(f"[census] importer vocabulary: skipped -- {reason}")
            return []

    claims = matrix_onnx_ops(data)
    if not claims:
        problems.append(
            "R13: the matrix claims no ONNX op at all, so this rule would pass by scanning "
            "nothing -- R4 has the same shape of failure and is red for the same reason"
        )
        return

    translated = tables["translated"]
    deferred = tables["deferred"]
    for op, kernels in sorted(claims.items()):
        if op not in translated and op not in deferred:
            problems.append(
                f"R13a: {', '.join(kernels)} claims ONNX '{op}', which the importer neither "
                f"translates nor defers -- the matrix says we serve it and the only path from "
                f"a model into this library cannot; translate it or say why in "
                f"onnx_subset.DEFERRED"
            )
    for op in sorted(deferred):
        if op in translated:
            problems.append(
                f"R13b: onnx_subset.DEFERRED lists '{op}', which the importer translates -- a "
                f"backlog entry that outlives the work reads as current while it is not"
            )
        if not str(deferred[op]).strip():
            problems.append(
                f"R13b: onnx_subset.DEFERRED['{op}'] has no reason, which is how a deferral "
                f"becomes folklore"
            )
    for target in sorted(tables["node_targets"] - tables["op_codes"]):
        problems.append(
            f"R13c: the importer maps a node to op '{target}', which is not in blobfmt.OP -- "
            f"the translation would emit a blob no executor can read"
        )
    for target in sorted(tables["act_targets"] - tables["act_codes"]):
        problems.append(
            f"R13c: the importer maps an activation to '{target}', which is not in blobfmt.ACT"
        )


def cell_key(kernel, dtype, quant, tier):
    """The one spelling of a cell, shared by the matrix and the census."""
    return f"{kernel}/{dtype}/{quant}/{tier}"

def collect_tests(root):
    """Map every GTest id in `test_package/test/` to the file that defines it.

    R5 asks whether a `done` cell has a *name*; this is what asks whether the name is *real*. The
    difference is not academic: when this rule was written, 20 of the 36 census entries named
    tests that did not exist anywhere in the tree -- the cells were honestly implemented, but the
    index pointed at nothing, so "which test proves this cell" had no answer.

    `TEST_F`/`TEST_P` are included because a future cell may be proven by a fixture; the id is the
    same `Suite/Name` shape in all three forms.
    """
    found = {}
    pattern = re.compile(r"\bTEST(?:_F|_P)?\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")
    tests_root = Path(root) / "test_package" / "test"
    if not tests_root.is_dir():
        return found
    for path in sorted(itertools.chain(tests_root.rglob("*.cpp"), tests_root.rglob("*.cc"))):
        for suite, name in pattern.findall(path.read_text(encoding="utf-8", errors="replace")):
            found[f"{suite}/{name}"] = str(path.relative_to(Path(root)))
    return found


def check_census(census, cells, status_by_key, tests):
    """R5-R6-R8: cross-check the census against the matrix and against the test sources.

    `tests` is required rather than optional: an optional argument would let a caller skip R8 by
    forgetting it, which is exactly the "silently green" shape this gate exists to avoid.
    """
    problems = []
    pending = []
    if not isinstance(census, dict):
        return ["census: root must be a mapping"], pending
    if census.get("schema") != 1:
        problems.append("census: schema must be 1")
    entries = census.get("cells")
    if not isinstance(entries, dict):
        return problems + ["census: cells must be a mapping"], pending

    declared = {cell_key(name, dtype, quant, tier) for name, rows in cells.items() for dtype, quant, tier in rows}
    # `composed/...` keys are R15's business, not R5's: a composed operator has no tier and
    # no matrix cell, so holding them to the kernel cell set would report every one of them
    # as a stray. They are split out here rather than filtered later so the two rules cannot
    # both claim the same key.
    # `composed/...` 是 R15 的事、不是 R5 的：组合算子没有 tier、也没有矩阵格，拿内核格集合
    # 去卡会把每一条都报成野键。这里分出去，而不是事后过滤，两条规则就不会抢同一个键。
    kernel_entries = {key: names for key, names in entries.items() if not key.startswith("composed/")}
    composed_entries = {key: names for key, names in entries.items() if key.startswith("composed/")}
    for key in sorted(declared - set(kernel_entries)):
        status = status_by_key.get(key)
        if status == "done":
            problems.append(f"census: cell '{key}' is declared in matrix.yml but missing from census.json")
        elif status == "na":
            # Decided, not pending: this tier is not a code tier for this kernel and the matrix
            # says so. Counting it as backlog would make a decision look like unfinished work.
            pass
        else:
            pending.append(key)
    for key in sorted(set(kernel_entries) - declared):
        problems.append(f"census: key '{key}' is not declared in matrix.yml")

    for key, names in sorted(composed_entries.items()):
        # R15 checks the composed half; here only the entry shape, so the two rules share one
        # format without either of them going unread.
        if not isinstance(names, list) or not names:
            problems.append(f"census: composed cell '{key}' is declared but has no judge")

    for key, names in sorted(kernel_entries.items()):
        if not isinstance(names, list):
            problems.append(f"census: cell '{key}' entry must be a list of test names")
            continue
        if not names:
            problems.append(f"census: cell '{key}' is declared but has no test case")
            continue
        for index, name in enumerate(names):
            if not isinstance(name, str) or not name.strip():
                problems.append(f"census: cell '{key}' entry {index} is not a non-empty test name")
                continue
            if name not in tests:
                problems.append(
                    f"census: cell '{key}' names test '{name}', which does not exist in "
                    f"test_package/test/ -- the cell may be implemented, but the index points at "
                    f"nothing, so 'which test proves this cell' has no answer"
                )
    return problems, pending


CHAIN_SOURCE = ROOT / ".github" / "project" / "qa" / "kat" / "run_kat.py"


def collect_chains():
    """The chain ids a composed census entry may name as its judge.

    Read from the runner's own table rather than a second list here: a chain id that the
    runner does not build cannot judge anything, and the point of R15 is that the name on
    the census side resolves to something real on the other side.

    从运行器自己的表里读，而不是在这里再写一份：运行器不会构建的链判不了任何东西，而
    R15 的要点正是普查侧那个名字在另一侧能解析到真东西。
    """
    try:
        text = CHAIN_SOURCE.read_text(encoding="utf-8")
    except OSError:
        return set()
    block = re.search(r"^CHAIN_SOURCES = \{(.*?)^\}", text, re.S | re.M)
    if block is None:
        return set()
    return set(re.findall(r'^    "([a-z0-9_]+)": \[', block.group(1), re.M))


def composed_cell_key(name, dtype, quant):
    """The census key for a composed cell. No tier: a composed operator has no body of its
    own, so the tier axis of a kernel cell has no meaning for it -- the judge is a host test
    or a target chain, not one tier's implementation.

    composed 格没有 tier：组合算子没有自己的体，内核格的那个轴对它没有意义。"""
    return f"composed/{name}/{dtype}/{quant}"


def check_composed_census(composed, census, tests, chains):
    """R15: every declared composed pair names a judge, and every named judge is real."""
    problems = []
    pending = []
    if not isinstance(composed, dict):
        return problems, pending
    entries = census.get("cells", {}) if isinstance(census, dict) else {}
    if not isinstance(entries, dict):
        return problems, pending

    declared = {}
    for name, entry in sorted(composed.items()):
        if not isinstance(entry, dict):
            continue
        pairs = entry.get("dtype_quant")
        if not isinstance(pairs, list) or not pairs:
            problems.append(
                f"matrix: composed '{name}' declares no dtype_quant, so which dtypes it serves "
                f"is unanswerable (ADR-009)"
            )
            continue
        waived = entry.get("census_na") or {}
        if not isinstance(waived, dict):
            problems.append(f"matrix: composed '{name}' census_na must map dtype/quant to a reason")
            waived = {}
        seen_pairs = set()
        for pair in pairs:
            if not (isinstance(pair, list) and len(pair) == 2):
                problems.append(f"matrix: composed '{name}' dtype_quant entries must be [dtype, quant]")
                continue
            dtype, quant = pair
            token = f"{dtype}/{quant}"
            seen_pairs.add(token)
            key = composed_cell_key(name, dtype, quant)
            declared[key] = token
            if token in waived:
                reason = waived[token]
                if not isinstance(reason, str) or not reason.strip():
                    problems.append(
                        f"matrix: composed '{name}' census_na for '{token}' needs a written reason; "
                        f"without one it is indistinguishable from an omission"
                    )
                else:
                    pending.append(f"{key} ({reason})")
                continue
            if key not in entries:
                problems.append(
                    f"census: composed cell '{key}' is declared in matrix.yml but missing from "
                    f"census.json -- 'which test judges this cell' has no answer"
                )
        for token in sorted(set(waived) - seen_pairs):
            problems.append(
                f"matrix: composed '{name}' census_na names '{token}', which is not a declared pair"
            )

    for key in sorted(k for k in entries if k.startswith("composed/")):
        if key not in declared:
            problems.append(
                f"census: key '{key}' is not a declared (dtype, quant) pair of any composed row"
            )

    for key in sorted(declared):
        names = entries.get(key)
        if names is None:
            continue
        if not isinstance(names, list) or not names:
            problems.append(f"census: composed cell '{key}' is declared but has no judge")
            continue
        for name in names:
            if not isinstance(name, str) or not name.strip():
                problems.append(f"census: composed cell '{key}' has an empty judge entry")
                continue
            if name.startswith("chain:"):
                chain = name[len("chain:") :]
                if chain not in chains:
                    problems.append(
                        f"census: composed cell '{key}' names '{name}', which run_kat.py does not build"
                    )
            elif name not in tests:
                problems.append(
                    f"census: composed cell '{key}' names test '{name}', which does not exist in "
                    f"test_package/test/"
                )
    return problems, pending


def run_check(matrix_path, census_path, tests=None, ledger=None):
    """Full check; returns (problems, pending). Empty problems means green."""
    data = load_yaml(matrix_path)
    problems, cells, status_by_key, _ = check_matrix(data)
    if problems:
        return problems, []
    check_blob_activation_table(problems)
    if problems:
        return problems, []
    check_importer_vocabulary(problems, data)
    if problems:
        return problems, []
    check_tflite_vocabulary(problems, data)
    if problems:
        return problems, []
    if tests is None:
        # Production callers read the tree. The self-test passes a fixture set, and passing
        # `tests` explicitly is the only way to run the rules without one.
        tests = collect_tests(ROOT)
    check_grad_evidence(data, tests, problems)
    check_landing(data, ROOT, problems, ledger=ledger)
    if problems:
        return problems, []
    try:
        census = json.loads(Path(census_path).read_text(encoding="utf-8"))
    except OSError as exc:
        return [f"census: cannot read {census_path}: {exc}"], []
    except ValueError as exc:
        return [f"census: {census_path} is not valid JSON: {exc}"], []
    problems, pending = check_census(census, cells, status_by_key, tests)
    if problems:
        return problems, pending
    composed_problems, composed_pending = check_composed_census(
        data.get("composed"), census, tests, collect_chains()
    )
    return problems + composed_problems, pending + composed_pending


def emit_census(matrix_path):
    """Print the census skeleton for every matrix cell (generator, not a verdict)."""
    data = load_yaml(matrix_path)
    problems, cells, _, _ = check_matrix(data)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1
    skeleton = {
        "schema": 1,
        "cells": {cell_key(name, dtype, quant, tier): [] for name, rows in cells.items() for dtype, quant, tier in rows},
    }
    print(json.dumps(skeleton, indent=2))
    return 0


def emit_parity(matrix_path, cell):
    """Print a GTest stub for one cell; the harness decides where the file lives."""
    data = load_yaml(matrix_path)
    problems, cells, _, _ = check_matrix(data)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1
    keys = {cell_key(name, dtype, quant, tier) for name, rows in cells.items() for dtype, quant, tier in rows}
    if cell not in keys:
        print(f"census: '{cell}' is not a declared cell; run --emit-census for the list", file=sys.stderr)
        return 1
    test_name = cell.replace("/", "_").replace("-", "_")
    print("// Generated stub: replace the skip with the scalar-vs-tier comparison (PLAN P1.1).")
    print("#include <gtest/gtest.h>")
    print("")
    print(f"TEST(kernel_parity, {test_name}) {{")
    print(f'    GTEST_SKIP() << "census stub: {cell} has no parity test yet";')
    print("}")
    return 0


def selftest():
    """Prove each rule can fail, with a fixture that triggers only that rule."""
    # The base row carries every field this file made mandatory after the fixture was written, so
    # each case fails for the rule it is about rather than for the next rule added. R15 wants a
    # `grad_unlocks` on a `todo`; R16 wants a landing and a ledger that answers it.
    # 基础行带着本文件在夹具写完之后才加的每一个必需项，于是每个用例只为它要测的那条规则失败，
    # 而不是为下一条新规则失败。R15 要 `todo` 带 `grad_unlocks`；R16 要落点，以及一份能回答它的
    # 台账。
    good_matrix = {
        "schema": 1,
        "kernels": {
            "relu": {
                "tflite": ["RELU"],
                "onnx": [{"op": "Relu"}],
                "dtype_quant": [["fp32", "none"]],
                "tiers": {"scalar": "done"},
                "grad": "todo",
                "grad_unlocks": "the fixture's one named scenario",
                "landing": [
                    {
                        "model": "proven-family",
                        "role": "backbone",
                        "status": "proven",
                        "claim": "fixture-claim",
                        "kat": "k1",
                    },
                    {"model": "planned-family", "role": "backbone", "status": "planned", "gap": "waiting-one"},
                ],
            }
        },
    }
    good_census = {"schema": 1, "cells": {"relu/fp32/none/scalar": ["kernel_parity/relu_scalar_fp32"]}}
    # The same census plus the composed cell every `mutate_composed` row now declares, so a
    # fixture that is supposed to be green is green for the rule it tests and not because the
    # composed half was never looked at.
    # 同一份普查加上 `mutate_composed` 现在都会声明的那一格，这样"应当绿"的夹具是因为它要测的
    # 那条规则绿，而不是因为组合那半没被看过。
    composed_census = json.loads(json.dumps(good_census))
    composed_census["cells"]["composed/softmax/fp32/none"] = ["kernel_parity/relu_scalar_fp32"]

    # R8 needs a test-id set. The fixture uses its own, so the rules can be exercised without
    # depending on which tests happen to exist in the tree today -- but it is passed explicitly
    # (never defaulted) so a caller cannot skip R8 by forgetting it.
    fixture_tests = {
        "kernel_parity/relu_scalar_fp32": "fixture/relu.cpp",
        "kernel_parity/fc_scalar_fp32": "fixture/fc.cpp",
        "kernel_parity/fc_int8_tensor": "fixture/fc_int8.cpp",
        "kernel_parity/fc_arm_m_int8": "fixture/fc_arm_m.cpp",
        "kernel_parity/relu_x86_fp32": "fixture/relu_x86.cpp",
    }
    # R16 judges a matrix against a ledger. The real ledger answers questions about this
    # repository -- which models are proven, which chains run -- and a fixture that inherits it is
    # green or red because of what happens to be committed rather than because of the rule. Same
    # reasoning as `tests`: passed explicitly, never defaulted, so a caller cannot skip R16 by
    # forgetting it.
    # R16 判的是矩阵对台账。真台账答的是本仓库的问题（哪些模型已证、哪些链能跑），而继承它的夹具
    # 会因为树上碰巧提交了什么而红或绿，不是因为规则。与 `tests` 同一个理由：显式传入、不给缺省，
    # 调用方无法靠忘记它来跳过 R16。
    fixture_ledger = {
        "claims": {"fixture-claim": {"chains": ["k1"]}},
        "models": [
            {
                "id": "proven-family",
                "status": "proven",
                "why": "the fixture's proven half",
                "sources": ["fixture spec"],
                "pattern": ["relu"],
            },
            {
                "id": "planned-family",
                "status": "planned",
                "why": "the fixture's planned half",
                "sources": ["fixture spec"],
                "pattern": ["relu"],
            },
        ],
        "chains": {"k1"},
        "gaps": [
            {"id": "paid-one", "model": "proven-family", "row": "relu", "state": "paid", "paid_by": "fixture receipt"},
            {
                "id": "waiting-one",
                "model": "planned-family",
                "row": "relu",
                "state": "pending",
                "rank": 1,
                "why": "the fixture's only queued item",
            },
        ],
    }

    def mutate_matrix(**changes):
        data = json.loads(json.dumps(good_matrix))
        data["kernels"]["relu"].update(changes)
        return data

    def mutate_composed(**changes):
        """A composed row built from scratch for every fixture.

        It uses `relu` as its only kernel dependency so the fixture has no opinion about which
        operators the real tree happens to compose today -- the rule under test is about the
        `grad` cell, not about `uses`.

        `dtype_quant` is part of the base row because R15 made it a requirement: a composed
        row that declares no dtypes cannot be asked "which test judges this pair", and every
        fixture here should fail for the rule it is about rather than for that one.

        `dtype_quant` 在基础行里，因为 R15 让它成了必需项：不声明 dtype 的组合行没法回答
        "这一对由哪条用例判"，而这些夹具应当为各自要测的规则失败，不是为这一条。
        """
        data = json.loads(json.dumps(good_matrix))
        row = {
            "tflite": ["SOFTMAX"],
            "onnx": [{"op": "Softmax"}],
            "uses": ["relu"],
            "kat": "k2",
            "dtype_quant": [["fp32", "none"]],
            "grad_unlocks": "the fixture's one named scenario",
            "landing": [
                {
                    "model": "proven-family",
                    "role": "head",
                    "status": "proven",
                    "claim": "fixture-claim",
                    "kat": "k1",
                },
                {"model": "planned-family", "role": "head", "status": "planned"},
            ],
        }
        row.update(changes)
        data["composed"] = {"softmax": row}
        return data

    fixtures = [
        (
            "R1 schema",
            {"schema": 2, "kernels": good_matrix["kernels"]},
            good_census,
            "schema must be 1",
        ),
        (
            "R2 quant token",
            mutate_matrix(dtype_quant=[["fp32", "per_tensor"]]),
            good_census,
            "unknown quant token 'per_tensor'",
        ),
        (
            "R2 tier token",
            mutate_matrix(tiers={"avx512": "todo"}),
            {"schema": 1, "cells": {}},
            "unknown tier 'avx512'",
        ),
        (
            # The positive twin of the case above: 'x86' must be a legal token, otherwise the
            # matrix cannot express the tier the header already defines (INFR_TIER_X86), and a
            # tier nobody can declare reads exactly like a tier nobody has implemented.
            # `phrase=None` means "this fixture must produce no problem at all". The scalar claim
            # stays because `good_census` names its cell -- dropping it would raise an orphan-key
            # problem and the fixture would then be red for a reason that has nothing to do with
            # the token under test.
            "R2 x86 is a legal tier token",
            mutate_matrix(tiers={"scalar": "done", "x86": "todo"}),
            good_census,
            None,
        ),
        (
            "R2a per-pair status token",
            mutate_matrix(tiers={"scalar": {"fp32/none": "maybe"}}),
            good_census,
            "names 'fp32/none' with unknown status 'maybe'",
        ),
        (
            "R2a tier value shape",
            mutate_matrix(tiers={"scalar": ["done"]}),
            good_census,
            "tier 'scalar' must be a status token or a (dtype, quant) mapping",
        ),
        (
            "R2b per-pair tier names an undeclared pair",
            mutate_matrix(tiers={"scalar": {"int8/none": "done"}}),
            good_census,
            "tier 'scalar' names 'int8/none', which is not a declared pair of this kernel",
        ),
        (
            "R2b per-pair tier must state every declared pair",
            mutate_matrix(
                dtype_quant=[["fp32", "none"], ["int8", "tensor"]],
                tiers={"scalar": {"fp32/none": "done"}},
            ),
            good_census,
            "must state every declared (dtype, quant) pair; missing int8/tensor",
        ),
        (
            "R3 duplicate pair",
            mutate_matrix(dtype_quant=[["fp32", "none"], ["fp32", "none"]]),
            good_census,
            "declares (fp32, none) twice",
        ),
        (
            "R4 ambiguous onnx op",
            {
                "schema": 1,
                "kernels": {
                    "conv2d": {
                        "tflite": ["CONV_2D"],
                        "onnx": [{"op": "Conv"}],
                        "dtype_quant": [["fp32", "none"]],
                        "tiers": {"scalar": "todo"},
                        "grad": "no-grad",
                    },
                    "dwconv2d": {
                        "tflite": ["DEPTHWISE_CONV_2D"],
                        "onnx": [{"op": "Conv", "where": "group == in_channels"}],
                        "dtype_quant": [["fp32", "none"]],
                        "tiers": {"scalar": "todo"},
                        "grad": "no-grad",
                    },
                },
            },
            {"schema": 1, "cells": {}},
            "must carry a non-empty 'where'",
        ),
        (
            # R11: a `done` cell on a chain tier that the k3 generator cannot express has no
            # cross-target evidence, and nothing else in the tree notices.
            "R11 a done vector-tier cell the chain cannot derive",
            {
                "schema": 1,
                "kernels": {
                    "cos": {
                        "tflite": ["COS"],
                        "onnx": [{"op": "Cos"}],
                        "dtype_quant": [["fp32", "none"]],
                        "tiers": {"scalar": "done", "rvv": "done"},
                        "grad": "todo",
                    }
                },
            },
            {
                "schema": 1,
                "cells": {
                    "cos/fp32/none/scalar": ["KernelParityMul/ScalarFp32MatchesDoubleReference"],
                    "cos/fp32/none/rvv": ["KernelParityRvv/MulFp32MatchesScalarBitwise"],
                },
            },
            "the k3 cell generator cannot express it",
        ),
        (
            # R10 (PLAN gate/ports): a tier cell is only a cell if the scalar reference covers it.
            "R10 a tier cell without a scalar reference",
            mutate_matrix(tiers={"scalar": "todo", "x86": "done"}),
            {"schema": 1, "cells": {"relu/fp32/none/x86": ["kernel_parity/relu_x86_fp32"]}},
            "but the scalar reference is 'todo'",
        ),
        (
            "R5 missing cell",
            good_matrix,
            {"schema": 1, "cells": {}},
            "is declared in matrix.yml but missing from census.json",
        ),
        (
            "R5 orphan key",
            good_matrix,
            {"schema": 1, "cells": {**good_census["cells"], "conv2d/fp32/none/scalar": ["x"]}},
            "is not declared in matrix.yml",
        ),
        (
            "R6 empty entry",
            good_matrix,
            {"schema": 1, "cells": {"relu/fp32/none/scalar": []}},
            "is declared but has no test case",
        ),
        (
            "R4 ambiguity spans kernels and composed",
            {
                "schema": 1,
                "kernels": {
                    "dwconv2d": {
                        "tflite": ["DEPTHWISE_CONV_2D"],
                        "onnx": [{"op": "Conv", "where": "group == in_channels"}],
                        "dtype_quant": [["fp32", "none"]],
                        "tiers": {"scalar": "todo"},
                        "grad": "no-grad",
                    }
                },
                "composed": {
                    "conv2d": {
                        "tflite": ["CONV_2D"],
                        "onnx": [{"op": "Conv"}],
                        "uses": ["dwconv2d"],
                        "kat": "pending",
                        "grad": "todo",
                    }
                },
            },
            {"schema": 1, "cells": {}},
            "row 'conv2d' must carry a non-empty 'where'",
        ),
        (
            "R7 uses an unknown kernel",
            {
                "schema": 1,
                "kernels": good_matrix["kernels"],
                "composed": {
                    "conv2d": {
                        "tflite": ["CONV_2D"],
                        "onnx": [{"op": "Conv"}],
                        "uses": ["imaginary_dot"],
                        "kat": "pending",
                        "grad": "todo",
                    }
                },
            },
            good_census,
            "which is not a kernel in this file",
        ),
        (
            "R7 name in both sections",
            {
                "schema": 1,
                "kernels": good_matrix["kernels"],
                "composed": {
                    "relu": {
                        "tflite": ["RELU"],
                        "onnx": [{"op": "Relu", "where": "composed"}],
                        "uses": ["relu"],
                        "kat": "pending",
                        "grad": "todo",
                    }
                },
            },
            good_census,
            "declared as both a kernel and a composed operator",
        ),
        (
            # R7: the metadata exemption is a declared field, not a loophole -- a row that
            # computes values and names no kernel is still red.
            "R7 empty uses without an index output",
            {
                "schema": 1,
                "kernels": good_matrix["kernels"],
                "composed": {
                    "conv2d": {
                        "tflite": ["CONV_2D"],
                        "onnx": [{"op": "Conv"}],
                        "uses": [],
                        "kat": "pending",
                        "grad": "todo",
                    }
                },
            },
            good_census,
            "uses must be a non-empty list of kernel names",
        ),
        (
            # R7, the second token: a **view** moves no bytes either, so it is the other
            # declared field that may name no kernel. Built from `mutate_composed` like the
            # `grad` fixtures so it has no opinion about which operators the real tree
            # composes today, and it is the positive twin of the fixture above -- widening R7
            # must not quietly accept a value-producing row.
            "R7 a view output may name no kernel",
            mutate_composed(uses=[], output="view", kat="pending", grad="todo"),
            composed_census,
            None,
        ),
        (
            "R7 blank kat",
            {
                "schema": 1,
                "kernels": good_matrix["kernels"],
                "composed": {
                    "conv2d": {
                        "tflite": ["CONV_2D"],
                        "onnx": [{"op": "Conv"}],
                        "uses": ["relu"],
                        "kat": "  ",
                        "grad": "todo",
                        "grad_unlocks": "the fixture's one named scenario",
                        "landing": [
                            {
                                "model": "proven-family",
                                "role": "head",
                                "status": "proven",
                                "claim": "fixture-claim",
                                "kat": "k1",
                            },
                            {"model": "planned-family", "role": "head", "status": "planned"},
                        ],
                    }
                },
            },
            good_census,
            "kat must be 'pending' or the KAT that judges it",
        ),
        (
            # R9a: `no-grad` is a decision, and without a reason it reads as `todo`.
            "R9a no-grad without a reason",
            mutate_matrix(grad="no-grad"),
            good_census,
            "claims grad: no-grad without a grad_why",
        ),
        (
            # The positive twin: the same token is accepted once the decision is written down.
            # Without this, tightening R9a could reject every legal `no-grad` row and no fixture
            # would notice.
            "R9a no-grad with a reason is green",
            mutate_matrix(grad="no-grad", grad_why="output is an index, not a value"),
            good_census,
            None,
        ),
        (
            # R9b: `done` claims a derivative exists, so it has to name what proves it.
            "R9b done without a grad test",
            mutate_matrix(grad="done"),
            good_census,
            "claims grad: done without naming a grad test",
        ),
        (
            "R9b a grad test that is not a test",
            mutate_matrix(grad="done", grad_tests=["KernelParityRelu/Imaginary"]),
            good_census,
            "which does not exist in test_package/test/",
        ),
        (
            "R9b done with a real grad test is green",
            mutate_matrix(grad="done", grad_tests=["kernel_parity/relu_scalar_fp32"]),
            good_census,
            None,
        ),
        (
            # R9c: the reverse -- a test listed for a claim nobody makes is decoration.
            "R9c grad tests on an unfinished claim",
            mutate_matrix(grad="todo", grad_tests=["kernel_parity/relu_scalar_fp32"]),
            good_census,
            "a test named for an unfinished claim is decoration",
        ),
        (
            # R14: the composed surface answers the same question, and answered it with silence
            # until this rule existed. The fixture omits only `grad`, so nothing else can go red.
            "R14 a composed row without a grad decision",
            mutate_composed(),
            good_census,
            "composed 'softmax' is missing grad",
        ),
        (
            "R14 a composed no-grad without a reason",
            mutate_composed(grad="no-grad"),
            good_census,
            "composed 'softmax' claims grad: no-grad without a grad_why",
        ),
        (
            "R14 a composed done that names no test",
            mutate_composed(grad="done"),
            good_census,
            "composed 'softmax' claims grad: done without naming a grad test",
        ),
        (
            # R14b: the evidence half. `check_grad` cannot see the test tree, so a composed row
            # could pass it while naming a test nobody wrote -- the exact state R8 was added for.
            "R14b a composed grad test that does not exist",
            mutate_composed(grad="done", grad_tests=["GradSoftmax/Imaginary"]),
            good_census,
            "composed 'softmax' names grad test 'GradSoftmax/Imaginary', which does not exist",
        ),
        (
            "R14 a decided composed row is green",
            mutate_composed(grad="todo"),
            composed_census,
            None,
        ),
        (
            # R8: the cell is implemented and R5 is satisfied by the presence of a name, but the
            # name is not a test -- the state the tree was actually in for 20 of 36 cells.
            "R8 a census name that is not a test",
            good_matrix,
            {"schema": 1, "cells": {"relu/fp32/none/scalar": ["kernel_parity/imaginary_relu"]}},
            "which does not exist in test_package/test/",
        ),
    ]

    failures = 0
    with tempfile.TemporaryDirectory(prefix="census-selftest-") as workdir:
        def write(name, payload):
            path = Path(workdir) / name
            if name.endswith(".yml"):
                try:
                    import yaml
                except ImportError:
                    raise SystemExit("census: PyYAML is required (`pip install pyyaml`)")
                path.write_text(yaml.safe_dump(payload), encoding="utf-8")
            else:
                path.write_text(json.dumps(payload), encoding="utf-8")
            return path

        baseline, baseline_pending = run_check(
            write("good.yml", good_matrix),
            write("good.json", good_census),
            tests=fixture_tests,
            ledger=fixture_ledger,
        )
        if baseline:
            failures += 1
            print(f"[census:selftest] FAIL the good fixture reported: {baseline}")
        elif baseline_pending:
            failures += 1
            print(f"[census:selftest] FAIL the good fixture has pending cells: {baseline_pending}")
        else:
            print("[census:selftest] PASS the good fixture is green")

        # A `todo` tier with no census entry is the backlog, not a lie: pending.
        pending_matrix = mutate_matrix(tiers={"scalar": "done", "autovec": "todo"})
        pending_problems, pending_keys = run_check(
            write("pending.yml", pending_matrix),
            write("pending.json", good_census),
            tests=fixture_tests,
            ledger=fixture_ledger,
        )
        if pending_problems:
            failures += 1
            print(f"[census:selftest] FAIL an unbuilt tier should be pending, got {pending_problems}")
        elif pending_keys != ["relu/fp32/none/autovec"]:
            failures += 1
            print(f"[census:selftest] FAIL expected exactly the autovec cell to be pending, got {pending_keys}")
        else:
            print("[census:selftest] PASS an unbuilt tier is pending, not red")

        # G-51: `tiers` has to be able to carry a claim per (dtype, quant), because
        # the same tier is real for one pair and absent for another -- arm_m is a DSP
        # dot product, int8 has one, fp32 has no FPU on this profile. Both halves are
        # proven, because the risk is not that the new form is too small but that the
        # old one quietly stops meaning "every pair":
        #   - the per-pair form lets fc/int8/tensor/arm_m be `done` while its fp32
        #     sibling stays pending (a wrong key cannot hide there either: R2b)
        #   - the plain form still fans out to every pair, so it cannot be used to
        #     dodge a cell that has no implementation.
        per_pair_matrix = {
            "schema": 1,
            "kernels": {
                "fc": {
                    "tflite": ["FULLY_CONNECTED"],
                    "onnx": [{"op": "Gemm"}],
                    "dtype_quant": [["fp32", "none"], ["int8", "tensor"]],
                    "tiers": {
                        "scalar": "done",
                        "arm_m": {"fp32/none": "todo", "int8/tensor": "done"},
                    },
                    "grad": "todo",
                    "grad_unlocks": "the fixture's one named scenario",
                    "landing": [
                        {
                            "model": "proven-family",
                            "role": "head",
                            "status": "proven",
                            "claim": "fixture-claim",
                            "kat": "k1",
                        },
                        {"model": "planned-family", "role": "head", "status": "planned"},
                    ],
                }
            },
        }
        per_pair_census = {
            "schema": 1,
            "cells": {
                "fc/fp32/none/scalar": ["kernel_parity/fc_scalar_fp32"],
                "fc/int8/tensor/scalar": ["kernel_parity/fc_int8_tensor"],
                "fc/int8/tensor/arm_m": ["kernel_parity/fc_arm_m_int8"],
            },
        }
        # The per-pair fixtures replace `kernels` with `fc` alone, so R16f would report that the
        # models need a `relu` row this fixture does not have -- a fact about the fixture's shape,
        # not about the rule under test. The pattern follows the row that is there.
        # per-pair 夹具把 `kernels` 换成只有 `fc`，于是 R16f 会报"模型需要一个本夹具没有的 `relu`
        # 行"——那是夹具形状的事实，不是被测规则的事实。模式跟着存在的那一行走。
        per_pair_ledger = {
            "claims": fixture_ledger["claims"],
            "models": [{**model, "pattern": ["fc"]} for model in fixture_ledger["models"]],
            "chains": fixture_ledger["chains"],
            "gaps": [{**gap, "row": None} for gap in fixture_ledger["gaps"]],
        }
        narrow_problems, narrow_pending = run_check(
            write("pair.yml", per_pair_matrix),
            write("pair.json", per_pair_census),
            tests=fixture_tests,
            ledger=per_pair_ledger,
        )
        if narrow_problems:
            failures += 1
            print(f"[census:selftest] FAIL a per-pair tier should isolate the done cell, got {narrow_problems}")
        elif narrow_pending != ["fc/fp32/none/arm_m"]:
            failures += 1
            print(f"[census:selftest] FAIL expected only fc/fp32/none/arm_m pending, got {narrow_pending}")
        else:
            print("[census:selftest] PASS a per-pair tier claims one pair without claiming its sibling")

        widened = json.loads(json.dumps(per_pair_matrix))
        widened["kernels"]["fc"]["tiers"]["arm_m"] = "done"
        wide_problems, _ = run_check(
            write("wide.yml", widened),
            write("wide.json", per_pair_census),
            tests=fixture_tests,
            ledger=per_pair_ledger,
        )
        if [p for p in wide_problems if "fc/fp32/none/arm_m" in p and "missing from census.json" in p]:
            print("[census:selftest] PASS the plain form still fans out to every pair")
        else:
            failures += 1
            print(f"[census:selftest] FAIL a kernel-level 'done' must demand every pair, got {wide_problems}")

        for index, (label, matrix, census, phrase) in enumerate(fixtures):
            matrix_path = write(f"matrix-{index}.yml", matrix)
            census_path = write(f"census-{index}.json", census)
            problems, _ = run_check(matrix_path, census_path, tests=fixture_tests, ledger=fixture_ledger)
            if phrase is None:
                # A green fixture: the rule must accept it outright. Without one of these,
                # tightening a token list could reject a legal value and no fixture would say so.
                if problems:
                    failures += 1
                    print(f"[census:selftest] FAIL {label}: expected no problem, got {problems}")
                else:
                    print(f"[census:selftest] PASS {label}")
                continue
            hit = [p for p in problems if phrase in p]
            if hit:
                print(f"[census:selftest] PASS {label} -> {hit[0]}")
            else:
                failures += 1
                print(f"[census:selftest] FAIL {label}: expected '{phrase}', got {problems}")

    # R15 and R16 are not matrix-shaped either: R15 needs a row *without* a field the base row
    # carries, and R16 needs a ledger, which `run_check` only defaults for production callers. So
    # they get their fixtures here, each one aimed at a single way the answer can be missing.
    # R15 与 R16 也不是矩阵形状的：R15 需要一行**缺少**基础行所带字段的矩阵，R16 需要一份台账，而
    # `run_check` 只给生产调用方缺省它。所以它们的夹具在这里，每条只对准"答案缺失"的一种方式。
    def expect(tag, found, phrase):
        nonlocal failures
        if phrase is None:
            if found:
                failures += 1
                print(f"[census:selftest] FAIL {tag}: expected no problem, got {found}")
            else:
                print(f"[census:selftest] PASS {tag}")
            return
        hit = [p for p in found if phrase in p]
        if hit:
            print(f"[census:selftest] PASS {tag} -> {hit[0]}")
        else:
            failures += 1
            print(f"[census:selftest] FAIL {tag}: expected '{phrase}', got {found}")

    base_entries = json.loads(json.dumps(good_matrix["kernels"]["relu"]["landing"]))
    base_gaps = json.loads(json.dumps(fixture_ledger["gaps"]))

    def landing_case(entries=None, gaps=None, models=None, claims=None, why=None):
        data = json.loads(json.dumps(good_matrix))
        row = data["kernels"]["relu"]
        if entries is not None:
            row["landing"] = entries
        if why is not None:
            row["landing_why"] = why
        found = []
        check_landing(
            data,
            ROOT,
            found,
            ledger={
                "claims": fixture_ledger["claims"] if claims is None else claims,
                "models": fixture_ledger["models"] if models is None else models,
                "chains": fixture_ledger["chains"],
                "gaps": base_gaps if gaps is None else gaps,
            },
        )
        return found

    def model_with(**changes):
        out = json.loads(json.dumps(fixture_ledger["models"]))
        out[0].update(changes)
        return out

    def entries_with(**changes):
        out = json.loads(json.dumps(base_entries))
        out[0].update(changes)
        return out

    def gaps_with(index, **changes):
        out = json.loads(json.dumps(base_gaps))
        out[index].update(changes)
        return out

    expect("R16 the fixture's own ledger is green", landing_case(), None)
    expect(
        "R16a a landing-less row with no reason",
        landing_case(entries=[]),
        "has no landing and no landing_why",
    )
    expect(
        "R16a a landing-less row with a reason is green",
        landing_case(
            entries=[],
            gaps=[],
            models=[],
            why="nothing in this fixture's roster needs it",
        ),
        None,
    )
    expect(
        "R16b a proven row naming a claim nobody recorded",
        landing_case(entries=entries_with(claim="no-such-claim")),
        "which does not exist in claim-basis.json",
    )
    expect(
        "R16b a proven row naming a chain the runner cannot build",
        landing_case(entries=entries_with(kat="k_no_such")),
        "which run_kat.py cannot run",
    )
    expect(
        "R16b a chain outside the claim's own list",
        landing_case(
            entries=entries_with(kat="k1"),
            claims={"fixture-claim": {"chains": ["k2"]}},
        ),
        "lists its own chains and that one is not among them",
    )
    expect(
        "R16c a roster model nobody proves",
        landing_case(models=fixture_ledger["models"] + [
            {"id": "extra-family", "status": "proven", "why": "x", "sources": ["x"], "pattern": ["relu"]}
        ]),
        "is listed as `proven` but no row claims it",
    )
    expect(
        "R16c a roster model nothing waits for",
        landing_case(models=fixture_ledger["models"] + [
            {"id": "extra-family", "status": "planned", "why": "x", "sources": ["x"], "pattern": ["relu"]}
        ]),
        "is listed as `planned` and no row names it",
    )
    expect(
        "R16e a roster entry with no sources",
        landing_case(models=model_with(sources=[])),
        "carries no `sources`",
    )
    expect(
        "R16e a roster entry with no reason",
        landing_case(models=model_with(why="  ")),
        "carries no `why`",
    )
    expect(
        "R16g a roster id that is a plan-local number",
        landing_case(models=[
            {"id": "LM-1", "status": "proven", "why": "x", "sources": ["x"], "pattern": ["relu"]},
            dict(fixture_ledger["models"][1]),
        ]),
        "is a plan-local number",
    )
    expect(
        "R16f a pattern naming an operator nobody owns",
        landing_case(models=model_with(pattern=["relu", "imaginary_op"])),
        "which is neither a row in the matrix nor a pending gap",
    )
    expect(
        "R16f a pattern relying on a gap that is not being paid",
        landing_case(models=model_with(pattern=["relu", "paid-one"])),
        "only a pending gap can stand for a missing row",
    )
    expect(
        "R16f a pattern served by a pending gap is green",
        landing_case(models=model_with(pattern=["relu", "waiting-one"])),
        None,
    )
    expect(
        "R16d a queued gap with no position",
        landing_case(gaps=gaps_with(1, rank=None)),
        "holds no rank",
    )
    expect(
        "R16d two gaps at one position",
        landing_case(
            gaps=base_gaps
            + [{"id": "also-waiting", "model": "planned-family", "row": None, "state": "pending", "rank": 1, "why": "x"}]
        ),
        "two items at one position is not an order",
    )
    expect(
        "R16d a hole in the queue",
        landing_case(
            gaps=base_gaps
            + [{"id": "third", "model": "planned-family", "row": None, "state": "pending", "rank": 3, "why": "x"}]
        ),
        "is missing, and a hole is an item dropped without a record",
    )
    expect(
        "R16d a conditional gap holding a position",
        landing_case(gaps=gaps_with(1, state="conditional")),
        "only a pending gap holds a position in the queue",
    )
    expect(
        "R16d a paid gap with no receipt",
        landing_case(gaps=gaps_with(0, paid_by=None)),
        "carries no receipt",
    )
    expect(
        "R16d a gap the row does not name back",
        landing_case(entries=[base_entries[0], {"model": "planned-family", "role": "backbone", "status": "planned"}]),
        "the queue has to be readable from the row",
    )
    dangling = json.loads(json.dumps(base_entries))
    dangling[1]["gap"] = "no-such-gap"
    expect(
        "R16d a row pointing at a gap nobody recorded",
        landing_case(entries=dangling),
        "which is not in landing.json's gap queue",
    )
    expect(
        "R16b proven with a proof script ci.sh runs is green",
        landing_case(entries=entries_with(proof=".github/project/model_block_gate.py")),
        None,
    )
    expect(
        "R16b a proof script that is not a file",
        landing_case(entries=entries_with(proof=".github/project/no_such_proof.py")),
        "which is not a file in this tree",
    )
    expect(
        "R16b a proof script nobody runs",
        landing_case(entries=entries_with(proof="test_package/test/unit/graph_split.cpp")),
        "which ci.sh does not run -- a proof nobody runs is a transcript",
    )
    expect(
        "R16b a unit case ctest compiles is green",
        landing_case(
            entries=entries_with(unit="test_package/test/unit/graph_split.cpp::"
                                      "GraphSplit.HalvingTheChannelAxisGivesTheEvenAndOddChannels")
        ),
        None,
    )
    expect(
        "R16b a unit case in a file that is not a ctest unit source",
        landing_case(entries=entries_with(unit="README.md::GraphSplit.HalvingTheChannelAxis")),
        "ctest would not compile it",
    )
    expect(
        "R16b a unit case whose file is not in the tree",
        landing_case(entries=entries_with(unit="test_package/test/unit/no_such_case.cpp::A.B")),
        "whose file is not in this tree",
    )
    expect(
        "R16b a unit case that names no case",
        landing_case(entries=entries_with(unit="test_package/test/unit/graph_split.cpp")),
        "which does not name a case",
    )
    expect(
        "R16b a unit case the file does not define",
        landing_case(
            entries=entries_with(unit="test_package/test/unit/graph_split.cpp::GraphSplit.NoSuckCase")
        ),
        "a case name nobody compiles proves nothing",
    )

    missing_unlocks = mutate_matrix()
    del missing_unlocks["kernels"]["relu"]["grad_unlocks"]
    expect(
        "R15 a todo with no named scenario",
        check_matrix(missing_unlocks)[0],
        "without a grad_unlocks",
    )

    # R12 is not matrix-shaped: it compares the frozen blob table with the header text, so it
    # gets its two fixtures here rather than in the tuple list above.
    header = "INFR_ACT_NONE = 0,\nINFR_ACT_RELU = 1,\nINFR_ACT_COUNT = 2"
    coherent = []
    check_blob_activation_table(coherent, header_text=header, act_map={"none": 0, "relu": 1})
    if coherent:
        failures += 1
        print(f"[census:selftest] FAIL R12 a table that matches the header: {coherent}")
    else:
        print("[census:selftest] PASS R12 a table that matches the header")
    lagging = []
    check_blob_activation_table(lagging, header_text=header, act_map={"none": 0})
    if not any("R12" in problem and "disagree" in problem for problem in lagging):
        failures += 1
        print(f"[census:selftest] FAIL R12 a table that lags the header, got {lagging}")
    else:
        print(f"[census:selftest] PASS R12 a table that lags the header -> {lagging[0]}")

    # R13, four fixtures: "each rule gets a fixture that only it can make red" is the reason
    # there are four rather than one -- each failure mode needs to be shown on its own.
    def r13(matrix_ops, **tables):
        base = {"translated": {"Relu"}, "deferred": {}, "node_targets": {"relu"},
                "act_targets": {"relu"}, "op_codes": {"relu"}, "act_codes": {"relu"}}
        base.update(tables)
        found = []
        check_importer_vocabulary(
            found, data={"kernels": {"relu": {"onnx": [{"op": op} for op in matrix_ops]}}},
            tables=base)
        return found

    if r13(["Relu"]):
        failures += 1
        print(f"[census:selftest] FAIL R13 a vocabulary that names each other: {r13(['Relu'])}")
    else:
        print("[census:selftest] PASS R13a a vocabulary that names each other")
    problems = r13(["MatMul"])
    if any("R13a" in p and "MatMul" in p for p in problems):
        print("[census:selftest] PASS R13a a matrix claim the importer cannot serve")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R13a expected the unserved-claim report, got {problems}")
    problems = r13(["Relu"], deferred={"Relu": "already done"})
    if any("R13b" in p and "translates" in p for p in problems):
        print("[census:selftest] PASS R13b a deferral that outlives the work")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R13b expected the stale-deferral report, got {problems}")
    problems = r13(["Relu"], node_targets={"no_such_op"})
    if any("R13c" in p and "no_such_op" in p for p in problems):
        print("[census:selftest] PASS R13c a target the blob format does not have")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R13c expected the missing-target report, got {problems}")

    # The `.tflite` half, three fixtures again -- and the plan is injected so each tooth can be
    # shown on its own rather than all of them firing at once on the real table.
    #
    # `.tflite` 那半边，也是三个夹具——plan 是**注入**的，于是每颗齿都能单独演示，而不是在真实
    # 表上一次全部响。
    def r13d(matrix_ops, plan, **tables):
        base = {"translated": {"SLICE"}, "deferred": {}, "node_targets": {"slice"},
                "act_targets": {"relu"}, "op_codes": {"slice"}, "act_codes": {"relu"}}
        base.update(tables)
        found = []
        check_tflite_vocabulary(
            found, data={"kernels": {"slice": {"tflite": list(matrix_ops)}}}, tables=base, plan=plan)
        return found

    if r13d(["SLICE"], {}):
        failures += 1
        print(f"[census:selftest] FAIL R13d a vocabulary that names each other: "
              f"{r13d(['SLICE'], {})}")
    else:
        print("[census:selftest] PASS R13d a .tflite claim the importer serves")
    problems = r13d(["NOT_AN_OP"], {})
    if any("R13d" in p and "NOT_AN_OP" in p for p in problems):
        print("[census:selftest] PASS R13d an unserved claim with no plan")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R13d expected the unplanned-claim report, got {problems}")
    problems = r13d(["SLICE"], {"SLICE": "translate: the blob has `slice`"})
    if any("R13d" in p and "now translates" in p for p in problems):
        print("[census:selftest] PASS R13d a plan entry that outlives the work")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R13d expected the stale-plan report, got {problems}")

    # R15 lives in its own function because its fixtures are shaped differently (a composed
    # map plus a census, no tiers), but it has to run here or it would be a rule with a
    # fixture nobody executes.
    # R15 单独一个函数，因为它的夹具形状不同；但它必须在这里被调用，否则就是一条没人执行的规则。
    if selftest_composed(fixture_tests) != 0:
        failures += 1

    if failures:
        print(f"[census:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[census:selftest] OK")
    return 0


def selftest_composed(fixture_tests):
    """R15's fixtures: four ways a composed cell can fail to name a real judge.

    Each one is a shape the real tree had or could grow: a pair with no cell at all, a cell
    naming a chain the runner does not build, a cell naming a test that does not exist, and
    a declared absence with no reason (which is an omission wearing a decision's clothes).

    R15 的四条夹具：组合格没能指向真判据的四种形状。每一种都是真树上有过、或者会长出来的：
    声明了却没有格、格指向运行器不构建的链、格指向不存在的用例、以及没有理由的"声明缺席"
    （那是穿了决定外衣的遗漏）。
    """
    failures = 0
    chains = {"k2", "minimind"}

    def composed_row(**changes):
        row = {"tflite": ["SOFTMAX"], "onnx": [{"op": "Softmax"}], "uses": ["relu"],
               "kat": "k2", "dtype_quant": [["fp32", "none"]], "grad": "todo"}
        row.update(changes)
        return {"softmax": row}

    def check(composed, cells):
        return check_composed_census(composed, {"schema": 1, "cells": cells}, fixture_tests, chains)

    problems, pending = check(composed_row(), {"composed/softmax/fp32/none": ["kernel_parity/fc_scalar_fp32"]})
    if problems:
        failures += 1
        print(f"[census:selftest] FAIL R15 a composed cell that names a real test: {problems}")
    else:
        print("[census:selftest] PASS R15 a composed cell that names a real test")

    problems, _ = check(composed_row(), {})
    if any("composed/softmax/fp32/none" in p and "has no answer" in p for p in problems):
        print("[census:selftest] PASS R15 a declared pair with no judge")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R15 expected the unanswered-cell report, got {problems}")

    problems, _ = check(composed_row(), {"composed/softmax/fp32/none": ["chain:no_such_chain"]})
    if any("does not build" in p for p in problems):
        print("[census:selftest] PASS R15 a cell naming a chain the runner does not build")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R15 expected the unknown-chain report, got {problems}")

    problems, pending = check(composed_row(census_na={"fp32/none": ""}), {})
    if any("needs a written reason" in p for p in problems):
        print("[census:selftest] PASS R15 a declared absence with no reason")
    elif pending:
        failures += 1
        print(f"[census:selftest] FAIL R15 an empty reason must not become pending: {pending}")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R15 expected the missing-reason report, got {problems}")

    problems, pending = check(
        composed_row(census_na={"fp32/none": "no test drives it yet"}), {}
    )
    if problems:
        failures += 1
        print(f"[census:selftest] FAIL R15 a declared absence with a reason: {problems}")
    elif len(pending) != 1:
        failures += 1
        print(f"[census:selftest] FAIL R15 a declared absence should be pending once, got {pending}")
    else:
        print("[census:selftest] PASS R15 a declared absence with a reason is pending, not green")

    problems, _ = check(composed_row(dtype_quant=[]), {})
    if any("declares no dtype_quant" in p for p in problems):
        print("[census:selftest] PASS R15 a composed row that declares no dtypes")
    else:
        failures += 1
        print(f"[census:selftest] FAIL R15 expected the missing-dtype_quant report, got {problems}")

    if failures:
        print(f"[census:selftest] FAIL ({failures} composed fixture(s))", file=sys.stderr)
        return 1
    print(f"[census:selftest] OK (R15: {6} composed fixture(s))")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", default=str(MATRIX), help="matrix.yml to read")
    parser.add_argument("--census", default=str(CENSUS), help="census.json to read")
    parser.add_argument("--strict", action="store_true", help="treat pending (todo-tier) cells as problems")
    parser.add_argument("--emit-census", action="store_true", help="print the census skeleton for the matrix")
    parser.add_argument("--emit-parity", metavar="CELL", help="print a parity stub for one cell")
    parser.add_argument("--selftest", action="store_true", help="prove every rule can fail")
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if args.emit_census:
        return emit_census(args.matrix)
    if args.emit_parity:
        return emit_parity(args.matrix, args.emit_parity)

    problems, pending = run_check(args.matrix, args.census)
    if args.strict:
        problems += [f"census: cell '{key}' is declared but not implemented (--strict)" for key in pending]
        pending = []
    if problems:
        for problem in problems:
            print(f"[census] {problem}", file=sys.stderr)
        print(f"[census] FAIL ({len(problems)} problem(s))", flush=True)
        return 1
    if pending:
        print(f"[census] OK (pending: {len(pending)} unbuilt cell(s), first = {pending[0]})", flush=True)
        return 0
    print("[census] OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
