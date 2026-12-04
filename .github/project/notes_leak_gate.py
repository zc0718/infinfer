#!/usr/bin/env python3
"""The engineering notebook is not a claim: keep its Renode ratios out of the published surfaces.

**Why this gate exists.** `PLAN-2026-12-02-SOC-ACCEL-AND-INFR.md` §2.3 draws a hard line: the SoC/Renode
A/B ratios live in `workspace/qa/soc-accel/notebook.md` and `results/*.json`, and they never enter
`claim-basis.json`, `docs/`, `README.md` or the evidence side of `gaps.md`. The reason is not modesty.
Those numbers come from a non-cycle-accurate emulator, they answer "does this direction exist" and not
"how fast is it", and the moment one appears in a guide an integrator reads it as a promise. The plan
also says, in so many words, that `gaps.md` may carry exactly one sentence about this -- "no silicon
performance evidence" -- and no number.

A rule with no gate is a wish. This one is cheap because the markers are unambiguous: the recorded
vocabulary (`ratio_vs_scalar`, `ratio_vs_reference`, `soc-accel-renode`) appears in the notebook and
nowhere else, so a hit on a published surface is not a judgement call.

  L1 the three markers never appear in `claim-basis.json`, `README.md`, or any `.rst` / `.md` under
     `docs/`.
  L2 the same three markers never appear in `gaps.md` **when it exists** (it is gitignored, so on a
     clean clone there is nothing to scan and the rule says so out loud rather than passing quietly).
  L3 the allowed surface is structural, not textual: the gate simply never scans `workspace/qa/**` or
     the plan itself, which is where those numbers are supposed to live.

**What it cannot do.** It does not judge prose. A guide could restate a ratio in words ("about thirteen
times faster on the RVV kernel") and pass. That is a known hole, kept because the alternative -- a
keyword sweep loose enough to catch paraphrases -- would redden on honest sentences and get switched
off within a week. The markers exist so that the *mechanical* leaks are impossible; the rest is review.

为什么需要它：计划 §2.3 把"Renode 比值只进工程笔记、永不进 claim/docs/README/台账证据行"写成硬边界，
理由不是谦虚——那些数来自非周期精确的模拟器，回答的是"方向存不存在"，不是"有多快"；一旦它出现在
集成方会读的指南里，就会被当成承诺。规矩没有门禁就只是愿望。这个门的判据不含判断：`ratio_vs_scalar`、
`ratio_vs_reference`、`soc-accel-renode` 三个标记只出现在笔记本里，出现在发布面就是泄漏。它不判文风：
把比值换成文字（"大约快十三倍"）能过关，这是已知的洞，保留它是因为另一种做法（松到能抓改写的关键词
扫描）会在诚实句子上报红，然后一周内被人关掉。
"""
import argparse
import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]

#: The recorded vocabulary of the notebook. They are unambiguous by construction: nothing else in this
#: repository has a reason to spell them.
MARKERS = ("ratio_vs_scalar", "ratio_vs_reference", "soc-accel-renode")

#: Surfaces an integrator reads. A hit here is a leak, not a style question.
PUBLISHED = (".github/project/claim-basis.json", "README.md")

#: Directories whose `.rst` / `.md` files are published documentation.
DOC_DIRS = ("docs",)

#: The gitignored ledger -- co-written, append-only, and quoted by other people, so it counts as
#: published for this purpose. Absent on a clean clone.
LEDGER = "workspace/audit/gaps.md"

#: Where the numbers are *supposed* to live. Named so the selftest can prove the gate ignores them.
ALLOWED_PREFIXES = ("workspace/qa/", "workspace/PLAN-")


def published_files(root):
    """Every file whose text an integrator can read, relative to `root`."""
    found = []
    for rel in PUBLISHED:
        path = root / rel
        if path.is_file():
            found.append(path)
    for rel_dir in DOC_DIRS:
        base = root / rel_dir
        if base.is_dir():
            found.extend(sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in (".rst", ".md")))
    return found


def scan(root, files, problems):
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as err:
            problems.append(f"L1 cannot read {path.relative_to(root)}: {err}")
            continue
        for marker in MARKERS:
            if marker in text:
                line = next(i for i, l in enumerate(text.splitlines(), 1) if marker in l)
                problems.append(
                    f"L1 {path.relative_to(root)}:{line} carries `{marker}`. Those ratios belong in "
                    "workspace/qa/soc-accel/notebook.md -- a published surface turns a development "
                    "yardstick into a promise the emulator cannot keep")


def check(root):
    problems = []
    scan(root, published_files(root), problems)
    ledger = root / LEDGER
    if ledger.is_file():
        scan(root, [ledger], problems)
    else:
        print(f"[notes-leak] SKIP {LEDGER} is absent (workspace/ is gitignored): the ledger half of the "
              "rule has nothing to scan on a clean clone")
    # L3: the allowed surface is stated, not assumed -- a grep over the whole tree would redden on the
    # notebook itself, which is the one place these numbers are the point.
    allowed = [p for p in ALLOWED_PREFIXES if (root / p).exists()]
    print(f"[notes-leak] allowed surface (never scanned): {', '.join(allowed) if allowed else '(none present)'}")
    return problems


def selftest():
    """A gate that cannot be shown to fail is a gate nobody should trust."""
    base = pathlib.Path(tempfile.mkdtemp(prefix="notes-leak-"))
    try:
        cases = []
        # L1 red: a marker in README.md.
        clean = base / "clean"
        (clean / "docs" / "sphinx" / "source").mkdir(parents=True)
        (clean / "README.md").write_text("# project\n\nNo numbers here.\n", encoding="utf-8")
        (clean / "docs" / "sphinx" / "source" / "guide.rst").write_text("A guide.\n", encoding="utf-8")
        (clean / ".github" / "project").mkdir(parents=True)
        (clean / ".github" / "project" / "claim-basis.json").write_text('{"claims": []}\n', encoding="utf-8")
        cases.append(("L1 a clean tree is green", clean, False))

        dirty = base / "dirty-readme"
        shutil.copytree(clean, dirty)
        (dirty / "README.md").write_text("# project\n\nSee ratio_vs_reference for the numbers.\n",
                                         encoding="utf-8")
        cases.append(("L1 a marker in README.md is red", dirty, True))

        doc = base / "dirty-doc"
        shutil.copytree(clean, doc)
        (doc / "docs" / "sphinx" / "source" / "guide.rst").write_text(
            "We reached soc-accel-renode parity.\n", encoding="utf-8")
        cases.append(("L1 a marker in docs/ is red", doc, True))

        claim = base / "dirty-claim"
        shutil.copytree(clean, claim)
        (claim / ".github" / "project" / "claim-basis.json").write_text(
            '{"claims": [{"name": "ratio_vs_scalar"}]}\n', encoding="utf-8")
        cases.append(("L1 a marker in claim-basis.json is red", claim, True))

        ledger = base / "dirty-ledger"
        shutil.copytree(clean, ledger)
        (ledger / "workspace" / "audit").mkdir(parents=True)
        (ledger / "workspace" / "audit" / "gaps.md").write_text(
            "| G-1 | t | ratio_vs_reference | v |\n", encoding="utf-8")
        cases.append(("L2 a marker in gaps.md is red", ledger, True))

        # L3: the same marker in the place it belongs must NOT redden -- this is the rule that keeps the
        # gate from being "delete the notebook to go green".
        allowed = base / "allowed"
        shutil.copytree(clean, allowed)
        (allowed / "workspace" / "qa" / "soc-accel").mkdir(parents=True)
        (allowed / "workspace" / "qa" / "soc-accel" / "notebook.md").write_text(
            "| case | ratio_vs_reference |\n", encoding="utf-8")
        cases.append(("L3 the same marker in workspace/qa is green", allowed, False))

        failures = 0
        for label, tree, want_red in cases:
            problems = check(tree)
            got_red = bool(problems)
            if got_red != want_red:
                failures += 1
                print(f"[notes-leak] FAIL {label}: expected {'red' if want_red else 'green'}, got "
                      f"{'red' if got_red else 'green'}")
                for problem in problems:
                    print(f"[notes-leak]   {problem}")
            else:
                print(f"[notes-leak] PASS {label}")
        return 0 if failures == 0 else 1
    finally:
        shutil.rmtree(base, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true", help="prove the rule can fail, and can pass")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()

    problems = check(ROOT)
    if problems:
        for problem in problems:
            print(f"[notes-leak] FAIL {problem}")
        return 1
    scanned = len(published_files(ROOT))
    print(f"[notes-leak] OK {scanned} published file(s) carry none of {', '.join(MARKERS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
