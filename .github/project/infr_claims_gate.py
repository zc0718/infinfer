#!/usr/bin/env python3
"""`infr_claims`: two claims that already went wrong once cannot quietly come back.

Both rules here exist because a document said something the tree could not support, and the
correction lived in a ledger row nobody reads before writing the next paragraph.

R1 -- `nms_v4.tflite`. Five places in the INFR plan stated that it fails to import with
`AttributeError`. It imports (1,136 B -> 384 B, byte-identical to `nms_imported.blob`); that string was
a loader passing the wrong flatbuffer accessor, recorded as G-319. A line may still *mention*
`AttributeError`, but only while also naming G-319 or calling it historical -- otherwise the plan is
claiming a defect that does not exist.

R2 -- the int8 size criterion. The plan promised ">=25% smaller than fp32"; measurement says the same
model quantised by onnxruntime is 22.9% smaller, so that bar asked quantisation for something it does
not deliver. The freeze (G-318) makes **no size claim**, and the arithmetic that would re-open one
lives in `workspace/qa/soc-accel/results/int8_size.json` with a hard-coded epsilon. This rule
recomputes that arithmetic (a threshold nobody computes is how 25% survived as long as it did), and
refuses an int8 size claim in the published surface while the claim flag is false.

两条规则都是"已经错过一次的事不许悄悄回来"：更正如果只活在台账的一行里，下一段文字仍会照抄旧结论。
"""
import argparse
import json
import pathlib
import re
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PLAN = ROOT / "workspace/PLAN-2026-12-02-SOC-ACCEL-AND-INFR.md"
# The numbers live in the tree, not in `workspace/` (gitignored): a gate that reads a file a clean
# clone does not have is a gate that either passes silently or fails on every runner.
# 数字放在树里而不是 `workspace/`（被 gitignore）：读一个全新 clone 没有的文件的闸，要么静默通过、
# 要么在每台 runner 上都红。
SIZE = ROOT / ".github/project/int8_size.json"
PUBLISHED = [ROOT / "README.md", ROOT / ".github/project/claim-basis.json"]


def published_docs():
    docs = [p for p in PUBLISHED if p.is_file()]
    docs.extend(sorted((ROOT / "docs/sphinx/source").rglob("*.rst")))
    docs.extend(sorted((ROOT / "docs/doxygen/dox").rglob("*.dox")))
    return docs


def nms_targets():
    """The published surface always; the local plan when it is present. A rule that only runs on a
    machine with `workspace/` is a rule CI cannot enforce, and a rule that *crashes* without it is
    worse: the first version of this file read the plan unconditionally and the clean-clone CI job
    died with FileNotFoundError before a single check ran.
    公开发布面必查；本机计划存在时一起查。只在有 `workspace/` 的机器上有效的规则，CI 管不住；而
    **没有它就崩**的规则更糟——本文件第一版无条件读计划，干净 clone 上的 CI 在任何检查之前就死在
    FileNotFoundError。"""
    targets = list(published_docs())
    if PLAN.is_file():
        targets.append(PLAN)
    return targets


def check_nms(paths):
    problems = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if "nms_v4" not in line or "AttributeError" not in line:
                continue
            if "G-319" in line or "历史" in line or "误报" in line:
                continue
            # A path outside the tree (the selftest's own sample) has no relative form; naming it as
            # given is enough and keeps the message honest.
            # 树外的路径（自检自己的样本）没有相对形式；按原样点名即可，也免得消息说谎。
            try:
                where = path.relative_to(ROOT)
            except ValueError:
                where = path
            problems.append(f"{where}:{number}: states the nms_v4 AttributeError without citing G-319")
    return problems


def _size_ratio_claim(line: str) -> bool:
    """True when a line makes a numeric int8 size-win claim in `x`/`×` form."""
    if not re.search(r"int8", line, re.IGNORECASE):
        return False
    if not re.search(r"size|smaller|compress|shrink|\bwin\b|byte", line, re.IGNORECASE):
        return False
    return bool(re.search(r"\b\d+(?:\.\d+)?\s*[xX×]\b", line))


def check_size():
    problems = []
    if not SIZE.is_file():
        return [f"{SIZE.relative_to(ROOT)}: missing; the int8 criterion has no computable home"]
    data = json.loads(SIZE.read_text(encoding="utf-8"))
    epsilon = data.get("epsilon")
    # The epsilon must be a number, not a symbol or a string: the whole point of retiring 25% is that
    # a threshold nobody can compute is a threshold nobody can fail.
    # epsilon 必须是数，不能是符号或字符串：退休 25% 的全部理由就是"没人能算的阈值等于没人会失败的阈值"。
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool):
        problems.append("epsilon is not a hard-coded number")
        return problems
    if not 0.0 < epsilon <= 0.25:
        problems.append(f"epsilon {epsilon} is outside (0, 0.25]")
    estimate = data.get("int8_estimate_bytes")
    baseline = data.get("same_model_onnx_int8_bytes")
    if not isinstance(estimate, int) or not isinstance(baseline, int):
        problems.append("int8_estimate_bytes / same_model_onnx_int8_bytes must be integers")
        return problems
    limit = baseline * (1.0 + float(epsilon))
    if estimate > limit:
        problems.append(f"the int8 estimate {estimate} B exceeds the criterion {limit:.0f} B "
                        f"(baseline {baseline} x (1 + {epsilon}))")
    # No published claim while the flag says none: this is the rule that would have caught the 25%
    # statement being copied into the docs.
    # 标志位为"无声明"时公开发布面不得出现声明：这条规则正是当初把 25% 抄进 docs 时该拦住的那条。
    if data.get("claim_made_in_public_docs") is False:
        for path in published_docs():
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if (re.search(r"int8", line, re.IGNORECASE) and re.search(r"25\s*%|1\s*%", line)) \
                        or _size_ratio_claim(line):
                    problems.append(f"{path.relative_to(ROOT)}:{number}: int8 size claim in the "
                                    f"published surface while claim_made_in_public_docs is false")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove both rules can fail")
    args = parser.parse_args()

    if args.selftest:
        import tempfile

        problems = []
        saved_size = SIZE.read_text(encoding="utf-8")
        scratch = pathlib.Path(tempfile.mkdtemp(prefix="infr-claims-"))
        try:
            # R1 against a file this selftest owns, so it runs on a clean clone too.
            # R1 对着本自检自己拥有的文件跑，于是在干净 clone 上也成立。
            sample = scratch / "plan.md"
            sample.write_text("| x | `nms_v4.tflite` 仍报 `AttributeError` |\n", encoding="utf-8")
            if not check_nms([sample]):
                problems.append("R1 did not fail on a line that lost its G-319 citation")
            sample.write_text("| x | `nms_v4.tflite` 可用（G-319；旧 `AttributeError` 是历史误报） |\n",
                              encoding="utf-8")
            if check_nms([sample]):
                problems.append("R1 failed on a line that does cite G-319")

            # R2: an estimate past the limit must fail.
            data = json.loads(saved_size)
            data["int8_estimate_bytes"] = int(data["same_model_onnx_int8_bytes"] * 2)
            SIZE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if not any("exceeds the criterion" in p for p in check_size()):
                problems.append("R2 did not fail on an estimate past the limit")
            SIZE.write_text(saved_size, encoding="utf-8")

            if not _size_ratio_claim("the fp32-to-int8 size win is 2.58x"):
                problems.append("R2 did not recognise a 2.58x int8 size-win claim")
            if _size_ratio_claim("an int8 tensor is 49×40 on the board"):
                problems.append("R2 treated a tensor dimension as a size-win claim")
        finally:
            SIZE.write_text(saved_size, encoding="utf-8")
            shutil.rmtree(scratch, ignore_errors=True)
        if problems:
            for problem in problems:
                print(f"[infr_claims] selftest FAIL {problem}")
            return 1
        print("[infr_claims] selftest OK (R1 and R2 each fail on their own fixture)")
        return 0

    problems = check_nms(nms_targets()) + check_size()
    for problem in problems:
        print(f"[infr_claims] {problem}")
    if problems:
        print(f"[infr_claims] FAIL ({len(problems)} problem(s))")
        return 1
    print("[infr_claims] OK (2 check(s): nms_v4 unified on G-319, int8 criterion computable)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
