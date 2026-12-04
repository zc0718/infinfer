#!/usr/bin/env python3
"""Hold the float convolution backend's thread-pool decision to the evidence it came from.

**Why this script exists.** `src/backend/xnnpack_policy.c` carries two numbers -- the multiply-accumulate
count at which a convolution becomes worth the thread pool, and the pool width the compiled-in default
caps at -- and a comment saying where they came from. A comment cannot fail, so the numbers could drift
while the comment stayed true-looking. That is the failure mode every "we measured this once" decision
has, and on 2026-12-04 it actually happened: the shipped pair was a gate measured at 128 workers and a
pool that had since been capped at 8, i.e. **two different arrangements glued together**.

**What it is not.** It does not measure. Measuring needs an uninstrumented Release build and a quiet
machine, and a gate that times things on a shared CI runner fails for reasons that have nothing to do
with the code (S3.7: timing never enters CI). This reads the *recorded* points, recomputes the bracket
each set defines, and fails when the source disagrees with the active set:

  P1 the fixture parses, `schema: 2`, `active_set` names one of the sets, every set carries
     `id` / `role` / `pool_width` and points with `macs` / `no_pool_ns` / `pool_ns`, and `macs` is
     strictly ascending inside every set (a duplicated or unordered point is a typo that moves a
     bracket).
  P2 every set has at least one measured loser and one measured winner. A set with only winners
     cannot place a gate: "above every loser" would be vacuous.
  P3 the **active** set's declared `gate_macs` sits strictly inside its bracket. On an edge it would
     encode an interpolation nobody performed; outside it means a measured point is being ignored.
  P4 the three constants in `src/backend/xnnpack_policy.c` equal what the **active** set implies, so
     the binary and the fixture cannot tell different stories. `--write` is the one-command rebuild.
  P5 the active gate is **exactly half the smallest winner** -- the same rule `infr_backend_policy_mint`
     applies on a device. Two rules for the same decision is how the compiled default and a provisioned
     blob would end up disagreeing about the same bracket.

Why sets and not one list: the pool width moves the crossover by more than an order of magnitude
(measured: 8 workers win 2-6x where 128 workers lose 5-10x), so the width is part of the arrangement
and a point measured at one width says nothing about another. The historical 128-wide set is kept
because S3.6's gate came from it and because it is the evidence that a wide pool is a loss; the active
set is the one the compiled default is minted from, and it is checked; the others are only checked for
shape.

`--write` recomputes the constants from the active set and rewrites exactly those three lines; the
rewrite is a maintainer step (S3.7: the table is regenerated, then read by a human) -- CI only runs
`--check`.

这个脚本存在的原因：`src/backend/xnnpack_policy.c` 携带两个数字（卷积大到值得用线程池的乘加次数、
编译默认池宽度的上限），以及一句说明出处的话。注释不会失败，于是数字可以漂走而注释看着仍然成立。
2026-12-04 就真的发生了：出厂的是一对"在 128 宽池上量的门限 + 后来被封到 8 的池宽"，也就是**两种
排法粘在一起**。它只读**记录下来的**点、重算每个集合定义的区间，并在源码与**活动集合**不一致时报红。
为什么分集合：池宽度会把交叉点移动一个数量级以上（实测 8 宽赢 2-6 倍的地方、128 宽亏 5-10 倍），
所以宽度是排法的一部分；**活动集合**是编译默认的出处、会被 P3/P4/P5 检查，其余集合只查形状。
"""
import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
POINTS = pathlib.Path(__file__).resolve().parent / "xnnpack_policy_points.json"
POLICY_C = ROOT / "src" / "backend" / "xnnpack_policy.c"

#: The three constants the generator owns. The names are the contract: a rename here that the C file
#: does not follow shows up as "no match", not as a silently skipped check.
CONSTANTS = {
    "MAX_MEASURED_LOSER": "INFR_POLICY_MAX_MEASURED_LOSER",
    "MIN_MEASURED_WINNER": "INFR_POLICY_MIN_MEASURED_WINNER",
    "GATE": "INFR_POLICY_MIN_MACS",
}


def load(path=POINTS):
    """Read the fixture and return (data, sets, active set, declared gate). Problems raise SystemExit."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"[policy] FAIL P1 cannot read {path}: {err}")
    if data.get("schema") != 2:
        raise SystemExit(f"[policy] FAIL P1 {path} declares schema {data.get('schema')!r}, expected 2")
    sets = data.get("sets") or []
    if not sets:
        raise SystemExit(f"[policy] FAIL P1 {path} has no sets")
    ids = [s.get("id") for s in sets]
    for want in ("id", "role", "pool_width", "gate_macs"):
        if any(not isinstance(s.get(want), (str, int)) for s in sets):
            raise SystemExit(f"[policy] FAIL P1 every set needs '{want}'")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"[policy] FAIL P1 set ids are not unique: {ids}")
    for s in sets:
        points = s.get("points") or []
        if not points:
            raise SystemExit(f"[policy] FAIL P1 set {s['id']} has no points")
        for i, point in enumerate(points):
            missing = [k for k in ("macs", "no_pool_ns", "pool_ns") if not isinstance(point.get(k), int)]
            if missing:
                raise SystemExit(f"[policy] FAIL P1 set {s['id']} point {i} is missing: {', '.join(missing)}")
            spread = [k for k in ("ratio_min", "ratio_max") if not isinstance(point.get(k), (int, float))]
            if spread:
                raise SystemExit(
                    f"[policy] FAIL P1 set {s['id']} point {i} has no {'/'.join(spread)}; a point without "
                    "its spread cannot be called firm, and a bracket built from a single-run ratio is a coin flip")
            if point["ratio_min"] > point["ratio_max"]:
                raise SystemExit(
                    f"[policy] FAIL P1 set {s['id']} point {i} has ratio_min {point['ratio_min']} > "
                    f"ratio_max {point['ratio_max']}; an inverted spread is a typo, and a typo here moves "
                    "a bracket")
        macs = [p["macs"] for p in points]
        if any(b <= a for a, b in zip(macs, macs[1:])):
            raise SystemExit(f"[policy] FAIL P1 set {s['id']} points are not strictly ascending: {macs}")
    active_id = data.get("active_set")
    active = next((s for s in sets if s["id"] == active_id), None)
    if active is None:
        raise SystemExit(f"[policy] FAIL P1 active_set {active_id!r} names no set; have {ids}")
    return data, sets, active


def classify(point, band):
    """`worse`, `better`, or `unstable` -- and the rule is deliberately strict.

    A point counts for a side only when **every** sweep agrees with that side (its whole min..max ratio
    outside the noise band), not when its median does. A single sweep would have called a straddling
    point a winner or a loser, and that coin flip would then be written into a file that outlives the
    run -- which is exactly the failure this script exists to prevent.

    一个点只有在**每一轮**都站在同一侧时才算那一侧的证据（整个 min..max 落在噪声带之外），
    而不是中位数站住就算。
    """
    if point["ratio_min"] > 1.0 + band:
        return "worse"
    if point["ratio_max"] < 1.0 - band:
        return "better"
    return "unstable"


def bracket(points, band):
    """(largest firm loser, smallest firm winner, unstable macs), in MACs."""
    losers = [p["macs"] for p in points if classify(p, band) == "worse"]
    winners = [p["macs"] for p in points if classify(p, band) == "better"]
    unstable = [p["macs"] for p in points if classify(p, band) == "unstable"]
    return (max(losers) if losers else None), (min(winners) if winners else None), unstable


def read_constants(path=POLICY_C):
    """The three `#define`s as written in the C file, or SystemExit when one is missing."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as err:
        raise SystemExit(f"[policy] FAIL P4 cannot read {path}: {err}")
    found = {}
    for key, name in CONSTANTS.items():
        match = re.search(rf"^#define\s+{name}\s+\(\(uint64_t\)(\d+)\)\s*$", text, re.M)
        if not match:
            raise SystemExit(
                f"[policy] FAIL P4 {path.name} has no `#define {name} ((uint64_t)<number>)` line; "
                "the generator owns that line and cannot check it when it is not in the expected form")
        found[key] = int(match.group(1))
    return found


def report_set(entry, marker):
    """One set, as a table someone can read next to the numbers in `gaps.md`."""
    provenance = entry.get("provenance") or {}
    print(f"[policy] {marker} {entry['id']} (role {entry['role']}, pool width {entry['pool_width']}, "
          f"{provenance.get('build', '?')} on {provenance.get('host_arch', '?')} "
          f"{provenance.get('date', '?')}, instrumented: {provenance.get('instrumentation', '?')})")
    print(f"[policy]   {'MACs':>12}  {'no pool':>10}  {'pool':>10}  {'pool / no pool':>15}")
    band = (entry.get("provenance") or {}).get("noise_band", 0.05)
    for point in entry["points"]:
        verdict = classify(point, band)
        print(f"[policy]   {point['macs']:>12,}  {point['no_pool_ns']:>10,}  {point['pool_ns']:>10,}  "
              f"{point['ratio_min']:>7.2f}..{point['ratio_max']:<7.2f}x {verdict}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the source against the evidence (default)")
    mode.add_argument("--write", action="store_true", help="recompute the constants and rewrite them in place")
    parser.add_argument("--points", type=pathlib.Path, default=POINTS, help="the recorded sweeps to read")
    parser.add_argument("--source", type=pathlib.Path, default=POLICY_C, help="the C unit the generator owns")
    args = parser.parse_args(argv)

    data, sets, active = load(args.points)
    problems = []

    # P2 -- every set has both sides, because a set that cannot place a gate is not evidence for one.
    brackets = {}
    for s in sets:
        band = (s.get("provenance") or {}).get("noise_band", 0.05)
        loser, winner, unstable = bracket(s["points"], band)
        brackets[s["id"]] = (loser, winner)
        if unstable:
            print(f"[policy] set {s['id']}: {len(unstable)} point(s) straddle the noise band and are "
                  f"excluded from the bracket: {unstable}")
        if loser is None or winner is None:
            problems.append(f"P2 set {s['id']} has no measured {'loser' if loser is None else 'winner'}; "
                            "a bracket needs both sides")

    max_loser, min_winner = brackets[active["id"]]
    gate = active.get("gate_macs")
    if max_loser is not None and min_winner is not None:
        if not (max_loser < gate < min_winner):
            problems.append(f"P3 active gate {gate:,} is not strictly inside the bracket "
                            f"({max_loser:,} .. {min_winner:,}); a gate on an edge interpolates, a gate "
                            "outside ignores a measurement")
        # P5 -- the rule `infr_backend_policy_mint` applies, so the compiled default and a provisioned
        # blob cannot disagree about what a bracket means.
        if gate != min_winner // 2:
            problems.append(f"P5 active gate {gate:,} is not half the smallest winner "
                            f"({min_winner // 2:,}); the compiled default must be what `mint` would produce")

        declared = read_constants(args.source)
        expected = {"MAX_MEASURED_LOSER": max_loser, "MIN_MEASURED_WINNER": min_winner, "GATE": gate}
        drift = {k: (declared[k], expected[k]) for k in expected if declared[k] != expected[k]}
        if drift:
            detail = ", ".join(f"{CONSTANTS[k]} is {was:,}, evidence says {now:,}" for k, (was, now) in drift.items())
            # P4 is the one problem `--write` exists to repair, so it is reported but not a reason to
            # refuse the repair. Everything else (P1/P2/P3/P5) says the evidence itself is unusable, and
            # rewriting constants from unusable evidence is how a decision gets baked in wrongly.
            #
            # P4 正是 `--write` 要修的那一类，所以只报告、不作为拒绝的理由。其余问题（P1/P2/P3/P5）说的
            # 是**证据本身**不可用，而用不可用的证据重写常量，正是"决策被错着固化"的方式。
            print(f"[policy] drift P4 {args.source.relative_to(ROOT)} disagrees with the active set: {detail}")
            if not args.write:
                problems.append(f"P4 {args.source.relative_to(ROOT)} disagrees with the active set: {detail}")

    if problems:
        for problem in problems:
            print(f"[policy] FAIL {problem}")
        if args.write:
            print("[policy] refusing --write: the evidence is unusable; fix P1/P2/P3/P5 first")
        return 1

    for s in sets:
        report_set(s, "active" if s is active else "set   ")
        loser, winner = brackets[s["id"]]
        print(f"[policy]   bracket: ({loser:,} los .. {winner:,} win], declared gate {s['gate_macs']:,}"
              f"{'' if s is active else ' (history, not enforced)'}")

    if args.write:
        text = args.source.read_text(encoding="utf-8")
        expected = {"MAX_MEASURED_LOSER": max_loser, "MIN_MEASURED_WINNER": min_winner, "GATE": gate}
        for key, name in CONSTANTS.items():
            text = re.sub(rf"^(#define\s+{name}\s+\(\(uint64_t\))\d+(\)\s*)$",
                          rf"\g<1>{expected[key]}\g<2>", text, flags=re.M)
        args.source.write_text(text, encoding="utf-8")
        print(f"[policy] wrote the constants back into {args.source.relative_to(ROOT)}")

    print("[policy] PASS P1 shape, P2 both sides in every set, P3 gate strictly inside, "
          "P4 source agrees with the active set, P5 gate is half the smallest winner")
    return 0


if __name__ == "__main__":
    sys.exit(main())
