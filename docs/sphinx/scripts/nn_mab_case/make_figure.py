#!/usr/bin/env python3
"""Render the NN+MAB showcase figure from a demo run's trace and the yield CSV."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WARMUP = 22
D2 = 1.9
D10 = 7.5


def load_yields(path: pathlib.Path):
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(line for line in stream if line.strip() and not line.startswith("#"))
        next(reader)
        for record in reader:
            rows.append((dt.datetime.strptime(record[0], "%m/%d/%Y"),
                         float(record[1]) / 100.0, float(record[2]) / 100.0, float(record[3]) / 100.0))
    rows.sort(key=lambda item: item[0])
    return rows


def arm_returns(rows):
    out = []
    for t in range(WARMUP, len(rows)):
        p = rows[t - 1]
        c = rows[t]
        out.append((p[1] / 252.0, p[2] / 252.0 - D2 * (c[2] - p[2]), p[3] / 252.0 - D10 * (c[3] - p[3])))
    return out


def curve_from_returns(returns, pick=None):
    wealth = 1.0
    values = []
    for t, arm_ret in enumerate(returns):
        r = arm_ret if pick is None else arm_ret[pick]
        if pick is None:
            r = sum(arm_ret) / 3.0
        wealth *= 1.0 + r
        values.append(wealth)
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=pathlib.Path)
    parser.add_argument("--trace", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    rows = load_yields(args.data)
    returns = arm_returns(rows)
    trace = []
    with args.trace.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for record in reader:
            trace.append((dt.datetime.strptime(record["date"], "%m/%d/%Y"), int(record["arm"]),
                          float(record["wealth"])))
    equal = curve_from_returns(returns)
    fixed_cash = curve_from_returns(returns, 0)
    dates = [row[0] for row in trace]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.0))
    left.plot(dates, [row[2] for row in trace], label="neural UCB", linewidth=1.5)
    left.plot(dates, fixed_cash[:len(dates)], label="fixed cash", linewidth=1.2, linestyle="--")
    left.plot(dates, equal[:len(dates)], label="equal weight", linewidth=1.2, linestyle=":")
    left.set_title("Cumulative wealth (host, duration proxy)")
    left.set_ylabel("wealth (start = 1.0)")
    left.legend(frameon=False, fontsize=8)
    left.grid(alpha=0.2)

    window = 60
    shares = [[0.0, 0.0, 0.0] for _ in dates]
    counts = [0, 0, 0]
    for i, (_date, arm, _wealth) in enumerate(trace):
        counts[arm] += 1
        if i >= window:
            counts[trace[i - window][1]] -= 1
        shares[i] = [c / min(i + 1, window) for c in counts]
    right.stackplot(dates, [s[0] for s in shares], [s[1] for s in shares], [s[2] for s in shares],
                    labels=["cash", "2-year", "10-year"], alpha=0.75)
    right.set_ylim(0.0, 1.0)
    right.set_title(f"Neural UCB arm shares ({window}-day rolling)")
    right.set_ylabel("share")
    right.legend(loc="upper right", frameon=False, fontsize=8)
    right.grid(alpha=0.15)
    for axis in (left, right):
        axis.tick_params(axis="x", labelrotation=30, labelsize=7)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
