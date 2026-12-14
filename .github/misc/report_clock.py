#!/usr/bin/env python3
"""A report may only leave the agent after `--min` seconds of uninterrupted work.

Why this exists: a status update that carries no artefact, no failure and no question is not
information, it is interruption. The rule the owner set on 2026-12-14 -- "every report is
preceded by at least twenty minutes of background work" -- is cheap to state and easy to
forget, so it is written here as something the agent has to run, with a verdict it cannot
argue with:

    python3 .github/misc/report_clock.py start      # one line per unit of work
    python3 .github/misc/report_clock.py check      # PASS/FAIL against the 20-minute floor

`check` is deliberately pessimistic: it measures from the start recorded for the *current*
unit, so an agent that restarts the clock by writing a new `start` line cannot shorten the
wait. The log lives under `workspace/` because it is a session artefact, not a repository
fact -- `workspace/` is gitignored and this file must never become a committed timestamp.

为什么要有它：一条既没有产物、也没有失败、也没有问题的状态汇报不是信息，是打扰。业主
2026-12-14 定的规矩——"每一次回显之前至少先跑二十分钟的后台工作"——说出来很便宜，也很
容易忘记，所以把它写成必须运行的命令，并给出一个无法争辩的结论：

    python3 .github/misc/report_clock.py start      # 每一个工作单元记一行
    python3 .github/misc/report_clock.py check      # 对照二十分钟地板给 PASS/FAIL

`check` 故意往保守的方向解释：它只认**当前单元**的起点，所以"再写一行 start 把时钟拨回去"
并不能缩短等待。日志放在 `workspace/` 下，因为它是会话产物而不是仓库事实——`workspace/`
被 gitignore，这个文件也不该变成提交进去的时间戳。
"""
import argparse
import pathlib
import sys
import time

DEFAULT_LOG = pathlib.Path("workspace/qa/report-clock.log")
DEFAULT_MIN_SECONDS = 20 * 60


def read_entries(log):
    """`[(epoch, label)]` in file order; a malformed line is skipped, not fatal."""
    if not log.exists():
        return []
    entries = []
    for line in log.read_text(encoding="utf-8").splitlines():
        parts = line.split(" ", 1)
        if len(parts) != 2:
            continue
        try:
            entries.append((int(parts[0]), parts[1].strip()))
        except ValueError:
            continue
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(description="Enforce the twenty-minute floor between reports.")
    parser.add_argument("action", choices=("start", "check"))
    parser.add_argument("--log", type=pathlib.Path, default=DEFAULT_LOG)
    parser.add_argument("--min", type=int, default=DEFAULT_MIN_SECONDS, dest="floor")
    parser.add_argument("--label", default="work")
    args = parser.parse_args(argv)

    if args.action == "start":
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write(f"{int(time.time())} {args.label}\n")
        print(f"[report-clock] started '{args.label}' at {time.strftime('%H:%M:%S')}")
        return 0

    entries = read_entries(args.log)
    if not entries:
        print("[report-clock] FAIL: no start recorded; a report needs a unit of work behind it")
        return 1
    # Match on the label the caller named, never on the label the log happens to end with: the
    # first version read `started, label = entries[-1]` and so silently checked whatever unit was
    # logged last, which made `--label` decorative.
    #
    # 按调用方点名的标签匹配，而不是日志最后一行写的是什么：第一版用 `started, label =
    # entries[-1]`，于是悄悄检查了最后记录的那个单元，`--label` 成了装饰品。
    starts = [epoch for epoch, name in entries if name == args.label]
    if not starts:
        print(f"[report-clock] FAIL: no start recorded for '{args.label}'; start the unit first")
        return 1
    first = min(starts)
    elapsed = int(time.time()) - first
    if elapsed < args.floor:
        print(f"[report-clock] FAIL: '{args.label}' has run {elapsed}s, floor is {args.floor}s "
              f"({args.floor - elapsed}s to go) -- keep working, do not report")
        return 1
    print(f"[report-clock] PASS: '{args.label}' has run {elapsed}s (floor {args.floor}s), "
          f"latest start {time.strftime('%H:%M:%S', time.localtime(max(starts)))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
