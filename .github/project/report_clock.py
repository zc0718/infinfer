#!/usr/bin/env python3
"""A **status** report may only leave the agent after twenty minutes of work on the unit.

Why this exists: a status update that carries no artefact, no failure and no question is not
information, it is interruption. What the rule must not do is block the two reports that *are*
information -- a delivered commit and a red -- because a turn can end before the floor is reached
and waiting for it would trade a real deliverable for a timer.

So the floor is attached to the report's **kind**:

    start   a unit of work begins (one line per session; several sessions accumulate)
    stop    that stretch of work ends
    check --status          the gate: FAIL until the accumulated time reaches the floor
    check --deliver|--red   allowed at any time, and printed with the elapsed time so the
                            twenty-minute figure stays in view instead of being quietly bypassed

`workspace/qa/report-clock.log` is a session artefact (`workspace/` is gitignored) and must never
become a committed timestamp.

为什么要有它：一条既没有产物、也没有失败、也没有问题的状态汇报不是信息，是打扰。但规矩不能
block 掉那两种**确实是信息**的汇报——已交付的提交与红灯——因为一个回合可能在到达地板之前就
结束，为了计时器而扣住真产物是本末倒置。

于是地板挂在汇报的**种类**上：

    start   一个工作单元开始（每一段会话一行；多段会累计）
    stop    这一段结束
    check --status          门禁：累计时长没到地板就 FAIL
    check --deliver|--red   任何时刻都允许，并把已累计时长一起打出来，让二十分钟这个数
                            继续留在视野里，而不是被悄悄绕开

`workspace/qa/report-clock.log` 是会话产物（`workspace/` 被 gitignore），不该变成提交进去的
时间戳。
"""
import argparse
import pathlib
import sys
import time

DEFAULT_LOG = pathlib.Path("workspace/qa/report-clock.log")
DEFAULT_MIN_SECONDS = 20 * 60


def read_entries(log):
    """`[(epoch, kind, label)]`, kind is `+` (start) or `-` (stop).

    Two spellings are accepted because the first version wrote `<epoch> <label>` with no kind; a
    log that already exists must keep meaning "a start", not be silently re-read as something else.

    接受两种写法，因为第一版写的是 `<epoch> <label>`、没有种类；已经存在的日志必须继续表示
    "一次 start"，而不是被悄悄读成别的。
    """
    if not log.exists():
        return []
    entries = []
    for line in log.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            epoch = int(parts[0])
        except ValueError:
            continue
        if len(parts) >= 3 and parts[1] in ("+", "-"):
            entries.append((epoch, parts[1], " ".join(parts[2:])))
        else:
            entries.append((epoch, "+", " ".join(parts[1:])))
    return entries


def accumulated(entries, label, now):
    """Seconds of closed stretches for `label`, plus the open one if it is still running."""
    opened = None
    total = 0
    for epoch, kind, name in entries:
        if name != label:
            continue
        if kind == "+":
            if opened is None:
                opened = epoch
        elif opened is not None:
            total += max(0, epoch - opened)
            opened = None
    if opened is not None:
        total += max(0, now - opened)
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description="Twenty-minute floor for status reports.")
    parser.add_argument("action", choices=("start", "stop", "check"))
    parser.add_argument("--log", type=pathlib.Path, default=DEFAULT_LOG)
    parser.add_argument("--min", type=int, default=DEFAULT_MIN_SECONDS, dest="floor")
    parser.add_argument("--label", default="work")
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--status", action="store_true", help="a report with no artefact: gated")
    kind.add_argument("--deliver", action="store_true", help="a report carrying a commit: allowed")
    kind.add_argument("--red", action="store_true", help="a report about a failure: allowed")
    args = parser.parse_args(argv)
    now = int(time.time())

    if args.action in ("start", "stop"):
        args.log.parent.mkdir(parents=True, exist_ok=True)
        mark = "+" if args.action == "start" else "-"
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write(f"{now} {mark} {args.label}\n")
        print(f"[report-clock] {'started' if mark == '+' else 'stopped'} '{args.label}' at "
              f"{time.strftime('%H:%M:%S')}")
        return 0

    entries = read_entries(args.log)
    total = accumulated(entries, args.label, now)
    where = f"'{args.label}' has {total}s of work"
    if args.deliver or args.red:
        print(f"[report-clock] PASS ({'deliver' if args.deliver else 'red'}): {where}, floor "
              f"{args.floor}s -- a report that carries an artefact or a failure is not a status update")
        return 0
    if total >= args.floor:
        print(f"[report-clock] PASS: {where} (floor {args.floor}s)")
        return 0
    print(f"[report-clock] FAIL: {where}, floor is {args.floor}s ({args.floor - total}s to go) -- "
          f"keep working, or report only with --deliver/--red")
    return 1


if __name__ == "__main__":
    sys.exit(main())
