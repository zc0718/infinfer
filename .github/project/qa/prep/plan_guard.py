#!/usr/bin/env python3
"""Catch a **lost update** in the shared process documents: an anchor that existed and no longer does.

**Why this exists.** On 2026-12-04 two sessions were writing this repository at once, and one of them
read `PLAN-2026-12-02-SOC-ACCEL-AND-INFR.md`, edited it, and wrote the whole file back -- dropping
several sections the other had added minutes earlier. Nothing failed. The plan looked fine; the
missing part was simply absent, and only a human re-reading it noticed. `§0.10` already said "no
whole-file rewrites"; that rule had no way to tell whether it had been followed.

**What it watches.** Not the prose -- a guard that fails on every reworded sentence gets switched
off. Only the **anchors**: markdown headings (`#`-lines) and, in the ledger, the `| G-NNN |` row ids.
Anchors are the things whose disappearance means "a part of the document is gone", and they are stable
under ordinary editing.

  `--snapshot`  record the current anchors of every watched document (run this after an intended
                deletion or rename; that is the "I meant it" signal)
  `--check`     fail when an anchor that was recorded is no longer present (the default)

**What it cannot know.** A legitimate rename and a lost update look identical; that is why the repair
is a human decision and the snapshot is a separate command rather than something `--check` does
silently. It also cannot see loss that happened *before* the last snapshot -- take one right after you
finish a piece of work.

**In CI it does nothing**, on purpose: `workspace/` is gitignored, so a clean clone has no documents
to guard. A check that quietly passes where it has nothing to check is a check that lies, so this one
says so out loud.

存在理由：2026-12-04 两个 session 同时写本仓，其中一个读了 `PLAN-2026-12-02-SOC-ACCEL-AND-INFR.md`、
改完**整文件写回**，把另一个几分钟前加的几节丢掉了。没有任何东西报错——计划看起来是好的，缺的那部分
就是不在，只有人重读才发现。§0.10 早就写了"禁止整文件重写"，但那条规矩没有办法判断它有没有被遵守。
它只盯**锚点**（markdown 标题行、台账里的 `| G-NNN |` 行 id），不盯正文：一个每次改句都报红的守卫
会被人关掉。合法改名与丢更新长得一样，所以修法是人的决定，`--snapshot` 是单独的命令而不是 `--check`
偷偷做的事。在 CI 里它什么都不做：`workspace/` 被 gitignore，干净 clone 没有被守护的文档——在那里
悄悄通过的检查是在撒谎，所以它明确说出来。
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]

#: The documents two sessions co-write. Paths are relative to the repository root and all live under
#: the gitignored `workspace/`, which is why the check skips (loudly) where they are absent.
WATCHED = (
    "workspace/PLAN-2026-11-25.md",
    "workspace/PLAN-2026-12-02-SOC-ACCEL-AND-INFR.md",
    "workspace/audit/gaps.md",
)

#: Where the last snapshot lives. Under `workspace/audit/` so it travels with the documents (and stays
#: out of git with them).
SNAPSHOT = ROOT / "workspace" / "audit" / ".plan-anchors.json"

_LEDGER_ROW = re.compile(r"^\|\s*(G-\d+)\s*\|")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
#: This project's plans mark their sub-sections with **bold lead lines**, not `####`, so a guard that
#: only watched headings would have missed the 2026-12-04 loss entirely -- the sections that vanished
#: were bold-lead paragraphs. They are anchors for the same reason headings are: their disappearance
#: means a part of the document is gone.
#:
#: 本仓的计划用**粗体首行**当小节标题（不是 `####`），所以只盯标题的守卫会完全漏掉 2026-12-04 那次
#: 丢失——丢掉的正是粗体首行的段落。它们和标题是同一类锚点：消失就意味着文档少了一块。
_BOLD_LEAD = re.compile(r"^\*\*([^*]{4,160})")
#: Work-breakdown rows (`| S3.7 |`, `| P4.10 |`, `| INFR-2 |`, `| ADR-S4 |`) are one row per decision;
#: losing one is losing a task, so the first cell joins the anchor set.
#:
#: 工作分解表一行就是一个决定（`| S3.7 |` 这种），丢一行就是丢一条任务，所以首格也进锚点集。
_TASK_ROW = re.compile(r"^\|\s*((?:S|P|M)\d+(?:\.\d+)?|ADR-S\d+|INFR-\d+)\s*\|")


def anchors_of(path):
    """The anchors of one document: heading text (by level) and ledger row ids.

    Headings are normalised (whitespace collapsed) so a reflow does not look like a loss, and they keep
    their level so "### X" turning into "#### X" is visible -- that is a structural change, not noise.
    """
    text = path.read_text(encoding="utf-8")
    found = set()
    for line in text.splitlines():
        row = _LEDGER_ROW.match(line)
        if row:
            found.add(f"row {row.group(1)}")
            continue
        heading = _HEADING.match(line)
        if heading:
            found.add(f"{heading.group(1)} {' '.join(heading.group(2).split())}")
            continue
        task = _TASK_ROW.match(line)
        if task:
            found.add(f"task {task.group(1)}")
            continue
        bold = _BOLD_LEAD.match(line)
        if bold:
            found.add(f"lead {' '.join(bold.group(1).split())}")
    return found


def digest(anchor):
    """A short fingerprint, so the snapshot file is diffable by eye instead of carrying whole lines."""
    return hashlib.sha256(anchor.encode("utf-8")).hexdigest()[:12]


def load_snapshot():
    try:
        return json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def present_documents():
    return [(rel, ROOT / rel) for rel in WATCHED if (ROOT / rel).exists()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail when a recorded anchor is gone (default)")
    mode.add_argument("--snapshot", action="store_true", help="record the current anchors as the baseline")
    args = parser.parse_args(argv)

    documents = present_documents()
    if not documents:
        print("[plan-guard] SKIP no watched document is present (workspace/ is gitignored: nothing to "
              "guard on a clean clone)")
        return 0

    if args.snapshot:
        data = {"documents": {}}
        for rel, path in documents:
            anchors = sorted(anchors_of(path))
            data["documents"][rel] = {digest(a): a for a in anchors}
            print(f"[plan-guard] {rel}: {len(anchors)} anchor(s) recorded")
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
        print(f"[plan-guard] snapshot written to {SNAPSHOT.relative_to(ROOT)}")
        return 0

    snapshot = load_snapshot()
    if snapshot is None:
        print(f"[plan-guard] SKIP no snapshot at {SNAPSHOT.relative_to(ROOT)}; run `--snapshot` once to "
              "start guarding")
        return 0

    lost = []
    for rel, path in documents:
        recorded = (snapshot.get("documents") or {}).get(rel) or {}
        current = {digest(a): a for a in anchors_of(path)}
        missing = [(key, anchor) for key, anchor in recorded.items() if key not in current]
        added = [anchor for key, anchor in current.items() if key not in recorded]
        for _key, anchor in missing:
            lost.append((rel, anchor))
        if added:
            print(f"[plan-guard] {rel}: {len(added)} new anchor(s) since the snapshot (informational)")

    if lost:
        for rel, anchor in lost:
            print(f"[plan-guard] LOST {rel}: {anchor}")
        print(f"[plan-guard] FAIL {len(lost)} anchor(s) disappeared. Either a part of the document was "
              "overwritten by a whole-file write (§0.10) or the removal was intended -- re-read the "
              "document, restore what is missing, then re-run `--snapshot`")
        return 1

    print(f"[plan-guard] OK {len(documents)} document(s), no anchor lost since the snapshot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
