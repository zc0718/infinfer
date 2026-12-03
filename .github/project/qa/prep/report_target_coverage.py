#!/usr/bin/env python3
"""What would it take to run the int8 detector **on a target**?

Why this exists
---------------
M7 asks for the detector's int8 blob to run on the host *and at least one target*. The host side is
real (a C++ interpreter, 509/530 = 96.0% overlap against fp32). The target side is not, and the
reason is not a mood: the on-target executor (`.github/project/qa/kat/blob_graph.c`) is written for
**one** shape of graph, and `kat_blob_run_i8` executes exactly two operators -- `conv2d` and `fc` --
returning `KAT_BLOB_ERR_OP` for anything else.

So this reports two numbers nobody has to guess at, and one that decides feasibility:

  1. which operators the blob uses that the on-target executor does not implement (the port list);
  2. the arena the graph needs, in bytes, against the smallest board a chain would target;
  3. the static bookkeeping the executor would need (slots and nodes) against its compile-time caps.

用法：`python3 .github/project/qa/prep/report_target_coverage.py`
It needs nothing but the repo: the blob and the executor's own source are the inputs.

为什么需要它
------------
M7 要求 int8 blob 在宿主**与至少一个目标**上跑。宿主是真的（C++ 解释器，重叠 509/530 = 96.0%）；
目标端不是，而理由不是感觉：目标端执行器（`.github/project/qa/kat/blob_graph.c`）是为**一种**图形状
写的，`kat_blob_run_i8` 只执行两个算子——`conv2d` 与 `fc`——其余一律返回 `KAT_BLOB_ERR_OP`。

所以这个脚本报两个不用猜的数，外加一个决定可行性的数：① blob 用了、目标端没实现的算子（移植清单）；
② 这张图需要的 arena 字节数；③ 执行器的编译期上限（槽数、节点数）够不够。
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import blobfmt  # noqa: E402

BLOB = ROOT / "test_package" / "resources" / "kat" / "detector" / "detector_i8.blob"
EXECUTOR = ROOT / ".github" / "project" / "qa" / "kat" / "blob_graph.c"

#: Operator codes `kat_blob_run_i8` actually executes. Read from the source below rather than trusted
#: from here -- this literal only exists so the parse has something to compare against if the
#: source stops looking the way it does today.
FALLBACK = ("conv2d", "fc")


def int8_executor_ops(source):
    """The op codes `kat_blob_run_i8` **executes**, taken from the arms in its node loop.

    Two distinctions matter, and the first version of this function got both wrong -- it counted the
    parse-time accept-list, so a graph became "implemented" the moment the executor stopped refusing
    it at parse time. That is the third measurement in this project to report a readiness that was
    not there, so the rule is written down:

      * the accept-list compares `node_op[index]`, the arms compare `node_op[node]`. Only the latter
        is an opinion about executing an operator.
      * `conv2d`/`fc` are implemented through a **guard** (`node_op[node] != 1U && != 4U`), and
        `activation` is compared against its symbol rather than its number, so a numeric-only parse
        misses both.

    **两个区别都很重要，而这个函数的第一版两个都搞错了**——它数的是解析期的接受清单，于是一张图在执行器
    停止拒绝的那一刻就变成「已实现」。这是本仓第三个报出并不存在的就绪度的测量，所以规则写下来：接受清单
    比 `node_op[index]`，臂比 `node_op[node]`，只有后者是对「执行这个算子」的表态；`conv2d`/`fc` 走的是
    **反向守卫**，`activation` 比的是符号而不是数字，只认数字的解析两者都会漏。
    """
    start = source.index("int kat_blob_run_i8(")
    body = source[start:]
    symbols = {}
    for match in re.finditer(r"#define (KAT_BLOB_OP_[A-Z_0-9]+) (\d+)U", source[:start]):
        symbols[match.group(1)] = int(match.group(2))
    # `input` names the slot the caller fills and `output` declares the answer; neither is an arm,
    # and both are handled by the loop's own head. Counting them as missing would inflate the port
    # list by two operators that do not exist.
    #
    # `input` 点名调用方要填的槽、`output` 声明答案，两者都不是算子臂，都由循环自己的开头处理。
    # 把它们算成缺失，等于把两个不存在的算子塞进移植清单。
    codes = {0, 1, 4, 28}            # input, conv2d/fc (through the guard), output
    for match in re.finditer(r"node_op\[node\] == (\d+)U", body):
        codes.add(int(match.group(1)))
    for match in re.finditer(r"node_op\[node\] == (KAT_BLOB_OP_[A-Z_0-9]+)", body):
        if match.group(1) in symbols:
            codes.add(symbols[match.group(1)])
    return codes


def main():
    data = BLOB.read_bytes()
    version, node_count, slot_count, slots = blobfmt.walk_slots(data)
    nodes = list(blobfmt.nodes(data))
    code_to_name = {value: name for name, value in blobfmt.OP.items()}

    used = {}
    for op, _act, _refs, _outs, _p in nodes:
        used[code_to_name.get(op, f"op{op}")] = used.get(code_to_name.get(op, f"op{op}"), 0) + 1

    source = EXECUTOR.read_text(encoding="utf-8")
    implemented_codes = int8_executor_ops(source)
    implemented = {code_to_name.get(code, f"op{code}") for code in implemented_codes}

    missing = sorted(set(used) - implemented)
    arena = 0
    for slot in slots:
        if slot["byte_len"] == 0:
            total = 1
            for axis in range(slot["rank"]):
                total *= slot["dims"][axis]
            arena += total

    caps = {}
    for name in ("KAT_I8_MAX_SLOTS", "KAT_I8_MAX_NODES"):
        match = re.search(rf"#define {name} (\d+)U", source)
        caps[name] = int(match.group(1)) if match else None

    print(f"[target] blob v{version}: {node_count} node(s), {slot_count} slot(s), {len(data)} B")
    print(f"[target] the on-target executor implements: {', '.join(sorted(implemented))}")
    print(f"[target] the blob uses: {', '.join(f'{name}x{count}' for name, count in sorted(used.items()))}")
    print(f"[target] MISSING on target ({len(missing)}): {', '.join(missing) if missing else 'none'}")
    print(f"[target] arena the graph needs: {arena} B ({arena / 1024.0:.1f} KiB)")
    print(f"[target] executor caps: slots {caps['KAT_I8_MAX_SLOTS']} vs {slot_count} needed, "
          f"nodes {caps['KAT_I8_MAX_NODES']} vs {node_count} needed")
    over = (caps["KAT_I8_MAX_SLOTS"] is not None and caps["KAT_I8_MAX_SLOTS"] < slot_count) or \
           (caps["KAT_I8_MAX_NODES"] is not None and caps["KAT_I8_MAX_NODES"] < node_count)
    print(f"[target] verdict: {'port ' + str(len(missing)) + ' operator arm(s) and raise the caps' if (missing or over) else 'runnable today'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
