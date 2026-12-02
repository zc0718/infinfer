#!/usr/bin/env python3
"""Emit the SVDF fixture: a blob whose state is an operand, its input, and an expectation.

SVDF is the one operator here whose output depends on a previous call, and the blob makes that
dependence visible rather than hidden: the state is a **runtime slot with no writer**, so it reads
as a graph input and the caller brings the memory. This fixture therefore commits two expectations
-- the first call from a zeroed state and the second from the state the first call left behind -- so
a reader that forgets to keep the arena between calls fails on the second one rather than quietly
agreeing on the first.

SVDF 是本库里唯一输出依赖上一次调用的算子，而 blob 让这条依赖**可见**而不是隐藏：状态是一个**没有写者
的运行期槽**，于是它被读成图输入、由调用方带记忆来。因此这份夹具提交**两个**期望值——第一次从全零状态
出发、第二次从第一次留下的状态出发——于是忘记在调用之间保留 arena 的读取器会在第二次上失败，而不是在
第一次上悄悄同意。

Values are small integers, so every product and sum is exact and the comparison is equality.

值都是小整数，所有乘积与和都精确，比较用相等。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "svdf"

INPUT_SIZE = 3
NUM_FILTERS = 2
NUM_UNITS = 2
MEMORY = 3

FEATURE = [1.0, 0.0, -1.0, 0.5, 2.0, 1.0]
TIME = [1.0, -1.0, 0.5, 2.0]
BIAS = [0.0, 1.0]
ROWS = [[1.0, -2.0, 3.0], [0.0, 1.0, -1.0]]


def payload(values: list) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def reference(history: list, row: list) -> list:
    """The declaration: append this row's activations, drop the oldest, then mix.

    定义：追加本行的激活值、丢掉最旧的一行、再混合。"""
    activation = []
    for f in range(NUM_FILTERS):
        total = 0.0
        for i in range(INPUT_SIZE):
            total += row[i] * FEATURE[(f * INPUT_SIZE) + i]
        activation.append(total)
    for m in range(1, MEMORY):
        for f in range(NUM_FILTERS):
            history[((m - 1) * NUM_FILTERS) + f] = history[(m * NUM_FILTERS) + f]
    for f in range(NUM_FILTERS):
        history[((MEMORY - 1) * NUM_FILTERS) + f] = activation[f]
    out = []
    for u in range(NUM_UNITS):
        total = BIAS[u]
        for m in range(MEMORY):
            for f in range(NUM_FILTERS):
                total += history[(m * NUM_FILTERS) + f] * TIME[(f * NUM_UNITS) + u]
        out.append(total)
    return out


def build(out_dir: pathlib.Path):
    specs = [
        ("svdf_x", [1, INPUT_SIZE], b"", blobfmt.DTYPE_F32, None),
        ("svdf_feature", [NUM_FILTERS, INPUT_SIZE], payload(FEATURE), blobfmt.DTYPE_F32, None),
        ("svdf_time", [NUM_FILTERS, NUM_UNITS], payload(TIME), blobfmt.DTYPE_F32, None),
        ("svdf_bias", [NUM_UNITS], payload(BIAS), blobfmt.DTYPE_F32, None),
        # The state travels with no payload on purpose: the operator writes it, and a constant slot
        # would be a write into the blob's own bytes.
        #
        # 状态刻意不带负载：算子要写它，而常量槽意味着往 blob 自己的字节里写。
        # Flagged persistent: the graph owns this buffer across calls, so the executor does not ask
        # the caller for it and does not copy over it between calls.
        #
        # 标记为持久：这块缓冲区跨调用由图持有，于是执行器不会向调用方索要它，也不会在两次调用之间
        # 把它覆盖掉。
        ("svdf_state", [1, MEMORY, NUM_FILTERS], b"", blobfmt.DTYPE_F32, None,
         blobfmt.SLOT_FLAG_PERSISTENT),
        ("svdf_y", [1, NUM_UNITS], b"", blobfmt.DTYPE_F32, None),
    ]
    node = {"op": "svdf",
            "inputs": ["svdf_x", "svdf_feature", "svdf_time", "svdf_bias", "svdf_state"],
            "outputs": ["svdf_y"], "p": (NUM_FILTERS, NUM_UNITS, MEMORY, 0)}
    # Version four, because the record has to carry five operands: a v2 node has four slots and
    # this operator has one more than that. Version five would also work and is not needed -- its
    # sixteen references exist for the fused LSTM's fifteen.
    #
    # 版本四，因为记录要装五个操作数：v2 节点只有四个槽，而这个算子比它多一个。版本五也行但没必要——
    # 它的十六个引用是为 fused LSTM 的十五个准备的。
    blob = blobfmt.build(specs, [{"op": "input", "out": "svdf_x"}, node],
                        version=blobfmt.VERSION_V4)

    history = [0.0] * (MEMORY * NUM_FILTERS)
    first = reference(history, ROWS[0])
    second = reference(history, ROWS[1])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input0.f32").write_bytes(payload(ROWS[0]))
    (out_dir / "input1.f32").write_bytes(payload(ROWS[1]))
    (out_dir / "expect0.f32").write_bytes(payload(first))
    (out_dir / "expect1.f32").write_bytes(payload(second))
    (out_dir / "state.f32").write_bytes(payload(history))
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "svdf",
        "blob_version": blobfmt.VERSION_V4,
        "blob_bytes": len(blob),
        "num_filters": NUM_FILTERS,
        "num_units": NUM_UNITS,
        "memory_size": MEMORY,
        "note": ("the state is a runtime slot with no writer, so it reads as a graph input; the two "
                 "expectations are the first call from zero and the second from the state the first "
                 "one left"),
    }, indent=2) + "\n")
    return blob, (first, second)


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, (first, second) = build(pathlib.Path(scratch))
        version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V4, f"version {version}"
        assert node_count == 2, f"{node_count} nodes"
        decoded = blobfmt.nodes(blob)
        assert decoded[1][0] == blobfmt.OP["svdf"], "the node is not the SVDF"
        assert len(decoded[1][2]) == 5 and len(decoded[1][3]) == 1, "operand counts"
        assert decoded[1][4] == (NUM_FILTERS, NUM_UNITS, MEMORY, 0), f"packed {decoded[1][4]}"
        # The state slot has no payload and no writer: that is what makes it a graph input, and it
        # is the whole reason a caller has to bring the memory.
        #
        # 状态槽没有负载也没有写者：这正是它成为图输入的原因，也是调用方必须带记忆来的全部理由。
        state = next(slot for slot in slots if slot["name"] == "svdf_state")
        assert state["byte_len"] == 0, "the state slot carries a payload"
        assert first != second, "the two calls produced the same output; the state never moved"
        return blob, (first, second)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(FIXTURE))
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        blob, (first, second) = selftest()
        print(f"[emit_svdf_blob] selftest OK ({len(blob)} B, first={first}, second={second})")
        return 0
    blob, (first, second) = build(pathlib.Path(arguments.out))
    print(f"[emit_svdf_blob] {len(blob)} B, first={first}, second={second} -> {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
