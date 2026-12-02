#!/usr/bin/env python3
"""Emit the `kvdecode` fixture: a prompt pass and three decode steps over a key/value cache.

The point of this fixture is the **comparison it makes possible**: the decode step at position `p` must
produce exactly the row a full causal pass produces for that same position. So the expectation carries
both -- the prompt's three rows and the three decode outputs -- and the chain additionally asserts, on
the target, that `out2` equals prompt row 2 byte for byte. If the slot index, the causal range or the
head mapping were wrong, one of those two statements would fail, and they fail for different reasons:
the first against an independent reference, the second against this library's own other path.

这份夹具的目的是**它让一种比较成为可能**：位置 `p` 上的解码一步必须产出与整段因果在同一个位置上完全
相同的那一行。所以期望值把两者都带上——整段的三个行与三个解码输出——而链在目标端还额外断言 `out2`
与整段第 2 行逐字节相等。槽位、因果范围或头的映射错一个，这两条里必有一条失败，而它们失败的理由不同：
第一条对着独立参考，第二条对着本库自己的另一条路径。

The nodes also prove the packed record decodes: the executor takes `heads`, `position` and the scale
out of words the generator packed, on a machine that has never seen this file.

节点还证明打包的记录能被解开：执行器在另一台机器上，从生成器打包的那几个字里取出 `heads`、
`position` 与 scale。

Values are small integers and the scale is 1, so every score is exact and the comparison is equality.

值都是小整数、缩放为 1，所以每个分数都精确，比较用相等。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "kvdecode"

HEADS = 1
KV_HEADS = 1
DIM = 2
POSITIONS = 3
CAPACITY = 3
SCALE = 1.0

QUERIES = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
KEYS = [[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]]
VALUES = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]


def payload(values) -> bytes:
    return b"".join(struct.pack("<f", float(value)) for value in values)


def scale_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def reference(queries, keys, values, position) -> list:
    """Causal attention at `position`, in double precision, from the definition.

    定义出发的、`position` 位置上的因果注意力，double 精度。"""
    scores = []
    for j in range(position + 1):
        total = 0.0
        for d in range(DIM):
            total += queries[position][d] * keys[j][d]
        scores.append(total * SCALE)
    peak = max(scores)
    weights = [math.exp(value - peak) for value in scores]
    total = sum(weights)
    weights = [value / total for value in weights]
    out = []
    for d in range(DIM):
        acc = 0.0
        for j in range(position + 1):
            acc += weights[j] * values[j][d]
        out.append(acc)
    return out


def build(out_dir: pathlib.Path):
    flat_queries = [value for row in QUERIES for value in row]
    flat_keys = [value for row in KEYS for value in row]
    flat_values = [value for row in VALUES for value in row]
    specs = [
        # The prompt's query is the graph input: a decoder is handed tokens, and the fixture keeps one
        # operand that actually comes from outside so the executor's input path is exercised too.
        #
        # 整段的查询是图输入：解码器拿到的是词，而夹具保留一个真正来自外部的操作数，于是执行器的输入
        # 路径也被走到。
        ("kv_q_seq", [1, POSITIONS, DIM], b"", blobfmt.DTYPE_F32, None),
        ("kv_k_seq", [1, POSITIONS, DIM], payload(flat_keys), blobfmt.DTYPE_F32, None),
        ("kv_v_seq", [1, POSITIONS, DIM], payload(flat_values), blobfmt.DTYPE_F32, None),
        ("kv_prefill", [1, POSITIONS, DIM], b"", blobfmt.DTYPE_F32, None),
        # The caches are persistent runtime slots: the graph owns them across calls, so the executor
        # neither asks the caller for them nor copies over them. A constant cache is refused by both
        # readers -- flashing a buffer the operator writes is not a thing.
        #
        # 缓存是持久的运行期槽：图跨调用持有它们，所以执行器既不向调用方索要、也不覆盖它们。常量缓存
        # 被两个读取器都拒绝——把算子要写的缓冲区烧进 flash 不是一件事。
        ("kv_k_cache", [KV_HEADS, CAPACITY, DIM], b"", blobfmt.DTYPE_F32, None,
         blobfmt.SLOT_FLAG_PERSISTENT),
        ("kv_v_cache", [KV_HEADS, CAPACITY, DIM], b"", blobfmt.DTYPE_F32, None,
         blobfmt.SLOT_FLAG_PERSISTENT),
    ]
    nodes = [
        {"op": "input", "out": "kv_q_seq"},
        {"op": "attention", "inputs": ["kv_q_seq", "kv_k_seq", "kv_v_seq"], "outputs": ["kv_prefill"],
         "p": (HEADS, scale_bits(SCALE), 1, 0)},
    ]
    for position in range(POSITIONS):
        specs.append((f"kv_q{position}", [HEADS, 1, DIM], payload(QUERIES[position]), blobfmt.DTYPE_F32, None))
        specs.append((f"kv_k{position}", [KV_HEADS, 1, DIM], payload(KEYS[position]), blobfmt.DTYPE_F32, None))
        specs.append((f"kv_v{position}", [KV_HEADS, 1, DIM], payload(VALUES[position]), blobfmt.DTYPE_F32, None))
        specs.append((f"kv_out{position}", [HEADS, 1, DIM], b"", blobfmt.DTYPE_F32, None))
        nodes.append({"op": "attention_cache",
                      "inputs": [f"kv_q{position}", f"kv_k{position}", f"kv_v{position}", "kv_k_cache",
                                 "kv_v_cache"],
                      "outputs": [f"kv_out{position}"],
                      "p": (HEADS, position, scale_bits(SCALE), 0)})

    # The results are gathered by `concat` into **one** leaf, because only the last node's outputs are
    # a blob's result: everything else is a live range that may be reused, and a fixture that read an
    # early slot would read a later step's leftovers. That is not a quirk to work around -- reusing
    # dead buffers is what makes the arena small enough for a microcontroller.
    #
    # 结果由 `concat` 收成**一个**叶子，因为只有最后一个节点的输出才是 blob 的结果：其余的都是一段
    # 可能被复用的活跃区间，读早了就是读到后面某步的残留。这不是要绕开的怪癖——复用死缓冲区正是让
    # arena 小到能进单片机的原因。
    specs.append(("kv_c01", [1, 2, DIM], b"", blobfmt.DTYPE_F32, None))
    specs.append(("kv_c012", [1, 3, DIM], b"", blobfmt.DTYPE_F32, None))
    specs.append(("kv_all", [1, 2 * POSITIONS, DIM], b"", blobfmt.DTYPE_F32, None))
    nodes.append({"op": "concat", "inputs": ["kv_out0", "kv_out1"], "outputs": ["kv_c01"], "p": (1, 0, 0, 0)})
    nodes.append({"op": "concat", "inputs": ["kv_c01", "kv_out2"], "outputs": ["kv_c012"], "p": (1, 0, 0, 0)})
    nodes.append({"op": "concat", "inputs": ["kv_prefill", "kv_c012"], "outputs": ["kv_all"], "p": (1, 0, 0, 0)})

    # Version five: a cache-attention node names five operands, and `attention` three, so the wide
    # record is the only one that can spell both. v4 would fit too; v5 is what the widest node needs
    # and picking the bigger one here keeps every node in this blob spelled the same way.
    #
    # 版本五：缓存注意力节点有五个操作数、注意力有三个，所以只有宽记录能同时拼出两者。v4 也够用；但
    # v5 是节点里最宽的那个的需要，这里挑大的，让这个 blob 里每个节点写法一致。
    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)

    expectation = []
    for row in range(POSITIONS):
        expectation.extend(reference(QUERIES, KEYS, VALUES, row))
    for position in range(POSITIONS):
        expectation.extend(reference(QUERIES, KEYS, VALUES, position))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.f32").write_bytes(payload(flat_queries))
    (out_dir / "expect.f32").write_bytes(payload(expectation))
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "kvdecode",
        "blob_version": blobfmt.VERSION_V5,
        "blob_bytes": len(blob),
        "heads": HEADS,
        "kv_heads": KV_HEADS,
        "dim": DIM,
        "positions": POSITIONS,
        "capacity": CAPACITY,
        "scale": SCALE,
        "note": ("the expectation is [prompt row 0..2, decode out 0..2]; the chain also asserts that "
                 "decode out 2 equals prompt row 2, which is the same statement as 'a decode step is "
                 "a full pass that stops early'"),
    }, indent=2) + "\n")
    return blob, expectation


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, expectation = build(pathlib.Path(scratch))
        version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V5, f"version {version}"
        # One `input`, one prompt pass, one decode node per position, and three `concat`s that gather
        # everything into the single leaf the executor reports.
        # 一个 `input`、一次整段、每个位置一个解码节点，以及三个把一切收进那个唯一叶子的 `concat`。
        assert node_count == 2 + POSITIONS + 3, f"{node_count} nodes"
        decoded = blobfmt.nodes(blob)
        assert decoded[1][0] == blobfmt.OP["attention"], "the first node is not the prompt pass"
        assert decoded[1][4][0] == HEADS and decoded[1][4][2] == 1, "the prompt node's parameters"
        for position in range(POSITIONS):
            node = decoded[2 + position]
            assert node[0] == blobfmt.OP["attention_cache"], f"node {2 + position} is not a decode step"
            assert len(node[2]) == 5, "a decode node takes five operands"
            assert node[4][1] == position, f"decode node {position} carries slot {node[4][1]}"
            assert node[4][2] == scale_bits(SCALE), "the scale did not survive the record"
        for name in ("kv_k_cache", "kv_v_cache"):
            entry = next(slot for slot in slots if slot["name"] == name)
            assert entry["byte_len"] == 0, f"{name} carries a payload"
            assert entry["quant"]["flags"] & blobfmt.SLOT_FLAG_PERSISTENT, f"{name} is not persistent"
        # The last three entries of the expectation are the decode outputs, and the third of them must
        # be the prompt's third row -- checked here in double, so a generator mistake fails here rather
        # than on the target.
        #
        # 期望值的最后三项是解码输出，其中第三个必须等于整段的第三行——在这里用 double 检查，于是生成器
        # 的错在这里失败，而不是在目标端。
        prompt_row2 = expectation[2 * DIM:3 * DIM]
        decode_step2 = expectation[(POSITIONS + 2) * DIM:(POSITIONS + 3) * DIM]
        for mine, want in zip(decode_step2, prompt_row2):
            assert abs(mine - want) < 1e-12, f"step 2 {mine} != prompt row 2 {want}"
        return blob, expectation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(FIXTURE))
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        blob, expectation = selftest()
        print("kvdecode selftest: %d B, %d nodes, expectation %d floats" %
              (len(blob), 2 + POSITIONS + 3, len(expectation)))
        return 0
    blob, expectation = build(pathlib.Path(arguments.out))
    print("wrote %s (%d B, %d floats of expectation)" % (arguments.out, len(blob), len(expectation)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
