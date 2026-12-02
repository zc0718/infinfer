"""A v5 blob whose single node is a fused LSTM, with the expectation computed in Python.

Why this fixture exists beside `graph_lstm_fused.cpp`: that test calls the L2 operator directly, so
it proves the arithmetic; this one goes through the *blob reader*, so it proves the thing the
operator cannot: that fifteen references survive a round trip through version 5's widened record,
that the arm binds them by the operator's own order, and that `(T, I, H)` arrives from the record
rather than from a second copy of the shapes.

Blob version 5 exists for exactly one reason so far -- this node needs sixteen references and v4's
ceiling is ten (gaps G-245) -- so the fixture is also the standing evidence that the widening was
not speculative.

这份夹具与 `graph_lstm_fused.cpp` 并存的分工：那个测试直接调 L2 算子，证明的是**算术**；这份
走的是 **blob 读取器**，证明算子本身证不了的事——十五个引用能穿过 v5 加宽后的记录、分支按算子
自己的顺序绑定、`(T, I, H)` 来自记录而不是第二份形状副本。

blob v5 目前只有一个存在理由——这个节点要十六个引用，而 v4 的上限是十（gaps G-245）——所以这份
夹具同时也是"那次加宽不是拍的"的常备证据。
"""
import argparse
import json
import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
TIMESTEPS = 3
INPUT_SIZE = 2
HIDDEN = 2

# The same numbers as the operator's own unit test, so the two fixtures disagree if either drifts.
# 与算子自己的单元测试同一组数，于是两份夹具中任何一份漂了都会互相对不上。
INPUT_TO_INPUT = [[0.10, -0.20], [0.30, 0.40]]
INPUT_TO_FORGET = [[-0.10, 0.05], [0.20, -0.30]]
INPUT_TO_CELL = [[0.25, 0.15], [-0.35, 0.45]]
INPUT_TO_OUTPUT = [[0.05, -0.25], [0.15, 0.35]]
RECURRENT_TO_INPUT = [[0.11, 0.22], [-0.33, 0.44]]
RECURRENT_TO_FORGET = [[-0.11, 0.22], [0.33, -0.44]]
RECURRENT_TO_CELL = [[0.55, -0.66], [0.77, 0.88]]
RECURRENT_TO_OUTPUT = [[-0.55, -0.66], [0.77, -0.88]]
INPUT_BIAS = [0.01, -0.02]
FORGET_BIAS = [0.03, -0.04]
CELL_BIAS = [0.05, 0.06]
OUTPUT_BIAS = [-0.07, 0.08]
ACTIVATIONS = [[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]]


def flatten(matrix):
    return b"".join(struct.pack("<f", value) for row in matrix for value in row)


def as_floats(raw):
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def reference():
    """The written rule in `double`: four gates, `sigmoid` on `i/f/o`, `tanh` on the candidate.

    书面规则在 `double` 里的实现：四个门，`i/f/o` 用 sigmoid、候选用 tanh。
    """
    hidden_state = [0.0, 0.0]
    cell_state = [0.0, 0.0]
    out = []
    matrices = [INPUT_TO_INPUT, INPUT_TO_FORGET, INPUT_TO_CELL, INPUT_TO_OUTPUT]
    recurrent = [RECURRENT_TO_INPUT, RECURRENT_TO_FORGET, RECURRENT_TO_CELL, RECURRENT_TO_OUTPUT]
    biases = [INPUT_BIAS, FORGET_BIAS, CELL_BIAS, OUTPUT_BIAS]
    for step in range(TIMESTEPS):
        x = ACTIVATIONS[step]
        gates = []
        for gate in range(4):
            pre = [biases[gate][row] + sum(matrices[gate][row][j] * x[j] for j in range(INPUT_SIZE)) +
                   sum(recurrent[gate][row][k] * hidden_state[k] for k in range(HIDDEN))
                   for row in range(HIDDEN)]
            gates.append(pre)
        i_gate = [sigmoid(v) for v in gates[0]]
        f_gate = [sigmoid(v) for v in gates[1]]
        c_gate = [math.tanh(v) for v in gates[2]]
        o_gate = [sigmoid(v) for v in gates[3]]
        cell_state = [f_gate[r] * cell_state[r] + i_gate[r] * c_gate[r] for r in range(HIDDEN)]
        hidden_state = [o_gate[r] * math.tanh(cell_state[r]) for r in range(HIDDEN)]
        out.extend(hidden_state)
    return out


def build(out_dir: pathlib.Path):
    specs = [("lstm_x", [1, TIMESTEPS, INPUT_SIZE], b"", blobfmt.DTYPE_F32, None)]
    names = ["lstm_wi", "lstm_wf", "lstm_wc", "lstm_wo", "lstm_ri", "lstm_rf", "lstm_rc", "lstm_ro",
             "lstm_bi", "lstm_bf", "lstm_bc", "lstm_bo"]
    # Matrices are `[H, H]`, biases are `[H]`: the dims travel with the slot, so declaring a bias as
    # a matrix makes the payload short by exactly one row -- which is what the first run of this
    # file caught.
    # 矩阵是 `[H, H]`、偏置是 `[H]`：尺寸随槽走，把偏置声明成矩阵会让负载正好短一行——本文件的
    # 第一次运行就是这么被抓到的。
    payloads = [flatten(matrix) for matrix in
                (INPUT_TO_INPUT, INPUT_TO_FORGET, INPUT_TO_CELL, INPUT_TO_OUTPUT, RECURRENT_TO_INPUT,
                 RECURRENT_TO_FORGET, RECURRENT_TO_CELL, RECURRENT_TO_OUTPUT)]
    for name, payload in zip(names[:8], payloads):
        specs.append((name, [HIDDEN, HIDDEN], payload, blobfmt.DTYPE_F32, None))
    for name, bias in zip(names[8:], (INPUT_BIAS, FORGET_BIAS, CELL_BIAS, OUTPUT_BIAS)):
        specs.append((name, [HIDDEN], b"".join(struct.pack("<f", value) for value in bias),
                      blobfmt.DTYPE_F32, None))
    specs.append(("lstm_h0", [1, HIDDEN], struct.pack("<2f", 0.0, 0.0), blobfmt.DTYPE_F32, None))
    specs.append(("lstm_c0", [1, HIDDEN], struct.pack("<2f", 0.0, 0.0), blobfmt.DTYPE_F32, None))
    specs.append(("lstm_y", [1, TIMESTEPS, HIDDEN], b"", blobfmt.DTYPE_F32, None))

    operands = ["lstm_x"] + names + ["lstm_h0", "lstm_c0"]
    node = {"op": "lstm_fused", "inputs": operands, "outputs": ["lstm_y"],
            "p": (TIMESTEPS, INPUT_SIZE, HIDDEN, 0)}
    blob = blobfmt.build(specs, [{"op": "input", "out": "lstm_x"}, node], version=blobfmt.VERSION_V5)
    expected = reference()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "expect.f32").write_bytes(b"".join(struct.pack("<f", value) for value in expected))
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "lstm_fused",
        "blob_version": blobfmt.VERSION_V5,
        "blob_bytes": len(blob),
        "timesteps": TIMESTEPS,
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN,
        "note": ("the first node that needs version 5: fifteen operands in the operator's own "
                 "order, one output, and (T, I, H) in the record rather than in a second copy"),
    }, indent=2) + "\n")
    return blob, expected


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, expected = build(pathlib.Path(scratch))
        version, node_count, slot_count, _slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V5, f"version {version}"
        assert node_count == 2, f"{node_count} nodes"
        assert slot_count == 16, f"{slot_count} slots"
        decoded = blobfmt.nodes(blob)
        assert decoded[1][0] == blobfmt.OP["lstm_fused"], "the node is not the fused LSTM"
        assert len(decoded[1][2]) == 15 and len(decoded[1][3]) == 1, "operand counts"
        assert decoded[1][4] == (TIMESTEPS, INPUT_SIZE, HIDDEN, 0), f"packed {decoded[1][4]}"
        # The rule, re-evaluated: a fixture whose expectation is not reproducible is a
        # once-written number, not a reference.
        # 规则重算一遍：期望值不可复现的夹具是一串一次性写下的数字，不是参考。
        assert reference() == expected, "the reference is not deterministic"
        assert all(math.isfinite(value) for value in expected), "the expectation is not finite"
        return blob, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "test_package" / "resources" / "kat" / "lstm_fused"),
                        help="directory for model.blob / expect.f32 / manifest.json")
    parser.add_argument("--selftest", action="store_true", help="check the fixture's own claims")
    args = parser.parse_args()

    if args.selftest:
        _blob, expected = selftest()
        print(f"[emit_lstm_fused_blob] selftest OK (v5, 15 operands, expected {len(expected)} floats)")
        return 0
    blob, expected = build(pathlib.Path(args.out))
    print(f"[emit_lstm_fused_blob] v{blobfmt.VERSION_V5} blob {len(blob)} B -> {args.out}")
    print(f"[emit_lstm_fused_blob] expected {len(expected)} floats: {[round(v, 6) for v in expected]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
