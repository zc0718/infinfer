#!/usr/bin/env python3
"""Emit the `k6_lstm` fixture: one ONNX-shaped LSTM step as a **v4** blob.

Two things make this fixture different from every one before it, and both are the point.

The blob is v4, the first variadic one: the node reads `x, h, c, W, R, B, P` and writes `h'` and
`c'`, which the fixed 3-in/1-out record could not express. The record is not a special case for
LSTM -- it is how ONNX `NodeProto` and TFLite nodes already work.

The expectation has **two independent producers**. One is the reference below, written from the
ONNX equations. The other is ONNX Runtime itself, fed a real `onnx.LSTM` node with the same weights:
if both are available and disagree, this script fails. That is the difference between "our LSTM
agrees with our reading of the spec" and "our LSTM agrees with the implementation everybody else
aligns to" -- and it is checkable on this machine (`onnx` + `onnxruntime` live in `~/venv/build`).
When ONNX Runtime is absent the reference is used alone and the reason is printed, the same way
`sources.py` treats an absent optional tool.

两个地方与之前每一份夹具都不同，而这两处正是重点。

blob 是 v4，也就是第一份变长的：节点读 `x, h, c, W, R, B, P`、写 `h'` 与 `c'`，固定 3 入 1 出的记录
表达不了。这个记录不是给 LSTM 开的特例——ONNX 的 `NodeProto` 与 TFLite 的节点本来就是这么工作的。

期望值有**两个互不相干的产出者**。一个是下面的参考实现，按 ONNX 方程写；另一个是 ONNX Runtime
本身，喂一个真正的 `onnx.LSTM` 节点和同一组权重：两者都在且不一致时，本脚本直接失败。这正是
"我们的 LSTM 与我们对规范的读法一致"和"我们的 LSTM 与大家都去对齐的那份实现一致"之间的区别
——而这件事在这台机器上可查（`onnx` 与 `onnxruntime` 位于 `~/venv/build`）。ONNX Runtime 缺席时
只用参考实现并打印原因，与 `sources.py` 对待缺席可选工具的做法一致。

Usage: ``~/venv/build/bin/python .github/project/qa/prep/emit_lstm_fixture.py [--no-onnx]``
"""
import argparse
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
sys.path.insert(0, str(HERE))

import blobfmt  # noqa: E402  (needs this directory on the path first)

OUT = ROOT / "test_package" / "resources" / "kat" / "k6_lstm"

# Small and irregular: three hidden units is enough for a wrong gate order to show up in every
# output, and small enough that a reader can check the arithmetic by hand.
#
# 小而不规则：三个隐藏单元足以让门序写错在**每个**输出上露出，又小到读者能手算核对。
HIDDEN = 3
BATCH = 1
INPUT_SIZE = 2
DIRS = 1
CLIP = 0.6


def weights(count: int, seed: int):
    """Deterministic, irregular, and roughly centred on zero.

    Every gate row sees a different pattern, so an index mix-up cannot cancel itself out.

    确定、不规则、大致零均值。每个门行看到的模式都不同，于是下标写错不会互相抵消。
    """
    # `- 11.5`, not `- 11`: the offset makes zero unreachable, so no element is a dead operand. A
    # zero here is not wrong, it is a blind spot -- the first red proof attempt perturbed a weight
    # that multiplied a zero input and the chain stayed green.
    #
    # 用 `- 11.5` 而不是 `- 11`：这个偏移让零取不到，于是没有元素是死操作数。这里的零不是错，而是
    # 一个盲区——第一次做红证明时，改的那个权重恰好乘在一个零输入上，链依然是绿的。
    return [round(((((i * 37) + (seed * 11)) % 23) - 11.5) * 0.05, 6) for i in range(count)]


def reference_step(x, w, r, b, h, c, p, hidden: int, clip: float):
    """One step from the ONNX equations, gate order `i, o, f, c`.

    `B` is `[Wb, Rb]` summed here; `P` is `[Pi, Po, Pf]`, with `i`/`f` peeking at the **previous**
    cell state and `o` at the **new** one; `clip` bounds the input of the activations.

    一步，按 ONNX 方程，门序 `i, o, f, c`。`B` 是 `[Wb, Rb]` 在这里相加；`P` 是 `[Pi, Po, Pf]`，
    `i`/`f` 窥的是**上一步**的元胞状态、`o` 窥的是**新的**；`clip` 钳的是激活之前的输入。
    """
    gates = 4 * hidden
    z = [0.0] * gates
    for g in range(gates):
        total = 0.0
        for k in range(INPUT_SIZE):
            total += w[(g * INPUT_SIZE) + k] * x[k]
        for j in range(hidden):
            total += r[(g * hidden) + j] * h[j]
        if b is not None:
            total += b[g] + b[gates + g]
        z[g] = total
    if p is not None:
        for j in range(hidden):
            z[j] += p[j] * c[j]
            z[(2 * hidden) + j] += p[(2 * hidden) + j] * c[j]
    def clamp(value):
        if clip <= 0.0:
            return value
        return max(-clip, min(clip, value))
    def sigmoid(value):
        return 1.0 / (1.0 + (2.718281828459045 ** -value))
    import math
    out_c = [0.0] * hidden
    out_h = [0.0] * hidden
    for j in range(hidden):
        i_gate = sigmoid(clamp(z[j]))
        f_gate = sigmoid(clamp(z[(2 * hidden) + j]))
        candidate = math.tanh(clamp(z[(3 * hidden) + j]))
        cell = (f_gate * c[j]) + (i_gate * candidate)
        out_c[j] = cell
        o_z = z[hidden + j]
        if p is not None:
            o_z += p[hidden + j] * cell
        out_h[j] = sigmoid(clamp(o_z)) * math.tanh(cell)
    return out_h, out_c


def onnx_expectations(x, w, r, b, h, c, p, hidden: int, clip: float):
    """The same step, computed by ONNX Runtime from a real `onnx.LSTM` node.

    This is the de facto check: our reading of the spec is one opinion, and the implementation every
    framework exports to is another. Both have to produce the same numbers before this fixture is
    allowed to exist.

    同一步，但由 ONNX Runtime 从一个真正的 `onnx.LSTM` 节点算出来。这是对齐事实标准的检查：我们对
    规范的读法是一种意见，而所有框架导出时都指向的那份实现是另一种。两者必须给出同样的数字，这份
    夹具才被允许存在。
    """
    import numpy as np
    import onnx
    import onnxruntime as ort

    node = onnx.helper.make_node(
        "LSTM",
        inputs=["X", "W", "R", "B", "", "initial_h", "initial_c", "P"],
        outputs=["", "Y_h", "Y_c"],
        hidden_size=hidden,
        clip=clip,
    )
    graph = onnx.helper.make_graph(
        [node],
        "k6_lstm",
        [
            onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, BATCH, INPUT_SIZE]),
            onnx.helper.make_tensor_value_info("W", onnx.TensorProto.FLOAT, [DIRS, 4 * hidden, INPUT_SIZE]),
            onnx.helper.make_tensor_value_info("R", onnx.TensorProto.FLOAT, [DIRS, 4 * hidden, hidden]),
            onnx.helper.make_tensor_value_info("B", onnx.TensorProto.FLOAT, [DIRS, 8 * hidden]),
            onnx.helper.make_tensor_value_info("initial_h", onnx.TensorProto.FLOAT, [DIRS, BATCH, hidden]),
            onnx.helper.make_tensor_value_info("initial_c", onnx.TensorProto.FLOAT, [DIRS, BATCH, hidden]),
            onnx.helper.make_tensor_value_info("P", onnx.TensorProto.FLOAT, [DIRS, 3 * hidden]),
        ],
        [
            onnx.helper.make_tensor_value_info("Y_h", onnx.TensorProto.FLOAT, [DIRS, BATCH, hidden]),
            onnx.helper.make_tensor_value_info("Y_c", onnx.TensorProto.FLOAT, [DIRS, BATCH, hidden]),
        ],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])
    model.ir_version = 8
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    feeds = {
        "X": np.asarray([x], dtype=np.float32).reshape(1, BATCH, INPUT_SIZE),
        "W": np.asarray(w, dtype=np.float32).reshape(DIRS, 4 * hidden, INPUT_SIZE),
        "R": np.asarray(r, dtype=np.float32).reshape(DIRS, 4 * hidden, hidden),
        "B": np.asarray(b, dtype=np.float32).reshape(DIRS, 8 * hidden),
        "initial_h": np.asarray(h, dtype=np.float32).reshape(DIRS, BATCH, hidden),
        "initial_c": np.asarray(c, dtype=np.float32).reshape(DIRS, BATCH, hidden),
        "P": np.asarray(p, dtype=np.float32).reshape(DIRS, 3 * hidden),
    }
    y_h, y_c = session.run(["Y_h", "Y_c"], feeds)
    return y_h.reshape(-1).tolist(), y_c.reshape(-1).tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-onnx", action="store_true",
                        help="skip the ONNX Runtime cross-check and use the reference alone")
    args = parser.parse_args()

    x = weights(BATCH * INPUT_SIZE, 1)
    h = weights(BATCH * HIDDEN, 2)
    c = weights(BATCH * HIDDEN, 3)
    w = weights(DIRS * 4 * HIDDEN * INPUT_SIZE, 4)
    r = weights(DIRS * 4 * HIDDEN * HIDDEN, 5)
    b = weights(DIRS * 8 * HIDDEN, 6)
    p = weights(DIRS * 3 * HIDDEN, 7)

    ref_h, ref_c = reference_step(x, w, r, b, h, c, p, HIDDEN, CLIP)
    expect_h, expect_c = ref_h, ref_c
    source = "the reference above (ONNX Runtime absent)"
    if not args.no_onnx:
        try:
            ort_h, ort_c = onnx_expectations(x, w, r, b, h, c, p, HIDDEN, CLIP)
        except ImportError as exc:  # absent tool: say so and carry on, never silently
            print(f"emit_lstm_fixture: ONNX Runtime not available ({exc}); using the reference alone")
        else:
            # 1e-5, not 1e-6: the reference works in double and ONNX Runtime in fp32, so the two
            # agree to fp32 rounding and no further. The committed numbers are Runtime's, because
            # the C side is fp32 too and the claim being tested is "we match the de facto
            # implementation", not "we match our own arithmetic".
            #
            # 容差 1e-5 而不是 1e-6：参考用 double、ONNX Runtime 用 fp32，两者只能一致到 fp32 的
            # 舍入为止。落盘的数字取 Runtime 的，因为 C 侧也是 fp32，而被检验的主张是"我们与事实
            # 实现一致"，不是"与我们自己的算术一致"。
            for label, mine, theirs in (("Y_h", ref_h, ort_h), ("Y_c", ref_c, ort_c)):
                for j, (a, b_value) in enumerate(zip(mine, theirs)):
                    if abs(a - b_value) > 1e-5:
                        raise SystemExit(f"emit_lstm_fixture: {label}[{j}] reference {a!r} vs ONNX Runtime "
                                         f"{b_value!r} -- the two producers disagree, so the fixture "
                                         f"would encode one of them being wrong")
            expect_h, expect_c = ort_h, ort_c
            source = "ONNX Runtime (reference agrees to 1e-5)"

    def f32(values):
        return struct.pack(f"<{len(values)}f", *values)

    slots = [
        ("x", [BATCH, INPUT_SIZE], b""),
        ("h", [DIRS, BATCH, HIDDEN], b""),
        ("c", [DIRS, BATCH, HIDDEN], b""),
        ("w", [DIRS, 4 * HIDDEN, INPUT_SIZE], f32(w)),
        ("r", [DIRS, 4 * HIDDEN, HIDDEN], f32(r)),
        ("b", [DIRS, 8 * HIDDEN], f32(b)),
        ("p", [DIRS, 3 * HIDDEN], f32(p)),
        ("h_next", [DIRS, BATCH, HIDDEN], b""),
        ("c_next", [DIRS, BATCH, HIDDEN], b""),
    ]
    clip_bits = struct.unpack("<I", struct.pack("<f", CLIP))[0]
    nodes = [{
        "op": "lstm",
        "inputs": ["x", "h", "c", "w", "r", "b", "p"],
        "outputs": ["h_next", "c_next"],
        "p": (HIDDEN, DIRS, clip_bits, 0),
    }]
    blob = blobfmt.build(slots, nodes, version=blobfmt.VERSION_V4)

    counts, refs, ops = blobfmt.layout(blob)
    supplied = blobfmt.graph_inputs(counts, refs, ops)
    # The three caller buffers, in slot order: `x`, `h`, `c`. The chain reads these from the
    # generated header, so a change here means the fixture's story changed and the chain must too.
    #
    # 三块调用方缓冲区，按槽顺序：`x`、`h`、`c`。链从生成的头文件里读它们，所以这里变了就意味着
    # 夹具的故事变了，链也得跟着变。
    assert supplied == [BATCH * INPUT_SIZE, DIRS * BATCH * HIDDEN, DIRS * BATCH * HIDDEN], supplied
    print(f"emit_lstm_fixture: arena plan {blobfmt.plan_arena(counts, refs)} floats, "
          f"caller buffers {supplied}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model.blob").write_bytes(blob)
    (OUT / "input.bin").write_bytes(f32(x))
    (OUT / "initial_h.bin").write_bytes(f32(h))
    (OUT / "initial_c.bin").write_bytes(f32(c))
    (OUT / "expect_h.bin").write_bytes(f32(expect_h))
    (OUT / "expect_c.bin").write_bytes(f32(expect_c))
    print(f"emit_lstm_fixture: wrote {OUT.relative_to(ROOT)} (v4, {len(blob)} B); expectation from {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
