#!/usr/bin/env python3
"""Emit the fixture for the **real** fused-LSTM model, expectation included.

Everything so far exercised the fused LSTM on weights this repository wrote by hand. That proves
the operator agrees with the importer we also wrote; it does not prove the pair can carry a model
somebody else trained. This script closes that gap with the smallest possible apparatus: translate
`trained_lstm.tflite`, then walk the translated blob with a tiny interpreter over the four
operators it contains (`input`, `lstm_fused`, `fc`, `softmax`), and commit the three byte arrays
the target-side and host readers already know how to load.

The interpreter reads **the blob's own slots**, never the .tflite file, so the expectation cannot
disagree with the artifact about a weight: if the translation lost or reordered an operand, the
reference computes with the same wrong operand and the fixture's numbers move. (The independent
check on the arithmetic itself is `emit_lstm_fused_blob.py`, whose reference was written from the
operator's documented semantics; this one reuses those formulas on bigger inputs.)

此前的融合 LSTM 全部跑在本仓手写的权重上——那证明的是算子与我们自己写的导入器一致，不能证明这对
东西装得下别人训出来的模型。本脚本用最小的装置补上这一环：把 `trained_lstm.tflite` 译出来，再用
一个只认它含的四个算子（`input`、`lstm_fused`、`fc`、`softmax`）的小解释器走一遍译好的 blob，
把宿主端与目标端读取器都认识的三个字节数组写进夹具。

解释器只读 **blob 自己的槽**、不读 .tflite，所以期望值不可能与产物在某个权重上分歧：翻译若丢了或
错了操作数的顺序，参考实现就用同一个错的操作数算，夹具的数字会跟着动。（算术本身的正交检查是
`emit_lstm_fused_blob.py`——它的参考实现是从算子文档语义写出来的；本脚本把同一组公式用在更大的
输入上。）
"""

from __future__ import annotations

import argparse
import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

MODEL_NAME = "trained_lstm.tflite"
FIXTURE = pathlib.Path("test_package/resources/kat/lstm_real")


def find_model(root: pathlib.Path) -> pathlib.Path | None:
    """The model lives in the (local-only) reference tree, so absence is normal in a clean clone.

    模型在（仅本地的）参考树里，因此干净 clone 里缺席是常态。"""
    return next(root.rglob(MODEL_NAME), None)


def floats(blob: bytes, slot: dict) -> list:
    """A slot's payload as floats. Runtime slots have no payload, and asking for one is an error.

    槽的负载读成浮点。运行期槽没有负载，向它要数是错的。"""
    if slot["byte_len"] == 0:
        raise SystemExit(f"blob: slot {slot['name']} is a runtime slot; there is nothing to read")
    return list(struct.unpack_from(f"<{slot['count']}f", blob, slot["payload"]))


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def interpret(blob: bytes, activation: list) -> list:
    """Run the graph the way the operator documents it, over the blob's own slots.

    按算子文档的语义、用 blob 自己的槽跑这张图。"""
    _version, _nodes, _slots, slots = blobfmt.walk_slots(blob)
    spelled = {code: name for name, code in blobfmt.OP.items()}
    values: dict[int, list] = {}
    for op, _act, ins, outs, p in blobfmt.nodes(blob):
        name = spelled[op]
        if name == "input":
            values[outs[0]] = list(activation)
        elif name == "lstm_fused":
            # The order the node carries, which is the operator's own input order: activation,
            # four input-to-gate matrices, four recurrent ones, four biases, then the two states.
            # Reading the states from positions one and two was my first guess and it is wrong --
            # it silently took two matrices for states and the interpreter died on the *third*
            # gate with an index error, which is the only reason this was cheap to see.
            #
            # 节点携带的顺序就是算子自己的入参顺序：激活、四个输入门矩阵、四个循环矩阵、四个偏置、
            # 最后是两个状态。把状态读成第 1、2 位是我的第一版猜测，而它是错的——它把两个矩阵当成
            # 状态，解释器在**第三个**门处因下标越界崩掉，这也是它被便宜发现的原因。
            steps, width, hidden = int(p[0]), int(p[1]), int(p[2])
            matrices = [floats(blob, slots[i]) for i in ins[1:9]]
            biases = [floats(blob, slots[i]) for i in ins[9:13]]
            state_h = floats(blob, slots[ins[13]])
            state_c = floats(blob, slots[ins[14]])
            output = []
            for step in range(steps):
                row = activation[step * width:(step + 1) * width]
                gates = []
                for gate in range(4):
                    pre = []
                    for unit in range(hidden):
                        fed = matrices[gate][unit * width:(unit + 1) * width]
                        back = matrices[4 + gate][unit * hidden:(unit + 1) * hidden]
                        total = biases[gate][unit]
                        for index in range(width):
                            total += fed[index] * row[index]
                        for index in range(hidden):
                            total += back[index] * state_h[index]
                        pre.append(total)
                    gates.append(pre)
                keep = [sigmoid(gates[0][u]) for u in range(hidden)]
                forget = [sigmoid(gates[1][u]) for u in range(hidden)]
                candidate = [math.tanh(gates[2][u]) for u in range(hidden)]
                emit = [sigmoid(gates[3][u]) for u in range(hidden)]
                state_c = [forget[u] * state_c[u] + keep[u] * candidate[u] for u in range(hidden)]
                state_h = [emit[u] * math.tanh(state_c[u]) for u in range(hidden)]
                output.extend(state_h)
            values[outs[0]] = output
        elif name == "fc":
            weight = floats(blob, slots[ins[1]])
            bias = floats(blob, slots[ins[2]])
            source = values[ins[0]]
            width = len(source)
            rows = len(bias)
            # The reader accepts a flattened input, so the reference does the same: a model whose
            # fully connected layer consumes a whole sequence is written that way in the blob.
            # 读取器接受展平后的输入，参考实现照办：整段序列喂进全连接的模型就是这样写进 blob 的。
            values[outs[0]] = [bias[r] + sum(weight[r * width + i] * source[i] for i in range(width))
                               for r in range(rows)]
        elif name == "softmax":
            source = values[ins[0]]
            peak = max(source)
            exponentials = [math.exp(value - peak) for value in source]
            total = sum(exponentials)
            values[outs[0]] = [value / total for value in exponentials]
        else:
            raise SystemExit(f"blob: the interpreter does not know operator '{name}'")
    return values[outs[0]]


def activation_pattern(count: int) -> list:
    """A deterministic input: no random source, so the fixture is byte-stable across machines.

    确定性输入：不用随机源，夹具在不同机器上逐字节稳定。"""
    return [0.5 * math.sin(index * 0.37) + 0.25 * math.cos(index * 0.11) for index in range(count)]


def build(out_dir: pathlib.Path, root: pathlib.Path) -> int:
    import tflite_subset as subset

    model_path = find_model(root)
    if model_path is None:
        print(f"[emit_lstm_real_blob] SKIP: {MODEL_NAME} is not in the reference tree "
              f"(a clean clone has no workspace/); the fixture must be regenerated where it is")
        return 0
    schema = subset._schema()
    model = schema.ModelT.InitFromObj(
        schema.Model.GetRootAsModel(bytearray(model_path.read_bytes()), 0))
    refused = subset.check(model)
    if refused:
        raise SystemExit(f"[emit_lstm_real_blob] the model no longer passes the subset check: "
                         f"{refused[:3]}")
    blob = subset.translate(model)
    _version, _nodes, _slots, slots = blobfmt.walk_slots(blob)
    source = next((slot for slot in slots if slot["byte_len"] == 0 and slot["rank"]),
                  None)
    if source is None:
        raise SystemExit("[emit_lstm_real_blob] no graph input slot")
    count = source["count"]
    activation = activation_pattern(count)
    expected = interpret(blob, activation)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blob.bin").write_bytes(blob)
    (out_dir / "input.bin").write_bytes(struct.pack(f"<{count}f", *activation))
    (out_dir / "expect.bin").write_bytes(struct.pack(f"<{len(expected)}f", *expected))
    print(f"[emit_lstm_real_blob] {MODEL_NAME} -> v{_version}, {len(blob)} B, "
          f"{source['dims'][:source['rank']]} in, {len(expected)} out, "
          f"sum={sum(expected):.6f}, argmax={expected.index(max(expected))}")
    return 0


def selftest(root: pathlib.Path) -> int:
    model_path = find_model(root)
    if model_path is None:
        print(f"[emit_lstm_real_blob] selftest SKIP: {MODEL_NAME} is absent (clean clone)")
        return 0
    import tflite_subset as subset

    # `subset._schema()` imports the generated TFLite schema, which needs `flatbuffers` from
    # outside the repository. Its siblings ask `skip_reason()` first and so do we: without the
    # guard this selftest raised `ModuleNotFoundError` and took the whole `ci.sh` run with it
    # (measured 2026-12-04 on a python3 without flatbuffers) -- a check that cannot run has to
    # say so, which is INV-6.
    #
    # `subset._schema()` 要导入生成的 TFLite schema，而它依赖仓库外的 `flatbuffers`。兄弟文件都
    # 先问 `skip_reason()`，这里也一样：没有这道守卫时本自检抛 `ModuleNotFoundError`，并把整次
    # `ci.sh` 拖红（2026-12-04 在一个没装 flatbuffers 的 python3 上实测）——跑不了的检查必须说出来，
    # 这是 INV-6。
    reason = subset.skip_reason()
    if reason is not None:
        print(f"[emit_lstm_real_blob] selftest SKIPPED: {reason}")
        return 0

    schema = subset._schema()
    model = schema.ModelT.InitFromObj(
        schema.Model.GetRootAsModel(bytearray(model_path.read_bytes()), 0))
    blob = subset.translate(model)
    # Derived from the slot, not typed in: the first version hard-coded 560 (timesteps times
    # hidden) against a graph whose input is 28x28 image rows, and the interpreter's index error
    # looked like a wiring bug for a moment.
    # 从槽里推出来而不是手写：第一版硬编码 560（步数乘隐藏宽度），而这张图的输入是 28×28 的图像
    # 行，解释器的下标越界一度看起来像接线 bug。
    _v, _n, _s, slots = blobfmt.walk_slots(blob)
    count = next(slot["count"] for slot in slots if slot["byte_len"] == 0 and slot["rank"])
    activation = activation_pattern(count)
    first = interpret(blob, activation)
    second = interpret(blob, activation)
    assert first == second, "the interpreter is not deterministic"
    assert all(math.isfinite(value) for value in first), "a non-finite value came out"
    assert abs(sum(first) - 1.0) < 1e-5, f"the softmax does not sum to one: {sum(first)}"
    shifted = interpret(blob, [0.0] * count)
    assert shifted != first, "a different input produced the same output"
    print(f"[emit_lstm_real_blob] selftest OK ({len(first)} classes, sum={sum(first):.7f}, "
          f"argmax={first.index(max(first))}, zeros -> argmax={shifted.index(max(shifted))})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--emit-fixture", nargs="?", const=str(FIXTURE), default=None)
    parser.add_argument("--root", default=".")
    arguments = parser.parse_args()
    root = pathlib.Path(arguments.root)
    if arguments.selftest:
        return selftest(root)
    if arguments.emit_fixture:
        return build(pathlib.Path(arguments.emit_fixture), root)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
