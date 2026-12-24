#!/usr/bin/env python3
"""Emit a weight-only INT8 translation of the public ``trained_lstm_int8.tflite`` model.

The public TFLite Micro example ships an int8-quantised LSTM.  This fixture
keeps its real int8 weight bytes (four input matrices, four recurrent matrices
and the FC matrix) in a v5 blob, dequantises each weight with a ``dequantize``
boundary node, and runs the existing fused-LSTM/FC/softmax graph with F32
activations.  It is explicitly a weight-only INT8 storage claim, not an int8
activation/requantisation claim.

Usage:
    $HOME/venv/build/bin/python3 .github/project/qa/prep/emit_lstm_real_int8.py
"""
from __future__ import annotations

import hashlib
import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4] / "api" / "infinfer_import"))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
MODEL_NAME = "trained_lstm_int8.tflite"
TARGET = ROOT / "test_package" / "resources" / "kat" / "lstm_real_int8"
TOLERANCE_ABS = 1e-3


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _find_model() -> pathlib.Path:
    path = next(ROOT.rglob(MODEL_NAME), None)
    if path is None:
        raise SystemExit(f"emit_lstm_real_int8: {MODEL_NAME} not found under workspace/")
    return path


def _activation_pattern(count: int) -> list[float]:
    return [_f32(0.5 * math.sin(index * 0.37) + 0.25 * math.cos(index * 0.11))
            for index in range(count)]


def _decode_slot(blob: bytes, slot: dict) -> list[float]:
    count = int(slot["count"])
    if slot["byte_len"] == 0:
        raise SystemExit(f"emit_lstm_real_int8: slot {slot['name']} has no payload")
    payload = blob[int(slot["payload"]):int(slot["payload"]) + int(slot["byte_len"])]
    if slot["dtype"] == blobfmt.DTYPE_I8:
        scale = float(slot["quant"].get("scale", 0.0))
        zero = int(slot["quant"].get("zero_point", 0))
        return [(byte - 256 if byte > 127 else byte) * scale - zero * scale
                for byte in payload[:count]]
    if slot["dtype"] == blobfmt.DTYPE_F32:
        return list(struct.unpack(f"<{count}f", payload))
    raise SystemExit(f"emit_lstm_real_int8: unsupported slot dtype {slot['dtype']}")


def _interpret(blob: bytes, activation: list[float]) -> list[float]:
    _version, _node_count, _slot_count, slots = blobfmt.walk_slots(blob)
    names = {code: name for name, code in blobfmt.OP.items()}
    values: dict[int, list[float]] = {}

    def resolve(index: int) -> list[float]:
        if index in values:
            return values[index]
        return _decode_slot(blob, slots[index])

    for op_code, _act, inputs, outputs, params in blobfmt.nodes(blob):
        op = names[op_code]
        if op == "input":
            values[outputs[0]] = list(activation)
        elif op == "dequantize":
            values[outputs[0]] = _decode_slot(blob, slots[inputs[0]])
        elif op == "lstm_fused":
            timesteps, width, hidden = int(params[0]), int(params[1]), int(params[2])
            matrices = [resolve(index) for index in inputs[1:9]]
            biases = [resolve(index) for index in inputs[9:13]]
            state_h = list(resolve(inputs[13]))
            state_c = list(resolve(inputs[14]))
            output: list[float] = []
            for step in range(timesteps):
                row = activation[step * width:(step + 1) * width]
                gates = []
                for gate in range(4):
                    pre = []
                    for unit in range(hidden):
                        fed = matrices[gate][unit * width:(unit + 1) * width]
                        back = matrices[4 + gate][unit * hidden:(unit + 1) * hidden]
                        total = biases[gate][unit]
                        total += sum(fed[index] * row[index] for index in range(width))
                        total += sum(back[index] * state_h[index] for index in range(hidden))
                        pre.append(total)
                    gates.append(pre)
                keep = [1.0 / (1.0 + math.exp(-value)) for value in gates[0]]
                forget = [1.0 / (1.0 + math.exp(-value)) for value in gates[1]]
                candidate = [math.tanh(value) for value in gates[2]]
                emit = [1.0 / (1.0 + math.exp(-value)) for value in gates[3]]
                state_c = [forget[u] * state_c[u] + keep[u] * candidate[u] for u in range(hidden)]
                state_h = [emit[u] * math.tanh(state_c[u]) for u in range(hidden)]
                output.extend(state_h)
            values[outputs[0]] = output
        elif op == "fc":
            weight = resolve(inputs[1])
            bias = resolve(inputs[2])
            source = resolve(inputs[0])
            width = len(source)
            rows = len(bias)
            values[outputs[0]] = [
                bias[row] + sum(weight[row * width + index] * source[index]
                                for index in range(width))
                for row in range(rows)
            ]
        elif op == "softmax":
            source = resolve(inputs[0])
            peak = max(source)
            exponentials = [math.exp(value - peak) for value in source]
            total = sum(exponentials)
            values[outputs[0]] = [value / total for value in exponentials]
        else:
            raise SystemExit(f"emit_lstm_real_int8: unsupported op {op}")
    return values[outputs[0]]


def build() -> int:
    import numpy as np
    import tensorflow as tf

    model_path = _find_model()
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    details = interpreter.get_tensor_details()
    ops = interpreter._get_ops_details()
    lstm_op = next(op for op in ops if op["op_name"] == "UNIDIRECTIONAL_SEQUENCE_LSTM")
    fc_op = next(op for op in ops if op["op_name"] == "FULLY_CONNECTED")

    # TFLite operand positions: 1..4 input matrices (i,f,c,o), 5..8 recurrent
    # matrices, 12..15 int32 gate biases, 18 output state, 19 cell state.
    input_indices = [int(lstm_op["inputs"][position]) for position in (1, 2, 3, 4, 5, 6, 7, 8)]
    bias_indices = [int(lstm_op["inputs"][position]) for position in (12, 13, 14, 15)]
    state_h_index = int(lstm_op["inputs"][18])
    state_c_index = int(lstm_op["inputs"][19])
    fc_weight_index = int(fc_op["inputs"][1])
    fc_bias_index = int(fc_op["inputs"][2])
    for index in input_indices + [fc_weight_index]:
        assert details[index]["dtype"] == np.int8, (index, details[index])
        scales = details[index]["quantization_parameters"]["scales"]
        zeros = details[index]["quantization_parameters"]["zero_points"]
        # TFLite reports the FC matrix's one scale repeated once per output row;
        # keep the real int8 bytes and reduce the identical record to one per-tensor
        # scale only after checking that every entry is the same.
        assert len(scales) >= 1 and int(zeros[0]) == 0, (index, scales, zeros)
        assert all(float(value) == float(scales[0]) for value in scales), (index, scales)
    assert interpreter.get_tensor(state_h_index).sum() == 0
    assert interpreter.get_tensor(state_c_index).sum() == 0

    weight_tensors = []
    for index in input_indices + [fc_weight_index]:
        raw = np.asarray(interpreter.get_tensor(index), dtype=np.int8)
        scales = details[index]["quantization_parameters"]["scales"]
        weight_tensors.append((raw.reshape(-1).tobytes(), list(raw.shape),
                               float(scales[0])))
    bias_values = []
    for index in bias_indices + [fc_bias_index]:
        detail = details[index]
        scale = float(detail["quantization_parameters"]["scales"][0])
        values = [float(int(value)) * scale for value in interpreter.get_tensor(index).reshape(-1)]
        bias_values.append([_f32(value) for value in values])

    activation = _activation_pattern(28 * 28)

    def f32_bytes(values: list[float]) -> bytes:
        return struct.pack(f"<{len(values)}f", *values)

    specs = [
        ("inp", [1, 28, 28], b"", blobfmt.DTYPE_F32, None, 0),
    ]
    # Eight LSTM matrices followed by the FC matrix.  Each is a real int8
    # constant and a F32 runtime slot written by a `dequantize` node.
    weight_names = ["w_ii", "w_if", "w_ic", "w_io",
                    "w_ri", "w_rf", "w_rc", "w_ro", "w_fc"]
    for name, (payload, dims, scale) in zip(weight_names, weight_tensors):
        specs.append((f"{name}_q", dims, payload, blobfmt.DTYPE_I8,
                      {"kind": "tensor", "scale": scale, "zero_point": 0}, 0))
        specs.append((name, dims, b"", blobfmt.DTYPE_F32, None, 0))
    for index, values in enumerate(bias_values[:4]):
        specs.append((f"b_{index}", [20], f32_bytes(values), blobfmt.DTYPE_F32, None, 0))
    specs.append(("b_fc", [10], f32_bytes(bias_values[4]), blobfmt.DTYPE_F32, None, 0))
    specs.append(("h0", [1, 20], f32_bytes([0.0] * 20), blobfmt.DTYPE_F32, None, 0))
    specs.append(("c0", [1, 20], f32_bytes([0.0] * 20), blobfmt.DTYPE_F32, None, 0))
    specs.append(("y_lstm", [1, 28, 20], b"", blobfmt.DTYPE_F32, None, 0))
    specs.append(("y_fc", [1, 10], b"", blobfmt.DTYPE_F32, None, 0))
    specs.append(("y_out", [1, 10], b"", blobfmt.DTYPE_F32, None, 0))

    nodes = [{"op": "input", "out": "inp"}]
    for name in weight_names:
        nodes.append({"op": "dequantize", "inputs": [f"{name}_q"], "outputs": [name]})
    nodes.append({
        "op": "lstm_fused",
        "inputs": ["inp", "w_ii", "w_if", "w_ic", "w_io", "w_ri", "w_rf", "w_rc", "w_ro",
                   "b_0", "b_1", "b_2", "b_3", "h0", "c0"],
        "outputs": ["y_lstm"],
        "p": (28, 28, 20, 0),
    })
    nodes.append({"op": "fc", "inputs": ["y_lstm", "w_fc", "b_fc"], "outputs": ["y_fc"]})
    nodes.append({"op": "softmax", "inputs": ["y_fc"], "outputs": ["y_out"], "p": (1, 0, 0, 0)})

    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)
    expected = _interpret(blob, activation)
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "blob.bin").write_bytes(blob)
    (TARGET / "input.bin").write_bytes(f32_bytes(activation))
    (TARGET / "expect.bin").write_bytes(f32_bytes(expected))
    (TARGET / "manifest.json").write_text(
        '{"graph":"lstm_real_int8","source":"public trained_lstm_int8.tflite",'
        '"mode":"weight_only_int8_storage","tolerance_abs":0.001,'
        f'"model_sha256_16":"{hashlib.sha256(model_path.read_bytes()).hexdigest()[:16]}",'
        '"note":"real int8 weight bytes dequantized by graph boundary nodes; F32 activations"}\n',
        encoding="utf-8")
    print(f"[lstm_real_int8] wrote {TARGET} blob={len(blob)} B nodes={len(nodes)} "
          f"slots={len(specs)} sum={sum(expected):.6f} argmax={expected.index(max(expected))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
