#!/usr/bin/env python3
"""Emit an F16-storage copy of the committed real LSTM fixture.

The source weights are the committed ``test_package/resources/kat/lstm_real``
translation of the public ``trained_lstm.tflite`` model.  This script rebuilds
the same four-node graph as a v7 F16 blob, converts its F16 input and computes
the float reference from the F16-decoded weights, so the F16 path can be judged
against a real model rather than synthetic values.

Usage:
    python3 .github/project/qa/prep/emit_lstm_real_f16.py
"""
from __future__ import annotations

import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4] / "api" / "infinfer_import"))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
SOURCE = ROOT / "test_package" / "resources" / "kat" / "lstm_real"
TARGET = ROOT / "test_package" / "resources" / "kat" / "lstm_real_f16"


def f16_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(value)))[0]


def f16_value(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def f32_payload_to_f16(blob: bytes, slot: dict) -> bytes:
    count = int(slot["count"])
    values = struct.unpack_from(f"<{count}f", blob, int(slot["payload"]))
    return b"".join(struct.pack("<e", value) for value in values)


def slot_values(blob: bytes, slot: dict) -> list[float]:
    count = int(slot["count"])
    if slot["byte_len"] == 0:
        return [0.0] * count
    raw = blob[int(slot["payload"]):int(slot["payload"]) + int(slot["byte_len"])]
    return [f16_value(bits) for bits in struct.unpack(f"<{count}H", raw)]


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def interpret_f16(blob: bytes, input_values: list[float]) -> list[float]:
    _version, _nodes, _slots, slots = blobfmt.walk_slots(blob)
    names = {code: name for name, code in blobfmt.OP.items()}
    values: dict[int, list[float]] = {}
    for op_code, _act, inputs, outputs, params in blobfmt.nodes(blob):
        op = names[op_code]
        if op == "input":
            values[outputs[0]] = list(input_values)
        elif op == "lstm_fused":
            timesteps, width, hidden = int(params[0]), int(params[1]), int(params[2])
            matrices = [slot_values(blob, slots[index]) for index in inputs[1:9]]
            biases = [slot_values(blob, slots[index]) for index in inputs[9:13]]
            state_h = slot_values(blob, slots[inputs[13]])
            state_c = slot_values(blob, slots[inputs[14]])
            output: list[float] = []
            for step in range(timesteps):
                row = input_values[step * width:(step + 1) * width]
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
                keep = [sigmoid(gates[0][u]) for u in range(hidden)]
                forget = [sigmoid(gates[1][u]) for u in range(hidden)]
                candidate = [math.tanh(gates[2][u]) for u in range(hidden)]
                emit = [sigmoid(gates[3][u]) for u in range(hidden)]
                state_c = [forget[u] * state_c[u] + keep[u] * candidate[u] for u in range(hidden)]
                state_h = [emit[u] * math.tanh(state_c[u]) for u in range(hidden)]
                output.extend(state_h)
            values[outputs[0]] = output
        elif op == "fc":
            weight = slot_values(blob, slots[inputs[1]])
            bias = slot_values(blob, slots[inputs[2]])
            source = values[inputs[0]]
            width = len(source)
            rows = len(bias)
            values[outputs[0]] = [bias[r] + sum(weight[r * width + i] * source[i]
                                               for i in range(width))
                                  for r in range(rows)]
        elif op == "softmax":
            source = values[inputs[0]]
            peak = max(source)
            exponentials = [math.exp(value - peak) for value in source]
            total = sum(exponentials)
            values[outputs[0]] = [value / total for value in exponentials]
        else:
            raise SystemExit(f"emit_lstm_real_f16: unsupported op {op}")
    return values[outputs[0]]


def build():
    source_blob = (SOURCE / "blob.bin").read_bytes()
    input_f32 = struct.unpack("<784f", (SOURCE / "input.bin").read_bytes())
    input_f16 = b"".join(struct.pack("<e", value) for value in input_f32)
    input_ref = [f16_value(f16_bits(value)) for value in input_f32]

    version, node_count, slot_count, slots = blobfmt.walk_slots(source_blob)
    assert version == blobfmt.VERSION_V5, version
    names = {code: name for name, code in blobfmt.OP.items()}
    act_names = {code: name for name, code in blobfmt.ACT.items()}
    specs = []
    for slot in slots:
        dims = list(slot["dims"][:slot["rank"]])
        payload = f32_payload_to_f16(source_blob, slot) if slot["byte_len"] else b""
        specs.append((slot["name"], dims, payload, blobfmt.DTYPE_F16, None, slot.get("flags", 0)))
    slot_names = [slot["name"] for slot in slots]
    nodes = []
    for op_code, act_code, inputs, outputs, params in blobfmt.nodes(source_blob):
        nodes.append({
            "op": names[op_code],
            "act": act_names[act_code],
            "inputs": [slot_names[index] for index in inputs],
            "outputs": [slot_names[index] for index in outputs],
            "p": tuple(params),
        })
    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V7)
    expected = interpret_f16(blob, input_ref)

    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "blob.bin").write_bytes(blob)
    (TARGET / "input.bin").write_bytes(input_f16)
    (TARGET / "expect.bin").write_bytes(struct.pack(f"<{len(expected)}f", *expected))
    (TARGET / "manifest.json").write_text(
        '{"graph":"lstm_real_f16","source":"public trained_lstm.tflite via lstm_real",'
        '"tolerance_abs":0.01,"dtype":"f16"}\n', encoding="utf-8")
    print(f"[lstm_real_f16] wrote {TARGET} blob={len(blob)} B nodes={node_count} slots={slot_count} "
          f"expect_sum={sum(expected):.6f} argmax={expected.index(max(expected))}")


if __name__ == "__main__":
    build()
