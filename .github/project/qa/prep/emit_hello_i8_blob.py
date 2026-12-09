"""The first **real, quantised** model run end to end: TFLite-Micro's `hello_world_int8`.

What this fixture adds over `k_i8_conv_fc`: that one proves the reader dispatches on the operator a
hand-built graph declares; this one proves the whole chain closes on a model nobody here wrote --
a `.tflite` file translated by the importer, executed by the int8 reader, compared against the
function the model was trained to approximate. The model is three `FULLY_CONNECTED` layers with
`RELU` after the first two, input `[-pi, pi]`, output `sin(x)`.

The expectation is computed here, in Python, from the weights the **blob** carries rather than from
the `.tflite` file: if the importer wrote a weight into the wrong slot, or swapped two slots, the
bytes this file produces change and the C++ test says so. The arithmetic is the same fixed-point
rule the library executes, imported from `emit_k2_i8_blob` instead of restated.

这份夹具比 `k_i8_conv_fc` 多证明什么：那份证明「读取器按手写图声明的算子分派」；这份证明整条链在
一个**不是我们写的**模型上闭合——`.tflite` 由导入器翻译、由 int8 读取器执行、与模型被训练去逼近
的函数对比。模型是三层 `FULLY_CONNECTED`，前两层后接 `RELU`，输入 `[-pi, pi]`，输出 `sin(x)`。

期望值在这里用 Python 算，且**从 blob 携带的权重**算而不是从 `.tflite` 算：导入器把某个权重写错
槽、或把两个槽对调，本文件产出的字节就变，C++ 测试会说出来。算术用的是库执行的同一套定点规则，
从 `emit_k2_i8_blob` 导入，而不是重述一遍。
"""
import argparse
import json
import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402
import emit_k2_i8_blob as k2  # noqa: E402
import tflite_subset  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
MODEL = (ROOT / "workspace/referential_repos/tflite-micro/tensorflow/lite/micro/examples/hello_world"
         / "models" / "hello_world_int8.tflite")
SAMPLE_COUNT = 8
# The model is a quantised approximation of `sin`, so its own error is what the band has to fit.
# Measured on this fixture (see `selftest`), the worst sample is ~0.02 in absolute value; the
# assertion is 0.10 because the point is "the chain computes the function", not "the model is good".
#
# 这个模型是 `sin` 的量化近似，误差带要装得下它自己的误差。实测最差样本约 0.02（见 `selftest`），
# 断言取 0.10 是因为要主张的是“链算出了那个函数”，不是“模型很好”。
SIN_TOLERANCE = 0.10


class Unsupported(Exception):
    """Prerequisites missing or the model is outside the subset; the reason is the message."""


def skip_reason():
    """Why this generator cannot run here, or None. Mirrors `tflite_subset.skip_reason` so the two
    halves of the `.tflite` route skip for stated reasons instead of failing (INV-6).

    为什么这里跑不了，或者 None。与 `tflite_subset.skip_reason` 同一口径，让 `.tflite` 这条路的两半
    都按说出的理由跳过，而不是失败（INV-6）。
    """
    if not MODEL.is_file():
        return (f"the model is absent ({MODEL.relative_to(ROOT)}, which is gitignored); restore "
                "workspace/referential_repos/tflite-micro")
    return tflite_subset.skip_reason()


def load_blob():
    if skip_reason() is not None:
        raise Unsupported(skip_reason())
    schema = tflite_subset._schema()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytearray(MODEL.read_bytes()), 0))
    refused = tflite_subset.check(model)
    if refused:
        raise Unsupported(f"the model is outside the subset: {refused[:2]}")
    return tflite_subset.translate(model)


def payload(data, slot):
    return data[slot["payload"]:slot["payload"] + slot["byte_len"]]


def as_int8_list(raw):
    return [b - 256 if b > 127 else b for b in raw]


def quantise_sample(value, scale, zero_point):
    """One float sample to int8, with the same rounding the library's `infr_quantize_i8` uses."""
    scaled = (value / scale) + zero_point
    rounded = int(scaled + 0.5) if scaled >= 0 else int(scaled - 0.5)
    return max(-128, min(127, rounded))


def run_chain(data, x_bytes):
    """The blob's own chain, executed with the blob's own slots, weights and scales."""
    _version, _nodes, _slots, slots = blobfmt.walk_slots(data)
    activations = [k2.as_i8(b) for b in x_bytes]
    for op, act, inputs, outputs, _p in blobfmt.nodes(data):
        if op == blobfmt.OP["input"]:
            continue
        if op != blobfmt.OP["fc"]:
            raise Unsupported(f"this reader only runs `fc` for this model; got op {op}")
        in_slot, w_slot, b_slot = slots[inputs[0]], slots[inputs[1]], slots[inputs[2]]
        out_slot = slots[outputs[0]]
        out_c, in_c = w_slot["dims"][0], w_slot["dims"][1]
        weights = as_int8_list(payload(data, w_slot))
        bias = list(struct.unpack(f"<{out_c}i", payload(data, b_slot)))
        if len(activations) != in_c:
            raise Unsupported(f"fc expects {in_c} inputs, the previous stage produced {len(activations)}")
        produced = []
        for oc in range(out_c):
            row = weights[oc * in_c:(oc + 1) * in_c]
            accumulator = sum(a * b for a, b in zip(activations, row))
            correction = in_slot["quant"]["zero_point"] * sum(row) if in_slot["quant"]["zero_point"] else 0
            ratio = ((k2.as_f32(in_slot["quant"]["scale"]) * k2.as_f32(w_slot["quant"]["scale"]))
                     / k2.as_f32(out_slot["quant"]["scale"]))
            produced.append(k2.requant(accumulator - correction, bias[oc], k2.quantize_multiplier(ratio),
                                       out_slot["quant"]["zero_point"]))
        if act == 1:  # INFR_ACT_RELU: max(q, zero_point) in the int8 domain
            produced = [max(v, out_slot["quant"]["zero_point"]) for v in produced]
        activations = produced
    return activations


def sample_domain(scale, zero_point):
    """The float interval the input slot can represent, from its own scale and zero point.

    Not cosmetically important: this model's input zero point is -128, so the representable range
    is `[0, 3.14]` and not `[-pi, pi]`. Sampling a symmetric range sent every negative sample
    through the clamp and produced a fixture whose first four expectations were all -128 -- a
    fixture that looks like a model error and is really a sampling error. The domain is read from
    the slot, so it cannot disagree with the bytes.

    不是细节：这个模型的输入零点是 -128，所以可表示区间是 `[0, 3.14]` 而不是 `[-pi, pi]`。按对称区间
    取样会把每个负样本送进截断，产出一份前四个期望值全是 -128 的夹具——看起来像模型错了，其实是取样
    错了。区间从槽里读，于是它不可能与字节不一致。
    """
    return (-128 - zero_point) * scale, (127 - zero_point) * scale


def samples(scale, zero_point):
    """`SAMPLE_COUNT` inputs across the model's representable input interval, avoiding the edges."""
    low, high = sample_domain(scale, zero_point)
    span = high - low
    return [low + (span * (index + 0.5) / SAMPLE_COUNT) for index in range(SAMPLE_COUNT)]


def build(out_dir: pathlib.Path):
    blob = load_blob()
    _version, _nodes, _slots, slots = blobfmt.walk_slots(blob)
    input_slot = slots[0]
    scale = input_slot["quant"]["scale"]
    zero_point = input_slot["quant"]["zero_point"]
    values = samples(scale, zero_point)
    inputs = bytes(bytearray((quantise_sample(v, scale, zero_point) & 0xFF) for v in values))
    expected = [run_chain(blob, bytes([b]))[0] for b in inputs]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    # The deployable file next to the graph, same as the ONNX emitter: this is the TFLite half of
    # "the tree can produce what a caller ships" (gaps G-578).
    #
    # 可部署文件放在图旁边，与 ONNX 那个 emitter 一致：这是"树能产出调用方要发的东西"的
    # TFLite 半边（gaps G-578）。
    (out_dir / "model.infr").write_bytes(blobfmt.container_from_graph(blob))
    (out_dir / "input.i8").write_bytes(inputs)
    (out_dir / "expect.i8").write_bytes(bytes(bytearray((v & 0xFF) for v in expected)))
    out_scale = slots[int(len(slots) - 1)]["quant"]["scale"]
    out_zero = slots[int(len(slots) - 1)]["quant"]["zero_point"]
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "hello_world_int8",
        "source": str(MODEL.relative_to(ROOT)),
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "note": ("the real TFLite-Micro sine model, translated by tflite_subset and executed by the "
                 "int8 reader one sample at a time; `input.i8` holds one byte per sample and "
                 "`expect.i8` one output byte per sample"),
        "input_scale": scale,
        "input_zero_point": zero_point,
        "output_scale": out_scale,
        "output_zero_point": out_zero,
        "samples": len(values),
    }, indent=2) + "\n")
    return blob, inputs, expected, out_scale, out_zero, values


def dequantise(value, scale, zero_point):
    return (value - zero_point) * scale


def selftest():
    """Three claims: the expectation is reproducible, the chain computes `sin`, and the model is
    inside the subset (which `load_blob` already enforces by refusing to produce a blob).

    三条：期望值可复现；链算出了 `sin`；模型在子集内（`load_blob` 用“产出不了 blob”来保证）。
    """
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, inputs, expected, out_scale, out_zero, values = build(pathlib.Path(scratch))
        again = [run_chain(blob, bytes([b]))[0] for b in inputs]
        assert again == expected, "the reference is not deterministic"
        worst = 0.0
        for value, want in zip(expected, values):
            error = abs(dequantise(value, out_scale, out_zero) - math.sin(want))
            worst = max(worst, error)
        assert worst <= SIN_TOLERANCE, (
            f"the chain is {worst:.4f} away from sin at its worst sample, tolerance {SIN_TOLERANCE}")
        assert not any(v in (-128, 127) for v in expected), "an output saturates; the fixture would hide scale errors"
        return blob, expected, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "test_package" / "resources" / "kat" / "hello_i8"),
                        help="directory for model.blob / input.i8 / expect.i8 / manifest.json")
    parser.add_argument("--selftest", action="store_true", help="check the fixture's own claims")
    args = parser.parse_args()

    reason = skip_reason()
    if reason is not None:
        print(f"[emit_hello_i8_blob] SKIPPED: {reason}")
        return 0
    if args.selftest:
        _blob, expected, worst = selftest()
        print(f"[emit_hello_i8_blob] selftest OK (worst |sin| error {worst:.4f}, expected {expected})")
        return 0
    blob, _inputs, expected, out_scale, out_zero, _values = build(pathlib.Path(args.out))
    print(f"[emit_hello_i8_blob] v{blobfmt.VERSION} blob {len(blob)} B -> {args.out}")
    print(f"[emit_hello_i8_blob] {len(expected)} samples, output scale {out_scale} zp {out_zero}: {expected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
