#!/usr/bin/env python3
"""Emit an F32 micro_speech classifier fixture from the public quantized model.

The public ``micro_speech_quantized.tflite`` model is int8.  This generator
dequantizes its weights and biases once to float32 and writes the float input,
``[oc, kh, kw, ic]`` conv weights and reference logits that the F32 runtime
test compares against.  It is a derived float baseline, not a separately
trained float model; the reference shares no code with the product operators.

Usage:
    $HOME/venv/build/bin/python3 .github/project/qa/prep/emit_micro_speech_f32_case.py
"""
from __future__ import annotations

import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve()
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
SCHEMA_DIR = ROOT / "workspace/referential_repos/tflite-micro/tensorflow/lite/micro/python"
MODEL = (ROOT / "workspace/referential_repos/tflite-micro/tensorflow/lite/micro/examples/micro_speech"
         / "models" / "micro_speech_quantized.tflite")
OUT = ROOT / "test_package" / "test" / "unit" / "micro_speech_f32_case.h"


def load_schema():
    sys.path.insert(0, str(SCHEMA_DIR))
    import schema_py_generated

    return schema_py_generated


def tensor_raw(model, tensor) -> bytes:
    index = tensor.Buffer()
    if not index:
        return b""
    data = model.Buffers(index).DataAsNumpy()
    if isinstance(data, int):
        return b""
    return bytes(data.tobytes())


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def main() -> int:
    schema = load_schema()
    model = schema.Model.GetRootAsModel(bytearray(MODEL.read_bytes()), 0)
    graph = model.Subgraphs(0)

    def info(index):
        tensor = graph.Tensors(index)
        quant = tensor.Quantization()
        scales = [quant.Scale(i) for i in range(quant.ScaleLength())] if quant else []
        zeros = [quant.ZeroPoint(i) for i in range(quant.ZeroPointLength())] if quant else []
        dims = [tensor.Shape(i) for i in range(tensor.ShapeLength())]
        raw = tensor_raw(model, tensor)
        values = [b - 256 if b > 127 else b for b in raw]
        return values, dims, scales, zeros

    conv_w, conv_dims, conv_scales, conv_zeros = info(8)
    conv_b, _, _, _ = info(0)
    fc_w, fc_dims, fc_scales, fc_zeros = info(7)
    fc_b, _, _, _ = info(1)
    in_q, in_dims, in_scales, in_zeros = info(4)
    out_dims = [graph.Tensors(2).Shape(i) for i in range(graph.Tensors(2).ShapeLength())]
    logit_scales = [graph.Tensors(6).Quantization().Scale(i)
                    for i in range(graph.Tensors(6).Quantization().ScaleLength())]
    logit_zeros = [graph.Tensors(6).Quantization().ZeroPoint(i)
                   for i in range(graph.Tensors(6).Quantization().ZeroPointLength())]

    assert conv_dims == [1, 10, 8, 8], conv_dims
    assert fc_dims == [4, 4000], fc_dims
    assert in_dims == [1, 49, 40, 1], in_dims
    assert out_dims == [1, 25, 20, 8], out_dims
    assert len(conv_scales) == 8 and len(fc_scales) == 1

    in_scale = in_scales[0]
    in_zp = in_zeros[0]
    out_scale = logit_scales[0] if logit_scales else 1.0
    fc_scale = fc_scales[0]
    fc_zero = fc_zeros[0] if fc_zeros else 0

    in_q = [((i * 37) % 251) - 125 for i in range(in_dims[0] * in_dims[1] * in_dims[2] * in_dims[3])]
    in_f32 = [f32((q - in_zp) * in_scale) for q in in_q]

    kh, kw, oc = conv_dims[1], conv_dims[2], conv_dims[3]
    conv_w_f32 = []
    for c in range(oc):
        scale = conv_scales[c]
        zero = conv_zeros[c] if c < len(conv_zeros) else 0
        for ky in range(kh):
            for kx in range(kw):
                q = conv_w[((ky * kw) + kx) * oc + c]
                conv_w_f32.append(f32((q - zero) * scale))
    conv_b_f32 = [f32(conv_b[c] * in_scale * conv_scales[c]) for c in range(oc)]

    stride = 2
    in_h, in_w = in_dims[1], in_dims[2]
    out_h, out_w = out_dims[1], out_dims[2]
    pad_h = max((out_h - 1) * stride + kh - in_h, 0)
    pad_w = max((out_w - 1) * stride + kw - in_w, 0)
    pad_top, pad_left = pad_h // 2, pad_w // 2
    pad_bottom, pad_right = pad_h - pad_top, pad_w - pad_left
    hidden = []
    for oy in range(out_h):
        for ox in range(out_w):
            for c in range(oc):
                acc = conv_b_f32[c]
                for ky in range(kh):
                    for kx in range(kw):
                        iy = oy * stride + ky - pad_top
                        ix = ox * stride + kx - pad_left
                        if iy < 0 or ix < 0 or iy >= in_h or ix >= in_w:
                            continue
                        w_index = (c * kh + ky) * kw + kx
                        acc += in_f32[(iy * in_w) + ix] * conv_w_f32[w_index]
                hidden.append(max(acc, 0.0))

    fc_w_f32 = [f32((q - fc_zero) * fc_scale) for q in fc_w]
    fc_b_f32 = [f32(fc_b[o] * out_scale * fc_scale) for o in range(4)]
    logits = []
    for o in range(4):
        acc = fc_b_f32[o]
        for k in range(4000):
            acc += hidden[k] * fc_w_f32[o * 4000 + k]
        logits.append(acc)

    def f32_array(name: str, values: list[float]) -> str:
        body = ", ".join(f"{float(value)!r}F" for value in values)
        return f"static const float {name}[{len(values)}] = {{{body}}};\n"

    header = f"""/* Generated by .github/project/qa/prep/emit_micro_speech_f32_case.py -- do not edit.
 *
 * Source: {MODEL.relative_to(ROOT).as_posix()}
 * Derived F32 baseline: the public int8 micro_speech weights are dequantized once to float.
 */
#ifndef INFR_TEST_MICRO_SPEECH_F32_CASE_H
#define INFR_TEST_MICRO_SPEECH_F32_CASE_H

#include <stdint.h>

#define MS_F32_IN_H {in_h}U
#define MS_F32_IN_W {in_w}U
#define MS_F32_IN_C 1U
#define MS_F32_OUT_H {out_h}U
#define MS_F32_OUT_W {out_w}U
#define MS_F32_OUT_C {oc}U
#define MS_F32_KH {kh}U
#define MS_F32_KW {kw}U
#define MS_F32_PAD_TOP {pad_top}U
#define MS_F32_PAD_BOTTOM {pad_bottom}U
#define MS_F32_PAD_LEFT {pad_left}U
#define MS_F32_PAD_RIGHT {pad_right}U
#define MS_F32_STRIDE {stride}U
#define MS_F32_FC_IN 4000U
#define MS_F32_FC_OUT 4U
#define MS_F32_TOLERANCE_ABS 1e-3F

{f32_array("ms_f32_input", in_f32)}
{f32_array("ms_f32_conv_weights_ohwi", conv_w_f32)}
{f32_array("ms_f32_conv_bias", conv_b_f32)}
{f32_array("ms_f32_fc_weights", fc_w_f32)}
{f32_array("ms_f32_fc_bias", fc_b_f32)}
{f32_array("ms_f32_expected_logits", logits)}

#endif /* INFR_TEST_MICRO_SPEECH_F32_CASE_H */
"""
    OUT.write_text(header, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()} ({len(in_f32)} input, "
          f"{len(conv_w_f32)} conv weights, {len(fc_w_f32)} fc weights, "
          f"logits {[round(v, 6) for v in logits]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
