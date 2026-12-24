#!/usr/bin/env python3
"""Emit an F16 micro_speech classifier fixture from the public quantized model.

The weights come from ``micro_speech_quantized.tflite`` (the public TFLite
Micro example already vendored under ``workspace/referential_repos``).  The
original model is int8; this generator dequantizes its per-channel weights and
biases to float, rounds them once to binary16, and writes the F16 input and
float reference logits that the F16 runtime test compares against.  The
reference is computed with the dequantized float weights, independently of the
C operators.

Usage:
    $HOME/venv/build/bin/python3 .github/project/qa/prep/emit_micro_speech_f16_case.py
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
OUT = ROOT / "test_package" / "test" / "unit" / "micro_speech_f16_case.h"


def load_schema():
    sys.path.insert(0, str(SCHEMA_DIR))
    import schema_py_generated

    return schema_py_generated


def f16_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(value)))[0]


def f16_value(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def tensor_raw(model, tensor) -> bytes:
    index = tensor.Buffer()
    if not index:
        return b""
    data = model.Buffers(index).DataAsNumpy()
    if isinstance(data, int):
        return b""
    return bytes(data.tobytes())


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
        kind = tensor.Type()
        raw = tensor_raw(model, tensor)
        if kind == 9:
            values = [b - 256 if b > 127 else b for b in raw]
        else:
            values = list(struct.unpack(f"<{len(raw) // 4}i", raw))
        return values, dims, scales, zeros, kind

    conv_w, conv_dims, conv_scales, conv_zeros, conv_kind = info(8)
    conv_b, _, _, _, _ = info(0)
    fc_w, fc_dims, fc_scales, fc_zeros, fc_kind = info(7)
    fc_b, _, _, _, _ = info(1)
    in_q, in_dims, in_scales, in_zeros, in_kind = info(4)
    out_q, out_dims, out_scales, out_zeros, _ = info(2)
    logit_q, logit_dims, logit_scales, logit_zeros, _ = info(6)

    assert conv_kind == 9 and fc_kind == 9 and in_kind == 9, "expected int8 tensors"
    assert conv_dims == [1, 10, 8, 8], conv_dims
    assert fc_dims == [4, 4000], fc_dims
    assert in_dims == [1, 49, 40, 1], in_dims
    assert out_dims == [1, 25, 20, 8], out_dims
    assert logit_dims == [1, 4], logit_dims
    assert len(conv_scales) == 8 and len(fc_scales) == 1

    in_scale = in_scales[0]
    in_zp = in_zeros[0]
    out_scale = out_scales[0]
    out_zp = out_zeros[0]
    # The input is the dequantized public fixture's deterministic ramp, rounded
    # to F16.  The reference sees the F16-decoded value, not the float it was
    # rounded from.
    in_q = [((i * 37) % 251) - 125 for i in range(in_dims[0] * in_dims[1] * in_dims[2] * in_dims[3])]
    in_f32 = [(q - in_zp) * in_scale for q in in_q]
    in_f16 = [f16_bits(value) for value in in_f32]
    in_ref = [f16_value(bits) for bits in in_f16]

    # Conv weights in runtime `[oc, kh, kw, ic]` order.  The TFLite filter is
    # `[1, kh, kw, oc]`; each channel owns one scale.
    kh, kw, oc = conv_dims[1], conv_dims[2], conv_dims[3]
    conv_w_f32 = []
    for c in range(oc):
        scale = conv_scales[c]
        zero = conv_zeros[c] if c < len(conv_zeros) else 0
        for ky in range(kh):
            for kx in range(kw):
                q = conv_w[((ky * kw) + kx) * oc + c]
                conv_w_f32.append((q - zero) * scale)
    conv_w_f16 = [f16_bits(value) for value in conv_w_f32]
    conv_b_f32 = [conv_b[c] * in_scale * conv_scales[c] for c in range(oc)]

    # Conv reference, followed by RELU (the TFLite op has fused RELU).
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
                        w_index = ((c * kh + ky) * kw + kx)
                        acc += in_ref[(iy * in_w) + ix] * f16_value(conv_w_f16[w_index])
                hidden.append(max(acc, 0.0))

    # FC is a 1x1 convolution over the 4000-element hidden row.
    fc_scale = fc_scales[0]
    fc_zero = fc_zeros[0] if fc_zeros else 0
    fc_w_f16 = [f16_bits((q - fc_zero) * fc_scale) for q in fc_w]
    fc_b_f32 = [fc_b[o] * out_scale * fc_scale for o in range(4)]
    logits = []
    for o in range(4):
        acc = fc_b_f32[o]
        for k in range(4000):
            acc += hidden[k] * f16_value(fc_w_f16[o * 4000 + k])
        logits.append(acc)

    def f16_array(name: str, values: list[int]) -> str:
        body = ", ".join(f"0x{value:04X}U" for value in values)
        return f"static const uint16_t {name}[{len(values)}] = {{{body}}};\n"

    def f32_array(name: str, values: list[float]) -> str:
        body = ", ".join(repr(float(value)) for value in values)
        return f"static const float {name}[{len(values)}] = {{{body}}};\n"

    header = f"""/* Generated by .github/project/qa/prep/emit_micro_speech_f16_case.py -- do not edit.
 *
 * Source: {MODEL.relative_to(ROOT).as_posix()}
 * The public int8 micro_speech weights are dequantized once and rounded to F16;
 * the reference is computed from the F16-decoded weights and input.
 */
#ifndef INFR_TEST_MICRO_SPEECH_F16_CASE_H
#define INFR_TEST_MICRO_SPEECH_F16_CASE_H

#include <stdint.h>

#define MS_F16_IN_H {in_h}U
#define MS_F16_IN_W {in_w}U
#define MS_F16_IN_C 1U
#define MS_F16_OUT_H {out_h}U
#define MS_F16_OUT_W {out_w}U
#define MS_F16_OUT_C {oc}U
#define MS_F16_KH {kh}U
#define MS_F16_KW {kw}U
#define MS_F16_PAD_TOP {pad_top}U
#define MS_F16_PAD_BOTTOM {pad_bottom}U
#define MS_F16_PAD_LEFT {pad_left}U
#define MS_F16_PAD_RIGHT {pad_right}U
#define MS_F16_STRIDE {stride}U
#define MS_F16_FC_IN 4000U
#define MS_F16_FC_OUT 4U
#define MS_F16_TOLERANCE_ABS 0.01F

{f16_array("ms_f16_input", in_f16)}
{f16_array("ms_f16_conv_weights_ohwi", conv_w_f16)}
{f32_array("ms_f16_conv_bias", conv_b_f32)}
{f16_array("ms_f16_fc_weights", fc_w_f16)}
{f32_array("ms_f16_fc_bias", fc_b_f32)}
{f32_array("ms_f16_expected_logits", logits)}

#endif /* INFR_TEST_MICRO_SPEECH_F16_CASE_H */
"""
    OUT.write_text(header, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()} ({len(in_f16)} input, "
          f"{len(conv_w_f16)} conv weights, {len(fc_w_f16)} fc weights, "
          f"logits {[round(v, 6) for v in logits]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
