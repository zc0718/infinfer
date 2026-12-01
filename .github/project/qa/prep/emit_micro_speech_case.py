#!/usr/bin/env python3
"""Emit the micro_speech classifier as a C header: weights, biases, input, expected logits.

Why a generator and not a hand-written fixture: the numbers have to come from the model file, or
the case is not about a real model. Everything here is read out of
`micro_speech_quantized.tflite` with the schema that ships inside the vendored tflite-micro tree,
and the expectation is computed by an implementation of the *definition* written in this file --
independent of the C operator it is compared against, which is the whole point of a reference.

Two mapping decisions this file embodies, both recorded in the operator-mapping page:

  * `DEPTHWISE_CONV_2D` with input depth 1 becomes a **dense** convolution with `groups = 1`.
    With one input channel a depthwise convolution and a dense one are the same arithmetic.
  * `FULLY_CONNECTED` becomes a **1x1 convolution**: `out[o] = sum_k x[k] * w[o][k]` is exactly
    what a 1x1 kernel with `in_channels = K` computes, so the FC layer needs no new operator at
    all. That also means the bias and the asymmetric zero point are handled by the code path
    proven in the int8 convolution tests rather than by a second implementation.
  * `RESHAPE` is elided (same byte count, a view) and `SOFTMAX` is not compared: it is monotone,
    so the predicted label is already visible in the logits.

`relu` is fused into the convolution in the model. With an output zero point of -128 it is a
no-op in the quantised domain (the activation's minimum *is* -128), and this file says so rather
than silently dropping it.

为什么用生成器而不是手写夹具：数字必须来自模型文件，否则这个案例就不是"真实模型"。这里全部从
`micro_speech_quantized.tflite` 里读（schema 来自仓内 tflite-micro），期望值由本文件里另写的一份
**定义**实现算出——与被比较的 C 算子不共享任何代码，这正是"参考实现"的意义。

Usage::

    python3 .github/project/qa/prep/emit_micro_speech_case.py
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve()
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
SCHEMA_DIR = ROOT / "workspace/referential_repos/tflite-micro/tensorflow/lite/micro/python"
MODEL = (ROOT / "workspace/referential_repos/tflite-micro/tensorflow/lite/micro/examples/micro_speech"
         / "models" / "micro_speech_quantized.tflite")
OUT = ROOT / "test_package" / "test" / "unit" / "micro_speech_case.h"


def load_schema():
    sys.path.insert(0, str(SCHEMA_DIR))
    import schema_py_generated

    return schema_py_generated


def tensor_bytes(model, tensor):
    """The raw little-endian bytes of a tensor, as a list of ints of its own width.

    `tensor.Buffer()` is an **index** into the model's buffer table, not a buffer. Reading it as
    an object is the mistake this function made first; it fails loudly now.
    """
    index = tensor.Buffer()
    raw = bytes(model.Buffers(index).DataAsNumpy().tobytes()) if index else b""
    kind = tensor.Type()
    if kind == 9:  # INT8
        return [b - 256 if b > 127 else b for b in raw]
    if kind == 2:  # INT32
        return [int.from_bytes(raw[i:i + 4], "little", signed=True) for i in range(0, len(raw), 4)]
    raise SystemExit(f"emit_micro_speech: unsupported tensor type {kind}")


def requant(accumulator, bias, multiplier, zero_point):
    """The written rule: `(accumulator + bias) * multiplier + zero_point`, saturated, rounded half
    away from zero. Transcribed from the operator's contract, not from its code."""
    scaled = (accumulator + bias) * multiplier + zero_point
    rounded = int(scaled + 0.5) if scaled >= 0 else int(scaled - 0.5)
    return max(-128, min(127, rounded))


def main():
    schema = load_schema()
    model = schema.Model.GetRootAsModel(bytearray(MODEL.read_bytes()), 0)
    graph = model.Subgraphs(0)

    def info(index):
        tensor = graph.Tensors(index)
        quant = tensor.Quantization()
        scales = [quant.Scale(i) for i in range(quant.ScaleLength())]
        zeros = [quant.ZeroPoint(i) for i in range(quant.ZeroPointLength())]
        dims = [tensor.Shape(i) for i in range(tensor.ShapeLength())]
        return tensor, dims, scales, zeros

    # Tensor indices straight from the model, asserted so a different export fails loudly instead
    # of emitting a case that is quietly about something else.
    # The convolution's geometry comes from the model's options, not from an assumption: the
    # first version of this generator hard-coded "valid padding, stride 2" and produced 20 output
    # rows where the model has 25. Reading SAME padding out of the file is also what surfaces the
    # asymmetry below.
    #
    # 卷积几何来自模型自己的 options，不是假设。这个生成器的第一版把"valid、stride 2"写死，
    # 算出 20 行输出而模型是 25 行。把 SAME 从文件里读出来，才看得见下面那个不对称。
    conv = schema.DepthwiseConv2DOptions()
    conv.Init(graph.Operators(1).BuiltinOptions().Bytes, graph.Operators(1).BuiltinOptions().Pos)
    assert conv.Padding() == 0, "emit_micro_speech: only SAME padding is modelled here"
    stride = conv.StrideH()

    conv_w, conv_w_dims, conv_w_scales, _ = info(8)
    conv_b, _, _, _ = info(0)
    fc_w, fc_w_dims, fc_w_scales, _ = info(7)
    fc_b, _, _, _ = info(1)
    in_t, in_dims, in_scales, in_zeros = info(4)
    conv_out_dims, conv_out_scales, conv_out_zeros = info(2)[1:]
    logits_dims, logits_scales, logits_zeros = info(6)[1:]
    assert conv_w_dims == [1, 10, 8, 8], conv_w_dims
    assert fc_w_dims == [4, 4000], fc_w_dims
    assert in_dims == [1, 49, 40, 1], in_dims
    assert conv_out_dims == [1, 25, 20, 8], conv_out_dims
    assert logits_dims == [1, 4], logits_dims
    assert len(conv_w_scales) == 8 and len(fc_w_scales) == 1

    # Deterministic input: the harness feeds a fixed pattern, not random numbers, so a failure is
    # reproducible and the expected output can be baked into the header.
    in_count = in_dims[0] * in_dims[1] * in_dims[2] * in_dims[3]
    x = [((i * 37) % 251) - 125 for i in range(in_count)]

    # Reference: dense conv, then 1x1 conv for the FC. Written from the definition.
    w_conv = tensor_bytes(model, conv_w)  # [1][kh][kw][oc]
    b_conv = tensor_bytes(model, conv_b)
    kh, kw, oc = conv_w_dims[1], conv_w_dims[2], conv_w_dims[3]
    in_h, in_w = in_dims[1], in_dims[2]
    x_zp, conv_zp = in_zeros[0], conv_out_zeros[0]
    conv_mul = [in_scales[0] * conv_w_scales[c] / conv_out_scales[0] for c in range(oc)]
    out_h = -(-in_h // stride)                    # SAME: ceil(in / stride)
    out_w = -(-in_w // stride)
    pad_h = max((out_h - 1) * stride + kh - in_h, 0)
    pad_w = max((out_w - 1) * stride + kw - in_w, 0)
    # SAME padding is asymmetric whenever an even kernel meets an odd input, which is the normal
    # case rather than a corner: top/bottom here are 4 and 5. The operator carries `pad_bottom`
    # and `pad_right` for exactly this (0 meaning "mirror the near side"), so the case is
    # expressible -- the earlier refusal in this generator is what forced that field into
    # existence.
    #
    # 偶数核配奇数输入时 SAME 天然不对称，这里是上 4 下 5，属于常态而不是边角。算子为此带了
    # `pad_bottom`/`pad_right`（0 表示与近端相同），所以这个案例可表达——正是这个生成器先前的
    # 拒绝，把这个字段逼了出来。
    pad_top, pad_left = pad_h // 2, pad_w // 2
    pad_bottom, pad_right = pad_h - pad_top, pad_w - pad_left
    y = []
    for oy in range(out_h):
        for ox in range(out_w):
            for c in range(oc):
                acc = 0
                for ky in range(kh):
                    for kx in range(kw):
                        iy = (oy * stride) + ky - pad_top
                        ix = (ox * stride) + kx - pad_left
                        # Padding is the quantised zero, so `(x - x_zp)` is 0 there: the
                        # reference simply skips out-of-range taps, which is the same number.
                        if iy < 0 or ix < 0 or iy >= in_h or ix >= in_w:
                            continue
                        w = w_conv[((ky * kw) + kx) * oc + c]
                        acc += (x[(iy * in_w) + ix] - x_zp) * w
                y.append(requant(acc, b_conv[c], conv_mul[c], conv_zp))

    w_fc = tensor_bytes(model, fc_w)
    b_fc = tensor_bytes(model, fc_b)
    fc_mul = in_scales[0] * 0 + conv_out_scales[0] * fc_w_scales[0] / logits_scales[0]
    logits = []
    for o in range(4):
        acc = 0
        for k in range(4000):
            acc += (y[k] - conv_zp) * w_fc[o * 4000 + k]
        logits.append(requant(acc, b_fc[o], fc_mul, logits_zeros[0]))

    def array(name, values, ctype):
        body = ", ".join(str(v) for v in values)
        return f"static const {ctype} {name}[{len(values)}] = {{{body}}};\n"

    header = f"""/* Generated by .github/project/qa/prep/emit_micro_speech_case.py -- do not edit.
 *
 * Source: {MODEL.relative_to(ROOT).as_posix()}
 * The expectation is computed from the definition in the generator, independently of the C
 * operator it is compared against.
 *
 * 由生成器产生的案例数据，不要手改。源模型见上面那行；期望值由生成器里另写的一份定义实现算出。
 */
#ifndef INFR_TEST_MICRO_SPEECH_CASE_H
#define INFR_TEST_MICRO_SPEECH_CASE_H

#include <stdint.h>

/* Geometry, straight from the model. */
#define MS_IN_H {in_h}U
#define MS_IN_W {in_w}U
#define MS_IN_C {in_dims[3]}U
#define MS_OUT_H {conv_out_dims[1]}U
#define MS_OUT_W {conv_out_dims[2]}U
#define MS_OUT_C {oc}U
#define MS_KH {kh}U
#define MS_KW {kw}U
#define MS_PAD_TOP {pad_top}U
#define MS_PAD_BOTTOM {pad_bottom}U
#define MS_PAD_LEFT {pad_left}U
#define MS_PAD_RIGHT {pad_right}U
#define MS_STRIDE {stride}U
#define MS_FC_IN {len(y)}U
#define MS_FC_OUT 4U

/* Quantisation: one scale for the input and the outputs, one per convolution channel. */
#define MS_IN_SCALE {in_scales[0]!r}F
#define MS_IN_ZP {x_zp}
#define MS_CONV_SCALE {conv_out_scales[0]!r}F
#define MS_CONV_ZP {conv_zp}
#define MS_FC_SCALE {fc_w_scales[0]!r}F
#define MS_LOGIT_SCALE {logits_scales[0]!r}F
#define MS_LOGIT_ZP {logits_zeros[0]}

{array("ms_input", x, "int8_t")}
{array("ms_conv_weights_ohwi", [w_conv[((ky * kw) + kx) * oc + c] for c in range(oc) for ky in range(kh)
                               for kx in range(kw)], "int8_t")}
{array("ms_conv_bias", b_conv, "int32_t")}
{array("ms_conv_scales", conv_w_scales, "float")}
{array("ms_fc_weights", w_fc, "int8_t")}
{array("ms_fc_bias", b_fc, "int32_t")}
{array("ms_expected_logits", logits, "int8_t")}

#endif /* INFR_TEST_MICRO_SPEECH_CASE_H */
"""
    OUT.write_text(header, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()} ({len(x)} input, {len(y)} hidden, "
          f"logits {logits})")


if __name__ == "__main__":
    main()
