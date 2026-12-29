"""What does a **correct** int8 implementation achieve on this model? Measure it before setting a bar.

The plan's M7 criterion says the int8 detector's selected box set must match fp32's over >= 32
inputs. Before this file existed, that bar had never been checked against an implementation anyone
trusts -- so "0/32" could have meant "our int8 is broken" or "the bar is unreachable". It is the
first: TFLite's own int8 conversion of the same model also produces **0 identical sets out of 32**,
because the score threshold (0.68) turns a 1e-2 quantisation difference into a membership change.

What TFLite *does* achieve is **overlap**, and that is the number a bar can be built on:

    identical 0/32, overlap 481/514 (93.6%), fp32 selecting ~16 boxes per image

So the criterion becomes an overlap, not an equality, and its value comes from this measurement
rather than from a wish. The same script is the reference our own emitter is held to.

**Requires** a Python with `tensorflow` and `numpy` (this box: `~/venv/build`), plus the two TFLite
models `emit_int8_tflite_baseline.py` produces. It is not in `ci.sh` for that reason.

**一个正确的 int8 实现**在这张模型上能做到多少？先量，再定判据。

Plan 的 M7 判据要求 int8 检测器在 ≥32 张输入上的选中集合与 fp32 一致。在这个文件之前，那条杠从未
对着一个可信实现校过——所以「0/32」既可能是「我们的 int8 坏了」，也可能是「这条杠不可达」。答案是前者
的一半：TFLite 自己转出来的 int8 同样 **32 张里 0 张完全相同**，因为 0.68 的分数阈值会把 1e-2 的量化差
放大成集合成员的进出。

TFLite 真正能做到的是**重叠率**，而那才是一个可以立起来的数字（见上）。所以判据从「相等」改成「重叠」，
且它的值来自这次测量而不是愿望；同一个脚本就是我们的发射器要对齐的参照。

**依赖** `tensorflow` 与 `numpy`（本机 `~/venv/build`），以及 `emit_int8_tflite_baseline.py` 产出的两个
`.tflite`。正因如此它不进 `ci.sh`。
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
CASE = ROOT / "test_package" / "resources" / "kat" / "detector"
WORKDIR = ROOT / "workspace" / "qa-tmp"


def variants(count: int) -> list:
    base = np.fromfile(CASE / "image.f32", dtype="<f4").reshape(1, 3, 32, 32)
    nhwc = np.ascontiguousarray(np.transpose(base, (0, 2, 3, 1))).astype(np.float32)
    out = []
    for index in range(count):
        value = nhwc.copy()
        if index % 2 == 1:
            value = -value
        if index >= 2:
            flat = value.reshape(-1)
            value = np.roll(flat, (index * 7) % flat.size).reshape(nhwc.shape)
        out.append(value)
    return out


def run(interpreter, sample):
    detail = interpreter.get_input_details()[0]
    data = sample
    if detail["dtype"] == np.int8:
        scale, zero = detail["quantization"]
        data = np.clip(np.round(sample / scale + zero), -128, 127).astype(np.int8)
    interpreter.set_tensor(detail["index"], data)
    interpreter.invoke()
    values = []
    for output in interpreter.get_output_details():
        raw = interpreter.get_tensor(output["index"]).astype(np.float32)
        if output["dtype"] == np.int8:
            scale, zero = output["quantization"]
            raw = (raw - zero) * scale
        values.append(raw)
    return values


def nms(boxes, scores, max_out, iou_threshold, score_threshold):
    order = np.argsort(-scores)
    kept = []
    for index in order:
        if len(kept) >= max_out or scores[index] < score_threshold:
            break
        keep = True
        for other in kept:
            x1 = max(boxes[index][0], boxes[other][0])
            y1 = max(boxes[index][1], boxes[other][1])
            x2 = min(boxes[index][2], boxes[other][2])
            y2 = min(boxes[index][3], boxes[other][3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            area_i = max(0.0, boxes[index][2] - boxes[index][0]) * max(0.0, boxes[index][3] - boxes[index][1])
            area_o = max(0.0, boxes[other][2] - boxes[other][0]) * max(0.0, boxes[other][3] - boxes[other][1])
            union = area_i + area_o - inter
            if union > 0.0 and inter / union > iou_threshold:
                keep = False
                break
        if keep:
            kept.append(int(index))
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp32", default=str(WORKDIR / "ox2tf_keras" / "detector_float32.tflite"))
    parser.add_argument("--int8", default=str(WORKDIR / "detector_int8_full.tflite"))
    parser.add_argument("--inputs", type=int, default=32)
    parser.add_argument("--max-out", type=int, default=32)
    parser.add_argument("--iou", type=float, default=0.15)
    parser.add_argument("--score", type=float, default=0.68)
    args = parser.parse_args()

    import tensorflow as tf

    fp32 = tf.lite.Interpreter(model_path=args.fp32)
    fp32.allocate_tensors()
    int8 = tf.lite.Interpreter(model_path=args.int8)
    int8.allocate_tensors()

    identical = 0
    selected = 0
    common = 0
    for sample in variants(args.inputs):
        left = run(fp32, sample)
        right = run(int8, sample)
        left_boxes, left_scores = left[0][0], left[1][0].reshape(-1, 3).max(axis=1)
        right_boxes, right_scores = right[0][0], right[1][0].reshape(-1, 3).max(axis=1)
        a = nms(left_boxes, left_scores, args.max_out, args.iou, args.score)
        b = nms(right_boxes, right_scores, args.max_out, args.iou, args.score)
        identical += int(a == b)
        selected += len(a)
        common += len(set(a) & set(b))

    print(f"tflite int8 vs tflite fp32 over {args.inputs} inputs: identical {identical}/{args.inputs}, "
          f"overlap {common}/{selected} ({100.0 * common / max(1, selected):.1f}%), "
          f"fp32 selecting ~{selected / args.inputs:.1f} boxes per image")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
