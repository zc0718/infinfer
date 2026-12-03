#!/usr/bin/env python3
"""Where the int8 detector's remaining selection gap comes from, measured on the fp32 answer.

Why this exists
---------------
The int8 detector selects 85.1% of the boxes fp32 selects, against a reference implementation's
93.6% (gaps G-353, G-364). "Improve quantisation" is not an answer to that; the question is **which**
step is paying for it. This script answers it without touching the runtime: take ONNX Runtime's own
answer for the fixture image and its variants, quantise it with the steps the emitter actually
writes, run the same NMS, and compare selections.

What it measured (2026-12-03, 32 inputs, max 32 / IoU 0.15 / score 0.68):

    both steps as emitted (box 0.1343, score 0.01651)   78.5%
    box step only                                       96.9%
    score step only                                     80.1%
    score step 1/127, i.e. sized for the post-activation  90.6%

So the **class head's step** is the whole bill, and the box/DFL side is nearly free. That is why the
next increment is not "more bits everywhere": it is giving a bounded activation its own output
scale, which today's in-place contract forbids (G-364) and which therefore needs a format or ABI
decision rather than a quiet change here.

Needs onnxruntime, so it stays out of `ci.sh`; run it with the TF venv like the other measurement
scripts.
"""
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[4]
CASE = ROOT / "test_package" / "resources" / "kat" / "detector"

#: The steps `detector_i8.blob` actually carries, read back from the emitter's own calibration.
BOX_STEP = 0.13434956967830658
SCORE_STEP = 0.016505500301718712

MAX_OUT = 32
IOU_THRESHOLD = 0.15
SCORE_THRESHOLD = 0.68


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0.0 else 0.0


def nms(boxes, scores):
    keep = sorted([i for i in range(len(scores)) if scores[i] >= SCORE_THRESHOLD],
                  key=lambda index: -scores[index])
    picked = []
    while keep and len(picked) < MAX_OUT:
        best = keep.pop(0)
        picked.append(best)
        keep = [index for index in keep if iou(boxes[best], boxes[index]) <= IOU_THRESHOLD]
    return picked


def variants(image, count=32):
    """The same variants the test uses: a sign flip every other one, and a rotation after that."""
    out = []
    for index in range(count):
        value = image.copy()
        if index % 2 == 1:
            value = -value
        if index >= 2:
            value = np.roll(value, (index * 7) % value.size)
        out.append(value)
    return out


def overlap(session, image, box_step=0.0, score_step=0.0):
    reference = variant = common = 0
    for sample in variants(image):
        boxes, scores = session.run(None, {"image": sample.astype(np.float32)})
        boxes = boxes[0]
        scores = scores[0].reshape(-1).reshape(-1, 3).max(axis=1)
        wanted = nms(boxes, scores)
        got = nms(np.round(boxes / box_step) * box_step if box_step else boxes,
                  np.round(scores / score_step) * score_step if score_step else scores)
        reference += len(wanted)
        variant += len(got)
        common += len(set(wanted) & set(got))
    return common, max(reference, variant)


def main() -> int:
    model = onnx.shape_inference.infer_shapes(onnx.load(str(CASE / "detector.onnx")))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    image = np.fromfile(str(CASE / "image.f32"), dtype="<f4").reshape(1, 3, 32, 32)

    rows = [
        ("both steps as emitted", BOX_STEP, SCORE_STEP),
        ("box step only", BOX_STEP, 0.0),
        ("score step only", 0.0, SCORE_STEP),
        ("score step sized for [0, 1]", 0.0, 1.0 / 127.0),
    ]
    for label, box_step, score_step in rows:
        common, total = overlap(session, image, box_step, score_step)
        print(f"[attribute] {label:30s} {common:4d}/{total:4d} = {100.0 * common / total:5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
