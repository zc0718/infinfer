#!/usr/bin/env python3
"""Local-only YOLOX-Nano validation and showcase animation.

This script is deliberately not part of CI or qa/kat. It runs the Apache-2.0
YOLOX-Nano ONNX model with onnxruntime on a small COCO val2017 sample set,
writes a small detection reading, and renders an animated GIF/PNG for the
Sphinx showcase.

All GIF frames share one fixed 800x520 canvas. Each image is letterboxed into
the same drawable box, and every frame is painted from a fresh canvas so a
changing image can never leave the previous frame visible behind it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "workspace" / "yolo"
OUT_IMAGES = ROOT / "docs" / "images"
OUT_READING = ROOT / "docs" / "sphinx" / "scripts" / "readings" / "yolo_detections.json"
MODEL = WORK / "yolox_nano.onnx"
IMAGES = [
    ("000000000285.jpg", "COCO val2017 / 000000000285"),
    ("000000000632.jpg", "COCO val2017 / 000000000632"),
    ("000000000785.jpg", "COCO val2017 / 000000000785"),
]

# One fixed display canvas for every frame and every contact-sheet tile.
CANVAS_W, CANVAS_H = 800, 520
HEADER_H, FOOTER_H = 64, 44
INNER_X = 24
INNER_Y = HEADER_H + 8
INNER_W = CANVAS_W - 2 * INNER_X
INNER_H = CANVAS_H - HEADER_H - FOOTER_H - 8

BG = (9, 14, 24)
CARD = (15, 23, 38)
CYAN = (41, 211, 255)
INK = (236, 244, 252)

CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

COLORS = [
    (255, 84, 73),
    (30, 177, 255),
    (255, 193, 7),
    (82, 196, 26),
    (163, 113, 247),
    (0, 206, 180),
]


def preprocess(path: Path, size: int = 416):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    r = min(size / w, size / h)
    nw, nh = int(w * r), int(h * r)
    im2 = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im2, (0, 0))
    arr = np.asarray(canvas, dtype=np.float32)
    return im, arr, (w, h, r)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.45) -> list[int]:
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        ov = inter / (a + b - inter + 1e-9)
        order = order[1:][ov <= iou]
    return keep


def decode(out: np.ndarray, meta: tuple[int, int, float], thresh: float = 0.25):
    _, _, r = meta
    strides = [8, 16, 32]
    grids = []
    expanded = []
    for s in strides:
        hs = 416 // s
        xs, ys = np.meshgrid(np.arange(hs), np.arange(hs))
        grids.append(np.stack((xs, ys), 2).reshape(-1, 2))
        expanded.append(np.full((hs * hs, 1), s))
    grids = np.concatenate(grids, 0)
    expanded = np.concatenate(expanded, 0)
    raw = out[0]
    xy = (raw[:, :2] + grids) * expanded
    wh = np.exp(raw[:, 2:4]) * expanded
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    scores = raw[:, 4:5] * raw[:, 5:]
    cls_id = scores.argmax(1)
    cls_score = scores.max(1)
    mask = cls_score > thresh
    boxes = boxes[mask]
    cls_score = cls_score[mask]
    cls_id = cls_id[mask]
    keep = nms(boxes, cls_score)
    result = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i] / r
        result.append({
            "label": CLASSES[int(cls_id[i])],
            "score": round(float(cls_score[i]), 3),
            "box": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
        })
    return sorted(result, key=lambda d: -d["score"])


def font(size: int, bold: bool = True):
    paths = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for p in paths:
        try:
            return ImageFont.truetype(str(p), size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_rect(src_w: int, src_h: int) -> tuple[int, int, int, int, float]:
    """Return (off_x, off_y, draw_w, draw_h, scale) letterboxed in INNER."""
    scale = min(INNER_W / src_w, INNER_H / src_h)
    dw = max(1, int(round(src_w * scale)))
    dh = max(1, int(round(src_h * scale)))
    ox = INNER_X + (INNER_W - dw) // 2
    oy = INNER_Y + (INNER_H - dh) // 2
    return ox, oy, dw, dh, scale


def draw_frame(im: Image.Image, caption: str, dets: list[dict], phase: int, index: int) -> Image.Image:
    frame = Image.new("RGB", (CANVAS_W, CANVAS_H), BG)
    d = ImageDraw.Draw(frame)

    # header, fixed layout
    d.rectangle([0, 0, CANVAS_W, HEADER_H], fill=CARD)
    d.rectangle([0, HEADER_H - 3, CANVAS_W, HEADER_H], fill=(20, 48, 70))
    d.text((24, 14), "YOLOX-Nano · 416×416 · ONNX Runtime CPU", fill=INK, font=font(19))
    d.rounded_rectangle([CANVAS_W - 190, 14, CANVAS_W - 24, 48], radius=8, fill=(19, 65, 86))
    d.text((CANVAS_W - 174, 21), f"image {index + 1}/{len(IMAGES)} · frame {phase + 1}/3", fill=CYAN, font=font(13))

    # fixed inner stage
    d.rectangle([INNER_X, INNER_Y, INNER_X + INNER_W, INNER_Y + INNER_H], fill=(14, 21, 32), outline=(35, 58, 82), width=1)

    ox, oy, dw, dh, scale = fit_rect(im.width, im.height)
    disp = im.resize((dw, dh), Image.LANCZOS)
    frame.paste(disp, (ox, oy))

    # footer, fixed layout
    fy = CANVAS_H - FOOTER_H
    d.rectangle([0, fy, CANVAS_W, CANVAS_H], fill=CARD)
    d.rectangle([0, fy, CANVAS_W, fy + 3], fill=(20, 48, 70))
    d.text((24, fy + 13), caption, fill=(206, 220, 235), font=font(13, False))

    if phase == 0:
        # scanning band across the actual image window, not across blank canvas
        band_y = oy + int(dh * 0.28)
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for yy in range(max(oy, band_y - 22), min(oy + dh, band_y + 22)):
            a = int(110 * (1 - abs(yy - band_y) / 22))
            od.line([(ox, yy), (ox + dw, yy)], fill=(41, 211, 255, a))
        od.line([(ox, band_y), (ox + dw, band_y)], fill=(41, 211, 255, 235), width=2)
        d.rounded_rectangle([ox + 10, oy + 10, ox + 172, oy + 42], radius=6, fill=(9, 14, 24, 220))
        d.text((ox + 20, oy + 18), "scanning 416×416 input", fill=CYAN, font=font(13))
        frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
    else:
        show = dets if phase == 2 else dets[: min(len(dets), 3)]
        for i, det in enumerate(show):
            x1, y1, x2, y2 = det["box"]
            bx1 = max(ox, ox + x1 * scale)
            by1 = max(oy, oy + y1 * scale)
            bx2 = min(ox + dw, ox + x2 * scale)
            by2 = min(oy + dh, oy + y2 * scale)
            color = COLORS[i % len(COLORS)]
            d.rectangle([bx1, by1, bx2, by2], outline=color, width=3)
            label = f'{det["label"]} {det["score"]:.2f}'
            f = font(14)
            tb = d.textbbox((0, 0), label, font=f)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            lx1 = max(ox, min(bx1, ox + dw - tw - 12))
            ly1 = max(oy, by1 - th - 8)
            d.rounded_rectangle([lx1, ly1, lx1 + tw + 12, ly1 + th + 8], radius=5, fill=color)
            d.text((lx1 + 6, ly1 + 3), label, fill=(15, 20, 28), font=f)
        d.rounded_rectangle([CANVAS_W - 300, HEADER_H - 30, CANVAS_W - 20, HEADER_H - 4], radius=6, fill=(9, 14, 24))
        d.text((CANVAS_W - 288, HEADER_H - 25), f"detections {len(show)}/{len(dets)} · thresh 0.25 · NMS 0.45", fill=CYAN, font=font(12, False))

    return frame


def main() -> None:
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_READING.parent.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    meta = {
        "model": "YOLOX-Nano (ONNX, 416x416, Apache-2.0)",
        "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "dataset": "COCO val2017 sample images (4 images local; 3 rendered)",
        "postprocess": "score threshold 0.25, NMS IoU 0.45",
        "canvas": [CANVAS_W, CANVAS_H],
        "images": [],
    }
    frames: list[Image.Image] = []
    tiles: list[Image.Image] = []
    for idx, (fname, caption) in enumerate(IMAGES):
        path = WORK / fname
        im, arr, m = preprocess(path)
        out = sess.run(None, {"images": arr.transpose(2, 0, 1)[None].astype(np.float32)})[0]
        dets = decode(out, m)
        meta["images"].append({
            "file": fname,
            "caption": caption,
            "source_size": list(im.size),
            "detections": dets,
        })
        for phase in range(3):
            frames.append(draw_frame(im, caption, dets, phase, idx))
            if phase == 2:
                tiles.append(frames[-1].copy())

    # Fixed palette per frame, fixed canvas, and disposal=2 so every frame is a
    # complete repaint: no previous image can remain visible behind a new one.
    pal_frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    durations = [700, 700, 1200] * len(IMAGES)
    gif = OUT_IMAGES / "ALL_yolo_object_recognition.gif"
    pal_frames[0].save(
        gif,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=False,
    )

    gap = 14
    sheet = Image.new("RGB", (CANVAS_W, CANVAS_H * len(tiles) + gap * (len(tiles) - 1)), (245, 247, 250))
    y = 0
    for tile in tiles:
        sheet.paste(tile, (0, y))
        y += CANVAS_H + gap
    sheet.save(OUT_IMAGES / "ALL_yolo_object_recognition.png", optimize=True)

    meta["gif"] = gif.name
    meta["gif_bytes"] = gif.stat().st_size
    meta["gif_frame_size"] = [CANVAS_W, CANVAS_H]
    OUT_READING.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", gif, gif.stat().st_size)
    print("wrote", OUT_IMAGES / "ALL_yolo_object_recognition.png")
    for entry in meta["images"]:
        print(entry["file"], [(d["label"], d["score"]) for d in entry["detections"][:3]])


if __name__ == "__main__":
    main()
