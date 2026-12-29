"""What TFLite's own int8 model answers on the 32 variants the NMS test uses.

M7's ④ compares two things that are not the same kind of thing: our **int8** artifact against the
**fp32** graph's selections (93.6%). The 1.5 points between that and our 92.08% had no reference of
its own -- it could be our arithmetic drifting, or it could simply be what 8-bit costs on this
network. This script settles which, by asking the same question of the *reference toolchain*: TFLite's
interpreter, on the same 32 images, in the model's own int8 domain.

Nothing here computes an overlap; it only writes the bytes. The host test scores all three
(ours, TFLite's int8, the fp32 graph) with one implementation, so the comparison cannot be spoiled by
two different NMS implementations.

M7 ④ 比的其实是两种东西：我们的 **int8** 产物，对 **fp32** 图的选择（93.6%）。它与我们 92.08% 之间那
1.5 个点一直没有自己的参考——可能是我们的算术在漂，也可能只是 8 bit 在这张网上要付的代价。本脚本
让**参考工具链**回答同一个问题：TFLite 解释器、同样的 32 张图、模型自己的 int8 域。

这里不算重叠率，只写字节。三个数（我们的、TFLite int8 的、fp32 图的）由宿主测试用同一份实现算分，
于是比较不会被两套 NMS 实现搅乱。
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
OUT = ROOT / "test_package" / "resources" / "kat" / "detector"
DEFAULT_MODEL = ROOT / "workspace" / "qa-tmp" / "infr-tflite-baseline" / "detector_int8.tflite"

SIDE = 32
CHANNELS = 3
VARIANTS = 32


def variants(image_f32: pathlib.Path):
    """The test's own 32 images: NCHW fixture -> NHWC, negate on odd samples, then rotate."""
    nchw = np.fromfile(image_f32, dtype="<f4").reshape(CHANNELS, SIDE, SIDE)
    base = nchw.transpose(1, 2, 0).reshape(-1).astype(np.float32)
    for sample in range(VARIANTS):
        image = base.copy()
        if sample % 2 == 1:
            image = -image
        if sample >= 2:
            shift = (sample * 7) % image.size
            image = np.roll(image, -shift)
        yield sample, image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=pathlib.Path, default=OUT / "image.f32")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    args = parser.parse_args()

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(args.model))
    interpreter.allocate_tensors()
    detail = interpreter.get_input_details()[0]
    scale, zero = (float(v) for v in detail["quantization"])

    boxes = np.zeros((VARIANTS, 256 * 4), dtype=np.int8)
    scores = np.zeros((VARIANTS, 256 * 3), dtype=np.int8)
    for sample, image in variants(args.image):
        quantised = np.clip(np.rint(image / scale) + zero, -128, 127).astype(np.int8)
        interpreter.set_tensor(detail["index"], quantised.reshape(detail["shape"]))
        interpreter.invoke()
        for out in interpreter.get_output_details():
            raw = interpreter.get_tensor(out["index"]).astype(np.int8).reshape(-1)
            if raw.size == boxes.shape[1]:
                boxes[sample] = raw
            else:
                scores[sample] = raw

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "expect32_boxes_i8.bin").write_bytes(boxes.tobytes())
    (args.out / "expect32_scores_i8.bin").write_bytes(scores.tobytes())
    print(
        "[detector_i8_variants] %d variants: boxes %d B, scores %d B"
        % (VARIANTS, boxes.nbytes, scores.nbytes)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
