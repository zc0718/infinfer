#!/usr/bin/env python3
"""Produce the "same model in TFLite int8" baseline that `int8_size.json` asks for.

**What this is.** `detector.onnx` is written by `emit_detector_case.py` from the torch module, so
the *same graph and the same weights* can be pushed through a TFLite converter. That is the one
comparison a TFLite consumer would make, and until now `same_model_tflite_int8_bytes` was `null`
because the box had no converter.

**Why it goes through a SavedModel instead of onnx2tf's own int8 mode.** onnx2tf's `-oiqt` builds the
quantised flatbuffer itself and its validator refuses the result:

    concatenation.cc:237 t->params.scale != output->params.scale (1098025328 != 1097973184)

i.e. it emits a `CONCATENATION` whose operands were calibrated independently and then deleted the
file. That measurement is worth keeping: it is what told this repository that a byte-moving
operator has to refuse a differing quantisation (G-339). The Keras/SavedModel bridge avoids the
problem entirely because **TFLite's own converter** does the calibration and reconciles the concat
scales itself.

**What the numbers mean.** Two models come out: one with a float interface and int8 internals
(23,688 B) and one that is int8 end to end (23,296 B). The int8 one is the figure the claim file
records, because "int8 model" means the tensors the target carries.

**What is checked, and what is not.** The production is checked for being *runnable*: the model is
loaded, one sample is run through it, and the two outputs are compared against the fp32 reference
that `emit_detector_case.py` wrote. The class branch is compared after an `NCHW` transpose, because
the ONNX output is `NCHW` while the TFLite one is `NHWC` -- comparing them without that transpose
reports a 0.49 error that is entirely the comparison's fault, which is what this script did on its
first run. Quantisation error is reported, not judged: the weights are a fixed-seed generator and
no accuracy claim exists to hold it against.

**Requires** a Python with `tensorflow`, `tf_keras`, `onnx2tf`, `onnx`, `numpy` -- on this box
`~/venv/build`. It is not part of `ci.sh` for that reason, and the number it produces is recorded
in `.github/project/int8_size.json` with the versions it was measured under.

**它是什么。** `detector.onnx` 由 `emit_detector_case.py` 从 torch 模块写出，所以**同一张图、同一批
权重**可以再过一次 TFLite 转换器。那正是 TFLite 消费者会做的比较；在此之前
`same_model_tflite_int8_bytes` 一直是 `null`，因为这台机器没有转换器。

**为什么绕 SavedModel 而不是用 onnx2tf 自己的 int8 模式。** onnx2tf 的 `-oiqt` 自己造量化
flatbuffer，而它的校验器拒绝产物（`concatenation.cc: params.scale != output->params.scale`），
然后把文件删掉。那次测量值得留着：它正是让本仓知道「搬字节的算子必须拒绝不同量化」的那条证据
（G-339）。走 Keras/SavedModel 桥就绕开了这个问题，因为标定与 concat scale 的调和由 **TFLite 自己
的转换器**完成。

**数字的含义。** 产出两个模型：浮点接口、int8 内部（23,688 B）与端到端 int8（23,296 B）。声明文件
记的是后者的字节数，因为「int8 模型」指的是目标端真正携带的那些张量。

**查了什么、没查什么。** 只查**能跑**：加载模型、跑一张样本、把两路输出与 `emit_detector_case.py`
写下的 fp32 参考比较。类分支比较前要做 `NCHW` 转置，因为 ONNX 输出是 `NCHW`、TFLite 是 `NHWC`——
不做这次转置会报 0.49 的误差，而那完全是比较本身的错（本脚本第一版就是这么错的）。量化误差只
报告、不判决：权重来自固定种子生成器，也没有精度主张可以拿去对照。

**依赖**一个带 `tensorflow`/`tf_keras`/`onnx2tf`/`onnx`/`numpy` 的 Python（本机是
`~/venv/build`）。正因如此它不进 `ci.sh`，它产出的数字连版本一起记在
`.github/project/int8_size.json` 里。
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
CASE = ROOT / "test_package" / "resources" / "kat" / "detector"
WORKDIR = ROOT / "workspace" / "qa-tmp" / "infr-tflite-baseline"


def convert(workdir: pathlib.Path) -> pathlib.Path:
    import tensorflow as tf
    import tf_keras  # noqa: F401  (onnx2tf's Keras export path needs it importable)

    subprocess.run(
        [sys.executable, "-m", "onnx2tf", "-i", "detector.onnx", "-o", str(workdir), "-okv3", "-coion"],
        cwd=CASE,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    bridge = workdir / ".detector_saved_model_bridge"
    if not bridge.is_dir():
        raise SystemExit(f"onnx2tf did not leave a SavedModel bridge at {bridge}")

    calib = np.fromfile(CASE / "image.f32", dtype="<f4").reshape(1, 3, 32, 32)
    calib = np.ascontiguousarray(np.transpose(calib, (0, 2, 3, 1))).astype(np.float32)

    converter = tf.lite.TFLiteConverter.from_saved_model(str(bridge))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([calib] for _ in range(32))
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    payload = converter.convert()

    out = workdir / "detector_int8.tflite"
    out.write_bytes(payload)
    return out


def verify(model: pathlib.Path) -> None:
    import tensorflow as tf

    calib = np.fromfile(CASE / "image.f32", dtype="<f4").reshape(1, 3, 32, 32)
    calib = np.ascontiguousarray(np.transpose(calib, (0, 2, 3, 1))).astype(np.float32)

    interpreter = tf.lite.Interpreter(model_content=model.read_bytes())
    interpreter.allocate_tensors()
    detail = interpreter.get_input_details()[0]
    scale, zero = detail["quantization"]
    quantised = np.clip(np.round(calib / scale + zero), -128, 127).astype(np.int8)
    interpreter.set_tensor(detail["index"], quantised)
    interpreter.invoke()

    got = []
    for output in interpreter.get_output_details():
        out_scale, out_zero = output["quantization"]
        raw = interpreter.get_tensor(output["index"]).astype(np.float32)
        got.append((raw - out_zero) * out_scale)

    boxes = np.fromfile(CASE / "boxes.f32", dtype="<f4").reshape(1, 256, 4)
    scores = np.fromfile(CASE / "scores.f32", dtype="<f4")  # NCHW, one flat vector
    scores_nchw = np.transpose(got[1], (0, 3, 1, 2)).reshape(-1)

    boxes_gap = float(np.max(np.abs(got[0] - boxes)))
    scores_gap = float(np.max(np.abs(scores_nchw - scores)))
    flips = int(
        np.sum(
            np.argmax(np.transpose(got[1], (0, 3, 1, 2)).reshape(3, -1), axis=0)
            != np.argmax(scores.reshape(3, -1), axis=0)
        )
    )
    print(f"baseline: loads and runs; boxes max abs {boxes_gap:.3e}, "
          f"scores max abs {scores_gap:.3e}, argmax flips {flips} of 256")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default=str(WORKDIR), help="where the bridge and "
                        "the .tflite land")
    args = parser.parse_args()

    workdir = pathlib.Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    model = convert(workdir)
    size = model.stat().st_size
    print(f"same_model_tflite_int8_bytes = {size}")
    verify(model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
