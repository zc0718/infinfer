"""M7 ②: the detector's int8 blob, produced by **the importer** from a quantised model file.

Every int8 detector artifact before this one came from a measurement script that built the blob's
nodes and scales by hand (`emit_detector_int8_blob.py`). That is evidence about the *format* and
about the *executor*; it is not evidence about the product path, because a model that arrives as a
`.tflite` file never passes through that script. This one goes the other way round: take the int8
model TFLite's own converter produced for the same network (`emit_int8_tflite_baseline.py`), hand it
to `tflite_subset.translate()` -- the front end a user would run -- and write whatever comes out.

Three artifacts come out of one run, and each answers a different question:

  * `detector_tflite_i8.blob` -- the importer's own bytes. Nothing here edits them.
  * `image_i8.bin` -- the fp32 fixture image quantised with the **model's** input step (its zero
    point is -1, so the byte 0 is not the real zero).
  * `expect_boxes_i8.bin` / `expect_scores_i8.bin` -- what TFLite's interpreter answers on that
    input, in the model's own int8 domain. This is the reference the host test holds the executor
    to, and it is the only reference here: comparing against our own int8 output would prove that
    two of our implementations agree.

The agreement is **one step**, not zero, and the host test asserts that bound rather than hiding it.
The reason is written down where it belongs (the logistic curve: TFLite evaluates it with its own
integer approximation of `sigmoid`, this library evaluates the fp32 curve and requantises).

M7 ②：检测器的 int8 blob 由**导入器**从一个量化模型文件产出。此前每一个 int8 检测器产物都来自
一个手工搭节点、手工定步长的测量脚本——那是对**格式**与**执行器**的证据，不是对产品路径的证据，
因为以 `.tflite` 文件到达的模型从不经过那个脚本。这一份反过来：拿 TFLite 自己的转换器为同一个网络
产出的 int8 模型，交给 `tflite_subset.translate()`——用户会跑的那个前端——把它吐出来的东西写下来。

三个产物、三个问题：blob 是导入器自己的字节（本脚本一个都不改）；`image_i8.bin` 是按**模型**的输入
步长量化的 fp32 夹具图（零点为 -1，所以字节 0 不是实值零）；两个期望文件是 TFLite 解释器在同一
输入上的 int8 答案，也是宿主测试的唯一参考——拿我们自己的 int8 输出当参考，只能证明我们两份实现
彼此一致。

一致性是**一步**而不是零步，宿主测试断言这个界而不是把它藏起来。原因写在它该在的地方（logistic
曲线：TFLite 用它自己的整数近似算 `sigmoid`，本库算 fp32 曲线再量化）。
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import blobfmt  # noqa: E402
import tflite_subset  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
OUT = ROOT / "test_package" / "resources" / "kat" / "detector"
DEFAULT_MODEL = ROOT / "workspace" / "qa-tmp" / "infr-tflite-baseline" / "detector_int8.tflite"


def load(path: pathlib.Path):
    import schema_py_generated as schema

    return schema, schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytearray(path.read_bytes()), 0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=pathlib.Path, default=OUT / "image_nhwc.f32")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    args = parser.parse_args()

    schema, model = load(args.model)
    problems = tflite_subset.check(model)
    if problems:
        # A refusal is a work item, not a silent pass: name the first one and stop.
        raise SystemExit(f"[detector_i8_import] the importer refuses {len(problems)} thing(s): {problems[0]}")

    blob = tflite_subset.translate(model)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "detector_tflite_i8.blob").write_bytes(blob)

    version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
    constant_bytes = sum(slot["byte_len"] for slot in slots)
    runtime_bytes = sum(slot["count"] for slot in slots if slot["byte_len"] == 0)

    # The model's own input step, read from the model rather than assumed: this file exists to be the
    # one place where "what the model says" becomes "what the executor is held to".
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(args.model))
    interpreter.allocate_tensors()
    model_input = interpreter.get_input_details()[0]
    input_scale, input_zero = (float(v) for v in model_input["quantization"])

    image = np.fromfile(args.image, dtype="<f4").reshape(model_input["shape"])
    quantised = np.clip(np.rint(image / input_scale) + input_zero, -128, 127).astype(np.int8)
    (args.out / "image_i8.bin").write_bytes(quantised.tobytes())
    interpreter.set_tensor(model_input["index"], quantised)
    interpreter.invoke()

    outputs = {}
    for detail in interpreter.get_output_details():
        name = detail["name"]
        raw = interpreter.get_tensor(detail["index"]).astype(np.int8)
        outputs[name] = {
            "shape": [int(v) for v in detail["shape"]],
            "scale": float(detail["quantization"][0]),
            "zero_point": int(detail["quantization"][1]),
            "bytes": int(raw.nbytes),
        }
        suffix = "boxes" if raw.size == 1024 else "scores"
        (args.out / f"expect_{suffix}_i8.bin").write_bytes(raw.tobytes())
        outputs[name]["artifact"] = f"expect_{suffix}_i8.bin"

    manifest = {
        "schema": 1,
        "produced_by": ".github/project/qa/prep/emit_detector_int8_import_case.py",
        "model": {
            "path": str(args.model),
            "bytes": args.model.stat().st_size,
            "produced_by": ".github/project/qa/prep/emit_int8_tflite_baseline.py",
            "input": {"scale": input_scale, "zero_point": input_zero,
                      "shape": [int(v) for v in model_input["shape"]]},
            "outputs": outputs,
        },
        "blob": {
            "path": "detector_tflite_i8.blob",
            "bytes": len(blob),
            "version": version,
            "nodes": node_count,
            "slots": slot_count,
            "constant_bytes": constant_bytes,
            "runtime_bytes": runtime_bytes,
        },
        "note": [
            "The blob bytes are the importer's, unedited. A node, slot or scale that looks wrong in",
            "here is wrong in `.github/project/qa/prep/tflite_subset.py`, and that is the point.",
            "blob 的字节是导入器的、未经编辑。这里的节点、槽或步长若看起来不对，错的是",
            "`.github/project/qa/prep/tflite_subset.py`——这正是重点。",
        ],
    }
    (args.out / "detector_tflite_i8.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[detector_i8_import] blob {len(blob)} B: v{version}, {node_count} nodes, {slot_count} slots, "
          f"{constant_bytes} B constant + {runtime_bytes} B runtime")
    print(f"[detector_i8_import] input step {input_scale:.9g} zero point {input_zero}")
    for name, info in outputs.items():
        print(f"[detector_i8_import] {name}: {info['shape']} step {info['scale']:.9g} -> {info['artifact']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
