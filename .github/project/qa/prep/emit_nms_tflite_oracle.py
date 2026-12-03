#!/usr/bin/env python3
"""Ask **TFLite itself** what the NMS answer is, and commit the answer next to the fixture.

Why this file exists: the fixture's expectation was, until now, our own reference implementation. That
is a fine property test of `infr_nms_f32` but it is not evidence about TFLite -- two implementations
written by the same hand can agree and both be wrong about the corner order, the tie rule, or whether
the threshold comparison is strict. The claim `tflite: [NON_MAX_SUPPRESSION_V4, NON_MAX_SUPPRESSION_V5]`
in `matrix.yml` is a claim about TFLite, so the only thing that can settle it is TFLite.

How it is settled without making CI depend on TensorFlow:

  * this script builds a real `.tflite` model carrying **TFLite's own** `NON_MAX_SUPPRESSION_V4`
    builtin (not a Flex TF op -- the `ops:` line printed below is the proof, and it is printed rather
    than assumed), runs it on the fixture's boxes and scores, and writes the indices it returns to
    `tflite_expect.bin`;
  * that file is committed, and a host test compares **our executor's output** against it, byte for
    byte;
  * `emit_nms_blob.py`'s independent reference also has to agree with it, so the tree carries three
    things that meet at one answer: TFLite's kernel, a from-the-definition Python greedy loop, and
    `src/runtime/nms.cpp` behind the blob executor.

CI therefore needs no TensorFlow: it checks the committed file, and `--check` re-verifies the emitter
against it whenever TensorFlow *is* available.

**为什么需要这个文件**：夹具的期望值此前来自我们自己的一份参考实现。那是对 `infr_nms_f32` 的好性
质测试，但**不是关于 TFLite 的证据**——同一只手写的两份实现可以互相一致而同时把角点序、同分规则
或阈值是否严格搞错。`matrix.yml` 里 `tflite: [NON_MAX_SUPPRESSION_V4, NON_MAX_SUPPRESSION_V5]`
是关于 TFLite 的主张，能裁定它的只有 TFLite。

**如何在不让 CI 依赖 TensorFlow 的前提下裁定**：本脚本造一个真的 `.tflite` 模型，里面是
**TFLite 自己的** `NON_MAX_SUPPRESSION_V4` 内建算子（不是 Flex 的 TF 算子——下面那行 `ops:` 就
是证据，而且是**打印**出来的，不是假定的），在夹具的框与分数上跑一遍，把它返回的下标写进
`tflite_expect.bin`；该文件入库，宿主用例把**我们执行器的输出**逐字节与它比；同时
`emit_nms_blob.py` 那份独立参考也必须与它一致。于是本树有三样东西在同一个答案上相遇：TFLite 的
kernel、一份从定义写的贪心循环、以及 blob 执行器背后的 `src/runtime/nms.cpp`。

因此 CI 不需要 TensorFlow：它检查入库的那份文件；而在**装了** TensorFlow 的机器上，`--check`
会重新核对发生器与它是否仍然一致。
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import emit_nms_blob as fixture  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
OUT = ROOT / "test_package" / "resources" / "kat" / "nms_kat" / "tflite_expect.bin"
MODEL = ROOT / "test_package" / "resources" / "kat" / "nms_kat" / "nms_v4.tflite"
IMPORTED = ROOT / "test_package" / "resources" / "kat" / "nms_kat" / "nms_imported.blob"

# The C++ enum name of the builtin, checked after conversion. A model that quietly came out as a
# `FlexNonMaxSuppressionV4` would be a TF kernel wearing TFLite's clothes, and the oracle would then
# be measuring the wrong implementation while looking perfectly healthy.
#
# 转换之后要核对的内建算子名。若模型悄悄变成了 `FlexNonMaxSuppressionV4`，那就是一个披着 TFLite 外衣的
# TF kernel——于是 oracle 在看起来完全健康的同时量的是**另一个**实现。
EXPECTED_OP = "NON_MAX_SUPPRESSION_V4"


def build_model(boxes=None, max_output_size=None, iou_threshold=None, score_threshold=None):
    """A `.tflite` file whose only op is TFLite's `NON_MAX_SUPPRESSION_V4`.

    The signature is fixed at the number of boxes it is given rather than `None`-shaped: NMS is the
    one operator whose output length depends on the data, so a dynamic input would leave the
    converter free to produce a graph whose output shape is a guess. The defaults are this
    fixture's five boxes; the detector case passes its own 256 and its own thresholds, because the
    value of asking *TFLite's* kernel is not specific to five boxes.

    签名固定成传进来的框数而不是 `None` 形状：NMS 是唯一"输出长度取决于数据"的算子，动态输入会让
    转换器自由地产出一张输出形状靠猜的图。默认是本夹具的五个框；检测器案例传自己的 256 个框和
    自己的阈值，因为"去问 TFLite 的内核"这件事的价值与五个框无关。
    """
    import tensorflow as tf

    boxes = fixture.BOXES if boxes is None else boxes
    max_output_size = (fixture.MAX_OUTPUT_SIZE if max_output_size is None
                       else max_output_size)
    iou_threshold = fixture.IOU_THRESHOLD if iou_threshold is None else iou_threshold
    score_threshold = fixture.SCORE_THRESHOLD if score_threshold is None else score_threshold

    # The parameters keep the names `boxes`/`scores` on purpose: they are what the concrete function's
    # input signature is built from, so renaming them renames tensors inside the `.tflite` file and
    # the translated blob changes for a reason that has nothing to do with the arithmetic. That is
    # not a guess -- renaming them once made this file's `--check` report that the committed
    # `nms_imported.blob` "differs from what the importer writes today".
    #
    # 参数特意保留 `boxes`/`scores` 这两个名字：concrete function 的输入签名由它们构成，改名会让
    # `.tflite` 里的张量跟着改名，于是翻译出的 blob 变了，理由却与算术无关。这不是推测——改过一次
    # 之后，本文件的 `--check` 就报"已提交的 `nms_imported.blob` 与今天的导入器写出的不同"。
    def suppress(boxes, scores):
        selected, valid = tf.raw_ops.NonMaxSuppressionV4(
            boxes=boxes,
            scores=scores,
            max_output_size=max_output_size,
            iou_threshold=iou_threshold,
            score_threshold=score_threshold,
            pad_to_max_output_size=True)
        # Both outputs, because the count matters as much as the indices: our blob carries the
        # answer as "a padded list **and** how many of it are real", and V4's second output is
        # exactly that second half. Taking only the indices would leave the count uncompared and
        # still call it a match.
        #
        # 两个输出都要，因为计数与下标同等重要：blob 把答案表述成"一张填充过的表 **和** 其中几个是
        # 真的"，而 V4 的第二个输出正好是后半句。只取下标会让计数没被比较，却仍然被叫做"对上了"。
        return (selected, valid)

    signature = [
        tf.TensorSpec([len(boxes), 4], tf.float32),
        tf.TensorSpec([len(boxes)], tf.float32),
    ]
    concrete = tf.function(suppress, input_signature=signature).get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    # `TFLITE_BUILTINS` first and `SELECT_TF_OPS` second on purpose: the builtin must win, and the
    # check after conversion enforces that it did rather than trusting the intent.
    #
    # `TFLITE_BUILTINS` 在前、`SELECT_TF_OPS` 在后是有意的：内建算子必须赢，而转换后的检查强制它真
    # 的赢了，而不是相信意图。
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    return converter.convert()


def run_model(model_bytes: bytes, boxes=None, scores=None) -> tuple[list, int]:
    import numpy as np
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    ops = [detail["op_name"] for detail in interpreter._get_ops_details()]  # noqa: SLF001
    if ops != [EXPECTED_OP]:
        raise SystemExit(f"tflite oracle: model carries {ops}, expected exactly [{EXPECTED_OP}] -- a "
                         "converted model that is not the builtin proves nothing about the builtin")

    boxes = np.array(fixture.BOXES if boxes is None else boxes, dtype=np.float32)
    scores = np.array(fixture.SCORES if scores is None else scores, dtype=np.float32)
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], boxes)
    interpreter.set_tensor(interpreter.get_input_details()[1]["index"], scores)
    interpreter.invoke()
    outputs = interpreter.get_output_details()
    if len(outputs) != 2:
        raise SystemExit(f"tflite oracle: model has {len(outputs)} outputs, expected [indices, count]")
    selected = interpreter.get_tensor(outputs[0]["index"])
    valid = interpreter.get_tensor(outputs[1]["index"])
    indices = [int(value) for value in selected.tolist()]
    return indices, int(valid.reshape(-1)[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Record TFLite's own NMS answer for the fixture.")
    parser.add_argument("--check", action="store_true",
                        help="compare against the committed file instead of writing it")
    args = parser.parse_args()

    model_bytes = build_model()
    indices, total = run_model(model_bytes)
    # TFLite pads with `-1` up to `max_output_size` when `pad_to_max_output_size` is set, which is the
    # same convention the blob uses. If that ever stops being true, this is where it shows up and not
    # in a test three layers away.
    #
    # 设了 `pad_to_max_output_size` 时 TFLite 会补 `-1` 到 `max_output_size`，与 blob 的约定一致。若
    # 哪天不再如此，会在这里暴露，而不是在三层之外的用例里。
    # Sixteen bytes: three indices and the count, laid out exactly like `expect.bin`, so the two files
    # are byte-comparable and every consumer can read either one without a flag.
    #
    # 十六字节：三个下标加计数，布局与 `expect.bin` 完全相同，于是两个文件逐字节可比，任何消费方都
    # 不需要开关就能读其中任何一个。
    payload = struct.pack("<4i", *indices, total)
    ours = fixture.EXPECTED_SELECTED
    if indices != ours or total != fixture.EXPECTED_COUNT:
        raise SystemExit(f"tflite oracle: TFLite says {indices}/{total}, our reference says {ours}/"
                         f"{fixture.EXPECTED_COUNT} -- one of the two is wrong about the corner order, "
                         "the tie rule or the threshold")
    print(f"tflite oracle: ops = [{EXPECTED_OP}], TFLite selected = {indices} "
          f"(valid_outputs = {total}), our reference agrees")

    if args.check:
        if not OUT.exists():
            raise SystemExit(f"tflite oracle: {OUT} is missing")
        if OUT.read_bytes() != payload:
            raise SystemExit(f"tflite oracle: {OUT} differs from what TFLite returns today")
        print(f"tflite oracle: committed bytes match ({len(payload)} B)")
        import tflite_subset

        schema = tflite_subset._schema()
        model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytearray(model_bytes), 0))
        if IMPORTED.read_bytes() != tflite_subset.translate(model):
            raise SystemExit(f"tflite oracle: {IMPORTED} differs from what the importer writes today")
        print("tflite oracle: the imported blob matches what the translator writes today")
        return 0

    # And the **import** half: the same `.tflite` file through `tflite_subset.translate`, so the
    # repository carries the blob our importer writes from a real TFLite model and a host test can
    # run *that* graph against TFLite's own answer. Without this the translator arm would be checked
    # only by "it did not raise", which is the weakest possible evidence for a graph.
    #
    # 还有**导入**那一半：同一个 `.tflite` 过一遍 `tflite_subset.translate`，于是本仓带着一份"从真实
    # TFLite 模型写出来的 blob"，而宿主用例可以拿**那张图**对着 TFLite 自己的答案跑。没有这一步，
    # 翻译分支就只有"它没抛异常"这一条证据，那是关于一张图能有的最弱的证据。
    import tflite_subset

    schema = tflite_subset._schema()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytearray(model_bytes), 0))
    imported = tflite_subset.translate(model)
    OUT.write_bytes(payload)
    MODEL.write_bytes(model_bytes)
    IMPORTED.write_bytes(imported)
    print(f"wrote {OUT} ({len(payload)} B), {MODEL} ({len(model_bytes)} B) and "
          f"{IMPORTED} ({len(imported)} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
