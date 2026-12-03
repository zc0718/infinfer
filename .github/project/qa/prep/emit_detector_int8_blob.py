"""Emit the detector's int8 blob: the same 50-node graph, with every tensor quantised.

This is the artefact P5.3b exists for -- "the int8 detector blob is produced by the importer" -- and
it is deliberately built by **transforming the fp32 blob** rather than by translating the ONNX again.
The reason is that the fp32 blob is the graph the executor has already been held to: its slots, refs
and parameters are what `run()` and `run_i8()` read. Re-deriving them from the ONNX would give two
places that decide what the graph is.

Calibration comes from ONNX Runtime, on the same `detector.onnx` the blob was translated from, with
every intermediate tensor exposed as an output. That is the cheapest honest source of activation
ranges available here: the alternative is re-implementing the graph in Python, which would be a third
executor nobody asked for.

The scheme is **symmetric with zero point 0 everywhere except softmax**, because that is what the
operators impose: `infr_conv2d_i8` pads with the quantised zero and corrects `-zp * sum(w)`, so a
non-zero input zero point is legal but costs a correction; `add`/`sub` fold one zero point and need
all three tensors to share a mapping (G-339); and the int8 softmax body **emits** 1/256 with zero
point -128, which is the one deliberately asymmetric encoding in the graph. A conv reading that
softmax output therefore has to accept an asymmetric input -- which `infr_conv2d_i8` does.

**Status (2026-12-03).** This script emits the blob; the blob does **not** run yet. `run_i8` on
`detector_i8.blob` segfaults, and the next step is to find out where -- the three suspects are the
conv branch's asymmetric-input correction, a constant slot whose payload this script made runtime by
mistake, and the arena plan (65 slots, no liveness reuse). Recording it here rather than in a commit
message because the number below is real and the run is not: 27,192 B fp32 -> **10,995 B** int8.

**状态（2026-12-03）。** 本脚本能产出 blob，但 blob **还跑不起来**：`run_i8` 跑 `detector_i8.blob` 会
段错误，下一步是定位——三个嫌疑分别是卷积分支的非对称输入修正、某个被本脚本误改成运行期槽的常量、
以及 arena 规划（65 个槽、不做存活复用）。写在这里而不是只写在提交信息里，因为下面的数字是真的、而
那次运行不是：27,192 B fp32 → **10,995 B** int8。

这份产物就是 P5.3b 存在的理由——「检测器 int8 blob 由导入器产出」——而它刻意由**改造 fp32 blob** 得到，
而不是再翻译一次 ONNX。 이유是 fp32 blob 才是执行器已经被钉住的那张图：它的槽、引用与参数正是
`run()` 与 `run_i8()` 读的东西；再从 ONNX 推一遍，等于让「这张图是什么」有两个决定处。

标定来自 ONNX Runtime，用的是 blob 由之翻译的那份 `detector.onnx`，并把每个中间张量都暴露成输出。
这是这台机器上最便宜的诚实来源：另一条路是在 Python 里重实现整张图，那是第三个没人要的执行器。

方案是**除 softmax 外处处对称、零点为 0**，因为算子就是这么要求的：`infr_conv2d_i8` 用量化零做填充并
修正 `-zp * sum(w)`；`add`/`sub` 折一个零点、要求三个张量共用一份映射（G-339）；而 int8 softmax 体
**写出**的就是 1/256、零点 -128——图里唯一刻意非对称的编码。于是读它输出的那个卷积必须接受非对称
输入，而 `infr_conv2d_i8` 确实接受。
"""
import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
CASE = ROOT / "test_package" / "resources" / "kat" / "detector"
SOFTMAX_OUT_SCALE = 1.0 / 256.0
SOFTMAX_OUT_ZERO_POINT = -128


def op_name(code):
    for name, value in blobfmt.OP.items():
        if value == code:
            return name
    raise SystemExit(f"unknown op code {code}")


def calibrate(samples):
    """Per-tensor `max abs`, keyed by ONNX tensor name, from ONNX Runtime with every intermediate
    exposed as an output."""
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(CASE / "detector.onnx"))
    initializers = {tensor.name for tensor in model.graph.initializer}
    declared = {output.name for output in model.graph.output}
    for value in model.graph.value_info:
        if value.name not in declared and value.name not in initializers:
            model.graph.output.append(value)

    scratch = pathlib.Path("/tmp/detector_int8_blob")
    scratch.mkdir(parents=True, exist_ok=True)
    probe = scratch / "detector_probe.onnx"
    onnx.save(model, str(probe), save_as_external_data=False)

    session = ort.InferenceSession(str(probe), providers=["CPUExecutionProvider"])
    names = [output.name for output in session.get_outputs()]
    peak = dict.fromkeys(names, 0.0)
    for sample in samples:
        for name, value in zip(names, session.run(None, {"image": sample})):
            magnitude = float(np.max(np.abs(np.asarray(value, dtype=np.float64))))
            if magnitude > peak[name]:
                peak[name] = magnitude
    return peak


def samples(count):
    """The fixture image plus its sign-flipped and re-scaled variants. A single sample is a thin
    calibration set; these make the ranges less arbitrary without inventing data the model was not
    built from (the weights are a fixed-seed generator, so this is a demonstration, not a claim).
    """
    image = np.fromfile(CASE / "image.f32", dtype="<f4").reshape(1, 3, 32, 32).astype(np.float32)
    out = [image]
    out.append(-image)
    out.append(image * 0.5)
    out.append(np.roll(image, 3, axis=3))
    return out[:count]


def quantise(value_block, scale):
    """Symmetric int8 with zero point 0; the scale is chosen by the caller."""
    quantised = np.clip(np.round(value_block / scale), -127, 127).astype(np.int8)
    return quantised


def build(out_dir: pathlib.Path, sample_count: int):
    payload = (CASE / "detector.blob").read_bytes()
    version, node_count, slot_count, slots = blobfmt.walk_slots(payload)
    nodes = list(blobfmt.nodes(payload))
    if version != blobfmt.VERSION_V5:
        raise SystemExit(f"expected the v5 detector blob, found v{version}")

    peak = calibrate(samples(sample_count))

    def activation_scale(name):
        magnitude = peak.get(name, 0.0)
        scale = magnitude / 127.0 if magnitude > 0.0 else 1.0
        return scale

    # Which slots carry a softmax output: those are the only asymmetric ones.
    softmax_outputs = set()
    for op, _act, refs, outs, _p in nodes:
        if op_name(op) == "softmax":
            softmax_outputs.update(outs)

    # A constant's scale has to match whatever consumes it, so build the map of slot -> consumer
    # node first and give each constant its consumer's output scale.
    # `add`/`sub` fold **one** zero point, so their three tensors have to share a mapping (G-339).
    # The output therefore takes its input's scale rather than its own calibrated range: a sum of two
    # same-scale tensors needs one more bit, and buying that bit with a different mapping would make
    # the operator unable to serve the node at all.
    #
    # `add`/`sub` 折**一个**零点，所以它们的三个张量必须共用一份映射（G-339）。于是输出沿用输入的
    # scale，而不是它自己的标定范围：两个同 scale 张量之和要多一位，而用「换一份映射」去换那一位，
    # 会让算子根本无法服务这个节点。
    forced_scale = {}
    for op, _act, refs, outs, _p in nodes:
        if op_name(op) in ("add", "sub") and len(refs) >= 2 and outs:
            source = refs[0]
            scale = (SOFTMAX_OUT_SCALE if source in softmax_outputs
                     else activation_scale(slots[source]["name"]))
            forced_scale[outs[0]] = scale

    consumer_output_scale = {}
    for op, _act, refs, outs, _p in nodes:
        if not outs:
            continue
        out_index = outs[0]
        out_name = slots[out_index]["name"]
        scale = forced_scale.get(
            out_index,
            SOFTMAX_OUT_SCALE if out_index in softmax_outputs else activation_scale(out_name))
        for ref in refs:
            if slots[ref]["byte_len"] != 0:
                consumer_output_scale[ref] = scale

    # Per bias slot, the accumulator step of its convolution: `input_scale * weight_scale[oc]`.
    bias_scale = {}
    for op, _act, refs, outs, _p in nodes:
        if op_name(op) not in ("conv2d", "fc", "transpose_conv") or len(refs) < 3:
            continue
        in_index, w_index, b_index = refs[0], refs[1], refs[2]
        if slots[b_index]["dtype"] != blobfmt.DTYPE_I32:
            continue
        in_scale = (SOFTMAX_OUT_SCALE if in_index in softmax_outputs
                    else activation_scale(slots[in_index]["name"]))
        filter_values = np.frombuffer(
            payload, dtype="<f4",
            count=int(np.prod(slots[w_index]["dims"][: slots[w_index]["rank"]])),
            offset=slots[w_index]["payload"]).reshape(slots[w_index]["dims"][: slots[w_index]["rank"]])
        flat = filter_values.reshape(filter_values.shape[0], -1)
        per_channel = np.max(np.abs(flat), axis=1) / 127.0
        per_channel[per_channel == 0.0] = 1.0
        bias_scale[b_index] = (in_scale * per_channel).astype(np.float64)

    new_slots = []
    for index, slot in enumerate(slots):
        dims = slot["dims"][: slot["rank"]]
        count = int(np.prod(dims)) if dims else 1
        if slot["byte_len"] == 0:
            # A runtime activation.
            if index in softmax_outputs:
                quant = {"kind": "tensor", "scale": SOFTMAX_OUT_SCALE, "zero_point": SOFTMAX_OUT_ZERO_POINT}
            elif index in forced_scale:
                quant = {"kind": "tensor", "scale": forced_scale[index], "zero_point": 0}
            else:
                quant = {"kind": "tensor", "scale": activation_scale(slot["name"]), "zero_point": 0}
            new_slots.append((slot["name"], list(dims), b"", blobfmt.DTYPE_I8, quant))
            continue

        raw = np.frombuffer(payload, dtype="<f4", count=count, offset=slot["payload"])
        if slot["dtype"] == blobfmt.DTYPE_I32:
            # A bias lives in the **accumulator** domain: one int32 per output channel, scaled by
            # the input's step times that channel's weight step. The int32 bias the fp32 blob
            # carries is in real units, so it has to be re-derived, not copied -- copying it is the
            # classic "everything else is quantised but the bias is 1000x too large" failure.
            #
            # 偏置活在**累加器**域：每个输出通道一个 int32，按输入的步长乘该通道权重的步长缩放。
            # fp32 blob 里的 int32 偏置是真实单位，所以必须**重算**而不是照抄——照抄正是那个经典的
            # 「别的都量化了、偏置大了一千倍」。
            channel_scale = bias_scale.get(index)
            if channel_scale is None:
                raise SystemExit(f"bias slot {slot['name']} has no consuming convolution")
            real = raw.astype(np.float64)
            rescaled = np.round(real / channel_scale).astype("<i4")
            new_slots.append((slot["name"], list(dims), rescaled.tobytes(), blobfmt.DTYPE_I32, None))
            continue

        # A weight or other fp32 constant. Convolution filters get per-channel scales, because one
        # outlier channel would otherwise widen every other channel's step.
        is_filter = slot["rank"] == 4 and consumer_output_scale.get(index) is not None
        if is_filter:
            block = raw.reshape(dims)
            flat = block.reshape(block.shape[0], -1)
            per_channel = np.max(np.abs(flat), axis=1) / 127.0
            per_channel[per_channel == 0.0] = 1.0
            quantised = np.clip(np.round(flat / per_channel[:, None]), -127, 127).astype(np.int8)
            quant = {"kind": "channel", "scale": float(per_channel[0]), "zero_point": 0,
                     "channel_scales": [float(value) for value in per_channel]}
            new_slots.append((slot["name"], list(dims), quantised.tobytes(), blobfmt.DTYPE_I8, quant))
        else:
            scale = consumer_output_scale.get(index)
            if scale is None:
                magnitude = float(np.max(np.abs(raw))) if raw.size else 0.0
                scale = magnitude / 127.0 if magnitude > 0.0 else 1.0
            quant = {"kind": "tensor", "scale": float(scale), "zero_point": 0}
            new_slots.append((slot["name"], list(dims), quantise(raw, scale).tobytes(),
                              blobfmt.DTYPE_I8, quant))

    # Rebuild the node records in the v3 spelling (`in`/`out`/`w`/`b`), which is what the int8
    # reader parses: the detector has no node with more than two inputs, so nothing is lost.
    new_nodes = []
    for op, act, refs, outs, params in nodes:
        name = op_name(op)
        if not outs:
            new_nodes.append({"op": "output", "in": None, "out": None, "w": None, "b": None,
                              "act": "none", "p": params})
            continue
        entry = {"op": name, "in": slots[refs[0]]["name"] if refs else None,
                 "out": slots[outs[0]]["name"],
                 "w": slots[refs[1]]["name"] if len(refs) > 1 else None,
                 "b": slots[refs[2]]["name"] if len(refs) > 2 else None,
                 "act": "none", "p": params}
        new_nodes.append(entry)

    blob = blobfmt.build(new_slots, new_nodes, version=blobfmt.VERSION)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "detector_i8.blob").write_bytes(blob)
    (out_dir / "detector_i8.manifest.json").write_text(json.dumps({
        "graph": "detector_i8",
        "blob_version": blobfmt.VERSION,
        "blob_bytes": len(blob),
        "blob_sha256": hashlib.sha256(blob).hexdigest()[:16],
        "fp32_blob_bytes": len(payload),
        "node_count": len(new_nodes),
        "slot_count": len(new_slots),
        "calibration_samples": sample_count,
        "scheme": ("symmetric int8 (zero point 0) everywhere except softmax outputs, which carry "
                   "the int8 body's own 1/256 / -128"),
    }, indent=2) + "\n")
    return len(payload), len(blob)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=4, help="calibration samples (max 4)")
    parser.add_argument("--out", default=str(CASE), help="where detector_i8.blob lands")
    args = parser.parse_args()
    fp32_bytes, int8_bytes = build(pathlib.Path(args.out), args.samples)
    print(f"detector_i8: fp32 {fp32_bytes} B -> int8 {int8_bytes} B "
          f"({int8_bytes / fp32_bytes:.3%} of fp32)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
