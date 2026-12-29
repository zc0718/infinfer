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
import math
import json
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
CASE = ROOT / "test_package" / "resources" / "kat" / "detector"
SOFTMAX_OUT_SCALE = 1.0 / 256.0
MATRIX = ROOT / "src" / "kernel" / "matrix.yml"


def act_bound(name, magnitude):
    """The largest magnitude a fused activation can produce from inputs bounded by `magnitude`.

    A slot that carries an activation holds **post-activation** values, so calibrating it on the
    pre-activation peak over-provisions the step and throws away resolution exactly where a
    detector needs it -- the class head's step was 2.09/127 because the logits reach 2.09, while the
    probabilities it actually stores live in [0, 1]. The bound is exact for the activations below,
    which is why this is a function and not a fudge factor.

    携带激活的槽装的是**激活后**的值，用激活前的峰值标定会把步长放得过宽，恰好在检测器需要分辨率的地方
    丢掉分辨率：分类头的步长是 2.09/127，因为逻辑值到 2.09，而它实际存放的概率住在 [0, 1]。下面这些
    激活的界是**精确**的，所以这是个函数而不是一个拍出来的系数。
    """
    if name in ("none", "relu", "relu6"):
        return magnitude
    if name == "sigmoid":
        return max(1.0 / (1.0 + math.exp(-magnitude)), 1.0 - 1.0 / (1.0 + math.exp(-magnitude)))
    if name == "silu":
        # `x * sigmoid(x)` is unimodal-negative: its minimum is at x = -1.278 and is -0.278, and it
        # grows without bound. On [-p, p] the extremes are therefore -min(0.278, |silu(-p)|) and
        # silu(p).
        negative = min(0.278, abs((-magnitude) / (1.0 + math.exp(magnitude))))
        positive = magnitude / (1.0 + math.exp(-magnitude))
        return max(negative, positive)
    raise SystemExit(f"no bound is known for the activation {name!r}; refusing to guess one")


def activation_name(code):
    """The blob's name for an activation code, or a failure if the table has none.

    The code is a **file-format** number (`blobfmt.ACT`), so a number with no name means the blob
    would carry an activation nobody can read back; failing here keeps that out of a file.
    """
    for name, value in blobfmt.ACT.items():
        if value == code:
            return name
    raise SystemExit(f"activation code {code} has no name in blobfmt.ACT")


def int8_activations(path=MATRIX):
    """Fused activations the library can apply to an int8 tensor, read from the matrix.

    A fused activation is a node attribute, not an operator, so it has no kernel row; the matrix
    states the int8-capable ones in its own `activation_i8` list. The emitter asks it rather than
    keeping a second list that can drift, and a name here with no body in the library turns into a
    failing test rather than a wrong number (`infr_activation_i8` answers at run time).

    融合激活是节点属性而不是算子，所以它没有内核行；矩阵用它自己的 `activation_i8` 清单声明哪些能在
    int8 上跑。发射器问它而不是维护会漂移的第二份清单；清单里有、库里没有的名字会变成失败的测试。
    """
    import yaml

    document = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    return set(document.get("activation_i8") or [])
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
    # Run shape inference **before** harvesting the intermediates: an exported graph carries no
    # `value_info` for most tensors, so a name only shows up in it once inference has typed it.
    # Without this the six `Concat` outputs (`cat_1/3/4__concat1/2`) were absent, got no peak, and
    # fell back to scale 1.0 -- the DFL tensors reach ~115, so they clipped to a constant (G-354).
    #
    # 收集中间张量**之前**先跑 shape inference：导出的图对大多数张量没有 `value_info`，名字要等推断
    # 定型后才出现。少了这一步，六个 `Concat` 输出（`cat_1/3/4__concat1/2`）不在名单里、拿不到峰值、
    # 回落成 scale 1.0——而这些 DFL 张量到 ~115，于是被削成常数（G-354）。
    model = onnx.shape_inference.infer_shapes(model)
    initializers = {tensor.name for tensor in model.graph.initializer}
    declared = {output.name for output in model.graph.output}
    for value in model.graph.value_info:
        if value.name not in declared and value.name not in initializers:
            model.graph.output.append(value)

    # Optimisations off: fusion can absorb a `Concat` into the consumer, after which the tensor is
    # not materialised under its own name and its peak is lost. Calibration only needs a forward
    # pass, so speed is irrelevant here.
    #
    # 关掉优化：融合会把 `Concat` 并进消费者，之后那个张量不再以自己的名字落地、峰值就丢了。
    # 标定只需要一次前向，速度无关。
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    with tempfile.TemporaryDirectory(prefix="detector_int8_blob_") as scratch_name:
        probe = pathlib.Path(scratch_name) / "detector_probe.onnx"
        onnx.save(model, str(probe), save_as_external_data=False)
        session = ort.InferenceSession(str(probe), sess_options=options, providers=["CPUExecutionProvider"])
    names = [output.name for output in session.get_outputs()]
    peak = dict.fromkeys(names, 0.0)
    for sample in samples:
        # The **graph input** is not an output, so it never appears in `names`; without this line its
        # scale fell back to 1.0, the image quantised to +/-127 regardless of its real range, and
        # every downstream comparison was meaningless. The measurement that found it was the
        # per-slot divergence report, where slot 0 showed `scale 1`.
        #
        # **图输入**不是输出，所以它从不出现在 `names` 里；少了这一行，它的 scale 落回 1.0，图像不管
        # 真实范围都被量化到 ±127，下游一切比较都失去意义。发现它的是逐槽分歧报告——那里 slot 0 写着
        # `scale 1`。
        for name, value in zip(names, session.run(None, {"image": sample})):
            magnitude = float(np.max(np.abs(np.asarray(value, dtype=np.float64))))
            if magnitude > peak[name]:
                peak[name] = magnitude
        sample_peak = float(np.max(np.abs(sample.astype(np.float64))))
        if sample_peak > peak.get("image", 0.0):
            peak["image"] = sample_peak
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

    # ONNX Runtime reports the tensors under their **full** names, while a blob slot carries the
    # shortened one (`upsample_n~bd9a`). Looking the slot's name up in the full-name map missed, fell
    # back to magnitude 0, and then the scale unification pulled the neighbours down to that
    # fallback's scale -- which is how one missing lookup made every activation scale ~4000x too
    # small instead of just one.
    #
    # ONNX Runtime 用张量的**全名**报告，而 blob 槽带的是缩短后的名字（`upsample_n~bd9a`）。拿槽名去全名表里
    # 查会落空、回落到 0，随后 scale 统一又把邻居拉到那个回落值上——一次查不到就让**所有**激活 scale 小了
    # 约 4000 倍，而不只一个。
    peak = {name: value for name, value in
            ((raw, peak_value) for raw, peak_value in calibrate(samples(sample_count)).items()
             for _ in (0,))}
    peak = {}
    for raw_name, value in calibrate(samples(sample_count)).items():
        peak[raw_name] = value
        peak[blobfmt.short_name(raw_name)] = value

    def activation_scale(name):
        for index, slot in enumerate(slots):
            if slot["name"] == name:
                if index in curved:
                    # The consumer reads the **curved** slot, so that is the step a bias or another
                    # constant has to agree with. 消费者读的是**曲线后**的槽，所以偏置或别的常量必须
                    # 与那个步长一致。
                    return curved[index]
                if index in final_scale:
                    return final_scale[index]
        magnitude = peak.get(name, 0.0)
        return magnitude / 127.0 if magnitude > 0.0 else 1.0

    # Which slots carry a softmax output: those are the only asymmetric ones.
    softmax_outputs = set()
    for op, _act, refs, outs, _p in nodes:
        if op_name(op) == "softmax":
            softmax_outputs.update(outs)

    # A constant's scale has to match whatever consumes it, so build the map of slot -> consumer
    # node first and give each constant its consumer's output scale.
    # One scale per activation slot, decided **before** anything is quantised, because `add`/`sub`
    # fold one zero point and therefore require their three tensors to share a mapping (G-339/G-348).
    # Rather than teach the operator to requantise -- an ABI change -- the emitter *unifies* the two
    # operands' scales at their finer value. That is legal because an activation slot's scale is the
    # emitter's choice: weights do not depend on it, and every bias is re-derived from real units
    # against the final scale below. The cost is headroom, not correctness, and it is stated rather
    # than hidden.
    #
    # **每个激活槽一个 scale，在量化任何东西之前就定下来**，因为 `add`/`sub` 折一个零点、因此要求三个
    # 张量共用一份映射（G-339/G-348）。发射器选择**统一**两个操作数的 scale（取更细的那个）而不是教会算子
    # 做再量化——那是 ABI 改动。这样做合法，因为激活槽的 scale 是发射器的选择：权重不依赖它，而每个偏置
    # 都在下面按最终 scale 从真实单位重算。代价是余量而不是正确性，且写出来而不是藏着。
    # A slot the graph **produces** must have a measured peak. Falling back to scale 1.0 is how
    # `cat_3__concat2` -- a DFL tensor whose values reach ~115 -- got an int8 range of +/-127 and
    # clipped to a constant, silently: the blob was readable, ran, and lied. A fallback that
    # produces a legal file is worse than an exception, so this raises instead.
    #
    # 图**产出**的槽必须有实测峰值。回落成 scale 1.0 就是 `cat_3__concat2` 的来历——那是个 DFL 张量，
    # 值到 ~115，却拿到 ±127 的 int8 范围、被削成常数，而且是静默的：blob 能读、能跑、结论是错的。
    # 能产出合法文件的回落比抛异常更坏，所以这里直接抛。
    def peak_of(name):
        """The measured magnitude of the tensor behind a slot name.

        The v5 translation gives a `Concat`'s pieces a `__concatN` suffix (`cat_1__concat1`) that
        the ONNX does not carry (there the tensor is plain `cat_1`), so a straight lookup misses
        six real tensors and they end up at scale 1.0.

        v5 翻译给 `Concat` 的分片加了 `__concatN` 后缀（`cat_1__concat1`），而 ONNX 里那个张量就叫
        `cat_1`，直接查会漏掉六个真张量、它们会落到 scale 1.0。
        """
        magnitude = peak.get(name, 0.0)
        if magnitude <= 0.0:
            magnitude = peak.get(name.split("__")[0], 0.0)
        return magnitude

    uncalibrated = [slot["name"] for index, slot in enumerate(slots)
                    if slot["byte_len"] == 0 and index not in softmax_outputs
                    and peak_of(slot["name"]) <= 0.0]
    if uncalibrated:
        raise SystemExit("no measured peak for produced slot(s): " + ", ".join(uncalibrated))

    # Which activation each produced slot carries, so its step can be calibrated on the range the
    # slot really holds rather than on the range its producer emitted.
    #
    # 每个产出槽携带哪个激活，好让它的步长按它**真正存放**的范围标定，而不是按它的生产者吐出的范围。
    slot_act = {}
    for op, act, refs, outs, _p in nodes:
        if act == 0 or not outs:
            continue
        for out in outs:
            if out != 4294967295:
                slot_act[out] = activation_name(act)

    final_scale = {}
    for index, slot in enumerate(slots):
        if slot["byte_len"] != 0:
            continue
        if index in softmax_outputs:
            final_scale[index] = SOFTMAX_OUT_SCALE
        else:
            magnitude = peak_of(slot["name"])
            if index in slot_act:
                # The step has to cover the **pre-activation** value, not the post-activation one:
                # the runtime writes `requant(acc)` into the slot and only then applies the
                # activation in place, so a step narrowed to the post-activation range clips the
                # value before the curve ever sees it. Measured: narrowing the class head to 1/127
                # turned a one-step score error into a nine-step one, because a logit of 2.1
                # saturates a slot that only spans +/-0.89.
                #
                # What the bound *is* good for is the other direction -- checking that the curve
                # cannot produce anything the step does not cover.
                #
                # 步长必须覆盖**激活前**的值，而不是激活后的：运行时先把 `requant(acc)` 写进槽，再就地
                # 施加激活，所以按激活后范围收窄的步长会在曲线看到它之前就把值削掉。实测：把分类头
                # 收窄到 1/127，把一步的分数误差变成了九步，因为逻辑值 2.1 会让只跨 ±0.89 的槽饱和。
                #
                # 这个界真正的用处是反方向——确认曲线不可能产出步长覆盖不了的值。
                if act_bound(slot_act[index], magnitude) > magnitude * 1.000001:
                    raise SystemExit(f"the {slot_act[index]} activation on {slot['name']} can leave the "
                                     "range its step covers")
            final_scale[index] = magnitude / 127.0 if magnitude > 0.0 else 1.0
    # **Which bounded activations get a slot of their own**, decided here -- before any bias is
    # derived -- because a bias in the accumulator domain is scaled by the *step of the slot its
    # convolution reads*. Splitting a producer changes that step, and deriving the bias from the
    # old one is a real error: it puts the class head's logits 0.6 away from the reference.
    #
    # Two conditions, both of them contracts rather than preferences:
    #   1. the curve must not be able to leave its input's range (else a finer step clips it);
    #   2. no shared operator (`add`/`sub`/`concat`/`max_pool2d`/`slice`/`transpose`/`resize`) may
    #      weld the slot, because those require one mapping across the whole group (G-339).
    #
    # **哪些有界激活获得自己的槽**，在这里就定下来——在任何偏置被推导**之前**，因为累加器域的偏置是按
    # 它的卷积**读的那个槽的步长**缩放的。拆开一个生产者会改变那个步长，用旧的推偏置是实打实的错：
    # 它会把分类头的逻辑值放到离参考 0.6 远的地方。
    #
    # 两个条件都是契约而不是偏好：①曲线不能出得了输入的范围（否则更细的步长会削它）；②没有共享算子
    # （`add`/`sub`/`concat`/`max_pool2d`/`slice`/`transpose`/`resize`）焊住那个槽，因为它们要求整组
    # 共用一份映射（G-339）。
    shared_groups = set()
    for op, _act, refs, outs, _p in nodes:
        if op_name(op) in ("add", "sub", "concat", "max_pool2d", "slice", "transpose", "resize"):
            shared_groups.update(outs)
            shared_groups.update(refs)

    curved = {}   # produced slot index -> the step its activation node will use
    for op, act, _refs, outs, _p in nodes:
        if act == 0 or not outs:
            continue
        produced = outs[0]
        name_of_act = activation_name(act)
        pre_peak = peak_of(slots[produced]["name"])
        bound = act_bound(name_of_act, pre_peak)
        if bound < pre_peak and produced not in shared_groups:
            curved[produced] = bound / 127.0

    # Every operator that moves bytes unchanged -- or folds one zero point -- needs its slots to
    # share a mapping (G-339). `add`/`sub` are the arithmetic case; `concat`, `max_pool2d`, `slice`,
    # `transpose` and `resize` are the byte-move case, and both are the same rule as far as the
    # emitter is concerned. Running it to a fixpoint matters because unifying one node's scales can
    # change a slot an earlier pass already settled.
    #
    # 每个**不改字节含义**的算子都要它的槽共用一份映射（G-339）：`add`/`sub` 是算术那一侧，`concat`、
    # `max_pool2d`、`slice`、`transpose`、`resize` 是搬字节那一侧，而对发射器来说它们是同一条规则。
    # 要迭代到不动点，因为统一一个节点的 scale 会改动前面已经定下的槽。
    SHARED = ("add", "sub", "concat", "max_pool2d", "slice", "transpose", "resize")
    for _round in range(8):
        changed = False
        for op, _act, refs, outs, _p in nodes:
            if op_name(op) not in SHARED or not outs:
                continue
            members = [ref for ref in refs if ref in final_scale] + [outs[0]]
            if len(members) < 2:
                continue
            # The **coarsest** of the members, not the finest. Taking the minimum looked like "keep the
            # most precision", and it is exactly backwards: the smallest-range operand then dictates
            # everyone's step, and every larger operand saturates at the first layer that touches it.
            # Saturation is catastrophic and resolution loss is graceful, so the shared scale has to
            # fit the largest range in the group.
            #
            # 取**最粗**的那个而不是最细的。取最小看起来像「保留最多精度」，其实是反的：范围最小的操作数
            # 决定了所有人的步长，而任何更大的操作数在碰到它的第一层就饱和。饱和是灾难性的、精度损失是
            # 渐进的，所以共享 scale 必须容纳组内最大的范围。
            common = max(final_scale[ref] for ref in members)
            for ref in members:
                if final_scale[ref] != common:
                    final_scale[ref] = common
                    changed = True
        if not changed:
            break

    consumer_output_scale = {}
    for op, _act, refs, outs, _p in nodes:
        if not outs:
            continue
        out_index = outs[0]
        out_name = slots[out_index]["name"]
        scale = final_scale.get(out_index, activation_scale(out_name))
        for ref in refs:
            if slots[ref]["byte_len"] != 0:
                consumer_output_scale[ref] = scale

    # Per bias slot, the accumulator step of its convolution: `input_scale * weight_scale[oc]`.
    bias_scale = {}
    for op, _act, refs, outs, _p in nodes:
        if op_name(op) not in ("conv2d", "fc", "transpose_conv") or len(refs) < 3:
            continue
        in_index, w_index, b_index = refs[0], refs[1], refs[2]
        # The **fp32 blob stores a bias as f32 in real units**; a blob written by a different
        # producer could carry it already accumulated as int32. Both are accepted, and the branch
        # below re-derives int32 from real units either way. Requiring int32 here is how every bias
        # in this graph silently took the generic int8-constant path instead: the runtime adds a
        # bias in the **accumulator** domain, so an int8 bias is off by the whole step and the
        # class head came out saturated at 127 (G-362).
        #
        # fp32 blob 把偏置存成**真实单位的 f32**；另一个生产者的 blob 可能已经是累加器域的 int32。
        # 两种都接受，下面都按真实单位重算成 int32。这里要求 int32，正是这张图里每个偏置都静默走了
        # 「普通 int8 常量」那条路的原因：运行时在**累加器**域加偏置，int8 偏置差了整整一个步长，
        # 分类头于是饱和在 127（G-362）。
        if slots[b_index]["dtype"] not in (blobfmt.DTYPE_F32, blobfmt.DTYPE_I32):
            continue
        in_scale = (SOFTMAX_OUT_SCALE if in_index in softmax_outputs
                    else activation_scale(slots[in_index]["name"]))
        filter_values = np.frombuffer(
            payload, dtype="<f4",
            count=int(np.prod(slots[w_index]["dims"][: slots[w_index]["rank"]])),
            offset=slots[w_index]["payload"]).reshape(slots[w_index]["dims"][: slots[w_index]["rank"]])
        flat = filter_values.reshape(filter_values.shape[0], -1)
        per_channel = np.max(np.abs(flat), axis=1) / 127.0
        per_channel[np.isclose(per_channel, 0.0, rtol=0.0, atol=1e-12)] = 1.0
        bias_scale[b_index] = (in_scale * per_channel).astype(np.float64)

    # A convolution filter is the **second operand of a conv node**, not "any rank-4 constant": a
    # reshaped constant (`view_2`, a `(1,1,1,4)` block fed to a subtraction) has rank 4 too, and
    # treating it as a filter gave it per-channel scales of its own and a mapping its operator then
    # refused.
    #
    # 卷积滤波器是**卷积节点的第二个操作数**，不是「任何 rank-4 常量」：一个被 reshape 的常量（`view_2`，
    # 喂给减法的 `(1,1,1,4)` 块）也是 rank 4，把它当滤波器会让它自带逐通道 scale，而它的算子随后拒绝那个映射。
    filter_slots = set()
    for op, _act, refs, _outs, _p in nodes:
        if op_name(op) in ("conv2d", "fc", "transpose_conv") and len(refs) >= 2:
            filter_slots.add(refs[1])

    new_slots = []
    for index, slot in enumerate(slots):
        dims = slot["dims"][: slot["rank"]]
        count = int(np.prod(dims)) if dims else 1
        if slot["byte_len"] == 0:
            # A runtime activation.
            if index in softmax_outputs:
                quant = {"kind": "tensor", "scale": SOFTMAX_OUT_SCALE, "zero_point": SOFTMAX_OUT_ZERO_POINT}
            else:
                quant = {"kind": "tensor", "scale": final_scale.get(index, activation_scale(slot["name"])),
                         "zero_point": 0}
            new_slots.append((slot["name"], list(dims), b"", blobfmt.DTYPE_I8, quant))
            continue

        raw = np.frombuffer(payload, dtype="<f4", count=count, offset=slot["payload"])
        if slot["dtype"] == blobfmt.DTYPE_I32 and index not in bias_scale:
            # An int32 constant that is not a bias (an index list, say) has no int8 form here.
            # Saying so beats quantising it as if it were a float.
            #
            # 不是偏置的 int32 常量（比如下标表）在这里没有 int8 形式。说出来好过把它当浮点量化。
            raise SystemExit(f"int32 constant {slot['name']} is not a bias this emitter knows how to "
                             "carry")
        if index in bias_scale:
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
            real = (raw.astype(np.float64) if slot["dtype"] == blobfmt.DTYPE_F32 else
                    np.frombuffer(payload, dtype="<i4", count=count,
                                  offset=slot["payload"]).astype(np.float64))
            rescaled = np.round(real / channel_scale).astype("<i4")
            new_slots.append((slot["name"], list(dims), rescaled.tobytes(), blobfmt.DTYPE_I32, None))
            continue

        # A weight or other fp32 constant. Convolution filters get per-channel scales, because one
        # outlier channel would otherwise widen every other channel's step.
        is_filter = index in filter_slots
        if is_filter:
            block = raw.reshape(dims)
            flat = block.reshape(block.shape[0], -1)
            per_channel = np.max(np.abs(flat), axis=1) / 127.0
            per_channel[np.isclose(per_channel, 0.0, rtol=0.0, atol=1e-12)] = 1.0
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
    #
    # Except the **activation**, which used to be written as `none` unconditionally: the class head
    # (`conv2d_15`) carries `INFR_ACT_SIGMOID`, so the fp32 graph returns probabilities and the
    # int8 graph returned **logits** -- one runnable, plausible, wrong artefact. An activation is
    # only copyable if the int8 dtype has a cell for it (`matrix.yml` is the only place that says
    # so), and `sigmoid` has none, so this refuses instead of quietly emitting `none`.
    #
    # 重建 v3 节点记录（`in`/`out`/`w`/`b`），这就是 int8 读取器解析的写法。
    # 唯一例外是**激活**——原先无条件写成 `none`：分类头（`conv2d_15`）带 `INFR_ACT_SIGMOID`，
    # 于是 fp32 图返回概率、int8 图返回**逻辑值**：一个能跑、看起来合理、但错的产物。
    # 激活只有当 int8 这个 dtype 有对应格子（`matrix.yml` 是唯一事实源）才能照搬；`sigmoid` 没有，
    # 所以这里选择拒绝，而不是安静地写 `none`。
    int8_cells = int8_activations()
    # Collect **every** unrepresentable activation before failing: the first run of this check named
    # only the first node, and the interesting fact is the count -- nine `silu` convs and one
    # `sigmoid` head, i.e. the whole network, not one node.
    #
    # 先收齐**所有**表达不了的激活再失败：这条检查第一次运行时只报了第一个节点，而有意思的正
    # 是数量——九个 `silu` 卷积加一个 `sigmoid` 分类头，是整张网络，不是一个节点。
    missing = []
    for index, (op, act, _refs, outs, _params) in enumerate(nodes):
        if act == 0:
            continue
        act_as_name = activation_name(act)
        if act_as_name not in int8_cells:
            produced = [slots[o]["name"] for o in outs if o != 4294967295]
            missing.append(f"{act_as_name} on node {index} ({op_name(op)} -> {', '.join(produced)})")
    if missing:
        raise SystemExit(
            f"this graph has {len(missing)} activation(s) with no int8 cell in src/kernel/matrix.yml,"
            " so they would be emitted as `none`: " + "; ".join(missing) +
            ". That is not a translation slip -- it is the artefact being a different model than "
            "the fp32 one, runnable and half the size. Adding the cells is the work (G-359).")

    # A **bounded** activation gets its own slot, and that is the one thing this emitter changes about
    # the graph's shape rather than its numbers.
    #
    # The runtime applies an activation **in place**: the node writes `requant(acc)` into its slot and
    # the curve rewrites those bytes under the same step. For `sigmoid` that means the step has to
    # cover the *logits* (2.09 here) while the slot ends up holding a probability -- 60 levels where
    # 255 are available, and the attribution measured that step as the whole remaining gap (G-365:
    # box step 96.9%, score step 80.1%, score step sized for [0, 1] 90.6%).
    #
    # So a node whose activation cannot leave the range of its input is split: the producer writes its
    # own slot with `act: none`, and a new `activation` node writes a new slot sized on the bound the
    # curve can actually produce. Unbounded curves (`silu` and its relatives) are left alone -- their
    # output can exceed their input, so the input's step is already the right one.
    #
    # 有界激活获得**自己的槽**，这是本发射器唯一改动图形状而不是数值的地方。
    #
    # 运行时**就地**施加激活：节点把 `requant(acc)` 写进槽，曲线在同一份步长下重写那些字节。对 `sigmoid`
    # 来说，步长必须覆盖**逻辑值**（这里是 2.09），而槽最后装的是概率——只用到 60 级而不是 255 级，
    # 而归因测量指出这一步就是剩余差距的全部（G-365：只量化框 96.9%、只量化分数 80.1%、分数步长按
    # [0, 1] 定尺寸 90.6%）。
    #
    # 所以「激活不可能离开输入范围」的节点被拆开：生产者写自己的槽、`act: none`，一个新的 `activation`
    # 节点写一个按曲线实际能产出的界定尺寸的新槽。无界曲线（`silu` 及其同类）不动——它们的输出可以超出
    # 输入，输入的步长本来就是对的。
    new_nodes = []
    renames = []          # (node index after which it takes effect, old name, new name)
    for index, (op, act, refs, outs, params) in enumerate(nodes):
        name = op_name(op)
        act_as_name = "none" if act == 0 else activation_name(act)
        if not outs:
            # **No** `output` record in a v3 blob: its node record carries one input, so a
            # declaration naming two answers cannot be written -- and writing one with no slot at all
            # produces a record whose output is `NO_SLOT`, which is not "declares nothing" but
            # "declares a slot that does not exist": `blobfmt.plan_arena` indexes it and fails, which
            # is how this was found. A reader of a v3 blob answers with the last node's output, and
            # that rule is stated in the manifest (`answers_not_addressable`).
            #
            # v3 blob 里**不写** `output` 记录：它的节点记录只放得下一个输入，所以点名两个答案的声明
            # 写不出来——而写一条完全没有槽的记录，产出的不是「什么都没声明」而是「声明了一个不存在
            # 的槽」：`blobfmt.plan_arena` 会去索引它并失败，这正是它被发现的方式。v3 blob 的读取器
            # 答最后一个节点的输出，这条规则写在 manifest 的 `answers_not_addressable` 里。
            continue
        bound = curved.get(outs[0]) if act != 0 else None

        entry = {"op": name, "in": slots[refs[0]]["name"] if refs else None,
                 "out": slots[outs[0]]["name"],
                 "w": slots[refs[1]]["name"] if len(refs) > 1 else None,
                 "b": slots[refs[2]]["name"] if len(refs) > 2 else None,
                 "act": "none" if bound is not None else act_as_name, "p": params}
        new_nodes.append(entry)
        if bound is None:
            continue

        original = slots[outs[0]]["name"]
        curved_name = original + "__act"   # not `curved`: that name holds the decisions table
        new_slots.append((curved_name, list(slots[outs[0]]["dims"][: slots[outs[0]]["rank"]]), b"",
                          blobfmt.DTYPE_I8,
                          {"kind": "tensor", "scale": bound, "zero_point": 0}))
        new_nodes.append({"op": "activation", "in": original, "out": curved_name, "w": None, "b": None,
                          "act": act_as_name, "p": (0, 0, 0, 0)})
        renames.append((len(new_nodes) - 1, original, curved_name))

    # Everything downstream of a split reads the curved slot instead. Done as a rewrite pass so a
    # consumer that appears later cannot keep pointing at the pre-activation slot by accident.
    #
    # 拆分点之后的所有使用者改读曲线后的槽。作为一趟重写来做：后面出现的消费者就不可能还意外指着
    # 激活前的槽。
    for after, old_name, new_name in renames:
        for position in range(after + 1, len(new_nodes)):
            node = new_nodes[position]
            for key in ("in", "w", "b"):
                if node.get(key) == old_name:
                    node[key] = new_name

    # v3's node record has room for **one** input, so an `output` declaration naming two answers
    # cannot be written -- and this graph's answers are `permute` (boxes) and `conv2d_15` (the
    # class map). A reader therefore falls back to "the last node's outputs", which is `permute`:
    # the boxes are addressable and the class map is not. That is a property of the format, not of
    # the model, so it goes in the manifest where the next reader will look.
    #
    # v3 的节点记录只放得下**一个**输入，所以点名两个答案的 `output` 声明根本写不出来——而这张图
    # 的答案是 `permute`（框）与 `conv2d_15`（分类图）。读取器因此回落到「最后一个节点的输出」
    # 即 `permute`：框可寻址，分类图不可。这是格式属性而不是模型的，所以写进 manifest。
    declared = [slots[ref]["name"] for node in nodes if not node[3] for ref in node[2]]
    reachable = [slots[node[3][0]]["name"] for node in reversed(nodes) if node[3]][:1]
    dropped = [name for name in declared if name not in reachable]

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
        "answers_not_addressable": dropped,
        "answers_note": ("v3's node record carries one input, so an `output` declaration naming "
                          "two slots cannot be written; a reader falls back to the last node's "
                          "outputs, which is the first name here. See G-359."),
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
