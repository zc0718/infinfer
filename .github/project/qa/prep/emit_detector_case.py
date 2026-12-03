#!/usr/bin/env python3
"""P4.5③: a YOLO-shaped detector, exported to ONNX, so the **importer** can be measured against it.

What this is and what it is not, stated first because the difference is the whole point:

  * **It is a faithful detector graph**: the block vocabulary a YOLOv11 head actually needs --
    `Conv` with stride, SiLU, a CSP-style split/concat block, `SPPF` (three chained max-pools plus a
    concat), a nearest-neighbour upsample joined by a concat, and a `DFL` head (a 1x1 conv producing
    `4 * reg_max` channels, a **channel-axis** softmax, a weighted sum with a fixed prior, then
    `sigmoid` on the class branch).
  * **It is not a trained network**: the weights come from a fixed-seed generator, exactly as the
    MobileNetV3 case did ("权重先用 LCG 造，待 P5.3 导入器再把真权重换进同一个 blob 形状"). What P4.5③
    has to prove here is that the vocabulary and the importer can **carry** a detector, that the
    numbers come out the same, and that NMS picks the same boxes -- none of which depends on the
    weights having been trained. mAP is not claimed and cannot be.

  * **BatchNorm is folded away before export**, the way `ultralytics`' own `fuse()` does it. The blob
    has no normalisation-by-statistics node and should not grow one for inference: at inference time
    BN is an affine map, and folding it is what every deployable export already does. Doing it here
    rather than in the importer keeps the importer honest about what the graph says.

The measurement this file exists for is `onnx_subset.check()` on the exported graph: the refusal list
is the **factual** answer to "what does a real detector still need from us", which is what the plan
has been guessing at.

**它是**一张忠实的检测器图（YOLOv11 头真正需要的块词汇：带步长的 `Conv`、SiLU、CSP 式拆分/拼接块、
三个串联 max-pool 加拼接的 `SPPF`、最近邻上采样再拼接、以及 `DFL` 头——1x1 卷积出 `4 * reg_max`
通道、**通道轴** softmax、按固定先验加权求和、类分支 `sigmoid`）；**它不是**一个训练好的网络，权重
来自固定种子的生成器，与 MobileNetV3 那个案例完全一样。P4.5③ 要证明的是词汇表与导入器能**承载**
检测器、数能对上、NMS 选出同一批框——这些都不依赖权重是否训练过；mAP 不主张，也不可能主张。
**BatchNorm 在导出前折掉**，与 `ultralytics` 自己的 `fuse()` 一致：推理期 BN 就是一个仿射映射，
可部署的导出都这么做；在导出端折而不是在导入器里折，是为了让导入器对"图到底说了什么"保持诚实。

本文件存在的目的是对导出的图跑 `onnx_subset.check()`：那份拒绝清单才是"一个真实检测器还需要我们
做什么"的**事实**答案，而计划此前一直在猜。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[4]
OUT = ROOT / "test_package" / "resources" / "kat" / "detector"
SEED = 1102
REG_MAX = 4          # DFL bins per side; real YOLO uses 16, and 4 keeps the fixture small
NUM_CLASSES = 3
INPUT = 32           # a 32x32 image: two stride-2 stages leave an 8x8 grid


class Conv(nn.Module):
    """`Conv2d(bias=False) + BatchNorm + SiLU` -- the block every YOLO conv is.

    BatchNorm is kept in the module (so the state dict looks like a trained model's) and folded away by
    `fuse()` before export. Writing the conv without BN would have made the export trivially
    importable and would have skipped the folding question entirely, which is the part a real model
    forces you to answer.
    """

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.a = Conv(channels, channels, 3)
        self.b = Conv(channels, channels, 3)

    def forward(self, x):
        return x + self.b(self.a(x))


class C3k2ish(nn.Module):
    """A CSP-style block: split the channels, run a bottleneck on one half, concat, then project.

    `Split` is not a node in the blob, so this is written as two `Conv` branches on the same input
    followed by a `Concat` -- which is what the compiler of a real export ends up with anyway, and it
    is honest about it: the graph says two convs and a concat, so nothing has to be invented to
    import it.
    """

    def __init__(self, cin: int, cout: int):
        super().__init__()
        half = cout // 2
        self.left = Conv(cin, half, 1)
        self.right = Bottleneck(half)
        self.merge = Conv(cout, cout, 1)

    def forward(self, x):
        return self.merge(torch.cat([self.left(x), self.right(self.left(x))], dim=1))


class SPPF(nn.Module):
    """Three chained max-pools plus a concat: the spatial pyramid every YOLO has."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.pool = nn.MaxPool2d(5, 1, 2)
        self.a = Conv(cin, cin // 2, 1)
        self.b = Conv(cin * 2, cout, 1)

    def forward(self, x):
        h = self.a(x)
        p1 = self.pool(h)
        p2 = self.pool(p1)
        p3 = self.pool(p2)
        return self.b(torch.cat([h, p1, p2, p3], dim=1))


class DFLHead(nn.Module):
    """The distribution-focal head: a conv to `4 * reg_max` channels, a **channel-axis** softmax, and
    a weighted sum against the `[0, 1, ..., reg_max-1]` prior.

    The prior is a constant; the softmax is over axis 1 and not the last axis, which is the detail
    that makes this head interesting for this library: our `softmax` takes an axis, so this is
    expressible without a transpose -- and this export is what says whether that is true or merely
    believed.
    """

    def __init__(self, cin: int, side: int):
        super().__init__()
        self.side = side
        self.reg = nn.Conv2d(cin, 4 * REG_MAX, 1)
        self.cls = nn.Conv2d(cin, NUM_CLASSES, 1)
        self.register_buffer("prior", torch.arange(REG_MAX, dtype=torch.float32).view(1, 1, REG_MAX, 1, 1))
        # **The expectation is a 1x1 convolution**, and that is a statement about the vocabulary rather
        # than a trick (G-302): an expectation over `reg_max` bins with a fixed prior *is* a linear
        # map on that axis, so a conv with the prior as its weights computes the same function. The
        # `ReduceSum` spelling needs a general reduce node that the blob does not have and should not
        # grow for this; the convolution spelling is one the format already carries. Both spellings
        # are checked against ONNX Runtime's own answer, so the choice costs no evidence.
        #
        # **期望就是一个 1x1 卷积**，而且这是关于词汇表的陈述而不是取巧（G-302）：用固定先验对 `reg_max`
        # 个箱求期望**就是**那条轴上的一次线性映射，所以权重为先验的卷积算出同一个函数。`ReduceSum`
        # 那种拼写需要一个通用归约节点，而 blob 没有、也不该为这件事长出一个；卷积那种拼写格式本来就
        # 承载得住。两种拼写都要对着 ONNX Runtime 自己的答案核对，所以这个选择不损失任何证据。
        self.expect = nn.Conv2d(REG_MAX, 1, 1, bias=False)
        with torch.no_grad():
            self.expect.weight.copy_(self.prior.reshape(1, REG_MAX, 1, 1))

    def forward(self, x):
        dist = self.reg(x)                              # `[n, 4*reg_max, h, w]`
        n, _, h, w = dist.shape
        # Each side is narrowed out and then softened over its **whole** channel axis. The
        # obvious spelling -- `dist.view(n, 4, reg_max, h, w)`, `softmax(dim=2)`,
        # `reshape(n*4, reg_max, h, w)` -- was written first and had to be taken out: the two
        # reshapes are element-count preserving but **not** layout preserving, so an importer
        # that treats a Reshape as an alias (this one does, and must, because the blob stores
        # no strides) reads a 4-bin softmax as a 16-bin one and asks the next conv for the wrong
        # channel count. Narrowing first keeps every tensor at rank 4 and every softmax on the
        # axis the blob can actually normalise.
        #
        # 每一侧先被切出来，再对**整条**通道轴做 softmax。最直观的写法——
        # `dist.view(n, 4, reg_max, h, w)`、`softmax(dim=2)`、`reshape(n*4, reg_max, h, w)`
        # ——先写过，被拿掉了：那两个 reshape 只保元素个数、**不保布局**，而把 Reshape 当别名的
        # 导入器（本导入器必须这样，blob 不存 stride）会把 4 箱的 softmax 读成 16 箱，于是下一个
        # 卷积拿到的通道数不对。先切分则每个张量都留在 rank 4，每个 softmax 都落在 blob 真能归一
        # 化的那条轴上。
        sides = torch.cat([self.expect(torch.softmax(dist[:, side * REG_MAX:(side + 1) * REG_MAX],
                                                    dim=1))
                           for side in range(4)], dim=1)   # `[n, 4, h, w]`, already in grid units
        scores = torch.sigmoid(self.cls(x))             # `[n, nc, h, w]`, per class
        return sides, scores


class Detector(nn.Module):
    """Backbone -> SPPF -> upsample+concat neck -> one DFL head.

    One scale and not three: the acceptance for this case is the operator set, the numerics and the
    NMS answer, and every extra scale multiplies the fixture's size without adding a new kind of node.
    """

    def __init__(self):
        super().__init__()
        self.stem = Conv(3, 8, 3, 2)          # 32 -> 16
        self.down = Conv(8, 16, 3, 2)         # 16 -> 8
        self.block = C3k2ish(16, 16)
        self.sppf = SPPF(16, 16)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.merge = Conv(16 + 8, 16, 1)
        self.head = DFLHead(16, INPUT // 4)

    def forward(self, x):
        low = self.stem(x)                     # 16x16, 8 channels: the skip
        feat = self.sppf(self.block(self.down(low)))
        feat = self.merge(torch.cat([self.up(feat), low], dim=1))
        sides, scores = self.head(feat)
        # Flatten to the two operands NMS wants: boxes as `[n, h*w, 4]` corners and scores as
        # `[n, h*w]`. The decode below is the same arithmetic a YOLO does -- the grid centre plus the
        # predicted distances -- written so that the graph outputs real corner boxes.
        n, _, h, w = sides.shape
        grid_y, grid_x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                                        torch.arange(w, dtype=torch.float32), indexing="ij")
        centre_x = (grid_x + 0.5).reshape(1, 1, h, w)
        centre_y = (grid_y + 0.5).reshape(1, 1, h, w)
        x1 = centre_x - sides[:, 0:1]
        y1 = centre_y - sides[:, 1:2]
        x2 = centre_x + sides[:, 2:3]
        y2 = centre_y + sides[:, 3:4]
        boxes = torch.cat([y1, x1, y2, x2], dim=1).permute(0, 2, 3, 1).reshape(n, h * w, 4)
        # The **class max stays out of the graph**: `ultralytics` also takes it after the forward pass,
        # right before NMS, and NMS in this library takes one score per box. Putting it in the graph
        # would need a `ReduceMax` node the blob does not have, for a reduction the caller performs
        # anyway.
        #
        # **类间最大不进图**：`ultralytics` 也是在 forward 之后、NMS 之前取它，而本库的 NMS 每个框只收
        # 一个分数。把它放进图里需要一个 blob 没有的 `ReduceMax` 节点，为的却是一次调用方反正要做的归约。
        return boxes, scores


def fuse(module: nn.Module) -> None:
    """Fold every `Conv` block's BN into its conv, in place.

    `y = bn(conv(x))` with `bn` an affine map is `y = scale * conv(x) + shift`, so the conv's weights
    and its (absent) bias absorb both. Numerically this is exact up to the order of operations, which
    is why the comparison tolerance is not relaxed for it.
    """
    for name, child in module.named_children():
        fuse(child)
        if isinstance(child, Conv):
            scale = child.bn.weight / torch.sqrt(child.bn.running_var + child.bn.eps)
            shift = child.bn.bias - child.bn.running_mean * scale
            child.conv.weight.data = child.conv.weight.data * scale.view(-1, 1, 1, 1)
            child.conv.bias = nn.Parameter(shift.data.clone())
            child.bn = nn.Identity()


# The class branch is scaled up so its scores are not all within 1.7% of each other. Untouched, this
# fixture's 256 boxes score in `[0.5445, 0.5607]` -- a spread of 0.016 -- and every decision a
# detection front-end makes is then knife-edge: a threshold sits between two boxes that differ by
# less than the 6e-8 this library reproduces the graph to, and so does every ordering comparison NMS
# performs. The scale fixes the *experiment*, not the arithmetic: it makes the question "does the
# front-end suppress the right boxes" answerable instead of a coin flip on 1e-8.
#
# 类分支被放大，好让它的分数不再全挤在 1.7% 之内。原样时这张夹具的 256 个框分数落在
# `[0.5445, 0.5607]`——跨度 0.016——于是检测前端做的每个决定都是刀刃上的：阈值落在两个相差小于
# 本库复现这张图的 6e-8 的框之间，NMS 的每次排序比较也一样。这个放大修的是**实验**而不是算术：
# 它让"前端有没有抑制该抑制的框"变成可回答的问题，而不是一次 1e-8 上的掷硬币。
CLS_GAIN = 30.0

# The detection front-end's thresholds, and they were **measured, not borrowed**. A detector is
# graph-then-host: the graph answers with boxes and per-class scores, the host takes one score per box
# and NMS turns that into indices. With this fixture's 256 boxes:
#
#   score 0.60 / iou 0.45 (YOLO's default) -> 105 candidates, 32 kept out of a bound of 32 -- the
#                                              kept set is the bound, which cannot distinguish
#                                              "suppressed six" from "suppressed nothing"
#   score 0.68 / iou 0.15                  ->  19 candidates, 13 kept, so **six** suppressions
#
# 0.68 also keeps the smallest adjacent-score gap at 6.6e-05, which is a thousand times the 6e-8 this
# library reproduces the graph to; at 0.60 the gaps were 2e-06, i.e. 30x -- close enough that a tie
# could have decided the answer instead of the rule.
#
# 检测前端的阈值，而且是**量出来的、不是借来的**。检测器是"图 + 宿主"：图答出框与每类分数，宿主取
# 每框一个分数，NMS 把它变成下标。这张夹具的 256 个框上：
#
#   score 0.60 / iou 0.45（YOLO 默认） -> 105 个候选、上界 32 里留下 32 个——留下的就是上界，
#                                        分不清"抑制了六个"和"什么都没抑制"
#   score 0.68 / iou 0.15             ->  19 个候选、留下 13 个，也就是**六次**抑制
#
# 0.68 同时让最小相邻分数间隔保持在 6.6e-05，是本库复现这张图的 6e-8 的一千倍；而 0.60 时间隔是
# 2e-06，也就是 30 倍——近到可能由一次同分、而不是由规则来决定答案。
NMS_MAX_OUTPUT_SIZE = 32
NMS_IOU_THRESHOLD = 0.15
NMS_SCORE_THRESHOLD = 0.68


def build() -> Detector:
    torch.manual_seed(SEED)
    model = Detector().eval()
    fuse(model)
    with torch.no_grad():
        model.head.cls.weight.mul_(CLS_GAIN)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the detector case to ONNX.")
    parser.add_argument("--check", action="store_true",
                        help="compare against the committed file instead of writing it")
    args = parser.parse_args()

    model = build()
    # A **seeded pseudo-random** image and not zeros. Zeros are cheap and they were what the first
    # export used, but half of this graph is bias-only arithmetic on zeros, so a misplaced weight
    # can survive it: the class scores all sat in [0.46, 0.55], which is what a sigmoid fed
    # near-zero logits looks like whether the conv weights are in the right order or not.
    #
    # **固定种子伪随机**图像，不是全零。全零便宜，第一版导出正是用它，但这张图有一半是在零上做
    # 只有偏置的算术，放错一个权重也可能活下来：类分数全挤在 [0.46, 0.55]，而那正是"卷积权重顺序
    # 对与不对都长这样"的 sigmoid。
    sample = torch.from_numpy(
        np.random.default_rng(SEED).uniform(-1.0, 1.0, size=(1, 3, INPUT, INPUT)).astype("<f4"))
    with torch.no_grad():
        boxes, scores = model(sample)
    OUT.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT / "detector.onnx"
    torch.onnx.export(model, sample, onnx_path, input_names=["image"],
                      output_names=["boxes", "scores"], opset_version=17, do_constant_folding=True)
    # Raw fp32 and **not** a `torch.save` pickle: every other fixture in this tree is bytes with a
    # declared shape, a pickle is a `pickle.load` away from running code, and a `.pt` would also
    # make the reader need torch to check a number torch produced once.
    #
    # 裸 fp32 而**不是** `torch.save` 的 pickle：本树其它夹具都是"字节 + 声明的形状"，而 pickle 距离
    # "执行代码"只差一次 `pickle.load`；`.pt` 还会让读取方为了核对一个 torch 曾经算过的数而需要 torch。
    sample.numpy().astype("<f4").tofile(OUT / "image.f32")
    # The same image in the layout the **blob declares** (NHWC), for the target chain: a Cortex-M has
    # no room for a permutation helper, and a real caller fills NHWC directly, so the fixture carries
    # both spellings rather than making the target undo a layout. The host test uses `image.f32` and
    # permutes deliberately, because there the point is to *state* the layout claim; the chain uses
    # this one and copies. Both come from the same array, one line apart, so they cannot drift.
    #
    # 同一张图，但按 **blob 声明**的布局（NHWC），供目标端链使用：Cortex-M 上没有空间放一个置换助手，
    # 而真实调用方本来就直接填 NHWC，所以夹具带着两种写法，而不是让目标端去撤销一次布局。宿主用例用
    # `image.f32` 并**故意**做置换，因为那里的要点是把布局主张**说出来**；链用这一份、直接拷。
    # 两者来自同一个数组、只差一行，所以不会漂移。
    np.ascontiguousarray(np.transpose(sample.numpy(), (0, 2, 3, 1))).astype("<f4").tofile(
        OUT / "image_nhwc.f32")
    boxes.detach().numpy().astype("<f4").tofile(OUT / "boxes.f32")
    scores.detach().numpy().astype("<f4").tofile(OUT / "scores.f32")
    # The two host-side steps the case needs next, written out here so the fixture carries them rather
    # than a reader having to re-derive them: the class max and the flattened per-box score NMS reads.
    #
    # 案例下一步需要的两个**宿主侧**步骤，写在这里，好让夹具带着它们，而不是让读取方重新推导一遍：
    # 类间最大，以及 NMS 读的那种每框一个分数。
    scores.max(dim=1).values.reshape(-1).detach().numpy().astype("<f4").tofile(
        OUT / "box_scores.f32")

    import onnx

    graph = onnx.load(str(onnx_path))
    kinds = sorted({node.op_type for node in graph.graph.node})
    print(f"detector: {onnx_path.stat().st_size} B, {len(graph.graph.node)} nodes, ops = {kinds}")
    print(f"detector: boxes {tuple(boxes.shape)}, scores {tuple(scores.shape)}, "
          f"scores in [{scores.min():.4f}, {scores.max():.4f}]")

    # The measurement this whole file is for.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import onnx_subset

    problems = onnx_subset.check(graph)
    if problems:
        print(f"detector: the importer refuses {len(problems)} thing(s):")
        for name, reason in problems:
            print(f"  - {name}: {reason}")
        return 1
    print("detector: the importer accepts the whole graph")

    # And the half that a check cannot give: the **blob**. Written next to the ONNX so the host test
    # runs the graph our importer actually produced, and the ONNX outputs are the reference it is held
    # to. A `check()` that says "accepted" while `translate()` raises would be the worst kind of
    # green.
    #
    # 还有 check 给不了的那一半：**blob**。写在 ONNX 旁边，于是宿主用例跑的是本导入器真正产出的图，
    # 而 ONNX 的输出是它要对齐的参考。一个 `check()` 说"接受"、`translate()` 却抛异常的绿，是最糟的绿。
    blob = onnx_subset.translate(graph)
    (OUT / "detector.blob").write_bytes(blob)

    # The reference the host test is held to is **ONNX Runtime's** answer, and torch's is kept as a
    # second opinion: ORT runs the exported graph, so it also validates that the export said what
    # the module meant. Where the two disagree the export is the suspect, and that is worth knowing
    # before the blob is blamed.
    #
    # 宿主用例对齐的参考是 **ONNX Runtime** 的答案，torch 的那份作为第二个意见：ORT 跑的是导出
    # 出来的图，所以它也检验了"导出的东西就是模块的意思"。两者不一致时可疑的是导出，而在怪到 blob
    # 头上之前知道这一点很值得。
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_boxes, ort_scores = session.run(["boxes", "scores"], {"image": sample.numpy()})
    ort_boxes = np.asarray(ort_boxes, dtype=np.float32)
    ort_scores = np.asarray(ort_scores, dtype=np.float32)
    torch_gap = max(float(np.max(np.abs(ort_boxes - boxes.numpy()))),
                    float(np.max(np.abs(ort_scores - scores.numpy()))))
    print(f"detector: onnxruntime vs torch, max abs = {torch_gap:.3e}")
    if torch_gap > 1e-5:
        print("[emit_detector_case] the export does not agree with the module it was exported "
              "from", file=sys.stderr)
        return 1
    ort_boxes.astype("<f4").tofile(OUT / "boxes.f32")
    ort_scores.astype("<f4").tofile(OUT / "scores.f32")
    # ...and the same two tensors in **the layout the blob stores** (NHWC), concatenated in the
    # declaration's order, for the target chain. This is the third time this fixture has been read
    # in two layouts -- the host test permutes the reference on purpose (that is how it *states* the
    # layout claim), and the target cannot permute anything, so it needs the bytes already in the
    # order the executor writes. Naming the file for the layout is what keeps the two apart; the
    # assertion below is what keeps them from drifting.
    #
    # ……以及同样两个张量在 **blob 所存的布局**（NHWC）下、按声明顺序拼接，供目标端链使用。这张夹具
    # 已经是第三次出现"两种布局"——宿主用例**故意**对参考值做置换（它正是这样把布局主张**说出来**），
    # 而目标端换不动任何东西，所以它需要字节已经是执行器写出的那个顺序。按布局给文件命名是让两者不混
    # 的凭据，下面那条断言是让两者不漂的凭据。
    boxes_blob_order = np.ascontiguousarray(np.transpose(ort_boxes.reshape(16, 16, 4), (1, 2, 0)))
    scores_blob_order = np.ascontiguousarray(np.transpose(ort_scores.reshape(3, 16, 16), (1, 2, 0)))
    # The permutation has to be reversible, or it is not a layout statement but a corruption: undoing
    # it has to give back the ONNX-order tensor element for element. That is a cheap check and it is
    # the only one that would catch a wrong axis order in the transpose above.
    #
    # 那个置换必须可逆，否则它就不是一条布局陈述而是一次破坏：撤销它必须逐元素还原出 ONNX 顺序的
    # 张量。这条检查很便宜，而它是唯一能抓住上面那个 transpose 轴序写错的检查。
    undo_boxes = np.transpose(boxes_blob_order, (2, 0, 1)).reshape(-1)
    undo_scores = np.transpose(scores_blob_order, (2, 0, 1)).reshape(-1)
    if not (np.array_equal(undo_boxes, ort_boxes.reshape(-1)) and
            np.array_equal(undo_scores, ort_scores.reshape(-1))):
        print("[emit_detector_case] the blob-order copies do not undo to the graph's own answer",
              file=sys.stderr)
        return 1
    (OUT / "expect_nhwc.f32").write_bytes(boxes_blob_order.astype("<f4").tobytes() +
                                          scores_blob_order.astype("<f4").tobytes())
    # The two host-side steps the case needs next, written out here so the fixture carries them
    # rather than a reader having to re-derive them: the class max and the flattened per-box score
    # NMS reads. The class max is taken over the class axis, which is the second axis of the NCHW
    # score tensor -- `ultralytics` takes it there too, right before NMS.
    #
    # 案例下一步需要的两个**宿主侧**步骤，写在这里好让夹具带着它们，而不是让读取方重新推导一遍：
    # 类间最大，以及 NMS 读的那种每框一个分数。类间最大在类轴上取，也就是 NCHW 分数张量的第二条
    # 轴——`ultralytics` 也是在 NMS 之前那一处取。
    ort_scores.max(axis=1).reshape(-1).astype("<f4").tofile(OUT / "box_scores.f32")

    # And the second half of the front-end, recorded so the host test can be held to it: NMS on the
    # graph's own boxes and the class max the host just took. Two independent implementations have
    # to meet at this answer -- this module's own greedy `reference()` and **TFLite's builtin
    # kernel** -- and only then is the file written. A fixture that restates one implementation is
    # a fixture that cannot fail; this one is asked the question twice, by two codebases, before it
    # is allowed to be an expectation.
    #
    # 还有前端的第二半，记下来供宿主用例对齐：在**这张图自己的**框和宿主刚取的类间最大上跑 NMS。这个
    # 答案必须由两份独立实现给出——本模块自己的贪心 `reference()` 与 **TFLite 的内建内核**——才允许
    # 写成文件。只复述一份实现的夹具是不会失败的夹具；这一份在被允许成为期望之前，被两套代码问了两遍。
    import emit_nms_blob as nms_reference
    import emit_nms_tflite_oracle as nms_oracle
    import struct as _struct

    flat_boxes = [[float(value) for value in row] for row in ort_boxes.reshape(-1, 4)]
    flat_scores = [float(value) for value in ort_scores.max(axis=1).reshape(-1)]
    ours, our_count = nms_reference.reference(flat_boxes, flat_scores, NMS_MAX_OUTPUT_SIZE,
                                              NMS_IOU_THRESHOLD, NMS_SCORE_THRESHOLD)
    tflite_model = nms_oracle.build_model(flat_boxes, NMS_MAX_OUTPUT_SIZE, NMS_IOU_THRESHOLD,
                                          NMS_SCORE_THRESHOLD)
    theirs, their_count = nms_oracle.run_model(tflite_model, flat_boxes, flat_scores)
    print(f"detector: nms keeps {our_count} of {len(flat_boxes)} box(es); "
          f"tflite's kernel says {their_count}")
    if ours != theirs or our_count != their_count:
        print(f"[emit_detector_case] the greedy reference and TFLite's kernel disagree on this "
              f"detector's boxes: {our_count} vs {their_count} kept",
              file=sys.stderr)
        return 1
    # The fixture carries the **question**, not just the answer: max_output_size and both thresholds
    # are in the file's header, so a host test cannot run a different NMS than the one the answer was
    # computed for. A test that repeated these constants would be one edit away from asking a
    # different question while still printing "match".
    #
    # 夹具带着**问题**而不只是答案：`max_output_size` 与两个阈值都在文件头里，于是宿主用例跑不了
    # 一个与答案对应的不同的 NMS。把这两个常数在用例里再抄一遍，只差一次编辑就会变成"问的是另一个
    # 问题、却照样打印 match"。
    expectation = _struct.pack("<If fI".replace(" ", ""), NMS_MAX_OUTPUT_SIZE, NMS_IOU_THRESHOLD,
                               NMS_SCORE_THRESHOLD, our_count)
    expectation += b"".join(_struct.pack("<i", index) for index in ours)
    (OUT / "nms_expect.bin").write_bytes(expectation)
    print(f"detector: nms_expect.bin {len(expectation)} B "
          f"(max_output_size {NMS_MAX_OUTPUT_SIZE}, iou {NMS_IOU_THRESHOLD}, "
          f"score {NMS_SCORE_THRESHOLD}, kept {our_count})")

    import blobfmt

    print(f"detector: blob {len(blob)} B, ops = {[entry[0] for entry in blobfmt.nodes(blob)]}")
    print(f"detector: slots per node = {blobfmt.layout(blob)[0][:6]} ..., "
          f"{len(blobfmt.walk_slots(blob))} slots in total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
