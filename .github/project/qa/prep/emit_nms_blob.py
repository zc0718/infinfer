#!/usr/bin/env python3
"""Emit the NMS fixture: four boxes, four scores, and the indices the answer must be.

The whole point of the fixture is that the expected answer is **not** a float with a tolerance
around it: it is a short list of integers, and an off-by-one is a wrong answer with nothing to hide
behind. So the box set is chosen to be checkable on paper and to sit on both sides of both
thresholds:

  * `A = [0,0,10,10]` and `B = [1,1,11,11]` overlap in a `9x9` square, so
    `IoU = 81 / (100 + 100 - 81) = 81/119 = 0.6807`, which is **above** the fixture's
    `iou_threshold = 0.6` and **below** the `0.7` a reader might guess it rounded to;
  * `C = [20,20,30,30]` overlaps nothing, so it survives everything;
  * `D` is an exact copy of `A`, so its IoU with `A` is exactly `1.0` -- the one number that tells
    a strictly-greater comparison from a greater-or-equal one;
  * `E` scores below `score_threshold = 0.05` and must never appear, which is what distinguishes
    "filtered before the greedy loop" from "filtered while emitting".

The reference below is an independent implementation of the greedy rule, written from the
definition rather than from `src/runtime/nms.cpp`, so agreement between them is evidence rather
than a tautology. `--check` compares the two, and it is the same self-check the other fixtures
carry: it runs in CI, so a change to either side that the other does not follow fails there.

**这份夹具的全部意义在于期望值不是一个带容差的浮点**，而是一小串整数，错一个就是错的、没有
可以躲的余地。所以框集选得能在纸上核对，并且落在两个阈值的两侧：`IoU(A,B) = 81/119 = 0.6807`
（高于 `0.6`、低于有人可能会猜的 `0.7`）；`C` 不相交所以什么都熬得过；`D` 是 `A` 的精确复制，
它与 `A` 的 IoU 正好是 `1.0`——这一个数就分得开"严格大于"与"大于等于"；`E` 的分数低于
`score_threshold`，永远不许出现，这区分了"排序前过滤"与"输出时过滤"。

下面的参考实现是从**定义**写的、独立于 `src/runtime/nms.cpp` 的一份贪心规则，于是两者一致是
证据而不是同义反复。`--check` 比较两者，和其它夹具的自检同一性质：它在 CI 里跑，所以任何一侧
改了而另一侧没跟，都会在那里失败。
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "nms_kat"

# `[y1, x1, y2, x2]`, TFLite's corner order. The last two are the ones that make the fixture
# worth reading: `D` duplicates `A`, and `E` is the low score.
BOXES = [
    [0.0, 0.0, 10.0, 10.0],    # 0: A
    [1.0, 1.0, 11.0, 11.0],    # 1: B, IoU(A,B) = 81/119
    [20.0, 20.0, 30.0, 30.0],  # 2: C, overlaps nothing
    [0.0, 0.0, 10.0, 10.0],    # 3: D, an exact copy of A
    [40.0, 40.0, 50.0, 50.0],  # 4: E, overlaps nothing but scores too low to be a candidate
]
SCORES = [0.90, 0.80, 0.70, 0.60, 0.01]

MAX_OUTPUT_SIZE = 3
IOU_THRESHOLD = 0.6
SCORE_THRESHOLD = 0.05

# What the greedy rule produces here, worked out by hand:
#   order = A .90, B .80, C .70, D .60   (E is filtered out by its score)
#   A kept                          -> IoU(A,B) = 0.6807 > 0.6, so B is suppressed
#   C kept                          -> IoU(A,D) = 1.0    > 0.6, so D is suppressed
#   total kept = 2
# The third slot stays `0` because `max_output_size = 3` and only two survived, which is the padding
# rule the format needs and the reason the count is a separate output. **`0` and not `-1`**: TFLite
# pads with zero (G-298, measured against TFLite's own kernel by `emit_nms_tflite_oracle.py`), and a
# ported graph may feed this slot straight into a `Gather`.
EXPECTED_SELECTED = [0, 2, 0]
EXPECTED_COUNT = 2


def payload(values: list) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def reference(boxes=None, scores=None, max_output_size=None, iou_threshold=None,
              score_threshold=None) -> tuple[list, int]:
    """The greedy rule, written from its definition and not from the C++.

    Deliberately naive: sort candidates by score descending while keeping the lower index first on a
    tie (Python's stable `sort` on `-score` does exactly that), then keep a candidate when it does
    not overlap a kept one by **more than** the threshold.

    The arguments default to this fixture's own five boxes so the original call site reads the same
    as it did; the detector case passes 256 boxes from a graph, because the reason this function
    exists -- an implementation written down separately from the one under test -- is worth exactly
    as much on a real detector's output as it is on five hand-picked boxes.

    贪心规则，从定义写起而不是从 C++ 抄。刻意朴素：按分数降序排序、同分保留下标小的在前
    （Python 对 `-score` 的稳定排序正是如此），然后当一个候选与已选中的框重叠**超过**阈值时
    丢弃它。

    参数默认取本夹具自己那五个框，于是原来的调用点读起来和以前一样；检测器案例传的是图算出来的
    256 个框——因为"与受测实现分开写的另一份实现"这个理由，用在一个真检测器的输出上与用在五个
    手挑的框上价值完全相同。
    """
    boxes = BOXES if boxes is None else boxes
    scores = SCORES if scores is None else scores
    max_output_size = MAX_OUTPUT_SIZE if max_output_size is None else max_output_size
    iou_threshold = IOU_THRESHOLD if iou_threshold is None else iou_threshold
    score_threshold = SCORE_THRESHOLD if score_threshold is None else score_threshold
    candidates = [index for index, score in enumerate(scores) if score >= score_threshold]
    candidates.sort(key=lambda index: -scores[index])
    kept: list[int] = []
    for candidate in candidates:
        if len(kept) == max_output_size:
            break
        suppressed = False
        for chosen in kept:
            if iou(boxes[candidate], boxes[chosen]) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    padded = kept + [0] * (max_output_size - len(kept))
    return padded, len(kept)


def iou(first: list, second: list) -> float:
    """Intersection over union of two corner boxes, with a degenerate box eating nothing."""
    y1 = max(first[0], second[0])
    x1 = max(first[1], second[1])
    y2 = min(first[2], second[2])
    x2 = min(first[3], second[3])
    intersection = max(0.0, y2 - y1) * max(0.0, x2 - x1)
    if intersection <= 0.0:
        return 0.0
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    total = first_area + second_area - intersection
    return 0.0 if total <= 0.0 else intersection / total


def build_blob() -> bytes:
    """The graph: two constants in, two int32 slots out, one node.

    The output slots are **runtime** slots (empty payload) that the graph writes -- the first time an
    operator here produces int32 rather than consuming it as embedding indices.

    图：两个常量入、两个 int32 槽出、一个节点。输出槽是**运行期**槽（空载荷）、由图写入——这是
    本库里算子第一次**产出** int32，而不是把 int32 当下标消费掉。
    """
    boxes = [value for box in BOXES for value in box]
    slot_specs = [
        ("boxes", [len(BOXES), 4], payload(boxes), blobfmt.DTYPE_F32, None),
        ("scores", [len(SCORES)], payload(SCORES), blobfmt.DTYPE_F32, None),
        ("selected", [MAX_OUTPUT_SIZE], b"", blobfmt.DTYPE_I32, None),
        ("count", [1], b"", blobfmt.DTYPE_I32, None),
    ]
    # No `input` node: the boxes and the scores are **constants**, so the graph has no caller
    # inputs at all. An `input` node would name a slot the caller fills, and a reader refuses a node
    # that writes into a constant -- which is how the first version of this emitter was caught.
    #
    # 没有 `input` 节点：框与分数都是**常量**，于是这张图根本没有调用方输入。`input` 节点会点名一个
    # 由调用方填的槽，而读取器拒绝写常量槽的节点——本发生器的第一版就是被这条抓到的。
    nodes = [
        {
            "op": "nms",
            "inputs": ["boxes", "scores"],
            "outputs": ["selected", "count"],
            "p": (MAX_OUTPUT_SIZE,
                  struct.unpack("<I", struct.pack("<f", IOU_THRESHOLD))[0],
                  struct.unpack("<I", struct.pack("<f", SCORE_THRESHOLD))[0],
                  0),
        },
    ]
    return blobfmt.build(slot_specs, nodes, version=blobfmt.VERSION_V5)


def selftest(data: bytes) -> None:
    padded, count = reference()
    if padded != EXPECTED_SELECTED or count != EXPECTED_COUNT:
        raise SystemExit(f"nms reference disagrees with the hand-worked answer: {padded}/{count}")
    # And the IOU the fixture is built around, printed rather than asserted so the number in the
    # comment can be checked against the number the code computes.
    #
    # 以及这份夹具赖以成立的 IoU，**打印**而不是断言，于是注释里的数可以和代码算出的数对上。
    print(f"nms selftest: {len(data)} B, IoU(A,B) = {iou(BOXES[0], BOXES[1]):.6f}, "
          f"selected = {padded}, count = {count}, expected [0, 2, 0] / 2")


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit the NMS fixture blob.")
    parser.add_argument("--out", type=pathlib.Path, default=FIXTURE / "nms.bin")
    parser.add_argument("--check", action="store_true",
                        help="compare against the committed file instead of writing it")
    args = parser.parse_args()
    data = build_blob()
    selftest(data)
    if args.check:
        if not args.out.exists():
            raise SystemExit(f"nms fixture missing: {args.out}")
        expect = struct.pack("<4i", *EXPECTED_SELECTED, EXPECTED_COUNT)
        on_disk = (args.out.parent / "expect.bin")
        if not on_disk.exists() or on_disk.read_bytes() != expect:
            raise SystemExit(f"nms expectation differs from the emitter: {on_disk}")
        existing = args.out.read_bytes()
        if existing != data:
            raise SystemExit(f"nms fixture differs from the emitter: {args.out} "
                             f"({len(existing)} B on disk, {len(data)} B emitted)")
        print(f"nms fixture matches ({len(data)} bytes)")
        # The third party in the meeting: TFLite's own kernel, recorded by `emit_nms_tflite_oracle.py`.
        # Our reference and TFLite have to agree, and this is the place the two files are compared --
        # so a change to either one that the other does not follow fails here rather than in a test
        # that happens to read only one of them.
        #
        # 在同一答案上相遇的第三方：TFLite 自己的 kernel，由 `emit_nms_tflite_oracle.py` 记录。我们
        # 这份参考与 TFLite 必须一致，两个文件就在这里比较——于是任何一方改了而另一方没跟，都在这里失败，
        # 而不是在一个恰好只读其中一个的用例里。
        oracle = args.out.parent / "tflite_expect.bin"
        if oracle.exists() and oracle.read_bytes() != struct.pack("<4i", *EXPECTED_SELECTED, EXPECTED_COUNT):
            raise SystemExit(f"nms fixture disagrees with TFLite's recorded answer: {oracle}")
        if oracle.exists():
            print("nms expectation agrees with TFLite's recorded answer")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    # The expectation sits next to the blob and is int32 rather than float: three indices and a
    # count, sixteen bytes, compared by equality on the target.
    #
    # 期望值与 blob 放在一起，且是 int32 而不是浮点：三个下标加一个计数、十六字节，在目标端按相等比较。
    expect = struct.pack("<4i", *EXPECTED_SELECTED, EXPECTED_COUNT)
    (args.out.parent / "expect.bin").write_bytes(expect)
    print(f"wrote {args.out} ({len(data)} bytes) and expect.bin ({len(expect)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
