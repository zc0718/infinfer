#!/usr/bin/env python3
"""The smallest fixture that proves `matmul` runs **as part of a graph**.

Why it exists. `matmul` was added because a segmentation head multiplies mask coefficients by a
prototype matrix that is *another node's output*, which the `fc` node cannot express (`fc` reads a
static `[out][in]` weight). The operator's own unit test proves the arithmetic; this fixture proves
the thing the segmentation head actually needs -- that the product happens **inside** a blob, from a
slot a previous node could have filled, and comes out in a slot the graph declares as an output.

为什么需要它。`matmul` 是因为分割头把 mask 系数乘上一个**另一个节点的输出**的原型矩阵才加的，而
`fc` 节点表达不了这个（`fc` 读的是静态 `[out][in]` 权重）。算子自己的单元测试证明的是算术；这份
夹具证明的是分割头真正需要的那件事——乘积发生在 blob **内部**、取自一个更早的节点本可以填好的槽、
并落到图声明为输出的槽里。

The numbers are integers so the answer is exact and the downstream comparison can be equality: a
tolerance here would let a wrong `K` hide behind a small error.

数字都是整数，于是答案精确、下游比较可以用相等：在这里留一个容差，一个错误的 `K` 就能藏在很小的
误差后面。

`--selftest` recomputes everything and compares it to the **committed** files, so the fixture cannot
drift from the generator that made it.

`--selftest` 重算一切并与**已提交**的文件比较，于是夹具不可能与造它的生成器漂开。

Usage:
    python3 .github/project/qa/prep/emit_matmul_blob.py --selftest
"""

import argparse
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "matmul"

# A = [[1, 2, 3], [4, 5, 6]]      (2 x 3)      B = [[1, 0], [0, 1], [1, 1]]   (3 x 2, the `MatMul`
# layout)      A * B = [[4, 5], [10, 11]]
A = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
B = (1.0, 0.0, 0.0, 1.0, 1.0, 1.0)
EXPECT = (4.0, 5.0, 10.0, 11.0)

# Slot order is the on-disk order, so the prose and the blob cannot disagree. `mb` carries a payload
# and is therefore a **constant**: the prototype matrix in the real head is dynamic, but a constant
# is the harder case for the reader (it must bind a slot with bytes instead of an arena offset), so
# the fixture uses the harder one.
#
# 槽的顺序就是盘上顺序，于是文字与 blob 不可能分歧。`mb` 带载荷，因此是**常量**：真实头里的原型
# 矩阵是动态的，但常量对读取器是更难的情形（它得绑一个带字节的槽，而不是 arena 偏移），所以夹具
# 选了更难的那个。
SLOTS = (
    ("ma", (2, 3), b""),
    ("mb", (3, 2), struct.pack("<6f", *B)),
    ("my", (2, 2), b""),
)

NODES = (
    {"op": "input", "out": "ma"},
    {"op": "matmul", "inputs": ["ma", "mb"], "outputs": ["my"], "p": (2, 3, 2, 0)},
    {"op": "output", "inputs": ["my"]},
)


def build() -> dict:
    blob = blobfmt.build(SLOTS, NODES, version=blobfmt.VERSION_V5)
    manifest = {
        "fixture": "matmul",
        "why": "the rank-2 product whose second operand is not a static fc weight; it runs inside "
               "the graph, not in the caller",
        "graph": ["input(ma)", "matmul(a=ma, b=mb, m=2, k=3, n=2) -> my", "output(my)"],
        "slots": [{"name": name, "dims": list(dims), "constant": bool(payload)} for name, dims, payload in SLOTS],
        "arithmetic": "exact (integer weights), so the test can compare with equality",
    }
    return {
        "model.blob": blob,
        "input_a.f32": struct.pack("<6f", *A),
        "expect_y.f32": struct.pack("<4f", *EXPECT),
        "manifest.json": (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true",
                        help="recompute and compare against the committed files instead of writing")
    args = parser.parse_args()

    files = build()
    if args.selftest:
        problems = 0
        for name, payload in sorted(files.items()):
            path = FIXTURE / name
            if not path.exists():
                print(f"[matmul] MISSING {path}")
                problems += 1
                continue
            if path.read_bytes() != payload:
                print(f"[matmul] DRIFT {path}")
                problems += 1
        if problems:
            return 1
        print(f"[matmul] OK ({len(files)} file(s) match the generator)")
        return 0

    FIXTURE.mkdir(parents=True, exist_ok=True)
    for name, payload in sorted(files.items()):
        (FIXTURE / name).write_bytes(payload)
        print(f"[matmul] wrote {FIXTURE / name} ({len(payload)} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
