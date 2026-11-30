"""Emit the `k4_slice` blob fixture: one single-axis slice, run through the blob's own node table.

Why this fixture exists
-----------------------
`slice` is the first **composed** operator to enter the blob vocabulary (`kat: pending` on the
matrix row is the honest state until it does). The fixture is deliberately independent of the C++
executor: the expectation is computed here by list slicing in Python, so "the reader agrees with
the writer" is not the same claim as "the reader is right".

这个夹具存在的原因
------------------
`slice` 是第一个进入 blob 词表的**组合**算子（在它进来之前，矩阵上那一行的 `kat: pending` 才是
诚实的）。夹具刻意独立于 C++ 执行器：期望值在这里用 Python 的切片算出来，于是"读取器与写入器
一致"和"读取器是对的"不是同一个主张。

Usage: ``python3 .github/project/qa/prep/emit_k4_slice_blob.py``
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import blobfmt  # noqa: E402  (the format's only Python definition lives next door)

ROOT = HERE.parents[3]
OUT = ROOT / "test_package" / "resources" / "kat" / "k4_slice"

# rank 3, sliced along the middle axis: `[2, 3, 4] --axis 1 [1:3]--> [2, 2, 4]`
DIMS = (2, 3, 4)
AXIS, START, END, STEP = 1, 1, 3, 1


def _values(count: int) -> list[float]:
    """A pattern that is not symmetric in any axis, so an axis mix-up cannot cancel out."""
    return [float(((i * 5) % 11) - 5) * 0.25 for i in range(count)]


def _sliced(values: list[float]) -> list[float]:
    """The expectation, computed by indexing this script's own coordinates -- not by the operator."""
    a, b, c = DIMS
    out: list[float] = []
    for i in range(a):
        for j in range(START, END, STEP):
            for k in range(c):
                out.append(values[((i * b) + j) * c + k])
    return out


def main() -> int:
    count = DIMS[0] * DIMS[1] * DIMS[2]
    values = _values(count)
    expect = _sliced(values)

    slots = [
        ("input", list(DIMS), b""),
        ("output", [DIMS[0], (END - START + STEP - 1) // STEP, DIMS[2]], b""),
    ]
    nodes = [
        {"op": "input", "out": "input"},
        {"op": "slice", "in": "input", "out": "output",
         "p": (AXIS, START, END, STEP)},
    ]
    blob = blobfmt.build(slots, nodes)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model.blob").write_bytes(blob)
    (OUT / "input.bin").write_bytes(struct_pack(values))
    (OUT / "expect_fp32.bin").write_bytes(struct_pack(expect))
    print(f"[k4] {OUT.relative_to(ROOT)}: blob {len(blob)} B, {len(values)} in, {len(expect)} out")
    return 0


def struct_pack(values: list[float]) -> bytes:
    import struct

    return struct.pack(f"<{len(values)}f", *values)


if __name__ == "__main__":
    raise SystemExit(main())
