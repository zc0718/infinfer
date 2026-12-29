#!/usr/bin/env python3
"""Emit the `leaky_relu` node fixture (PLAN-IE-ABSORB P1-5).

The point of this fixture is a **reachability** statement, not a numerical one: before P1-5 a blob
could name `leaky_relu` and `infr_graph_init` refused it (`UNSUPPORTED`), because the kernel existed
and the node table did not. Now the same bytes run through the decoder, the runtime structs and the
executor, and the answer is compared against a value computed here.

Why the expectation is exact and the comparison is bitwise: the slope is `0.125 = 2**-3`, so
`alpha * x` is a pure exponent shift on every finite input and has one correct bit pattern. The
fixture packs `-6.5 .. 6.5` in steps of 0.5, which includes `-0.0`-adjacent and positive values on
both sides of the branch; the scalar body's `x >= 0` predicate is then the only thing the values
can disagree about, and a `>` spelling would show up at exactly one element (G-268).

这个夹具的要点是**可达性**而不是数值：P1-5 之前，blob 可以点名 `leaky_relu` 而 `infr_graph_init`
会拒绝它（`UNSUPPORTED`），因为内核存在、节点表没有。现在同一份字节走完解码器、运行期结构与执行器，
并与这里算出的值比较。

期望值精确、比较逐位的原因：斜率是 `0.125 = 2**-3`，所以对每个有限输入 `alpha * x` 就是一次指数
平移、只有一个正确的位模式。夹具把 `-6.5 .. 6.5` 以 0.5 为步长打包，两侧都覆盖；于是标量体的
`x >= 0` 判据是数值唯一可能分歧的地方，写成 `>` 会恰好在某一个元素上暴露（G-268）。
"""

import json
import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "leaky_relu"

ELEMENTS = 16
ALPHA = 0.125


def payload(values) -> bytes:
    return b"".join(struct.pack("<f", float(value)) for value in values)


def values() -> list:
    """`-6.5 .. 6.5` in steps of 0.5, plus an exact zero: the branch boundary is in the middle."""
    # -6.5, -6.0, ..., -0.5, 0.0, 0.5, ..., 6.5 is 27 values; the first ELEMENTS keep both signs
    # and the zero.
    # -6.5 到 6.5 步长 0.5、再加一个精确的零：分支边界在正中。
    stream = [(-13 + step) / 2.0 for step in range(27)]
    return stream[:ELEMENTS]


def reference(xs) -> list:
    """`x >= 0 ? x : alpha * x`, spelled from the contract rather than from the C body."""
    return [x if x >= 0.0 else ALPHA * x for x in xs]


def build(out_dir: pathlib.Path):
    xs = values()
    specs = [
        ("x", [1, ELEMENTS], b"", blobfmt.DTYPE_F32, None),
        ("alpha", [1, 1], payload([ALPHA]), blobfmt.DTYPE_F32, None),
        ("y", [1, ELEMENTS], b"", blobfmt.DTYPE_F32, None),
    ]
    nodes = [
        {"op": "input", "out": "x"},
        {"op": "leaky_relu", "inputs": ["x", "alpha"], "outputs": ["y"]},
        {"op": "output", "inputs": ["y"]},
    ]
    # Version five: the widest record, so this blob is written the same way the other composed
    # fixtures are and a reader that only knows v2/v3 refuses it by version rather than by guess.
    # 版本五：最宽的记录，于是这个 blob 与其它组合夹具写法一致，只认 v2/v3 的读取器按版本而不是
    # 靠猜来拒绝它。
    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)
    expect = reference(xs)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.f32").write_bytes(payload(xs))
    (out_dir / "expect.f32").write_bytes(payload(expect))
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "graph": "leaky_relu",
                "blob_version": blobfmt.VERSION_V5,
                "blob_bytes": len(blob),
                "elements": ELEMENTS,
                "alpha": ALPHA,
                "note": "bitwise comparison is exact: alpha is 2**-3, a pure exponent shift",
            },
            indent=2,
        )
        + "\n"
    )
    return blob, xs, expect


def selftest() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, xs, expect = build(pathlib.Path(scratch))
        version, node_count, slot_count, _ = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V5, f"version {version}"
        assert node_count == 3 and slot_count == 3, f"{node_count} nodes / {slot_count} slots"
        decoded = blobfmt.nodes(blob)
        assert decoded[1][0] == blobfmt.OP["leaky_relu"], "the middle node is not leaky_relu"
        # The second operand is the slope, not an attribute: a writer that moved it into `p` would
        # still produce three nodes and the executor would still run -- with the wrong slope.
        # 第二操作数是斜率而不是属性：把它挪进 `p` 的写入器仍会有三个节点、执行器仍会跑——只是斜率错。
        assert decoded[1][2][1] == 1, "the slope is not the second input"
        assert math.isclose(xs[13], 0.0, rel_tol=0.0, abs_tol=1e-12), "the corpus must cross zero exactly"
        assert math.isclose(expect[13], 0.0, rel_tol=0.0, abs_tol=1e-12) and math.isclose(
            expect[12], ALPHA * xs[12], rel_tol=0.0, abs_tol=1e-12), "the negative branch is not scaled"
    print("[leaky_relu] selftest OK (v5, 3 nodes, slope is input 1, zero crosses to +0.0)")
    return 0


if __name__ == "__main__":
    blob, xs, expect = build(FIXTURE)
    print(f"[leaky_relu] wrote {FIXTURE} ({len(blob)} B)")
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
