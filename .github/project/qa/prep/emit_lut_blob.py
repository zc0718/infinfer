#!/usr/bin/env python3
"""Emit the `lut` **blob** fixture: a `.infr` file that names the operator, plus the bytes it maps.

The op code and the node are two different claims, and this fixture is the one that joins them: a
reader that knows the name `lut` (the runtime decoder's table) and an executor that can run it (the
kernel row) are both required, and neither can be checked by a test that builds its graph with the C
API. So the reference chain here is deliberately **pure Python** -- `math.tanh`, `int(x + 0.5)` --
because the point is a blob a customer could ship, not a second implementation of the kernel.

`lut` 的**blob** 夹具：一份点名该算子的 `.infr` 文件，加上它映射的那些字节。op 码与节点是两条不同的
主张，而把两者接起来的就是这份夹具：既要知道这个名字（运行时解码表），又要能跑它（内核行），而用 C API
造图的用例这两条都测不到。所以这里的参照链刻意用**纯 Python**（`math.tanh`、`int(x + 0.5)`）——
要点是一份客户能发出去的 blob，而不是内核的第二种实现。

Usage:

    python3 .github/project/qa/prep/emit_lut_blob.py
"""

import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "lut_blob"

# The same calibration the table generator uses: tanh over an input that an int8 holds as `v / 32`.
# 与表生成器同一套标定：tanh，输入由 int8 按 `v / 32` 表示。
INPUT_SCALE = 32.0


def int8(value: int) -> int:
    """Wrap to int8, the way a byte on disk means a signed element.

    按 int8 回绕，就是一个字节在盘上表示的带符号元素。
    """
    return value - 256 if value > 127 else value


def table_values():
    """Index `i` holds `tanh((i - 128) / 32)` quantised to int8, i.e. `round(v * 127)` clamped.

    第 `i` 项装着量化为 int8 的 `tanh((i - 128) / 32)`，即 `round(v * 127)` 后夹紧。
    """
    out = []
    for index in range(256):
        scaled = math.tanh((index - 128.0) / INPUT_SCALE) * 127.0
        rounded = int(scaled + 0.5) if scaled >= 0.0 else int(scaled - 0.5)
        out.append(max(-127, min(127, rounded)))
    return out


def build(out_dir: pathlib.Path):
    table = table_values()
    # Every byte of the domain, once: the fixture cannot pass with a table read as signed, because
    # the lower half of the input would then land on entries 0..127 instead of 128..255.
    #
    # 定义域的每个字节各一次：表若按有符号读，这份夹具就过不了——输入的下半段会落到第 0..127 项，
    # 而不是 128..255 项。
    inputs = [int8(i) for i in range(256)]
    expect = [table[i & 0xFF] for i in inputs]

    quant = {"kind": "tensor", "scale": 1.0 / 127.0, "zero_point": 0}
    specs = [
        ("x", [1, 256], b"", blobfmt.DTYPE_I8, quant),
        # A constant slot: a non-empty payload is what makes it a weight, and the flag is what keeps
        # it on the persist leg so `infr_blob_graph_constants` has somewhere to put it.
        #
        # 常量槽：非空载荷让它成为权重，标志把它留在持久腿上，`infr_blob_graph_constants` 才有地方
        # 放它。
        ("table", [256], bytes(b & 0xFF for b in table), blobfmt.DTYPE_I8, quant,
         blobfmt.SLOT_FLAG_PERSISTENT),
        ("y", [1, 256], b"", blobfmt.DTYPE_I8, quant),
    ]
    nodes = [
        {"op": "input", "out": "x"},
        {"op": "lut", "inputs": ["x", "table"], "outputs": ["y"]},
        {"op": "output", "inputs": ["y"]},
    ]
    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.i8").write_bytes(bytes(b & 0xFF for b in inputs))
    (out_dir / "expect.i8").write_bytes(bytes(b & 0xFF for b in expect))
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "graph": "lut",
                "blob_version": blobfmt.VERSION_V5,
                "blob_bytes": len(blob),
                "elements": 256,
                "table_entries": 256,
                "input_scale": INPUT_SCALE,
                "note": "expect[i] = table[input[i] as uint8]; the table is quantised round-half-away",
            },
            indent=2,
        )
        + "\n"
    )
    return blob, inputs, table, expect


def selftest() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, inputs, table, expect = build(pathlib.Path(scratch))
        version, node_count, slot_count, _ = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V5, f"version {version}"
        assert node_count == 3 and slot_count == 3, f"{node_count} nodes / {slot_count} slots"
        decoded = blobfmt.nodes(blob)
        assert decoded[1][0] == blobfmt.OP["lut"], "the middle node does not carry the lut op code"
        # The table is the **second operand**: moving it into a parameter record would still emit
        # three nodes and the kernel would still run -- with whatever it found at `inputs[1]`.
        # 表是**第二操作数**：把它挪进参数记录仍会发出三个节点、内核仍会跑——用的是它在 `inputs[1]`
        # 上碰到的任何东西。
        assert decoded[1][2][1] == 1, "the table is not the second input"
        assert len(table) == 256 and table[0] == -127 and table[255] == 127
        assert inputs[128] == -128 and expect[128] == table[128], "the unsigned read is not pinned"
    print("[lut_blob] selftest OK (v5, 3 nodes, table is input 1, -128 reads entry 128)")
    return 0


if __name__ == "__main__":
    blob, _inputs, _table, _expect = build(FIXTURE)
    print(f"[lut_blob] wrote {FIXTURE} ({len(blob)} B)")
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
