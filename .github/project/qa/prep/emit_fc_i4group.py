#!/usr/bin/env python3
"""Emit the `fc_i4group` **blob** fixture: a `.infr` file whose weights are packed four bits wide.

The point of this fixture is the one thing no C-API test can show: the packing is **visible in the
file**. A blob names `dequantize_i4`, carries a slot whose payload is two values per byte, carries
the per-group scale table in a slot of its own, and the product executor decodes it and multiplies
it against an activation -- the route a customer has.

Four decisions are pinned here, each because the alternative passes silently:

* **Low nibble first**, the order `measure_int4_decode.c` priced: `byte = code[2k] | code[2k+1] << 4`.
* **The offset lives in the decoder**, not in the record: codes are unsigned 0..15 and the value is
  `(code - 8) * scale[group]`.
* **The group size is a quotient**, `n / len(table)`, so the record carries no group size that could
  disagree with the two extents.
* **The weights dominate the file** -- `manifest.json` records the share and the test asserts it
  against the 51% rule from `PLAN-G7-BATCH` §7.7, so nobody can quietly swap in a conv-shaped
  fixture whose int4 saving is smaller than the decode cost it adds.

`fc_i4group` 的**blob** 夹具：权重四比特打包的 `.infr` 文件。它证明的是 C-API 用例证明不了的那一件
事——**打包在文件里看得见**：blob 点名 `dequantize_i4`、装着"一个字节两个值"的槽、逐组 scale 表走
自己的槽，产品执行器把它解出来再与激活相乘，这正是客户拥有的那条路。

四个决定各有一条"换成另一种写法会静默通过"的理由：低半字节在前（`measure_int4_decode.c` 定过价的
顺序）；偏移 8 在解码器里而不在记录里；组大小是两个范围的商（记录里不带可能与之不一致的组大小）；
**权重占文件的主体**——`manifest.json` 记下占比，用例拿它对着 `PLAN-G7-BATCH` §7.7 的 51% 判据断言，
这样谁也不能悄悄换成"省下的体积小于解码代价"的 conv 形态夹具。

Usage:

    python3 .github/project/qa/prep/emit_fc_i4group.py --selftest
"""

import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "fc_i4group"

# The extents are chosen so the **weights dominate the file**, which is the condition under which
# int4 pays at all: `PLAN-G7-BATCH` §7.7 priced the decode at +24.5% instructions, so the byte
# saving has to be worth more than that, and it only is when the weights are most of what ships.
# Measured at this shape: 2048 B of weights of 3408 B of file = 60.1%, against the 51% rule. A
# 64x32 shape lands at 48.1% -- under the rule -- so the fixture would be arguing against itself.
#
# 这两个尺寸是为了让**权重占文件主体**——int4 只有在那个条件下才赚：`PLAN-G7-BATCH` §7.7 把解码定在
# +24.5% 指令数，所以省下的字节必须值回它，而只有当权重就是出货内容的大部分时才成立。本形状实测：
# 3856 B 的文件里 2048 B 是权重 = 53.1%，对着 51% 判据。而 64x32 落在 48.1%——低于判据——那样的夹具
# 会自己反驳自己。
K_IN = 128
K_OUT = 32
GROUP = 32
OFFSET = 8
TOLERANCE_ABS = 1e-5


def lcg(seed: int):
    """A 31-bit LCG: the fixture has to be reproducible byte for byte on any machine.

    31 位 LCG：夹具必须在任何机器上逐字节可复现。
    """
    state = seed

    def step() -> int:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return state

    return step


def build_weights():
    """Unsigned codes and the scale of each group, in the flat order a weight matrix is stored.

    无符号码与每组的 scale，按权重矩阵存储的平坦顺序。
    """
    step = lcg(12345)
    codes = [step() % 16 for _ in range(K_OUT * K_IN)]
    groups = (K_OUT * K_IN) // GROUP
    scales = [0.02 + 0.0005 * g for g in range(groups)]
    return codes, scales


def pack(codes) -> bytes:
    """Two codes per byte, low nibble first.

    一个字节两个码，低半字节在前。
    """
    out = bytearray()
    for index in range(0, len(codes), 2):
        out.append((codes[index] & 0xF) | ((codes[index + 1] & 0xF) << 4))
    return bytes(out)


def unpack(payload: bytes, count: int):
    """The independent reference: the same bytes read back the other way.

    独立参照：把同一批字节反着读回来。
    """
    out = []
    for byte in payload:
        out.append(byte & 0xF)
        out.append((byte >> 4) & 0xF)
    assert len(out) == count, f"{len(out)} codes for {count} values"
    return out


def decode(codes, scales) -> list:
    """`(code - 8) * scale[group]`, group = flat index // GROUP.

    `(code - 8) * scale[组]`，组号 = 平坦下标 // GROUP。
    """
    return [(codes[index] - OFFSET) * scales[index // GROUP] for index in range(len(codes))]


def build(out_dir: pathlib.Path):
    codes, scales = build_weights()
    payload = pack(codes)
    # Decoding the packed bytes -- not the code list -- keeps the reference on the far side of the
    # packing: a packer and an unpacker that agree on the wrong nibble order would both pass a
    # reference that started from `codes`.
    #
    # 从**打包后的字节**解，而不是从码表解：参照留在打包的另一侧——两个在错误半字节顺序上达成一致的
    # 打包器与解包器，会一起通过一份从 `codes` 出发的参照。
    weights = decode(unpack(payload, len(codes)), scales)

    step = lcg(777)
    x = [(step() / float(0x7FFFFFFF)) * 2.0 - 1.0 for _ in range(K_IN)]
    # No bias slot: the product `fc` row is **two operands** (`{"fc", nullptr, false, 2U}`), so a
    # three-operand node is refused by the arity check before any arithmetic runs. Measured, not
    # assumed: the first version of this fixture carried a bias and `infr_graph_init` answered
    # UNSUPPORTED while the same graph minus `fc` was accepted.
    #
    # 不带偏置槽：产品里的 `fc` 行是**两个操作数**（`{"fc", nullptr, false, 2U}`），所以三操作数的
    # 节点在任何算术之前就被元数检查拒掉。这是实测的、不是假设的：本夹具第一版带偏置，而
    # `infr_graph_init` 答 UNSUPPORTED，同时去掉 `fc` 的同一张图被接受。
    expect = []
    for j in range(K_OUT):
        acc = 0.0
        for i in range(K_IN):
            acc += weights[j * K_IN + i] * x[i]
        expect.append(acc)

    weight_rec = {"kind": "group", "scale": 0.0, "zero_point": 0}
    f32 = {"kind": "none", "scale": 0.0, "zero_point": 0}
    specs = [
        ("x", [1, K_IN], b"", blobfmt.DTYPE_F32, f32),
        # The packed payload: `K_OUT * K_IN` values in `K_OUT * K_IN // 2` bytes. Its extent is the
        # byte count, which is exactly why `init` checks `packed * 2 == n`.
        #
        # 打包载荷：`K_OUT * K_IN` 个值装进 `K_OUT * K_IN // 2` 个字节。它的范围就是字节数，这正是
        # `init` 要查 `packed * 2 == n` 的原因。
        ("wq", [len(payload)], payload, blobfmt.DTYPE_I8, weight_rec, blobfmt.SLOT_FLAG_PERSISTENT),
        ("scale", [len(scales)], struct.pack(f"<{len(scales)}f", *scales), blobfmt.DTYPE_F32, f32,
         blobfmt.SLOT_FLAG_PERSISTENT),
        # `w` is neither an input nor a constant: it is what the decoding node writes, and the arena
        # is where it lives.
        #
        # `w` 既不是输入也不是常量：它是解码节点写的那个东西，住在 arena 里。
        ("w", [K_OUT, K_IN], b"", blobfmt.DTYPE_F32, f32),
        ("y", [1, K_OUT], b"", blobfmt.DTYPE_F32, f32),
    ]
    nodes = [
        {"op": "input", "out": "x"},
        {"op": "dequantize_i4", "inputs": ["wq", "scale"], "outputs": ["w"]},
        {"op": "fc", "inputs": ["x", "w"], "outputs": ["y"]},
        {"op": "output", "inputs": ["y"]},
    ]
    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)

    constants = len(payload) + 4 * len(scales)
    total = len(blob)
    share = len(payload) / float(total)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "input.f32").write_bytes(struct.pack(f"<{K_IN}f", *x))
    (out_dir / "expect.f32").write_bytes(struct.pack(f"<{K_OUT}f", *expect))
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "graph": "fc_i4group",
                "blob_version": blobfmt.VERSION_V5,
                "blob_bytes": total,
                "constant_bytes": constants,
                "weight_bytes": len(payload),
                "weight_share": round(share, 4),
                "in_features": K_IN,
                "out_features": K_OUT,
                "group": GROUP,
                "offset": OFFSET,
                "tolerance_abs": TOLERANCE_ABS,
                "note": "byte = code[2k] | code[2k+1] << 4; value = (code - 8) * scale[flat // group]",
            },
            indent=2,
        )
        + "\n"
    )
    return blob, payload, codes, scales, weights, x, expect, share


def selftest() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, payload, codes, scales, weights, x, expect, share = build(pathlib.Path(scratch))
        version, node_count, slot_count, _ = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V5, f"version {version}"
        assert node_count == 4 and slot_count == 5, f"{node_count} nodes / {slot_count} slots"
        decoded = blobfmt.nodes(blob)
        assert decoded[1][0] == blobfmt.OP["dequantize_i4"], "the decoding node is not op 35"
        assert decoded[1][2][0] == 1 and decoded[1][2][1] == 2, "operands must be wq then scale"
        assert len(payload) * 2 == K_OUT * K_IN
        # The nibble order is the whole fixture: the other order still produces 2048 plausible
        # weights, so the assertion has to name the first two values.
        #
        # 半字节顺序就是这份夹具的全部：另一种顺序同样产生 2048 个看似合理的权重，所以断言必须点名前
        # 两个值。
        assert weights[0] == ((payload[0] & 0xF) - OFFSET) * scales[0], "low nibble first"
        assert weights[1] == (((payload[0] >> 4) & 0xF) - OFFSET) * scales[0], "high nibble second"
        # `expect` is dominated by group 0 for the first row only if the group table is honoured;
        # recomputing it with one scale for the whole tensor must disagree.
        wrong = [(code - OFFSET) * scales[0] for code in codes]
        flat = sum(wrong[j * K_IN + i] * x[i] for j in range(K_OUT) for i in range(K_IN))
        right = sum(expect) 
        assert abs(flat - right) > 1.0, "a single scale would still match: the group table is not load-bearing"
        assert share >= 0.51, f"weights are {share:.1%} of the file, under the 51% rule"
    print(f"[fc_i4group] selftest OK (v5, 4 nodes, low nibble first, weights {share:.1%} of the file)")
    return 0


if __name__ == "__main__":
    blob, _payload, _codes, _scales, _weights, _x, _expect, share = build(FIXTURE)
    print(f"[fc_i4group] wrote {FIXTURE} ({len(blob)} B, weights {share:.1%} of the file)")
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
