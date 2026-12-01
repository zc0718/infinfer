"""Emit the `k5_composed` fixtures: one blob per composed operator, expectations computed here.

Why one script and five fixtures
--------------------------------
Each operator needs its own graph, but the *evidence* is the same claim for all of them: the blob's
node table, run by two independent readers, reproduces a result that a third implementation (this
file, in plain Python) computed from the operator's definition. Writing the expectations here rather
than capturing them from a host run is the whole point -- a captured expectation only proves the
executor agrees with itself.

为什么一个脚本五份夹具
----------------------
每个算子需要自己的图，但五者的**证据**是同一个主张：blob 的节点表由两份独立读取器跑出来的结果，
与第三份实现（本文件，纯 Python）按算子定义算出来的结果一致。期望值写在这里而不是从宿主运行里
截取，正是重点——截取来的期望只能证明执行器与它自己一致。

Usage: ``python3 .github/project/qa/prep/emit_composed_fixtures.py``
"""

from __future__ import annotations

import math
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import blobfmt  # noqa: E402  (the format's only Python definition lives next door)

ROOT = HERE.parents[3]
OUT = ROOT / "test_package" / "resources" / "kat" / "k5_composed"


def pack(values: list[int], bits: int) -> int:
    """A node has four u32 parameters, so a multi-value operand is packed; `bits` is per field."""
    mask = (1 << bits) - 1
    packed = 0
    for index, value in enumerate(values):
        packed |= (value & mask) << (bits * index)
    return packed


def values(count: int) -> list[float]:
    """A pattern that is asymmetric in every axis, so an axis mix-up cannot cancel out."""
    return [float(((i * 5) % 11) - 5) * 0.25 for i in range(count)]


def floats(data: list[float]) -> bytes:
    return struct.pack(f"<{len(data)}f", *data)


def strides(dims: list[int]) -> list[int]:
    out = [1] * len(dims)
    for axis in range(len(dims) - 2, -1, -1):
        out[axis] = out[axis + 1] * dims[axis + 1]
    return out


def flat(index: list[int], dims: list[int]) -> int:
    return sum(i * s for i, s in zip(index, strides(dims)))


def indices(dims: list[int]):
    if not dims:
        yield []
        return
    for head in range(dims[0]):
        for tail in indices(dims[1:]):
            yield [head] + tail


def transpose_expect(src: list[float], dims: list[int], perm: list[int]) -> tuple[list[int], list[float]]:
    """ONNX `Transpose`: `perm[a]` is the input axis that becomes output axis `a`."""
    out_dims = [dims[p] for p in perm]
    out = [0.0] * len(src)
    for index in indices(out_dims):
        source = [0] * len(dims)
        for axis, p in enumerate(perm):
            source[p] = index[axis]
        out[flat(index, out_dims)] = src[flat(source, dims)]
    return out_dims, out


def concat_expect(a: list[float], b: list[float], dims_a: list[int], dims_b: list[int], axis: int) -> list[float]:
    out_dims = list(dims_a)
    out_dims[axis] += dims_b[axis]
    out = [0.0] * (len(a) + len(b))
    for index in indices(out_dims):
        take_b = index[axis] >= dims_a[axis]
        local = list(index)
        if take_b:
            local[axis] -= dims_a[axis]
            out[flat(index, out_dims)] = b[flat(local, dims_b)]
        else:
            out[flat(index, out_dims)] = a[flat(local, dims_a)]
    return out


def resize_expect(src: list[float], dims: list[int], out_dims: list[int]) -> list[float]:
    """Nearest neighbour with the operator's integer mapping: `src = dst * in / out`."""
    out = [0.0] * (math.prod(out_dims))
    for index in indices(out_dims):
        source = [(index[axis] * dims[axis]) // out_dims[axis] for axis in range(len(dims))]
        out[flat(index, out_dims)] = src[flat(source, dims)]
    return out


def softmax_expect(src: list[float], dims: list[int], axis: int) -> list[float]:
    out = [0.0] * len(src)
    rows = math.prod(dims) // dims[axis]
    row_len = dims[axis]
    stride = strides(dims)[axis]
    outer = math.prod(dims[:axis])
    inner = math.prod(dims[axis + 1:])
    for outer_index in range(outer):
        for inner_index in range(inner):
            base = outer_index * row_len * stride + inner_index
            row = [src[base + j * stride] for j in range(row_len)]
            peak = max(row)
            exps = [math.exp(v - peak) for v in row]
            total = sum(exps)
            for j, value in enumerate(exps):
                out[base + j * stride] = value / total
    assert rows >= 1
    return out


def layer_norm_expect(src: list[float], dims: list[int], axis: int, eps: float,
                      scale: list[float] | None = None, bias: list[float] | None = None) -> list[float]:
    """Population variance (divide by N), matching the operator's two-pass form.

    The affine step is written from ONNX's definition -- `normalised * Scale + B`, with both
    optional -- rather than from the operator's call sequence, so this stays a second statement of
    the arithmetic and not a transcription of the implementation.

    仿射步按 ONNX 的定义写（`归一化值 * Scale + B`，两者都可选），而不是照抄算子的调用序列，
    这样它才仍是同一算术的第二份表述，而不是实现体的誊写。
    """
    block = math.prod(dims[axis:])
    outer = len(src) // block
    out = [0.0] * len(src)
    for o in range(outer):
        chunk = src[o * block:(o + 1) * block]
        mean = sum(chunk) / block
        var = sum((v - mean) ** 2 for v in chunk) / block
        inv = 1.0 / math.sqrt(var + eps)
        for i, v in enumerate(chunk):
            value = (v - mean) * inv
            if scale is not None:
                value *= scale[i]
            if bias is not None:
                value += bias[i]
            out[o * block + i] = value
    return out


def elementwise_expect(lhs: list[float], rhs: list[float], combine) -> list[float]:
    """Element-wise `combine`, written out so the expectation is a second statement of the arithmetic."""
    assert len(lhs) == len(rhs)
    return [combine(x, y) for x, y in zip(lhs, rhs)]


def pad_expect(src: list[float], dims: list[int], before: list[int], after: list[int]):
    """Zero padding with `before`/`after` per axis -- exactly what the record's packing says."""
    out_dims = [dims[a] + before[a] + after[a] for a in range(len(dims))]
    out = [0.0] * math.prod(out_dims)
    for index in indices(dims):
        target = [index[a] + before[a] for a in range(len(dims))]
        out[flat(target, out_dims)] = src[flat(index, dims)]
    return out_dims, out


def write(name: str, slot_specs, nodes, input_data: list[float], expect: list[float]) -> None:
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.blob").write_bytes(blobfmt.build(slot_specs, nodes))
    (folder / "input.bin").write_bytes(floats(input_data))
    (folder / "expect_fp32.bin").write_bytes(floats(expect))
    print(f"[k5] {name}: {len(input_data)} in, {len(expect)} out")


def main() -> int:
    # --- transpose: [2,3,4] with perm (0,2,1) -> [2,4,3] -------------------------------------
    dims = [2, 3, 4]
    perm = [0, 2, 1]
    src = values(math.prod(dims))
    out_dims, expect = transpose_expect(src, dims, perm)
    write("transpose",
          [("input", dims, b""), ("output", out_dims, b"")],
          [{"op": "input", "out": "input"},
           {"op": "transpose", "in": "input", "out": "output", "p": (len(dims), pack(perm, 3), 0, 0)}],
          src, expect)

    # --- concat: [1,2,3] ++ constant [2,2,3] along axis 0 -> [3,2,3] ---------------------------
    dims_a, dims_b = [1, 2, 3], [2, 2, 3]
    a = values(math.prod(dims_a))
    b = [v + 1.5 for v in values(math.prod(dims_b))]
    expect = concat_expect(a, b, dims_a, dims_b, 0)
    write("concat",
          [("input", dims_a, b""), ("second", dims_b, floats(b)), ("output", [3, 2, 3], b"")],
          # The second operand is a **constant** slot: the executor takes one runtime input buffer,
          # so a runtime-to-runtime concat is outside this vocabulary and the fixture says so by
          # baking the right-hand side.
          #
          # 第二个操作数是**常量**槽：执行器只接一个运行期输入缓冲，所以"运行期与运行期"的拼接不在
          # 这套词表里，夹具把右侧烘焙进去就是这条限制的书面形式。
          [{"op": "input", "out": "input"},
           {"op": "concat", "in": "input", "w": "second", "out": "output", "p": (0, 0, 0, 0)}],
          a, expect)

    # --- resize: [1,2,3] -> [1,4,3], nearest ---------------------------------------------------
    dims = [1, 2, 3]
    out_dims = [1, 4, 3]
    src = values(math.prod(dims))
    expect = resize_expect(src, dims, out_dims)
    write("resize",
          [("input", dims, b""), ("output", out_dims, b"")],
          [{"op": "input", "out": "input"},
           {"op": "resize", "in": "input", "out": "output", "p": (0, pack(out_dims, 8), 0, 0)}],
          src, expect)

    # --- softmax: [2,3] over the last axis ----------------------------------------------------
    dims = [2, 3]
    src = values(math.prod(dims))
    expect = softmax_expect(src, dims, 1)
    write("softmax",
          [("input", dims, b""), ("output", dims, b"")],
          [{"op": "input", "out": "input"},
           {"op": "softmax", "in": "input", "out": "output", "p": (1, 0, 0, 0)}],
          src, expect)

    # --- layer_norm: [2,3] over the trailing axis, epsilon as float bits -----------------------
    #
    # The affine operands are **present** on purpose. A fixture without them cannot tell whether a
    # decoder passes `w`/`b` down or drops them on the floor, and both decoders did drop them while
    # every gate stayed green -- ONNX's `LayerNormalization` lists `Scale` as a required input, so a
    # fixture that never carries one would keep the importer from ever serving that node.
    #
    # 仿射操作数**故意存在**。没有它们的夹具分辨不出解码器是把 `w`/`b` 传下去了还是丢了，而两套
    # 解码器确实都丢过它们、且所有门禁都是绿的——ONNX 的 `LayerNormalization` 把 `Scale` 列为必需
    # 输入，所以从不携带它的夹具会让导入器永远服务不了那个节点。
    dims = [2, 3]
    eps = 1e-5
    src = values(math.prod(dims))
    scale = [0.5, -1.5, 2.0]
    bias = [1.0, 0.25, -0.75]
    expect = layer_norm_expect(src, dims, 1, eps, scale, bias)
    write("layer_norm",
          [("input", dims, b""), ("output", dims, b""),
           ("scale", [len(scale)], floats(scale)), ("bias", [len(bias)], floats(bias))],
          [{"op": "input", "out": "input"},
           {"op": "layer_norm", "in": "input", "w": "scale", "b": "bias", "out": "output",
            "p": (1, struct.unpack("<I", struct.pack("<f", eps))[0], 0, 0)}],
          src, expect)

    # --- sub / maximum / minimum: same-extent binaries against a constant ---------------------
    #
    # These three were the B1 batch's new op codes (14..17) and until now they only had host-side
    # arithmetic tests -- no blob ever carried them onto a target. The right-hand operand is a
    # **constant slot** because the executor takes one caller buffer per graph input, so this is
    # the same restriction the `concat` fixture states.
    #
    # 这三个是 B1 那批的新算子码（14..17），此前只有宿主侧的算术测试——没有任何 blob 把它们带到过
    # 目标上。右操作数是**常量槽**，因为执行器每个图输入只接一块调用方缓冲区，这与 `concat` 夹具
    # 写下的限制相同。
    for name, combine in (("sub", lambda x, y: x - y),
                          ("maximum", lambda x, y: max(x, y)),
                          ("minimum", lambda x, y: min(x, y))):
        dims = [2, 3]
        lhs = values(math.prod(dims))
        # A pattern with both signs and a different period from `values`, so an operand swap or an
        # off-by-one in the pairing cannot stay invisible.
        # 与 `values` 周期不同、正负都有的图案：换操作数或配对错一位都藏不住。
        rhs = [0.25 * ((i * 7) % 5) - 0.5 for i in range(math.prod(dims))]
        write(name,
              [("input", dims, b""), ("output", dims, b""), ("rhs", dims, floats(rhs))],
              [{"op": "input", "out": "input"},
               {"op": name, "in": "input", "w": "rhs", "out": "output", "p": (0, 0, 0, 0)}],
              lhs, elementwise_expect(lhs, rhs, combine))

    # --- div: the per-channel form (`p[0] == 1`), which is the shape a normalisation takes -----
    dims = [1, 2, 3, 2]
    lhs = values(math.prod(dims))
    factors = [2.0, 0.5]
    write("div",
          [("input", dims, b""), ("output", dims, b""),
           ("factors", [1, 1, 1, len(factors)], floats(factors))],
          [{"op": "input", "out": "input"},
           {"op": "div", "in": "input", "w": "factors", "out": "output", "p": (1, 0, 0, 0)}],
          lhs, [v / factors[i % len(factors)] for i, v in enumerate(lhs)])

    # --- pad: asymmetric on both padded axes, so a swapped before/after cannot look right ------
    dims = [1, 2, 3, 2]
    before = [0, 1, 0, 0]
    after = [0, 0, 2, 1]
    src = values(math.prod(dims))
    out_dims, expect = pad_expect(src, dims, before, after)
    write("pad",
          [("input", dims, b""), ("output", out_dims, b"")],
          [{"op": "input", "out": "input"},
           {"op": "pad", "in": "input", "out": "output",
            "p": tuple((before[a] << 16) | after[a] for a in range(4))}],
          src, expect)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
