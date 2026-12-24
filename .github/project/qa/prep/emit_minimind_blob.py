#!/usr/bin/env python3
"""Emit the `minimind` fixture: **one whole decoder** as a single graph blob.

The kvdecode fixture proved that a decode step is a full causal pass that stops early. This
one proves something the small fixtures cannot: that the library's vocabulary can say
everything a decoder needs, in the orientation the operators actually read, from an
`embedding` node through two transformer blocks to the `lm_head` projection -- and that two
independent readers (the C++ one on the host, the C one on a Cortex-M) walk that same graph
to the same numbers the model itself produced.

kvdecode 夹具证明了"解码一步就是一次提前停下的整段因果"；这份夹具证明小型夹具证明不了
事：本库的词汇表能说清一个解码器需要的一切——从 `embedding` 节点穿过两个 transformer 块
到 `lm_head` 投影——而且朝向正是各算子实际读取的方向，两个**独立**读取器（宿主上的 C++
一个、Cortex-M 上的 C 一个）走同一张图，走到与模型自己产出的数字相同的数上。

Three things in the spelling are worth stating because they are the whole point:

* **Nothing comes from the caller.** Tokens are an int32 constant, so the blob is a closed
  object and the target's prefill needs no input plumbing. A blob that begins with an `input`
  node would leave the interesting half untested.
* **The `fc` output of `q_proj` is declared rank-3** `[tokens, heads, head_dim]` with the same
  element count as `[tokens, hidden]`. That is not a trick: `fc`, `rms_norm` and `rope` all
  validate on element counts, so the head-dimension normalisation can read the projection
  directly and no `reshape` operator is needed (G-280 -- this fixture is the proof of that
  claim, and it fails here if the claim is wrong).
* **`silu(gate) * up`** needs a copy to hang the activation on, because the vocabulary has no
  unary operator: `mul(gate, ones)` with `act = silu` is `silu(gate)`, and the second `mul`
  finishes the product. The C executor has always applied `act` to every node's output; the
  C++ reader does the same, and this graph is what makes that path a tested one rather than
  an unused one.

三处写法值得说明，因为它们正是这份夹具的全部意义：

* **没有任何东西来自调用方。** 词是 int32 常量，于是这个 blob 是个闭合对象、目标端的
  prefill 不需要输入管线。以一个 `input` 节点开头的 blob 会让最有意思的那一半没被测到。
* **`q_proj` 的 `fc` 输出声明成 rank-3** `[词数, 头数, 头维]`，元素数与 `[词数, 隐藏]`
  相同。这不是取巧：`fc`、`rms_norm` 与 `rope` 都按元素数校验，所以头维归一化可以直接
  读投影结果，**不需要新增 reshape 算子**（G-280——本夹具就是那条主张的证明，主张错了它
  就在这里红）。
* **`silu(gate) * up`** 需要一个拷贝来挂激活，因为词汇表里没有一元算子：`mul(gate, ones)`
  加 `act = silu` 就是 `silu(gate)`，第二个 `mul` 收尾。C 执行器一直对每个节点的输出施加
  `act`，C++ 读取器同样如此，而这张图让那条路径从"没人走"变成"被走过"。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "minimind_blob"
DECODE_FIXTURE = ROOT / "test_package" / "resources" / "kat" / "minimind_decode"
# The blob is emitted **from a profile's fixture**, and the profile is a directory name: `tiny` is
# the six-token two-layer model, `nano` the same model at a size a 32 KB part can hold. Nothing
# else changes -- which is the point of the degradation rule: one generator, one shape of graph,
# smaller numbers.
#
# blob 是**从某个 profile 的夹具**发出来的，而 profile 就是目录名：`tiny` 是六词两层，`nano` 是同一个
# 模型缩到 32 KB 板装得下。别的不变——这正是降级规则的意思：一个生成器、一种图形状、更小的数。
SOURCES = {
    "tiny": ROOT / "test_package" / "resources" / "kat" / "minimind_tiny",
    "nano": ROOT / "test_package" / "resources" / "kat" / "minimind_nano",
}
SOURCE = SOURCES["tiny"]

# The permutation `[positions, heads, dim] -> [heads, positions, dim]`, packed three bits per
# axis because that is what the node record has room for. Written as a function of the rank so
# the two transposes in a block cannot disagree by a typo.
#
# `[位置, 头, 维] -> [头, 位置, 维]` 的置换，按轴三个位打包，因为节点记录里只有那么大地方。
# 写成 rank 的函数，于是块里的两处转置不可能因为打字错误而不一致。
def swap_first_two(rank: int) -> int:
    perm = [1, 0] + list(range(2, rank))
    packed = 0
    for axis, value in enumerate(perm):
        packed |= value << (3 * axis)
    return packed


def f32(value: float) -> float:
    """`value` rounded to single precision, as a Python float.

    The scale a node carries is a float32 bit pattern, and the reference divides in single
    precision. Rounding the operands first and dividing them exactly reproduces an IEEE single
    division; dividing in double and rounding once does not always.

    节点携带的 scale 是一个 float32 位模式，而参考是在单精度里做除法的。先把操作数舍入、
    再对它们做精确除法，得到的就是 IEEE 单精度除法；用 double 除一次再舍入则不一定。
    """
    return struct.unpack("<f", struct.pack("<f", value))[0]


def scale_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def payload(values) -> bytes:
    return b"".join(struct.pack("<f", float(value)) for value in values)


I4_GROUP = 32
I4_OFFSET = 8
I4_WEIGHTS = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
              "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
              "mlp.down_proj.weight")


def quantise_i4(values: list[float], rows: int, cols: int) -> tuple[bytes, list[float], list[float]]:
    """Pack a flat row-major matrix as unsigned offset-8 nibbles with group-32 scales.

    The decoder reads `(code - 8) * scale[flat_index // group]`; the packed payload has two
    codes per byte with the low nibble first.  The returned decoded list is the reference's
    weight matrix, computed from the same packed codes and scales that go into the blob.
    """
    import numpy as np

    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    if flat.size != rows * cols or flat.size % I4_GROUP != 0:
        raise SystemExit(f"quantise_i4: {rows}x{cols} is not divisible by group {I4_GROUP}")
    scales: list[float] = []
    codes: list[int] = []
    for start in range(0, flat.size, I4_GROUP):
        segment = flat[start:start + I4_GROUP]
        peak = float(np.max(np.abs(segment)))
        scale = np.float32(peak / 7.0) if peak > 0.0 else np.float32(1.0)
        scales.append(float(scale))
        q = np.clip(np.rint(segment / scale) + I4_OFFSET, 0, 15).astype(np.uint8)
        codes.extend(int(value) for value in q)
    packed = bytes((codes[index] & 0x0F) | ((codes[index + 1] & 0x0F) << 4)
                   for index in range(0, len(codes), 2))
    decoded: list[float] = []
    for group_index, scale in enumerate(scales):
        for code in codes[group_index * I4_GROUP:(group_index + 1) * I4_GROUP]:
            decoded.append((code - I4_OFFSET) * scale)
    return packed, scales, decoded


def _i4_prompt_logits(source: "fixture", quantised: dict[str, list[float]]) -> list[float]:
    """Float32 reference for the tiny decoder using the INT4-decoded block weights."""
    import numpy as np

    positions = source.integer("positions")
    hidden = source.integer("hidden_size")
    layers = source.integer("num_hidden_layers")
    heads = source.integer("num_attention_heads")
    kv_heads = source.integer("num_key_value_heads")
    head_dim = source.integer("head_dim")
    intermediate = source.integer("intermediate_size")
    vocabulary = source.integer("vocab_size")
    epsilon = np.float32(source.real("rms_norm_eps"))

    def matrix(name: str, rows: int, cols: int) -> np.ndarray:
        if name in quantised:
            values = quantised[name]
        else:
            values = source.floats(name)
        return np.asarray(values, dtype=np.float32).reshape(rows, cols)

    def gain(name: str) -> np.ndarray:
        values = source.floats(name)
        return np.asarray(values, dtype=np.float32).reshape(-1)

    def rms_norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        mean = np.mean(x * x, axis=-1, keepdims=True) + epsilon
        return x * (np.float32(1.0) / np.sqrt(mean)).astype(np.float32) * weight

    def rope(x: np.ndarray, cosine: np.ndarray, sine: np.ndarray) -> np.ndarray:
        half = x.shape[-1] // 2
        low, high = x[..., :half], x[..., half:]
        cos_low, cos_high = cosine[..., :half], cosine[..., half:]
        sin_low, sin_high = sine[..., :half], sine[..., half:]
        return np.concatenate([low * cos_low - high * sin_low,
                               high * cos_high + low * sin_high], axis=-1)

    token_ids = source.ints("tokens")[:positions]
    x = matrix("model.embed_tokens.weight", vocabulary, hidden)[token_ids]
    cosine = np.asarray(source.floats("freqs_cos"), dtype=np.float32).reshape(positions, head_dim)
    sine = np.asarray(source.floats("freqs_sin"), dtype=np.float32).reshape(positions, head_dim)
    scale = np.float32(1.0) / np.sqrt(np.float32(head_dim))
    mask = np.triu(np.ones((positions, positions), dtype=np.float32), k=1)

    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        normed = rms_norm(x, gain(prefix + "input_layernorm.weight"))
        q = (normed @ matrix(prefix + "self_attn.q_proj.weight", heads * head_dim, hidden).T)
        k = (normed @ matrix(prefix + "self_attn.k_proj.weight", kv_heads * head_dim, hidden).T)
        v = (normed @ matrix(prefix + "self_attn.v_proj.weight", kv_heads * head_dim, hidden).T)
        q = q.reshape(positions, heads, head_dim)
        k = k.reshape(positions, kv_heads, head_dim)
        v = v.reshape(positions, kv_heads, head_dim)
        q = rope(rms_norm(q, gain(prefix + "self_attn.q_norm.weight")),
                 cosine[:, None, :], sine[:, None, :])
        k = rope(rms_norm(k, gain(prefix + "self_attn.k_norm.weight")),
                 cosine[:, None, :], sine[:, None, :])
        if heads != kv_heads:
            repeat = heads // kv_heads
            k = np.repeat(k, repeat, axis=1)
            v = np.repeat(v, repeat, axis=1)
        qh = np.transpose(q, (1, 0, 2))
        kh = np.transpose(k, (1, 0, 2))
        vh = np.transpose(v, (1, 0, 2))
        scores = np.einsum("htd,hsd->hts", qh, kh).astype(np.float32) * scale
        scores = scores - mask * np.float32(1e30)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities = probabilities / probabilities.sum(axis=-1, keepdims=True)
        attended = np.einsum("hts,hsd->htd", probabilities.astype(np.float32), vh)
        context = np.transpose(attended, (1, 0, 2)).reshape(positions, hidden)
        residual = x + (context @ matrix(prefix + "self_attn.o_proj.weight", hidden, hidden).T)
        post = rms_norm(residual, gain(prefix + "post_attention_layernorm.weight"))
        gate = post @ matrix(prefix + "mlp.gate_proj.weight", intermediate, hidden).T
        up = post @ matrix(prefix + "mlp.up_proj.weight", intermediate, hidden).T
        activated = (gate / (np.float32(1.0) + np.exp(-gate))).astype(np.float32) * up
        x = residual + (activated @ matrix(prefix + "mlp.down_proj.weight", hidden, intermediate).T)
    final = rms_norm(x, gain("model.norm.weight"))
    logits = final @ matrix("lm_head.weight", vocabulary, hidden).T
    return [float(value) for value in logits.reshape(-1)]


class fixture:
    """The committed tiny model: config, manifest and bytes, read the way the host test reads
    them.

    已提交的微型模型：配置、清单与字节，按宿主用例的读法读。"""

    def __init__(self, directory: pathlib.Path):
        self.settings = {}
        for line in (directory / "config.txt").read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                self.settings[key] = value
        self.arrays = {}
        for line in (directory / "manifest.tsv").read_text().splitlines():
            if not line.strip():
                continue
            name, kind, rows, cols, offset, dtype = line.split()
            # The manifest names `logits` twice -- the block's own dump and the model's final
            # output. The last one wins, exactly as the host fixture map does, so the two
            # readers agree on which array "logits" means.
            #
            # 清单里 `logits` 出现两次——一次是块的转储、一次是模型最终输出。后者覆盖前者，
            # 与宿主夹具的映射行为一致，于是两个读取器对"logits"指哪一块有同一个答案。
            self.arrays[name] = (kind, int(rows), int(cols), int(offset), dtype)
        self.bytes = (directory / "fixture.bin").read_bytes()

    def integer(self, key: str) -> int:
        return int(self.settings[key])

    def real(self, key: str) -> float:
        return float(self.settings[key])

    def floats(self, name: str) -> list:
        _, rows, cols, offset, dtype = self.arrays[name]
        if dtype != "f32":
            raise SystemExit(f"emit_minimind_blob: {name} is {dtype}, not f32")
        count = rows * cols
        return list(struct.unpack("<%df" % count, self.bytes[offset:offset + (4 * count)]))

    def ints(self, name: str) -> list:
        _, rows, cols, offset, dtype = self.arrays[name]
        if dtype != "i32":
            raise SystemExit(f"emit_minimind_blob: {name} is {dtype}, not i32")
        count = rows * cols
        return list(struct.unpack("<%di" % count, self.bytes[offset:offset + (4 * count)]))

    def dims(self, name: str) -> list:
        _, rows, cols, _, _ = self.arrays[name]
        return [rows, cols]

    def gain_dims(self, name: str) -> list:
        """A normalisation gain is **rank-1** and `rms_norm` refuses anything else.

        The manifest stores it as `1 x cols` because every array in the fixture is a matrix;
        declaring it in the blob the way the manifest spells it is what failed first, with
        `INFR_ERR_INVALID_ARGUMENT` at the first `rms_norm` node.

        归一化的增益是 **rank-1**，`rms_norm` 不接受别的。清单按 `1 x cols` 存它，因为夹具里
        每个数组都是矩阵；照清单的写法声明进 blob，正是第一次失败的原因——第一个 `rms_norm`
        节点就返回 `INFR_ERR_INVALID_ARGUMENT`。
        """
        _, rows, cols, _, _ = self.arrays[name]
        if rows != 1:
            raise SystemExit(f"emit_minimind_blob: {name} is {rows} rows, not a gain")
        return [cols]


def build(out_dir: pathlib.Path, decode_steps: int = 0, int4: bool = False):
    """Emit a blob and its expectation. `decode_steps == 0` is the prompt pass; otherwise the blob
    is that many **decode steps**, one token each, over a persistent key/value cache.  With
    `int4=True` the seven block matrices per layer are packed four-bit weights decoded by
    `dequantize_i4` nodes, and the expectation is recomputed from those decoded weights.

    Emit 一张 blob 与它的期望值。`decode_steps == 0` 是整段提示；否则这张 blob 是那么多**步解码**，
    每步一个词，走一份持久的键/值缓存。`int4=True` 时每层七个块矩阵是四比特打包权重、由
    `dequantize_i4` 节点解码，期望值用解码后的权重重算。"""
    source = fixture(SOURCE)
    positions = source.integer("positions")
    hidden = source.integer("hidden_size")
    layers = source.integer("num_hidden_layers")
    heads = source.integer("num_attention_heads")
    kv_heads = source.integer("num_key_value_heads")
    head_dim = source.integer("head_dim")
    intermediate = source.integer("intermediate_size")
    vocabulary = source.integer("vocab_size")

    attention_scale = f32(1.0 / f32(math.sqrt(f32(head_dim))))
    epsilon_bits = scale_bits(source.real("rms_norm_eps"))
    # The block's token count: six for the prompt pass, one for a decode step. Everything inside
    # `block()` that carries a token axis reads this, so the two shapes cannot disagree about it.
    #
    # 块的词数：整段取六、解码一步取一。`block()` 里凡是带词轴的都读它，于是两种形状不可能在
    # 这件事上分歧。
    axis_tokens = positions if decode_steps == 0 else 1

    specs = [
        ("emb_tok", [vocabulary, hidden], payload(source.floats("model.embed_tokens.weight")),
         blobfmt.DTYPE_F32, None),
        ("lm_head", [vocabulary, hidden], payload(source.floats("lm_head.weight")),
         blobfmt.DTYPE_F32, None),
        ("norm_w", source.gain_dims("model.norm.weight"),
         payload(source.floats("model.norm.weight")), blobfmt.DTYPE_F32, None),
        ("cos", source.dims("freqs_cos"), payload(source.floats("freqs_cos")), blobfmt.DTYPE_F32,
         None),
        ("sin", source.dims("freqs_sin"), payload(source.floats("freqs_sin")), blobfmt.DTYPE_F32,
         None),
        # The copy that carries the activation: `mul(gate, ones)` with `act = silu`. Its shape
        # follows the block's token count -- an unused constant is flash that says nothing.
        #
        # 那个用来挂激活的拷贝：`mul(gate, ones)` 加 `act = silu`。它的形状随块的词数——用不上的
        # 常量是笔下无话的 flash。
        ("ones", [axis_tokens, intermediate], payload([1.0] * (axis_tokens * intermediate)),
         blobfmt.DTYPE_F32, None),
    ]
    # The int32 index list: one slot of six tokens for the prompt pass, one slot per step for a
    # decode blob -- a blob is one call, and a step's token is a constant of that call.
    #
    # int32 下标表：整段是一个六词槽，解码 blob 是每步一个槽——一张 blob 就是一次调用，而一步的词是
    # 那次调用的常量。
    if decode_steps == 0:
        specs.append(("tok", [positions], b"".join(struct.pack("<i", value) for value in
                                                   source.ints("tokens")), blobfmt.DTYPE_I32, None))
    else:
        for step in range(decode_steps):
            specs.append((f"tok{step}", [1], struct.pack("<i", source.ints("tokens")[step]),
                          blobfmt.DTYPE_I32, None))

    nodes = []

    def constant(name: str, dims, values) -> str:
        specs.append((name, dims, payload(values), blobfmt.DTYPE_F32, None))
        return name

    def runtime(name: str, dims) -> str:
        specs.append((name, dims, b"", blobfmt.DTYPE_F32, None))
        return name

    def add(op: str, inputs, output: str, p=(0, 0, 0, 0), act: str = "none"):
        nodes.append({"op": op, "inputs": list(inputs), "outputs": [output], "p": tuple(p),
                      **({"act": act} if act != "none" else {})})

    # Every weight, loaded once and shared by every step: a decode blob names the same constants a
    # prompt blob does, because it is the same model.
    #
    # 所有权重只装一次、被每一步共用：解码 blob 点名的常量与整段 blob 完全相同，因为是同一个模型。
    quantised_i4: dict[str, list[float]] = {}
    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        for name, short in (("input_layernorm.weight", f"w_in{layer}"),
                            ("self_attn.q_proj.weight", f"w_q{layer}"),
                            ("self_attn.k_proj.weight", f"w_k{layer}"),
                            ("self_attn.v_proj.weight", f"w_v{layer}"),
                            ("self_attn.o_proj.weight", f"w_o{layer}"),
                            ("self_attn.q_norm.weight", f"w_qn{layer}"),
                            ("self_attn.k_norm.weight", f"w_kn{layer}"),
                            ("post_attention_layernorm.weight", f"w_po{layer}"),
                            ("mlp.gate_proj.weight", f"w_g{layer}"),
                            ("mlp.up_proj.weight", f"w_u{layer}"),
                            ("mlp.down_proj.weight", f"w_d{layer}")):
            full = prefix + name
            if int4 and name in I4_WEIGHTS:
                rows, cols = source.dims(full)
                packed, scales, decoded = quantise_i4(source.floats(full), rows, cols)
                specs.append((f"{short}_q", [len(packed)], packed, blobfmt.DTYPE_I8,
                              {"kind": "group", "scale": 0.0, "zero_point": 0}, 0))
                specs.append((f"{short}_s", [len(scales)], payload(scales), blobfmt.DTYPE_F32, None,
                              0))
                runtime(short, [rows, cols])
                add("dequantize_i4", [f"{short}_q", f"{short}_s"], short)
                quantised_i4[full] = decoded
            else:
                constant(short, source.gain_dims(full) if full.endswith("norm.weight") else
                         source.dims(full), source.floats(full))

    head_perm = swap_first_two(3)

    def block(tag: str, hidden_in: str, step) -> str:
        """One transformer block, in either of the two shapes a decoder runs in.

        `step is None` is the prompt pass: causal attention over every token. Otherwise it is **one
        decode step at `step`** -- a single token, rotated from that row of the tables, appended to
        the layer's persistent key/value cache, attending over `0..step`.

        One function rather than two because the two shapes differ in exactly three places: the
        token count, the RoPE row, and which attention node runs. A copy would be a second place for
        the block's order to drift, and the order is the whole reason a wrong-but-plausible model is
        possible.

        一个 transformer 块，按解码器实际运行的两种形状之一展开：`step is None` 是整段提示（对每个
        词做因果注意力）；否则是**第 `step` 步解码**——一个词、从表的那一行开始旋转、追加进该层的
        持久键/值缓存，然后在 `0..step` 上做注意力。

        写成一个函数而不是两个，是因为两种形状只差三处：词数、RoPE 行、跑哪个注意力节点。拷贝一份
        就是给块的顺序多留一个会漂的地方，而那个顺序正是"错了也显得合理"的来源。"""
        layer = int(tag[0])
        suffix = tag if step is None else f"{tag}s{step}"
        axis = axis_tokens
        normed = runtime("nrm" + suffix, [axis, hidden])
        add("rms_norm", [hidden_in, f"w_in{layer}"], normed, (epsilon_bits, 0, 0, 0))
        # The projection is declared as the orientation the head-dimension normalisation reads:
        # same elements, different rank. This is G-280's claim in the flesh.
        #
        # 投影声明成头维归一化要读的朝向：同样的元素、不同的 rank。这就是 G-280 的主张落地的样子。
        shape_q = [axis, heads, head_dim]
        shape_kv = [axis, kv_heads, head_dim]
        q = runtime("q" + suffix, shape_q)
        k = runtime("k" + suffix, shape_kv)
        v = runtime("v" + suffix, shape_kv)
        for name, slot in (("q_proj", q), ("k_proj", k), ("v_proj", v)):
            add("fc", [normed, f"w_{name[0]}{layer}"], slot, (0, 0, 0, 0))
        # The head norms are applied **before** RoPE in this model and their weight is per
        # head-dimension element, which is why the slots above are rank-3.
        #
        # 头维归一化在本模型里于 RoPE **之前**，其权重按头维元素给——上面那些槽是 rank-3 的原因。
        q_normed = runtime("qn" + suffix, shape_q)
        k_normed = runtime("kn" + suffix, shape_kv)
        add("rms_norm", [q, f"w_qn{layer}"], q_normed, (epsilon_bits, 0, 0, 0))
        add("rms_norm", [k, f"w_kn{layer}"], k_normed, (epsilon_bits, 0, 0, 0))
        row = 0 if step is None else step
        q_rotated = runtime("qr" + suffix, shape_q)
        k_rotated = runtime("kr" + suffix, shape_kv)
        add("rope", [q_normed, "cos", "sin"], q_rotated, (axis, row, 0, 0))
        add("rope", [k_normed, "cos", "sin"], k_rotated, (axis, row, 0, 0))
        # Attention reads `[heads, tokens, dim]`, so the three operands are permuted. `v` is
        # permuted too: its layout goes into a key/value cache, and a cache built from the wrong
        # orientation is a defect that only shows up at the second token.
        #
        # 注意力按 `[头, 词, 维]` 读，所以三个操作数都要置换。`v` 也要：它的朝向会被写进键/值缓存，
        # 而用错朝向建起来的缓存，只有到第二个词才显形。
        q_heads = runtime("qh" + suffix, [heads, axis, head_dim])
        k_heads = runtime("kh" + suffix, [kv_heads, axis, head_dim])
        v_heads = runtime("vh" + suffix, [kv_heads, axis, head_dim])
        add("transpose", [q_rotated], q_heads, (3, head_perm, 0, 0))
        add("transpose", [k_rotated], k_heads, (3, head_perm, 0, 0))
        add("transpose", [v], v_heads, (3, head_perm, 0, 0))
        attended = runtime("at" + suffix, [heads, axis, head_dim])
        if step is None:
            add("attention", [q_heads, k_heads, v_heads], attended,
                (heads, scale_bits(attention_scale), 1, 0))
        else:
            add("attention_cache", [q_heads, k_heads, v_heads, f"ck{layer}", f"cv{layer}"],
                attended, (heads, step, scale_bits(attention_scale), 0))
        context = runtime("ctx" + suffix, [axis, heads, head_dim])
        add("transpose", [attended], context, (3, head_perm, 0, 0))
        # `fc` derives its row count from the operands, so a rank-3 input of the right size is the
        # same thing to it as a rank-2 one. That is the second half of G-280.
        #
        # `fc` 的行数由操作数推出，所以元素数正确的 rank-3 输入与 rank-2 对它是同一件事。这是
        # G-280 的另一半。
        projected = runtime("prj" + suffix, [axis, hidden])
        add("fc", [context, f"w_o{layer}"], projected, (0, 0, 0, 0))
        residual = runtime("res" + suffix, [axis, hidden])
        add("add", [hidden_in, projected], residual, (0, 0, 0, 0))
        post_normed = runtime("pn" + suffix, [axis, hidden])
        add("rms_norm", [residual, f"w_po{layer}"], post_normed, (epsilon_bits, 0, 0, 0))
        gate = runtime("ga" + suffix, [axis, intermediate])
        up = runtime("up" + suffix, [axis, intermediate])
        for name, slot in (("gate_proj", gate), ("up_proj", up)):
            add("fc", [post_normed, f"w_{'g' if name == 'gate_proj' else 'u'}{layer}"], slot,
                (0, 0, 0, 0))
        activated_gate = runtime("sg" + suffix, [axis, intermediate])
        add("mul", [gate, "ones"], activated_gate, (0, 0, 0, 0), act="silu")
        gated = runtime("ac" + suffix, [axis, intermediate])
        add("mul", [activated_gate, up], gated, (0, 0, 0, 0))
        mlp = runtime("mlp" + suffix, [axis, hidden])
        add("fc", [gated, f"w_d{layer}"], mlp, (0, 0, 0, 0))
        out = runtime("h" + suffix, [axis, hidden])
        add("add", [residual, mlp], out, (0, 0, 0, 0))
        return out

    if decode_steps == 0:
        hidden_state = runtime("h_in", [axis_tokens, hidden])
        add("embedding", ["emb_tok", "tok"], hidden_state, (axis_tokens, 0, 0, 0))
        for layer in range(layers):
            hidden_state = block(str(layer), hidden_state, None)
        final_normed = runtime("fin", [axis_tokens, hidden])
        add("rms_norm", [hidden_state, "norm_w"], final_normed, (epsilon_bits, 0, 0, 0))
        # The last node's output is the blob's result, so the logits are the leaf: no gathering
        # `concat` is needed here, unlike the multi-output kvdecode fixture.
        #
        # 最后一个节点的输出就是 blob 的结果，所以 logits 直接是叶子：与多输出的 kvdecode 夹具不同，
        # 这里不需要收拢用的 `concat`。
        leaf = runtime("logits", [axis_tokens, vocabulary])
        add("fc", [final_normed, "lm_head"], leaf, (0, 0, 0, 0))
        expectation = (_i4_prompt_logits(source, quantised_i4) if int4 else
                       source.floats("logits"))
        note = ("the whole decoder is constant, tokens included: this blob is a closed object, and "
                "its single leaf is the [tokens, vocab] logits")
    else:
        # One key/value cache per layer, persistent: the operator writes them, and the graph -- not
        # the caller -- owns them across the steps. A constant cache is refused by both readers,
        # because flashing a buffer an operator writes is not a thing.
        #
        # 每层一份键/值缓存，持久：算子写它们，而跨步持有它们的是**图**而不是调用方。常量缓存被两个
        # 读取器都拒绝，因为把算子要写的缓冲区烧进 flash 不是一件事。
        # Capacity is **exactly** the number of steps, not the model's maximum sequence length:
        # the tightest cache a decoder can run with, so the last step writes the last row. With
        # `positions` rows and three steps the boundary was never touched, and an off-by-one in
        # the append is precisely the defect that only shows up at the boundary.
        #
        # 容量**正好**等于步数，而不是模型的最大序列长度：这是解码器能跑的最紧的缓存，所以最后一步
        # 写的是最后一行。用 `positions` 行配三步，边界从没被碰过——而追加里的差一错误，正是只在
        # 边界显形的那一类。
        for layer in range(layers):
            for name in (f"ck{layer}", f"cv{layer}"):
                specs.append((name, [kv_heads, decode_steps, head_dim], b"", blobfmt.DTYPE_F32, None,
                              blobfmt.SLOT_FLAG_PERSISTENT))
        pieces = []
        for step in range(decode_steps):
            hidden_state = runtime(f"h{step}", [axis_tokens, hidden])
            add("embedding", ["emb_tok", f"tok{step}"], hidden_state, (axis_tokens, 0, 0, 0))
            for layer in range(layers):
                hidden_state = block(str(layer), hidden_state, step)
            final_normed = runtime(f"fin{step}", [axis_tokens, hidden])
            add("rms_norm", [hidden_state, "norm_w"], final_normed, (epsilon_bits, 0, 0, 0))
            piece = runtime(f"lg{step}", [axis_tokens, vocabulary])
            add("fc", [final_normed, "lm_head"], piece, (0, 0, 0, 0))
            pieces.append(piece)
        # One leaf again, gathered by `concat` along the token axis: the blob reports only its last
        # node's outputs, so N steps need one node that names all N rows.
        #
        # 仍然一个叶子，由 `concat` 沿词轴收拢：blob 只报告最后一个节点的输出，所以 N 步需要一个
        # 点名全部 N 行的节点。
        leaf = pieces[0]
        for index in range(1, len(pieces)):
            merged = runtime(f"cat{index}", [index + 1, vocabulary])
            add("concat", [leaf, pieces[index]], merged, (0, 0, 0, 0))
            leaf = merged
        base_expectation = (_i4_prompt_logits(source, quantised_i4) if int4 else
                            source.floats("logits"))
        expectation = base_expectation[:decode_steps * vocabulary]
        note = ("one decode step per token, each rotating from its own row of the tables and "
                "appending to a persistent key/value cache; the leaf is [steps, vocab] and must "
                "equal the prompt pass's first `steps` rows")

    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)
    if len(expectation) != axis_tokens * vocabulary * (1 if decode_steps == 0 else decode_steps):
        raise SystemExit("emit_minimind_blob: the expectation is %d floats, %d expected" %
                         (len(expectation), axis_tokens * vocabulary))

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "graph": ("minimind_i4_decode" if decode_steps else "minimind_i4") if int4 else
                 ("minimind_decode" if decode_steps else "minimind"),
        "blob_version": blobfmt.VERSION_V5,
        "blob_bytes": len(blob),
        "nodes": len(nodes),
        "slots": len(specs),
        "decode_steps": decode_steps,
        "positions": positions,
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate": intermediate,
        "vocab": vocabulary,
        "model_minimind_sha256_16": source.settings.get("model_minimind_sha256_16", ""),
        "note": note,
    }
    if int4:
        manifest.update({
            "weight_format": "int4-group32-offset8-nibbles",
            "group_size": I4_GROUP,
            "offset": I4_OFFSET,
            "quantised_matrices_per_layer": len(I4_WEIGHTS),
            "tolerance_abs": 0.01,
        })
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "expect.f32").write_bytes(payload(expectation))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return blob, expectation, nodes, specs


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, expectation, nodes, specs = build(pathlib.Path(scratch))
        version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V5, f"version {version}"
        assert node_count == len(nodes), f"{node_count} nodes on disk, {len(nodes)} built"
        assert slot_count == len(specs), f"{slot_count} slots on disk, {len(specs)} built"

        source = fixture(SOURCE)
        layers = source.integer("num_hidden_layers")
        # One embedding, twenty-two nodes per block, two at the end. The number is asserted
        # rather than merely reported: a generator that silently dropped the MLP would still
        # produce a blob that runs.
        #
        # 一个嵌入、每块二十二个节点、末尾两个。这个数是断言的而不只是打印的：悄悄漏掉 MLP
        # 的生成器照样能产出一张跑得起来的图。
        assert node_count == 1 + (22 * layers) + 2, f"{node_count} nodes"

        decoded = blobfmt.nodes(blob)
        assert decoded[0][0] == blobfmt.OP["embedding"], "the first node is not the embedding"
        assert decoded[-1][0] == blobfmt.OP["fc"], "the last node is not the head projection"
        assert len(decoded[-1][2]) == 2 and len(decoded[-1][3]) == 1, "the leaf is not fc's"

        by_name = {entry["name"]: entry for entry in slots}
        assert by_name["tok"]["dtype"] == blobfmt.DTYPE_I32, "the token slot is not int32"
        assert by_name["tok"]["byte_len"] == 4 * source.integer("positions"), "token slot width"
        # Exactly one int32 slot: the index channel is the only place this format relaxes.
        # 恰好一个 int32 槽：下标通道是这套格式唯一放宽的地方。
        int32_slots = [entry for entry in slots if entry["dtype"] == blobfmt.DTYPE_I32]
        assert len(int32_slots) == 1, f"{len(int32_slots)} int32 slots"
        # Every rank-3 runtime slot with a head axis is a place G-280 has to hold.
        # 每个带头的 rank-3 运行期槽都是 G-280 必须成立的地方。
        rank3 = [entry["name"] for entry in slots if entry["rank"] == 3]
        assert rank3, "no rank-3 slot: the head-dimension spelling was not used"

        arena = blobfmt.plan_arena(*_counts(blob))

        # And the other shape, from the same builder: three decode steps over a persistent cache.
        # Asserted separately because the two graphs fail differently -- a prompt pass with the
        # wrong attention node still produces six rows, while a decode blob with the wrong cache
        # wiring produces three rows that simply disagree with the prompt pass's.
        #
        # 以及同一个构造器给出的另一种形状：三步解码走一份持久缓存。单独断言，因为两张图的失败
        # 方式不同——整段用错了注意力节点照样产出六行，而缓存接错的解码 blob 照样产出三行、只是
        # 与整段对不上。
        decode_blob, decode_expectation, decode_nodes, decode_specs = build(
            pathlib.Path(scratch) / "decode", decode_steps=3)
        version, node_count_decode, slot_count_decode, decode_slots = blobfmt.walk_slots(decode_blob)
        assert version == blobfmt.VERSION_V5, f"decode version {version}"
        assert node_count_decode == len(decode_nodes) and slot_count_decode == len(decode_specs)
        # Three steps of one embedding plus two blocks plus a final norm and a head, then two
        # `concat`s that gather the three rows into the single leaf.
        #
        # 三步、每步一个嵌入加两个块加一次最终归一化与一次输出投影，然后是两次把三行收进唯一叶子的
        # `concat`。
        per_step = 1 + (22 * layers) + 2
        assert node_count_decode == (per_step * 3) + 2, f"{node_count_decode} decode nodes"
        decoded_decode = blobfmt.nodes(decode_blob)
        cache_nodes = [node for node in decoded_decode if node[0] == blobfmt.OP["attention_cache"]]
        assert len(cache_nodes) == 3 * layers, f"{len(cache_nodes)} cache nodes"
        # The position travels in the record, and it must equal the step: a blob that carried the
        # prompt pass's `position` for every step would attend over a prefix it has not filled.
        #
        # 位置在记录里旅行，而且必须等于步号：给每步都带上整段那个 `position` 的 blob，会在自己还
        # 没填满的前缀上做注意力。
        assert sorted({node[4][1] for node in cache_nodes}) == list(range(3)), "cache positions"
        by_name_decode = {entry["name"]: entry for entry in decode_slots}
        for layer in range(layers):
            for name in (f"ck{layer}", f"cv{layer}"):
                entry = by_name_decode[name]
                assert entry["byte_len"] == 0, f"{name} carries a payload"
                assert entry["quant"]["flags"] & blobfmt.SLOT_FLAG_PERSISTENT, f"{name} not persistent"
                # The tight cache: as many rows as there are steps, so the last step appends to the
                # last row. A cache one row longer would leave the boundary untested.
                #
                # 最紧的缓存：行数等于步数，于是最后一步追加到最后一行。多留一行就等于把边界留在
                # 测试之外。
                assert entry["dims"][1] == 3, f"{name} capacity {entry['dims'][1]}, 3 steps"
        # Three rows of logits, and the caller gets three int32 slots -- one per step.
        #
        # 三行 logits，而调用方拿到三个 int32 槽——每步一个。
        assert len(decode_expectation) == 3 * source.integer("vocab_size"), "decode expectation"
        assert len([e for e in decode_slots if e["dtype"] == blobfmt.DTYPE_I32]) == 3, "step tokens"
        decode_arena = blobfmt.plan_arena(*_counts(decode_blob))
        return blob, expectation, node_count, slot_count, arena, decode_arena, node_count_decode


def _counts(blob: bytes):
    """The two tables `plan_arena` wants, recovered from the blob rather than rebuilt.

    `slot_counts[i]` is slot `i`'s **element count** -- how many floats the lane must hold -- and
    `None` for a constant, whose bytes live in the blob and need no lane at all. Reading them back
    out of the finished blob is deliberate: the plan then describes the file that was written, not
    the Python that wrote it.

    `plan_arena` 要的两张表，从 blob 里回读而不是重建：`slot_counts[i]` 是槽 `i` 的**元素
    数**（这条通道要装多少 float），常量记 `None`——它的字节在 blob 里、根本不需要通道。从
    成品 blob 回读是刻意的：这样"计划"描述的是写出来的那个文件，而不是写它的那段 Python。
    """
    _, _, _, slots = blobfmt.walk_slots(blob)
    slot_counts = []
    for entry in slots:
        if entry["byte_len"] != 0:
            slot_counts.append(None)
            continue
        count = 1
        for axis in entry["dims"][:entry["rank"]]:
            count *= axis
        slot_counts.append(count)
    node_refs = []
    for node in blobfmt.nodes(blob):
        _, _, inputs, outputs, _ = node
        node_refs.append((list(inputs), list(outputs)))
    return slot_counts, node_refs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None,
                        help="where to write; defaults to the prompt-pass fixture, or to the decode "
                             "fixture when --decode-steps is used")
    parser.add_argument("--decode-steps", type=int, default=0,
                        help="emit that many decode steps over a persistent cache instead of the "
                             "prompt pass")
    parser.add_argument("--profile", choices=sorted(SOURCES), default="tiny",
                        help="which fixture to emit a blob from")
    parser.add_argument("--int4", action="store_true",
                        help="pack the per-layer block matrices as group-32 INT4 weights")
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        blob, expectation, node_count, slot_count, arena, decode_arena, decode_nodes = selftest()
        print("minimind selftest: %d B, %d nodes, %d slots, arena %d floats, expectation %d floats"
              % (len(blob), node_count, slot_count, arena, len(expectation)))
        print("minimind decode selftest: %d nodes, arena %d floats" % (decode_nodes, decode_arena))
        return 0
    global SOURCE
    SOURCE = SOURCES[arguments.profile]
    suffix = "" if arguments.profile == "tiny" else arguments.profile
    if arguments.int4:
        base = (ROOT / "test_package" / "resources" / "kat" /
                ("minimind_i4_decode" if arguments.decode_steps else "minimind_i4"))
        default_out = base if not suffix else base.with_name(base.name + "_" + suffix)
    else:
        default_out = (FIXTURE if not suffix else FIXTURE.with_name(FIXTURE.name + "_" + suffix)) \
            if not arguments.decode_steps else \
            (DECODE_FIXTURE if not suffix else DECODE_FIXTURE.with_name(DECODE_FIXTURE.name + "_" + suffix))
    out = arguments.out or str(default_out)
    blob, expectation, nodes, specs = build(pathlib.Path(out), decode_steps=arguments.decode_steps,
                                             int4=arguments.int4)
    print("wrote %s (%d B, %d nodes, %d slots, %d floats of expectation)" %
          (out, len(blob), len(nodes), len(specs), len(expectation)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
