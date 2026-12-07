#!/usr/bin/env python3
"""Emit the **per-channel int8 weight** variant of the `minimind` nano blob, and the reference it
is judged against.

A2 of P4.10 (ruling §4.3 step 1-2). The question this fixture answers is narrow and it is worth
stating narrowly: **can the graph vocabulary say "these weights are per-channel int8 and the
activations are fp32", and do the two readers walk that graph to the numbers the model itself
produces from the quantised weights?** It is not a claim about speed, and it is not a claim about
accuracy on a task -- see `workspace/audit/a1-int8-llm-ruling.md` §4.4.

P4.10 的 A2（裁定包 §4.3 第 1-2 步）。这份夹具回答的问题很窄，窄到值得原样写清楚：**本库的
词汇表能不能说出"这些权重是 per-channel int8、激活是 fp32"，并且两个读取器走同一张图走到模型
自己用（量化后的）权重算出的数上？**它不是关于速度的主张，也不是关于任务精度的主张——见
`workspace/audit/a1-int8-llm-ruling.md` §4.4。

Three things about the spelling:

* **Only the seven in-block matrices are quantised.** `embed_tokens` and `lm_head` stay fp32: the
  model ties them (`tie_word_embeddings=True`), so quantising them would move both ends of the
  network and the fixture would no longer isolate "weights" from "the tokeniser's table".
* **The dequantisation is a graph node, not an option on `fc`.** `dequantize` is a boundary
  operator (ADR-011): int8 in, fp32 out, the record on the integer side. A per-channel record
  carries one scale per **outermost-axis** entry, which for an `[out, in]` matrix is one per output
  row -- exactly the row `fc` reads per call.
* **The reference is computed here, from the quantised weights.** The committed `expect.f32` is
  what the model produces when it is fed the very bytes that go into the blob, so a reader that
  dequantises with the wrong stride, the wrong row, or not at all cannot agree with it by luck.

三处写法：

* **只量化块内 7 个矩阵。** `embed_tokens` 与 `lm_head` 保持 fp32：本模型把两者绑定
  （`tie_word_embeddings=True`），量化它们等于同时挪动网络的两端，夹具也就不再是"权重"这一
  件事的隔离实验。
* **反量化是图上的一个节点，不是 `fc` 的一个选项。** `dequantize` 是边界算子（ADR-011）：
  int8 进、fp32 出、记录在整数那侧。逐通道记录按**最外层轴**每个条目一个 scale，对 `[out,
  in]` 矩阵就是每输出行一个——正是 `fc` 每次调用读的那一行。
* **参考值在这里、用量化后的权重算出来。** 提交的 `expect.f32` 就是模型吃到"进 blob 的那些
  字节"时产出的数，所以按错步长、错行、或根本不反量化的读取器不可能碰巧与它一致。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
SOURCE = ROOT / "test_package" / "resources" / "kat" / "minimind_nano"
TARGET = ROOT / "test_package" / "resources" / "kat" / "minimind_q8"

# The seven in-block matrices. `embed_tokens` and `lm_head` are deliberately absent.
#
# 块内七个矩阵。`embed_tokens` 与 `lm_head` 刻意不在其中。
QUANTISED = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
             "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
             "mlp.down_proj.weight")


def f32(value: float) -> np.float32:
    return np.float32(value)


class fixture:
    """The committed nano model: config, manifest and bytes.

    已提交的 nano 模型：配置、清单与字节。"""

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
            self.arrays[name] = (kind, int(rows), int(cols), int(offset), dtype)
        self.bytes = (directory / "fixture.bin").read_bytes()

    def integer(self, key: str) -> int:
        return int(self.settings[key])

    def real(self, key: str) -> float:
        return float(self.settings[key])

    def floats(self, name: str) -> np.ndarray:
        _, rows, cols, offset, dtype = self.arrays[name]
        if dtype != "f32":
            raise SystemExit(f"emit_minimind_q8_blob: {name} is {dtype}, not f32")
        count = rows * cols
        values = struct.unpack("<%df" % count, self.bytes[offset:offset + (4 * count)])
        return np.array(values, dtype=np.float32).reshape(rows, cols)

    def ints(self, name: str) -> np.ndarray:
        _, rows, cols, offset, dtype = self.arrays[name]
        if dtype != "i32":
            raise SystemExit(f"emit_minimind_q8_blob: {name} is {dtype}, not i32")
        count = rows * cols
        values = struct.unpack("<%di" % count, self.bytes[offset:offset + (4 * count)])
        return np.array(values, dtype=np.int32).reshape(rows, cols)

    def dims(self, name: str):
        _, rows, cols, _, _ = self.arrays[name]
        return [rows, cols]

    def gain_dims(self, name: str):
        _, rows, cols, _, _ = self.arrays[name]
        if rows != 1:
            raise SystemExit(f"emit_minimind_q8_blob: {name} is {rows} rows, not a gain")
        return [cols]


def rms_norm(x: np.ndarray, gain: np.ndarray, epsilon: float) -> np.ndarray:
    """`y = x * rsqrt(mean(x^2) + eps) * gain`, the composition `rms_norm.cpp` spells out.

    `y = x * rsqrt(mean(x^2) + eps) * gain`，即 `rms_norm.cpp` 展开的那个组合。"""
    mean = np.mean(x * x, axis=-1, keepdims=True) + np.float32(epsilon)
    return x * (np.float32(1.0) / np.sqrt(mean)).astype(np.float32) * gain


def rope(x: np.ndarray, cosine: np.ndarray, sine: np.ndarray) -> np.ndarray:
    """Half convention: `lo' = lo*cos_lo - hi*sin_lo`, `hi' = hi*cos_hi + lo*sin_hi`.

    半区约定：`lo' = lo*cos_lo - hi*sin_lo`、`hi' = hi*cos_hi + lo*sin_hi`。"""
    half = x.shape[-1] // 2
    low, high = x[..., :half], x[..., half:]
    cos_low, cos_high = cosine[..., :half], cosine[..., half:]
    sin_low, sin_high = sine[..., :half], sine[..., half:]
    return np.concatenate([low * cos_low - high * sin_low, high * cos_high + low * sin_high],
                          axis=-1)


def forward(source: "fixture", weights: dict) -> np.ndarray:
    """The whole nano decoder, transcribed from the graph the emitter builds.

    Written against the graph rather than against `model_minimind.py` on purpose: the reference has
    to be what *this blob* computes, and the transcription is checked by `--check` against the
    committed `logits` (which came from the model itself).

    整个 nano 解码器，按发射器建出的那张图转写。刻意对着**图**写而不是对着
    `model_minimind.py`：参考值必须是**这张 blob** 算的东西，而转写本身由 `--check` 拿已提交的
    `logits`（模型自己产出的）校验。"""
    hidden = source.integer("hidden_size")
    heads = source.integer("num_attention_heads")
    kv_heads = source.integer("num_key_value_heads")
    head_dim = source.integer("head_dim")
    epsilon = source.real("rms_norm_eps")
    tokens = source.ints("tokens")[0]
    cosine = source.floats("freqs_cos")
    sine = source.floats("freqs_sin")

    x = weights["model.embed_tokens.weight"][tokens]
    positions = len(tokens)
    # `attention` is causal: row i sees columns 0..i.
    #
    # `attention` 是因果的：第 i 行只看 0..i 列。
    mask = np.triu(np.ones((positions, positions), dtype=np.float32), k=1)
    scale = np.float32(1.0) / np.sqrt(np.float32(head_dim))

    def project(value: np.ndarray, name: str) -> np.ndarray:
        return (value @ weights[name].T).astype(np.float32)

    prefix = "model.layers.0."
    normed = rms_norm(x, weights[prefix + "input_layernorm.weight"], epsilon)
    q = project(normed, prefix + "self_attn.q_proj.weight").reshape(positions, heads, head_dim)
    k = project(normed, prefix + "self_attn.k_proj.weight").reshape(positions, kv_heads, head_dim)
    v = project(normed, prefix + "self_attn.v_proj.weight").reshape(positions, kv_heads, head_dim)
    q = rope(rms_norm(q, weights[prefix + "self_attn.q_norm.weight"], epsilon),
             cosine[:, None, :], sine[:, None, :])
    k = rope(rms_norm(k, weights[prefix + "self_attn.k_norm.weight"], epsilon),
             cosine[:, None, :], sine[:, None, :])
    if heads != kv_heads:
        repeat = heads // kv_heads
        k = np.repeat(k, repeat, axis=1)
        v = np.repeat(v, repeat, axis=1)
    # `[tokens, heads, dim] -> [heads, tokens, dim]`, then one causal softmax per head.
    #
    # `[词, 头, 维] -> [头, 词, 维]`，然后每头一次因果 softmax。
    qh = np.transpose(q, (1, 0, 2))
    kh = np.transpose(k, (1, 0, 2))
    vh = np.transpose(v, (1, 0, 2))
    scores = np.einsum("htd,hsd->hts", qh, kh).astype(np.float32) * scale
    scores = scores - mask * np.float32(1e30)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    attended = np.einsum("hts,hsd->htd", probs.astype(np.float32), vh)
    context = np.transpose(attended, (1, 0, 2)).reshape(positions, hidden)
    residual = x + project(context, prefix + "self_attn.o_proj.weight")
    post = rms_norm(residual, weights[prefix + "post_attention_layernorm.weight"], epsilon)
    gate = project(post, prefix + "mlp.gate_proj.weight")
    up = project(post, prefix + "mlp.up_proj.weight")
    # TFLite's `LOGISTIC`-free spelling of silu: `x * sigmoid(x)`.
    #
    # silu 的写法：`x * sigmoid(x)`。
    activated = (gate / (np.float32(1.0) + np.exp(-gate))).astype(np.float32) * up
    out = residual + project(activated, prefix + "mlp.down_proj.weight")
    final = rms_norm(out, weights["model.norm.weight"], epsilon)
    return project(final, "lm_head.weight")


def quantise_per_channel(matrix: np.ndarray):
    """Symmetric per-channel int8 over the outermost axis; returns (codes, scales).

    Symmetric on purpose: a zero point would have to be carried and matched by the reader, and for
    weights centred on zero it buys nothing (A1 measured per-tensor with a zero point and lost).

    最外层轴上的对称 per-channel int8；返回 (码, scale)。刻意对称：带零点就要被读取器同样携带
    与匹配，而对以零为中心的权重它什么都换不来（A1 量过带零点的 per-tensor，更差）。"""
    peak = np.abs(matrix).max(axis=1, keepdims=True)
    peak = np.where(peak == 0, np.float32(1.0), peak)
    scales = (peak / np.float32(127.0)).astype(np.float32)
    codes = np.clip(np.rint(matrix / scales), -127, 127).astype(np.int8)
    return codes, scales.reshape(-1)


def load_weights(source: "fixture") -> dict:
    names = ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
             "model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight",
             "model.layers.0.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight"]
    names += ["model.layers.0." + name for name in QUANTISED]
    return {name: source.floats(name) for name in names}


def quantised_copy(weights: dict):
    """The fp32 weights that the quantised blob stands for, plus the codes and scales themselves."""
    out = dict(weights)
    codes = {}
    for name in QUANTISED:
        code, scales = quantise_per_channel(weights["model.layers.0." + name])
        codes[name] = (code, scales)
        out["model.layers.0." + name] = (code.astype(np.float32) * scales[:, None]).astype(np.float32)
    return out, codes


def report(source: "fixture", weights: dict, quantised: dict, codes: dict) -> int:
    """Measure the fp32-vs-int8 gap on the fixture's three positions.

    在夹具的三个位置上量 fp32 与 int8 的差。"""
    reference = source.floats("logits")
    exact = forward(source, weights)
    quantised_logits = forward(source, quantised)

    # First: is the transcription itself right? If this line is not ~1e-7 the numbers below mean
    # nothing, so it is a hard failure rather than a report line.
    #
    # 先问：转写本身对不对？这一行不是 ~1e-7，下面的数就没有意义，所以它是硬失败而不是一行报告。
    drift = float(np.abs(exact - reference).max())
    print(f"transcription vs the committed logits: max|d| {drift:.3e}")
    if drift > 1e-5:
        print("FAIL: the transcription does not reproduce the committed reference; fix it first")
        return 1

    delta = np.abs(quantised_logits - exact)
    relative = float(np.linalg.norm(quantised_logits - exact) /
                     np.linalg.norm(exact - exact.mean()))
    print(f"\n=== fp32 weights vs per-channel int8 weights (activations fp32)")
    print(f"  max|d| {delta.max():.3e}   rel L2 (centred) {relative:.3e}")
    top1 = 0
    for row in range(exact.shape[0]):
        a = int(np.argmax(exact[row]))
        b = int(np.argmax(quantised_logits[row]))
        ordered = np.sort(exact[row])
        margin = float(ordered[-1] - ordered[-2])
        noise = float(abs(quantised_logits[row] - exact[row]).max())
        ratio = margin / max(noise, 1e-12)
        top1 += int(a == b)
        print(f"  position {row}: top1 {'same' if a == b else 'FLIPPED'} {a}->{b}  "
              f"margin {margin:.3e}  noise {noise:.3e}  ratio {ratio:.2f}x")
    print(f"  top-1 {top1}/{exact.shape[0]}")

    rows = []
    for name in QUANTISED:
        code, scales = codes[name]
        matrix = weights["model.layers.0." + name]
        rebuilt = code.astype(np.float32) * scales[:, None]
        rows.append((name, float(np.linalg.norm(matrix - rebuilt) / np.linalg.norm(matrix)),
                     float(scales.max()), int(np.abs(code.astype(np.int32)).max())))
    print("\n  matrix                          rel err   max scale  max |code|")
    for name, rel, top, peak in sorted(rows, key=lambda row: -row[1]):
        print(f"  {name:30s} {rel:9.5f} {top:11.5f} {peak:11d}")
    return 0


def build(out_dir: pathlib.Path) -> int:
    """Emit `model.blob` (per-channel int8 weights) and the `expect.f32` it must reproduce."""
    source = fixture(SOURCE)
    weights = load_weights(source)
    quantised, codes = quantised_copy(weights)

    positions = source.integer("positions")
    hidden = source.integer("hidden_size")
    heads = source.integer("num_attention_heads")
    kv_heads = source.integer("num_key_value_heads")
    head_dim = source.integer("head_dim")
    intermediate = source.integer("intermediate_size")
    vocabulary = source.integer("vocab_size")
    epsilon = source.real("rms_norm_eps")
    attention_scale = np.float32(1.0) / np.sqrt(np.float32(head_dim))

    def float_bits(value) -> int:
        return struct.unpack("<I", struct.pack("<f", float(value)))[0]

    def as_bytes(values, dtype) -> bytes:
        """A numpy array as the little-endian bytes the slot carries.

        numpy 数组转成槽携带的小端字节。"""
        if dtype == blobfmt.DTYPE_I8:
            return np.asarray(values, dtype=np.int8).tobytes()
        if dtype == blobfmt.DTYPE_I32:
            return np.asarray(values, dtype="<i4").tobytes()
        return np.asarray(values, dtype="<f4").tobytes()

    epsilon_bits = float_bits(epsilon)
    head_perm = 0
    for axis, value in enumerate([1, 0, 2]):
        head_perm |= value << (3 * axis)

    specs = [
        ("emb_tok", [vocabulary, hidden], as_bytes(weights["model.embed_tokens.weight"], blobfmt.DTYPE_F32),
         blobfmt.DTYPE_F32, None),
        ("lm_head", [vocabulary, hidden], as_bytes(weights["lm_head.weight"], blobfmt.DTYPE_F32),
         blobfmt.DTYPE_F32, None),
        ("norm_w", source.gain_dims("model.norm.weight"),
         as_bytes(weights["model.norm.weight"], blobfmt.DTYPE_F32), blobfmt.DTYPE_F32, None),
        ("cos", source.dims("freqs_cos"), as_bytes(source.floats("freqs_cos"), blobfmt.DTYPE_F32),
         blobfmt.DTYPE_F32, None),
        ("sin", source.dims("freqs_sin"), as_bytes(source.floats("freqs_sin"), blobfmt.DTYPE_F32),
         blobfmt.DTYPE_F32, None),
        ("ones", [positions, intermediate],
         as_bytes(np.ones((positions, intermediate), dtype=np.float32), blobfmt.DTYPE_F32),
         blobfmt.DTYPE_F32, None),
        ("tok", [positions], as_bytes(source.ints("tokens")[0], blobfmt.DTYPE_I32), blobfmt.DTYPE_I32,
         None),
    ]
    nodes = []

    def add(op: str, inputs, output: str, p=(0, 0, 0, 0), act: str = "none"):
        nodes.append({"op": op, "inputs": list(inputs), "outputs": [output], "p": tuple(p),
                      **({"act": act} if act != "none" else {})})

    def constants(name: str, dims, values, dtype=blobfmt.DTYPE_F32, quant=None):
        specs.append((name, dims, as_bytes(values, dtype), dtype, quant))
        return name

    def runtime(name: str, dims, dtype=blobfmt.DTYPE_F32):
        specs.append((name, dims, b"", dtype, None))
        return name

    layer = "model.layers.0."
    for name, short in (("input_layernorm.weight", "w_in"),
                        ("self_attn.q_norm.weight", "w_qn"), ("self_attn.k_norm.weight", "w_kn"),
                        ("post_attention_layernorm.weight", "w_po")):
        constants(short, source.gain_dims(layer + name), weights[layer + name])

    # Every quantised matrix is two slots and two nodes: an int8 constant carrying one scale per
    # output row, and a `dequantize` node that turns it into the fp32 operand `fc` reads. The
    # `dequantize` goes **before** the `fc` that consumes it, so the only thing the reader can do
    # wrong is resolve the per-channel record incorrectly -- which is the thing under test.
    #
    # 每个量化矩阵是"两个槽 + 两个节点"：一个是携带每输出行一个 scale 的 int8 常量，一个是把它
    # 变成 `fc` 所读 fp32 操作数的 `dequantize` 节点。反量化放在消费它的 `fc` **之前**，于是读取
    # 器唯一可能做错的事就是解析逐通道记录——正是被测的那件事。
    matrix_of = {"q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight",
                 "v": "self_attn.v_proj.weight", "o": "self_attn.o_proj.weight",
                 "g": "mlp.gate_proj.weight", "u": "mlp.up_proj.weight",
                 "d": "mlp.down_proj.weight"}
    # `h_in` is the embedding's output, so the embedding node comes first: the graph has to start
    # somewhere and the tokens are a constant, which is what makes the blob a closed object. The
    # seven dequantising nodes follow immediately, before the first `fc` that reads them.
    #
    # `h_in` 是 embedding 的输出，所以 embedding 节点排在最前：图要有个起点，而词是常量——正
    # 是这一点让这份 blob 成为闭合对象。七个反量化节点紧跟其后，在第一个读它们的 `fc` 之前。
    embedded = runtime("h_in", [positions, hidden])
    add("embedding", ["emb_tok", "tok"], embedded, (positions, 0, 0, 0))
    for short, tail in matrix_of.items():
        full = layer + tail
        code, scales = codes[tail]
        dims = source.dims(full)
        constants(f"w_{short}_q", dims, code,
                  blobfmt.DTYPE_I8,
                  {"kind": "channel", "scale": float(scales.max()), "zero_point": 0,
                   "channel_scales": [float(value) for value in scales]})
        runtime(f"w_{short}", dims)
        add("dequantize", [f"w_{short}_q"], f"w_{short}")

    normed = runtime("nrm", [positions, hidden])
    add("rms_norm", [embedded, "w_in"], normed, (epsilon_bits, 0, 0, 0))
    shape_q = [positions, heads, head_dim]
    shape_kv = [positions, kv_heads, head_dim]
    q, k, v = runtime("q", shape_q), runtime("k", shape_kv), runtime("v", shape_kv)
    for short, slot in (("q", q), ("k", k), ("v", v)):
        add("fc", [normed, f"w_{short}"], slot)
    q_normed, k_normed = runtime("qn", shape_q), runtime("kn", shape_kv)
    add("rms_norm", [q, "w_qn"], q_normed, (epsilon_bits, 0, 0, 0))
    add("rms_norm", [k, "w_kn"], k_normed, (epsilon_bits, 0, 0, 0))
    q_rotated, k_rotated = runtime("qr", shape_q), runtime("kr", shape_kv)
    add("rope", [q_normed, "cos", "sin"], q_rotated, (positions, 0, 0, 0))
    add("rope", [k_normed, "cos", "sin"], k_rotated, (positions, 0, 0, 0))
    q_heads, k_heads, v_heads = (runtime("qh", [heads, positions, head_dim]),
                                 runtime("kh", [kv_heads, positions, head_dim]),
                                 runtime("vh", [kv_heads, positions, head_dim]))
    add("transpose", [q_rotated], q_heads, (3, head_perm, 0, 0))
    add("transpose", [k_rotated], k_heads, (3, head_perm, 0, 0))
    add("transpose", [v], v_heads, (3, head_perm, 0, 0))
    attended = runtime("at", [heads, positions, head_dim])
    add("attention", [q_heads, k_heads, v_heads], attended,
        (heads, float_bits(attention_scale), 1, 0))
    context = runtime("ctx", [positions, heads, head_dim])
    add("transpose", [attended], context, (3, head_perm, 0, 0))
    projected = runtime("prj", [positions, hidden])
    add("fc", [context, "w_o"], projected)
    residual = runtime("res", [positions, hidden])
    add("add", ["h_in", projected], residual)
    post = runtime("pn", [positions, hidden])
    add("rms_norm", [residual, "w_po"], post, (epsilon_bits, 0, 0, 0))
    gate = runtime("ga", [positions, intermediate])
    up = runtime("up", [positions, intermediate])
    add("fc", [post, "w_g"], gate)
    add("fc", [post, "w_u"], up)
    activated = runtime("sg", [positions, intermediate])
    add("mul", [gate, "ones"], activated, act="silu")
    gated = runtime("ac", [positions, intermediate])
    add("mul", [activated, up], gated)
    mlp = runtime("mlp", [positions, hidden])
    add("fc", [gated, "w_d"], mlp)
    out = runtime("h", [positions, hidden])
    add("add", [residual, mlp], out)
    final = runtime("fin", [positions, hidden])
    add("rms_norm", [out, "norm_w"], final, (epsilon_bits, 0, 0, 0))
    leaf = runtime("logits", [positions, vocabulary])
    add("fc", [final, "lm_head"], leaf)

    expectation = forward(source, quantised).reshape(-1)
    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "expect.f32").write_bytes(
        b"".join(struct.pack("<f", float(value)) for value in expectation))
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "minimind_q8",
        "blob_version": blobfmt.VERSION_V5,
        "blob_bytes": len(blob),
        "nodes": len(nodes),
        "slots": len(specs),
        "positions": positions,
        "hidden": hidden,
        "layers": 1,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate": intermediate,
        "vocab": vocabulary,
        "quantised": [layer + tail for tail in matrix_of.values()],
        "not_quantised": ["model.embed_tokens.weight", "lm_head.weight"],
        "model_minimind_sha256_16": source.settings.get("model_minimind_sha256_16", ""),
        "note": ("the same decoder as minimind_blob_nano with the seven in-block matrices stored "
                 "as per-channel int8; each one is dequantised by a boundary node before the `fc` "
                 "that reads it, so activations stay fp32 and the expectation is what the model "
                 "produces from the quantised weights"),
    }, indent=2) + "\n")

    reference = source.floats("logits").reshape(-1)
    gap = float(np.abs(expectation - reference).max())
    print(f"emitted {out_dir} : {len(blob)} B, {len(nodes)} nodes, {len(specs)} slots")
    print(f"expect.f32 vs the fp32 blob's logits: max|d| {gap:.3e} "
          f"(this is the fixture's own fp32-vs-int8 gap, not a tolerance)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true",
                        help="print the fp32-vs-int8 gap without writing anything")
    parser.add_argument("--out", type=pathlib.Path, default=TARGET)
    parser.add_argument("--check", action="store_true",
                        help="only verify that the transcription reproduces the committed logits")
    arguments = parser.parse_args()

    source = fixture(SOURCE)
    weights = load_weights(source)
    quantised, codes = quantised_copy(weights)
    if arguments.check:
        exact = forward(source, weights)
        drift = float(np.abs(exact - source.floats("logits")).max())
        print(f"transcription vs the committed logits: max|d| {drift:.3e}")
        return 0 if drift <= 1e-5 else 1
    if arguments.measure:
        return report(source, weights, quantised, codes)
    return build(arguments.out)


if __name__ == "__main__":
    sys.exit(main())
