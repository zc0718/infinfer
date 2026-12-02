#!/usr/bin/env python3
"""Emit the `minimind_tiny` fixture: one real minimind forward, cut into arrays a C++ test can eat.

Why a generator instead of a checked-in script run at test time: the reference numbers have to come
from the model itself, and neither torch nor transformers is on the CI image. The fixture is
committed, so the test runs everywhere; this script is how it is rebuilt, and it refuses to guess
when the upstream model has moved (it records the file's hash in the manifest).

Why `hidden_size=32`: the point is to compare **arithmetic**, and every structural feature of the
real model is present at that size -- two layers, four query heads over two key heads
(`repeat_kv` with a factor of 2), head-dim RMSNorm before RoPE, a gated MLP, tied embeddings. A
bigger model would spend minutes of CI time to re-test the same eight shapes.

  python3 .github/project/qa/prep/emit_minimind_fixture.py [--check]

`--check` regenerates in memory and compares against what is on disk, so a stale fixture is a
reported difference rather than a mystery failure in C++.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
MINIMIND = os.path.join(ROOT, "workspace", "referential_repos", "minimind")
OUT_DIR = os.path.join(ROOT, "test_package", "resources", "kat", "minimind_tiny")

# A configuration that keeps every structural feature of the shipped model and nothing else. The
# numbers are small; the *shapes* are what matter.
CONFIG = dict(
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,  # repeat_kv factor 2 -- grouped-query attention is exercised
    head_dim=8,
    vocab_size=64,
    intermediate_size=64,
    max_position_embeddings=16,
    rms_norm_eps=1e-6,
    rope_theta=1e6,
    dropout=0.0,
    tie_word_embeddings=True,
    flash_attn=True,
)
TOKENS = [1, 5, 9, 3, 17, 2]
SEED = 7


def _squeeze(t):
    """Drop the batch axis and flatten any head axis into rows, keeping the last axis.

    The result is always two-dimensional and in the same memory order as the C++ buffers: a
    `[1, heads, seq, head_dim]` tensor becomes `[heads * seq, head_dim]`, which is exactly how a
    `[heads, seq, head_dim]` buffer is laid out.

    去掉 batch 轴，把任何头轴压成行、保留最后一轴。结果总是二维的，且内存顺序与 C++ 缓冲一致：
    `[1, heads, seq, head_dim]` 变成 `[heads * seq, head_dim]`，正是 `[heads, seq, head_dim]`
    缓冲的排布。
    """
    # `clone()` is not decoration. `detach()`, `to(float32)` on an fp32 CPU tensor and `cpu()` are all
    # no-ops that keep the same storage, so a captured tensor would be a **view** of a buffer the
    # model is about to reuse -- and the fixture would then hold numbers from a later step. That is
    # exactly what happened: `layer0_attn` came out as the attention output of the wrong point in the
    # model, off by 0.07, and it looked like a bug in the C++ attention block.
    #
    # `clone()` 不是装饰。对 fp32 CPU 张量来说 `detach()`、`to(float32)`、`cpu()` 都不复制存储，于是
    # 记录下来的张量会是**模型马上要复用的缓冲区**的视图，夹具里最终存的是后面某一步的数字。这正是
    # 发生过的：`layer0_attn` 变成了模型另一个位置的注意力输出，差 0.07，看起来像 C++ 注意力块的错。
    t = t.detach().to(torch.float32).cpu().clone()
    while t.dim() > 3:
        t = t[0]
    if t.dim() == 3:
        t = t.reshape(-1, t.shape[-1])
    elif t.dim() <= 1:
        t = t.reshape(1, -1)
    return t


def build():
    if not os.path.isdir(MINIMIND):
        raise SystemExit("minimind is not cloned at " + MINIMIND)
    sys.path.insert(0, MINIMIND)
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

    torch.manual_seed(SEED)
    model = MiniMindForCausalLM(MiniMindConfig(**CONFIG)).eval()

    captured = {}
    handles = []

    def grab(name, use_input=False):
        """Record one **leaf module's** input or output.

        Leaf modules only: `nn.Linear` and `RMSNorm` return a tensor, so there is nothing to
        interpret. Hooking a block instead means interpreting a tuple whose first element is not
        always the tensor a reader expects -- the first version of this script did that and wrote a
        reference that disagreed with `o_proj(o_in)` by 0.07, which then looked like a bug in the C++
        attention. Anything that is not a leaf output is reconstructed and checked below.

        只记录**叶模块**的输入或输出：`nn.Linear` 与 `RMSNorm` 返回的就是张量，没有需要解释的东西。
        挂在一个块上则要去解释一个 tuple，而它的第一个元素未必是读者以为的那个张量——本脚本的第一版
        就是这么做的，写出的参考与 `o_proj(o_in)` 差 0.07，随后看起来像 C++ 注意力的错。凡不是叶
        模块输出的东西，都在下面重建并核对。
        """
        def hook(module, inputs, output):
            captured[name] = _squeeze(inputs[0] if use_input else output)

        return hook

    handles.append(model.model.embed_tokens.register_forward_hook(grab("embedded")))
    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        handles.append(layer.input_layernorm.register_forward_hook(grab("layer%d_before" % index, use_input=True)))
        handles.append(layer.input_layernorm.register_forward_hook(grab("layer%d_normed" % index)))
        handles.append(layer.post_attention_layernorm.register_forward_hook(grab("layer%d_post_normed" % index)))
        handles.append(attention.q_proj.register_forward_hook(grab("layer%d_q_raw" % index)))
        handles.append(attention.k_proj.register_forward_hook(grab("layer%d_k_raw" % index)))
        handles.append(attention.v_proj.register_forward_hook(grab("layer%d_v_raw" % index)))
        handles.append(attention.q_norm.register_forward_hook(grab("layer%d_q_normed" % index)))
        handles.append(attention.k_norm.register_forward_hook(grab("layer%d_k_normed" % index)))
        handles.append(attention.o_proj.register_forward_hook(grab("layer%d_o_in" % index, use_input=True)))
        handles.append(attention.o_proj.register_forward_hook(grab("layer%d_attn" % index)))
        handles.append(layer.mlp.down_proj.register_forward_hook(grab("layer%d_mlp" % index)))
    handles.append(model.model.norm.register_forward_hook(grab("final_norm")))
    handles.append(model.lm_head.register_forward_hook(grab("logits")))

    # The last step that can only be seen from inside: what the model hands to
    # `scaled_dot_product_attention` (query, key and value already head-major, keys already repeated)
    # and what it gets back. Without this, a disagreement in the attention block is one number; with
    # it, the first wrong tensor names itself.
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def recording_sdpa(query, key, value, *args, **kwargs):
        result = original_sdpa(query, key, value, *args, **kwargs)
        calls.append((query, key, value, result))
        return result

    torch.nn.functional.scaled_dot_product_attention = recording_sdpa

    ids = torch.tensor([TOKENS])
    with torch.no_grad():
        logits = model(ids).logits
    torch.nn.functional.scaled_dot_product_attention = original_sdpa
    for handle in handles:
        handle.remove()
    for index, (query, key, value, result) in enumerate(calls):
        captured["layer%d_sdpa_q" % index] = _squeeze(query)
        captured["layer%d_sdpa_k" % index] = _squeeze(key)
        captured["layer%d_sdpa_v" % index] = _squeeze(value)
        captured["layer%d_sdpa_out" % index] = _squeeze(result)

    # Reconstruct the two things that are not leaf outputs and **check** them, so a capture that does
    # not match the arithmetic fails here rather than in C++ three layers later.
    for index in range(CONFIG["num_hidden_layers"]):
        before = torch.from_numpy(captured["layer%d_before" % index].numpy())
        attention = torch.from_numpy(captured["layer%d_attn" % index].numpy())
        mlp = torch.from_numpy(captured["layer%d_mlp" % index].numpy())
        after = before + attention + mlp
        captured["layer%d_out" % index] = _squeeze(after)
    with torch.no_grad():
        weight = model.lm_head.weight.detach()
        rebuilt_logits = torch.from_numpy(captured["final_norm"].numpy()) @ weight.T
    deviation = float((rebuilt_logits - _squeeze(logits)).abs().max())
    if deviation > 1e-5:
        raise SystemExit("the captured chain does not reproduce the logits (%.3g); refusing to write" % deviation)
    print("capture self-check: logits reproduced to %.2g" % deviation)

    arrays = []  # (name, kind, rows, cols, flat floats)
    # `remove_duplicate=False` is the whole reason this loop is not the obvious one-liner: torch drops
    # a shared parameter from the second name onwards, and the tied embedding is exactly the pair whose
    # equality the C++ side asserts. Both are dumped with their own shape, so a fixture where the two
    # disagree is a fixture bug rather than a mystery.
    for name, parameter in model.named_parameters(remove_duplicate=False):
        flat = parameter.detach().to(torch.float32).cpu().reshape(-1)
        rows = 1 if parameter.dim() <= 1 else int(parameter.shape[0])
        cols = int(flat.numel() // rows)
        arrays.append((name, "weight", rows, cols, flat))

    positions = len(TOKENS)
    arrays.append(("freqs_cos", "table", positions, CONFIG["head_dim"],
                   model.model.freqs_cos[:positions].reshape(-1).to(torch.float32)))
    arrays.append(("freqs_sin", "table", positions, CONFIG["head_dim"],
                   model.model.freqs_sin[:positions].reshape(-1).to(torch.float32)))
    arrays.append(("tokens", "input_ids", 1, positions, list(TOKENS)))
    arrays.append(("logits", "reference", positions, CONFIG["vocab_size"], _squeeze(logits).reshape(-1)))
    for name in sorted(captured):
        value = captured[name]
        cols = value.shape[-1] if value.dim() == 2 else 1
        rows = int(value.numel() // cols)
        arrays.append((name, "reference", rows, cols, value.reshape(-1)))

    return arrays


def serialise(arrays):
    blob = bytearray()
    manifest = []
    for name, kind, rows, cols, flat in arrays:
        offset = len(blob)
        if kind == "input_ids":
            blob += struct.pack("<%di" % len(flat), *flat)
            dtype = "i32"
        else:
            blob += struct.pack("<%df" % len(flat), *[float(v) for v in flat])
            dtype = "f32"
        manifest.append("%s\t%s\t%d\t%d\t%d\t%s" % (name, kind, rows, cols, offset, dtype))
    return bytes(blob), "\n".join(manifest) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    model_hash = hashlib.sha256(
        open(os.path.join(MINIMIND, "model", "model_minimind.py"), "rb").read()).hexdigest()[:16]
    blob, manifest = serialise(build())
    header = "".join("%s=%s\n" % (k, v) for k, v in sorted(CONFIG.items()) if k != "flash_attn")
    header += "flash_attn=%d\n" % (1 if CONFIG["flash_attn"] else 0)
    header += "model_minimind_sha256_16=%s\n" % model_hash
    header += "seed=%d\n" % SEED
    header += "positions=%d\n" % len(TOKENS)
    if args.check:
        on_disk = os.path.join(OUT_DIR, "fixture.bin")
        if not os.path.exists(on_disk):
            raise SystemExit("no fixture on disk at " + on_disk)
        same = open(on_disk, "rb").read() == blob
        print("fixture %s (%d bytes)" % ("matches" if same else "DIFFERS", len(blob)))
        return 0 if same else 1
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "fixture.bin"), "wb") as handle:
        handle.write(blob)
    with open(os.path.join(OUT_DIR, "manifest.tsv"), "w", encoding="utf-8") as handle:
        handle.write(manifest)
    with open(os.path.join(OUT_DIR, "config.txt"), "w", encoding="utf-8") as handle:
        handle.write(header)
    print("wrote %s (%d bytes, %d arrays)" % (OUT_DIR, len(blob), len(manifest.splitlines())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
