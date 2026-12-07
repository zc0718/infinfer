"""A1 final: the same measurement on **real text**, because random token ids have no margins.

The 512-position run on random ids reported 24 flips for per-channel int8 and 20 for per-tensor -- and
that number is meaningless: a trained language model fed nonsense produces near-uniform rows, so
almost every position is a tie and a flip costs nothing. What the decision needs is the same question
on inputs the model was trained for, where the argmax margin is real.

So this run tokenises real prose (the repository's own documentation, English and Chinese), slices it
into 32-token windows, and reports per-channel vs per-tensor on those.

A1 终版：在**真实文本**上做同一次测量，因为随机 token id 没有余量。

512 个随机位置那次给出 per-channel 24 次翻转、per-tensor 20 次——那个数没有意义：训练过的语言
模型吃到乱码时每行都接近均匀，于是几乎每个位置都是平局，翻掉不花任何代价。决策需要的是同一个问题
在模型被训练过的输入上，那里的 argmax 余量是真的。

所以这次把真实散文（本仓自己的文档，中英各一）tokenise 成 32 token 的窗口，在那些位置上比
per-channel 与 per-tensor。
"""
import glob
import json
import pathlib
import statistics
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, "/tmp")
WEIGHTS = pathlib.Path("/tmp/mm.safetensors")
CONFIG = pathlib.Path("/tmp/mm_config.json")
TOKENIZER = pathlib.Path("/tmp/mm_tokenizer.json")
CORPUS = ["/home/zc/Projects/zc0718/infinfer/README.md",
          "/home/zc/Projects/zc0718/infinfer/docs/sphinx/source/scope.rst",
          "/home/zc/Projects/zc0718/infinfer/workspace/KICKOFF.md",
          "/home/zc/Projects/zc0718/infinfer/docs/sphinx/source/index.rst"]


def load_safetensors(path):
    raw = path.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + header_len])
    data = raw[8 + header_len:]
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = {"F16": np.float16, "F32": np.float32}[info["dtype"]]
        out[name] = np.frombuffer(data[start:end], dtype=dtype).reshape(info["shape"])
    return out


def main():
    cfg = json.loads(CONFIG.read_text())
    w = {k: torch.from_numpy(np.asarray(v, dtype=np.float32))
         for k, v in load_safetensors(WEIGHTS).items()}
    HD, NH, NKV = cfg["head_dim"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    EPS, layers, theta = cfg["rms_norm_eps"], cfg["num_hidden_layers"], cfg["rope_theta"]
    tied = "lm_head.weight" not in w

    def rmsnorm(x, weight):
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight

    def rope(x, positions):
        half = x.shape[-1] // 2
        inv = theta ** (-torch.arange(0, half, dtype=torch.float32) / half)
        ang = positions[:, None].float() * inv[None, :]
        cos = torch.cat([ang.cos(), ang.cos()], dim=-1)[:, None, :]
        sin = torch.cat([ang.sin(), ang.sin()], dim=-1)[:, None, :]
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin

    def forward(weights, ids):
        pos = torch.arange(ids.shape[0])
        x = weights["model.embed_tokens.weight"][ids]
        mask = torch.triu(torch.ones(len(ids), len(ids)), diagonal=1).bool()
        for layer in range(layers):
            p = f"model.layers.{layer}."
            h = rmsnorm(x, weights[p + "input_layernorm.weight"])
            q = (h @ weights[p + "self_attn.q_proj.weight"].T).view(-1, NH, HD)
            k = (h @ weights[p + "self_attn.k_proj.weight"].T).view(-1, NKV, HD)
            v = (h @ weights[p + "self_attn.v_proj.weight"].T).view(-1, NKV, HD)
            q = rope(rmsnorm(q, weights[p + "self_attn.q_norm.weight"]), pos)
            k = rope(rmsnorm(k, weights[p + "self_attn.k_norm.weight"]), pos)
            k = k.repeat_interleave(NH // NKV, dim=1)
            v = v.repeat_interleave(NH // NKV, dim=1)
            out = torch.zeros_like(q)
            for head in range(NH):
                s = q[:, head] @ k[:, head].T / (HD ** 0.5)
                probs = torch.softmax(s.masked_fill(mask, float("-inf")), dim=-1)
                out[:, head] = probs @ v[:, head]
            x = x + out.reshape(len(ids), -1) @ weights[p + "self_attn.o_proj.weight"].T
            post = rmsnorm(x, weights[p + "post_attention_layernorm.weight"])
            gate = post @ weights[p + "mlp.gate_proj.weight"].T
            up = post @ weights[p + "mlp.up_proj.weight"].T
            x = x + (torch.nn.functional.silu(gate) * up) @ weights[p + "mlp.down_proj.weight"].T
        x = rmsnorm(x, weights["model.norm.weight"])
        head_w = weights["model.embed_tokens.weight"] if tied else weights["lm_head.weight"]
        return x @ head_w.T

    tok = Tokenizer.from_file(str(TOKENIZER))
    ids_pool = []
    for path in CORPUS:
        text = pathlib.Path(path).read_text(encoding="utf-8", errors="ignore")[:6000]
        ids_pool.extend(tok.encode(text).ids)
    windows = [torch.tensor(ids_pool[i:i + 32]) for i in range(0, min(len(ids_pool), 32 * 16), 32)]
    windows = [win for win in windows if len(win) == 32]
    print(f"real text: {len(ids_pool)} tokens from {len(CORPUS)} documents -> "
          f"{len(windows)} windows of 32")

    linear = [n for n in w if n.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight",
                                          "o_proj.weight", "gate_proj.weight", "up_proj.weight",
                                          "down_proj.weight", "lm_head.weight"))]

    def per_channel_int8(t):
        scale = t.abs().amax(dim=1, keepdim=True) / 127.0
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        return torch.clamp(torch.round(t / scale), -127, 127) * scale

    def per_tensor_int8(t):
        scale = t.abs().amax() / 127.0
        return torch.clamp(torch.round(t / scale), -127, 127) * scale

    base = [forward(w, ids) for ids in windows]
    print(f"positions: {len(windows) * 32}")

    def measure(label, quant):
        q = {n: (quant(v) if n in linear else v) for n, v in w.items()}
        agree = total = near = 0
        worst = 0.0
        rels, ratios = [], []
        for ids, b in zip(windows, base):
            got = forward(q, ids)
            d = (b - got).abs()
            worst = max(worst, float(d.max()))
            rels.append(float(d.norm() / (b - b.mean()).norm()))
            s = b.sort(dim=-1).values
            margin = s[:, -1] - s[:, -2]
            noise = d.gather(1, b.argmax(-1, keepdim=True)).squeeze(1)
            agree += int((b.argmax(-1) == got.argmax(-1)).sum())
            total += b.shape[0]
            near += int((margin < 2.0 * noise).sum())
            ratios.extend((margin / torch.clamp(noise, min=1e-12)).tolist())
        print(f"  {label:20s} top1 {agree}/{total} ({100.0 * agree / total:.1f}%)  "
              f"max|d| {worst:.3e}  relL2 med {statistics.median(rels):.3e}  "
              f"margin<2x noise {near}/{total}  min ratio {min(ratios):.1f}x")

    print("\n=== weights only -> int8, activations fp32, real text")
    measure("per-channel int8", per_channel_int8)
    measure("per-TENSOR int8", per_tensor_int8)
    return 0


if __name__ == "__main__":
    sys.exit(main())
