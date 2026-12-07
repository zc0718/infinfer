"""A1 on trained weights, widened: 16 sequences x 32 positions, and margin against noise.

The 12-position run was too small to carry a top-1 claim. This one reports, over 512 positions:
top-1 agreement, the abs logit move, rel L2, and -- the number that actually decides -- how often the
argmax margin is smaller than twice the move, i.e. how close the quantisation came to flipping an
answer.

Same caveat as the narrow run: the forward is a transcription (no `transformers` here), so the
absolute logits are not claimed to equal the vendor implementation's. The comparison is between two
runs of the *same* forward, which is what the decision is about.

A1（训练权重）加宽版：16 序列 × 32 位置，并把余量放到噪声旁边。12 个位置撑不起一条 top-1 主张；
这次在 512 个位置上报 top-1 一致率、logit 绝对位移、rel L2，以及真正决定问题的那个数——
argmax 余量小于两倍位移的频率，也就是量化距离翻掉一个答案有多近。

与窄版同样的前提：前向是转写（本机没有 `transformers`），所以不声称绝对 logits 等于厂家实现。
比较的是**同一个前向**的两次运行，而这正是决策要问的事。
"""
import json
import pathlib
import statistics
import sys

import numpy as np
import torch

WEIGHTS = pathlib.Path("/tmp/mm.safetensors")
CONFIG = pathlib.Path("/tmp/mm_config.json")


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
    sd = load_safetensors(WEIGHTS)
    w = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in sd.items()}
    H, HD = cfg["hidden_size"], cfg["head_dim"]
    NH, NKV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    EPS, layers = cfg["rms_norm_eps"], cfg["num_hidden_layers"]
    theta = cfg["rope_theta"]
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

    torch.manual_seed(7)
    seqs = [torch.randint(0, cfg["vocab_size"], (32,)) for _ in range(16)]
    base = [forward(w, ids) for ids in seqs]

    def measure(label, quant):
        q = {n: (quant(v) if n in linear else v) for n, v in w.items()}
        agree = total = near = 0
        worst_move = 0.0
        rels = []
        ratios = []
        for ids, b in zip(seqs, base):
            got = forward(q, ids)
            d = (b - got).abs()
            worst_move = max(worst_move, float(d.max()))
            rels.append(float(d.norm() / (b - b.mean()).norm()))
            b_sorted = b.sort(dim=-1).values
            margin = b_sorted[:, -1] - b_sorted[:, -2]
            noise = d.gather(1, b.argmax(-1, keepdim=True)).squeeze(1)
            agree += int((b.argmax(-1) == got.argmax(-1)).sum())
            total += b.shape[0]
            near += int((margin < 2.0 * noise).sum())
            ratios.extend((margin / torch.clamp(noise, min=1e-12)).tolist())
        print(f"  {label:20s} top1 {agree}/{total}  max|d| {worst_move:.3e}  "
              f"relL2 med {statistics.median(rels):.3e}  "
              f"margin<2x noise {near}/{total}  min ratio {min(ratios):.1f}x")

    print(f"trained checkpoint: {len(w)} tensors, {layers} layers, hidden {H}, vocab "
          f"{cfg['vocab_size']}, lm_head tied {tied}, "
          f"{sum(v.numel() for v in w.values()) / 1e6:.2f}M params")
    print(f"positions: {16 * 32}, fp32 logits range {min(float(b.min()) for b in base):.2f}.."
          f"{max(float(b.max()) for b in base):.2f}")
    print("\n=== weights only -> int8, activations fp32")
    measure("per-channel int8", per_channel_int8)
    measure("per-TENSOR int8", per_tensor_int8)

    fp32_b = sum(w[n].numel() for n in linear) * 4
    pc_b = sum(w[n].numel() + w[n].shape[0] * 4 for n in linear)
    print(f"\n  linear weights fp32 {fp32_b / 1e6:.1f} MB -> per-channel int8 {pc_b / 1e6:.1f} MB "
          f"({100.0 * pc_b / fp32_b:.1f}%, {fp32_b / pc_b:.2f}x); embedding stays out (tied)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
