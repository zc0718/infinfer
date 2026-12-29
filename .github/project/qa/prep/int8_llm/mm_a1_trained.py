"""A1 (traind weights): how far do a **trained** model's logits move when only its weights go int8?

The earlier measurement (G-409) used the in-tree fixture, whose weights are `seed=11` random
initialisation, so it could only show sensitivity. This one uses the real `gongjy/minimind-3`
checkpoint (Qwen3 architecture, 8 layers, hidden 768, fp16, 31.96M parameters) and asks the question
the decision needs: does a trained transformer keep its answers when the linear weights are quantised
per channel?

Read the numbers comparatively, not absolutely: this forward is a transcription, not the vendor
implementation (no `transformers` here), so "fp32 logits equal the published model" is NOT claimed.
What is claimed is what happens to *the same* forward when the weights change -- and that question
does not depend on the transcription being bit-identical to Qwen3's reference code.

A1（训练权重）：只把**权重**做 int8 时，**训练过的**模型 logits 移多少？

早先那次测量（G-409）用的是树里的夹具，权重是 `seed=11` 的随机初始化，所以只能说明敏感性。这次
用真实的 `gongjy/minimind-3`（Qwen3 架构、8 层、hidden 768、fp16、31.96M 参数），问决策真正需要的
那个问题：训练过的 transformer 在线性权重按通道量化后，还保不保得住它的答案？

数字要**相对**读：这个前向是一份转写，不是厂家的实现（本机没有 `transformers`），所以**不**声称
"fp32 logits 等于公开模型"。声称的是：同一个前向在权重改变时移动了多少——而这个问题不依赖转写与
Qwen3 参考代码逐位相同。
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[5]
MODEL_DIR = ROOT / "workspace" / "qa-tmp" / "int8_llm"
WEIGHTS = MODEL_DIR / "mm.safetensors"
CONFIG = MODEL_DIR / "mm_config.json"


def load_safetensors(path):
    """The format is a length, a JSON header, then raw tensor bytes -- no dependency needed."""
    raw = path.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + header_len])
    data = raw[8 + header_len:]
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = {"F16": np.float16, "F32": np.float32, "BF16": None}[info["dtype"]]
        assert dtype is not None, (name, info["dtype"])
        arr = np.frombuffer(data[start:end], dtype=dtype).reshape(info["shape"])
        out[name] = arr
    return out


def main():
    import torch

    cfg = json.loads(CONFIG.read_text())
    sd = load_safetensors(WEIGHTS)
    w = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in sd.items()}
    print(f"tensors {len(w)}, layers {cfg['num_hidden_layers']}, hidden {cfg['hidden_size']}, "
          f"vocab {cfg['vocab_size']}, head_dim {cfg['head_dim']}")
    tied = "lm_head.weight" not in w
    print("lm_head tied to embedding:", tied)
    print("params (M):", round(sum(v.numel() for v in w.values()) / 1e6, 2))

    H = cfg["hidden_size"]
    HD = cfg["head_dim"]
    NH = cfg["num_attention_heads"]
    NKV = cfg["num_key_value_heads"]
    EPS = cfg["rms_norm_eps"]
    layers = cfg["num_hidden_layers"]

    def rmsnorm(x, weight):
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight

    def rope(x, positions, theta):
        # rotate_half over head_dim, the convention the fixture's forward was validated with
        half = x.shape[-1] // 2
        inv = theta ** (-torch.arange(0, half, dtype=torch.float32, device=x.device) / half)
        ang = positions[:, None].float() * inv[None, :]
        cos = torch.cat([ang.cos(), ang.cos()], dim=-1)[:, None, :]
        sin = torch.cat([ang.sin(), ang.sin()], dim=-1)[:, None, :]
        rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + rot * sin

    def forward(weights):
        ids = TOKENS
        pos = torch.arange(ids.shape[0])
        x = weights["model.embed_tokens.weight"][ids]
        for layer in range(layers):
            p = f"model.layers.{layer}."
            h = rmsnorm(x, weights[p + "input_layernorm.weight"])
            q = (h @ weights[p + "self_attn.q_proj.weight"].T).view(-1, NH, HD)
            k = (h @ weights[p + "self_attn.k_proj.weight"].T).view(-1, NKV, HD)
            v = (h @ weights[p + "self_attn.v_proj.weight"].T).view(-1, NKV, HD)
            q = rmsnorm(q, weights[p + "self_attn.q_norm.weight"])
            k = rmsnorm(k, weights[p + "self_attn.k_norm.weight"])
            q, k = rope(q, pos, cfg["rope_theta"]), rope(k, pos, cfg["rope_theta"])
            k = k.repeat_interleave(NH // NKV, dim=1)
            v = v.repeat_interleave(NH // NKV, dim=1)
            out = torch.zeros_like(q)
            for head in range(NH):
                scores = q[:, head] @ k[:, head].T / (HD ** 0.5)
                mask = torch.triu(torch.ones(len(ids), len(ids)), diagonal=1).bool()
                scores = scores.masked_fill(mask, float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                out[:, head] = probs @ v[:, head]
            attn = out.reshape(len(ids), -1) @ weights[p + "self_attn.o_proj.weight"].T
            x = x + attn
            post = rmsnorm(x, weights[p + "post_attention_layernorm.weight"])
            gate = post @ weights[p + "mlp.gate_proj.weight"].T
            up = post @ weights[p + "mlp.up_proj.weight"].T
            x = x + (torch.nn.functional.silu(gate) * up) @ weights[p + "mlp.down_proj.weight"].T
        x = rmsnorm(x, weights["model.norm.weight"])
        head_w = weights["model.embed_tokens.weight"] if tied else weights["lm_head.weight"]
        return x @ head_w.T

    TOKENS = torch.tensor([1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100], dtype=torch.long)
    base = forward(w)

    linear = [n for n in w if n.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight",
                                          "o_proj.weight", "gate_proj.weight", "up_proj.weight",
                                          "down_proj.weight", "lm_head.weight"))]
    in_block = [n for n in linear if "lm_head" not in n]

    def per_channel_int8(t):
        scale = t.abs().amax(dim=1, keepdim=True) / 127.0
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        return torch.clamp(torch.round(t / scale), -127, 127) * scale

    def per_tensor_int8(t):
        scale = t.abs().amax() / 127.0
        return torch.clamp(torch.round(t / scale), -127, 127) * scale

    def report(label, quant, subset):
        q = {n: (quant(v) if n in subset else v) for n, v in w.items()}
        got = forward(q)
        d = (base - got).abs()
        scale = base - base.mean()
        rel = (d.norm() / scale.norm()).item()
        agree = int((base.argmax(-1) == got.argmax(-1)).sum())
        margins = base.sort(dim=-1).values
        margin = (margins[:, -1] - margins[:, -2])
        print(f"  {label:44s} max {d.max():.4e}  relL2 {rel:.3e}  "
              f"top1 {agree}/{base.shape[0]}  min margin {margin.min():.4f}")
        return agree, base.shape[0]

    print(f"\n=== weights only -> int8, activations stay fp32 (logits range "
          f"{base.min():.3f}..{base.max():.3f})")
    report("per-channel int8, all linear matrices", per_channel_int8, linear)
    report("per-channel int8, the 7 in-block matrices", per_channel_int8, in_block)
    report("per-TENSOR int8, all linear matrices", per_tensor_int8, linear)
    report("per-TENSOR int8, the 7 in-block matrices", per_tensor_int8, in_block)

    fp32_b = sum(w[n].numel() for n in linear) * 4
    pc_b = sum(w[n].numel() + w[n].shape[0] * 4 for n in linear)
    print(f"\n  linear weights: fp32 {fp32_b / 1e6:.2f} MB -> per-channel int8 "
          f"{pc_b / 1e6:.2f} MB ({100.0 * pc_b / fp32_b:.1f}%, {fp32_b / pc_b:.2f}x)")
    print(f"  fp16 checkpoint on disk: {WEIGHTS.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
