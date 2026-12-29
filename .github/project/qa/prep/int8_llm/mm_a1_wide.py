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

from mm_a1_common import build_forward, load_safetensors

ROOT = pathlib.Path(__file__).resolve().parents[5]
MODEL_DIR = ROOT / "workspace" / "qa-tmp" / "int8_llm"
WEIGHTS = MODEL_DIR / "mm.safetensors"
CONFIG = MODEL_DIR / "mm_config.json"


def main():
    cfg = json.loads(CONFIG.read_text())
    sd = load_safetensors(WEIGHTS)
    w = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in sd.items()}
    H = cfg["hidden_size"]
    layers = cfg["num_hidden_layers"]
    tied = "lm_head.weight" not in w
    forward = build_forward(cfg, w)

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
    base = [forward(ids) for ids in seqs]

    def measure(label, quant):
        q = {n: (quant(v) if n in linear else v) for n, v in w.items()}
        agree = total = near = 0
        worst_move = 0.0
        rels = []
        ratios = []
        for ids, b in zip(seqs, base):
            got = forward(ids)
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
