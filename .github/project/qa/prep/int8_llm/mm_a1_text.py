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

import torch
from tokenizers import Tokenizer

from mm_a1_common import build_forward, load_safetensors

ROOT = pathlib.Path(__file__).resolve().parents[5]
MODEL_DIR = ROOT / "workspace" / "qa-tmp" / "int8_llm"
sys.path.insert(0, str(MODEL_DIR))
WEIGHTS = MODEL_DIR / "mm.safetensors"
CONFIG = MODEL_DIR / "mm_config.json"
TOKENIZER = MODEL_DIR / "mm_tokenizer.json"
CORPUS = [ROOT / "README.md",
          ROOT / "docs" / "sphinx" / "source" / "scope.rst",
          ROOT / "workspace" / "KICKOFF.md",
          ROOT / "docs" / "sphinx" / "source" / "index.rst"]


def main():
    cfg = json.loads(CONFIG.read_text())
    w = {k: torch.from_numpy(np.asarray(v, dtype=np.float32))
         for k, v in load_safetensors(WEIGHTS).items()}
    forward = build_forward(cfg, w)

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

    base = [forward(ids) for ids in windows]
    print(f"positions: {len(windows) * 32}")

    def measure(label, quant):
        q = {n: (quant(v) if n in linear else v) for n, v in w.items()}
        agree = total = near = 0
        worst = 0.0
        rels, ratios = [], []
        for ids, b in zip(windows, base):
            got = forward(ids)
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
