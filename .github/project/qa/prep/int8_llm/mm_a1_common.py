"""Shared safetensors reader and MiniMind forward transcription for the A1 probes."""
import json

import numpy as np
import torch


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


def build_forward(cfg, weights):
    """Return a float32 forward pass over the already-loaded MiniMind weights."""
    hidden = cfg["hidden_size"]
    head_dim = cfg["head_dim"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    eps = cfg["rms_norm_eps"]
    layers = cfg["num_hidden_layers"]
    theta = cfg["rope_theta"]
    tied = "lm_head.weight" not in weights

    def rmsnorm(x, weight):
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight

    def rope(x, positions):
        half = x.shape[-1] // 2
        inv = theta ** (-torch.arange(0, half, dtype=torch.float32) / half)
        ang = positions[:, None].float() * inv[None, :]
        cos = torch.cat([ang.cos(), ang.cos()], dim=-1)[:, None, :]
        sin = torch.cat([ang.sin(), ang.sin()], dim=-1)[:, None, :]
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin

    def forward(ids):
        pos = torch.arange(ids.shape[0])
        x = weights["model.embed_tokens.weight"][ids]
        mask = torch.triu(torch.ones(len(ids), len(ids)), diagonal=1).bool()
        for layer in range(layers):
            p = f"model.layers.{layer}."
            h = rmsnorm(x, weights[p + "input_layernorm.weight"])
            q = (h @ weights[p + "self_attn.q_proj.weight"].T).view(-1, heads, head_dim)
            k = (h @ weights[p + "self_attn.k_proj.weight"].T).view(-1, kv_heads, head_dim)
            v = (h @ weights[p + "self_attn.v_proj.weight"].T).view(-1, kv_heads, head_dim)
            q = rope(rmsnorm(q, weights[p + "self_attn.q_norm.weight"]), pos)
            k = rope(rmsnorm(k, weights[p + "self_attn.k_norm.weight"]), pos)
            k = k.repeat_interleave(heads // kv_heads, dim=1)
            v = v.repeat_interleave(heads // kv_heads, dim=1)
            out = torch.zeros_like(q)
            for head in range(heads):
                s = q[:, head] @ k[:, head].T / (head_dim ** 0.5)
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

    return forward
