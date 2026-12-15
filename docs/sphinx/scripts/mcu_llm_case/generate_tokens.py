#!/usr/bin/env python3
"""Generate the real MiniMind token stream used by the MCU-LLM showcase GIF.

The local checkpoint is `~/Projects/llm/minimind/minimind-3` (MiniMind-3 SFT,
Qwen3 decoder, 8 layers / 768 hidden / 6,400 vocab, 63,912,192 parameters).  The
script applies per-row symmetric int8 weight quantisation (the same storage rule
the library's graph blob uses: int8 weights, fp32 dequantised operands) and then
runs greedy decoding to capture every generated token, its top-5 alternatives
and their probabilities.  It is an offline host reference, not a claim that the
64M model fits the MCU fixture.

Usage:
    ~/.venvs/foc-tools/bin/python3 docs/sphinx/scripts/mcu_llm_case/generate_tokens.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
DEFAULT_MODEL = pathlib.Path.home() / "Projects" / "llm" / "minimind" / "minimind-3"
DEFAULT_OUT = ROOT / "docs/sphinx/scripts/readings/mcu_llm_tokens.json"
PROMPT = "What does a tiny language model do on a microcontroller?"
MAX_NEW_TOKENS = 61


def quantise_rowwise_int8(model) -> int:
    """Round every Linear weight to symmetric per-row int8, then dequantise."""
    import torch

    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            weight = module.weight.data
            scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
            quantised = torch.round(weight / scale).clamp(-127.0, 127.0)
            module.weight.data = (quantised * scale).to(weight.dtype)
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    model_dir = pathlib.Path(args.model)
    if not (model_dir / "model.safetensors").is_file():
        print(f"[mcu-llm-tokens] local checkpoint not found at {model_dir}", file=sys.stderr)
        return 1

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32,
                                                 trust_remote_code=False)
    model.eval()
    parameters = int(sum(p.numel() for p in model.parameters()))
    linear_modules = quantise_rowwise_int8(model)
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt_text, return_tensors="pt")
    with torch.no_grad():
        result = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                output_scores=True, return_dict_in_generate=True,
                                pad_token_id=tokenizer.eos_token_id)
    prompt_len = int(inputs["input_ids"].shape[1])
    generated_ids = [int(v) for v in result.sequences[0][prompt_len:].tolist()]
    # `generate` may include eos at the end; keep it in the record but do not animate it.
    safe_ids = [v for v in generated_ids if v != tokenizer.eos_token_id]
    tokens = []
    scores = result.scores
    for index, token_id in enumerate(safe_ids):
        if index >= len(scores):
            break
        logits = scores[index][0].float()
        probabilities = torch.softmax(logits, dim=-1)
        top = torch.topk(probabilities, 5)
        piece = tokenizer.decode([token_id], skip_special_tokens=False)
        tokens.append({
            "id": token_id,
            "text": piece,
            "probability": round(float(probabilities[token_id].item()), 6),
            "top5": [
                {
                    "id": int(ids.item()),
                    "text": tokenizer.decode([int(ids.item())], skip_special_tokens=False),
                    "probability": round(float(prob.item()), 6),
                }
                for prob, ids in zip(top.values, top.indices)
            ],
        })
    answer = tokenizer.decode(safe_ids, skip_special_tokens=True)
    linear_params = sum(int(m.weight.numel()) for m in model.modules()
                        if isinstance(m, torch.nn.Linear))
    record = {
        "schema": 1,
        "checkpoint": "minimind-3 SFT (local checkpoint, not committed)",
        "model_family": "MiniMind-3 SFT (Qwen3ForCausalLM decoder)",
        "parameters": parameters,
        "config": {
            "hidden_size": 768,
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 96,
            "intermediate_size": 2432,
            "vocab_size": 6400,
        },
        "quantization": {
            "scheme": "per-row symmetric int8 weight storage, fp32 dequantised operands",
            "linear_modules": linear_modules,
            "linear_parameters": linear_params,
            "estimated_int8_weight_bytes": int(linear_params),
            "note": "host reference; the MCU graph fixture is the separate 13,468 B one-layer blob",
        },
        "prompt": PROMPT,
        "prompt_tokens": prompt_len,
        "decode": "greedy (argmax), no sampling",
        "max_new_tokens": MAX_NEW_TOKENS,
        "answer": answer,
        "token_count": len(tokens),
        "tokens": tokens,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[mcu-llm-tokens] {parameters:,} params, {linear_modules} linear layers, "
          f"{len(tokens)} tokens -> {out}")
    print("[mcu-llm-tokens] answer: " + repr(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
