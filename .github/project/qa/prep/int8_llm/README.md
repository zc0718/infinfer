# The A1 measurement carrier (int8 LLM weights)

These three scripts are the **re-runnable carrier** behind the P4.10 / M8 ruling
("per-channel int8 weights, fp32 activations"). The ruling text itself lives in
`workspace/audit/a1-int8-llm-ruling.md`, which is a local process document; what is
committed here is only what is needed to reproduce the numbers.

They are research scripts: they read a checkpoint from `/tmp`, write nothing, and are not
part of the build. Nothing in the library or the blob format depends on them.

## What they measure

| script | input | what it answers |
|---|---|---|
| `mm_a1_trained.py` | 12 positions | does a transcription-only forward reproduce a sane model? (first sanity pass) |
| `mm_a1_wide.py` | 512 random positions | the ordering of per-channel vs per-tensor **on random ids** -- and why that ordering is not usable |
| `mm_a1_text.py` | 512 real-text positions | the same comparison on prose, plus the `margin < 2x noise` danger zone |

The middle one exists to be refuted: on random token ids a trained model produces
near-uniform rows, so argmax is a coin flip on noise and per-tensor can show *fewer* flips
while being worse on every error measure. The third script is the one the ruling cites.

## Weights

`gongjy/minimind-3` on ModelScope (HuggingFace is not reachable from this box). Qwen3,
8 layers, hidden 768, q 8 / kv 4 heads, head_dim 96, vocab 6400, **`tie_word_embeddings`
true**, 63.91 M parameters, stored as float16.

```bash
base='https://www.modelscope.cn/api/v1/models/gongjy/minimind-3/repo?Revision=master&FilePath='
curl -sL "${base}model.safetensors" -o /tmp/mm.safetensors   # or follow the CDN redirect
curl -sL "${base}config.json"       -o /tmp/mm_config.json
curl -sL "${base}tokenizer.json"    -o /tmp/mm_tokenizer.json
sha256sum /tmp/mm.safetensors /tmp/mm_config.json /tmp/mm_tokenizer.json
#   3adf69402b5d22e693151cabadc12528f923c4ba6bf343738aaf13f0892162e8  model.safetensors
#   efcfa39ede9bbb5b64ded2bb90969e4b840f0f9e1e36725d386acb7eca1c6d05  config.json
#   71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668  tokenizer.json
```

Dependencies: `~/venv/build` (torch 2.12.0, numpy, scipy, `tokenizers` 0.23.3).

## What the numbers are and are not

The forward pass is a **transcription** of Qwen3 written directly against the safetensors
(hidden-state RMSNorm, per-head q/k RMSNorm, `rotate_half` rope, tied `lm_head`) because
`transformers` is not installed here. So the numbers are comparable **within this
transcription** (fp32 run vs quantised run, same code path) and are not claimed to match
any vendor implementation bit-for-bit.

The reported 97.5% top-1 agreement is **not a public accuracy claim**: it is the argmax
agreement between two runs of this transcription on 512 positions of this repository's own
documentation. See §4.4 of the ruling for what may and may not be said about it.
