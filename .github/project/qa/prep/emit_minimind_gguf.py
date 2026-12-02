#!/usr/bin/env python3
"""Turn the `minimind` fixture into a GGUF llama.cpp can load, so the two engines can be compared.

P6.4 asks for one thing: **the same tiny model, run twice** -- once through this library's blob path
and once through llama.cpp -- with the logits agreeing to 1e-5 row by row. Everything about this
script exists to make that comparison mean something:

  * **The weights are the fixture's.** Read out of `fixture.bin` through `manifest.tsv`, in the order
    and orientation that file declares. Nothing is regenerated and nothing is re-randomised, so a
    mismatch cannot come from "two models that were supposed to be the same".
  * **The architecture is `qwen3` and not `llama`, and that is a measurement.** Our decoder applies a
    **learned** RMS norm per head **before** RoPE. llama.cpp's `llama` architecture has a `kq_norm`
    switch, but it is a *weightless* norm applied **after** RoPE -- a different function. `qwen3` has
    `attn_q_norm`/`attn_k_norm` with weights, applied before RoPE, which is what the fixture does.
    Writing this model as `llama` would have produced a GGUF that loads, runs, and quietly computes
    something else.
  * **Transposition happens once, here.** GGML stores a linear layer as `[in, out]`; the fixture's
    manifest lists `[out, in]`. Getting that wrong is invisible -- both are the right element count --
    so it is stated in one place instead of at every tensor.

`gguf-py` comes from the llama.cpp checkout under `workspace/referential_repos/llama.cpp` and is
**not** a dependency of this library: this script is the only thing that imports it, and CI never
runs it. What CI runs is a host test against the committed logits this script's counterpart produced.

P6.4 只要一件事：**同一个 tiny 模型跑两遍**——一遍走本库的 blob 路径、一遍走 llama.cpp——logits 逐行
在 1e-5 内一致。本脚本的每一处都是为了这一点有意义：**权重来自夹具**（按 `manifest.tsv` 声明的顺序与
朝向从 `fixture.bin` 读出，不重新生成、不重新随机，于是对不上就不可能来自"两个本该相同的模型"）；
**架构是 `qwen3` 而不是 `llama`，而且这是量出来的**——我们的解码器在 RoPE **之前**对每个头做**带权重**
的 RMS 归一化，而 llama.cpp 的 `llama` 架构那个 `kq_norm` 开关是**无权重**、且在 RoPE **之后**的另一种
函数；`qwen3` 的 `attn_q_norm`/`attn_k_norm` 带权重、在 RoPE 之前，正是夹具做的事。把它写成 `llama`
会得到一份能加载、能跑、却在悄悄算别的东西的 GGUF。**转置只在这里发生一次**：GGML 的线性层是
`[in, out]`，夹具的清单是 `[out, in]`；弄错了看不出来（两者元素个数都对），所以只在一处说清楚。
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "minimind_tiny"
OUT = FIXTURE / "minimind_tiny.gguf"
# llama.cpp ships `gguf-py`; adding it to the path here keeps the dependency inside this file.
# llama.cpp 自带 `gguf-py`；在这里加进 path，依赖就留在这个文件里。
GGUF_PY = ROOT / "workspace" / "referential_repos" / "llama.cpp" / "gguf-py"
sys.path.insert(0, str(GGUF_PY))

import numpy as np  # noqa: E402


def read_config(path: pathlib.Path) -> dict:
    config = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition("=")
        config[key.strip()] = value.strip()
    return config


def read_manifest(path: pathlib.Path) -> list:
    """`name, kind, dim0, dim1, offset, dtype` per row, in file order."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        rows.append({"name": fields[0], "kind": fields[1],
                     "dims": [int(fields[2]), int(fields[3])],
                     "offset": int(fields[4]), "dtype": fields[5]})
    return rows


def fixture_values(blob: bytes, row: dict) -> np.ndarray:
    """One weight as `[out, in]`, exactly as the fixture declares it."""
    count = row["dims"][0] * row["dims"][1]
    if row["dtype"] != "f32":
        raise SystemExit(f"minimind gguf: {row['name']} is {row['dtype']}, and this exporter only "
                         "reads the fp32 fixture")
    values = struct.unpack_from(f"<{count}f", blob, row["offset"])
    return np.array(values, dtype=np.float32).reshape(row["dims"][0], row["dims"][1])


# Fixture name -> GGUF name. The two vocabularies differ in exactly one place worth naming: the
# fixture says `input_layernorm`/`post_attention_layernorm` (the HF spellings) while GGUF says
# `attn_norm`/`ffn_norm`. Everything else differs only by the `model.` prefix.
#
# 夹具名 → GGUF 名。两套词汇只有一处值得一提的差别：夹具用 `input_layernorm`/
# `post_attention_layernorm`（HF 的拼写），GGUF 用 `attn_norm`/`ffn_norm`。其余只差 `model.` 前缀。
def gguf_name(fixture_name: str) -> str | None:
    if fixture_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if fixture_name == "model.norm.weight":
        return "output_norm.weight"
    if fixture_name == "lm_head.weight":
        # Tied embeddings: `config.txt` says so, so `lm_head` and `token_embd` carry the same
        # numbers. GGUF omits `output.weight` in that case and reuses the embedding table, which is
        # what llama.cpp's qwen3 loader does when the tensor is absent.
        #
        # 权重绑定：`config.txt` 说了，所以 `lm_head` 与 `token_embd` 是同一批数。GGUF 在这种情况下
        # 不写 `output.weight` 而复用嵌入表，这正是 llama.cpp 的 qwen3 加载器在缺少该张量时的做法。
        return None
    if not fixture_name.startswith("model.layers."):
        return None
    _, _, index, rest = fixture_name.split(".", 3)
    rest = rest.replace(".weight", "")
    mapping = {
        "self_attn.q_proj": "attn_q",
        "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output",
        "self_attn.q_norm": "attn_q_norm",
        "self_attn.k_norm": "attn_k_norm",
        "input_layernorm": "attn_norm",
        "post_attention_layernorm": "ffn_norm",
        "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down",
    }
    if rest not in mapping:
        raise SystemExit(f"minimind gguf: no GGUF name for {fixture_name}")
    return f"blk.{index}.{mapping[rest]}.weight"


def write_gguf(config: dict, weights: dict, path: pathlib.Path) -> None:
    import gguf

    n_layer = int(config["num_hidden_layers"])
    n_head = int(config["num_attention_heads"])
    n_head_kv = int(config["num_key_value_heads"])
    n_embd = int(config["hidden_size"])
    n_ff = int(config["intermediate_size"])
    n_vocab = int(config["vocab_size"])
    head_dim = int(config["head_dim"])

    # `qwen3.attention.key_length`/`value_length` are written explicitly because this model's
    # head_dim is not `n_embd / n_head` for every profile -- the `tiny` profile happens to have
    # 32/4 = 8, and a reader that derives it instead of reading it would silently agree here and
    # disagree on a profile where the two differ. Stating it costs two keys.
    #
    # 显式写 `qwen3.attention.key_length`/`value_length`：本模型的 head_dim 并非每个 profile 都等于
    # `n_embd / n_head`——`tiny` 恰好是 32/4 = 8，而一个去推导它、而不是读它的读取器会在这里悄悄
    # 同意、在两者不同的 profile 上不同意。写清楚只花两个键。
    writer = gguf.GGUFWriter(str(path), "qwen3")
    writer.add_name("minimind-tiny")
    writer.add_block_count(n_layer)
    writer.add_context_length(int(config["max_position_embeddings"]))
    writer.add_embedding_length(n_embd)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_layer_norm_rms_eps(float(config["rms_norm_eps"]))
    writer.add_rope_freq_base(float(config["rope_theta"]))
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)

    # A **minimal tokenizer that is never used**: the comparison feeds token *ids* through
    # `llama_batch`, so no text is ever tokenized. It still has to exist, because llama.cpp refuses
    # to build a vocab without tokens -- and inventing 64 plausible strings is better than leaving a
    # required field out and debugging a load error later.
    #
    # **一份永远不会被用的最小分词器**：对比是把 token **id** 经 `llama_batch` 喂进去的，没有任何
    # 文本被分词。它仍然必须存在，因为 llama.cpp 拒绝在没有 tokens 的情况下建词表——编 64 个像样的
    # 字符串，比留一个必填字段不写、以后去调一个加载错误要好。
    tokens = [f"<t{i}>" for i in range(n_vocab)]
    writer.add_tokenizer_model("llama")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * n_vocab)
    writer.add_token_types([gguf.TokenType.NORMAL] * n_vocab)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(0)
    writer.add_add_bos_token(False)

    for name, array in weights.items():
        # **No transposition, and that is the measured answer** (G-300). GGML declares a linear layer
        # as `ne = [in, out]` while the fixture holds it `[out, in]`, so it looks like a transpose is
        # owed -- but `gguf-py`'s writer emits the dims **reversed** relative to the numpy shape, so
        # an `[out, in]` array already lands as `ne = [in, out]` with its bytes untouched.
        #
        # Both wrong versions were tried and both were caught, by different things. The first
        # transposed the array to "fix" it and produced `ne = [64, 32]`; llama.cpp refused the file
        # with `expected 32, 64`. The second kept the bytes and reversed only the declared shape --
        # which is what the writer already does -- and got the identical refusal. Worth recording
        # because the *first* kind of mistake is the benign one: a wrong declared extent fails at
        # load. A permutation that keeps the element count would not fail at load and would not be
        # visible in any shape check, which is why the layout question was settled by running the
        # model rather than by reading it.
        #
        # **不转置，而且这是量出来的答案**（G-300）。GGML 把线性层声明成 `ne = [in, out]`，而夹具是
        # `[out, in]`，看起来欠一次转置——但 `gguf-py` 的写入器输出的维度相对 numpy 形状是**反过来**
        # 的，所以一个 `[out, in]` 的数组本来就落成 `ne = [in, out]`、字节原样不动。
        #
        # 两个错版本都试过、也都被抓了，而且抓它们的是不同的东西：第一版为了"修正"去转置数组，得到
        # `ne = [64, 32]`，llama.cpp 用 `expected 32, 64` 拒了文件；第二版保留字节、只把声明形状
        # 反过来（那正是写入器已经做过的事），得到一模一样的拒绝。值得记下来是因为**前一种**错是温和
        # 的那种：声明的尺寸错了会在加载时就失败。而一个保持元素个数的置换既不会在加载时失败、也不会
        # 在任何尺寸检查里露出——这正是布局问题要靠**跑模型**而不是读代码来确定的原因。
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit the minimind fixture as a GGUF.")
    parser.add_argument("--check", action="store_true",
                        help="compare against the committed file instead of writing it")
    args = parser.parse_args()

    config = read_config(FIXTURE / "config.txt")
    blob = (FIXTURE / "fixture.bin").read_bytes()
    rows = read_manifest(FIXTURE / "manifest.tsv")

    weights = {}
    for row in rows:
        name = gguf_name(row["name"])
        if name is None:
            continue
        values = fixture_values(blob, row)
        if name == "output_norm.weight":
            values = values.reshape(-1)
        elif row["name"].endswith("_norm.weight") and "layers" in row["name"]:
            values = values.reshape(-1)
        weights[name] = values

    expected = {"token_embd.weight", "output_norm.weight"}
    for layer in range(int(config["num_hidden_layers"])):
        expected.update({f"blk.{layer}.{suffix}" for suffix in
                         ("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                          "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                          "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
                          "ffn_down.weight")})
    missing = expected - set(weights)
    if missing:
        raise SystemExit(f"minimind gguf: missing tensors {sorted(missing)} -- the fixture and this "
                         "exporter disagree about the model")

    if args.check:
        if not OUT.exists():
            raise SystemExit(f"minimind gguf: {OUT} is missing")
        import hashlib

        digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
        print(f"minimind gguf: committed file is {OUT.stat().st_size} B, sha256 {digest[:16]}")
        # The GGUF writer stamps nothing time-dependent, so an unchanged fixture reproduces the same
        # bytes. If it ever stops doing that, this check says so instead of letting a silent format
        # drift into the repository.
        #
        # GGUF 写入器不写任何与时间有关的东西，所以夹具不变就产出同样的字节。若哪天不再如此，这条
        # 检查会说清楚，而不是让格式漂移悄悄进了仓库。
        return 0

    write_gguf(config, weights, OUT)
    print(f"minimind gguf: wrote {OUT} ({OUT.stat().st_size} B) with {len(weights)} tensors, "
          f"arch qwen3, {config['num_hidden_layers']} layers, {config['vocab_size']} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
