#!/usr/bin/env python3
"""Emit the `minimind` fixture: **one whole decoder** as a single graph blob.

The kvdecode fixture proved that a decode step is a full causal pass that stops early. This
one proves something the small fixtures cannot: that the library's vocabulary can say
everything a decoder needs, in the orientation the operators actually read, from an
`embedding` node through two transformer blocks to the `lm_head` projection -- and that two
independent readers (the C++ one on the host, the C one on a Cortex-M) walk that same graph
to the same numbers the model itself produced.

kvdecode 夹具证明了"解码一步就是一次提前停下的整段因果"；这份夹具证明小型夹具证明不了
事：本库的词汇表能说清一个解码器需要的一切——从 `embedding` 节点穿过两个 transformer 块
到 `lm_head` 投影——而且朝向正是各算子实际读取的方向，两个**独立**读取器（宿主上的 C++
一个、Cortex-M 上的 C 一个）走同一张图，走到与模型自己产出的数字相同的数上。

Three things in the spelling are worth stating because they are the whole point:

* **Nothing comes from the caller.** Tokens are an int32 constant, so the blob is a closed
  object and the target's prefill needs no input plumbing. A blob that begins with an `input`
  node would leave the interesting half untested.
* **The `fc` output of `q_proj` is declared rank-3** `[tokens, heads, head_dim]` with the same
  element count as `[tokens, hidden]`. That is not a trick: `fc`, `rms_norm` and `rope` all
  validate on element counts, so the head-dimension normalisation can read the projection
  directly and no `reshape` operator is needed (G-280 -- this fixture is the proof of that
  claim, and it fails here if the claim is wrong).
* **`silu(gate) * up`** needs a copy to hang the activation on, because the vocabulary has no
  unary operator: `mul(gate, ones)` with `act = silu` is `silu(gate)`, and the second `mul`
  finishes the product. The C executor has always applied `act` to every node's output; the
  C++ reader does the same, and this graph is what makes that path a tested one rather than
  an unused one.

三处写法值得说明，因为它们正是这份夹具的全部意义：

* **没有任何东西来自调用方。** 词是 int32 常量，于是这个 blob 是个闭合对象、目标端的
  prefill 不需要输入管线。以一个 `input` 节点开头的 blob 会让最有意思的那一半没被测到。
* **`q_proj` 的 `fc` 输出声明成 rank-3** `[词数, 头数, 头维]`，元素数与 `[词数, 隐藏]`
  相同。这不是取巧：`fc`、`rms_norm` 与 `rope` 都按元素数校验，所以头维归一化可以直接
  读投影结果，**不需要新增 reshape 算子**（G-280——本夹具就是那条主张的证明，主张错了它
  就在这里红）。
* **`silu(gate) * up`** 需要一个拷贝来挂激活，因为词汇表里没有一元算子：`mul(gate, ones)`
  加 `act = silu` 就是 `silu(gate)`，第二个 `mul` 收尾。C 执行器一直对每个节点的输出施加
  `act`，C++ 读取器同样如此，而这张图让那条路径从"没人走"变成"被走过"。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
SOURCE = ROOT / "test_package" / "resources" / "kat" / "minimind_tiny"
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "minimind_blob"

# The permutation `[positions, heads, dim] -> [heads, positions, dim]`, packed three bits per
# axis because that is what the node record has room for. Written as a function of the rank so
# the two transposes in a block cannot disagree by a typo.
#
# `[位置, 头, 维] -> [头, 位置, 维]` 的置换，按轴三个位打包，因为节点记录里只有那么大地方。
# 写成 rank 的函数，于是块里的两处转置不可能因为打字错误而不一致。
def swap_first_two(rank: int) -> int:
    perm = [1, 0] + list(range(2, rank))
    packed = 0
    for axis, value in enumerate(perm):
        packed |= value << (3 * axis)
    return packed


def f32(value: float) -> float:
    """`value` rounded to single precision, as a Python float.

    The scale a node carries is a float32 bit pattern, and the reference divides in single
    precision. Rounding the operands first and dividing them exactly reproduces an IEEE single
    division; dividing in double and rounding once does not always.

    节点携带的 scale 是一个 float32 位模式，而参考是在单精度里做除法的。先把操作数舍入、
    再对它们做精确除法，得到的就是 IEEE 单精度除法；用 double 除一次再舍入则不一定。
    """
    return struct.unpack("<f", struct.pack("<f", value))[0]


def scale_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def payload(values) -> bytes:
    return b"".join(struct.pack("<f", float(value)) for value in values)


class fixture:
    """The committed tiny model: config, manifest and bytes, read the way the host test reads
    them.

    已提交的微型模型：配置、清单与字节，按宿主用例的读法读。"""

    def __init__(self, directory: pathlib.Path):
        self.settings = {}
        for line in (directory / "config.txt").read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                self.settings[key] = value
        self.arrays = {}
        for line in (directory / "manifest.tsv").read_text().splitlines():
            if not line.strip():
                continue
            name, kind, rows, cols, offset, dtype = line.split()
            # The manifest names `logits` twice -- the block's own dump and the model's final
            # output. The last one wins, exactly as the host fixture map does, so the two
            # readers agree on which array "logits" means.
            #
            # 清单里 `logits` 出现两次——一次是块的转储、一次是模型最终输出。后者覆盖前者，
            # 与宿主夹具的映射行为一致，于是两个读取器对"logits"指哪一块有同一个答案。
            self.arrays[name] = (kind, int(rows), int(cols), int(offset), dtype)
        self.bytes = (directory / "fixture.bin").read_bytes()

    def integer(self, key: str) -> int:
        return int(self.settings[key])

    def real(self, key: str) -> float:
        return float(self.settings[key])

    def floats(self, name: str) -> list:
        _, rows, cols, offset, dtype = self.arrays[name]
        if dtype != "f32":
            raise SystemExit(f"emit_minimind_blob: {name} is {dtype}, not f32")
        count = rows * cols
        return list(struct.unpack("<%df" % count, self.bytes[offset:offset + (4 * count)]))

    def ints(self, name: str) -> list:
        _, rows, cols, offset, dtype = self.arrays[name]
        if dtype != "i32":
            raise SystemExit(f"emit_minimind_blob: {name} is {dtype}, not i32")
        count = rows * cols
        return list(struct.unpack("<%di" % count, self.bytes[offset:offset + (4 * count)]))

    def dims(self, name: str) -> list:
        _, rows, cols, _, _ = self.arrays[name]
        return [rows, cols]

    def gain_dims(self, name: str) -> list:
        """A normalisation gain is **rank-1** and `rms_norm` refuses anything else.

        The manifest stores it as `1 x cols` because every array in the fixture is a matrix;
        declaring it in the blob the way the manifest spells it is what failed first, with
        `INFR_ERR_INVALID_ARGUMENT` at the first `rms_norm` node.

        归一化的增益是 **rank-1**，`rms_norm` 不接受别的。清单按 `1 x cols` 存它，因为夹具里
        每个数组都是矩阵；照清单的写法声明进 blob，正是第一次失败的原因——第一个 `rms_norm`
        节点就返回 `INFR_ERR_INVALID_ARGUMENT`。
        """
        _, rows, cols, _, _ = self.arrays[name]
        if rows != 1:
            raise SystemExit(f"emit_minimind_blob: {name} is {rows} rows, not a gain")
        return [cols]


def build(out_dir: pathlib.Path):
    source = fixture(SOURCE)
    positions = source.integer("positions")
    hidden = source.integer("hidden_size")
    layers = source.integer("num_hidden_layers")
    heads = source.integer("num_attention_heads")
    kv_heads = source.integer("num_key_value_heads")
    head_dim = source.integer("head_dim")
    intermediate = source.integer("intermediate_size")
    vocabulary = source.integer("vocab_size")

    attention_scale = f32(1.0 / f32(math.sqrt(f32(head_dim))))
    epsilon_bits = scale_bits(source.real("rms_norm_eps"))

    # Constants first, so the slot table reads as "what the model is" and then "what the graph
    # does". Every weight keeps the shape the manifest gave it: `fc` demands a rank-2 weight
    # `[out, in]` and this generator has no business reinterpreting that.
    #
    # 常量在前，于是槽表读起来先是"模型是什么"、再是"图做什么"。每个权重保持清单给的形状：
    # `fc` 要求 rank-2 的 `[出, 入]` 权重，生成器没有资格重新解释它。
    specs = [
        ("emb_tok", [vocabulary, hidden], payload(source.floats("model.embed_tokens.weight")),
         blobfmt.DTYPE_F32, None),
        ("lm_head", [vocabulary, hidden], payload(source.floats("lm_head.weight")),
         blobfmt.DTYPE_F32, None),
        ("norm_w", source.gain_dims("model.norm.weight"), payload(source.floats("model.norm.weight")), blobfmt.DTYPE_F32,
         None),
        ("cos", source.dims("freqs_cos"), payload(source.floats("freqs_cos")), blobfmt.DTYPE_F32,
         None),
        ("sin", source.dims("freqs_sin"), payload(source.floats("freqs_sin")), blobfmt.DTYPE_F32,
         None),
        # The copy that carries the activation: `mul(gate, ones)` with `act = silu`.
        # 那个用来挂激活的拷贝：`mul(gate, ones)` 加 `act = silu`。
        ("ones", [positions, intermediate], payload([1.0] * (positions * intermediate)),
         blobfmt.DTYPE_F32, None),
        # The one int32 slot in the tree. A reader that binds it as fp32 would read tokens as
        # denormal noise and every number downstream would be finite and wrong.
        #
        # 整棵树里唯一一个 int32 槽。把它当 fp32 绑的读取器会把词读成非规格化噪声，而下游每
        # 一个数都有限且错。
        ("tok", [positions], b"".join(struct.pack("<i", value) for value in
                                      source.ints("tokens")), blobfmt.DTYPE_I32, None),
    ]
    nodes = []

    def constant(name: str, dims, values) -> str:
        specs.append((name, dims, payload(values), blobfmt.DTYPE_F32, None))
        return name

    def runtime(name: str, dims) -> str:
        specs.append((name, dims, b"", blobfmt.DTYPE_F32, None))
        return name

    def add(op: str, inputs, output: str, p=(0, 0, 0, 0), act: str = "none"):
        nodes.append({"op": op, "inputs": list(inputs), "outputs": [output], "p": tuple(p),
                      **({"act": act} if act != "none" else {})})

    # `embedding` consumes the int32 index list and writes `[tokens, hidden]`.
    # `embedding` 消费 int32 下标表，写 `[tokens, hidden]`。
    hidden_state = runtime("h_in", [positions, hidden])
    add("embedding", ["emb_tok", "tok"], hidden_state, (positions, 0, 0, 0))

    head_perm = swap_first_two(3)
    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        tag = str(layer)
        normed = runtime("nrm" + tag, [positions, hidden])
        # quantised slots would need a quant patch; there is none
        gain = constant("w_in" + tag, source.gain_dims(prefix + "input_layernorm.weight"),
                        source.floats(prefix + "input_layernorm.weight"))
        add("rms_norm", [hidden_state, gain], normed, (epsilon_bits, 0, 0, 0))

        # The projection is declared as the orientation the head-dimension normalisation reads:
        # same elements, different rank. This is G-280's claim in the flesh.
        #
        # 投影声明成头维归一化要读的朝向：同样的元素、不同的 rank。这就是 G-280 的主张落地
        # 的样子。
        q = runtime("q" + tag, [positions, heads, head_dim])
        k = runtime("k" + tag, [positions, kv_heads, head_dim])
        v = runtime("v" + tag, [positions, kv_heads, head_dim])
        for name, slot, out_dim in (("q_proj", q, heads * head_dim),
                                    ("k_proj", k, kv_heads * head_dim),
                                    ("v_proj", v, kv_heads * head_dim)):
            full = prefix + "self_attn." + name + ".weight"
            weight = constant("w_" + name[0] + tag, source.dims(full), source.floats(full))
            add("fc", [normed, weight], slot, (0, 0, 0, 0))

        # The head norms are applied **before** RoPE in this model, and their weight is per
        # head-dimension element -- which is why the slots above are rank-3.
        #
        # 头维归一化在本模型里于 RoPE **之前**，其权重按头维元素给——上面那些槽是 rank-3 的
        # 原因就在这里。
        q_normed = runtime("qn" + tag, [positions, heads, head_dim])
        k_normed = runtime("kn" + tag, [positions, kv_heads, head_dim])
        q_gain = constant("w_qn" + tag, source.gain_dims(prefix + "self_attn.q_norm.weight"),
                          source.floats(prefix + "self_attn.q_norm.weight"))
        k_gain = constant("w_kn" + tag, source.gain_dims(prefix + "self_attn.k_norm.weight"),
                          source.floats(prefix + "self_attn.k_norm.weight"))
        add("rms_norm", [q, q_gain], q_normed, (epsilon_bits, 0, 0, 0))
        add("rms_norm", [k, k_gain], k_normed, (epsilon_bits, 0, 0, 0))

        q_rotated = runtime("qr" + tag, [positions, heads, head_dim])
        k_rotated = runtime("kr" + tag, [positions, kv_heads, head_dim])
        add("rope", [q_normed, "cos", "sin"], q_rotated, (positions, 0, 0, 0))
        add("rope", [k_normed, "cos", "sin"], k_rotated, (positions, 0, 0, 0))

        # Attention reads `[heads, tokens, dim]`, so the three operands are permuted. `v` is
        # permuted too: its layout is written into a key/value cache later, and a cache built
        # from the wrong orientation is a defect that only shows up at the second token.
        #
        # 注意力按 `[头, 词, 维]` 读，所以三个操作数都要置换。`v` 也要：它的朝向会被写进
        # 键/值缓存，而用错朝向建起来的缓存，只有到第二个词才显形。
        q_heads = runtime("qh" + tag, [heads, positions, head_dim])
        k_heads = runtime("kh" + tag, [kv_heads, positions, head_dim])
        v_heads = runtime("vh" + tag, [kv_heads, positions, head_dim])
        add("transpose", [q_rotated], q_heads, (3, head_perm, 0, 0))
        add("transpose", [k_rotated], k_heads, (3, head_perm, 0, 0))
        add("transpose", [v], v_heads, (3, head_perm, 0, 0))

        attended = runtime("at" + tag, [heads, positions, head_dim])
        add("attention", [q_heads, k_heads, v_heads], attended,
            (heads, scale_bits(attention_scale), 1, 0))
        context = runtime("ctx" + tag, [positions, heads, head_dim])
        add("transpose", [attended], context, (3, head_perm, 0, 0))

        o_weight = constant("w_o" + tag, source.dims(prefix + "self_attn.o_proj.weight"),
                            source.floats(prefix + "self_attn.o_proj.weight"))
        projected = runtime("prj" + tag, [positions, hidden])
        # `fc` derives its row count from the operands, so a rank-3 input of the right size is
        # the same thing to it as a rank-2 one. That is the second half of G-280.
        #
        # `fc` 的行数由操作数推出，所以元素数正确的 rank-3 输入与 rank-2 对它是同一件事。
        # 这是 G-280 的另一半。
        add("fc", [context, o_weight], projected, (0, 0, 0, 0))
        residual = runtime("res" + tag, [positions, hidden])
        add("add", [hidden_state, projected], residual, (0, 0, 0, 0))

        post_gain = constant("w_po" + tag, source.gain_dims(prefix + "post_attention_layernorm.weight"),
                             source.floats(prefix + "post_attention_layernorm.weight"))
        post_normed = runtime("pn" + tag, [positions, hidden])
        add("rms_norm", [residual, post_gain], post_normed, (epsilon_bits, 0, 0, 0))

        gate = runtime("ga" + tag, [positions, intermediate])
        up = runtime("up" + tag, [positions, intermediate])
        for name, slot in (("gate_proj", gate), ("up_proj", up)):
            full = prefix + "mlp." + name + ".weight"
            weight = constant("w_" + ("g" if name == "gate_proj" else "u") + tag,
                              source.dims(full), source.floats(full))
            add("fc", [post_normed, weight], slot, (0, 0, 0, 0))

        activated_gate = runtime("sg" + tag, [positions, intermediate])
        add("mul", [gate, "ones"], activated_gate, (0, 0, 0, 0), act="silu")
        gated = runtime("ac" + tag, [positions, intermediate])
        add("mul", [activated_gate, up], gated, (0, 0, 0, 0))

        down_weight = constant("w_d" + tag, source.dims(prefix + "mlp.down_proj.weight"),
                               source.floats(prefix + "mlp.down_proj.weight"))
        mlp = runtime("mlp" + tag, [positions, hidden])
        add("fc", [gated, down_weight], mlp, (0, 0, 0, 0))
        hidden_state = runtime("h" + tag, [positions, hidden])
        add("add", [residual, mlp], hidden_state, (0, 0, 0, 0))

    final_normed = runtime("fin", [positions, hidden])
    add("rms_norm", [hidden_state, "norm_w"], final_normed, (epsilon_bits, 0, 0, 0))
    # The last node's output is the blob's result, so the logits are the leaf: no gathering
    # `concat` is needed here, unlike the multi-output kvdecode fixture.
    #
    # 最后一个节点的输出就是 blob 的结果，所以 logits 直接是叶子：与多输出的 kvdecode 夹具
    # 不同，这里不需要收拢用的 `concat`。
    logits = runtime("logits", [positions, vocabulary])
    add("fc", [final_normed, "lm_head"], logits, (0, 0, 0, 0))

    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)

    expectation = source.floats("logits")
    if len(expectation) != positions * vocabulary:
        raise SystemExit("emit_minimind_blob: the fixture's logits are %d floats, %d expected" %
                         (len(expectation), positions * vocabulary))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.blob").write_bytes(blob)
    (out_dir / "expect.f32").write_bytes(payload(expectation))
    (out_dir / "manifest.json").write_text(json.dumps({
        "graph": "minimind",
        "blob_version": blobfmt.VERSION_V5,
        "blob_bytes": len(blob),
        "nodes": len(nodes),
        "slots": len(specs),
        "positions": positions,
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate": intermediate,
        "vocab": vocabulary,
        "model_minimind_sha256_16": source.settings.get("model_minimind_sha256_16", ""),
        "note": ("the whole decoder is constant, tokens included: this blob is a closed object, "
                 "and its single leaf is the [tokens, vocab] logits"),
    }, indent=2) + "\n")
    return blob, expectation, nodes, specs


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        blob, expectation, nodes, specs = build(pathlib.Path(scratch))
        version, node_count, slot_count, slots = blobfmt.walk_slots(blob)
        assert version == blobfmt.VERSION_V5, f"version {version}"
        assert node_count == len(nodes), f"{node_count} nodes on disk, {len(nodes)} built"
        assert slot_count == len(specs), f"{slot_count} slots on disk, {len(specs)} built"

        source = fixture(SOURCE)
        layers = source.integer("num_hidden_layers")
        # One embedding, twenty-two nodes per block, two at the end. The number is asserted
        # rather than merely reported: a generator that silently dropped the MLP would still
        # produce a blob that runs.
        #
        # 一个嵌入、每块二十二个节点、末尾两个。这个数是断言的而不只是打印的：悄悄漏掉 MLP
        # 的生成器照样能产出一张跑得起来的图。
        assert node_count == 1 + (22 * layers) + 2, f"{node_count} nodes"

        decoded = blobfmt.nodes(blob)
        assert decoded[0][0] == blobfmt.OP["embedding"], "the first node is not the embedding"
        assert decoded[-1][0] == blobfmt.OP["fc"], "the last node is not the head projection"
        assert len(decoded[-1][2]) == 2 and len(decoded[-1][3]) == 1, "the leaf is not fc's"

        by_name = {entry["name"]: entry for entry in slots}
        assert by_name["tok"]["dtype"] == blobfmt.DTYPE_I32, "the token slot is not int32"
        assert by_name["tok"]["byte_len"] == 4 * source.integer("positions"), "token slot width"
        # Exactly one int32 slot: the index channel is the only place this format relaxes.
        # 恰好一个 int32 槽：下标通道是这套格式唯一放宽的地方。
        int32_slots = [entry for entry in slots if entry["dtype"] == blobfmt.DTYPE_I32]
        assert len(int32_slots) == 1, f"{len(int32_slots)} int32 slots"
        # Every rank-3 runtime slot with a head axis is a place G-280 has to hold.
        # 每个带头的 rank-3 运行期槽都是 G-280 必须成立的地方。
        rank3 = [entry["name"] for entry in slots if entry["rank"] == 3]
        assert rank3, "no rank-3 slot: the head-dimension spelling was not used"

        arena = blobfmt.plan_arena(*_counts(blob))
        return blob, expectation, node_count, slot_count, arena


def _counts(blob: bytes):
    """The two tables `plan_arena` wants, recovered from the blob rather than rebuilt.

    `slot_counts[i]` is slot `i`'s **element count** -- how many floats the lane must hold -- and
    `None` for a constant, whose bytes live in the blob and need no lane at all. Reading them back
    out of the finished blob is deliberate: the plan then describes the file that was written, not
    the Python that wrote it.

    `plan_arena` 要的两张表，从 blob 里回读而不是重建：`slot_counts[i]` 是槽 `i` 的**元素
    数**（这条通道要装多少 float），常量记 `None`——它的字节在 blob 里、根本不需要通道。从
    成品 blob 回读是刻意的：这样"计划"描述的是写出来的那个文件，而不是写它的那段 Python。
    """
    _, _, _, slots = blobfmt.walk_slots(blob)
    slot_counts = []
    for entry in slots:
        if entry["byte_len"] != 0:
            slot_counts.append(None)
            continue
        count = 1
        for axis in entry["dims"][:entry["rank"]]:
            count *= axis
        slot_counts.append(count)
    node_refs = []
    for node in blobfmt.nodes(blob):
        _, _, inputs, outputs, _ = node
        node_refs.append((list(inputs), list(outputs)))
    return slot_counts, node_refs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(FIXTURE))
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        blob, expectation, node_count, slot_count, arena = selftest()
        print("minimind selftest: %d B, %d nodes, %d slots, arena %d floats, expectation %d floats"
              % (len(blob), node_count, slot_count, arena, len(expectation)))
        return 0
    blob, expectation, nodes, specs = build(pathlib.Path(arguments.out))
    print("wrote %s (%d B, %d nodes, %d slots, %d floats of expectation)" %
          (arguments.out, len(blob), len(nodes), len(specs), len(expectation)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
