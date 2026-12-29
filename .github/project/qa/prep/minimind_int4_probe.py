#!/usr/bin/env python3
"""Run a real MiniMind-3 weights-only INT4 prompt forward through the product graph executor.

The real F16 MiniMind-3 checkpoint is quantised on the fly to packed group-32
INT4 weights (offset-8 nibbles, low nibble first).  Every transformer linear
weight is stored as an int8 packed slot plus a scale table and materialised by
a ``dequantize_i4`` node before the F32 ``fc`` that reads it.  The graph uses
F32 activations and embedded F32 constants, runs under the soc-aarch64-linux
profile, and is compared against the HuggingFace Qwen3 model with the same
dequantised weights.

This is a host accuracy and structural probe, not a chip timing claim; the
three-step decode-loop shape with the same INT4 packed format is covered by
``GraphBlobMinimindI4.DecodeLoopMatchesQuantizedPromptReference``.

Usage:
    $HOME/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_int4_probe.py --write
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import time
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4] / "api" / "infinfer_import"))

import blobfmt  # noqa: E402
import minimind_forward_probe as forward_probe  # noqa: E402
import minimind_plan_probe as plan_probe  # noqa: E402

ROOT = plan_probe.ROOT
DEFAULT_MODEL = plan_probe.DEFAULT_MODEL
DEFAULT_OUTPUT = ROOT / "workspace" / "audit" / "minimind-int4-forward-report.json"
SOC_PROFILE = plan_probe.SOC_PROFILE
TOKENS = [1, 5, 9, 3]
GROUP = 32
OFFSET = 8
MAX_ABS_TOLERANCE = 0.1
MAX_LAYERS = 64
BLOCK_MATRICES = (
    ("self_attn.q_proj.weight", "w_q{layer}"),
    ("self_attn.k_proj.weight", "w_k{layer}"),
    ("self_attn.v_proj.weight", "w_v{layer}"),
    ("self_attn.o_proj.weight", "w_o{layer}"),
    ("mlp.gate_proj.weight", "w_g{layer}"),
    ("mlp.up_proj.weight", "w_u{layer}"),
    ("mlp.down_proj.weight", "w_d{layer}"),
)


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _load_f32(path: pathlib.Path, payload_start: int, record: dict):
    import numpy as np

    shape = plan_probe.tensor_shape(record)
    offsets = record.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError(f"tensor {record} has no data_offsets")
    start, end = int(offsets[0]), int(offsets[1])
    with path.open("rb") as handle:
        handle.seek(payload_start + start)
        raw = handle.read(end - start)
    if len(raw) != end - start:
        raise ValueError("safetensors payload is truncated")
    values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    return values.reshape(shape)


def _quantise_i4(matrix):
    import numpy as np

    rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
    flat = np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1)
    if flat.size % GROUP != 0:
        raise ValueError(f"{rows}x{cols} is not divisible by group {GROUP}")
    groups = flat.reshape(-1, GROUP)
    peaks = np.max(np.abs(groups), axis=1)
    scales = np.where(peaks > 0.0, peaks / np.float32(7.0), np.float32(1.0)).astype(np.float32)
    codes = np.clip(np.rint(groups / scales[:, None]) + np.float32(OFFSET), 0.0, 15.0).astype(np.uint8)
    flat_codes = codes.reshape(-1)
    packed = ((flat_codes[0::2] & 0x0F) | ((flat_codes[1::2] & 0x0F) << 4)).astype(np.uint8).tobytes()
    decoded = ((codes.astype(np.float32) - np.float32(OFFSET)) * scales[:, None]).astype(np.float32)
    return packed, scales.astype(np.float32), decoded.reshape(rows, cols)


def _set_hf_weight(model, tensor_name: str, matrix) -> None:
    import torch

    target = model.model
    parts = tensor_name.split(".")[1:-1]
    for part in parts:
        target = target[int(part)] if part.isdigit() else getattr(target, part)
    parameter = getattr(target, tensor_name.split(".")[-1])
    with torch.no_grad():
        parameter.copy_(torch.from_numpy(matrix))


def build_graph(config: dict, tensors: dict, weights_path: pathlib.Path, payload_start: int,
                tokens: list[int], cos: list[float], sin: list[float], quantised: dict,
                packed: dict):
    import numpy as np

    b = plan_probe._expected_config(config)
    hidden = b["hidden"]
    layers = b["layers"]
    if not isinstance(layers, int) or not 1 <= layers <= MAX_LAYERS:
        raise ValueError(f"config layer count {layers!r} is outside 1..{MAX_LAYERS}")
    heads = b["heads"]
    kv_heads = b["kv_heads"]
    head_dim = b["head_dim"]
    intermediate = b["intermediate"]
    vocab = b["vocab"]
    positions = len(tokens)
    specs: list[tuple] = []
    nodes: list[dict] = []
    op_counts: Counter[str] = Counter()

    def f32_bytes(values) -> bytes:
        return np.asarray(values, dtype="<f4").tobytes()

    def constant(name: str, dims: list[int], payload: bytes, dtype: int) -> str:
        specs.append((name, list(dims), payload, dtype, None, 0))
        return name

    def runtime(name: str, dims: list[int]) -> str:
        specs.append((name, list(dims), b"", blobfmt.DTYPE_F32, None, 0))
        return name

    def node(op: str, inputs: list[str], outputs: list[str], p=(0, 0, 0, 0), act: str = "none") -> None:
        entry = {"op": op, "inputs": list(inputs), "outputs": list(outputs), "p": tuple(p)}
        if act != "none":
            entry["act"] = act
        nodes.append(entry)
        op_counts[op] += 1

    # Non-quantised constants: embedding, tied head, norms, RoPE tables, ones, tokens.
    emb = _load_f32(weights_path, payload_start, tensors["model.embed_tokens.weight"])
    constant("emb_tok", [vocab, hidden], f32_bytes(emb), blobfmt.DTYPE_F32)
    if b["tie_word_embeddings"]:
        lm_head = "emb_tok"
    else:
        lm_head_values = _load_f32(weights_path, payload_start, tensors["lm_head.weight"])
        lm_head = constant("lm_head", [vocab, hidden], f32_bytes(lm_head_values), blobfmt.DTYPE_F32)
    norm_values = _load_f32(weights_path, payload_start, tensors["model.norm.weight"])
    constant("norm_w", [hidden], f32_bytes(norm_values), blobfmt.DTYPE_F32)
    constant("cos", [positions, head_dim], f32_bytes(cos), blobfmt.DTYPE_F32)
    constant("sin", [positions, head_dim], f32_bytes(sin), blobfmt.DTYPE_F32)
    constant("ones", [positions, intermediate],
             f32_bytes(np.ones((positions, intermediate), dtype=np.float32)), blobfmt.DTYPE_F32)
    constant("tok", [positions], struct.pack(f"<{positions}i", *tokens), blobfmt.DTYPE_I32)

    for layer in range(MAX_LAYERS):
        if layer >= layers:
            break
        prefix = f"model.layers.{layer}."
        for name, slot in (
                ("input_layernorm.weight", f"w_in{layer}"),
                ("self_attn.q_norm.weight", f"w_qn{layer}"),
                ("self_attn.k_norm.weight", f"w_kn{layer}"),
                ("post_attention_layernorm.weight", f"w_po{layer}")):
            dims = [head_dim] if name in ("self_attn.q_norm.weight", "self_attn.k_norm.weight") else [hidden]
            values = _load_f32(weights_path, payload_start, tensors[prefix + name])
            constant(slot, dims, f32_bytes(values), blobfmt.DTYPE_F32)
        for tail, slot_template in BLOCK_MATRICES:
            full = prefix + tail
            slot = slot_template.format(layer=layer)
            payload, scales = quantised[full]
            packed_bytes = packed[full]
            specs.append((f"{slot}_q", [len(packed_bytes)], packed_bytes, blobfmt.DTYPE_I8,
                          {"kind": "group", "scale": 0.0, "zero_point": 0}, 0))
            specs.append((f"{slot}_s", [len(scales)], f32_bytes(scales), blobfmt.DTYPE_F32, None, 0))
            runtime(slot, [int(plan_probe.tensor_shape(tensors[full])[0]),
                           int(plan_probe.tensor_shape(tensors[full])[1])])
            node("dequantize_i4", [f"{slot}_q", f"{slot}_s"], [slot])

    eps_bits = _f32_bits(b["rms_norm_eps"])
    attention_scale = _f32(1.0 / _f32(math.sqrt(_f32(head_dim))))
    head_perm = plan_probe._swap_first_two(3)

    hidden_state = runtime("h_in", [positions, hidden])
    node("embedding", ["emb_tok", "tok"], [hidden_state], (positions, 0, 0, 0))
    for layer in range(MAX_LAYERS):
        if layer >= layers:
            break
        tag = str(layer)
        normed = runtime("nrm" + tag, [positions, hidden])
        node("rms_norm", [hidden_state, f"w_in{layer}"], [normed], (eps_bits, 0, 0, 0))
        shape_q = [positions, heads, head_dim]
        shape_kv = [positions, kv_heads, head_dim]
        q = runtime("q" + tag, shape_q)
        k = runtime("k" + tag, shape_kv)
        v = runtime("v" + tag, shape_kv)
        for weight, slot in ((f"w_q{layer}", q), (f"w_k{layer}", k), (f"w_v{layer}", v)):
            node("fc", [normed, weight], [slot])
        q_normed = runtime("qn" + tag, shape_q)
        k_normed = runtime("kn" + tag, shape_kv)
        node("rms_norm", [q, f"w_qn{layer}"], [q_normed], (eps_bits, 0, 0, 0))
        node("rms_norm", [k, f"w_kn{layer}"], [k_normed], (eps_bits, 0, 0, 0))
        q_rotated = runtime("qr" + tag, shape_q)
        k_rotated = runtime("kr" + tag, shape_kv)
        node("rope", [q_normed, "cos", "sin"], [q_rotated], (positions, 0, 0, 0))
        node("rope", [k_normed, "cos", "sin"], [k_rotated], (positions, 0, 0, 0))
        q_heads = runtime("qh" + tag, [heads, positions, head_dim])
        k_heads = runtime("kh" + tag, [kv_heads, positions, head_dim])
        v_heads = runtime("vh" + tag, [kv_heads, positions, head_dim])
        node("transpose", [q_rotated], [q_heads], (3, head_perm, 0, 0))
        node("transpose", [k_rotated], [k_heads], (3, head_perm, 0, 0))
        node("transpose", [v], [v_heads], (3, head_perm, 0, 0))
        attended = runtime("at" + tag, [heads, positions, head_dim])
        node("attention", [q_heads, k_heads, v_heads], [attended],
             (heads, _f32_bits(attention_scale), 1, 0))
        context = runtime("ctx" + tag, [positions, heads, head_dim])
        node("transpose", [attended], [context], (3, head_perm, 0, 0))
        projected = runtime("prj" + tag, [positions, hidden])
        node("fc", [context, f"w_o{layer}"], [projected])
        residual = runtime("res" + tag, [positions, hidden])
        node("add", [hidden_state, projected], [residual])
        post_normed = runtime("pn" + tag, [positions, hidden])
        node("rms_norm", [residual, f"w_po{layer}"], [post_normed], (eps_bits, 0, 0, 0))
        gate = runtime("ga" + tag, [positions, intermediate])
        up = runtime("up" + tag, [positions, intermediate])
        node("fc", [post_normed, f"w_g{layer}"], [gate])
        node("fc", [post_normed, f"w_u{layer}"], [up])
        activated = runtime("sg" + tag, [positions, intermediate])
        node("mul", [gate, "ones"], [activated], act="silu")
        gated = runtime("ac" + tag, [positions, intermediate])
        node("mul", [activated, up], [gated])
        mlp = runtime("mlp" + tag, [positions, hidden])
        node("fc", [gated, f"w_d{layer}"], [mlp])
        out = runtime("h" + tag, [positions, hidden])
        node("add", [residual, mlp], [out])
        hidden_state = out
    final_normed = runtime("fin", [positions, hidden])
    node("rms_norm", [hidden_state, "norm_w"], [final_normed], (eps_bits, 0, 0, 0))
    logits = runtime("logits", [positions, vocab])
    node("fc", [final_normed, lm_head], [logits])
    blob = blobfmt.build(specs, nodes, version=blobfmt.VERSION_V5)
    summary = {
        "node_count": len(nodes),
        "slot_count": len(specs),
        "external_count": 0,
        "external_bytes": 0,
        "op_histogram": dict(sorted(op_counts.items())),
        "container_bytes": len(blob),
    }
    return blob, summary


def _available_reason() -> str | None:
    if not (DEFAULT_MODEL / "config.json").is_file() or not (DEFAULT_MODEL / "model.safetensors").is_file():
        return f"missing real MiniMind model under {DEFAULT_MODEL}"
    try:
        import numpy  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return f"numpy/torch/transformers unavailable: {exc}"
    if shutil.which(os.environ.get("CC", "cc")) is None or shutil.which(os.environ.get("CXX", "c++")) is None:
        return "no host C/C++ compiler found"
    return None


def probe(model_dir: pathlib.Path, tokens: list[int] | None = None,
          tolerance: float = MAX_ABS_TOLERANCE) -> dict:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    tokens = list(TOKENS if tokens is None else tokens)
    config = plan_probe.read_config(model_dir)
    weights_path = model_dir / "model.safetensors"
    tensors, payload_start = plan_probe.read_safetensors(weights_path)
    positions = len(tokens)
    b = plan_probe._expected_config(config)
    layers = b["layers"]
    if not isinstance(layers, int) or not 1 <= layers <= MAX_LAYERS:
        raise ValueError(f"config layer count {layers!r} is outside 1..{MAX_LAYERS}")

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.float32,
    )
    model.eval()

    quantised: dict[str, tuple] = {}
    packed: dict[str, bytes] = {}
    packed_bytes = 0
    scale_bytes = 0
    dequantised_bytes = 0
    for layer in range(MAX_LAYERS):
        if layer >= layers:
            break
        prefix = f"model.layers.{layer}."
        for tail, _slot in BLOCK_MATRICES:
            full = prefix + tail
            matrix = _load_f32(weights_path, payload_start, tensors[full])
            payload, scales, decoded = _quantise_i4(matrix)
            quantised[full] = (payload, scales)
            packed[full] = payload
            packed_bytes += len(payload)
            scale_bytes += int(scales.size) * 4
            dequantised_bytes += int(decoded.size) * 4
            _set_hf_weight(model, full, decoded)
            del matrix, decoded

    captured: dict[str, list[float]] = {}

    def hook(_module, _args, _kwargs, output):
        captured["cos"] = output[0].detach().reshape(-1).tolist()
        captured["sin"] = output[1].detach().reshape(-1).tolist()

    handle = model.model.rotary_emb.register_forward_hook(hook, with_kwargs=True)
    ids = torch.tensor([tokens], dtype=torch.long)
    with torch.no_grad():
        reference_logits = model(ids).logits
    handle.remove()
    reference = reference_logits[0].reshape(-1).tolist()

    blob, graph_summary = build_graph(
        config, tensors, weights_path, payload_start, tokens,
        captured["cos"], captured["sin"], quantised, packed,
    )
    slots_limit, nodes_limit, _ = plan_probe._profile_limits(SOC_PROFILE)
    exe = plan_probe.build_harness(slots_limit, nodes_limit)
    with tempfile.TemporaryDirectory(prefix="infinfer-minimind-int4-") as tmp:
        tmp_path = pathlib.Path(tmp)
        blob_path = tmp_path / "minimind_i4_forward.infr"
        blob_path.write_bytes(blob)
        dummy_weights = tmp_path / "dummy.bin"
        dummy_weights.write_bytes(b"x")
        logits_path = tmp_path / "logits.f32"
        started = time.perf_counter()
        values = forward_probe._run_harness(exe, blob_path, dummy_weights, logits_path, timeout=900)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if values.get("forward_rc") != 0:
            raise RuntimeError(f"real MiniMind INT4 forward failed: {values}")
        count = int(values.get("forward_leaf_count", 0))
        actual = forward_probe._read_logits(logits_path, int(values.get("forward_leaf_dtype", 0)), count)

    max_abs, mean_abs, actual_argmax, reference_argmax = forward_probe._compare(
        actual, reference, int(b["vocab"]))
    argmax_match = actual_argmax == reference_argmax
    accepted = max_abs <= tolerance and argmax_match
    return {
        "schema_version": 1,
        "metric": "minimind_int4_forward",
        "available": True,
        "host": "zc Linux, CPU",
        "date": datetime.date.today().isoformat(),
        "claim_level": "real-model INT4 weight-only forward accuracy on host; below L4/L5; no chip performance claim",
        "source_script": ".github/project/qa/prep/minimind_int4_probe.py",
        "source_script_sha256": _sha256(pathlib.Path(__file__)),
        "source_harness": ".github/project/qa/prep/minimind_plan_harness.cpp",
        "model": {
            "id": "minimind-3",
            "source": "jingyaogong/minimind-3",
            "architecture": "Qwen3ForCausalLM",
            "dtype": "f16",
            "model_sha256": _sha256(weights_path),
            "parameter_count": sum(plan_probe.tensor_elements(plan_probe.tensor_shape(item))
                                   for item in tensors.values()),
            "weight_bytes": sum(max(0, int((item.get("data_offsets") or [0, 0])[1]) -
                                    int((item.get("data_offsets") or [0, 0])[0]))
                                for item in tensors.values()),
            "tokens": tokens,
            "positions": positions,
        },
        "quantization": {
            "format": "int4-group32-offset8-nibbles",
            "group_size": GROUP,
            "offset": OFFSET,
            "quantized_tensors": len(quantised),
            "packed_weight_bytes": packed_bytes,
            "scale_bytes": scale_bytes,
            "dequantized_f32_bytes": dequantised_bytes,
        },
        "graph": {
            **graph_summary,
            "profile": SOC_PROFILE,
            "leaf_elements": count,
            "workspace_bytes": values.get("preflight_workspace_bytes"),
            "state_bytes": values.get("preflight_state_bytes"),
            "forward_rc": values.get("forward_rc"),
            "forward_constants": values.get("forward_constants"),
            "bound_workspace_used": values.get("bound_workspace_used"),
            "bound_state_used": values.get("bound_state_used"),
            "forward_leaf_dtype": values.get("forward_leaf_dtype"),
        },
        "accuracy": {
            "method": "HuggingFace Qwen3ForCausalLM float32 forward with the same INT4-dequantised linear weights",
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "tolerance_max_abs": tolerance,
            "argmax_actual": actual_argmax,
            "argmax_reference": reference_argmax,
            "argmax_match": argmax_match,
            "accepted": accepted,
        },
        "host_measurement": {
            "harness_elapsed_ms": elapsed_ms,
            "scope": "host wall time for this generated harness run only; not a chip, emulator or L4/L5 performance claim",
        },
        "method": "read real config/safetensors; quantise 56 block matrices to group-32 packed INT4; build a F32 v5 prompt graph with dequantize_i4 boundary nodes; run infr_graph_forward under the SoC profile; compare F32 logits with torch float32 reference on the same decoded weights",
        "not_claimed": (
            "weight-only INT4 storage with F32 activations, not int8/int4 activation or requantisation; "
            "the real-weight probe is a four-token prompt forward while the committed three-step decode-loop "
            "fixture uses the tiny MiniMind weights; no target KAT, silicon timing or L4/L5 performance claim"
        ),
    }


def _write_synthetic_model(directory: pathlib.Path, layers: int = 1) -> None:
    """Reuse the plan probe's synthetic real-Qwen3-shape fixture for self-test."""
    plan_probe._write_synthetic_model(directory, layers=layers)


def _run_synthetic() -> int:
    """Fast structural self-test of the INT4 graph builder and product executor on a tiny model."""
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="infinfer-minimind-int4-selftest-") as tmp:
        root = pathlib.Path(tmp)
        model_dir = root / "model"
        _write_synthetic_model(model_dir, layers=1)
        config = plan_probe.read_config(model_dir)
        weights_path = model_dir / "model.safetensors"
        tensors, payload_start = plan_probe.read_safetensors(weights_path)
        b = plan_probe._expected_config(config)
        quantised = {}
        packed = {}
        for tail, _slot in BLOCK_MATRICES:
            name = f"model.layers.0.{tail}"
            matrix = _load_f32(weights_path, payload_start, tensors[name])
            payload, scales, _decoded = _quantise_i4(matrix)
            quantised[name] = (payload, scales)
            packed[name] = payload
        positions = 2
        head_dim = int(config["head_dim"])
        theta = float(config.get("rope_theta", 1000000.0))
        inv_freq = [1.0 / (theta ** (2.0 * index / head_dim)) for index in range(head_dim // 2)]
        cos: list[float] = []
        sin: list[float] = []
        for position in range(positions):
            angles = [position * value for value in inv_freq]
            row = [math.cos(angle) for angle in angles]
            row += row
            cos.extend(row)
            row = [math.sin(angle) for angle in angles]
            row += row
            sin.extend(row)
        blob, summary = build_graph(
            config, tensors, weights_path, payload_start, [0, 1], cos, sin, quantised, packed)
        blob_path = root / "synthetic_i4.infr"
        blob_path.write_bytes(blob)
        dummy = root / "dummy.bin"
        dummy.write_bytes(b"x")
        logits_path = root / "logits.f32"
        slots, nodes, _ = plan_probe._profile_limits(SOC_PROFILE)
        exe = plan_probe.build_harness(slots, nodes)
        values = forward_probe._run_harness(exe, blob_path, dummy, logits_path)
        if values.get("forward_rc") != 0:
            print(f"[minimind-int4:selftest] FAIL forward_rc={values.get('forward_rc')}")
            return 1
        count = int(values.get("forward_leaf_count", 0))
        if count != positions * int(b["vocab"]):
            print(f"[minimind-int4:selftest] FAIL leaf count {count}")
            return 1
        actual = forward_probe._read_logits(logits_path, int(values.get("forward_leaf_dtype", 0)), count)
        if any(abs(value) > 0.0 for value in actual):
            print("[minimind-int4:selftest] FAIL zero-weight model produced non-zero logits")
            return 1
        print(f"[minimind-int4:selftest] OK nodes={summary['node_count']} "
              f"slots={summary['slot_count']} leaf={count} max_abs=0")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return _run_synthetic()
    reason = _available_reason()
    if args.available:
        if reason is None:
            print("[minimind-int4] available")
            return 0
        print(f"[minimind-int4] NOT available: {reason}")
        return 3
    if reason is not None:
        print(f"[minimind-int4] SKIP: {reason}", file=sys.stderr)
        return 3
    model_dir = pathlib.Path(args.model)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    record = probe(model_dir)
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    if args.output == "-":
        print(text, end="")
        return 0 if record["accuracy"]["accepted"] else 1
    output = DEFAULT_OUTPUT if args.write else pathlib.Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"[minimind-int4] wrote {output} max_abs={record['accuracy']['max_abs']:.6g} "
          f"argmax_match={record['accuracy']['argmax_match']} "
          f"packed={record['quantization']['packed_weight_bytes']} B "
          f"elapsed={record['host_measurement']['harness_elapsed_ms']:.1f} ms")
    return 0 if record["accuracy"]["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
