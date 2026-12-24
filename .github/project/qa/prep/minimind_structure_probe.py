#!/usr/bin/env python3
"""Read-only structural trigger probe for a real HuggingFace MiniMind model.

This is a **local-only, read-only inventory**, not an importer and not a plan
claim.  It answers three questions before spending implementation time on a
trigger-gated feature:

1. What real tensors/weights are present (dtype, parameter count, roles)?
2. Which product importer/format path can consume them today?
3. Which matrix/profile/trigger boundaries would a real graph hit once an
   importer exists?

The probe never reads tensor payloads or performs inference.  It parses the
safetensors header, config.json and the public importer table, and writes a JSON
record (default ``workspace/audit/minimind-structure-probe.json``).  A checkout
without the local model exits 3 with a named reason, matching the local-heavy
convention of the profile sweep.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
DEFAULT_MODEL = ROOT / "workspace" / "models" / "minimind-3"
DEFAULT_OUTPUT = ROOT / "workspace" / "audit" / "minimind-structure-probe.json"
IMPORT_INIT = ROOT / "api" / "infinfer_import" / "__init__.py"


def _as_int(value, default=0):
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def read_config(model_dir: pathlib.Path) -> dict:
    path = model_dir / "config.json"
    if not path.is_file():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def read_safetensors_header(path: pathlib.Path) -> tuple[dict, int]:
    """Return tensor records and total payload bytes without reading weights."""
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ValueError("safetensors header length is truncated")
        header_len = struct.unpack("<Q", raw_len)[0]
        raw = handle.read(header_len)
        if len(raw) != header_len:
            raise ValueError("safetensors header is truncated")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    tensors = {name: record for name, record in header.items()
               if name != "__metadata__" and isinstance(record, dict)}
    payload = 0
    for record in tensors.values():
        offsets = record.get("data_offsets")
        if isinstance(offsets, list) and len(offsets) == 2:
            payload += max(0, int(offsets[1]) - int(offsets[0]))
    return tensors, payload


def classify_tensors(tensors: dict) -> dict:
    roles = collections.Counter()
    dtypes = collections.Counter()
    params = 0
    for name, record in tensors.items():
        dtype = record.get("dtype")
        if isinstance(dtype, str):
            dtypes[dtype] += 1
        shape = record.get("shape")
        if isinstance(shape, list):
            count = 1
            for dim in shape:
                if isinstance(dim, int) and dim >= 0:
                    count *= dim
            params += count
        if name == "model.embed_tokens.weight":
            roles["embedding"] += 1
        elif name == "model.norm.weight":
            roles["final_norm"] += 1
        elif name.endswith("input_layernorm.weight"):
            roles["input_norm"] += 1
        elif name.endswith("post_attention_layernorm.weight"):
            roles["post_attention_norm"] += 1
        elif name.endswith("q_norm.weight"):
            roles["q_norm"] += 1
        elif name.endswith("k_norm.weight"):
            roles["k_norm"] += 1
        elif any(name.endswith(suffix) for suffix in (
                "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                "gate_proj.weight", "up_proj.weight", "down_proj.weight")):
            roles["linear_weight"] += 1
        else:
            roles["other"] += 1
    return {
        "tensor_count": len(tensors),
        "parameter_count": params,
        "weight_bytes": sum(
            max(0, int((record.get("data_offsets") or [0, 0])[1])
                - int((record.get("data_offsets") or [0, 0])[0]))
            for record in tensors.values()),
        "dtypes": dict(sorted(dtypes.items())),
        "roles": dict(sorted(roles.items())),
    }


def importer_surface() -> dict:
    """Read the public importer entry points without executing ONNX/TFLite."""
    names = []
    try:
        tree = ast.parse(IMPORT_INIT.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        if isinstance(node.value, (ast.List, ast.Tuple)):
                            names = [elt.value for elt in node.value.elts
                                     if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
    except (OSError, SyntaxError):
        names = []
    lower = " ".join(names).lower()
    return {
        "entry_points": sorted(names),
        "supports_onnx": "onnx" in lower,
        "supports_tflite": "tflite" in lower,
        "supports_safetensors": "safetensor" in lower,
        "supports_huggingface": "huggingface" in lower or "transformers" in lower,
    }


def matrix_f16_readiness() -> dict:
    """Report matrix declarations for the operator rows MiniMind needs."""
    try:
        import yaml  # type: ignore[import-not-found]
        matrix = yaml.safe_load((ROOT / "src" / "kernel" / "matrix.yml").read_text(encoding="utf-8"))
    except (ImportError, OSError, ValueError):
        return {"available": False, "rows": {}}
    kernels = matrix.get("kernels") if isinstance(matrix, dict) else {}
    composed = matrix.get("composed") if isinstance(matrix, dict) else {}
    kernels = kernels if isinstance(kernels, dict) else {}
    composed = composed if isinstance(composed, dict) else {}
    rows = {}
    for name in ("embedding", "rms_norm", "rope", "attention", "matmul", "fc",
                 "add", "mul", "sigmoid"):
        row = kernels.get(name) or composed.get(name)
        if not isinstance(row, dict):
            rows[name] = {"declared": False, "fp16_none": False, "scalar": None}
            continue
        cells = row.get("dtype_quant") or []
        fp16_none = any(isinstance(cell, list) and len(cell) == 2
                        and cell[0] == "fp16" and cell[1] == "none"
                        for cell in cells)
        tiers = row.get("tiers")
        scalar = tiers.get("scalar") if isinstance(tiers, dict) else None
        rows[name] = {
            "declared": True,
            "kind": "kernel" if name in kernels else "composed",
            "fp16_none": fp16_none,
            "scalar": scalar,
            "uses": row.get("uses") if isinstance(row.get("uses"), list) else None,
        }
    return {"available": True, "rows": rows}


def projected_graph(config: dict) -> dict:
    """Projected node shape from the Qwen3 config; explicitly an estimate."""
    layers = _as_int(config.get("num_hidden_layers"), 0)
    per_layer = {
        "rms_norm": 4,   # input, post-attention, q_norm, k_norm
        "fc": 7,         # q/k/v/o + gate/up/down projections
        "rope": 2,       # q and k rotations
        "attention": 1,
        "add": 2,        # attention and MLP residuals
        "sigmoid": 1,    # SiLU decomposition
        "mul": 1,        # SiLU decomposition
    }
    per_layer_total = sum(per_layer.values())
    by_op = {name: count * layers for name, count in per_layer.items()}
    by_op["embedding"] = 1
    by_op["rms_norm"] = by_op.get("rms_norm", 0) + 1  # final norm
    by_op["fc"] = by_op.get("fc", 0) + 1  # lm_head (tied embedding weight in this config)
    return {
        "basis": "tensor inventory + Qwen3 config; no translated blob exists yet",
        "layers": layers,
        "per_layer_nodes": per_layer_total,
        "projected_nodes": sum(by_op.values()),
        "by_op": by_op,
    }


def probe(model_dir: pathlib.Path) -> dict:
    config = read_config(model_dir)
    safetensors = model_dir / "model.safetensors"
    if not safetensors.is_file():
        return {
            "schema_version": 1,
            "probe": "minimind-3-structure",
            "available": False,
            "reason": f"missing safetensors at {safetensors}",
        }
    tensors, payload = read_safetensors_header(safetensors)
    inventory = classify_tensors(tensors)
    importer = importer_surface()
    config_summary = {
        "architectures": config.get("architectures"),
        "model_type": config.get("model_type"),
        "dtype": config.get("dtype"),
        "num_hidden_layers": _as_int(config.get("num_hidden_layers")),
        "hidden_size": _as_int(config.get("hidden_size")),
        "intermediate_size": _as_int(config.get("intermediate_size")),
        "vocab_size": _as_int(config.get("vocab_size")),
        "num_attention_heads": _as_int(config.get("num_attention_heads")),
        "num_key_value_heads": _as_int(config.get("num_key_value_heads")),
        "head_dim": _as_int(config.get("head_dim")),
        "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
    }
    blockers = []
    if not importer["supports_safetensors"] and not importer["supports_huggingface"]:
        blockers.append({
            "id": "importer_missing_safetensors",
            "detail": "public importer exports only ONNX/TFLite entry points; no HuggingFace safetensors reader exists",
        })
    graph_sources = [path for ext in ("onnx", "tflite")
                     for path in model_dir.glob(f"*.{ext}")]
    if not graph_sources:
        blockers.append({
            "id": "no_onnx_tflite_source",
            "detail": "the local model directory carries only HF safetensors/tokenizer files",
        })
    if inventory["dtypes"] and "BF16" not in inventory["dtypes"]:
        blockers.append({
            "id": "not_bf16",
            "detail": f"tensor dtypes are {sorted(inventory['dtypes'])}; this model cannot satisfy the D-05/C-06 BF16 trigger",
        })
    projected = projected_graph(config)
    return {
        "schema_version": 1,
        "probe": "minimind-3-structure",
        "available": True,
        "claim_level": "structural inventory only; no import, runtime, or performance claim",
        "model_dir": str(model_dir),
        "config": config_summary,
        "inventory": {**inventory, "safetensors_payload_bytes": payload},
        "importer": importer,
        "projected_graph": projected,
        "matrix_f16": matrix_f16_readiness(),
        "blockers": blockers,
        "trigger_notes": {
            "C-01/C-02/C-05": "a real plan report cannot be produced until an importer or ONNX/TFLite artifact exists; projected node count is an inventory estimate only",
            "C-02 prepack": "plan prepack_bytes currently counts row-major F32 conv2d filters; this model has F16 linear weights, so current accounting would report 0 bytes and is not evidence for F16 linear layout planning",
            "D-05/C-06 BF16": "local weights are F16, not BF16; BF16 remains untriggered by this fixture",
            "profile capacity": "projected_nodes may exceed small target profiles (cortex-m23-32k=32, cortex-m4-qemu=64) while fitting default 256; re-check only after real translation",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="local MiniMind-HF directory")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="JSON record path")
    parser.add_argument("--available", action="store_true", help="exit 3 when the local model is absent")
    args = parser.parse_args()
    model_dir = pathlib.Path(args.model)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    result = probe(model_dir)
    if args.available:
        if result.get("available"):
            print("[minimind-probe] available")
            return 0
        print(f"[minimind-probe] NOT available: {result.get('reason', 'unknown reason')}")
        return 3
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output == "-":
        print(text, end="")
    else:
        output = pathlib.Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(f"[minimind-probe] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
