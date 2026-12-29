#!/usr/bin/env python3
"""Run a real MiniMind-3 F16 prompt forward through the product graph executor.

This is a **local-only, real-model accuracy probe**.  It builds the same Qwen3
decoder graph as ``minimind_plan_probe.py`` with the real external F16 weights,
runs ``infr_graph_forward`` through the SoC profile, and compares the F16 logits
against the HuggingFace Qwen3 reference forward on the same token IDs.

The probe does not claim chip performance, and it does not exercise the
decode-with-cache loop; it is the forward half that turns the structural plan
record into a real-model numerical claim.

Usage:
    ~/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_forward_probe.py --available
    ~/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_forward_probe.py --write
    python3 .github/project/qa/prep/minimind_forward_probe.py --selftest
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
import subprocess
import sys
import tempfile

MAX_VOCAB = 1_000_000
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import minimind_plan_probe as plan_probe  # noqa: E402

ROOT = plan_probe.ROOT
DEFAULT_MODEL = plan_probe.DEFAULT_MODEL
DEFAULT_OUTPUT = ROOT / "workspace" / "audit" / "minimind-forward-report.json"
SOC_PROFILE = plan_probe.SOC_PROFILE
TOKENS = [1, 5, 9, 3]
POSITIONS = len(TOKENS)
LEAF_F32 = 1  # infr_dtype values printed by the harness
LEAF_F16 = 6
MAX_ABS_TOLERANCE = 0.1


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _rope_tables(config: dict, positions: int, head_dim: int) -> tuple[list[float], list[float]]:
    """Compute Qwen3 full-RoPE cos/sin tables without importing torch."""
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
    return cos, sin


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _run_harness(exe: pathlib.Path, blob_path: pathlib.Path, weights_path: pathlib.Path,
                 logits_path: pathlib.Path, timeout: int = 240) -> dict:
    done = subprocess.run(
        [str(exe), str(blob_path), str(weights_path), str(logits_path)],
        capture_output=True, text=True, check=False, timeout=timeout,
    )
    values: dict[str, object] = {}
    for line in done.stdout.splitlines():
        if "=" not in line:
            continue
        key, raw = line.split("=", 1)
        try:
            values[key] = int(raw)
        except ValueError:
            values[key] = raw
    if done.returncode != 0 or "open_rc" not in values:
        raise RuntimeError("minimind forward harness failed: " +
                           (done.stderr.strip() or done.stdout.strip()))
    return values


def _read_logits(path: pathlib.Path, dtype_code: int, count: int) -> list[float]:
    raw = path.read_bytes()
    if dtype_code == LEAF_F16:
        if len(raw) != count * 2:
            raise ValueError(f"logits dump is {len(raw)} B, expected {count * 2} B")
        return list(struct.unpack(f"<{count}e", raw))
    if dtype_code == LEAF_F32:
        if len(raw) != count * 4:
            raise ValueError(f"logits dump is {len(raw)} B, expected {count * 4} B")
        return list(struct.unpack(f"<{count}f", raw))
    raise ValueError(f"unsupported leaf dtype code {dtype_code}")


def _reference_logits(model_dir: pathlib.Path, tokens: list[int]) -> tuple[list[float], list[float], list[float]]:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.float32,
    )
    model.eval()
    captured: dict[str, list[float]] = {}

    def hook(_module, _args, _kwargs, output):
        captured["cos"] = output[0].detach().reshape(-1).tolist()
        captured["sin"] = output[1].detach().reshape(-1).tolist()

    handle = model.model.rotary_emb.register_forward_hook(hook, with_kwargs=True)
    ids = torch.tensor([tokens], dtype=torch.long)
    with torch.no_grad():
        logits = model(ids).logits
    handle.remove()
    return logits[0].reshape(-1).tolist(), captured["cos"], captured["sin"]


def _compare(actual: list[float], reference: list[float],
             vocab: int) -> tuple[float, float, list[int], list[int]]:
    if not isinstance(vocab, int) or not 1 <= vocab <= MAX_VOCAB:
        raise ValueError(f"vocab size {vocab!r} is outside 1..{MAX_VOCAB}")
    if len(actual) != len(reference):
        raise ValueError(f"logits length {len(actual)} != reference {len(reference)}")
    max_abs = 0.0
    mean_abs = 0.0
    actual_argmax: list[int] = []
    reference_argmax: list[int] = []
    for position in range(len(actual) // vocab):
        offset = position * vocab
        slice_actual = actual[offset:offset + vocab]
        slice_reference = reference[offset:offset + vocab]
        actual_argmax.append(max(enumerate(slice_actual), key=lambda item: item[1])[0])
        reference_argmax.append(max(enumerate(slice_reference), key=lambda item: item[1])[0])
    for got, expected in zip(actual, reference):
        diff = abs(got - expected)
        max_abs = max(max_abs, diff)
        mean_abs += diff
    mean_abs /= max(1, len(actual))
    return max_abs, mean_abs, actual_argmax, reference_argmax


def _run_synthetic() -> int:
    with tempfile.TemporaryDirectory(prefix="infinfer-minimind-forward-selftest-") as tmp:
        root = pathlib.Path(tmp)
        model_dir = root / "model"
        plan_probe._write_synthetic_model(model_dir, layers=1)
        config = plan_probe.read_config(model_dir)
        tensors, payload_start = plan_probe.read_safetensors(model_dir / "model.safetensors")
        positions = 2
        head_dim = int(config["head_dim"])
        cos, sin = _rope_tables(config, positions, head_dim)
        builder = plan_probe.GraphBuilder(
            config, tensors, model_dir / "model.safetensors", payload_start,
            positions=positions, tokens=[0, 1], cos=cos, sin=sin,
        )
        container, summary = builder.build()
        blob_path = root / "synthetic.infr"
        blob_path.write_bytes(container)
        logits_path = root / "logits.f16"
        slots, nodes, _ = plan_probe._profile_limits(SOC_PROFILE)
        exe = plan_probe.build_harness(slots, nodes)
        values = _run_harness(exe, blob_path, model_dir / "model.safetensors", logits_path)
        if values.get("forward_rc") != 0:
            print(f"[minimind-forward:selftest] FAIL forward_rc={values.get('forward_rc')}")
            return 1
        count = int(values.get("forward_leaf_count", 0))
        actual = _read_logits(logits_path, int(values.get("forward_leaf_dtype", 0)), count)
        if any(abs(value) > 0.0 for value in actual):
            print("[minimind-forward:selftest] FAIL zero-weight model produced non-zero logits")
            return 1
        if count != positions * int(config["vocab_size"]):
            print(f"[minimind-forward:selftest] FAIL leaf count {count}")
            return 1
        print(f"[minimind-forward:selftest] OK nodes={summary['node_count']} "
              f"slots={summary['slot_count']} leaf={count} max_abs=0")
    return 0


def probe(model_dir: pathlib.Path, tokens: list[int] | None = None,
          tolerance: float = MAX_ABS_TOLERANCE) -> dict:
    tokens = list(TOKENS if tokens is None else tokens)
    positions = len(tokens)
    config = plan_probe.read_config(model_dir)
    weights_path = model_dir / "model.safetensors"
    tensors, payload_start = plan_probe.read_safetensors(weights_path)
    reference, cos, sin = _reference_logits(model_dir, tokens)
    builder = plan_probe.GraphBuilder(
        config, tensors, weights_path, payload_start, positions=positions,
        tokens=tokens, cos=cos, sin=sin,
    )
    container, graph_summary = builder.build()
    with tempfile.TemporaryDirectory(prefix="infinfer-minimind-forward-") as tmp:
        tmp_path = pathlib.Path(tmp)
        blob_path = tmp_path / "minimind_f16_forward.infr"
        blob_path.write_bytes(container)
        logits_path = tmp_path / "logits.f16"
        slots, nodes, _ = plan_probe._profile_limits(SOC_PROFILE)
        exe = plan_probe.build_harness(slots, nodes)
        values = _run_harness(exe, blob_path, weights_path, logits_path)
        if values.get("forward_rc") != 0:
            raise RuntimeError(f"real MiniMind forward failed: forward_rc={values.get('forward_rc')} "
                               f"constants={values.get('forward_constants')}")
        count = int(values.get("forward_leaf_count", 0))
        actual = _read_logits(logits_path, int(values.get("forward_leaf_dtype", 0)), count)
    vocab = int(config.get("vocab_size", 6400))
    max_abs, mean_abs, actual_argmax, reference_argmax = _compare(actual, reference, vocab)
    argmax_match = actual_argmax == reference_argmax
    accepted = max_abs <= tolerance and argmax_match
    return {
        "schema_version": 1,
        "metric": "minimind_forward_f16",
        "available": True,
        "host": "zc Linux, CPU",
        "date": datetime.date.today().isoformat(),
        "claim_level": "real-model F16 forward accuracy on host; below L4/L5; no chip performance claim",
        "source_script": ".github/project/qa/prep/minimind_forward_probe.py",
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
            "weight_bytes": sum(
                max(0, int((item.get("data_offsets") or [0, 0])[1]) -
                    int((item.get("data_offsets") or [0, 0])[0]))
                for item in tensors.values()
            ),
            "tokens": tokens,
            "positions": positions,
        },
        "graph": {
            **graph_summary,
            "profile": SOC_PROFILE,
            "leaf_elements": count,
            "forward_rc": values.get("forward_rc"),
            "forward_constants": values.get("forward_constants"),
            "bound_workspace_used": values.get("bound_workspace_used"),
            "bound_state_used": values.get("bound_state_used"),
            "forward_leaf_dtype": values.get("forward_leaf_dtype"),
        },
        "accuracy": {
            "method": "HuggingFace Qwen3ForCausalLM float32 reference forward; library computes F16 storage with fp32 arithmetic",
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "tolerance_max_abs": tolerance,
            "argmax_actual": actual_argmax,
            "argmax_reference": reference_argmax,
            "argmax_match": argmax_match,
            "accepted": accepted,
        },
        "method": "read real config/safetensors; build F16 v8 prompt graph with real token IDs and RoPE tables; bind external weights; infr_graph_forward under SoC profile; compare F16 logits with torch float32 reference",
        "not_claimed": "no decode-with-cache step, no full-sequence accuracy benchmark, no silicon timing or L4/L5 performance claim",
    }


def _available_reason() -> str | None:
    if not (DEFAULT_MODEL / "config.json").is_file() or not (DEFAULT_MODEL / "model.safetensors").is_file():
        return f"missing real MiniMind model under {DEFAULT_MODEL}"
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return f"torch/transformers unavailable: {exc}"
    if shutil.which(os.environ.get("CC", "cc")) is None or shutil.which(os.environ.get("CXX", "c++")) is None:
        return "no host C/C++ compiler found"
    return None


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
            print("[minimind-forward] available")
            return 0
        print(f"[minimind-forward] NOT available: {reason}")
        return 3
    if reason is not None:
        print(f"[minimind-forward] SKIP: {reason}", file=sys.stderr)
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
    print(f"[minimind-forward] wrote {output} max_abs={record['accuracy']['max_abs']:.6g} "
          f"argmax_match={record['accuracy']['argmax_match']}")
    return 0 if record["accuracy"]["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
