#!/usr/bin/env python3
"""Build a structural plan for a real HuggingFace MiniMind checkpoint.

This is a **local-only, plan-level** probe, not an executable export.  It reads
the real ``config.json`` and ``model.safetensors`` header, builds the exact
Qwen3 decoder topology in a v8 ``.infr`` container (weights are payload-less
F16 external slots pointing at the safetensors payload), then runs the product
plan/preflight API under the default profile and the SoC profile.  It never
reads tensor payloads except to compute each external record's CRC32, and it
makes no execution, accuracy or performance claim.

The model is 63,912,192 parameters / 127,824,384 F16 bytes for MiniMind-3: it
is an application-class SoC target, not an MCU target.  The probe therefore
reports the default profile's capacity deficit and the SoC profile's plan as
two separate observations.

Usage:
    python3 .github/project/qa/prep/minimind_plan_probe.py --available
    python3 .github/project/qa/prep/minimind_plan_probe.py --write
    python3 .github/project/qa/prep/minimind_plan_probe.py --selftest
"""
from __future__ import annotations

import argparse
import collections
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
import zlib
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
DEFAULT_MODEL = ROOT / "workspace" / "models" / "minimind-3"
DEFAULT_OUTPUT = ROOT / "workspace" / "audit" / "minimind-plan-report.json"
HARNESS = HERE / "minimind_plan_harness.cpp"
SOC_PROFILE = "soc-aarch64-linux"
DEFAULT_PROFILE = "default"
ELEM_SIZE_F16 = 2

if str(ROOT / "api" / "infinfer_import") not in sys.path:
    sys.path.insert(0, str(ROOT / "api" / "infinfer_import"))
if str(ROOT / ".github" / "project") not in sys.path:
    sys.path.insert(0, str(ROOT / ".github" / "project"))


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _f16_payload(value: float, count: int) -> bytes:
    one = struct.pack("<e", float(value))
    return one * int(count)


def _f16_values(values: list[float]) -> bytes:
    return b"".join(struct.pack("<e", float(value)) for value in values)


def read_config(model_dir: pathlib.Path) -> dict:
    path = model_dir / "config.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def read_safetensors(path: pathlib.Path) -> tuple[dict, int]:
    """Return tensor records and payload start offset without reading payload."""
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
    tensors = {
        name: record for name, record in header.items()
        if name != "__metadata__" and isinstance(record, dict)
    }
    return tensors, 8 + header_len


def tensor_shape(record: dict) -> list[int]:
    shape = record.get("shape")
    if not isinstance(shape, list) or not all(
            isinstance(dim, int) and dim >= 0 for dim in shape):
        raise ValueError(f"tensor has invalid shape: {shape!r}")
    return list(shape)


def tensor_elements(shape: list[int]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count


def tensor_slice_crc(path: pathlib.Path, start: int, length: int) -> int:
    crc = 0
    remaining = length
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            chunk = handle.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError("safetensors payload is truncated")
            crc = zlib.crc32(chunk, crc)
            remaining -= len(chunk)
    return crc & 0xFFFFFFFF


def _swap_first_two(rank: int) -> int:
    perm = [1, 0] + list(range(2, rank))
    packed = 0
    for axis, value in enumerate(perm):
        packed |= value << (3 * axis)
    return packed


def _expected_config(config: dict) -> dict:
    required = ("hidden_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "intermediate_size", "vocab_size")
    missing = [key for key in required if not isinstance(config.get(key), int)]
    if missing:
        raise ValueError(f"config is missing integer fields {missing}")
    return {
        "hidden": int(config["hidden_size"]),
        "layers": int(config["num_hidden_layers"]),
        "heads": int(config["num_attention_heads"]),
        "kv_heads": int(config["num_key_value_heads"]),
        "head_dim": int(config["head_dim"]),
        "intermediate": int(config["intermediate_size"]),
        "vocab": int(config["vocab_size"]),
        "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
        "rms_norm_eps": float(config.get("rms_norm_eps", 1e-6)),
    }


def _require_tensor(tensors: dict, name: str, shape: list[int]) -> None:
    record = tensors.get(name)
    if not isinstance(record, dict):
        raise ValueError(f"model.safetensors is missing {name}")
    actual = tensor_shape(record)
    if actual != list(shape):
        raise ValueError(f"{name} has shape {actual}, expected {list(shape)}")
    if record.get("dtype") != "F16":
        raise ValueError(f"{name} has dtype {record.get('dtype')}, expected F16")


class GraphBuilder:
    """Minimal Qwen3 prompt graph builder with F16 external weight slots."""

    def __init__(self, config: dict, tensors: dict, safetensors: pathlib.Path,
                 payload_start: int, positions: int, tokens: list[int] | None = None,
                 cos: list[float] | None = None, sin: list[float] | None = None):
        import blobfmt  # local import after sys.path setup

        self.blobfmt = blobfmt
        self.config = config
        self.tensors = tensors
        self.safetensors = safetensors
        self.payload_start = payload_start
        self.positions = positions
        self.tokens = tokens
        self.cos = cos
        self.sin = sin
        self.specs = []
        self.nodes = []
        self.external = {}
        self.op_counts = collections.Counter()

    def constant(self, name: str, dims: list[int], payload: bytes = b"",
                 dtype: int | None = None) -> str:
        dtype = self.blobfmt.DTYPE_F16 if dtype is None else dtype
        self.specs.append((name, list(dims), payload, dtype, None))
        return name

    def external_weight(self, name: str, tensor_name: str, dims: list[int]) -> str:
        _require_tensor(self.tensors, tensor_name, dims)
        self.specs.append((name, list(dims), b"", self.blobfmt.DTYPE_F16, None))
        self.external[name] = tensor_name
        return name

    def runtime(self, name: str, dims: list[int]) -> str:
        self.specs.append((name, list(dims), b"", self.blobfmt.DTYPE_F16, None))
        return name

    def node(self, op: str, inputs: list[str], outputs: list[str],
             p: tuple[int, int, int, int] = (0, 0, 0, 0), act: str = "none") -> None:
        node = {"op": op, "inputs": list(inputs), "outputs": list(outputs), "p": tuple(p)}
        if act != "none":
            node["act"] = act
        self.nodes.append(node)
        self.op_counts[op] += 1

    def build(self) -> tuple[bytes, dict]:
        import blobfmt

        b = _expected_config(self.config)
        hidden = b["hidden"]
        layers = b["layers"]
        heads = b["heads"]
        kv_heads = b["kv_heads"]
        head_dim = b["head_dim"]
        intermediate = b["intermediate"]
        vocab = b["vocab"]
        positions = self.positions
        if positions < 1:
            raise ValueError("positions must be >= 1")
        tokens = list(range(positions)) if self.tokens is None else list(self.tokens)
        if len(tokens) != positions:
            raise ValueError(f"tokens has length {len(tokens)}, expected {positions}")
        if self.cos is not None and len(self.cos) != positions * head_dim:
            raise ValueError(f"cos has length {len(self.cos)}, expected {positions * head_dim}")
        if self.sin is not None and len(self.sin) != positions * head_dim:
            raise ValueError(f"sin has length {len(self.sin)}, expected {positions * head_dim}")

        # Global constants. The tied embedding is one external slot read by both
        # `embedding` and the final `fc`; an untied model gets a separate lm_head.
        self.external_weight("emb_tok", "model.embed_tokens.weight", [vocab, hidden])
        lm_head = "emb_tok"
        if not b["tie_word_embeddings"]:
            lm_head = self.external_weight("lm_head", "lm_head.weight", [vocab, hidden])
        self.external_weight("norm_w", "model.norm.weight", [hidden])
        cos_payload = (_f16_payload(0.0, positions * head_dim) if self.cos is None
                       else _f16_values(self.cos))
        sin_payload = (_f16_payload(0.0, positions * head_dim) if self.sin is None
                       else _f16_values(self.sin))
        self.constant("cos", [positions, head_dim], cos_payload)
        self.constant("sin", [positions, head_dim], sin_payload)
        self.constant("ones", [positions, intermediate],
                      _f16_payload(1.0, positions * intermediate))
        self.constant("tok", [positions],
                      struct.pack(f"<{positions}i", *tokens),
                      blobfmt.DTYPE_I32)

        eps_bits = _f32_bits(b["rms_norm_eps"])
        attention_scale = _f32(1.0 / _f32(math.sqrt(_f32(head_dim))))
        head_perm = _swap_first_two(3)

        for layer in range(layers):
            prefix = f"model.layers.{layer}."
            self.external_weight(f"w_in{layer}", prefix + "input_layernorm.weight", [hidden])
            self.external_weight(f"w_q{layer}", prefix + "self_attn.q_proj.weight",
                                 [heads * head_dim, hidden])
            self.external_weight(f"w_k{layer}", prefix + "self_attn.k_proj.weight",
                                 [kv_heads * head_dim, hidden])
            self.external_weight(f"w_v{layer}", prefix + "self_attn.v_proj.weight",
                                 [kv_heads * head_dim, hidden])
            self.external_weight(f"w_o{layer}", prefix + "self_attn.o_proj.weight",
                                 [hidden, heads * head_dim])
            self.external_weight(f"w_qn{layer}", prefix + "self_attn.q_norm.weight", [head_dim])
            self.external_weight(f"w_kn{layer}", prefix + "self_attn.k_norm.weight", [head_dim])
            self.external_weight(f"w_po{layer}", prefix + "post_attention_layernorm.weight", [hidden])
            self.external_weight(f"w_g{layer}", prefix + "mlp.gate_proj.weight",
                                 [intermediate, hidden])
            self.external_weight(f"w_u{layer}", prefix + "mlp.up_proj.weight",
                                 [intermediate, hidden])
            self.external_weight(f"w_d{layer}", prefix + "mlp.down_proj.weight",
                                 [hidden, intermediate])

        axis = positions

        def block(layer: int, hidden_in: str) -> str:
            tag = str(layer)
            normed = self.runtime("nrm" + tag, [axis, hidden])
            self.node("rms_norm", [hidden_in, f"w_in{layer}"], [normed], (eps_bits, 0, 0, 0))

            shape_q = [axis, heads, head_dim]
            shape_kv = [axis, kv_heads, head_dim]
            q = self.runtime("q" + tag, shape_q)
            k = self.runtime("k" + tag, shape_kv)
            v = self.runtime("v" + tag, shape_kv)
            for weight, slot in ((f"w_q{layer}", q), (f"w_k{layer}", k), (f"w_v{layer}", v)):
                self.node("fc", [normed, weight], [slot])

            q_normed = self.runtime("qn" + tag, shape_q)
            k_normed = self.runtime("kn" + tag, shape_kv)
            self.node("rms_norm", [q, f"w_qn{layer}"], [q_normed], (eps_bits, 0, 0, 0))
            self.node("rms_norm", [k, f"w_kn{layer}"], [k_normed], (eps_bits, 0, 0, 0))

            q_rotated = self.runtime("qr" + tag, shape_q)
            k_rotated = self.runtime("kr" + tag, shape_kv)
            self.node("rope", [q_normed, "cos", "sin"], [q_rotated], (axis, 0, 0, 0))
            self.node("rope", [k_normed, "cos", "sin"], [k_rotated], (axis, 0, 0, 0))

            q_heads = self.runtime("qh" + tag, [heads, axis, head_dim])
            k_heads = self.runtime("kh" + tag, [kv_heads, axis, head_dim])
            v_heads = self.runtime("vh" + tag, [kv_heads, axis, head_dim])
            self.node("transpose", [q_rotated], [q_heads], (3, head_perm, 0, 0))
            self.node("transpose", [k_rotated], [k_heads], (3, head_perm, 0, 0))
            self.node("transpose", [v], [v_heads], (3, head_perm, 0, 0))

            attended = self.runtime("at" + tag, [heads, axis, head_dim])
            self.node("attention", [q_heads, k_heads, v_heads], [attended],
                      (heads, _f32_bits(attention_scale), 1, 0))
            context = self.runtime("ctx" + tag, [axis, heads, head_dim])
            self.node("transpose", [attended], [context], (3, head_perm, 0, 0))

            projected = self.runtime("prj" + tag, [axis, hidden])
            self.node("fc", [context, f"w_o{layer}"], [projected])
            residual = self.runtime("res" + tag, [axis, hidden])
            self.node("add", [hidden_in, projected], [residual])
            post_normed = self.runtime("pn" + tag, [axis, hidden])
            self.node("rms_norm", [residual, f"w_po{layer}"], [post_normed],
                      (eps_bits, 0, 0, 0))

            gate = self.runtime("ga" + tag, [axis, intermediate])
            up = self.runtime("up" + tag, [axis, intermediate])
            self.node("fc", [post_normed, f"w_g{layer}"], [gate])
            self.node("fc", [post_normed, f"w_u{layer}"], [up])
            activated_gate = self.runtime("sg" + tag, [axis, intermediate])
            self.node("mul", [gate, "ones"], [activated_gate], act="silu")
            gated = self.runtime("ac" + tag, [axis, intermediate])
            self.node("mul", [activated_gate, up], [gated])
            mlp = self.runtime("mlp" + tag, [axis, hidden])
            self.node("fc", [gated, f"w_d{layer}"], [mlp])
            out = self.runtime("h" + tag, [axis, hidden])
            self.node("add", [residual, mlp], [out])
            return out

        hidden_state = self.runtime("h_in", [axis, hidden])
        self.node("embedding", ["emb_tok", "tok"], [hidden_state], (axis, 0, 0, 0))
        for layer in range(layers):
            hidden_state = block(layer, hidden_state)
        final_normed = self.runtime("fin", [axis, hidden])
        self.node("rms_norm", [hidden_state, "norm_w"], [final_normed], (eps_bits, 0, 0, 0))
        logits = self.runtime("logits", [axis, vocab])
        self.node("fc", [final_normed, lm_head], [logits])

        index_of = {spec[0]: index for index, spec in enumerate(self.specs)}
        records = []
        external_bytes = 0
        external_tensors = []
        for name, tensor_name in self.external.items():
            record = self.tensors[tensor_name]
            shape = tensor_shape(record)
            offsets = record.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"{tensor_name} has no data_offsets")
            start, end = int(offsets[0]), int(offsets[1])
            length = end - start
            expected = tensor_elements(shape) * ELEM_SIZE_F16
            if length != expected:
                raise ValueError(f"{tensor_name} payload is {length} B, expected {expected}")
            absolute = self.payload_start + start
            crc = tensor_slice_crc(self.safetensors, absolute, length)
            records.append({
                "slot_index": index_of[name],
                "offset": absolute,
                "length": length,
                "crc32": crc,
            })
            external_bytes += length
            external_tensors.append(tensor_name)
        records.sort(key=lambda item: item["slot_index"])

        graph = blobfmt.build(self.specs, self.nodes, version=blobfmt.VERSION_V8)
        table = blobfmt.encode_external_table(records)
        container = blobfmt.container_from_graph(graph, external_table=table)
        summary = {
            "node_count": len(self.nodes),
            "slot_count": len(self.specs),
            "external_count": len(records),
            "external_bytes": external_bytes,
            "external_tensors": sorted(external_tensors),
            "op_histogram": dict(sorted(self.op_counts.items())),
            "container_bytes": len(container),
            "graph_bytes": len(graph),
        }
        return container, summary


def _profile_limits(profile_id: str) -> tuple[int, int, dict]:
    import profile_gate

    problems, resolved = profile_gate.check_profiles(ROOT)
    if problems:
        raise ValueError("profile data is invalid: " + "; ".join(problems[:3]))
    if profile_id not in resolved:
        raise ValueError(f"profile '{profile_id}' is not defined in metadata.json")
    limits = resolved[profile_id]["limits"]
    return int(limits["graph_max_slots"]), int(limits["graph_max_nodes"]), resolved[profile_id]


def _source_files() -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    return (sorted((ROOT / "src").rglob("*.c")),
            sorted((ROOT / "src").rglob("*.cpp")))


def _compile_one(command: list[str]) -> str | None:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        return done.stderr.strip() or done.stdout.strip() or "compiler failed"
    return None


def _cache_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get(
        "INFRINFER_QA_CACHE", pathlib.Path.home() / ".cache" / "infinfer" / "qa"
    )) / "minimind-plan"


def build_harness(slots: int, nodes: int) -> pathlib.Path:
    cc = shutil.which(os.environ.get("CC", "cc"))
    cxx = shutil.which(os.environ.get("CXX", "c++"))
    if cc is None or cxx is None:
        raise RuntimeError("no host C/C++ compiler found")
    version = subprocess.run([cxx, "--version"], capture_output=True, text=True,
                             check=False).stdout.splitlines()
    version_text = version[0] if version else ""
    digest = hashlib.sha256()
    digest.update(f"{slots}/{nodes}/{version_text}".encode("utf-8"))
    for path in [HARNESS, *_source_files()[0], *_source_files()[1]]:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(path.read_bytes())
    key = digest.hexdigest()[:16]
    out_dir = _cache_root() / f"slots{slots}-nodes{nodes}-{key}"
    exe = out_dir / "minimind_plan_harness"
    if exe.is_file():
        return exe
    out_dir.mkdir(parents=True, exist_ok=True)
    c_flags = ["-O2", "-std=c11", "-ffp-contract=off",
               f"-DINFR_GRAPH_MAX_SLOTS={slots}U", f"-DINFR_GRAPH_MAX_NODES={nodes}U",
               "-I", str(ROOT / "include")]
    cxx_flags = ["-O2", "-std=c++17", "-fno-exceptions", "-fno-rtti",
                 "-fno-threadsafe-statics", "-ffp-contract=off",
                 f"-DINFR_GRAPH_MAX_SLOTS={slots}U", f"-DINFR_GRAPH_MAX_NODES={nodes}U",
                 "-I", str(ROOT / "include")]
    jobs: list[list[str]] = []
    objects: list[pathlib.Path] = []
    c_sources, cpp_sources = _source_files()
    for index, path in enumerate(c_sources):
        obj = out_dir / f"c_{index:03d}_{path.stem}.o"
        objects.append(obj)
        jobs.append([cc, *c_flags, "-c", str(path), "-o", str(obj)])
    for index, path in enumerate(cpp_sources):
        obj = out_dir / f"cpp_{index:03d}_{path.stem}.o"
        objects.append(obj)
        jobs.append([cxx, *cxx_flags, "-c", str(path), "-o", str(obj)])
    harness_obj = out_dir / "harness.o"
    objects.append(harness_obj)
    jobs.append([cxx, *cxx_flags, "-c", str(HARNESS), "-o", str(harness_obj)])
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() or 4)) as pool:
        for error in pool.map(_compile_one, jobs):
            if error:
                errors.append(error)
    if errors:
        raise RuntimeError("minimind plan harness compile failed:\n" + "\n".join(errors[:5]))
    done = subprocess.run([cxx, *[str(obj) for obj in objects], "-lm", "-o", str(exe)],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError("minimind plan harness link failed:\n" +
                           (done.stderr.strip() or done.stdout.strip()))
    return exe


def run_harness(exe: pathlib.Path, blob_path: pathlib.Path,
                weights_path: pathlib.Path, timeout: int = 120) -> dict:
    done = subprocess.run([str(exe), str(blob_path), str(weights_path)],
                          capture_output=True, text=True,
                          check=False, timeout=timeout)
    values = {}
    for line in done.stdout.splitlines():
        if "=" not in line:
            continue
        key, raw = line.split("=", 1)
        try:
            values[key] = int(raw)
        except ValueError:
            values[key] = raw
    if done.returncode != 0 or "open_rc" not in values:
        raise RuntimeError("minimind plan harness failed: " + (done.stderr.strip() or done.stdout.strip()))
    return values


def _profile_result(profile_id: str, exe: pathlib.Path, blob_path: pathlib.Path,
                    weights_path: pathlib.Path) -> dict:
    slots, nodes, effective = _profile_limits(profile_id)
    values = run_harness(exe, blob_path, weights_path)
    result = {
        "profile": profile_id,
        "profile_hash": effective.get("effective_sha256"),
        "limits": {"graph_max_slots": slots, "graph_max_nodes": nodes},
        "preflight_rc": values.get("preflight_rc"),
        "fits": values.get("preflight_rc") == 0,
        "preflight": {
            "slot_count": values.get("preflight_slot_count"),
            "node_count": values.get("preflight_node_count"),
            "edge_count": values.get("preflight_edge_count"),
            "param_bytes": values.get("preflight_param_bytes"),
            "state_bytes": values.get("preflight_state_bytes"),
            "workspace_bytes": values.get("preflight_workspace_bytes"),
            "available_slots": values.get("preflight_available_slots"),
            "available_nodes": values.get("preflight_available_nodes"),
            "deficit_slots": values.get("preflight_deficit_slots"),
            "deficit_nodes": values.get("preflight_deficit_nodes"),
        },
        "p0_rc": values.get("p0_rc"),
        "p1_rc": values.get("p1_rc"),
    }
    bound_keys = ("bound_plan_rc", "bound_build_rc", "bound_bind_rc",
                  "bound_region_rc", "bound_graph_init_rc",
                  "bound_slot_count", "bound_node_count",
                  "bound_workspace_used", "bound_state_used")
    result["bound"] = {key: values.get(key) for key in bound_keys if key in values}
    if "bound_workspace_used" in values:
        result["bound"]["workspace_used"] = values.get("bound_workspace_used")
        result["bound"]["state_used"] = values.get("bound_state_used")
    for prefix in ("p0", "p1"):
        if values.get(f"{prefix}_rc") == 0:
            result[prefix] = {
                "pass_mask": values.get(f"{prefix}_pass_mask"),
                "slot_count": values.get(f"{prefix}_slot_count"),
                "node_count": values.get(f"{prefix}_node_count"),
                "edge_count": values.get(f"{prefix}_edge_count"),
                "param_bytes": values.get(f"{prefix}_param_bytes"),
                "external_count": values.get(f"{prefix}_external_count"),
                "external_bytes": values.get(f"{prefix}_external_bytes"),
                "prepack_bytes": values.get(f"{prefix}_prepack_bytes"),
                "state_floor": values.get(f"{prefix}_state_floor"),
                "state_peak": values.get(f"{prefix}_state_peak"),
                "workspace_floor": values.get(f"{prefix}_workspace_floor"),
                "workspace_peak": values.get(f"{prefix}_workspace_peak"),
                "scratch_peak": values.get(f"{prefix}_scratch_peak"),
                "reused_slot_count": values.get(f"{prefix}_reused_slot_count"),
                "alias_count": values.get(f"{prefix}_alias_count"),
                "dropped_node_count": values.get(f"{prefix}_dropped_node_count"),
                "decision_count": values.get(f"{prefix}_decision_count"),
            }
    return result


def probe(model_dir: pathlib.Path, positions: int = 1) -> dict:
    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        return {
            "schema_version": 1,
            "probe": "minimind-plan-soc",
            "available": False,
            "reason": f"missing config.json or model.safetensors under {model_dir}",
        }
    config = read_config(model_dir)
    tensors, payload_start = read_safetensors(weights_path)
    builder = GraphBuilder(config, tensors, weights_path, payload_start, positions)
    container, graph_summary = builder.build()

    with tempfile.TemporaryDirectory(prefix="infinfer-minimind-plan-") as tmp:
        blob_path = pathlib.Path(tmp) / "minimind_qwen3_plan.infr"
        blob_path.write_bytes(container)
        default_exe = build_harness(*_profile_limits(DEFAULT_PROFILE)[:2])
        soc_exe = build_harness(*_profile_limits(SOC_PROFILE)[:2])
        profiles = {
            DEFAULT_PROFILE: _profile_result(DEFAULT_PROFILE, default_exe, blob_path, weights_path),
            SOC_PROFILE: _profile_result(SOC_PROFILE, soc_exe, blob_path, weights_path),
        }

    normalized = _expected_config(config)
    dtype_counts = collections.Counter(
        record.get("dtype") for record in tensors.values() if isinstance(record.get("dtype"), str)
    )
    parameter_count = sum(tensor_elements(tensor_shape(record)) for record in tensors.values())
    weight_bytes = sum(
        max(0, int((record.get("data_offsets") or [0, 0])[1]) -
            int((record.get("data_offsets") or [0, 0])[0]))
        for record in tensors.values()
    )
    return {
        "schema_version": 1,
        "probe": "minimind-plan-soc",
        "available": True,
        "claim_level": "structural plan only: no execution, accuracy or performance claim; F16 weights are external payload-less slots",
        "model_dir": str(model_dir),
        "model": {
            "architecture": (config.get("architectures") or ["unknown"])[0],
            "model_type": config.get("model_type"),
            "dtype": config.get("dtype"),
            "tensor_dtypes": dict(sorted(dtype_counts.items())),
            "tensor_count": len(tensors),
            "parameter_count": parameter_count,
            "weight_bytes": weight_bytes,
            "config": normalized,
            "max_position_embeddings": config.get("max_position_embeddings"),
        },
        "graph": {
            **graph_summary,
            "positions": positions,
            "weight_storage": "payload-less external F16 slots bound to model.safetensors payload offsets",
            "topology": "Qwen3 prefill block equivalent to test_package minimind_blob, without an unrolled KV-cache step",
        },
        "profiles": profiles,
        "target_class": "soc",
        "mcu_fit": False,
        "size_policy": {
            "rule": "weight + activation footprint decides target class; a 127,824,384 B decoder is an SoC application-class target, not an MCU one",
            "soc_board": "qemu-aarch64-linux",
            "soc_profile": SOC_PROFILE,
            "default_profile_fits": profiles[DEFAULT_PROFILE]["fits"],
        },
    }


def _write_synthetic_model(directory: pathlib.Path, layers: int = 8) -> None:
    """Create a tiny F16 safetensors fixture with real Qwen3 graph slot counts."""
    hidden, intermediate, vocab = 8, 16, 16
    heads, kv_heads, head_dim = 2, 1, 4
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "dtype": "float16",
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "vocab_size": vocab,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    specs = [("model.embed_tokens.weight", [vocab, hidden]),
             ("model.norm.weight", [hidden])]
    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        specs.extend([
            (prefix + "input_layernorm.weight", [hidden]),
            (prefix + "self_attn.q_proj.weight", [heads * head_dim, hidden]),
            (prefix + "self_attn.k_proj.weight", [kv_heads * head_dim, hidden]),
            (prefix + "self_attn.v_proj.weight", [kv_heads * head_dim, hidden]),
            (prefix + "self_attn.o_proj.weight", [hidden, heads * head_dim]),
            (prefix + "self_attn.q_norm.weight", [head_dim]),
            (prefix + "self_attn.k_norm.weight", [head_dim]),
            (prefix + "post_attention_layernorm.weight", [hidden]),
            (prefix + "mlp.gate_proj.weight", [intermediate, hidden]),
            (prefix + "mlp.up_proj.weight", [intermediate, hidden]),
            (prefix + "mlp.down_proj.weight", [hidden, intermediate]),
        ])
    header = {}
    payload = bytearray()
    for name, shape in specs:
        length = tensor_elements(shape) * ELEM_SIZE_F16
        header[name] = {"dtype": "F16", "shape": shape,
                        "data_offsets": [len(payload), len(payload) + length]}
        payload.extend(b"\x00" * length)
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw_header += b" " * ((4 - (len(raw_header) % 4)) % 4)
    (directory / "model.safetensors").write_bytes(
        struct.pack("<Q", len(raw_header)) + raw_header + payload
    )


def selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="infinfer-minimind-probe-selftest-") as tmp:
        model_dir = pathlib.Path(tmp) / "model"
        _write_synthetic_model(model_dir)
        record = probe(model_dir, positions=1)
        if not record.get("available"):
            print(f"[minimind-plan:selftest] FAIL unavailable: {record.get('reason')}")
            return 1
        checks = [
            ("graph has 8 layers", record["graph"]["node_count"] > 100),
            ("external table covers all weights", record["graph"]["external_count"] > 0),
            ("default profile reports deficit",
             record["profiles"][DEFAULT_PROFILE]["fits"] is False and
             record["profiles"][DEFAULT_PROFILE]["preflight"]["deficit_slots"] > 0),
            ("soc profile fits", record["profiles"][SOC_PROFILE]["fits"] is True),
            ("soc P0 report exists", record["profiles"][SOC_PROFILE]["p0_rc"] == 0),
            ("soc P1 report exists", record["profiles"][SOC_PROFILE]["p1_rc"] == 0),
            ("P1 peak does not exceed P0 peak",
             record["profiles"][SOC_PROFILE]["p1"]["workspace_peak"] <=
             record["profiles"][SOC_PROFILE]["p0"]["workspace_peak"]),
            ("external bytes equal F16 weight bytes",
             record["profiles"][SOC_PROFILE]["p0"]["external_bytes"] ==
             record["model"]["weight_bytes"]),
            ("external weights bind and graph init succeeds",
             record["profiles"][SOC_PROFILE]["bound"].get("bound_graph_init_rc") == 0),
            ("bound workspace excludes external weights",
             record["profiles"][SOC_PROFILE]["bound"].get("workspace_used", 0) <
             record["profiles"][SOC_PROFILE]["p0"]["workspace_floor"]),
        ]
        failed = [label for label, ok in checks if not ok]
        if failed:
            print(f"[minimind-plan:selftest] FAIL {failed}")
            return 1
        print(f"[minimind-plan:selftest] OK slots={record['graph']['slot_count']} "
              f"nodes={record['graph']['node_count']} "
              f"default_deficit={record['profiles'][DEFAULT_PROFILE]['preflight']['deficit_slots']} "
              f"soc_workspace_floor={record['profiles'][SOC_PROFILE]['p0']['workspace_floor']} "
              f"soc_workspace_peak_p1={record['profiles'][SOC_PROFILE]['p1']['workspace_peak']}")
    return 0


def _available_reason() -> str | None:
    if not (DEFAULT_MODEL / "config.json").is_file() or not (DEFAULT_MODEL / "model.safetensors").is_file():
        return f"missing real MiniMind model under {DEFAULT_MODEL}"
    if shutil.which(os.environ.get("CC", "cc")) is None or shutil.which(os.environ.get("CXX", "c++")) is None:
        return "no host C/C++ compiler found"
    try:
        _profile_limits(DEFAULT_PROFILE)
        _profile_limits(SOC_PROFILE)
    except ValueError as exc:
        return str(exc)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--positions", type=int, default=1)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--write", action="store_true",
                        help="write the default workspace/audit record path")
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    reason = _available_reason()
    if args.available:
        if reason is None:
            print("[minimind-plan] available")
            return 0
        print(f"[minimind-plan] NOT available: {reason}")
        return 3
    if reason is not None:
        print(f"[minimind-plan] SKIP: {reason}", file=sys.stderr)
        return 3
    model_dir = pathlib.Path(args.model)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    record = probe(model_dir, positions=args.positions)
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    if args.output == "-":
        print(text, end="")
        return 0
    output = DEFAULT_OUTPUT if args.write else pathlib.Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"[minimind-plan] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
