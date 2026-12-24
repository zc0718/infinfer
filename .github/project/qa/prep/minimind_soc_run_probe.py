#!/usr/bin/env python3
"""Run the real MiniMind-3 F16 forward on the house AArch64 SoC toolchain under qemu-user.

The host forward probe (`minimind_forward_probe.py`) proves the numerical reference path
on the build machine.  This probe adds the target half: the same v8 container and real
external F16 weights are fed to a static AArch64 binary cross-compiled with the house
`arm-toolchain/11.3.rel1` package, then executed with ``qemu-aarch64 -cpu cortex-a55``.
It is an emulator correctness record only; no silicon timing or L4/L5 performance claim
is produced.

Usage:
    ~/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_soc_run_probe.py --available
    ~/.venvs/foc-tools/bin/python3 .github/project/qa/prep/minimind_soc_run_probe.py --write
    python3 .github/project/qa/prep/minimind_soc_run_probe.py --selftest
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import minimind_forward_probe as forward_probe  # noqa: E402
import minimind_plan_probe as plan_probe  # noqa: E402

ROOT = plan_probe.ROOT
DEFAULT_MODEL = plan_probe.DEFAULT_MODEL
DEFAULT_OUTPUT = ROOT / "workspace" / "audit" / "minimind-soc-run-report.json"
SOC_PROFILE = plan_probe.SOC_PROFILE
TOKENS = forward_probe.TOKENS
MAX_ABS_TOLERANCE = forward_probe.MAX_ABS_TOLERANCE


def _sha256(path: pathlib.Path) -> str:
    return forward_probe._sha256(path)


def _toolchain() -> tuple[pathlib.Path, pathlib.Path] | None:
    roots = sorted((pathlib.Path.home() / ".conan2" / "p" / "b").glob("arm-tc*/p/bin"))
    for root in roots:
        cc = root / "aarch64-none-linux-gnu-gcc"
        cxx = root / "aarch64-none-linux-gnu-g++"
        if cc.is_file() and cxx.is_file():
            return cc, cxx
    return None


def _cross_cache_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get(
        "INFRINFER_QA_CACHE", pathlib.Path.home() / ".cache" / "infinfer" / "qa"
    )) / "minimind-plan-soc"


def _compile_one(command: list[str]) -> str | None:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        return done.stderr.strip() or done.stdout.strip() or "compiler failed"
    return None


def build_cross_harness(slots: int, nodes: int) -> pathlib.Path:
    toolchain = _toolchain()
    if toolchain is None:
        raise RuntimeError("house arm-toolchain aarch64-none-linux-gnu-gcc/g++ not found")
    cc, cxx = toolchain
    version = subprocess.run([str(cxx), "--version"], capture_output=True, text=True,
                             check=False).stdout.splitlines()
    version_text = version[0] if version else ""
    digest = hashlib.sha256()
    digest.update(f"aarch64-soc/{slots}/{nodes}/{version_text}".encode("utf-8"))
    c_sources, cpp_sources = plan_probe._source_files()
    for path in [plan_probe.HARNESS, *c_sources, *cpp_sources]:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(path.read_bytes())
    key = digest.hexdigest()[:16]
    out_dir = _cross_cache_root() / f"slots{slots}-nodes{nodes}-{key}"
    exe = out_dir / "minimind_plan_harness"
    if exe.is_file():
        return exe
    out_dir.mkdir(parents=True, exist_ok=True)
    defines = [f"-DINFR_GRAPH_MAX_SLOTS={slots}U", f"-DINFR_GRAPH_MAX_NODES={nodes}U"]
    c_flags = ["-O2", "-std=c11", "-ffp-contract=off", *defines,
               "-I", str(ROOT / "include")]
    cxx_flags = ["-O2", "-std=c++17", "-fno-exceptions", "-fno-rtti",
                 "-fno-threadsafe-statics", "-ffp-contract=off", *defines,
                 "-I", str(ROOT / "include")]
    jobs: list[list[str]] = []
    objects: list[pathlib.Path] = []
    for index, path in enumerate(c_sources):
        obj = out_dir / f"c_{index:03d}_{path.stem}.o"
        objects.append(obj)
        jobs.append([str(cc), *c_flags, "-c", str(path), "-o", str(obj)])
    for index, path in enumerate(cpp_sources):
        obj = out_dir / f"cpp_{index:03d}_{path.stem}.o"
        objects.append(obj)
        jobs.append([str(cxx), *cxx_flags, "-c", str(path), "-o", str(obj)])
    harness_obj = out_dir / "harness.o"
    objects.append(harness_obj)
    jobs.append([str(cxx), *cxx_flags, "-c", str(plan_probe.HARNESS), "-o", str(harness_obj)])
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
        for error in pool.map(_compile_one, jobs):
            if error:
                errors.append(error)
    if errors:
        raise RuntimeError("aarch64 harness compile failed:\n" + "\n".join(errors[:5]))
    done = subprocess.run(
        [str(cxx), *[str(obj) for obj in objects], "-static", "-lm", "-o", str(exe)],
        capture_output=True, text=True, check=False,
    )
    if done.returncode != 0:
        raise RuntimeError("aarch64 harness link failed:\n" +
                           (done.stderr.strip() or done.stdout.strip()))
    return exe


def _run_qemu(exe: pathlib.Path, blob_path: pathlib.Path, weights_path: pathlib.Path,
              logits_path: pathlib.Path, timeout: int = 900) -> dict:
    qemu = shutil.which("qemu-aarch64")
    if qemu is None:
        raise RuntimeError("qemu-aarch64 is not on PATH")
    done = subprocess.run(
        [qemu, "-cpu", "cortex-a55", str(exe), str(blob_path), str(weights_path), str(logits_path)],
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
        raise RuntimeError("qemu-aarch64 MiniMind harness failed: " +
                           (done.stderr.strip() or done.stdout.strip()))
    return values


def _target_info() -> dict:
    toolchain = _toolchain()
    cc = toolchain[0] if toolchain else None
    version = ""
    if cc is not None:
        version = subprocess.run([str(cc), "--version"], capture_output=True, text=True,
                                 check=False).stdout.splitlines()
        version = version[0] if version else ""
    return {
        "board": "aarch64-linux",
        "runner": "qemu-aarch64",
        "cpu": "cortex-a55",
        "toolchain": version,
        "static": True,
    }


def probe(model_dir: pathlib.Path, tokens: list[int] | None = None,
          tolerance: float = MAX_ABS_TOLERANCE) -> dict:
    tokens = list(TOKENS if tokens is None else tokens)
    positions = len(tokens)
    config = plan_probe.read_config(model_dir)
    weights_path = model_dir / "model.safetensors"
    tensors, payload_start = plan_probe.read_safetensors(weights_path)
    reference, cos, sin = forward_probe._reference_logits(model_dir, tokens)
    builder = plan_probe.GraphBuilder(
        config, tensors, weights_path, payload_start, positions=positions,
        tokens=tokens, cos=cos, sin=sin,
    )
    container, graph_summary = builder.build()
    with tempfile.TemporaryDirectory(prefix="infinfer-minimind-soc-") as tmp:
        tmp_path = pathlib.Path(tmp)
        blob_path = tmp_path / "minimind_f16_forward.infr"
        blob_path.write_bytes(container)
        logits_path = tmp_path / "logits.f16"
        slots, nodes, _ = plan_probe._profile_limits(SOC_PROFILE)
        exe = build_cross_harness(slots, nodes)
        values = _run_qemu(exe, blob_path, weights_path, logits_path)
        if values.get("forward_rc") != 0:
            raise RuntimeError(f"MiniMind target forward failed: forward_rc={values.get('forward_rc')} "
                               f"constants={values.get('forward_constants')}")
        count = int(values.get("forward_leaf_count", 0))
        actual = forward_probe._read_logits(
            logits_path, int(values.get("forward_leaf_dtype", 0)), count)
    vocab = int(config.get("vocab_size", 6400))
    max_abs, mean_abs, actual_argmax, reference_argmax = forward_probe._compare(
        actual, reference, vocab)
    argmax_match = actual_argmax == reference_argmax
    accepted = max_abs <= tolerance and argmax_match
    return {
        "schema_version": 1,
        "metric": "minimind_soc_run_f16",
        "available": True,
        "host": "zc Linux, qemu-aarch64 user mode",
        "date": datetime.date.today().isoformat(),
        "claim_level": "real-model F16 forward accuracy on qemu-aarch64 under soc-aarch64-linux; emulator correctness only; below L4/L5; no silicon timing or chip performance claim",
        "source_script": ".github/project/qa/prep/minimind_soc_run_probe.py",
        "source_script_sha256": _sha256(pathlib.Path(__file__)),
        "source_harness": ".github/project/qa/prep/minimind_plan_harness.cpp",
        "target": _target_info(),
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
            "method": "HuggingFace Qwen3ForCausalLM float32 reference; AArch64 static harness runs the F16 v8 graph under qemu-aarch64",
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "tolerance_max_abs": tolerance,
            "argmax_actual": actual_argmax,
            "argmax_reference": reference_argmax,
            "argmax_match": argmax_match,
            "accepted": accepted,
        },
        "method": "cross-compile minimind_plan_harness.cpp with house arm-toolchain aarch64-none-linux-gnu-g++; bind real MiniMind-3 safetensors weights to the F16 v8 prompt graph; run under qemu-aarch64 -cpu cortex-a55; compare logits to torch float32 reference",
        "not_claimed": "no silicon timing, no L4/L5 performance claim, no full-sequence accuracy benchmark; qemu-aarch64 is an emulator correctness target",
    }


def _run_synthetic() -> int:
    if _toolchain() is None or shutil.which("qemu-aarch64") is None:
        print("[minimind-soc:selftest] SKIP: house arm-toolchain or qemu-aarch64 missing")
        return 0
    with tempfile.TemporaryDirectory(prefix="infinfer-minimind-soc-selftest-") as tmp:
        root = pathlib.Path(tmp)
        model_dir = root / "model"
        plan_probe._write_synthetic_model(model_dir, layers=1)
        config = plan_probe.read_config(model_dir)
        tensors, payload_start = plan_probe.read_safetensors(model_dir / "model.safetensors")
        positions = 2
        head_dim = int(config["head_dim"])
        cos, sin = forward_probe._rope_tables(config, positions, head_dim)
        builder = plan_probe.GraphBuilder(
            config, tensors, model_dir / "model.safetensors", payload_start,
            positions=positions, tokens=[0, 1], cos=cos, sin=sin,
        )
        container, summary = builder.build()
        blob_path = root / "synthetic.infr"
        blob_path.write_bytes(container)
        logits_path = root / "logits.f16"
        slots, nodes, _ = plan_probe._profile_limits(SOC_PROFILE)
        exe = build_cross_harness(slots, nodes)
        values = _run_qemu(exe, blob_path, model_dir / "model.safetensors", logits_path)
        if values.get("forward_rc") != 0:
            print(f"[minimind-soc:selftest] FAIL forward_rc={values.get('forward_rc')}")
            return 1
        count = int(values.get("forward_leaf_count", 0))
        actual = forward_probe._read_logits(
            logits_path, int(values.get("forward_leaf_dtype", 0)), count)
        if count != positions * int(config["vocab_size"]) or any(abs(v) > 0.0 for v in actual):
            print(f"[minimind-soc:selftest] FAIL leaf count/values count={count}")
            return 1
        print(f"[minimind-soc:selftest] OK nodes={summary['node_count']} "
              f"slots={summary['slot_count']} leaf={count} max_abs=0")
    return 0


def _available_reason() -> str | None:
    if not (DEFAULT_MODEL / "config.json").is_file() or not (DEFAULT_MODEL / "model.safetensors").is_file():
        return f"missing real MiniMind model under {DEFAULT_MODEL}"
    if _toolchain() is None:
        return "house arm-toolchain aarch64-none-linux-gnu-gcc/g++ not found in the Conan cache"
    if shutil.which("qemu-aarch64") is None:
        return "qemu-aarch64 is not on PATH"
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return f"torch/transformers unavailable: {exc}"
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
            print("[minimind-soc] available")
            return 0
        print(f"[minimind-soc] NOT available: {reason}")
        return 3
    if reason is not None:
        print(f"[minimind-soc] SKIP: {reason}", file=sys.stderr)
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
    print(f"[minimind-soc] wrote {output} max_abs={record['accuracy']['max_abs']:.6g} "
          f"argmax_match={record['accuracy']['argmax_match']}")
    return 0 if record["accuracy"]["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
