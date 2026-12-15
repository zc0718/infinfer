#!/usr/bin/env python3
"""Draw the documentation figures and write the generated CSV tables.

Inputs
------
* `docs/sphinx/source/_generated/{train_loss,nnpid_trace,thermal_trace}.csv`
  (from `make_outputs.py`) for the training and adaptive-control figures;
* `workspace/qa/soc-accel/results/ab_*.json` for
  `docs/sphinx/source/_generated/emulator_ab.csv` and
  `docs/images/OUT_emulator_ab.png`;
* `workspace/qa/soc-accel/results/int8_size.json` for
  `docs/sphinx/source/_generated/int8_size.csv` and
  `docs/images/OUT_int8_size.png`;
* `docs/sphinx/scripts/readings/target_readings.json` for APP-3/4/5 tables and
  shared `ALL_*` figures (recorded KAT instruction counts and model facts);
* the committed detector fixture under `test_package/resources/kat/detector/`
  for the detection-overlay table and figure.

The `workspace/` directory is git-ignored, so a clean clone has no measurement
files. In that case EX-4/EX-5 are skipped with a stated reason; the committed
CSV/PNG files are the recorded measurement and `example_outputs_gate.py` does
not fail for their absence. The generator is deliberately not part of
`docs/build.py`.

Matplotlib is pinned to 3.11.0 (`~/venv/build/bin/python3`); PNG bytes are only
reproducible with that version, so `example_outputs_gate.py` compares figures
byte for byte only when this exact version is importable. If matplotlib is not
importable this script still writes the CSV tables and prints an explicit skip
for the PNGs.

Usage::

    ~/venv/build/bin/python3 docs/sphinx/scripts/make_figures.py
    ~/venv/build/bin/python3 docs/sphinx/scripts/make_figures.py --no-figures
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
DEFAULT_GENERATED = ROOT / "docs/sphinx/source/_generated"
DEFAULT_IMAGES = ROOT / "docs/images"
DEFAULT_WORKSPACE = ROOT / "workspace"

EMULATOR_CSV = "emulator_ab.csv"
INT8_CSV = "int8_size.csv"
VISION_BUDGET_CSV = "vision_budget.csv"
VISION_DETECTIONS_CSV = "vision_detections.csv"
AUDIO_BUDGET_CSV = "audio_budget.csv"
AUDIO_CONTEXT_CSV = "audio_context.csv"
MCU_LLM_CSV = "mcu_llm_numbers.csv"
PINNED_MATPLOTLIB = "3.11.0"
CASE_ORDER = ("k2i8", "detector_i8", "minimindnano")
READINGS = ROOT / "docs/sphinx/scripts/readings/target_readings.json"
DETECTOR_FIXTURE = ROOT / "test_package/resources/kat/detector"


def _load_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on the environment
        return None, str(exc)
    return plt, None


def _write_csv(path, header, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def emulator_rows(results_dir):
    """Return ordered EX-4 rows from the committed `ab_*.json` records."""
    records = []
    for path in sorted(pathlib.Path(results_dir).glob("ab_*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    order = {name: index for index, name in enumerate(CASE_ORDER)}
    records.sort(key=lambda item: (order.get(item.get("case", ""), len(order)),
                                   item.get("case", "")))
    rows = []
    for record in records:
        detail = record["faces_detail"]
        f0 = int(round(detail["F0"]["instructions_median"]))
        f1 = int(round(detail["F1"]["instructions_median"]))
        control_samples = record.get("control", {}).get("samples") or []
        if control_samples:
            control_instructions = int(round(statistics.median(
                sample["instructions"] for sample in control_samples)))
        else:
            control_instructions = int(round(
                f1 * float(record["control"]["instruction_slowdown_median"])))
        rows.append({
            "case": record["case"],
            "board": record.get("board", ""),
            "f0": f0,
            "f1": f1,
            "ratio": float(record["ratio"]["instruction_ratio_median"]),
            "control": float(record["control"]["instruction_slowdown_median"]),
            "control_instructions": control_instructions,
            "ok": bool(record.get("verdict", {}).get("ok", False)),
        })
    return rows


def write_ex45_tables(generated_dir, workspace_dir):
    """Write the EX-4 and EX-5 CSV tables; return (paths, rows, size_data) or None."""
    results_dir = pathlib.Path(workspace_dir) / "qa/soc-accel/results"
    if not results_dir.is_dir():
        print(f"[figures] SKIP EX-4/EX-5: {results_dir} does not exist "
              "(workspace/ is git-ignored in a clean clone)")
        return None
    emulator = emulator_rows(results_dir)
    emulator_path = _write_csv(
        pathlib.Path(generated_dir) / EMULATOR_CSV,
        ["case", "F0 instructions", "F1 instructions", "ratio", "control"],
        [[row["case"], f"{row['f0']:,}", f"{row['f1']:,}",
          f"{row['ratio']:.2f}\u00d7", f"{row['control']:.2f}\u00d7"]
         for row in emulator],
    )

    size_path = results_dir / "int8_size.json"
    if not size_path.is_file():
        print(f"[figures] SKIP EX-5: {size_path} does not exist")
        return None
    size = json.loads(size_path.read_text(encoding="utf-8"))
    fp32 = int(size["fp32_infr_bytes"])
    int8_estimate = int(size["int8_estimate_bytes"])
    onnx_int8 = int(size["same_model_onnx_int8_bytes"])
    estimate_pct = int8_estimate / fp32 * 100.0
    onnx_pct = onnx_int8 / fp32 * 100.0
    size_rows = [
        ["fp32 .infr", f"{fp32:,}", "100%"],
        ["int8 estimate (this library)", f"{int8_estimate:,}",
         f"{estimate_pct:.1f}% ({estimate_pct - 100.0:.1f}%)"],
        ["same model onnxruntime int8", f"{onnx_int8:,}", f"{onnx_pct:.1f}%"],
    ]
    int8_path = _write_csv(
        pathlib.Path(generated_dir) / INT8_CSV,
        ["item", "bytes", "vs fp32"],
        size_rows,
    )
    return emulator_path, emulator, int8_path, size


def _read_floats(path):
    raw = pathlib.Path(path).read_bytes()
    if len(raw) % 4:
        raise RuntimeError(f"{path}: not a whole number of floats")
    return [item[0] for item in struct.iter_unpack("<f", raw)]


def write_app_tables(generated_dir):
    """Write APP-3/APP-4/APP-5 CSV tables from recorded readings and fixtures."""
    readings = json.loads(READINGS.read_text(encoding="utf-8"))
    generated_dir = pathlib.Path(generated_dir)
    budget_30 = int(readings["budgets"]["fps_30_budget_instructions"])
    budget_20 = int(readings["budgets"]["audio_20ms_budget_instructions"])

    kat = readings["kat_instructions"]
    renode = readings["renode"]["detector_i8_f1"]
    vision_rows = [
        ("detector_i8 KAT", kat["detector_i8"]["board"], int(kat["detector_i8"]["instructions"]),
         budget_30, "run_kat --count-instructions"),
        ("detector_i8 Renode F1", renode["board"], int(renode["instructions"]), budget_30,
         "recorded A/B result"),
        ("nms KAT", kat["nms"]["board"], int(kat["nms"]["instructions"]), budget_30,
         "run_kat --count-instructions"),
    ]
    _write_csv(
        generated_dir / VISION_BUDGET_CSV,
        ["case", "board", "instructions", "30 fps budget", "ratio to budget", "source"],
        [[case, board, f"{instructions:,}", f"{budget:,}",
          f"{instructions / budget:.2f}\u00d7", source]
         for case, board, instructions, budget, source in vision_rows],
    )

    # Selected boxes from the committed NMS expectation: header is
    # <I f f I> (max_output_size, iou, score, count), then count int32 indices.
    raw = (DETECTOR_FIXTURE / "nms_expect.bin").read_bytes()
    _max_out, _iou, _score, count = struct.unpack_from("<IffI", raw, 0)
    indices = struct.unpack_from("<" + "i" * count, raw, 16)
    boxes = _read_floats(DETECTOR_FIXTURE / "boxes.f32")
    scores = _read_floats(DETECTOR_FIXTURE / "box_scores.f32")
    detections = []
    for rank, index in enumerate(indices):
        x0, y0, x1, y1 = boxes[4 * index:4 * index + 4]
        detections.append((rank, index, float(scores[index]), x0, y0, x1, y1))
    _write_csv(
        generated_dir / VISION_DETECTIONS_CSV,
        ["rank", "box_index", "score", "x0", "y0", "x1", "y1"],
        [[rank, index, f"{score:.6f}", f"{x0:.6f}", f"{y0:.6f}", f"{x1:.6f}", f"{y1:.6f}"]
         for rank, index, score, x0, y0, x1, y1 in detections],
    )

    audio = readings["audio"]
    _write_csv(
        generated_dir / AUDIO_BUDGET_CSV,
        ["case", "board", "instructions", "20 ms budget", "ratio to budget"],
        [["k8_speech KAT", kat["k8"]["board"], f"{int(kat['k8']['instructions']):,}",
          f"{budget_20:,}", f"{int(kat['k8']['instructions']) / budget_20:.2f}\u00d7"]],
    )
    shape = f"{audio['input_height']}x{audio['input_width']}x{audio['input_channels']} int8"
    logits = ", ".join(str(value) for value in audio["expected_logits"])
    _write_csv(
        generated_dir / AUDIO_CONTEXT_CSV,
        ["field", "value"],
        [["window_ms", audio["window_ms"]],
         ["hop_ms", audio["hop_ms"]],
         ["sample_rate_hz", audio["sample_rate_hz"]],
         ["input_shape", shape],
         ["classes", audio["classes"]],
         ["expected_logits", logits],
         ["chain_verdict", f"PASS on host + {kat['k8']['board']}"]],
    )

    llm = readings["mcu_llm"]
    _write_csv(
        generated_dir / MCU_LLM_CSV,
        ["metric", "value", "evidence"],
        [["logits worst abs diff", llm["logits_worst_abs_diff"],
          "independent reference comparison"],
         ["int8 static image", f"{int(llm['int8_static_bytes']):,} B vs "
          f"{int(llm['fp32_static_bytes']):,} B fp32", "graph blob fixture"],
         ["arena", f"{int(llm['arena_floats']):,} floats", "dequantised weights are live buffers"]],
    )
    return {
        "vision_budget": vision_rows,
        "detections": detections,
        "audio_budget": kat["k8"],
        "audio_context": audio,
        "mcu_llm": llm,
    }


def _save(fig, path, plt):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def draw_train_loss(plt, generated_dir, images_dir):
    csv_path = pathlib.Path(generated_dir) / "train_loss.csv"
    if not csv_path.is_file():
        raise RuntimeError(f"missing {csv_path}; run make_outputs.py first")
    steps = []
    losses = []
    with csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header != ["step", "loss"]:
            raise RuntimeError(f"{csv_path}: unexpected header {header!r}")
        for row in reader:
            steps.append(int(row[0]))
            losses.append(float(row[1]))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(steps, losses, marker="o", markersize=3, linewidth=1.6)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (log scale)")
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, pathlib.Path(images_dir) / "OUT_train_loss.png", plt)


def draw_emulator_ab(plt, rows, images_dir):
    if not rows:
        return
    cases = [row["case"] for row in rows]
    f0 = [row["f0"] for row in rows]
    f1 = [row["f1"] for row in rows]
    controls = [row["control_instructions"] for row in rows]
    positions = list(range(len(rows)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar([x - width / 2 for x in positions], f0, width=width, label="F0")
    ax.bar([x + width / 2 for x in positions], f1, width=width, label="F1")
    for x, control in zip(positions, controls):
        ax.hlines(control, x - width, x + width, color="#c0392b",
                  linestyle="--", linewidth=1.5,
                  label="F1 -O0 control" if x == 0 else None)
    for x, row in zip(positions, rows):
        ax.annotate(f"{row['ratio']:.2f}\u00d7", (x, max(row["f0"], row["f1"])),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(positions, cases)
    ax.set_ylabel("instructions (log scale)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, pathlib.Path(images_dir) / "OUT_emulator_ab.png", plt)


def draw_int8_size(plt, size, images_dir):
    labels = ["fp32 .infr", "int8 estimate\n(this library)", "onnxruntime\nint8"]
    values = [
        int(size["fp32_infr_bytes"]),
        int(size["int8_estimate_bytes"]),
        int(size["same_model_onnx_int8_bytes"]),
    ]
    percent = [value / values[0] * 100.0 for value in values]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(labels, values, color=["#4c72b0", "#55a868", "#c44e52"])
    for bar, value, pct in zip(bars, values, percent):
        ax.annotate(f"{value:,}\n({pct:.1f}%)", (bar.get_x() + bar.get_width() / 2, value),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=8)
    ax.set_ylabel("bytes")
    ax.set_ylim(0, max(values) * 1.22)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, pathlib.Path(images_dir) / "OUT_int8_size.png", plt)


def _read_trace(path):
    with pathlib.Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def draw_adaptive_trace(plt, trace_path, images_dir, output_name, output_column, output_label,
                        title):
    rows = _read_trace(trace_path)
    by_controller = {}
    for row in rows:
        by_controller.setdefault(row["controller"], []).append(row)
    if "fixed" not in by_controller or "adaptive" not in by_controller:
        raise RuntimeError(f"{trace_path}: missing fixed/adaptive trace")
    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(6.8, 5.2), sharex=True)
    for controller, style in (("fixed", "--"), ("adaptive", "-")):
        data = by_controller[controller]
        t = [float(row["time_s"]) for row in data]
        y = [float(row[output_column]) for row in data]
        ax_top.plot(t, y, style, linewidth=1.5, label=controller)
    setpoint = [float(row["setpoint"]) for row in by_controller["fixed"]]
    ax_top.plot([float(row["time_s"]) for row in by_controller["fixed"]], setpoint, ":",
                color="#555555", linewidth=1.2, label="setpoint")
    ax_top.set_ylabel(output_label)
    ax_top.set_title(title)
    ax_top.grid(True, alpha=0.3)
    ax_top.legend(fontsize=8, ncol=3)
    for name in ("kp", "ki", "kd"):
        data = by_controller["adaptive"]
        ax_bottom.plot([float(row["time_s"]) for row in data], [float(row[name]) for row in data],
                       linewidth=1.4, label=name)
    ax_bottom.set_xlabel("time (s)")
    ax_bottom.set_ylabel("adaptive gains")
    ax_bottom.grid(True, alpha=0.3)
    ax_bottom.legend(fontsize=8, ncol=3)
    _save(fig, pathlib.Path(images_dir) / output_name, plt)


def draw_vision_boxes(plt, detections, images_dir, detector_dir):
    try:
        import numpy as np
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"numpy unavailable: {exc}")
    image = np.fromfile(detector_dir / "image.f32", dtype="<f4").reshape(3, 32, 32)
    image = np.transpose(image, (1, 2, 0))
    low = float(image.min())
    high = float(image.max())
    image = (image - low) / (high - low if high > low else 1.0)
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.imshow(image, extent=[0, 32, 32, 0], interpolation="nearest")
    scale = 2.0
    for _rank, _index, score, x0, y0, x1, y1 in detections:
        left = max(0.0, min(32.0, x0 * scale))
        right = max(0.0, min(32.0, x1 * scale))
        top = max(0.0, min(32.0, y0 * scale))
        bottom = max(0.0, min(32.0, y1 * scale))
        ax.add_patch(plt.Rectangle((left, top), right - left, bottom - top, fill=False,
                                   edgecolor="#e74c3c", linewidth=1.2))
        ax.text(left, max(0.0, top - 0.6), f"{score:.2f}", color="#f1c40f", fontsize=7)
    ax.set_xlim(0, 32)
    ax.set_ylim(32, 0)
    ax.set_xlabel("fixture image x (scaled from the 16-cell grid)")
    ax.set_ylabel("fixture image y")
    ax.set_title("Detector fixture boxes after NMS")
    _save(fig, pathlib.Path(images_dir) / "ALL_detector_boxes.png", plt)


def draw_vision_budget(plt, rows, images_dir):
    names = [row[0] for row in rows]
    values = [row[2] for row in rows]
    budget = rows[0][3]
    positions = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.barh(positions, values, color=["#4c72b0", "#c44e52", "#55a868"])
    ax.axvline(budget, color="#2c3e50", linestyle="--", linewidth=1.5,
               label=f"30 fps budget ({budget:,})")
    for y, row in zip(positions, rows):
        ax.annotate(f"{row[2] / row[3]:.2f}\u00d7", (row[2], y),
                    textcoords="offset points", xytext=(4, 0), va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_yticks(positions, names)
    ax.set_xlabel("instructions (log scale)")
    ax.grid(True, axis="x", which="both", alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, pathlib.Path(images_dir) / "ALL_vision_budget.png", plt)


def draw_audio_timeline(plt, context, images_dir):
    window = float(context["window_ms"])
    hop = float(context["hop_ms"])
    total = window + 2.0 * hop
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for index in range(3):
        start = index * hop
        ax.add_patch(plt.Rectangle((start, 0.1 + 0.2 * index), window, 0.14,
                                   facecolor="#5dade2", alpha=0.55,
                                   edgecolor="#2471a3"))
        ax.text(start + window / 2.0, 0.17 + 0.2 * index, f"window {index + 1}",
                ha="center", va="center", fontsize=8)
    ax.text(total + 2.0, 0.45, f"{context['input_height']}x{context['input_width']}x"
            f"{context['input_channels']} int8\n-> graph -> {context['classes']} logits",
            va="center", fontsize=9)
    ax.set_xlim(0, total + 28.0)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("time (ms)")
    ax.set_yticks([])
    ax.set_title(f"Audio inputs: {int(window)} ms window, {int(hop)} ms hop")
    ax.grid(True, axis="x", alpha=0.3)
    _save(fig, pathlib.Path(images_dir) / "ALL_audio_timeline.png", plt)


def draw_audio_budget(plt, row, images_dir):
    instructions = int(row["instructions"])
    budget = int(row["budget"])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.bar(["k8_speech KAT", "20 ms budget"], [instructions, budget],
           color=["#4c72b0", "#7f8c8d"])
    for index, value in enumerate((instructions, budget)):
        ax.annotate(f"{value:,}", (index, value), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.set_ylabel("instructions")
    ax.set_ylim(0, max(instructions, budget) * 1.2)
    ax.set_title("k8_speech instructions vs 20 ms budget (64 MHz, IPC=1)")
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, pathlib.Path(images_dir) / "ALL_audio_budget.png", plt)


def draw_mcu_ladder(plt, llm, images_dir):
    rungs = [
        (1, "operator vocabulary", "available"),
        (2, "whole decoder graph", "available"),
        (3, f"int8 weights ({int(llm['int8_static_bytes']):,} B)", "available"),
        (4, "chip memory budget", "not yet"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for level, label, state in rungs:
        y = level
        color = "#55a868" if state == "available" else "#bdc3c7"
        ax.barh(y, 1.0, height=0.42, color=color)
        ax.text(1.05, y, label, va="center", fontsize=9)
        ax.text(-0.05, y, state, va="center", ha="right", fontsize=9)
    ax.set_xlim(-0.55, 3.0)
    ax.set_ylim(0.5, 4.7)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title("MCU language model ladder")
    _save(fig, pathlib.Path(images_dir) / "ALL_mcu_llm_ladder.png", plt)


def generate(generated_dir, images_dir, workspace_dir, draw_figures=True):
    generated_dir = pathlib.Path(generated_dir)
    images_dir = pathlib.Path(images_dir)
    app = write_app_tables(generated_dir)
    ex45 = write_ex45_tables(generated_dir, workspace_dir)

    if not draw_figures:
        return ex45, "figures disabled by --no-figures"

    plt, error = _load_pyplot()
    if plt is None:
        print(f"[figures] SKIP figures: matplotlib is not importable ({error}); "
              "run with ~/venv/build/bin/python3")
        return ex45, f"matplotlib unavailable: {error}"

    draw_train_loss(plt, generated_dir, images_dir)
    draw_adaptive_trace(plt, generated_dir / "nnpid_trace.csv", images_dir,
                        "ALL_adaptive_pid.png", "output", "plant output",
                        "Adaptive PID on the step scenario (fixed vs adaptive)")
    draw_adaptive_trace(plt, generated_dir / "thermal_trace.csv", images_dir,
                        "ALL_adaptive_thermal.png", "temperature", "temperature (C)",
                        "Adaptive PID on the thermal setpoint step")
    draw_vision_boxes(plt, app["detections"], images_dir, DETECTOR_FIXTURE)
    draw_vision_budget(plt, app["vision_budget"], images_dir)
    draw_audio_timeline(plt, app["audio_context"], images_dir)
    kat_k8 = app["audio_budget"]
    draw_audio_budget(plt, {"instructions": kat_k8["instructions"],
                            "budget": json.loads(READINGS.read_text(encoding="utf-8"))
                            ["budgets"]["audio_20ms_budget_instructions"]}, images_dir)
    draw_mcu_ladder(plt, app["mcu_llm"], images_dir)
    if ex45 is not None:
        _, emulator, _, size = ex45
        draw_emulator_ab(plt, emulator, images_dir)
        draw_int8_size(plt, size, images_dir)
    else:
        print("[figures] SKIP OUT_emulator_ab.png and OUT_int8_size.png: no workspace results")
    return ex45, None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generated", default=str(DEFAULT_GENERATED),
                        help="directory holding train_loss.csv and receiving the EX-4/5 CSVs")
    parser.add_argument("--images", default=str(DEFAULT_IMAGES),
                        help="directory receiving the generated OUT_/ALL_ PNGs")
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE),
                        help="workspace root holding qa/soc-accel/results (skipped if absent)")
    parser.add_argument("--no-figures", action="store_true",
                        help="write the CSV tables only; do not import matplotlib")
    args = parser.parse_args()

    try:
        generate(args.generated, args.images, args.workspace, draw_figures=not args.no_figures)
    except Exception as exc:  # pragma: no cover - command errors are reported verbatim
        print(f"[figures] FAIL: {exc}", file=sys.stderr)
        return 1
    print("[figures] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
