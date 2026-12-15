#!/usr/bin/env python3
"""Draw the documentation figures and write the EX-4/EX-5 CSV tables.

Inputs
------
* `docs/sphinx/source/_generated/train_loss.csv` (from `make_outputs.py`) for
  `docs/images/OUT_train_loss.png`;
* `workspace/qa/soc-accel/results/ab_*.json` for
  `docs/sphinx/source/_generated/emulator_ab.csv` and
  `docs/images/OUT_emulator_ab.png`;
* `workspace/qa/soc-accel/results/int8_size.json` for
  `docs/sphinx/source/_generated/int8_size.csv` and
  `docs/images/OUT_int8_size.png`.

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
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
DEFAULT_GENERATED = ROOT / "docs/sphinx/source/_generated"
DEFAULT_IMAGES = ROOT / "docs/images"
DEFAULT_WORKSPACE = ROOT / "workspace"

EMULATOR_CSV = "emulator_ab.csv"
INT8_CSV = "int8_size.csv"
PINNED_MATPLOTLIB = "3.11.0"
CASE_ORDER = ("k2i8", "detector_i8", "minimindnano")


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


def generate(generated_dir, images_dir, workspace_dir, draw_figures=True):
    generated_dir = pathlib.Path(generated_dir)
    images_dir = pathlib.Path(images_dir)
    ex45 = write_ex45_tables(generated_dir, workspace_dir)

    if not draw_figures:
        return ex45, "figures disabled by --no-figures"

    plt, error = _load_pyplot()
    if plt is None:
        print(f"[figures] SKIP figures: matplotlib is not importable ({error}); "
              "run with ~/venv/build/bin/python3")
        return ex45, f"matplotlib unavailable: {error}"

    draw_train_loss(plt, generated_dir, images_dir)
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
                        help="directory receiving OUT_*.png")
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
