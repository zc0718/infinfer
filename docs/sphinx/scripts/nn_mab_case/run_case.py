#!/usr/bin/env python3
"""Reproduce the neural contextual-bandit showcase on public Treasury yields.

The demo (`docs/doxygen/dox/demos/nn-mab.cxx`) reads the public U.S. Department
of the Treasury daily par yield curve for 2019-2024 and writes `mab_matrix.csv`,
`mab_trace.csv` and `mab_summary.txt` through `make_outputs.py`.

The raw annual CSVs are downloaded from the official Treasury endpoint into the
gitignored `workspace/datasets/nn_mab/` cache, normalised to
`Date,3 Mo,2 Yr,10 Yr`, and then never fetched again unless `--refresh` is
given. `--check` compiles/runs twice and checks that the matrix and trace are
byte-identical between the two runs.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import pathlib
import sys
import tempfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
SCRIPTS = HERE.parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
DATA = ROOT / "workspace/datasets/nn_mab/treasury_yields_2019_2024.csv"
YEARS = range(2019, 2025)
FIELDS = ("Date", "3 Mo", "2 Yr", "10 Yr")
URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
       "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
       "&field_tdr_date_value={year}&page&_format=csv")


def fetch_data() -> pathlib.Path:
    """Download and normalise the official Treasury CSV into the local cache."""
    if DATA.is_file() and DATA.stat().st_size > 0:
        return DATA
    rows = []
    for year in YEARS:
        url = URL.format(year=year)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            text = response.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None or not all(field in reader.fieldnames for field in FIELDS):
            raise RuntimeError(f"Treasury CSV for {year} has unexpected columns: {reader.fieldnames}")
        for record in reader:
            try:
                values = [float(record[field]) for field in FIELDS[1:]]
                day = dt.datetime.strptime(record["Date"].strip(), "%m/%d/%Y")
            except (TypeError, ValueError):
                continue
            rows.append((day, record["Date"].strip(), values))
    if not rows:
        raise RuntimeError("Treasury download produced no rows")
    rows.sort(key=lambda item: item[0])
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# Source: U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates\n")
        stream.write("# Public-domain U.S. government data; values in percent.\n")
        stream.write("Date,3 Mo,2 Yr,10 Yr\n")
        for _day, date_text, values in rows:
            stream.write(f"{date_text},{values[0]:.2f},{values[1]:.2f},{values[2]:.2f}\n")
    return DATA


def load_make_outputs():
    sys.path.insert(0, str(SCRIPTS))
    import make_outputs  # noqa: PLC0415

    return make_outputs


def run_once(out_dir: pathlib.Path) -> pathlib.Path:
    make_outputs = load_make_outputs()
    old = make_outputs.NN_MAB_DATA
    try:
        make_outputs.NN_MAB_DATA = DATA
        make_outputs.generate(out_dir, only=["mab"])
    finally:
        make_outputs.NN_MAB_DATA = old
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-download the Treasury cache")
    parser.add_argument("--fetch-only", action="store_true", help="only ensure the CSV cache exists")
    parser.add_argument("--out", default=None, help="keep outputs in this directory")
    parser.add_argument("--check", action="store_true", help="require two runs to be byte-identical")
    args = parser.parse_args()
    if args.refresh and DATA.exists():
        DATA.unlink()
    try:
        fetch_data()
    except Exception as exc:  # pragma: no cover - network failures are reported verbatim
        print(f"[nn_mab] data fetch failed: {exc}", file=sys.stderr)
        return 1
    if args.fetch_only:
        print(f"[nn_mab] data cached at {DATA}")
        return 0
    try:
        with tempfile.TemporaryDirectory(prefix="nn-mab-") as temporary:
            out = pathlib.Path(args.out) if args.out else pathlib.Path(temporary)
            out.mkdir(parents=True, exist_ok=True)
            run_once(out)
            summary = (out / "mab_summary.txt").read_text(encoding="utf-8")
            print(summary, end="")
            if args.check:
                with tempfile.TemporaryDirectory(prefix="nn-mab-check-") as second_temp:
                    second = run_once(pathlib.Path(second_temp))
                    for name in ("mab_matrix.csv", "mab_trace.csv"):
                        if (out / name).read_bytes() != (second / name).read_bytes():
                            print(f"[nn_mab] FAIL: {name} differs between reruns", file=sys.stderr)
                            return 1
                print("[nn_mab] deterministic rerun OK (matrix + trace byte-identical)")
    except Exception as exc:  # pragma: no cover - command errors are reported verbatim
        print(f"[nn_mab] FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
