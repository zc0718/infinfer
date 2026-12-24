#!/usr/bin/env python3
"""Measure the generated kernel-capability table's target flash footprint.

The isolated probe compiles the exact generated table plus its string literals
with the house Cortex-M compilers and sums the read-only/data sections with
``arm-none-eabi-size -A``.  This is an engineering-note structural measurement,
not a runtime or throughput claim and not a whole-image flash budget.

Usage:
    python3 .github/project/qa/prep/measure_capability_flash.py --available
    python3 .github/project/qa/prep/measure_capability_flash.py --write
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import cross_build_vendor  # noqa: E402

GENERATED = ROOT / "src" / "kernel" / "kernel_capability_generated.inc"
DEFAULT_OUTPUT = ROOT / ".github" / "project" / "qa" / "measure" / "capability_flash.json"
TARGETS = (
    ("cortex-m23", "renode-m23-gd32l233"),
    ("cortex-m4", "m4-an386"),
)

PROBE_SOURCE = """#include <stdint.h>
#include <infinfer/kernel/kernel.h>
typedef struct infr_kernel_cap_row {
    const char *name;
    uint32_t dq_mask;
    uint32_t tier_mask;
    uint32_t param_bytes;
    uint32_t param_abi_version;
    uint32_t flags;
    uint32_t tolerance_override;
    uint32_t scratch_alignment;
} infr_kernel_cap_row;
#include "kernel_capability_generated.inc"
const void *const infr_capability_flash_probe = kKernelCapabilityRows;
"""


def _size_tool(board: str) -> pathlib.Path:
    gcc = cross_build_vendor._tool(".c", board)
    tool = gcc.parent / "arm-none-eabi-size"
    if not tool.is_file():
        raise SystemExit(f"no arm-none-eabi-size next to {gcc}")
    return tool


def _available() -> str | None:
    try:
        for _label, board in TARGETS:
            cross_build_vendor._tool(".c", board)
    except SystemExit as exc:
        return str(exc)
    if not GENERATED.is_file():
        return f"missing generated table {GENERATED.relative_to(ROOT)}"
    return None


def measure_board(label: str, board: str) -> dict:
    gcc = cross_build_vendor._tool(".c", board)
    size_tool = _size_tool(board)
    cpu = cross_build_vendor._board_cpu(board)
    with tempfile.TemporaryDirectory(prefix="infinfer-cap-flash-") as tmp:
        work = pathlib.Path(tmp)
        source = work / "capability_probe.c"
        obj = work / "capability_probe.o"
        source.write_text(PROBE_SOURCE, encoding="utf-8")
        command = [
            str(gcc), "-std=c11", "-O2", f"-mcpu={cpu}", "-mthumb",
            "-ffunction-sections", "-fdata-sections",
            "-I", str(ROOT / "include"), "-I", str(ROOT / "src" / "kernel"),
            "-c", str(source), "-o", str(obj),
        ]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise SystemExit(f"capability flash probe failed for {label}: {done.stderr.strip()}")
        sized = subprocess.run([str(size_tool), "-A", str(obj)], capture_output=True, text=True,
                               check=False)
        if sized.returncode != 0:
            raise SystemExit(f"arm-none-eabi-size failed for {label}: {sized.stderr.strip()}")
    sections = {}
    version = (subprocess.run([str(gcc), "--version"], capture_output=True, text=True,
                              check=False).stdout.splitlines() or [""])[0].strip()
    for line in sized.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("."):
            try:
                sections[parts[0]] = int(parts[1])
            except ValueError:
                continue
    flash_sections = {
        name: value for name, value in sections.items()
        if name.startswith(".rodata") or name.startswith(".data")
    }
    probe_section = flash_sections.get(".rodata.infr_capability_flash_probe", 0)
    table_and_strings = sum(flash_sections.values()) - probe_section
    return {
        "cpu": cpu,
        "board": board,
        "compiler": version,
        "probe_pointer_bytes": probe_section,
        "table_and_strings_bytes": table_and_strings,
        "all_flash_sections_bytes": sum(flash_sections.values()),
        "sections": flash_sections,
    }


def build_record() -> dict:
    digest = hashlib.sha256(GENERATED.read_bytes()).hexdigest()
    return {
        "schema": 1,
        "metric": "kernel_capability_table_flash",
        "claim_level": "engineering-note below L4/L5: object section size only, no runtime or throughput claim",
        "source": GENERATED.relative_to(ROOT).as_posix(),
        "source_sha256": digest,
        "table_rows": 34,
        "method": "compile isolated table + string literals with house arm-none-eabi-gcc -O2 -ffunction-sections -fdata-sections; sum .rodata*/.data* and subtract the probe pointer symbol section",
        "targets": {label: measure_board(label, board) for label, board in TARGETS},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true",
                        help="exit 3 when the house Cortex-M tools are absent")
    parser.add_argument("--write", action="store_true",
                        help=f"write the record to {DEFAULT_OUTPUT.relative_to(ROOT)}")
    parser.add_argument("--output", default=None, help="JSON record path; '-' prints stdout")
    args = parser.parse_args()
    reason = _available()
    if args.available:
        if reason is None:
            print("[capability-flash] available")
            return 0
        print(f"[capability-flash] NOT available: {reason}")
        return 3
    if reason is not None:
        print(f"[capability-flash] SKIP: {reason}", file=sys.stderr)
        return 3
    record = build_record()
    if args.write:
        output = DEFAULT_OUTPUT
    elif args.output and args.output != "-":
        output = pathlib.Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
    else:
        output = None
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        print(text, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(f"[capability-flash] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
