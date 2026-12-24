"""Thin command-line wrapper around the shipped conversion functions.

This file contains no format logic of its own: every command calls the public
``infinfer_import`` functions that ``infinfer_python`` also exposes.  It is
installed with the Python companion package, so a consumer does not need the
repository-only QA scripts under ``.github/project/qa/prep/``.

Run it with the package's ``lib`` directory on ``PYTHONPATH``:

    python3 -m infinfer_import --help
    python3 -m infinfer_import onnx-check model.onnx
    python3 -m infinfer_import onnx-to-infr model.onnx model.infr
"""

from __future__ import annotations

import argparse
import sys

from . import infr_to_onnx, onnx_check, onnx_to_infr, tflite_check, tflite_to_infr


def _print_problems(problems) -> int:
    if not problems:
        return 0
    for name, reason in problems:
        print(f"{name}: {reason}", file=sys.stderr)
    return 1


def _check_only(source: str, problems) -> int:
    status = _print_problems(problems)
    if status == 0:
        print(f"{source}: inside the subset")
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m infinfer_import",
        description="Check, or convert, ONNX/TFLite models into .infr images.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("onnx-check", help="report refusals without writing a file")
    p.add_argument("source", help="input .onnx model")
    p = commands.add_parser("onnx-to-infr", help="convert an ONNX model to .infr")
    p.add_argument("source", help="input .onnx model")
    p.add_argument("target", help="output .infr path")
    p = commands.add_parser("tflite-check", help="report refusals without writing a file")
    p.add_argument("source", help="input .tflite model")
    p = commands.add_parser("tflite-to-infr", help="convert a TFLite model to .infr")
    p.add_argument("source", help="input .tflite model")
    p.add_argument("target", help="output .infr path")
    p = commands.add_parser("infr-to-onnx", help="export an .infr image to ONNX")
    p.add_argument("source", help="input .infr image")
    p.add_argument("target", help="output .onnx model")

    args = parser.parse_args(argv)
    try:
        if args.command == "onnx-check":
            return _check_only(args.source, onnx_check(args.source))
        if args.command == "onnx-to-infr":
            written = onnx_to_infr(args.source, args.target)
            print(f"wrote {args.target} ({written} bytes)")
            return 0
        if args.command == "tflite-check":
            return _check_only(args.source, tflite_check(args.source))
        if args.command == "tflite-to-infr":
            written = tflite_to_infr(args.source, args.target)
            print(f"wrote {args.target} ({written} bytes)")
            return 0
        if args.command == "infr-to-onnx":
            written = infr_to_onnx(args.source, args.target)
            print(f"wrote {args.target} ({written} bytes)")
            return 0
    except (RuntimeError, OSError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
