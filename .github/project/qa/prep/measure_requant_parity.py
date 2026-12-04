#!/usr/bin/env python3
"""Does CMSIS-NN requantise the way this library does?

S2.1 asks whether `arm_convolve_s8` reproduces the scalar int8 convolution **bit for bit**. The
accumulation cannot differ -- both sides add exact int32 products, and addition is associative --
so the only place a rounding decision exists is the step that turns an int32 accumulator into one
int8 code. This runs that step on both sides over a sweep wide enough to include the ties, both
shift directions and the saturation ends.

It is a **necessary** condition, not the answer to S2.1: it says nothing about layout, padding or
bias. It is here because it runs in a second on the host and removes the cheapest suspect first.

    python3 .github/project/qa/prep/measure_requant_parity.py            # measure
    python3 .github/project/qa/prep/measure_requant_parity.py --selftest # prove the harness can fail

`--selftest` re-runs the same sweep against a deliberately wrong multiplier on the CMSIS-NN side
and requires the mismatch count to be non-zero. Without it this file would be a script that always
prints a green line, which is the failure mode `vendor_gate --selftest` exists to prevent.
"""
import argparse
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[4]
SOURCE = ROOT / ".github" / "project" / "qa" / "prep" / "measure_requant_parity.c"
CMSIS_INCLUDE = ROOT / "workspace" / "referential_repos" / "CMSIS-NN" / "Include"

#: A multiplier that is wrong by one bit. Large enough to change a rounding decision, small enough
#: that the result is still a legal q31 value.
WRONG_MULTIPLIER_BIAS = 1


def _build(out: pathlib.Path, define: str | None = None) -> None:
    cmd = [
        "cc", "-std=c11", "-O2",
        "-I", str(ROOT / "include"),
        "-I", str(ROOT / "src" / "kernel" / "scalar"),
        "-I", str(CMSIS_INCLUDE),
        *([f"-D{define}"] if define else []),
        "-o", str(out),
        str(SOURCE),
        str(ROOT / "src" / "kernel" / "scalar" / "quant.c"),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        print(done.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"measure_requant_parity: build failed with {done.returncode}")


def _run(binary: pathlib.Path) -> tuple[int, str]:
    done = subprocess.run([str(binary)], capture_output=True, text=True)
    return done.returncode, (done.stdout + done.stderr).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true",
                    help="require the harness to fail when the two sides disagree")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        if not args.selftest:
            binary = pathlib.Path(tmp) / "requant_parity"
            _build(binary)
            code, text = _run(binary)
            print(text)
            return code

        # The fixture has to fail on its own rule's wording: a bias on the multiplier that is
        # applied only to the CMSIS-NN side. If it still reports zero mismatches, the sweep is not
        # reaching the rounding decisions and the green line above proves nothing.
        binary = pathlib.Path(tmp) / "requant_parity_wrong"
        _build(binary, define=f"MEASURE_WRONG_MULTIPLIER={WRONG_MULTIPLIER_BIAS}")
        code, text = _run(binary)
        print(text)
        if code == 0:
            print("[requant-parity:selftest] FAIL a biased multiplier still agreed, so the sweep "
                  "does not reach the rounding decisions", file=sys.stderr)
            return 1
        if "NOT the same function" not in text:
            print("[requant-parity:selftest] FAIL it failed for some other reason than the one the "
                  "fixture injects", file=sys.stderr)
            return 1
        print("[requant-parity:selftest] OK the harness turns red on its own rule")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
