#!/ usr / bin / env python3
"""Emit the `scan_min` fixture: the structure class B (stateful scan) minimum
artifact (AX-2, ADR-E9).

What it is: a v8 `.infr` container whose graph is one `stateful_scan` node over
a `[4, 2]` input `x`, constant vectors `a`, `b`, `s0` of length 2 and output `y`
of shape `[4, 2]`. The node's declared bound is `max_steps = 4`, equal to the
number of rows the graph runs.

The arithmetic: row `t` of `y` is `s_t = a * s_{t-1} + b * x_t` with
`s_{-1} = s0`. Every value is an exact binary fraction, so the f32 answer is
exact: for `x = [[1, 2], [-1, 0.5], [0, 4], [3, -2]]` the rows are
`[2.5, 0.5]`, `[-0.75, 0.375]`, `[-0.375, 2.09375]`, `[5.8125, -0.4765625]`.

Usage:
    python3 .github/project/qa/prep/emit_structure_scan.py
    python3 .github/project/qa/prep/emit_structure_scan.py --check
    python3 .github/project/qa/prep/emit_structure_scan.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "format" / "scan_min.infr"

VERSION = 8
STEPS = 4
STATE_SIZE = 2
A_VALUES = [0.5, 0.25]
B_VALUES = [2.0, 0.5]
S0_VALUES = [1.0, -2.0]
X_VALUES = [[1.0, 2.0], [-1.0, 0.5], [0.0, 4.0], [3.0, -2.0]]


def f32_bytes(values) -> bytes:
    return b"".join(struct.pack("<f", float(value)) for value in values)


def reference(x_rows) -> list[list[float]]:
    """The recurrence written from its definition, in double precision."""
    state = list(S0_VALUES)
    output = []
    for row in x_rows:
        state = [A_VALUES[j] * state[j] + B_VALUES[j] * row[j] for j in range(STATE_SIZE)]
        output.append(list(state))
    return output


def build() -> tuple[bytes, list[list[float]]]:
    """Return `(container_bytes, expected_rows)`.

    Slots: 0 `x` (runtime input), 1 `a`, 2 `b`, 3 `s0` (f32 constants), 4 `y`
    (output). Nodes: one `input` declaration, one `stateful_scan` with
    `p = (max_steps, 0, 0, 0)` and one `output` declaration.
    """
    slots = [
        ("x", [STEPS, STATE_SIZE], b"", blobfmt.DTYPE_F32, None),
        ("a", [STATE_SIZE], f32_bytes(A_VALUES), blobfmt.DTYPE_F32, None),
        ("b", [STATE_SIZE], f32_bytes(B_VALUES), blobfmt.DTYPE_F32, None),
        ("s0", [STATE_SIZE], f32_bytes(S0_VALUES), blobfmt.DTYPE_F32, None),
        ("y", [STEPS, STATE_SIZE], b"", blobfmt.DTYPE_F32, None),
    ]
    nodes = [
        {"op": "input", "outputs": ["x"]},
        {"op": "stateful_scan", "inputs": ["x", "a", "b", "s0"], "outputs": ["y"],
         "p": (STEPS, 0, 0, 0)},
        {"op": "output", "inputs": ["y"]},
    ]
    graph = blobfmt.build(slots, nodes, version=VERSION)
    version_seen, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    assert version_seen == VERSION
    assert slot_count == 5, slot_count
    assert node_count == 3, node_count
    container = blobfmt.container_from_graph(graph, meta=None)
    return container, reference(X_VALUES)


def selftest() -> int:
    container, output = build()
    assert output == [[2.5, 0.5], [-0.75, 0.375], [-0.375, 2.09375], [5.8125, -0.4765625]], output
    graph = next(payload for s_type, _flags, payload in blobfmt.container_sections(container)
                 if s_type == blobfmt.SECTION_GRAPH)
    version, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    assert version == VERSION and slot_count == 5 and node_count == 3
    name = {code: op for op, code in blobfmt.OP.items()}
    scan_nodes = [entry for entry in blobfmt.nodes(graph) if name[entry[0]] == "stateful_scan"]
    assert len(scan_nodes) == 1, scan_nodes
    assert scan_nodes[0][4][0] == STEPS, scan_nodes[0][4]
    print(f"scan_min selftest: {len(container)} B, {slot_count} slots, {node_count} nodes, "
          f"rows {output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(FIXTURE))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()

    if arguments.selftest:
        return selftest()

    container, output = build()
    if arguments.check:
        committed = pathlib.Path(arguments.out).read_bytes()
        if committed != container:
            print(f"scan_min: {arguments.out} differs from the emitter; re-run without --check")
            return 1
        print(f"scan_min: {arguments.out} matches ({len(container)} B, sha256 "
              f"{hashlib.sha256(container).hexdigest()[:16]}, rows {output})")
        return 0

    pathlib.Path(arguments.out).write_bytes(container)
    print(f"wrote {arguments.out}: {len(container)} B, 5 slots, 3 nodes, rows {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
