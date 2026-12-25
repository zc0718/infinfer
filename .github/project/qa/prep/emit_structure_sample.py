#!/usr/bin/env python3
"""Emit the `sample_min` fixture: the structure class D (irregular dataop)
minimum artifact (AX-3, ADR-E9).

What it is: a v8 `.infr` container whose graph is one `gather` node over a
rank-2 `[2, 5]` f32 data input and a rank-2 `[4, 2]` int32 coordinate input,
producing a rank-1 `[4]` f32 output. Each coordinate pair `(row, col)` selects
one element of the data rectangle; a pair outside `[0, rows) x [0, cols)` writes
the fixed out-of-bounds value `0.0` (the row's declared policy -- no clamping
and no wrapping).

The arithmetic: with `data = [[1, 2, 3, 4, 5], [10, 20, 30, 40, 50]]` and
coordinates `[(0, 0), (1, 4), (0, 2), (1, 1)]` the answer is
`[1, 50, 3, 20]`. The input rectangle is deliberately non-square so a transpose
bug cannot pass.

Usage:
    python3 .github/project/qa/prep/emit_structure_sample.py
    python3 .github/project/qa/prep/emit_structure_sample.py --check
    python3 .github/project/qa/prep/emit_structure_sample.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "format" / "sample_min.infr"

VERSION = 8
ROWS = 2
COLS = 5
COUNT = 4
DATA = [[1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]]
COORDS = [(0, 0), (1, 4), (0, 2), (1, 1)]


def reference(data: list[list[float]], coords: list[tuple[int, int]]) -> list[float]:
    """The declared rule, written from the definition (zero fill outside)."""
    rows = len(data)
    cols = len(data[0]) if rows else 0
    out = []
    for row, col in coords:
        if 0 <= row < rows and 0 <= col < cols:
            out.append(data[row][col])
        else:
            out.append(0.0)
    return out


def build() -> tuple[bytes, list[float]]:
    """Return `(container_bytes, expected_output)`.

    Slots: 0 `data` `[2, 5]` f32 runtime input, 1 `index` `[4, 2]` i32 runtime
    input, 2 `y` `[4]` f32 output. Nodes: two `input` declarations, one
    `gather` node and one `output` declaration.
    """
    slots = [
        ("data", [ROWS, COLS], b"", blobfmt.DTYPE_F32, None),
        ("index", [COUNT, 2], b"", blobfmt.DTYPE_I32, None),
        ("y", [COUNT], b"", blobfmt.DTYPE_F32, None),
    ]
    nodes = [
        {"op": "input", "outputs": ["data"]},
        {"op": "input", "outputs": ["index"]},
        {"op": "gather", "inputs": ["data", "index"], "outputs": ["y"]},
        {"op": "output", "inputs": ["y"]},
    ]
    graph = blobfmt.build(slots, nodes, version=VERSION)
    version_seen, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    assert version_seen == VERSION
    assert node_count == 4, node_count
    assert slot_count == 3, slot_count
    container = blobfmt.container_from_graph(graph, meta=None)
    return container, reference(DATA, COORDS)


def selftest() -> int:
    container, answer = build()
    assert answer == [1.0, 50.0, 3.0, 20.0], answer
    assert reference(DATA, [(-1, 0), (2, 0), (0, 5), (1, -1)]) == [0.0, 0.0, 0.0, 0.0]
    assert reference(DATA, [(1, 4), (1, 999), (0, -7), (0, 4)]) == [50.0, 0.0, 0.0, 5.0]
    graph = next(payload for s_type, _flags, payload in blobfmt.container_sections(container)
                 if s_type == blobfmt.SECTION_GRAPH)
    version, node_count, slot_count, slots = blobfmt.walk_slots(graph)
    assert version == VERSION and slot_count == 3 and node_count == 4
    assert slots[0]["dims"][:2] == [ROWS, COLS]
    assert slots[0]["rank"] == 2 and slots[1]["dims"][:2] == [COUNT, 2]
    assert slots[1]["rank"] == 2 and slots[2]["dims"][0] == COUNT
    name = {code: op for op, code in blobfmt.OP.items()}
    gather_nodes = [entry for entry in blobfmt.nodes(graph) if name[entry[0]] == "gather"]
    assert len(gather_nodes) == 1, gather_nodes
    assert len(gather_nodes[0][2]) == 2 and len(gather_nodes[0][3]) == 1
    print(f"sample_min selftest: {len(container)} B, {slot_count} slots, {node_count} nodes, "
          f"answer -> {answer}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(FIXTURE))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()

    if arguments.selftest:
        return selftest()

    container, answer = build()
    if arguments.check:
        committed = pathlib.Path(arguments.out).read_bytes()
        if committed != container:
            print(f"sample_min: {arguments.out} differs from the emitter; re-run without --check")
            return 1
        print(f"sample_min: {arguments.out} matches ({len(container)} B, sha256 "
              f"{hashlib.sha256(container).hexdigest()[:16]}, answer -> {answer})")
        return 0

    pathlib.Path(arguments.out).write_bytes(container)
    print(f"wrote {arguments.out}: {len(container)} B, 3 slots, 4 nodes, answer -> {answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
