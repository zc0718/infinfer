#!/usr/bin/env python3
"""Emit the `route_min` fixture: the structure class C (sparse conditional)
minimum artifact (AX-2, ADR-E9).

What it is: a v8 `.infr` container whose graph is one `sparse_conditional` node
over a `[2]` gate input and two constant branches of shape `[3]`, producing one
`[3]` output. The node declares `p = (k, branches, 0, 0) = (1, 2, 0, 0)`.

The arithmetic: top-1 routing -- the branch with the higher gate score is copied
to the output; a tie picks the lower branch index. With
`branch0 = [1.0, -2.0, 3.5]` and `branch1 = [4.0, 5.0, -6.0]` the answer is
branch 0 when `gate[0] >= gate[1]` and branch 1 when `gate[1] > gate[0]`.

Usage:
    python3 .github/project/qa/prep/emit_structure_route.py
    python3 .github/project/qa/prep/emit_structure_route.py --check
    python3 .github/project/qa/prep/emit_structure_route.py --selftest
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
FIXTURE = ROOT / "test_package" / "resources" / "format" / "route_min.infr"

VERSION = 8
K_CHOICE = 1
BRANCHES = 2
EXTENT = 3
BRANCH0_VALUES = [1.0, -2.0, 3.5]
BRANCH1_VALUES = [4.0, 5.0, -6.0]


def f32_bytes(values) -> bytes:
    return b"".join(struct.pack("<f", float(value)) for value in values)


def reference(gate: list[float]) -> list[float]:
    """Top-1 with a tie going to the lower index, written from the definition."""
    chosen = 1 if gate[1] > gate[0] else 0
    return list((BRANCH0_VALUES, BRANCH1_VALUES)[chosen])


def build() -> tuple[bytes, list[float]]:
    """Return `(container_bytes, expected_for_tie)`.

    Slots: 0 `gate` (runtime input), 1 `b0`, 2 `b1` (f32 constants), 3 `y`
    (output). Nodes: one `input` declaration, one `sparse_conditional` with
    `p = (k, branches, 0, 0)` and one `output` declaration.
    """
    slots = [
        ("gate", [BRANCHES], b"", blobfmt.DTYPE_F32, None),
        ("b0", [EXTENT], f32_bytes(BRANCH0_VALUES), blobfmt.DTYPE_F32, None),
        ("b1", [EXTENT], f32_bytes(BRANCH1_VALUES), blobfmt.DTYPE_F32, None),
        ("y", [EXTENT], b"", blobfmt.DTYPE_F32, None),
    ]
    nodes = [
        {"op": "input", "outputs": ["gate"]},
        {"op": "sparse_conditional", "inputs": ["gate", "b0", "b1"], "outputs": ["y"],
         "p": (K_CHOICE, BRANCHES, 0, 0)},
        {"op": "output", "inputs": ["y"]},
    ]
    graph = blobfmt.build(slots, nodes, version=VERSION)
    version_seen, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    assert version_seen == VERSION
    assert slot_count == 4, slot_count
    assert node_count == 3, node_count
    container = blobfmt.container_from_graph(graph, meta=None)
    return container, reference([0.5, 0.5])


def selftest() -> int:
    container, tie_output = build()
    assert tie_output == BRANCH0_VALUES, tie_output
    assert reference([0.25, 0.75]) == BRANCH1_VALUES
    assert reference([0.75, 0.25]) == BRANCH0_VALUES
    graph = next(payload for s_type, _flags, payload in blobfmt.container_sections(container)
                 if s_type == blobfmt.SECTION_GRAPH)
    version, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    assert version == VERSION and slot_count == 4 and node_count == 3
    name = {code: op for op, code in blobfmt.OP.items()}
    route_nodes = [entry for entry in blobfmt.nodes(graph)
                   if name[entry[0]] == "sparse_conditional"]
    assert len(route_nodes) == 1, route_nodes
    assert tuple(route_nodes[0][4][:2]) == (K_CHOICE, BRANCHES), route_nodes[0][4]
    print(f"route_min selftest: {len(container)} B, {slot_count} slots, {node_count} nodes, "
          f"tie -> {tie_output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(FIXTURE))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()

    if arguments.selftest:
        return selftest()

    container, tie_output = build()
    if arguments.check:
        committed = pathlib.Path(arguments.out).read_bytes()
        if committed != container:
            print(f"route_min: {arguments.out} differs from the emitter; re-run without --check")
            return 1
        print(f"route_min: {arguments.out} matches ({len(container)} B, sha256 "
              f"{hashlib.sha256(container).hexdigest()[:16]}, tie -> {tie_output})")
        return 0

    pathlib.Path(arguments.out).write_bytes(container)
    print(f"wrote {arguments.out}: {len(container)} B, 4 slots, 3 nodes, tie -> {tie_output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
