#!/usr/bin/env python3
"""Emit the `shape_min` fixture: the structure class E (bounded shape) minimum
artifact (AX-3, ADR-E9).

What it is: a v8 `.infr` container whose graph is one `add` node over two f32
inputs `x` and `z` producing `y`, with a bounded shape table carried as an
INFRMETA `shape_table` record.  The graph's own slot records declare the small
shape `[4]`; the table lists two allowed shapes, index 0 = `[4]` and index 1 =
`[2048]` (the same axis on all three runtime slots).  A plan binds one entry
and gets a fixed layout for it: workspace 48 B for `[4]` and 24576 B for
`[2048]`, which sits above the `cortex-m23-32k` arena cap (16384 B) and inside
`cortex-m4-qemu` (65536 B) -- the MCU profile difference this fixture exists to
show.

The arithmetic: `y[i] = x[i] + z[i]` over the bound extent.  The emitted bytes
carry the shape table and deterministic self-description (producer, graph@8,
shape_table@1, ops, dtypes).

Usage:
    python3 .github/project/qa/prep/emit_structure_shape.py
    python3 .github/project/qa/prep/emit_structure_shape.py --check
    python3 .github/project/qa/prep/emit_structure_shape.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blobfmt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "format" / "shape_min.infr"

VERSION = 8
SMALL_EXTENT = 4
LARGE_EXTENT = 2048
SLOT_COUNT = 3
SHAPES = [
    {0: [SMALL_EXTENT], 1: [SMALL_EXTENT], 2: [SMALL_EXTENT]},
    {0: [LARGE_EXTENT], 1: [LARGE_EXTENT], 2: [LARGE_EXTENT]},
]
WORKSPACE_BYTES = [48, 24576]


def reference(x: list[float], z: list[float]) -> list[float]:
    return [a + b for a, b in zip(x, z)]


def build() -> tuple[bytes, list[int]]:
    """Return `(container_bytes, expected_workspace_per_shape)`.

    Slots: 0 `x`, 1 `z` (runtime f32 inputs), 2 `y` (f32 output).  Nodes: two
    `input` declarations, one `add` node and one `output` declaration.
    """
    slots = [
        ("x", [SMALL_EXTENT], b"", blobfmt.DTYPE_F32, None),
        ("z", [SMALL_EXTENT], b"", blobfmt.DTYPE_F32, None),
        ("y", [SMALL_EXTENT], b"", blobfmt.DTYPE_F32, None),
    ]
    nodes = [
        {"op": "input", "outputs": ["x"]},
        {"op": "input", "outputs": ["z"]},
        {"op": "add", "inputs": ["x", "z"], "outputs": ["y"]},
        {"op": "output", "inputs": ["y"]},
    ]
    graph = blobfmt.build(slots, nodes, version=VERSION)
    version_seen, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    assert version_seen == VERSION
    assert node_count == 4, node_count
    assert slot_count == SLOT_COUNT, slot_count

    records = blobfmt.decode_meta(blobfmt.meta_for_graph(graph))
    assert records is not None
    records.append({
        "kind": blobfmt.META_KIND_REQUIRE_FEATURE,
        "flags": 0,
        "version": 1,
        "name": "shape_table",
        "payload": b"",
    })
    records.append({
        "kind": blobfmt.META_KIND_SHAPE_TABLE,
        "flags": 0,
        "version": blobfmt.SHAPE_TABLE_SCHEMA_VERSION,
        "name": "shapes",
        "payload": blobfmt.encode_shape_table(SHAPES),
    })
    meta = blobfmt.encode_meta(records)
    container = blobfmt.container_from_graph(graph, meta=meta)
    workspace = []
    for entry in SHAPES:
        total = 0
        for slot_index in range(SLOT_COUNT):
            dims = entry.get(slot_index)
            elements = 1
            for dim in dims or []:
                elements *= dim
            align = 8
            raw = elements * 4
            total += (raw + align - 1) // align * align
        workspace.append(total)
    assert workspace == WORKSPACE_BYTES, workspace
    return container, workspace


def selftest() -> int:
    container, workspace = build()
    assert reference([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) == [11.0, 22.0, 33.0, 44.0]
    table = blobfmt.container_shape_table(container)
    assert table == SHAPES, table
    meta_payload = next(payload for s_type, _flags, payload in blobfmt.container_sections(container)
                        if s_type == blobfmt.SECTION_META)
    records = blobfmt.decode_meta(meta_payload)
    features = {(record["name"], record["version"]) for record in records
                if record["kind"] == blobfmt.META_KIND_REQUIRE_FEATURE}
    assert ("graph", VERSION) in features and ("shape_table", 1) in features, features
    graph = next(payload for s_type, _flags, payload in blobfmt.container_sections(container)
                 if s_type == blobfmt.SECTION_GRAPH)
    _version, node_count, slot_count, slots = blobfmt.walk_slots(graph)
    assert slot_count == SLOT_COUNT and node_count == 4
    assert slots[0]["dims"][0] == SMALL_EXTENT and slots[2]["dims"][0] == SMALL_EXTENT
    print(f"shape_min selftest: {len(container)} B, {slot_count} slots, {node_count} nodes, "
          f"shapes -> {table}, workspace -> {workspace}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(FIXTURE))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()

    if arguments.selftest:
        return selftest()

    container, workspace = build()
    if arguments.check:
        committed = pathlib.Path(arguments.out).read_bytes()
        if committed != container:
            print(f"shape_min: {arguments.out} differs from the emitter; re-run without --check")
            return 1
        print(f"shape_min: {arguments.out} matches ({len(container)} B, sha256 "
              f"{hashlib.sha256(container).hexdigest()[:16]}, workspace -> {workspace})")
        return 0

    pathlib.Path(arguments.out).write_bytes(container)
    print(f"wrote {arguments.out}: {len(container)} B, 3 slots, 4 nodes, workspace -> {workspace}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
