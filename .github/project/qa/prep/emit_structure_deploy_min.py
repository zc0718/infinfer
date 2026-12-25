#!/usr/bin/env python3
"""Emit the `structure_deploy_min` fixture: the structure class G (deploy
envelope) minimum artifact (AX-1, ADR-E9).

What it is: a v8 `.infr` container whose graph is an f32 add chain of **65
slots / 65 nodes** with one external weight record (8 bytes, two f32 values) and
the deterministic self-description (`INFRMETA`: producer, `graph` v8 feature, the
operators and the stored dtype).

Why a chain that long: G is the *deployment/capacity* class. Its MVP has to be
accepted by the default profile (256 slots / 256 nodes) and the SoC profile
(512 / 512), and refused by the MCU profiles (`cortex-m23-32k` 32 / 32 and
`cortex-m4-qemu` 64 / 64) at plan time with a named capacity reason. 65 is the
smallest slot count that exceeds both MCU caps; the same number of nodes keeps
the deficit symmetric. The 65 slots are 63 chain slots + input + external weight.

The arithmetic is exact in f32: `y = input + 63 * weight`, with input
`[1, 2]` and weight `[10, 20]`, so the expected output is `[631, 1262]`.

The external weight is declared through `INFR_SECTION_TENSORS` with the CRC32 of
its 8 bytes (offset 0, length 8); the runtime binds it zero-copy.

Usage:
    python3 .github/project/qa/prep/emit_structure_deploy_min.py            # write fixture
    python3 .github/project/qa/prep/emit_structure_deploy_min.py --check    # must match committed bytes
    python3 .github/project/qa/prep/emit_structure_deploy_min.py --selftest # independent reference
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
FIXTURE = ROOT / "test_package" / "resources" / "format" / "structure_deploy_min.infr"

VERSION = 8
CHAIN_ADDS = 63
EXPECTED_SLOTS = 2 + CHAIN_ADDS   # input + weight + 63 chain slots = 65
EXPECTED_NODES = 1 + CHAIN_ADDS + 1  # input + 63 add + output = 65
EXTENT = 2

INPUT_VALUES = [1.0, 2.0]
WEIGHT_VALUES = [10.0, 20.0]


def f32_bytes(values) -> bytes:
    return b"".join(struct.pack("<f", float(value)) for value in values)


def build() -> tuple[bytes, list[float]]:
    """Return `(container_bytes, expected_output)`.

    Slots: 0 input, 1 weight (external), 2..64 the chain. Nodes: one `input`
    declaration, 63 `add` nodes (`prev + weight`) and one `output` declaration.
    """
    slots = [
        ("input", [EXTENT], b"", blobfmt.DTYPE_F32, None),
        ("weight", [EXTENT], b"", blobfmt.DTYPE_F32, None),
    ]
    for index in range(CHAIN_ADDS):
        slots.append((f"a{index}", [EXTENT], b"", blobfmt.DTYPE_F32, None))

    nodes = [{"op": "input", "outputs": ["input"]}]
    previous = "input"
    for index in range(CHAIN_ADDS):
        out = f"a{index}"
        nodes.append({"op": "add", "inputs": [previous, "weight"], "outputs": [out]})
        previous = out
    nodes.append({"op": "output", "inputs": [previous]})

    graph = blobfmt.build(slots, nodes, version=VERSION)
    version_seen, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    assert version_seen == VERSION
    assert slot_count == EXPECTED_SLOTS, (slot_count, EXPECTED_SLOTS)
    assert node_count == EXPECTED_NODES, (node_count, EXPECTED_NODES)

    weight_bytes = f32_bytes(WEIGHT_VALUES)
    table = blobfmt.encode_external_table([{
        "slot_index": 1,
        "offset": 0,
        "length": len(weight_bytes),
        "crc32": blobfmt.container_crc32(weight_bytes),
    }])
    container = blobfmt.container_from_graph(graph, meta=None, external_table=table)

    # Independent reference: 63 additions of the same weight, in double.
    output = [INPUT_VALUES[i] + CHAIN_ADDS * WEIGHT_VALUES[i] for i in range(EXTENT)]
    return container, output


def selftest() -> int:
    container, output = build()
    assert output == [631.0, 1262.0], output
    graph = next(payload for s_type, _flags, payload in blobfmt.container_sections(container)
                 if s_type == blobfmt.SECTION_GRAPH)
    version, node_count, slot_count, _slots = blobfmt.walk_slots(graph)
    ops = [entry[0] for entry in blobfmt.nodes(graph)]
    name = {code: op for op, code in blobfmt.OP.items()}
    assert version == VERSION and slot_count == EXPECTED_SLOTS and node_count == EXPECTED_NODES
    assert sum(1 for code in ops if name[code] == "add") == CHAIN_ADDS
    assert len(blobfmt.container_external_table(container)) == 1
    print(f"structure_deploy_min selftest: {len(container)} B, "
          f"{slot_count} slots, {node_count} nodes, output {output}")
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
            print(f"structure_deploy_min: {arguments.out} differs from the emitter; re-run without --check")
            return 1
        print(f"structure_deploy_min: {arguments.out} matches ({len(container)} B, sha256 "
              f"{hashlib.sha256(container).hexdigest()[:16]}, output {output})")
        return 0

    pathlib.Path(arguments.out).write_bytes(container)
    print(f"wrote {arguments.out}: {len(container)} B, {EXPECTED_SLOTS} slots, "
          f"{EXPECTED_NODES} nodes, output {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
