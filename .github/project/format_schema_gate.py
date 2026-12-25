#!/usr/bin/env python3
"""Field-level format schema parity gate.

`src/spec/format.yml` is the single source for every wire field offset and
version shape.  This gate proves three independent things agree on every field
of every supported graph version:

  * the product C++ decoder (`src/format/blob_graph.cpp` + `container.c` + `shape_binding.cpp`),
    compiled together with only the two tiny helpers it needs;
  * the hand-written Python reader (`api/infinfer_import/blobfmt.py`);
  * the host test-header reader (`test_package/test/unit/blob_graph.hpp`);
  * the KAT C reader's `KAT_BLOB_FIELD_DIGEST` probe;
  * a generic schema decoder that reads `format.yml` directly.

Each decoder feeds the same FNV-1a canonical stream (every slot field, payload,
quantisation record, node field and dilation word), so a reader that drops or
misplaces one field changes the digest even when the status is still OK.

The gate is deliberately pure source + compiler: it never needs `workspace/`,
a conan cache, or a test binary from another job.  A missing compiler is a red
failure, not a silent skip.

Usage: ``python3 .github/project/format_schema_gate.py`` / ``--selftest``.
"""

import argparse
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
FORMAT_MANIFEST = pathlib.Path("src/spec/format.yml")
VOCAB_MANIFEST = pathlib.Path("src/spec/vocab.yml")
KAT_READER = ROOT / ".github" / "project" / "qa" / "kat" / "blob_graph.c"
sys.path.insert(0, str(ROOT / "api" / "infinfer_import"))

import blobfmt  # noqa: E402  (path is set above so the real module loads)

NO_SLOT = 0xFFFFFFFF
FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211


PROBE_SOURCE = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include <infinfer/format/blob_graph.h>
#include <infinfer/runtime/backend.h>
#include <infinfer/runtime/graph.h>

namespace probe_vocab {
#include "src/format/vocab_generated.inc"
}

extern "C" void *infr_graph_slot_data(const infr_graph *, uint32_t) { return nullptr; }
extern "C" size_t infr_dtype_size(infr_dtype) { return 0U; }
extern "C" uint32_t infr_backend_descriptor_count(void) { return 0U; }
extern "C" const infr_backend_descriptor *infr_backend_descriptor_at(uint32_t) { return nullptr; }
extern "C" infr_status infr_backend_descriptor_query(const infr_backend_descriptor *,
                                                      const infr_backend_query *) {
    return INFR_ERR_UNSUPPORTED;
}

static uint32_t op_code_of(const char *name) {
    for (const auto &row : probe_vocab::kOps) {
        if (std::strcmp(row.name, name) == 0) {
            return row.code;
        }
    }
    return 0xFFFFFFFFU;
}

static uint32_t act_code_of(const char *name) {
    for (const auto &row : probe_vocab::kActRows) {
        if (std::strcmp(row.name, name) == 0) {
            return static_cast<uint32_t>(row.kind);
        }
    }
    return 0xFFFFFFFFU;
}

static uint64_t digest = 1469598103934665603ULL;

static void mix_bytes(const void *data, size_t len) {
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < len; ++i) {
        digest ^= static_cast<uint64_t>(bytes[i]);
        digest *= 1099511628211ULL;
    }
}

static void mix_u32(uint32_t value) {
    unsigned char bytes[4];
    bytes[0] = static_cast<unsigned char>(value & 0xFFU);
    bytes[1] = static_cast<unsigned char>((value >> 8) & 0xFFU);
    bytes[2] = static_cast<unsigned char>((value >> 16) & 0xFFU);
    bytes[3] = static_cast<unsigned char>((value >> 24) & 0xFFU);
    mix_bytes(bytes, sizeof(bytes));
}

static void mix_f32(float value) {
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    mix_u32(bits);
}

static void mix_string(const char *value) {
    const size_t len = std::strlen(value);
    mix_u32(static_cast<uint32_t>(len));
    mix_bytes(value, len);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    std::ifstream stream(argv[1], std::ios::binary);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(stream)),
                                     std::istreambuf_iterator<char>());
    if (!stream.good() && bytes.empty()) {
        return 3;
    }
    infr_blob_graph blob{};
    if (infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob) != INFR_OK) {
        return 4;
    }
    mix_u32(blob.version);
    mix_u32(blob.node_count);
    mix_u32(blob.slot_count);
    for (uint32_t i = 0U; i < blob.slot_count; ++i) {
        infr_blob_slot slot{};
        if (infr_blob_graph_slot(&blob, i, &slot) != INFR_OK) {
            return 5;
        }
        mix_string(slot.name);
        mix_u32(static_cast<uint32_t>(slot.dtype));
        mix_u32(slot.rank);
        for (uint32_t axis = 0U; axis < 4U; ++axis) {
            mix_u32(slot.dims[axis]);
        }
        mix_u32(slot.byte_len);
        mix_u32(static_cast<uint32_t>(slot.quant_kind));
        mix_f32(slot.scale);
        mix_u32(static_cast<uint32_t>(slot.zero_point));
        mix_u32(slot.channel_count);
        mix_u32(slot.flags);
        mix_u32(slot.persistent);
        mix_u32(slot.weight_layout);
        for (uint32_t c = 0U; c < slot.channel_count; ++c) {
            mix_f32(slot.channel_scales[c]);
        }
        if (slot.byte_len != 0U && slot.payload != nullptr) {
            mix_bytes(slot.payload, slot.byte_len);
        }
    }
    for (uint32_t i = 0U; i < blob.node_count; ++i) {
        infr_blob_node node{};
        if (infr_blob_graph_node(&blob, i, &node) != INFR_OK) {
            return 6;
        }
        mix_u32(op_code_of(node.op));
        mix_u32(act_code_of(node.act));
        mix_u32(node.input_count);
        for (uint32_t k = 0U; k < node.input_count; ++k) {
            mix_u32(node.inputs[k]);
        }
        mix_u32(node.output_count);
        for (uint32_t k = 0U; k < node.output_count; ++k) {
            mix_u32(node.outputs[k]);
        }
        for (uint32_t k = 0U; k < 4U; ++k) {
            mix_u32(node.params[k]);
        }
        mix_u32(node.dilation_h);
        mix_u32(node.dilation_w);
    }
    std::printf("%016llx\n", static_cast<unsigned long long>(digest));
    return 0;
}
"""


TEST_HPP_PROBE_SOURCE = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "blob_graph.hpp"

static uint64_t digest = 1469598103934665603ULL;

static void mix_bytes(const void *data, size_t len) {
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < len; ++i) {
        digest ^= static_cast<uint64_t>(bytes[i]);
        digest *= 1099511628211ULL;
    }
}

static void mix_u32(uint32_t value) {
    unsigned char bytes[4];
    bytes[0] = static_cast<unsigned char>(value & 0xFFU);
    bytes[1] = static_cast<unsigned char>((value >> 8) & 0xFFU);
    bytes[2] = static_cast<unsigned char>((value >> 16) & 0xFFU);
    bytes[3] = static_cast<unsigned char>((value >> 24) & 0xFFU);
    mix_bytes(bytes, sizeof(bytes));
}

static void mix_f32(float value) {
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    mix_u32(bits);
}

static void mix_string(const char *value) {
    const size_t len = std::strlen(value);
    mix_u32(static_cast<uint32_t>(len));
    mix_bytes(value, len);
}

static uint32_t mapped_dtype(uint32_t wire) {
    switch (wire) {
    case 1U: return static_cast<uint32_t>(INFR_DTYPE_F32);
    case 2U: return static_cast<uint32_t>(INFR_DTYPE_I8);
    case 3U: return static_cast<uint32_t>(INFR_DTYPE_I32);
    case 4U: return static_cast<uint32_t>(INFR_DTYPE_F16);
    case 5U: return static_cast<uint32_t>(INFR_DTYPE_BF16);
    default: return 0U;
    }
}

static uint32_t read_u32(const unsigned char *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

static void mix_node(uint32_t op, uint32_t act, const uint32_t *inputs, uint32_t in_count,
                     const uint32_t *outputs, uint32_t out_count, const uint32_t *params,
                     uint32_t dil_h, uint32_t dil_w) {
    mix_u32(op);
    mix_u32(act);
    mix_u32(in_count);
    for (uint32_t i = 0; i < in_count; ++i) mix_u32(inputs[i]);
    mix_u32(out_count);
    for (uint32_t i = 0; i < out_count; ++i) mix_u32(outputs[i]);
    for (uint32_t i = 0; i < 4U; ++i) mix_u32(params[i]);
    mix_u32(dil_h);
    mix_u32(dil_w);
}

static void mix_slot(const char *name, uint32_t dtype, uint32_t rank, const uint32_t *dims,
                     uint32_t byte_len, uint32_t quant_kind, float scale, int32_t zero_point,
                     uint32_t channel_count, uint32_t flags, const unsigned char *payload,
                     const unsigned char *scales_at) {
    mix_string(name);
    mix_u32(mapped_dtype(dtype));
    mix_u32(rank);
    for (uint32_t axis = 0; axis < 4U; ++axis) mix_u32(dims[axis]);
    mix_u32(byte_len);
    mix_u32(quant_kind);
    mix_f32(scale);
    mix_u32(static_cast<uint32_t>(zero_point));
    mix_u32(channel_count);
    mix_u32(flags);
    mix_u32((flags & 1U) ? 1U : 0U);
    mix_u32((flags & 2U) ? 1U : 0U);
    for (uint32_t c = 0; c < channel_count; ++c) {
        float value = 0.0F;
        std::memcpy(&value, scales_at + (4U * c), sizeof(value));
        mix_f32(value);
    }
    if (byte_len != 0U) mix_bytes(payload, byte_len);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::ifstream stream(argv[1], std::ios::binary);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(stream)),
                                     std::istreambuf_iterator<char>());
    if (bytes.size() < 24U) return 3;
    const uint32_t version = read_u32(bytes.data() + 8);
    mix_u32(version);
    if (version == 3U) {
        infrb::I8Blob blob;
        std::string err;
        if (!infrb::detail::parse_i8(bytes, &blob, &err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 4;
        }
        mix_u32(static_cast<uint32_t>(blob.nodes.size()));
        mix_u32(static_cast<uint32_t>(blob.slots.size()));
        for (const auto &slot : blob.slots) {
            mix_slot(slot.name.c_str(), slot.dtype, slot.rank, slot.dims, slot.byte_len, slot.quant_kind,
                     slot.scale, slot.zero_point, slot.scale_count, slot.flags,
                     blob.bytes.data() + slot.payload, blob.bytes.data() + slot.scales_at);
        }
        for (const auto &node : blob.nodes) {
            uint32_t inputs[3] = {0, 0, 0};
            uint32_t outputs[1] = {0};
            uint32_t in_count = 0U;
            const uint32_t candidates[3] = {node.in_slot, node.w_slot, node.b_slot};
            for (uint32_t ref : candidates) {
                if (ref != infrb::kNoSlot) inputs[in_count++] = ref;
            }
            uint32_t out_count = 0U;
            if (node.out_slot != infrb::kNoSlot) {
                outputs[0] = node.out_slot;
                out_count = 1U;
            }
            mix_node(node.op, node.act, inputs, in_count, outputs, out_count, node.p, 1U, 1U);
        }
    } else {
        infrb::Blob blob;
        std::string err;
        if (!infrb::parse(bytes, &blob, &err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 4;
        }
        mix_u32(static_cast<uint32_t>(blob.nodes.size()));
        mix_u32(static_cast<uint32_t>(blob.slots.size()));
        for (const auto &slot : blob.slots) {
            mix_slot(slot.name.c_str(), slot.dtype, slot.rank, slot.dims, slot.byte_len, slot.quant_kind,
                     slot.scale, slot.zero_point, slot.scale_count, slot.flags,
                     blob.bytes.data() + slot.payload, blob.bytes.data() + slot.scales_at);
        }
        for (const auto &node : blob.nodes) {
            mix_node(node.op, node.act, node.refs, node.in_count, node.refs + node.in_count,
                     node.out_count, node.p, node.dil_h, node.dil_w);
        }
    }
    std::printf("%016llx\n", static_cast<unsigned long long>(digest));
    return 0;
}
"""


KAT_PROBE_SOURCE = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int kat_blob_field_digest(const unsigned char *bytes, uint32_t byte_len, uint64_t *out);

int main(int argc, char **argv) {
    FILE *file;
    long size;
    unsigned char *bytes;
    uint64_t digest = 0U;
    int status;
    if (argc != 2) return 2;
    file = fopen(argv[1], "rb");
    if (file == NULL) return 3;
    fseek(file, 0L, SEEK_END);
    size = ftell(file);
    fseek(file, 0L, SEEK_SET);
    if (size < 0) {
        fclose(file);
        return 3;
    }
    bytes = (unsigned char *)malloc((size_t)size + 1U);
    if (bytes == NULL) {
        fclose(file);
        return 3;
    }
    if (fread(bytes, 1U, (size_t)size, file) != (size_t)size) {
        free(bytes);
        fclose(file);
        return 3;
    }
    fclose(file);
    status = kat_blob_field_digest(bytes, (uint32_t)size, &digest);
    free(bytes);
    if (status != 0) {
        printf("ERR:%d\n", status);
        return 0;
    }
    printf("%016llx\n", (unsigned long long)digest);
    return 0;
}
"""


def load_yaml(relative: pathlib.Path):
    import yaml

    return yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))


class Mixer:
    def __init__(self):
        self.value = FNV_OFFSET

    def bytes(self, payload: bytes):
        for byte in payload:
            self.value ^= byte
            self.value = (self.value * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF

    def u32(self, value: int):
        self.bytes(struct.pack("<I", value & 0xFFFFFFFF))

    def f32(self, value: float):
        self.u32(struct.unpack("<I", struct.pack("<f", float(value)))[0])

    def name(self, text: str):
        raw = text.encode("ascii")
        self.u32(len(raw))
        self.bytes(raw)

    def hexdigest(self) -> str:
        return f"{self.value:016x}"


def enum_values(header: str, prefix: str) -> dict:
    values = {}
    for match in re.finditer(rf"({re.escape(prefix)}[A-Z0-9_]+)\s*=\s*(-?\d+)", header):
        values[match.group(1)] = int(match.group(2))
    return values


def load_enums():
    header = (ROOT / "include" / "infinfer" / "kernel" / "kernel.h").read_text(encoding="utf-8")
    dtype_enum = enum_values(header, "INFR_DTYPE_")
    quant_enum = enum_values(header, "INFR_QUANT_")
    vocab = load_yaml(VOCAB_MANIFEST)
    dtype_by_wire = {item["wire_code"]: dtype_enum[item["mapped"]] for item in vocab["dtypes"]}
    dtype_name_by_wire = {item["wire_code"]: item["name"] for item in vocab["dtypes"]}
    quant_names = {
        "none": "INFR_QUANT_NONE",
        "tensor": "INFR_QUANT_PER_TENSOR",
        "channel": "INFR_QUANT_PER_CHANNEL",
        "group": "INFR_QUANT_PER_GROUP",
    }
    quant_by_wire = {
        item["code"]: quant_enum[quant_names[item["name"]]]
        for item in vocab["quant_kinds"]
    }
    return dtype_by_wire, dtype_name_by_wire, quant_by_wire


def field_map(fields):
    return {item["name"]: item for item in fields}


def read_field(data: bytes, base: int, field: dict):
    offset = base + field["offset"]
    kind = field["type"]
    count = field.get("count", 1)
    width = field["width"]
    if kind == "bytes":
        return data[offset:offset + width]
    code = {"u8": "B", "u16": "H", "u32": "I", "u64": "Q", "i32": "i", "f32": "f"}[kind]
    if count == 1:
        return struct.unpack_from("<" + code, data, offset)[0]
    return list(struct.unpack_from("<" + (code * count), data, offset))


def schema_decode(data: bytes, fmt: dict) -> dict:
    graph = fmt["graph"]
    header = field_map(graph["header_fields"])
    if data[:8] != blobfmt.MAGIC:
        raise SystemExit("format-schema: not an INFRKAT image")
    if read_field(data, 0, header["reserved"]) != 0:
        raise SystemExit("format-schema: header reserved field is not zero")
    version = read_field(data, 0, header["version"])
    node_count = read_field(data, 0, header["node_count"])
    slot_count = read_field(data, 0, header["slot_count"])
    shape = next(item for item in graph["versions"] if item["version"] == version)
    node_layout = field_map(graph["node_layouts"][shape["node_layout"]]["fields"])
    slot_layout = field_map(graph["slot_layouts"][shape["slot_layout"]]["fields"])
    op_names = {code: name for name, code in blobfmt.OP.items()}
    act_names = {code: name for name, code in blobfmt.ACT.items()}

    nodes = []
    for index in range(node_count):
        base = graph["header_size"] + (index * shape["node_size"])
        op_code = read_field(data, base, node_layout["op"])
        act_code = read_field(data, base, node_layout["act"])
        if op_code not in op_names or act_code not in act_names:
            raise SystemExit(f"format-schema: node {index} has unknown op/act code")
        node = {
            "op": op_names[op_code],
            "act": act_names[act_code],
            "op_code": op_code,
            "act_code": act_code,
        }
        if "in_count" in node_layout:
            in_count = read_field(data, base, node_layout["in_count"])
            out_count = read_field(data, base, node_layout["out_count"])
            refs = read_field(data, base, node_layout["refs"])
            node["inputs"] = refs[:in_count]
            node["outputs"] = refs[in_count:in_count + out_count]
        else:
            in_ref = read_field(data, base, node_layout["in"])
            out_ref = read_field(data, base, node_layout["out"])
            w_ref = read_field(data, base, node_layout["w"])
            b_ref = read_field(data, base, node_layout["b"])
            node["inputs"] = [ref for ref in (in_ref, w_ref, b_ref) if ref != NO_SLOT]
            node["outputs"] = [] if out_ref == NO_SLOT else [out_ref]
        node["params"] = read_field(data, base, node_layout["params"])
        node["dilation_h"] = read_field(data, base, node_layout["dilation_h"]) if "dilation_h" in node_layout else 1
        node["dilation_w"] = read_field(data, base, node_layout["dilation_w"]) if "dilation_w" in node_layout else 1
        nodes.append(node)

    slots = []
    offset = graph["header_size"] + (node_count * shape["node_size"])
    for index in range(slot_count):
        base = offset
        name_raw = read_field(data, base, slot_layout["name"])
        name = name_raw.split(b"\0", 1)[0].decode("ascii")
        dtype = read_field(data, base, slot_layout["dtype"])
        rank = read_field(data, base, slot_layout["rank"])
        dims = read_field(data, base, slot_layout["dims"])
        byte_len = read_field(data, base, slot_layout["byte_len"])
        if "quant_kind" in slot_layout:
            quant_kind = read_field(data, base, slot_layout["quant_kind"])
            flags = read_field(data, base, slot_layout["flags"])
            scale = read_field(data, base, slot_layout["scale"])
            zero_point = read_field(data, base, slot_layout["zero_point"])
            channel_count = read_field(data, base, slot_layout["channel_count"])
        else:
            quant_kind = 0
            flags = 0
            scale = 0.0
            zero_point = 0
            channel_count = 0
        header_size = shape["slot_header"]
        payload = data[offset + header_size:offset + header_size + byte_len]
        scales_at = offset + header_size + byte_len
        scales = [struct.unpack_from("<f", data, scales_at + (4 * c))[0] for c in range(channel_count)]
        offset += header_size + byte_len + (4 * channel_count)
        slots.append({
            "name": name,
            "dtype": dtype,
            "rank": rank,
            "dims": dims,
            "byte_len": byte_len,
            "quant_kind": quant_kind,
            "scale": scale,
            "zero_point": zero_point,
            "channel_count": channel_count,
            "flags": flags,
            "channel_scales": scales,
            "payload": payload,
        })
    if offset != len(data):
        raise SystemExit(f"format-schema: trailing {len(data) - offset} byte(s) after slots")
    return {
        "version": version,
        "node_count": node_count,
        "slot_count": slot_count,
        "slots": slots,
        "nodes": nodes,
    }


def blobfmt_decode(data: bytes) -> dict:
    version, node_count, slot_count, slots = blobfmt.walk_slots(data)
    op_names = {code: name for name, code in blobfmt.OP.items()}
    act_names = {code: name for name, code in blobfmt.ACT.items()}
    dilations = blobfmt.node_dilations(data)
    nodes = []
    for index, (op, act, inputs, outputs, params) in enumerate(blobfmt.nodes(data)):
        nodes.append({
            "op": op_names[op],
            "act": act_names[act],
            "op_code": op,
            "act_code": act,
            "inputs": list(inputs),
            "outputs": list(outputs),
            "params": list(params),
            "dilation_h": dilations[index][0],
            "dilation_w": dilations[index][1],
        })
    decoded_slots = []
    for slot in slots:
        quant = slot["quant"]
        kind_name = quant["kind"]
        if kind_name.startswith("kind"):
            quant_code = int(kind_name[4:])
        else:
            quant_code = blobfmt.QUANT[kind_name]
        decoded_slots.append({
            "name": slot["name"],
            "dtype": slot["dtype"],
            "rank": slot["rank"],
            "dims": list(slot["dims"]),
            "byte_len": slot["byte_len"],
            "quant_kind": quant_code,
            "scale": quant["scale"],
            "zero_point": quant["zero_point"],
            "channel_count": len(quant["channel_scales"]),
            "flags": slot["flags"],
            "channel_scales": list(quant["channel_scales"]),
            "payload": data[slot["payload"]:slot["payload"] + slot["byte_len"]],
        })
    return {
        "version": version,
        "node_count": node_count,
        "slot_count": slot_count,
        "slots": decoded_slots,
        "nodes": nodes,
    }


def digest_decoded(decoded: dict, dtype_by_wire: dict, quant_by_wire: dict) -> str:
    mixer = Mixer()
    mixer.u32(decoded["version"])
    mixer.u32(decoded["node_count"])
    mixer.u32(decoded["slot_count"])
    for slot in decoded["slots"]:
        mixer.name(slot["name"])
        mixer.u32(dtype_by_wire[slot["dtype"]])
        mixer.u32(slot["rank"])
        for axis in range(4):
            mixer.u32(slot["dims"][axis])
        mixer.u32(slot["byte_len"])
        mixer.u32(quant_by_wire[slot["quant_kind"]])
        mixer.f32(slot["scale"])
        mixer.u32(slot["zero_point"])
        mixer.u32(slot["channel_count"])
        mixer.u32(slot["flags"])
        mixer.u32(1 if (slot["flags"] & 1) else 0)
        mixer.u32(1 if (slot["flags"] & 2) else 0)
        for scale in slot["channel_scales"]:
            mixer.f32(scale)
        mixer.bytes(slot["payload"])
    for node in decoded["nodes"]:
        mixer.u32(node["op_code"])
        mixer.u32(node["act_code"])
        mixer.u32(len(node["inputs"]))
        for ref in node["inputs"]:
            mixer.u32(ref)
        mixer.u32(len(node["outputs"]))
        for ref in node["outputs"]:
            mixer.u32(ref)
        for param in node["params"]:
            mixer.u32(param)
        mixer.u32(node["dilation_h"])
        mixer.u32(node["dilation_w"])
    return mixer.hexdigest()


def make_blob(version: int) -> bytes:
    f32 = lambda value: struct.pack("<f", value)
    if version == blobfmt.VERSION_V2:
        specs = [
            ("x", [1, 2, 2, 1], b""),
            ("w", [1, 1, 1, 1], f32(0.5)),
            ("y", [1, 2, 2, 1], b""),
        ]
        nodes = [
            {"op": "input", "out": "x"},
            {"op": "conv2d", "in": "x", "w": "w", "out": "y", "p": (1, 1, 0, 1)},
        ]
        return blobfmt.build(specs, nodes, version=version)

    specs = [
        ("x", [1, 2, 2, 1], b"", blobfmt.DTYPE_F32, None, 0),
        ("w", [2, 2], struct.pack("<4b", 1, -2, 3, -4), blobfmt.DTYPE_I8,
         {"kind": "channel", "scale": 0.5, "zero_point": -3, "channel_scales": [0.5, 0.25]}, 3),
        ("g", [2, 2], struct.pack("<4b", 1, -2, 3, -4), blobfmt.DTYPE_I8,
         {"kind": "group", "scale": 0.125, "zero_point": 1, "channel_scales": [0.125]}, 0),
        ("y", [1, 2, 2, 1], b"", blobfmt.DTYPE_F32, {"kind": "tensor", "scale": 0.25, "zero_point": 0}, 0),
    ]
    if version >= blobfmt.VERSION_V7:
        specs.append(("yf16", [2], b"", blobfmt.DTYPE_F16, None, 0))
        specs.append(("wbf16", [2], struct.pack("<HH", 0x3F80, 0x4000), blobfmt.DTYPE_BF16, None, 0))
    if version >= blobfmt.VERSION_V4:
        nodes = [
            {"op": "input", "outputs": ["x"]},
            {"op": "conv2d", "inputs": ["x", "w"], "outputs": ["y"], "act": "relu",
             "p": (1, 1, 0, 1), "dil": (2, 3) if version >= blobfmt.VERSION_V6 else (1, 1)},
        ]
    else:
        nodes = [
            {"op": "input", "out": "x"},
            {"op": "conv2d", "in": "x", "w": "w", "out": "y", "act": "relu",
             "p": (1, 1, 0, 1)},
        ]
    return blobfmt.build(specs, nodes, version=version)


def build_probe(scratch: pathlib.Path) -> pathlib.Path:
    cc = shutil.which("cc") or shutil.which("gcc")
    cxx = shutil.which("c++") or shutil.which("g++")
    if not cc or not cxx:
        raise RuntimeError("format-schema: a C and C++ compiler are required for the field digest probe")
    probe_src = scratch / "format_probe.cpp"
    probe_src.write_text(PROBE_SOURCE, encoding="utf-8")
    objects = []
    for source, compiler, std in (
            ("src/format/container.c", cc, "-std=c11"),
            ("src/format/blob_graph.cpp", cxx, "-std=c++17"),
            ("src/format/blob_graph_queries.cpp", cxx, "-std=c++17"),
            ("src/format/shape_binding.cpp", cxx, "-std=c++17"),
            (str(probe_src), cxx, "-std=c++17")):
        obj = scratch / (pathlib.Path(source).stem + ".o")
        subprocess.run([compiler, std, "-I" + str(ROOT / "include"), "-I" + str(ROOT),
                        "-c", source, "-o", str(obj)],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        objects.append(str(obj))
    exe = scratch / "format_probe"
    subprocess.run([cxx, "-o", str(exe)] + objects, cwd=ROOT, check=True, capture_output=True, text=True)
    return exe


def build_test_hpp_probe(scratch: pathlib.Path, unit_dir: pathlib.Path = None) -> pathlib.Path:
    cxx = shutil.which("c++") or shutil.which("g++")
    if not cxx:
        raise RuntimeError("format-schema: a C++ compiler is required for the test-hpp digest probe")
    source = scratch / "test_hpp_probe.cpp"
    source.write_text(TEST_HPP_PROBE_SOURCE, encoding="utf-8")
    exe = scratch / "test_hpp_probe"
    include_unit = unit_dir or (ROOT / "test_package" / "test" / "unit")
    subprocess.run([cxx, "-std=c++17", "-O2", "-I" + str(ROOT / "include"),
                    "-I" + str(include_unit), str(source), "-o", str(exe)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    return exe


def probe_digest(exe: pathlib.Path, blob: bytes, scratch: pathlib.Path) -> str:
    path = scratch / "probe.blob"
    path.write_bytes(blob)
    done = subprocess.run([str(exe), str(path)], cwd=ROOT, check=False, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"format-schema: probe refused the blob (exit {done.returncode}): {done.stdout}")
    return done.stdout.strip()


def build_kat_probe(scratch: pathlib.Path, reader_source: pathlib.Path = None) -> pathlib.Path:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("format-schema: a C compiler is required for the KAT digest probe")
    reader = scratch / "kat_blob_graph.o"
    subprocess.run(
        [cc, "-std=c11", "-O0", "-DKAT_BLOB_WITH_DEQUANTIZE", "-DKAT_BLOB_FIELD_DIGEST",
         "-ffunction-sections", "-fdata-sections",
         "-I" + str(ROOT / "include"), "-I" + str(ROOT / ".github" / "project" / "qa" / "kat"),
         "-c", str(reader_source or KAT_READER), "-o", str(reader)],
        cwd=ROOT, check=True, capture_output=True, text=True)
    source = scratch / "kat_probe.c"
    source.write_text(KAT_PROBE_SOURCE, encoding="utf-8")
    obj = scratch / "kat_probe.o"
    subprocess.run([cc, "-std=c11", "-O0", "-c", str(source), "-o", str(obj)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    exe = scratch / "kat_probe"
    subprocess.run([cc, "-Wl,--gc-sections", "-Wl,--unresolved-symbols=ignore-all",
                    "-o", str(exe), str(obj), str(reader)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    return exe


def probe_kat(exe: pathlib.Path, blob: bytes, scratch: pathlib.Path):
    path = scratch / "probe.blob"
    path.write_bytes(blob)
    done = subprocess.run([str(exe), str(path)], cwd=ROOT, check=False, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"format-schema: KAT probe failed (exit {done.returncode}): {done.stdout}")
    text = done.stdout.strip()
    if text.startswith("ERR:"):
        return int(text[4:]), None
    return 0, text


def check() -> list:
    fmt = load_yaml(FORMAT_MANIFEST)
    dtype_by_wire, _dtype_names, quant_by_wire = load_enums()
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        exe = build_probe(pathlib.Path(tmp))
        hpp_exe = build_test_hpp_probe(pathlib.Path(tmp))
        kat_exe = build_kat_probe(pathlib.Path(tmp))
        for version in blobfmt.SUPPORTED_VERSIONS:
            blob = make_blob(version)
            schema = digest_decoded(schema_decode(blob, fmt), dtype_by_wire, quant_by_wire)
            py = digest_decoded(blobfmt_decode(blob), dtype_by_wire, quant_by_wire)
            cpp = probe_digest(exe, blob, pathlib.Path(tmp))
            hpp = probe_digest(hpp_exe, blob, pathlib.Path(tmp))
            rebuilt = blobfmt.rebuild(blob)
            if not (schema == py == cpp == hpp):
                problems.append(
                    f"V{version} field digest differs: schema={schema} python={py} cpp={cpp} hpp={hpp}")
            kat_status, kat = probe_kat(kat_exe, blob, pathlib.Path(tmp))
            if kat_status != 0 or kat != schema:
                problems.append(
                    f"V{version} KAT field digest differs: schema={schema} kat_status={kat_status} kat={kat}")
            if rebuilt != blob:
                problems.append(f"V{version} Python rebuild is not byte-identical")
    return problems


def selftest() -> int:
    fmt = load_yaml(FORMAT_MANIFEST)
    dtype_by_wire, _dtype_names, quant_by_wire = load_enums()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            exe = build_probe(pathlib.Path(tmp))
            hpp_exe = build_test_hpp_probe(pathlib.Path(tmp))
            blob = make_blob(blobfmt.VERSION_V6)
            good = digest_decoded(schema_decode(blob, fmt), dtype_by_wire, quant_by_wire)
            py = digest_decoded(blobfmt_decode(blob), dtype_by_wire, quant_by_wire)
            cpp = probe_digest(exe, blob, pathlib.Path(tmp))
            hpp = probe_digest(hpp_exe, blob, pathlib.Path(tmp))
            if not (good == py == cpp == hpp):
                raise RuntimeError(
                    f"clean fixture mismatch: schema={good} python={py} cpp={cpp} hpp={hpp}")
            print("[format-schema:selftest] ok clean fixture matches in schema, Python, product C++ and test hpp")

            mutated = __import__("copy").deepcopy(fmt)
            for layout in mutated["graph"]["slot_layouts"].values():
                for field in layout["fields"]:
                    if field["name"] == "flags":
                        field["offset"] -= 1
            bad = digest_decoded(schema_decode(blob, mutated), dtype_by_wire, quant_by_wire)
            if bad == good:
                raise RuntimeError("a shifted flags field was not detected")
            print("[format-schema:selftest] ok a shifted field offset changes the digest")

            slots = blobfmt.walk_slots(blob)[3]
            constant = next(slot for slot in slots if slot["byte_len"] > 0)
            flipped = bytearray(blob)
            flipped[constant["payload"]] ^= 0xFF
            changed = probe_digest(exe, bytes(flipped), pathlib.Path(tmp))
            if changed == cpp:
                raise RuntimeError("a changed payload byte left the probe digest unchanged")
            print("[format-schema:selftest] ok a changed field changes the product digest")

            unit_copy = pathlib.Path(tmp) / "unit"
            unit_copy.mkdir()
            header = (ROOT / "test_package" / "test" / "unit" / "blob_graph.hpp").read_text(encoding="utf-8")
            mutated_header = header.replace(
                "node.dil_w = detail::read_u32(p + 4U + (4U * limit) + 20U);",
                "node.dil_w = 1U;", 1)
            if mutated_header == header:
                raise RuntimeError("test-hpp mutation fixture did not apply")
            (unit_copy / "blob_graph.hpp").write_text(mutated_header, encoding="utf-8")
            (unit_copy / "vocab_generated_test.hpp").write_text(
                (ROOT / "test_package" / "test" / "unit" / "vocab_generated_test.hpp").read_text(
                    encoding="utf-8"), encoding="utf-8")
            bad_hpp_exe = build_test_hpp_probe(pathlib.Path(tmp), unit_copy)
            bad_hpp = probe_digest(bad_hpp_exe, blob, pathlib.Path(tmp))
            if bad_hpp == hpp:
                raise RuntimeError("a dropped test-hpp field left the digest unchanged")
            print("[format-schema:selftest] ok a dropped test-hpp field changes the digest")

            kat_copy = pathlib.Path(tmp) / "kat_blob_graph.c"
            kat_text = KAT_READER.read_text(encoding="utf-8")
            mutated_kat = kat_text.replace("slots[i].rank = rd_u32(p + 20);", "slots[i].rank = 0U;", 1)
            if mutated_kat == kat_text:
                raise RuntimeError("KAT mutation fixture did not apply")
            kat_copy.write_text(mutated_kat, encoding="utf-8")
            (pathlib.Path(tmp) / "vocab_generated_kat.h").write_text(
                (ROOT / ".github" / "project" / "qa" / "kat" / "vocab_generated_kat.h").read_text(
                    encoding="utf-8"), encoding="utf-8")
            bad_kat_exe = build_kat_probe(pathlib.Path(tmp), kat_copy)
            blob5 = make_blob(blobfmt.VERSION_V5)
            schema5 = digest_decoded(schema_decode(blob5, fmt), dtype_by_wire, quant_by_wire)
            bad_kat_status, bad_kat = probe_kat(bad_kat_exe, blob5, pathlib.Path(tmp))
            if bad_kat_status == 0 and bad_kat == schema5:
                raise RuntimeError("a dropped KAT field left the digest unchanged")
            print("[format-schema:selftest] ok a dropped KAT field changes the digest")

            kat_exe = build_kat_probe(pathlib.Path(tmp))
            kat_status, kat = probe_kat(kat_exe, blob5, pathlib.Path(tmp))
            if kat_status != 0 or kat != schema5:
                raise RuntimeError(f"KAT probe mismatch: status={kat_status} kat={kat} schema={schema5}")
            print("[format-schema:selftest] ok KAT C reader matches the schema digest on v5")
            return 0
    except (RuntimeError, SystemExit, subprocess.CalledProcessError) as error:
        print(f"[format-schema:selftest] FAIL {error}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    problems = check()
    for problem in problems:
        print(f"[format-schema] FAIL {problem}")
    if problems:
        return 1
    print("[format-schema] OK (v2..v8 field digests agree across schema, Python, product C++, "
          "test hpp and the KAT field-digest probe)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
