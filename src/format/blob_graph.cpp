/*!
 * @ingroup group_format
 * @file
 * @brief [en] The graph decoder: `.infr` container in, node and slot records out.
 * @brief [zh] 图解码器：进 `.infr` 容器，出节点与槽记录。
 * @since 0.1.0
 *
 * @note [en] Byte layouts are the ones `.github/project/qa/prep/blobfmt.py` writes, and they are
 *            spelled once here rather than derived: a decoder that recomputes its own idea of a
 *            record is how two readers start disagreeing about what a version means.
 * @note [zh] 字节布局就是 `.github/project/qa/prep/blobfmt.py` 写的那套，且**只在这里写一遍**而
 *           不是现场推导：一个自己重新推一遍记录形状的解码器，正是两个读取器开始对"版本是什么意思"
 *           产生分歧的起点。
 */

#include <infinfer/format/blob_graph.h>

#include <string.h>

#include <infinfer/runtime/backend.h>
#include <infinfer/runtime/graph.h>

#include "shape_binding_internal.hpp"

namespace {

using infr_detail::apply_shape_override;
using infr_detail::blob_has_shape_table;
using infr_detail::open_shape_binding;
using infr_detail::ShapeBinding;

/* --------------------------------------------------------------------------------------------
 * Record shapes. Each of these is a constant from the writer, quoted with the version it came in.
 * 记录形状。每一条都是写入器的常量，并注明它属于哪个版本。
 * ------------------------------------------------------------------------------------------ */

/* Wire record shapes are generated from `src/spec/format.yml`; see the
 * generator note for `vocab_generated.inc` above.  Keeping these constants in
 * one manifest is what prevents the C++ decoder and the Python reader from
 * drifting on a version's record size.
 *
 * 线格式记录形状由 `src/spec/format.yml` 生成；见上方 `vocab_generated.inc`
 * 的生成器说明。把这些常量放在同一份 manifest 里，正是防止 C++ 解码器与
 * Python 读取器在某个版本的记录尺寸上分叉的方式。 */
#include "format_generated.inc"
constexpr uint32_t kNoSlot = 0xFFFFFFFFU;

/* Element width per stored dtype. Only widths are needed to check that a slot's header agrees with
 * its own payload length -- the translation to `infr_dtype` is a separate table because the two
 * enums number their values differently, and copying one onto the other is a silent way to call
 * int32 "u8".
 *
 * 每种存储 dtype 的元素宽度。宽度只用来检查槽头与自己的载荷长度是否自洽——翻译成 `infr_dtype`
 * 是另一张表，因为两个枚举的编号不同，直接照抄会把 int32 叫成 u8。 */
/* Vocabulary tables (op/activation codes and stored dtype widths) are generated
 * from `src/spec/vocab.yml` by `.github/project/vocab_gen.py`; do not edit them
 * here. The manifest is the single source for the writer and every reader.
 *
 * 词表（算子/激活码与 stored dtype 宽度）由 `src/spec/vocab.yml` 经
 * `.github/project/vocab_gen.py` 生成；不要在此手改。统一 manifest 是写出器与
 * 每个读取器的唯一来源。 */
#include "vocab_generated.inc"

const VersionShape* version_shape(uint32_t version) {
    for (uint32_t i = 0U; i < kVersionShapeCount; ++i) {
        if (kVersionShapes[i].version == version) {
            return &kVersionShapes[i];
        }
    }
    return nullptr;
}

/* The operator table, in the file's numbering. Names are the ones this library registers; turning
 * a decoded record into runnable `infr_graph_node`s is what `infr_blob_graph_plan` and
 * `infr_blob_graph_build` do, because parameters, aliases and fused activations need translating.
 *
 * 算子表，按文件里的编号。名字就是本库注册的那些；把解出的记录变成可运行的 `infr_graph_node`
 * 是 `infr_blob_graph_plan` 与 `infr_blob_graph_build` 的事——参数、别名与融合激活都需要翻译。 */


/* Byte and alignment words the translation needs, named so a change to the arena's alignment is
 * one edit rather than a search through shifts.
 *
 * 翻译需要的字节与对齐常量，取名字，于是改参数区对齐只改一处、不用翻每一个移位。 */
constexpr uint32_t kSlotAlignment = 4U; /* alignof(float): what infr_graph_init asks for */
constexpr uint32_t kParamAlignment = 8U;
constexpr uint32_t kBytesPerFloat = 4U;
constexpr uint32_t kBytesPerI32 = 4U;
constexpr uint32_t kBytesPerI8 = 1U;
constexpr uint32_t kHalfShift = 16U;
constexpr uint32_t kLowHalfMask = 0xFFFFU;
constexpr uint32_t kByteShift = 8U;
constexpr uint32_t kLowByteMask = 0xFFU;
constexpr uint32_t kPermFieldBits = 3U;
constexpr uint32_t kPermFieldMask = 0x7U;

constexpr float kReluN1To1Low = -1.0F;
constexpr float kReluN1To1High = 1.0F;
constexpr float kHardSigmoidShift = 3.0F;
constexpr float kHardSigmoidSixth = 1.0F / 6.0F;

uint32_t read_u32(const uint8_t* at) {
    return static_cast<uint32_t>(at[0]) | (static_cast<uint32_t>(at[1]) << 8U) | (static_cast<uint32_t>(at[2]) << 16U) |
           (static_cast<uint32_t>(at[3]) << 24U);
}

const char* op_name(uint8_t code) {
    for (uint32_t i = 0U; i < kOpCount; ++i) {
        if (kOps[i].code == code) {
            return kOps[i].name;
        }
    }
    return nullptr;
}

const char* act_name(uint8_t code) { return code < kActCount ? kActRows[code].name : nullptr; }

const OpRow* op_descriptor_for_name(const char* name) {
    for (uint32_t i = 0U; i < kOpCount; ++i) {
        if (strcmp(kOps[i].name, name) == 0) {
            return &kOps[i];
        }
    }
    return nullptr;
}

const ActRow* find_act(const char* name) {
    for (uint32_t i = 0U; i < kActCount; ++i) {
        if (strcmp(kActRows[i].name, name) == 0) {
            return &kActRows[i];
        }
    }
    return nullptr;
}

uint32_t element_width(infr_dtype dtype) { return static_cast<uint32_t>(infr_dtype_size(dtype)); }

uint32_t align_up(uint32_t value, uint32_t alignment) { return (value + (alignment - 1U)) & ~(alignment - 1U); }

/* The Python loader's element-count rule, kept in one place: a slot whose dims multiply to zero
 * borrows its element count from the payload, because `infr_graph_init` refuses a zero-element
 * slot and the dims alone cannot tell "unwritten" from "empty".
 *
 * Python 加载器的元素数规则，只放在一处：维度相乘为零的槽从载荷借元素数，因为 `infr_graph_init`
 * 拒绝零元素槽，而光看维度分不清"没写"与"空"。 */
uint32_t slot_elem_count(const infr_blob_slot& slot) {
    uint32_t count = 1U;
    for (uint32_t axis = 0U; axis < slot.rank; ++axis) {
        count *= slot.dims[axis];
    }
    if (count == 0U) {
        count = slot.byte_len == 0U ? 1U : slot.byte_len;
    }
    return count;
}

uint64_t slot_alloc_bytes(const infr_blob_slot& slot) {
    const uint64_t raw = static_cast<uint64_t>(slot_elem_count(slot)) * element_width(slot.dtype);
    return (raw + (kSlotAlignment - 1U)) & ~static_cast<uint64_t>(kSlotAlignment - 1U);
}

float float_from_bits(uint32_t bits) {
    float value = 0.0F;
    /* Fixed-size bit copy (type punning), not a buffer move.
     * 固定长度的位拷贝（类型双关），不是缓冲区搬运。 */
    memcpy(&value, &bits, sizeof(value)); /* DevSkim: ignore DS121708 */
    return value;
}

void fill_graph_slot(const infr_blob_slot& source, const float* channel_scales, infr_graph_slot* row) {
    memset(row, 0, sizeof(*row));
    uint32_t elements = 1U;
    for (uint32_t axis = 0U; axis < source.rank; ++axis) {
        elements *= source.dims[axis];
        row->shape.dims[axis] = source.dims[axis];
    }
    if (elements == 0U) {
        elements = source.byte_len == 0U ? 1U : source.byte_len;
    }
    row->shape.rank = static_cast<uint8_t>(source.rank);
    row->shape.elem_count = elements;
    row->elem_count = elements;
    row->rows = source.rank >= 1U ? source.dims[0] : 1U;
    uint32_t cols = 1U;
    for (uint32_t axis = 1U; axis < source.rank; ++axis) {
        cols *= source.dims[axis];
    }
    row->cols = source.rank >= 2U ? cols : elements;
    row->is_parameter = source.byte_len == 0U ? 0U : 1U;
    row->persistent = source.persistent;
    row->dtype = source.dtype;
    row->quant.kind = source.quant_kind;
    row->quant.scale = source.scale;
    row->quant.zero_point = source.zero_point;
    row->quant.weight_layout = source.weight_layout != 0U ? static_cast<int32_t>(INFR_WEIGHT_K_MAJOR_TILE4)
                                                          : static_cast<int32_t>(INFR_WEIGHT_ROW_MAJOR);
    if (source.quant_kind == INFR_QUANT_PER_CHANNEL) {
        row->quant.channel_scales = channel_scales;
        row->quant.channel_count = source.channel_count;
    }
}

void fill_scalar_slot(infr_graph_slot* row) {
    memset(row, 0, sizeof(*row));
    row->shape.rank = 1U;
    row->shape.dims[0] = 1U;
    row->shape.elem_count = 1U;
    row->elem_count = 1U;
    row->rows = 1U;
    row->cols = 1U;
    row->is_parameter = 1U;
    row->dtype = INFR_DTYPE_F32;
    row->quant.kind = INFR_QUANT_NONE;
}

infr_status read_blob_slot(const infr_blob_graph* blob, const ShapeBinding* binding, uint32_t index,
                           infr_blob_slot* out) {
    if (index >= blob->slot_count) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_status status = infr_blob_graph_slot(blob, index, out);
    if (status != INFR_OK) {
        return status;
    }
    return apply_shape_override(binding, index, out);
}

bool per_channel_table_present(const infr_blob_slot& slot) {
    return (slot.quant_kind != INFR_QUANT_PER_CHANNEL) ||
           ((slot.channel_count != 0U) && (slot.channel_scales != nullptr));
}

/* The three walks share one translator. The sink decides what an emitted record becomes:
 * `PlanSink` counts rows and bytes, `BuildSink` writes the caller's arrays, and `ConstantsSink`
 * fills the payloads of the constants a lowering invented. One walker means the sizes, the tables
 * and the payload slots cannot disagree about the layout.
 *
 * 三趟遍历共用一份翻译器。接收者决定一条发出的记录变成什么：`PlanSink` 累计行数与字节，
 * `BuildSink` 写调用方的数组，`ConstantsSink` 填降级自造常量的载荷。只有一份遍历，尺寸、
 * 表与载荷槽就不可能对布局各说各话。 */
struct PlanSink {
    uint64_t param_bytes{};
    uint64_t state_bytes{};
    uint64_t workspace_bytes{};
    uint64_t node_count{};
    uint64_t edge_count{};

    static infr_status add(uint64_t* total, uint64_t amount) {
        if (amount > (static_cast<uint64_t>(UINT32_MAX) - *total)) {
            return INFR_ERR_UNSUPPORTED;
        }
        *total += amount;
        return INFR_OK;
    }

    void align_param() {
        param_bytes = (param_bytes + (kParamAlignment - 1U)) & ~static_cast<uint64_t>(kParamAlignment - 1U);
    }

    infr_status base_slot(uint32_t index, const infr_blob_slot& slot) {
        (void)index;
        const bool persistent = (slot.byte_len != 0U) || (slot.persistent != 0U);
        uint64_t* leg = persistent ? &state_bytes : &workspace_bytes;
        const infr_status status = add(leg, slot_alloc_bytes(slot));
        if (status != INFR_OK) {
            return status;
        }
        if (slot.quant_kind == INFR_QUANT_PER_CHANNEL) {
            align_param();
            return add(&param_bytes, static_cast<uint64_t>(slot.channel_count) * kBytesPerFloat);
        }
        return INFR_OK;
    }

    infr_status spare_slot(uint32_t id, uint32_t like_id, const infr_blob_slot& like) {
        (void)id;
        (void)like_id;
        return add(&workspace_bytes, slot_alloc_bytes(like));
    }

    infr_status full_constant(uint32_t id, uint32_t like_id, const infr_blob_slot& like, float value) {
        (void)id;
        (void)like_id;
        (void)value;
        return add(&state_bytes, slot_alloc_bytes(like));
    }

    infr_status scalar_constant(uint32_t id, float value) {
        (void)id;
        (void)value;
        return add(&state_bytes, kBytesPerFloat);
    }

    infr_status emit_node(const char* op, const uint32_t* inputs, uint32_t input_count, const uint32_t* outputs,
                          uint32_t output_count, const void* params, uint32_t param_size) {
        (void)op;
        (void)inputs;
        (void)outputs;
        (void)params;
        if (add(&node_count, 1U) != INFR_OK) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_status status = add(&edge_count, static_cast<uint64_t>(input_count) + output_count);
        if (status != INFR_OK) {
            return status;
        }
        if (param_size != 0U) {
            align_param();
            return add(&param_bytes, param_size);
        }
        return INFR_OK;
    }
};

constexpr uint32_t kLivenessMaxSlots = 96U;
constexpr uint32_t kLivenessMaxNodes = 254U;
constexpr uint32_t kLivenessMaxSlotBytes = 0xFFFFU * kSlotAlignment;
constexpr uint32_t kLivenessBitsetBytes = (kLivenessMaxSlots + 7U) / 8U;
constexpr uint8_t kLivenessNoIndex = 0xFFU;
constexpr uint8_t kLivenessEndOfGraph = 0xFFU;

struct PlanSlotLifetime {
    uint16_t bytes_units{};
    uint8_t first{};
    uint8_t last{};
};

static_assert(sizeof(PlanSlotLifetime) == 4U, "liveness slot record must stay four bytes");
static_assert(kLivenessBitsetBytes == 12U, "liveness bitset must stay twelve bytes");

struct LivenessSink : PlanSink {
    PlanSlotLifetime slots[kLivenessMaxSlots]{};
    uint8_t used[kLivenessBitsetBytes]{};
    uint8_t workspace[kLivenessBitsetBytes]{};
    bool overflow{};

    static bool bit_get(const uint8_t* bits, uint32_t id) {
        return (bits[id >> 3U] & static_cast<uint8_t>(1U << (id & 7U))) != 0U;
    }

    static void bit_set(uint8_t* bits, uint32_t id) {
        bits[id >> 3U] = static_cast<uint8_t>(bits[id >> 3U] | static_cast<uint8_t>(1U << (id & 7U)));
    }

    static void bit_clear(uint8_t* bits, uint32_t id) {
        bits[id >> 3U] = static_cast<uint8_t>(bits[id >> 3U] & static_cast<uint8_t>(~(1U << (id & 7U))));
    }

    infr_status trace(uint32_t id, uint64_t bytes, bool workspace, bool starts_at_zero) {
        if ((id >= kLivenessMaxSlots) ||
            (workspace && ((bytes > kLivenessMaxSlotBytes) || ((bytes % kSlotAlignment) != 0U)))) {
            overflow = true;
            return INFR_OK;
        }
        slots[id].bytes_units = workspace ? static_cast<uint16_t>(bytes / kSlotAlignment) : 0U;
        slots[id].first = starts_at_zero ? 0U : kLivenessNoIndex;
        slots[id].last = 0U;
        bit_set(used, id);
        if (workspace) {
            bit_set(this->workspace, id);
        } else {
            bit_clear(this->workspace, id);
        }
        return INFR_OK;
    }

    infr_status base_slot(uint32_t index, const infr_blob_slot& slot) {
        const infr_status status = PlanSink::base_slot(index, slot);
        if (status != INFR_OK) {
            return status;
        }
        const bool persistent = (slot.byte_len != 0U) || (slot.persistent != 0U);
        return trace(index, slot_alloc_bytes(slot), !persistent, persistent);
    }

    infr_status spare_slot(uint32_t id, uint32_t like_id, const infr_blob_slot& like) {
        const infr_status status = PlanSink::spare_slot(id, like_id, like);
        if (status != INFR_OK) {
            return status;
        }
        return trace(id, slot_alloc_bytes(like), true, false);
    }

    infr_status full_constant(uint32_t id, uint32_t like_id, const infr_blob_slot& like, float value) {
        const infr_status status = PlanSink::full_constant(id, like_id, like, value);
        if (status != INFR_OK) {
            return status;
        }
        return trace(id, slot_alloc_bytes(like), false, true);
    }

    infr_status scalar_constant(uint32_t id, float value) {
        const infr_status status = PlanSink::scalar_constant(id, value);
        if (status != INFR_OK) {
            return status;
        }
        return trace(id, kBytesPerFloat, false, true);
    }

    infr_status emit_node(const char* op, const uint32_t* inputs, uint32_t input_count, const uint32_t* outputs,
                          uint32_t output_count, const void* params, uint32_t param_size) {
        const bool too_many_nodes = node_count >= kLivenessMaxNodes;
        const uint8_t node_index = too_many_nodes ? 0U : static_cast<uint8_t>(node_count);
        const infr_status status =
            PlanSink::emit_node(op, inputs, input_count, outputs, output_count, params, param_size);
        if (status != INFR_OK) {
            return status;
        }
        if (too_many_nodes || overflow) {
            overflow = true;
            return INFR_OK;
        }
        const bool input_decl = (op != nullptr) && (strcmp(op, "input") == 0);
        const bool output_decl = (op != nullptr) && (strcmp(op, "output") == 0);
        for (uint32_t i = 0U; i < input_count; ++i) {
            const uint32_t id = inputs[i];
            if (id >= kLivenessMaxSlots) {
                overflow = true;
                return INFR_OK;
            }
            if (!bit_get(used, id)) {
                continue;
            }
            if ((slots[id].last != kLivenessEndOfGraph) && (node_index > slots[id].last)) {
                slots[id].last = node_index;
            }
            if (output_decl) {
                slots[id].last = kLivenessEndOfGraph;
            }
        }
        for (uint32_t i = 0U; i < output_count; ++i) {
            const uint32_t id = outputs[i];
            if (id >= kLivenessMaxSlots) {
                overflow = true;
                return INFR_OK;
            }
            if (!bit_get(used, id)) {
                overflow = true;
                return INFR_OK;
            }
            const uint8_t first = input_decl ? 0U : node_index;
            if (first < slots[id].first) {
                slots[id].first = first;
            }
            if ((slots[id].last != kLivenessEndOfGraph) && (node_index > slots[id].last)) {
                slots[id].last = node_index;
            }
        }
        return INFR_OK;
    }

    infr_status finish(uint32_t total_nodes, uint32_t* reused_out, uint32_t* peak_out) {
        if (overflow || (total_nodes > kLivenessMaxNodes)) {
            *reused_out = 0U;
            *peak_out = static_cast<uint32_t>(workspace_bytes);
            return INFR_OK;
        }
        const uint8_t total = static_cast<uint8_t>(total_nodes);
        uint64_t floor = 0U;
        for (uint32_t id = 0U; id < kLivenessMaxSlots; ++id) {
            if (!bit_get(workspace, id)) {
                continue;
            }
            if (slots[id].first == kLivenessNoIndex) {
                slots[id].first = 0U;
            }
            if (slots[id].last == kLivenessEndOfGraph) {
                slots[id].last = total;
            }
            if (slots[id].last < slots[id].first) {
                slots[id].last = slots[id].first;
            }
            floor += static_cast<uint64_t>(slots[id].bytes_units) * kSlotAlignment;
        }
        if (floor != workspace_bytes) {
            *reused_out = 0U;
            *peak_out = static_cast<uint32_t>(workspace_bytes);
            return INFR_OK;
        }
        /* `used` becomes the set of active lane records; `workspace` is consumed one id at a
         * time to walk the interval order without another slot-sized array on the stack.
         *
         * `used` 改为活动 lane 记录集合；`workspace` 逐个消费槽 id，按区间顺序遍历，
         * 栈上不再多摆一个与槽数同大的数组。 */
        memset(used, 0, sizeof(used));
        uint32_t lane_count = 0U;
        uint32_t reused = 0U;
        for (;;) {
            uint32_t id = kLivenessMaxSlots;
            for (uint32_t candidate = 0U; candidate < kLivenessMaxSlots; ++candidate) {
                if (!bit_get(workspace, candidate)) {
                    continue;
                }
                if (id == kLivenessMaxSlots) {
                    id = candidate;
                    continue;
                }
                if ((slots[candidate].first < slots[id].first) ||
                    ((slots[candidate].first == slots[id].first) &&
                     ((slots[candidate].last < slots[id].last) ||
                      ((slots[candidate].last == slots[id].last) && (candidate < id))))) {
                    id = candidate;
                }
            }
            if (id == kLivenessMaxSlots) {
                break;
            }
            bit_clear(workspace, id);
            const uint32_t slot_units = slots[id].bytes_units;
            const uint32_t slot_bytes = slot_units * kSlotAlignment;
            const uint8_t slot_first = slots[id].first;
            const uint8_t slot_last = slots[id].last;
            uint32_t best_ge = UINT32_MAX;
            uint32_t best_ge_bytes = UINT32_MAX;
            uint32_t best_lt = UINT32_MAX;
            uint32_t best_lt_bytes = 0U;
            for (uint32_t lid = 0U; lid < kLivenessMaxSlots; ++lid) {
                if (!bit_get(used, lid)) {
                    continue;
                }
                const PlanSlotLifetime& lane = slots[lid];
                if (lane.last >= slot_first) {
                    continue;
                }
                const uint32_t lane_bytes = static_cast<uint32_t>(lane.bytes_units) * kSlotAlignment;
                if (lane_bytes >= slot_bytes) {
                    if ((best_ge == UINT32_MAX) || (lane_bytes < best_ge_bytes)) {
                        best_ge = lid;
                        best_ge_bytes = lane_bytes;
                    }
                } else if ((best_lt == UINT32_MAX) || (lane_bytes > best_lt_bytes)) {
                    best_lt = lid;
                    best_lt_bytes = lane_bytes;
                }
            }
            const uint32_t chosen = best_ge != UINT32_MAX ? best_ge : best_lt;
            if (chosen != UINT32_MAX) {
                PlanSlotLifetime& lane = slots[chosen];
                if (slot_units > lane.bytes_units) {
                    lane.bytes_units = static_cast<uint16_t>(slot_units);
                }
                lane.last = slot_last;
                reused += 1U;
            } else {
                if (lane_count >= kLivenessMaxSlots) {
                    *reused_out = 0U;
                    *peak_out = static_cast<uint32_t>(workspace_bytes);
                    return INFR_OK;
                }
                PlanSlotLifetime& lane = slots[id];
                lane.bytes_units = static_cast<uint16_t>(slot_units);
                lane.last = slot_last;
                bit_set(used, id);
                lane_count += 1U;
            }
        }
        uint64_t peak = 0U;
        for (uint32_t lid = 0U; lid < kLivenessMaxSlots; ++lid) {
            if (bit_get(used, lid)) {
                peak += static_cast<uint64_t>(slots[lid].bytes_units) * kSlotAlignment;
            }
        }
        if (peak > static_cast<uint64_t>(UINT32_MAX)) {
            *reused_out = 0U;
            *peak_out = static_cast<uint32_t>(workspace_bytes);
            return INFR_OK;
        }
        *reused_out = reused;
        *peak_out = static_cast<uint32_t>(peak);
        return INFR_OK;
    }
};

struct BuildSink {
    infr_graph_slot* slots{};
    infr_graph_node* nodes{};
    uint32_t* edges{};
    uint8_t* arena{};
    uint32_t node_cursor{};
    uint32_t edge_cursor{};
    uint32_t param_cursor{};

    infr_status base_slot(uint32_t index, const infr_blob_slot& slot) {
        const float* table = nullptr;
        if (slot.quant_kind == INFR_QUANT_PER_CHANNEL) {
            param_cursor = align_up(param_cursor, kParamAlignment);
            const uint32_t bytes = slot.channel_count * kBytesPerFloat;
            /* Validated per-channel table: bytes is channel_count * 4 from the slot header.
             * 已校验的每通道表：bytes 是 slot 头里的 channel_count * 4。 */
            memcpy(arena + param_cursor, slot.channel_scales, bytes); /* DevSkim: ignore DS121708 */
            table = reinterpret_cast<const float*>(arena + param_cursor);
            param_cursor += bytes;
        }
        fill_graph_slot(slot, table, &slots[index]);
        return INFR_OK;
    }

    infr_status spare_slot(uint32_t id, uint32_t like_id, const infr_blob_slot& like) {
        (void)like;
        slots[id] = slots[like_id];
        slots[id].is_parameter = 0U;
        slots[id].persistent = 0U;
        return INFR_OK;
    }

    infr_status full_constant(uint32_t id, uint32_t like_id, const infr_blob_slot& like, float value) {
        (void)like;
        (void)value;
        slots[id] = slots[like_id];
        slots[id].is_parameter = 1U;
        return INFR_OK;
    }

    infr_status scalar_constant(uint32_t id, float value) {
        (void)value;
        fill_scalar_slot(&slots[id]);
        return INFR_OK;
    }

    infr_status emit_node(const char* op, const uint32_t* inputs, uint32_t input_count, const uint32_t* outputs,
                          uint32_t output_count, const void* param, uint32_t param_size) {
        uint32_t* inputs_at = edges == nullptr ? nullptr : edges + edge_cursor;
        for (uint32_t i = 0U; i < input_count; ++i) {
            inputs_at[i] = inputs[i];
        }
        edge_cursor += input_count;
        uint32_t* outputs_at = edges == nullptr ? nullptr : edges + edge_cursor;
        for (uint32_t i = 0U; i < output_count; ++i) {
            outputs_at[i] = outputs[i];
        }
        edge_cursor += output_count;
        infr_graph_node& row = nodes[node_cursor];
        node_cursor += 1U;
        row.op = op;
        row.inputs = inputs_at;
        row.input_count = input_count;
        row.outputs = outputs_at;
        row.output_count = output_count;
        row.params = nullptr;
        if (param_size != 0U) {
            param_cursor = align_up(param_cursor, kParamAlignment);
            /* Parameter block length is bounded by the validated node; the destination arena matches.
             * 参数块长度受已校验节点约束，目标 arena 尺寸与之匹配。 */
            memcpy(arena + param_cursor, param, param_size); /* DevSkim: ignore DS121708 */
            row.params = arena + param_cursor;
            param_cursor += param_size;
        }
        return INFR_OK;
    }
};

struct ConstantsSink {
    infr_graph* graph{};
    int32_t filled{};

    infr_status base_slot(uint32_t index, const infr_blob_slot& slot) {
        (void)index;
        (void)slot;
        return INFR_OK;
    }

    infr_status spare_slot(uint32_t id, uint32_t like_id, const infr_blob_slot& like) {
        (void)id;
        (void)like_id;
        (void)like;
        return INFR_OK;
    }

    infr_status full_constant(uint32_t id, uint32_t like_id, const infr_blob_slot& like, float value) {
        (void)like_id;
        auto* data = static_cast<float*>(infr_graph_slot_data(graph, id));
        if (data == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const uint32_t count = slot_elem_count(like);
        for (uint32_t i = 0U; i < count; ++i) {
            data[i] = value;
        }
        filled += 1;
        return INFR_OK;
    }

    infr_status scalar_constant(uint32_t id, float value) {
        auto* data = static_cast<float*>(infr_graph_slot_data(graph, id));
        if (data == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        data[0] = value;
        filled += 1;
        return INFR_OK;
    }

    infr_status emit_node(const char* op, const uint32_t* inputs, uint32_t input_count, const uint32_t* outputs,
                          uint32_t output_count, const void* params, uint32_t param_size) {
        (void)op;
        (void)inputs;
        (void)input_count;
        (void)outputs;
        (void)output_count;
        (void)params;
        (void)param_size;
        return INFR_OK;
    }
};

template <typename Sink>
infr_status emit_chain_node(Sink& sink, const char* op, const uint32_t* inputs, uint32_t input_count, uint32_t output) {
    return sink.emit_node(op, inputs, input_count, &output, 1U, nullptr, 0U);
}

/* Lower one fused activation into nodes the executor has. Every step is a kernel or composed row on
 * the matrix: `silu` is `sigmoid` then `mul`, `relu_n1_to_1` is `maximum`/`minimum` against
 * full-size constants, and `hard_sigmoid` is `shift(+3)` -> `relu6` -> `scale(1/6)` -- the same
 * composition `hard_swish` runs internally. The chains write `target`; the producer of a fused
 * attribute wrote a scratch slot the image never names.
 *
 * 把一个融合激活降级成执行器已有的节点。每一步都是矩阵上的内核或组合行：`silu` 是 `sigmoid` 接
 * `mul`，`relu_n1_to_1` 是对全尺寸常量做 `maximum`/`minimum`，`hard_sigmoid` 是
 * `shift(+3)` -> `relu6` -> `scale(1/6)`——与 `hard_swish` 内部那套组合相同。链写 `target`；
 * 带融合属性的产出者写的是映像没有点名的临时槽。 */
template <typename Sink>
infr_status lower_activation(ActKind kind, uint32_t source, uint32_t target, uint32_t like_id,
                             const infr_blob_slot& like, uint32_t* next_slot, Sink& sink) {
    switch (kind) {
    case ActKind::kNone:
        return emit_chain_node(sink, "copy", &source, 1U, target);
    case ActKind::kRelu:
        return emit_chain_node(sink, "relu", &source, 1U, target);
    case ActKind::kTanh:
        return emit_chain_node(sink, "tanh", &source, 1U, target);
    case ActKind::kSigmoid:
        return emit_chain_node(sink, "sigmoid", &source, 1U, target);
    case ActKind::kRelu6:
        return emit_chain_node(sink, "relu6", &source, 1U, target);
    case ActKind::kHardSwish:
        return emit_chain_node(sink, "hard_swish", &source, 1U, target);
    case ActKind::kSilu: {
        const uint32_t gate = (*next_slot)++;
        infr_status status = sink.spare_slot(gate, like_id, like);
        if (status != INFR_OK) {
            return status;
        }
        status = emit_chain_node(sink, "sigmoid", &source, 1U, gate);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t inputs[2] = {source, gate};
        return emit_chain_node(sink, "mul", inputs, 2U, target);
    }
    case ActKind::kReluN1To1: {
        const uint32_t low = (*next_slot)++;
        infr_status status = sink.full_constant(low, like_id, like, kReluN1To1Low);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t high = (*next_slot)++;
        status = sink.full_constant(high, like_id, like, kReluN1To1High);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t held = (*next_slot)++;
        status = sink.spare_slot(held, like_id, like);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t clamp_inputs[2] = {source, low};
        status = emit_chain_node(sink, "maximum", clamp_inputs, 2U, held);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t upper_inputs[2] = {held, high};
        return emit_chain_node(sink, "minimum", upper_inputs, 2U, target);
    }
    case ActKind::kHardSigmoid: {
        const uint32_t shift_value = (*next_slot)++;
        infr_status status = sink.scalar_constant(shift_value, kHardSigmoidShift);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t sixth = (*next_slot)++;
        status = sink.scalar_constant(sixth, kHardSigmoidSixth);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t shifted = (*next_slot)++;
        status = sink.spare_slot(shifted, like_id, like);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t clamped = (*next_slot)++;
        status = sink.spare_slot(clamped, like_id, like);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t shift_inputs[2] = {source, shift_value};
        status = emit_chain_node(sink, "shift", shift_inputs, 2U, shifted);
        if (status != INFR_OK) {
            return status;
        }
        status = emit_chain_node(sink, "relu6", &shifted, 1U, clamped);
        if (status != INFR_OK) {
            return status;
        }
        const uint32_t scale_inputs[2] = {clamped, sixth};
        return emit_chain_node(sink, "scale", scale_inputs, 2U, target);
    }
    case ActKind::kSignBit:
        return INFR_ERR_UNSUPPORTED;
    }
    return INFR_ERR_UNSUPPORTED;
}

bool is_binary_op(const char* op) {
    return strcmp(op, "mul") == 0 || strcmp(op, "add") == 0 || strcmp(op, "sub") == 0 || strcmp(op, "maximum") == 0 ||
           strcmp(op, "minimum") == 0 || strcmp(op, "div") == 0;
}

bool is_plain_op(const char* op) {
    return strcmp(op, "mean_hw") == 0 || strcmp(op, "fc") == 0 || strcmp(op, "quantize") == 0 ||
           strcmp(op, "dequantize") == 0 || strcmp(op, "leaky_relu") == 0 || strcmp(op, "lut") == 0 ||
           strcmp(op, "dequantize_i4") == 0;
}

template <typename Sink>
infr_status translate_node(const infr_blob_graph* blob, const ShapeBinding* binding, const infr_blob_node& node,
                           uint32_t* next_slot, Sink& sink) {
    if ((node.op == nullptr) || (node.act == nullptr)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const char* op = node.op;
    const bool input_decl = strcmp(op, "input") == 0;
    const bool output_decl = strcmp(op, "output") == 0;
    if (input_decl || output_decl) {
        if (strcmp(node.act, "none") != 0) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        return sink.emit_node(op, node.inputs, node.input_count, node.outputs, node.output_count, nullptr, 0U);
    }
    /* The generated descriptor decides whether the product reader lowers this
     * op, aliases it to another handler, or declines it. An op absent from the
     * L0 manifest cannot silently reach a hand-written branch.
     *
     * 生成的描述符决定产品读器是降级、别名到另一处理器，还是拒绝；不在 L0
     * manifest 里的算子不可能静默走到手写分支。 */
    const OpRow* descriptor = op_descriptor_for_name(op);
    if (descriptor == nullptr || strcmp(descriptor->lowering, "declined") == 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    const ActRow* act_row = find_act(node.act);
    if (act_row == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (strcmp(op, "activation") == 0) {
        if (node.input_count != 1U || node.output_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (act_row->kind == ActKind::kSignBit) {
            return INFR_ERR_UNSUPPORTED;
        }
        infr_blob_slot like{};
        const infr_status status = read_blob_slot(blob, binding, node.outputs[0], &like);
        if (status != INFR_OK) {
            return status;
        }
        if (act_row->needs_f32 && like.dtype != INFR_DTYPE_F32) {
            return INFR_ERR_UNSUPPORTED;
        }
        return lower_activation(act_row->kind, node.inputs[0], node.outputs[0], node.outputs[0], like, next_slot, sink);
    }
    const bool fused = act_row->kind != ActKind::kNone;
    uint32_t scratch = 0U;
    const uint32_t* producer_outputs = node.outputs;
    uint32_t producer_output_count = node.output_count;
    infr_blob_slot like{};
    if (fused) {
        if (act_row->kind == ActKind::kSignBit) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (node.output_count != 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_status status = read_blob_slot(blob, binding, node.outputs[0], &like);
        if (status != INFR_OK) {
            return status;
        }
        if (act_row->needs_f32 && like.dtype != INFR_DTYPE_F32) {
            return INFR_ERR_UNSUPPORTED;
        }
        scratch = (*next_slot)++;
        status = sink.spare_slot(scratch, node.outputs[0], like);
        if (status != INFR_OK) {
            return status;
        }
        producer_outputs = &scratch;
        producer_output_count = 1U;
    }
    const char* emitted_op = descriptor->handler;
    const auto emit_producer = [&](const void* params, uint32_t param_size) {
        return sink.emit_node(emitted_op, node.inputs, node.input_count, producer_outputs, producer_output_count,
                              params, param_size);
    };
    if (strcmp(op, "conv2d") == 0) {
        if (node.input_count < 2U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_blob_slot source{};
        infr_blob_slot filter{};
        infr_status status = read_blob_slot(blob, binding, node.inputs[0], &source);
        if (status != INFR_OK) {
            return status;
        }
        status = read_blob_slot(blob, binding, node.inputs[1], &filter);
        if (status != INFR_OK) {
            return status;
        }
        if ((source.rank != INFR_TENSOR_MAX_RANK) || (filter.rank != INFR_TENSOR_MAX_RANK)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_conv2d_params params{};
        params.kernel_h = filter.dims[1];
        params.kernel_w = filter.dims[2];
        params.out_channels = filter.dims[0];
        params.in_channels = source.dims[3];
        params.stride_h = node.params[1] == 0U ? 1U : node.params[1];
        params.stride_w = params.stride_h;
        params.pad_h = node.params[2];
        params.pad_w = params.pad_h;
        params.pad_bottom = params.pad_h;
        params.pad_right = params.pad_w;
        params.groups = node.params[3] == 0U ? 1U : node.params[3];
        params.dilation_h = node.dilation_h;
        params.dilation_w = node.dilation_w;
        status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "max_pool2d") == 0) {
        if (node.input_count < 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_blob_slot source{};
        infr_status status = read_blob_slot(blob, binding, node.inputs[0], &source);
        if (status != INFR_OK) {
            return status;
        }
        if (source.rank != INFR_TENSOR_MAX_RANK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_pool_params params{};
        params.kernel_h = node.params[0];
        params.kernel_w = node.params[0];
        params.stride_h = node.params[1] == 0U ? 1U : node.params[1];
        params.stride_w = params.stride_h;
        params.pad_h = node.params[2];
        params.pad_w = node.params[2];
        params.channels = source.dims[3];
        status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "softmax") == 0) {
        infr_softmax_params params{};
        params.axis = node.params[0];
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "concat") == 0) {
        infr_concat_params params{};
        params.axis = node.params[0];
        params.input_count = node.input_count;
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "transpose") == 0) {
        infr_transpose_params params{};
        params.rank = node.params[0];
        if (params.rank > INFR_TENSOR_MAX_RANK) {
            return INFR_ERR_UNSUPPORTED;
        }
        for (uint32_t axis = 0U; axis < params.rank; ++axis) {
            params.perm[axis] = (node.params[1] >> (axis * kPermFieldBits)) & kPermFieldMask;
        }
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "slice") == 0) {
        infr_slice_params params{};
        params.axis_count = 1U;
        params.axis[0] = node.params[0];
        params.start[0] = static_cast<int64_t>(node.params[1]);
        params.end[0] = static_cast<int64_t>(node.params[2]);
        params.step[0] = node.params[3] == 0U ? 1 : static_cast<int64_t>(node.params[3]);
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "pad") == 0) {
        if (node.input_count < 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_blob_slot source{};
        infr_status status = read_blob_slot(blob, binding, node.inputs[0], &source);
        if (status != INFR_OK) {
            return status;
        }
        infr_pad_params params{};
        params.rank = source.rank;
        for (uint32_t axis = 0U; axis < params.rank; ++axis) {
            params.before[axis] = node.params[axis] >> kHalfShift;
            params.after[axis] = node.params[axis] & kLowHalfMask;
        }
        params.value = 0.0F;
        status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "split") == 0) {
        infr_split_params params{};
        params.axis = node.params[0];
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "resize") == 0) {
        if (node.input_count < 1U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_blob_slot source{};
        infr_status status = read_blob_slot(blob, binding, node.inputs[0], &source);
        if (status != INFR_OK) {
            return status;
        }
        if ((source.rank > INFR_TENSOR_MAX_RANK) || (node.params[0] > 1U)) {
            return INFR_ERR_UNSUPPORTED;
        }
        infr_resize_params params{};
        params.rank = source.rank;
        for (uint32_t axis = 0U; axis < params.rank; ++axis) {
            params.out_dims[axis] = static_cast<int64_t>((node.params[1] >> (axis * kByteShift)) & kLowByteMask);
        }
        params.mode = node.params[0] == 1U ? INFR_RESIZE_BILINEAR : INFR_RESIZE_NEAREST;
        status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "transpose_conv") == 0) {
        if (node.input_count < 2U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_blob_slot source{};
        infr_blob_slot filter{};
        infr_status status = read_blob_slot(blob, binding, node.inputs[0], &source);
        if (status != INFR_OK) {
            return status;
        }
        status = read_blob_slot(blob, binding, node.inputs[1], &filter);
        if (status != INFR_OK) {
            return status;
        }
        if ((source.rank != INFR_TENSOR_MAX_RANK) || (filter.rank != INFR_TENSOR_MAX_RANK)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_conv_transpose_params params{};
        params.kernel_h = node.params[0] >> kHalfShift;
        params.kernel_w = node.params[0] & kLowHalfMask;
        params.stride_h = node.params[1] >> kHalfShift;
        params.stride_w = node.params[1] & kLowHalfMask;
        params.pad_top = node.params[2] >> kHalfShift;
        params.pad_bottom = node.params[2] & kLowHalfMask;
        params.pad_left = node.params[3] >> kHalfShift;
        params.pad_right = node.params[3] & kLowHalfMask;
        params.out_channels = filter.dims[0];
        params.in_channels = filter.dims[3];
        status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "matmul") == 0) {
        infr_matmul_params params{};
        params.transpose_b = node.params[3];
        params.m = node.params[0];
        params.k = node.params[1];
        params.n = node.params[2];
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "layer_norm") == 0) {
        infr_layer_norm_params params{};
        params.axis = node.params[0];
        params.epsilon = float_from_bits(node.params[1]);
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "rms_norm") == 0) {
        infr_rms_norm_params params{};
        params.epsilon = float_from_bits(node.params[0]);
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "rope") == 0) {
        infr_rope_params params{};
        params.positions = node.params[0];
        params.start = node.params[1];
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "attention") == 0) {
        infr_attention_params params{};
        params.heads = node.params[0];
        params.scale = float_from_bits(node.params[1]);
        params.causal = static_cast<uint8_t>(node.params[2]);
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "attention_cache") == 0) {
        infr_attention_cache_params params{};
        params.heads = node.params[0];
        params.position = node.params[1];
        params.scale = float_from_bits(node.params[2]);
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "embedding") == 0) {
        infr_embedding_params params{};
        params.tokens = node.params[0];
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "lstm_fused") == 0) {
        if ((node.input_count != 15U) || (node.output_count != 1U)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_lstm_fused_params params{};
        params.timesteps = node.params[0];
        params.input_size = node.params[1];
        params.hidden_size = node.params[2];
        /* The image lists `[x, twelve weights, h0, c0]`; the executor row names
         * `[x, h0, c0, twelve weights]`. Reordering here is the translation's job -- passing the
         * record straight through would run the weights as states and fail on their shapes.
         *
         * 映像写的是 `[x, 十二份权重, h0, c0]`；执行器的行点名的是 `[x, h0, c0, 十二份权重]`。
         * 在这里换序正是翻译该做的事——把记录原样传过去会把权重当状态跑，并在形状上失败。 */
        uint32_t reordered[15];
        reordered[0] = node.inputs[0];
        reordered[1] = node.inputs[13];
        reordered[2] = node.inputs[14];
        for (uint32_t axis = 0U; axis < 12U; ++axis) {
            reordered[3U + axis] = node.inputs[1U + axis];
        }
        const infr_status status =
            sink.emit_node("lstm_fused", reordered, 15U, producer_outputs, 1U, &params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "svdf") == 0) {
        if ((node.input_count < 4U) || (node.input_count > 5U) || (node.output_count != 1U)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_svdf_params params{};
        params.num_filters = node.params[0];
        params.num_units = node.params[1];
        params.memory_size = node.params[2];
        /* The image's operand list is `[x, feature, time, bias?, state]`; the executor row takes
         * the state fourth and the bias fifth, and names the in-place state as a second output.
         * Both differences are part of this translation's contract, not of the image.
         *
         * 映像的操作数表是 `[x, feature, time, 偏置?, state]`；执行器的行把状态放在第四、偏置
         * 放在第五，并把就地状态点名成第二个输出。两处差异都是本翻译契约的一部分，不是映像的。 */
        const uint32_t state = node.inputs[node.input_count - 1U];
        uint32_t reordered[5] = {node.inputs[0], node.inputs[1], node.inputs[2], state, 0U};
        uint32_t input_count = 4U;
        if (node.input_count == 5U) {
            reordered[4] = node.inputs[3];
            input_count = 5U;
        }
        const uint32_t outputs[2] = {producer_outputs[0], state};
        const infr_status status = sink.emit_node("svdf", reordered, input_count, outputs, 2U, &params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "stateful_scan") == 0) {
        if ((node.input_count != 4U) || (node.output_count != 1U)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_scan_params params{};
        params.max_steps = node.params[0];
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "sparse_conditional") == 0) {
        if ((node.input_count != 3U) || (node.output_count != 1U)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        infr_route_params params{};
        params.k = node.params[0];
        params.branches = node.params[1];
        const infr_status status = emit_producer(&params, sizeof(params));
        if (status != INFR_OK) {
            return status;
        }
    } else if (strcmp(op, "gather") == 0) {
        /* Class D (ADR-E9): two operands (data, index) and one output; the
         * shapes, the int32 index dtype and the out-of-bounds policy are the
         * executor row's checks, and the row carries no parameter record.
         *
         * D 类（ADR-E9）：两个操作数（数据、索引）一个输出；形状、int32 索引
         * 类型与越界策略由执行器行检查，本行不携带参数记录。 */
        if ((node.input_count != 2U) || (node.output_count != 1U)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_status status = emit_producer(nullptr, 0U);
        if (status != INFR_OK) {
            return status;
        }
    } else if (is_binary_op(op)) {
        /* `p[0] == 1` is a per-channel factor form of the elementwise operators; the executor has
         * no node for it (its binary validation demands equal extents), so it is refused rather
         * than emitted as an equal-extent node that `infr_graph_init` would reject.
         *
         * `p[0] == 1` 是逐元素算子的逐通道因子形式；执行器没有对应的节点（它的二元校验要求等长），
         * 所以按不支持拒绝，而不是发成一个等长节点、再让 `infr_graph_init` 拒绝。 */
        if (node.params[0] != 0U) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_status status = emit_producer(nullptr, 0U);
        if (status != INFR_OK) {
            return status;
        }
    } else if (is_plain_op(op)) {
        const infr_status status = emit_producer(nullptr, 0U);
        if (status != INFR_OK) {
            return status;
        }
    } else {
        return INFR_ERR_UNSUPPORTED;
    }
    if (fused) {
        return lower_activation(act_row->kind, scratch, node.outputs[0], node.outputs[0], like, next_slot, sink);
    }
    return INFR_OK;
}

constexpr uint32_t kFoldMaxNodes = 4U;
constexpr uint32_t kFoldMaxElements = 64U;
constexpr uint32_t kFoldMaxTotalElements = 128U;

/* Bounded P2 atomic constant folding. A record is foldable only when it is a single-node F32
 * ReLU over a constant input (an image constant or an earlier folded output), the output is a
 * non-constant F32 slot with the same shape, and the whole set fits the small budget. Exceeding
 * any bound disables the pass for the entire graph so the original tables are preserved.
 *
 * 有界的 P2 原子常量折叠。只有当记录是作用在常量输入（映像常量或更早的折叠输出）上的单节点
 * F32 ReLU、输出为同形状的非常量 F32 槽，且整组折叠落在小预算内时才可折叠。任一边界超限都会
 * 让整张图放弃折叠，从而保持原表。 */
struct FoldSlots {
    uint32_t count{};
    uint16_t input[kFoldMaxNodes]{};
    uint16_t output[kFoldMaxNodes]{};
};

inline bool fold_slot_is_output(const FoldSlots& fold, uint32_t slot) {
    for (uint32_t i = 0U; i < fold.count; ++i) {
        if (static_cast<uint32_t>(fold.output[i]) == slot) {
            return true;
        }
    }
    return false;
}

template <typename Sink>
infr_status walk_translation(const infr_blob_graph* blob, const ShapeBinding* binding, Sink& sink, uint32_t* slot_count,
                             const uint64_t* live_nodes = nullptr, const FoldSlots* fold = nullptr,
                             bool allow_unbound_shape_table = false) {
    if ((blob == nullptr) || (blob->ready == 0U) || (slot_count == nullptr)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* An image that declares allowed shapes must name one at plan time; the
     * unbound plan/build paths refuse it instead of silently planning the base
     * slot geometry. The constants copy is geometry-independent (overrides never
     * touch payload slots), so it passes `allow_unbound_shape_table`.
     *
     * 声明了允许形状的映像必须在计划期点名一个形状；未绑定的 plan/build 路径拒绝它，
     * 而不是默默按基础槽几何规划。常量拷贝与几何无关（覆盖从不碰有载荷的槽），所以
     * 它传 `allow_unbound_shape_table`。 */
    if ((binding == nullptr) && !allow_unbound_shape_table && blob_has_shape_table(blob)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    uint32_t next_slot = blob->slot_count;
    for (uint32_t i = 0U; i < blob->slot_count; ++i) {
        infr_blob_slot slot{};
        const infr_status status = read_blob_slot(blob, binding, i, &slot);
        if (status != INFR_OK) {
            return status;
        }
        if (!per_channel_table_present(slot)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if ((fold != nullptr) && fold_slot_is_output(*fold, i)) {
            slot.byte_len = 1U;
        }
        const infr_status below = sink.base_slot(i, slot);
        if (below != INFR_OK) {
            return below;
        }
    }
    for (uint32_t i = 0U; i < blob->node_count; ++i) {
        if ((live_nodes != nullptr) && (((live_nodes[i / 64U] >> (i % 64U)) & 1ULL) == 0ULL)) {
            continue;
        }
        infr_blob_node node{};
        const infr_status status = infr_blob_graph_node(blob, i, &node);
        if (status != INFR_OK) {
            return status;
        }
        const infr_status emitted = translate_node(blob, binding, node, &next_slot, sink);
        if (emitted != INFR_OK) {
            return emitted;
        }
    }
    *slot_count = next_slot;
    return INFR_OK;
}

template <typename Sink>
infr_status translate_blob_plan_into(const infr_blob_graph* blob, const ShapeBinding* binding, Sink& sink,
                                     infr_blob_plan* out, const uint64_t* live_nodes = nullptr,
                                     const FoldSlots* fold = nullptr) {
    uint32_t slot_count = 0U;
    const infr_status walked = walk_translation(blob, binding, sink, &slot_count, live_nodes, fold);
    if (walked != INFR_OK) {
        return walked;
    }
    out->slot_count = slot_count;
    out->node_count = static_cast<uint32_t>(sink.node_count);
    out->edge_count = static_cast<uint32_t>(sink.edge_count);
    out->param_bytes = static_cast<uint32_t>(sink.param_bytes);
    out->state_bytes = static_cast<uint32_t>(sink.state_bytes);
    out->workspace_bytes = static_cast<uint32_t>(sink.workspace_bytes);
    return INFR_OK;
}

infr_status translate_blob_plan(const infr_blob_graph* blob, const ShapeBinding* binding, infr_blob_plan* out) {
    PlanSink sink;
    return translate_blob_plan_into(blob, binding, sink, out);
}

constexpr uint32_t kDceBitsetWords = (INFR_GRAPH_MAX_SLOTS + 63U) / 64U;
constexpr uint32_t kDceNodeBitsetWords = (INFR_GRAPH_MAX_NODES + 63U) / 64U;

uint32_t activation_chain_node_count(ActKind kind) {
    switch (kind) {
    case ActKind::kNone:
    case ActKind::kRelu:
    case ActKind::kTanh:
    case ActKind::kSigmoid:
    case ActKind::kRelu6:
    case ActKind::kHardSwish:
        return 1U;
    case ActKind::kSilu:
    case ActKind::kReluN1To1:
        return 2U;
    case ActKind::kHardSigmoid:
        return 3U;
    case ActKind::kSignBit:
        return 0U;
    }
    return 0U;
}

uint32_t translated_node_count_for_record(const char* op, const ActRow* act_row) {
    if ((op == nullptr) || (act_row == nullptr)) {
        return 0U;
    }
    if (strcmp(op, "activation") == 0) {
        return activation_chain_node_count(act_row->kind);
    }
    if (act_row->kind == ActKind::kNone) {
        return 1U;
    }
    const uint32_t chain = activation_chain_node_count(act_row->kind);
    return chain == 0U ? 0U : (1U + chain);
}

bool dce_bit_is_set(const uint64_t* bits, uint32_t id) { return ((bits[id / 64U] >> (id % 64U)) & 1ULL) != 0ULL; }

void dce_set_bit(uint64_t* bits, uint32_t id) { bits[id / 64U] |= 1ULL << (id % 64U); }

/* A1.4.3 reachability DCE analysis over the translated plan: output declarations are the roots,
 * and a raw node is live when any of its output slots is needed by a later node. Nodes are
 * translated in record order, so one reverse walk propagates need through a valid DAG. Declaration
 * records are retained; unreachable computation records are omitted from the live bitset and their
 * translated node count contributes to `dropped_node_count`. The bitset is consumed by the
 * DCE-aware emitter so the report and the emitted tables agree. */
bool plan_live_nodes(const infr_blob_graph* blob, uint64_t* live_nodes, uint32_t* dropped_out, FoldSlots* fold) {
    if ((blob == nullptr) || (live_nodes == nullptr) || (dropped_out == nullptr) || (fold == nullptr) ||
        (blob->ready == 0U) || (blob->slot_count > INFR_GRAPH_MAX_SLOTS) || (blob->node_count > INFR_GRAPH_MAX_NODES)) {
        return false;
    }
    fold->count = 0U;
    const VersionShape* shape = version_shape(blob->version);
    if (shape == nullptr) {
        return false;
    }
    for (uint32_t i = 0U; i < kDceNodeBitsetWords; ++i) {
        live_nodes[i] = 0ULL;
    }
    uint64_t needed[kDceBitsetWords]{};
    bool has_output_decl = false;
    for (uint32_t i = 0U; i < blob->node_count; ++i) {
        const uint8_t* at = blob->graph + kHeaderSize + (static_cast<uint64_t>(i) * shape->node_size);
        const char* op = op_name(at[kNodeOpOffset]);
        const char* act = act_name(at[kNodeActOffset]);
        if ((op == nullptr) || (act == nullptr)) {
            return false;
        }
        if ((strcmp(op, "input") == 0) || (strcmp(op, "output") == 0)) {
            dce_set_bit(live_nodes, i);
        }
        if (strcmp(op, "output") != 0) {
            continue;
        }
        has_output_decl = true;
        if (shape->variadic) {
            const uint32_t in_count = at[kNodeInCountOffset];
            const uint32_t out_count = at[kNodeOutCountOffset];
            if ((in_count + out_count) > shape->ref_max) {
                return false;
            }
            for (uint32_t k = 0U; k < in_count; ++k) {
                const uint32_t id = read_u32(at + shape->node_refs_offset + (k * 4U));
                if (id >= blob->slot_count) {
                    return false;
                }
                dce_set_bit(needed, id);
            }
        } else {
            const uint32_t operands[3] = {read_u32(at + kNodeInOffset), read_u32(at + kNodeWOffset),
                                          read_u32(at + kNodeBOffset)};
            for (uint32_t k = 0U; k < 3U; ++k) {
                if (operands[k] == kNoSlot) {
                    continue;
                }
                if (operands[k] >= blob->slot_count) {
                    return false;
                }
                dce_set_bit(needed, operands[k]);
            }
        }
    }
    if (!has_output_decl) {
        return false;
    }
    uint32_t dropped = 0U;
    for (uint32_t remaining = blob->node_count; remaining > 0U; --remaining) {
        const uint32_t index = remaining - 1U;
        const uint8_t* at = blob->graph + kHeaderSize + (static_cast<uint64_t>(index) * shape->node_size);
        const char* op = op_name(at[kNodeOpOffset]);
        const char* act = act_name(at[kNodeActOffset]);
        if ((op == nullptr) || (act == nullptr)) {
            return false;
        }
        if ((strcmp(op, "input") == 0) || (strcmp(op, "output") == 0)) {
            continue;
        }
        uint32_t in_count = 0U;
        uint32_t out_count = 0U;
        uint32_t fixed_out = kNoSlot;
        if (shape->variadic) {
            in_count = at[kNodeInCountOffset];
            out_count = at[kNodeOutCountOffset];
            if ((in_count + out_count) > shape->ref_max) {
                return false;
            }
        } else {
            fixed_out = read_u32(at + kNodeOutOffset);
            out_count = fixed_out == kNoSlot ? 0U : 1U;
        }
        bool live = false;
        for (uint32_t k = 0U; k < out_count; ++k) {
            const uint32_t id =
                shape->variadic ? read_u32(at + shape->node_refs_offset + ((in_count + k) * 4U)) : fixed_out;
            if (id >= blob->slot_count) {
                return false;
            }
            if (dce_bit_is_set(needed, id)) {
                live = true;
            }
        }
        if (live) {
            dce_set_bit(live_nodes, index);
            if (shape->variadic) {
                for (uint32_t k = 0U; k < in_count; ++k) {
                    const uint32_t id = read_u32(at + shape->node_refs_offset + (k * 4U));
                    if (id >= blob->slot_count) {
                        return false;
                    }
                    dce_set_bit(needed, id);
                }
            } else {
                const uint32_t operands[3] = {read_u32(at + kNodeInOffset), read_u32(at + kNodeWOffset),
                                              read_u32(at + kNodeBOffset)};
                for (uint32_t k = 0U; k < 3U; ++k) {
                    if (operands[k] == kNoSlot) {
                        continue;
                    }
                    if (operands[k] >= blob->slot_count) {
                        return false;
                    }
                    dce_set_bit(needed, operands[k]);
                }
            }
            continue;
        }
        const ActRow* act_row = find_act(act);
        const uint32_t count = translated_node_count_for_record(op, act_row);
        if (count == 0U) {
            return false;
        }
        dropped += count;
    }
    uint32_t folded_raw[kFoldMaxNodes]{};
    uint32_t folded_elements = 0U;
    bool fold_aborted = false;
    for (uint32_t i = 0U; i < blob->node_count; ++i) {
        if (!dce_bit_is_set(live_nodes, i)) {
            continue;
        }
        const uint8_t* at = blob->graph + kHeaderSize + (static_cast<uint64_t>(i) * shape->node_size);
        const char* op = op_name(at[kNodeOpOffset]);
        const char* act = act_name(at[kNodeActOffset]);
        if ((op == nullptr) || (act == nullptr)) {
            return false;
        }
        if ((strcmp(op, "activation") != 0)) {
            continue;
        }
        const ActRow* act_row = find_act(act);
        if ((act_row == nullptr) || (act_row->kind != ActKind::kRelu)) {
            continue;
        }
        uint32_t in_slot = 0U;
        uint32_t out_slot = 0U;
        if (shape->variadic) {
            const uint32_t in_count = at[kNodeInCountOffset];
            const uint32_t out_count = at[kNodeOutCountOffset];
            if ((in_count + out_count) > shape->ref_max) {
                return false;
            }
            if ((in_count != 1U) || (out_count != 1U)) {
                continue;
            }
            in_slot = read_u32(at + shape->node_refs_offset);
            out_slot = read_u32(at + shape->node_refs_offset + 4U);
        } else {
            const uint32_t operands[3] = {read_u32(at + kNodeInOffset), read_u32(at + kNodeWOffset),
                                          read_u32(at + kNodeBOffset)};
            uint32_t count = 0U;
            for (uint32_t k = 0U; k < 3U; ++k) {
                if (operands[k] != kNoSlot) {
                    in_slot = operands[k];
                    count += 1U;
                }
            }
            const uint32_t out_ref = read_u32(at + kNodeOutOffset);
            if ((count != 1U) || (out_ref == kNoSlot)) {
                continue;
            }
            out_slot = out_ref;
        }
        if ((in_slot >= blob->slot_count) || (out_slot >= blob->slot_count) || (in_slot == out_slot)) {
            continue;
        }
        infr_blob_slot slot{};
        if (infr_blob_graph_slot(blob, out_slot, &slot) != INFR_OK) {
            return false;
        }
        if ((slot.byte_len != 0U) || (slot.dtype != INFR_DTYPE_F32) || (slot.quant_kind != INFR_QUANT_NONE)) {
            continue;
        }
        const uint32_t rank = slot.rank;
        uint32_t out_dims[INFR_BLOB_MAX_DIMS] = {};
        for (uint32_t axis = 0U; axis < rank; ++axis) {
            out_dims[axis] = slot.dims[axis];
        }
        const uint32_t out_elems = slot_elem_count(slot);
        if (infr_blob_graph_slot(blob, in_slot, &slot) != INFR_OK) {
            return false;
        }
        if ((slot.dtype != INFR_DTYPE_F32) || (slot.quant_kind != INFR_QUANT_NONE) || (slot.rank != rank)) {
            continue;
        }
        bool same_shape = true;
        for (uint32_t axis = 0U; axis < rank; ++axis) {
            if (slot.dims[axis] != out_dims[axis]) {
                same_shape = false;
                break;
            }
        }
        if (!same_shape) {
            continue;
        }
        const uint32_t elems = slot_elem_count(slot);
        if ((elems == 0U) || (elems != out_elems) || fold_slot_is_output(*fold, out_slot)) {
            continue;
        }
        bool input_constant = false;
        for (uint32_t f = 0U; f < fold->count; ++f) {
            if (static_cast<uint32_t>(fold->output[f]) == in_slot) {
                input_constant = true;
                break;
            }
        }
        if (!input_constant &&
            ((slot.byte_len == 0U) || (slot.payload == nullptr) || (slot.byte_len != elems * kBytesPerFloat))) {
            continue;
        }
        if ((elems > kFoldMaxElements) || (fold->count >= kFoldMaxNodes) ||
            ((folded_elements + elems) > kFoldMaxTotalElements) || (out_slot > 0xFFFFU) || (in_slot > 0xFFFFU)) {
            fold_aborted = true;
            break;
        }
        fold->input[fold->count] = static_cast<uint16_t>(in_slot);
        fold->output[fold->count] = static_cast<uint16_t>(out_slot);
        folded_raw[fold->count] = i;
        fold->count += 1U;
        folded_elements += elems;
    }
    if (fold_aborted) {
        fold->count = 0U;
    } else {
        for (uint32_t f = 0U; f < fold->count; ++f) {
            const uint32_t id = folded_raw[f];
            live_nodes[id / 64U] &= ~(1ULL << (id % 64U));
        }
        dropped += fold->count;
    }
    *dropped_out = dropped;
    return true;
}

} // namespace

extern "C" {

infr_status infr_blob_graph_open(const void* bytes, uint32_t byte_len, infr_blob_graph* out) {
    if ((bytes == nullptr) || (out == nullptr) || (byte_len < kHeaderSize)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const auto* image = static_cast<const uint8_t*>(bytes);
    const uint8_t* graph = image;
    uint32_t graph_len = byte_len;
    bool is_container = false;

    /* A `.infr` is a container around a graph, but the ONNX importer writes the bare graph first
     * and the container is wrapped around it afterwards, so both land here. The container check is
     * tried first and its failure is not an error: it means "this one is already a graph".
     *
     * `.infr` 是套在图上的一层容器，但 ONNX 导入器先写裸图、之后才包容器，所以两种形态都会到
     * 这里。先试容器，它失败不算错误——那只表示"这一份本来就是图"。 */
    infr_container container{};
    if (infr_container_open(&container, bytes, byte_len, nullptr) == INFR_OK) {
        is_container = true;
        infr_capability_gap gap{};
        if (infr_container_check_requirements(&container, &gap, nullptr) != INFR_OK) {
            return INFR_ERR_UNSUPPORTED;
        }
        infr_container_section section{};
        if (infr_container_find_section(&container, INFR_SECTION_GRAPH, &section) != INFR_OK) {
            return INFR_ERR_UNSUPPORTED;
        }
        graph = section.data;
        graph_len = section.size;

        /* The plan hint is advisory, but a malformed plan-hint section is still malformed container
         * data: refuse it at open so an image cannot carry a corrupt hint that every consumer
         * silently ignores. UNSUPPORTED means "no structured hint" (empty, legacy INFRSEQ or an
         * unknown schema), which stays advisory and does not block the graph.
         *
         * plan hint 是 advisory，但畸形的 plan-hint 段仍是畸形容器数据：在 open 时拒绝，避免映像带着
         * 坏提示被所有消费者默默忽略。UNSUPPORTED 表示"没有结构化提示"（空、旧式 INFRSEQ 或未知
         * schema），仍作为提示性内容，不阻止图打开。 */
        infr_plan_hint hint{};
        hint.struct_size = sizeof(hint);
        if (infr_container_plan_hint(&container, &hint, nullptr) == INFR_ERR_INVALID_ARGUMENT) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }

    if ((graph == nullptr) || (graph_len < kHeaderSize) || (memcmp(graph, kMagic, sizeof(kMagic)) != 0)) {
        return INFR_ERR_UNSUPPORTED;
    }

    const uint32_t version = read_u32(graph + kGraphVersionOffset);
    const uint32_t node_count = read_u32(graph + kGraphNodeCountOffset);
    const uint32_t slot_count = read_u32(graph + kGraphSlotCountOffset);
    if ((version < kVersionMin) || (version > kVersionMax)) {
        return INFR_ERR_UNSUPPORTED;
    }
    const VersionShape* shape = version_shape(version);
    if (shape == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (read_u32(graph + kGraphReservedOffset) != 0U) {
        return INFR_ERR_UNSUPPORTED;
    }

    /* Every record is a fixed size, so the declared counts have to fit in the section exactly
     * before anything is walked. Checking the whole extent here is what lets the per-record
     * readers below trust their own offsets.
     *
     * 每条记录都是定长，所以声明出来的条数必须在段内**恰好**放得下。在这里一次核对总长度，
     * 下面的逐条读取才敢相信自己的偏移。 */
    uint64_t extent = kHeaderSize;
    extent += static_cast<uint64_t>(node_count) * shape->node_size;
    for (uint32_t i = 0U; i < slot_count; ++i) {
        /* Slot headers are not fixed enough to skip without walking: each one is followed by its
         * own payload and possibly a per-channel table. The walk below validates as it goes.
         * 槽头不能靠定长跳过：每条后面跟着自己的载荷、可能还有逐通道表。下面的遍历边走边校验。 */
        if (extent + shape->slot_header > graph_len) {
            return INFR_ERR_UNSUPPORTED;
        }
        const uint8_t* at = graph + extent;
        const uint32_t byte_len = read_u32(at + kSlotByteLenOffset);
        uint32_t channels = 0U;
        if (shape->slot_quant_offset != 0U) {
            channels = read_u32(at + kSlotChannelCountOffset);
        }
        extent += shape->slot_header + byte_len + (static_cast<uint64_t>(channels) * 4U);
    }
    if (extent != graph_len) {
        return INFR_ERR_UNSUPPORTED;
    }

    infr_blob_graph probe{};
    probe.graph = graph;
    probe.graph_len = graph_len;
    probe.version = version;
    probe.node_count = node_count;
    probe.slot_count = slot_count;
    probe.ready = 1U;
    probe.image = image;
    probe.image_len = byte_len;
    probe.container = is_container ? 1U : 0U;

    if (is_container) {
        /* A bounded shape table (structure class E, ADR-E9) is part of the
         * container contract: the payload is validated before open succeeds, and
         * every override must name a runtime slot (one without a payload), since
         * a constant keeps the geometry its payload bytes define. An image with
         * no shape table is untouched by this check.
         *
         * 有界形状表（结构 E 类，ADR-E9）是容器契约的一部分：载荷在 open 成功前
         * 校验，每条覆盖必须点名一个运行期槽（无载荷的槽），因为常量保持其载荷字节
         * 定义的几何。没有形状表的映像不受这条检查影响。 */
        const infr_status shape_table = infr_detail::validate_shape_table_slots(&container, &probe);
        if (shape_table != INFR_OK) {
            return shape_table;
        }
    }

    *out = probe;
    return INFR_OK;
}

infr_status infr_blob_graph_slot(const infr_blob_graph* blob, uint32_t index, infr_blob_slot* out) {
    if ((blob == nullptr) || (out == nullptr) || (blob->ready == 0U) || (index >= blob->slot_count)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Walk past the node array, then past the slots before this one. Linear because a slot is only
     * addressable through its own payload length -- the format keeps offsets implicit.
     *
     * 先跨过节点数组，再跨过本槽之前的那些槽。线性是因为一个槽只能通过自己的载荷长度定位——这个
     * 格式的偏移是隐含的。 */
    const VersionShape* shape = version_shape(blob->version);
    if (shape == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    uint64_t at = kHeaderSize + (static_cast<uint64_t>(blob->node_count) * shape->node_size);
    for (uint32_t i = 0U; i < index; ++i) {
        const uint8_t* slot_at = blob->graph + at;
        const uint32_t byte_len = read_u32(slot_at + kSlotByteLenOffset);
        uint32_t channels = 0U;
        if (shape->slot_quant_offset != 0U) {
            channels = read_u32(slot_at + kSlotChannelCountOffset);
        }
        at += shape->slot_header + byte_len + (static_cast<uint64_t>(channels) * 4U);
    }

    const uint8_t* slot_at = blob->graph + at;
    memset(out, 0, sizeof(*out));
    /* Fixed 15-byte name field in the slot header; destination is name[16] zero-terminated below.
     * slot 头里固定的 15 字节名称字段；目标 name[16] 在下方补零结尾。 */
    memcpy(out->name, slot_at + kSlotNameOffset, 15U); /* DevSkim: ignore DS121708 */
    out->name[15] = '\0';

    const uint32_t stored = read_u32(slot_at + kSlotDtypeOffset);
    out->rank = read_u32(slot_at + kSlotRankOffset);
    if ((out->rank > INFR_BLOB_MAX_DIMS) || (stored == 0U) || (stored > kDtypeCount) ||
        ((blob->version == 2U) && (stored != 1U)) || ((stored > kDtypeCountV6) && (blob->version < 7U))) {
        return INFR_ERR_UNSUPPORTED;
    }
    out->dtype = kDtypes[stored - 1U].mapped;
    const uint32_t width = kDtypes[stored - 1U].width;
    for (uint32_t axis = 0U; axis < INFR_BLOB_MAX_DIMS; ++axis) {
        out->dims[axis] = read_u32(slot_at + kSlotDimsOffset + (axis * 4U));
    }
    out->byte_len = read_u32(slot_at + kSlotByteLenOffset);

    uint32_t elem_count = 1U;
    for (uint32_t axis = 0U; axis < out->rank; ++axis) {
        elem_count *= out->dims[axis];
    }
    /* A zero length is not an error: it is a slot the graph itself writes, and the format spells
     * that as "no payload" rather than as a separate kind. Only a *present* payload has to agree
     * with the declared dims -- the same rule the writer applies.
     *
     * 长度为 0 不是错误：那是图自己写的槽，格式用"没有载荷"来表达，而不是另设一种种类。只有
     * **存在**的载荷才必须与声明的维度自洽——写入器用的也是这条规则。 */
    if ((out->byte_len != 0U) && (out->byte_len != (elem_count * width))) {
        return INFR_ERR_UNSUPPORTED;
    }

    const uint32_t header = shape->slot_header;
    out->payload = slot_at + header;
    if (shape->slot_quant_offset != 0U) {
        const uint32_t kind = slot_at[kSlotQuantKindOffset];
        out->flags = slot_at[kSlotFlagsOffset];
        out->persistent = (out->flags & 1U) != 0U ? 1U : 0U;
        out->weight_layout = (out->flags & 2U) != 0U ? 1U : 0U;
        float tensor_scale = 0.0F;
        memcpy(&tensor_scale, slot_at + kSlotScaleOffset, sizeof(tensor_scale)); /* DevSkim: ignore DS121708 */
        out->scale = tensor_scale;
        out->zero_point = static_cast<int32_t>(read_u32(slot_at + kSlotZeroPointOffset));
        out->channel_count = read_u32(slot_at + kSlotChannelCountOffset);
        out->channel_scales =
            out->channel_count == 0U ? nullptr : reinterpret_cast<const float*>(slot_at + header + out->byte_len);
        /* Quant wire codes come from the generated L0 table; a value absent from the
         * manifest is refused instead of guessed. 量化线格式字来自生成的 L0 表；manifest
         * 里没有的值直接拒绝，不靠猜。 */
        bool quant_known = false;
        for (uint32_t q = 0U; q < kQuantCount; ++q) {
            if (kQuantRows[q].code == kind) {
                out->quant_kind = kQuantRows[q].mapped;
                quant_known = true;
                break;
            }
        }
        if (!quant_known) {
            return INFR_ERR_UNSUPPORTED;
        }
    } else {
        out->quant_kind = INFR_QUANT_NONE;
    }
    return INFR_OK;
}

infr_status infr_blob_graph_node(const infr_blob_graph* blob, uint32_t index, infr_blob_node* out) {
    if ((blob == nullptr) || (out == nullptr) || (blob->ready == 0U) || (index >= blob->node_count)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const VersionShape* shape = version_shape(blob->version);
    if (shape == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t node_size = shape->node_size;
    const uint32_t ref_max = shape->ref_max;
    const uint8_t* at = blob->graph + kHeaderSize + (static_cast<uint64_t>(index) * node_size);
    memset(out, 0, sizeof(*out));
    out->op = op_name(at[kNodeOpOffset]);
    out->act = act_name(at[kNodeActOffset]);
    if ((out->op == nullptr) || (out->act == nullptr)) {
        return INFR_ERR_UNSUPPORTED;
    }

    if (shape->variadic) {
        const uint32_t in_count = at[kNodeInCountOffset];
        const uint32_t out_count = at[kNodeOutCountOffset];
        if ((in_count + out_count) > ref_max) {
            return INFR_ERR_UNSUPPORTED;
        }
        out->input_count = in_count;
        out->output_count = out_count;
        for (uint32_t i = 0U; i < in_count; ++i) {
            out->inputs[i] = read_u32(at + shape->node_refs_offset + (i * 4U));
        }
        for (uint32_t i = 0U; i < out_count; ++i) {
            out->outputs[i] = read_u32(at + shape->node_refs_offset + ((in_count + i) * 4U));
        }
        for (uint32_t i = 0U; i < 4U; ++i) {
            out->params[i] = read_u32(at + shape->node_params_offset + (i * 4U));
        }
    } else {
        /* v2/v3 keep four named fields and drop the absent ones, which is the same rule `nodes()`
         * in `blobfmt.py` applies: the layout on disk is `in`, `out`, `w`, `b`, and the operand
         * list becomes `[in, w, b]` with the absent ones omitted. Reading position 1 as a weight
         * would make the output slot an operand -- a mistake that only shows up as wrong numbers.
         *
         * v2/v3 保留四个具名字段、丢掉缺席的，与 `blobfmt.py` 的 `nodes()` 规则相同：磁盘上的布局是
         * `in`、`out`、`w`、`b`，操作数列表变成 `[in, w, b]` 且省略缺席项。把第 1 位当权重读会让
         * 输出槽变成操作数——这种错误只会以"数字不对"的形式出现。 */
        const uint32_t in_ref = read_u32(at + kNodeInOffset);
        const uint32_t out_ref = read_u32(at + kNodeOutOffset);
        const uint32_t w_ref = read_u32(at + kNodeWOffset);
        const uint32_t b_ref = read_u32(at + kNodeBOffset);
        const uint32_t operands[3] = {in_ref, w_ref, b_ref};
        out->input_count = 0U;
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (operands[i] != kNoSlot) {
                out->inputs[out->input_count] = operands[i];
                out->input_count += 1U;
            }
        }
        out->output_count = out_ref == kNoSlot ? 0U : 1U;
        if (out->output_count != 0U) {
            out->outputs[0] = out_ref;
        }
        for (uint32_t i = 0U; i < 4U; ++i) {
            out->params[i] = read_u32(at + shape->node_params_offset + (i * 4U));
        }
    }
    /* The two words v6 appends. Older images get `1`, never `0`: a zero dilation would tell the
     * gather a filter reads a single element, which is a silent wrong answer rather than a missing
     * feature.
     *
     * v6 追加的两个词。旧映像是 `1`、不是 `0`：扩张为零会告诉采集“滤波器只读一个元素”，那是
     * 静默的错误答案，而不是少了某个功能。 */
    out->dilation_h = 1U;
    out->dilation_w = 1U;
    if (shape->node_dilation_offset != 0U) {
        out->dilation_h = read_u32(at + shape->node_dilation_offset);
        out->dilation_w = read_u32(at + shape->node_dilation_w_offset);
    }
    return INFR_OK;
}

infr_status infr_blob_graph_slot_index(const infr_blob_graph* blob, const char* name, uint32_t* index) {
    if ((blob == nullptr) || (name == nullptr) || (index == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < blob->slot_count; ++i) {
        infr_blob_slot slot{};
        if (infr_blob_graph_slot(blob, i, &slot) != INFR_OK) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (strncmp(slot.name, name, sizeof(slot.name)) == 0) {
            *index = i;
            return INFR_OK;
        }
    }
    return INFR_ERR_UNSUPPORTED;
}

uint32_t infr_blob_graph_ref_capacity(const infr_blob_graph* blob) {
    if ((blob == nullptr) || (blob->ready == 0U)) {
        return 0U;
    }
    uint32_t total = 0U;
    for (uint32_t i = 0U; i < blob->node_count; ++i) {
        infr_blob_node node{};
        if (infr_blob_graph_node(blob, i, &node) != INFR_OK) {
            return 0U;
        }
        total += node.input_count + node.output_count;
    }
    return total;
}

namespace {

infr_status read_plan_container_metadata(const infr_blob_graph* blob, const infr_blob_plan& plan,
                                         infr_plan_report* out) {
    if ((blob->container == 0U) || (blob->image == nullptr) || (blob->image_len == 0U)) {
        return INFR_OK;
    }
    infr_container container{};
    const infr_status opened = infr_container_open(&container, blob->image, blob->image_len, nullptr);
    if (opened != INFR_OK) {
        return opened;
    }
    uint32_t count = 0U;
    const infr_status counted = infr_container_external_count(&container, &count, nullptr);
    if (counted != INFR_OK) {
        return counted;
    }
    uint64_t bytes = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        infr_external_weight record{};
        const infr_status got = infr_container_external_at(&container, i, &record, nullptr);
        if (got != INFR_OK) {
            return got;
        }
        bytes += record.length;
    }
    out->external_count = count;
    out->external_bytes = bytes;

    infr_plan_hint hint{};
    hint.struct_size = sizeof(hint);
    const infr_status hinted = infr_container_plan_hint(&container, &hint, nullptr);
    if (hinted == INFR_OK) {
        uint32_t mask = 0U;
        if (hint.slot_count != plan.slot_count) {
            mask |= static_cast<uint32_t>(INFR_PLAN_HINT_MISMATCH_SLOT_COUNT);
        }
        if (hint.node_count != plan.node_count) {
            mask |= static_cast<uint32_t>(INFR_PLAN_HINT_MISMATCH_NODE_COUNT);
        }
        if (hint.workspace_bytes != plan.workspace_bytes) {
            mask |= static_cast<uint32_t>(INFR_PLAN_HINT_MISMATCH_WORKSPACE_BYTES);
        }
        out->hint_state = static_cast<uint32_t>(mask == 0U ? INFR_PLAN_HINT_MATCH : INFR_PLAN_HINT_MISMATCH);
        out->hint_mismatch_mask = mask;
    } else if (hinted == INFR_ERR_UNSUPPORTED) {
        out->hint_state = static_cast<uint32_t>(INFR_PLAN_HINT_NONE);
    } else {
        return hinted;
    }
    return INFR_OK;
}

/* One container pass for the declared external-weight summary and, when `graph` is non-null,
 * the requirement that every declared slot is bound. Keeping both in one helper avoids a second
 * copy of the container/record locals on every caller's stack.
 *
 * 一次容器遍历同时给出声明摘要，并在 `graph` 非空时要求每个声明槽已绑定。放在同一个助手
 * 里，避免每个调用方的栈上再摆一套容器/记录局部量。 */
infr_status inspect_external_records(const infr_blob_graph* blob, uint32_t* count, uint64_t* bytes,
                                     const infr_graph* graph) {
    if (count != nullptr) {
        *count = 0U;
    }
    if (bytes != nullptr) {
        *bytes = 0U;
    }
    if ((blob->container == 0U) || (blob->image == nullptr) || (blob->image_len == 0U)) {
        return INFR_OK;
    }
    infr_container container{};
    infr_status status = infr_container_open(&container, blob->image, blob->image_len, nullptr);
    if (status != INFR_OK) {
        return status;
    }
    uint32_t total = 0U;
    status = infr_container_external_count(&container, &total, nullptr);
    if (status != INFR_OK) {
        return status;
    }
    uint64_t payload = 0U;
    for (uint32_t i = 0U; i < total; ++i) {
        infr_external_weight record{};
        status = infr_container_external_at(&container, i, &record, nullptr);
        if (status != INFR_OK) {
            return status;
        }
        payload += record.length;
        if ((graph != nullptr) &&
            ((graph->slots == nullptr) || (graph->slot_count == 0U) || (record.slot_index >= graph->slot_count) ||
             (graph->slots[record.slot_index].external_data == nullptr))) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    if (count != nullptr) {
        *count = total;
    }
    if (bytes != nullptr) {
        *bytes = payload;
    }
    return INFR_OK;
}

} // namespace

extern "C++" {
namespace infr_detail {

infr_status plan_with_binding(const infr_blob_graph* blob, const ShapeBinding* binding, infr_blob_plan* out) {
    infr_blob_plan plan{};
    const infr_status translated = translate_blob_plan(blob, binding, &plan);
    if (translated != INFR_OK) {
        return translated;
    }
    if ((plan.slot_count > INFR_GRAPH_MAX_SLOTS) || (plan.node_count > INFR_GRAPH_MAX_NODES)) {
        return INFR_ERR_UNSUPPORTED;
    }
    const infr_status external = inspect_external_records(blob, &plan.external_count, &plan.external_bytes, nullptr);
    if (external != INFR_OK) {
        return external;
    }
    *out = plan;
    return INFR_OK;
}

} // namespace infr_detail
} // extern "C++"

infr_status infr_blob_graph_plan(const infr_blob_graph* blob, infr_blob_plan* out) {
    if ((blob == nullptr) || (out == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_detail::plan_with_binding(blob, nullptr, out);
}

infr_status infr_blob_graph_plan_preflight(const infr_blob_graph* blob, infr_plan_preflight* out) {
    if ((blob == nullptr) || (out == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((out->struct_size != 0U) && (out->struct_size < static_cast<uint32_t>(sizeof(*out)))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_blob_plan plan{};
    const infr_status translated = translate_blob_plan(blob, nullptr, &plan);
    if (translated != INFR_OK) {
        return translated;
    }
    const infr_status external = inspect_external_records(blob, &plan.external_count, &plan.external_bytes, nullptr);
    if (external != INFR_OK) {
        return external;
    }
    const uint32_t available_slots = static_cast<uint32_t>(INFR_GRAPH_MAX_SLOTS);
    const uint32_t available_nodes = static_cast<uint32_t>(INFR_GRAPH_MAX_NODES);
    out->struct_size = static_cast<uint32_t>(sizeof(*out));
    out->version = INFR_PLAN_PREFLIGHT_VERSION;
    out->plan = plan;
    out->available_slots = available_slots;
    out->available_nodes = available_nodes;
    out->deficit_slots = plan.slot_count > available_slots ? (plan.slot_count - available_slots) : 0U;
    out->deficit_nodes = plan.node_count > available_nodes ? (plan.node_count - available_nodes) : 0U;
    if ((out->deficit_slots != 0U) || (out->deficit_nodes != 0U)) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    return INFR_OK;
}

infr_status infr_blob_graph_plan_report(const infr_blob_graph* blob, const infr_plan_options* options,
                                        infr_plan_report* report, infr_plan_decision* decisions) {
    if ((blob == nullptr) || (report == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((report->struct_size != 0U) && (report->struct_size < static_cast<uint32_t>(sizeof(*report)))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_plan_options defaults{};
    const infr_plan_options* opts = options != nullptr ? options : &defaults;
    if ((opts->struct_size != 0U) && (opts->struct_size < static_cast<uint32_t>(sizeof(*opts)))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((opts->version != 0U) && (opts->version != INFR_PLAN_OPTIONS_VERSION)) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (opts->flags != 0U) {
        return INFR_ERR_UNSUPPORTED;
    }
    if ((opts->decision_capacity != 0U) && (decisions == nullptr)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t supported =
        static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE) |
        static_cast<uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE) | static_cast<uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD) |
        static_cast<uint32_t>(INFR_PLAN_PASS_P3_FUSE_DECISION) | static_cast<uint32_t>(INFR_PLAN_PASS_P4_VENDOR);
    const uint32_t requested =
        opts->pass_mask == 0U ? static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE) : opts->pass_mask;
    if ((requested & ~supported) != 0U) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t applied = requested | static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE);
    const bool reuse = (applied & static_cast<uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE)) != 0U;
    const bool dce = (applied & static_cast<uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD)) != 0U;
    const bool fuse_decision = (applied & static_cast<uint32_t>(INFR_PLAN_PASS_P3_FUSE_DECISION)) != 0U;
    const bool vendor_plan = (applied & static_cast<uint32_t>(INFR_PLAN_PASS_P4_VENDOR)) != 0U;

    infr_blob_plan plan{};
    uint32_t reused_slot_count = 0U;
    uint32_t workspace_peak = 0U;
    uint64_t live_nodes[kDceNodeBitsetWords]{};
    const uint64_t* live_filter = nullptr;
    FoldSlots fold{};
    const FoldSlots* fold_filter = nullptr;
    uint32_t dropped_node_count = 0U;
    if (dce && plan_live_nodes(blob, live_nodes, &dropped_node_count, &fold)) {
        live_filter = live_nodes;
        fold_filter = &fold;
    }
    if (reuse) {
        LivenessSink sink;
        const infr_status translated = translate_blob_plan_into(blob, nullptr, sink, &plan, live_filter, fold_filter);
        if (translated != INFR_OK) {
            return translated;
        }
        if ((plan.slot_count > INFR_GRAPH_MAX_SLOTS) || (plan.node_count > INFR_GRAPH_MAX_NODES)) {
            return INFR_ERR_UNSUPPORTED;
        }
        const infr_status finished =
            sink.finish(static_cast<uint32_t>(sink.node_count), &reused_slot_count, &workspace_peak);
        if (finished != INFR_OK) {
            return finished;
        }
    } else {
        PlanSink sink;
        const infr_status translated = translate_blob_plan_into(blob, nullptr, sink, &plan, live_filter, fold_filter);
        if (translated != INFR_OK) {
            return translated;
        }
        if ((plan.slot_count > INFR_GRAPH_MAX_SLOTS) || (plan.node_count > INFR_GRAPH_MAX_NODES)) {
            return INFR_ERR_UNSUPPORTED;
        }
        workspace_peak = plan.workspace_bytes;
    }
    /* Caller-owned prepacked weight bytes the forward can reuse without a per-call pack:
     * row-major F32 unquantized conv2d filters whose shape satisfies the tile4 multiples.
     * Already-tiled filters need no caller prepack and are excluded.
     *
     * 前向无需每次调用重排即可复用的调用方预打包权重字节：行主序、F32、非量化、形状满足
     * tile4 倍数条件的 conv2d 滤波器。已打包滤波器不再需要调用方预打包，因此排除。 */
    uint32_t prepack_bytes = 0U;
    infr_blob_node decision_node{};
    for (uint32_t i = 0U; i < blob->node_count; ++i) {
        if ((live_filter != nullptr) && (((live_filter[i / 64U] >> (i % 64U)) & 1ULL) == 0ULL)) {
            continue;
        }
        const infr_status read = infr_blob_graph_node(blob, i, &decision_node);
        if (read != INFR_OK) {
            return read;
        }
        if ((decision_node.op == nullptr) || (strcmp(decision_node.op, "conv2d") != 0) ||
            (decision_node.input_count < 2U)) {
            continue;
        }
        infr_blob_slot slot{};
        const infr_status got = infr_blob_graph_slot(blob, decision_node.inputs[1], &slot);
        if (got != INFR_OK) {
            return got;
        }
        if ((slot.dtype != INFR_DTYPE_F32) || (slot.quant_kind != INFR_QUANT_NONE) || (slot.weight_layout != 0U) ||
            (slot.rank != 4U) || (slot.byte_len == 0U) || ((slot.dims[0] % 8U) != 0U)) {
            continue;
        }
        const uint64_t window_len = static_cast<uint64_t>(slot.dims[1]) * slot.dims[2] * slot.dims[3];
        if ((window_len == 0U) || (window_len > UINT32_MAX) || ((window_len % 4U) != 0U)) {
            continue;
        }
        if (slot.byte_len > (UINT32_MAX - prepack_bytes)) {
            return INFR_ERR_UNSUPPORTED;
        }
        prepack_bytes += slot.byte_len;
    }
    uint32_t decision_count = 0U;
    if (fuse_decision) {
        for (uint32_t i = 0U; i < blob->node_count; ++i) {
            if ((live_filter != nullptr) && (((live_filter[i / 64U] >> (i % 64U)) & 1ULL) == 0ULL)) {
                continue;
            }
            const infr_status read = infr_blob_graph_node(blob, i, &decision_node);
            if (read != INFR_OK) {
                return read;
            }
            if ((decision_node.act == nullptr) || (strcmp(decision_node.act, "none") == 0)) {
                continue;
            }
            if ((decisions != nullptr) && (decision_count < opts->decision_capacity)) {
                infr_plan_decision entry{};
                entry.pass = static_cast<uint32_t>(INFR_PLAN_PASS_P3_FUSE_DECISION);
                entry.node_index = i;
                entry.choice = static_cast<uint32_t>(INFR_PLAN_DECISION_CHOICE_KEEP_LOWERED);
                entry.detail = 0U;
                decisions[decision_count] = entry;
            }
            decision_count += 1U;
        }
    }
    if (vendor_plan) {
        for (uint32_t i = 0U; i < blob->node_count; ++i) {
            if ((live_filter != nullptr) && (((live_filter[i / 64U] >> (i % 64U)) & 1ULL) == 0ULL)) {
                continue;
            }
            const infr_status read = infr_blob_graph_node(blob, i, &decision_node);
            if (read != INFR_OK) {
                return read;
            }
            if ((decision_node.op == nullptr) || (strcmp(decision_node.op, "input") == 0) ||
                (strcmp(decision_node.op, "output") == 0)) {
                continue;
            }
            uint32_t choice = static_cast<uint32_t>(INFR_PLAN_DECISION_CHOICE_SCALAR_FALLBACK);
            uint32_t detail = 0U;
            if ((strcmp(decision_node.op, "add") == 0) || (strcmp(decision_node.op, "mul") == 0)) {
                if (decision_node.input_count != 0U) {
                    infr_blob_slot slot{};
                    const infr_status got = infr_blob_graph_slot(blob, decision_node.inputs[0], &slot);
                    if (got != INFR_OK) {
                        return got;
                    }
                    if ((slot.dtype == INFR_DTYPE_F32) && (slot.quant_kind == INFR_QUANT_NONE)) {
                        infr_backend_query query{};
                        query.struct_size = static_cast<uint32_t>(sizeof(query));
                        query.op = decision_node.op;
                        query.dtype = INFR_DTYPE_F32;
                        query.quant = INFR_QUANT_NONE;
                        query.shape = nullptr;
                        query.layout = INFR_BACKEND_LAYOUT_ANY;
                        query.quant_params = nullptr;
                        for (uint32_t b = 0U; b < infr_backend_descriptor_count(); ++b) {
                            const infr_backend_descriptor* backend = infr_backend_descriptor_at(b);
                            if ((backend == nullptr) || (backend->tier != INFR_TIER_VENDOR)) {
                                continue;
                            }
                            const infr_status queried = infr_backend_descriptor_query(backend, &query);
                            if (queried == INFR_OK) {
                                choice = static_cast<uint32_t>(INFR_PLAN_DECISION_CHOICE_VENDOR);
                                detail = backend->uses_threads != 0U ? 1U : 0U;
                                break;
                            }
                            if ((queried != INFR_ERR_UNSUPPORTED) && (queried != INFR_ERR_NOT_IMPLEMENTED)) {
                                return queried;
                            }
                        }
                    }
                }
            }
            if ((decisions != nullptr) && (decision_count < opts->decision_capacity)) {
                infr_plan_decision entry{};
                entry.pass = static_cast<uint32_t>(INFR_PLAN_PASS_P4_VENDOR);
                entry.node_index = i;
                entry.choice = choice;
                entry.detail = detail;
                decisions[decision_count] = entry;
            }
            decision_count += 1U;
        }
    }

    infr_plan_report result{};
    result.struct_size = static_cast<uint32_t>(sizeof(result));
    result.version = INFR_PLAN_REPORT_VERSION;
    result.pass_mask = applied;
    result.slot_count = plan.slot_count;
    result.node_count = plan.node_count;
    result.edge_count = plan.edge_count;
    result.param_bytes = plan.param_bytes;
    result.prepack_bytes = prepack_bytes;
    result.state_floor = plan.state_bytes;
    result.state_peak = plan.state_bytes;
    result.workspace_floor = plan.workspace_bytes;
    result.workspace_peak = workspace_peak;
    result.reused_slot_count = reused_slot_count;
    result.dropped_node_count = dropped_node_count;
    result.decision_count = decision_count;
    result.hint_state = static_cast<uint32_t>(INFR_PLAN_HINT_NONE);
    const infr_status metadata = read_plan_container_metadata(blob, plan, &result);
    if (metadata != INFR_OK) {
        return metadata;
    }
    *report = result;
    return INFR_OK;
}

extern "C++" {
namespace infr_detail {

infr_status build_tables(const infr_blob_graph* blob, const ShapeBinding* binding, const infr_blob_plan& plan,
                         infr_graph_slot* slots, uint32_t slot_capacity, infr_graph_node* nodes, uint32_t node_capacity,
                         uint32_t* edges, uint32_t edge_capacity, void* params, uint32_t param_capacity) {
    if (((plan.slot_count != 0U) && (slots == nullptr)) || ((plan.node_count != 0U) && (nodes == nullptr)) ||
        ((plan.edge_count != 0U) && (edges == nullptr)) || ((plan.param_bytes != 0U) && (params == nullptr))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((params != nullptr) && ((reinterpret_cast<uintptr_t>(params) % kParamAlignment) != 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((slot_capacity < plan.slot_count) || (node_capacity < plan.node_count) || (edge_capacity < plan.edge_count) ||
        (param_capacity < plan.param_bytes)) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    BuildSink sink;
    sink.slots = slots;
    sink.nodes = nodes;
    sink.edges = edges;
    sink.arena = static_cast<uint8_t*>(params);
    uint32_t slot_count = 0U;
    const infr_status built = walk_translation(blob, binding, sink, &slot_count);
    if (built != INFR_OK) {
        return built;
    }
    if ((slot_count != plan.slot_count) || (sink.node_cursor != plan.node_count) ||
        (sink.edge_cursor != plan.edge_count) || (sink.param_cursor != plan.param_bytes)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

} // namespace infr_detail
} // extern "C++"

infr_status infr_blob_graph_build(const infr_blob_graph* blob, infr_graph_slot* slots, uint32_t slot_capacity,
                                  infr_graph_node* nodes, uint32_t node_capacity, uint32_t* edges,
                                  uint32_t edge_capacity, void* params, uint32_t param_capacity) {
    if ((blob == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_blob_plan plan{};
    const infr_status planned = infr_blob_graph_plan(blob, &plan);
    if (planned != INFR_OK) {
        return planned;
    }
    return infr_detail::build_tables(blob, nullptr, plan, slots, slot_capacity, nodes, node_capacity, edges,
                                     edge_capacity, params, param_capacity);
}

infr_status infr_blob_graph_build_plan(const infr_blob_graph* blob, const infr_plan_options* options,
                                       infr_graph_slot* slots, uint32_t slot_capacity, infr_graph_node* nodes,
                                       uint32_t node_capacity, uint32_t* edges, uint32_t edge_capacity, void* params,
                                       uint32_t param_capacity) {
    if ((blob == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_plan_options local_options{};
    const infr_plan_options* report_options = options;
    if (options != nullptr) {
        if ((options->struct_size != 0U) && (options->struct_size < static_cast<uint32_t>(sizeof(*options)))) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (options->decision_capacity != 0U) {
            local_options = *options;
            local_options.decision_capacity = 0U;
            report_options = &local_options;
        }
    }
    infr_plan_report report{};
    const infr_status reported = infr_blob_graph_plan_report(blob, report_options, &report, nullptr);
    if (reported != INFR_OK) {
        return reported;
    }
    if (((report.slot_count != 0U) && (slots == nullptr)) || ((report.node_count != 0U) && (nodes == nullptr)) ||
        ((report.edge_count != 0U) && (edges == nullptr)) || ((report.param_bytes != 0U) && (params == nullptr))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((params != nullptr) && ((reinterpret_cast<uintptr_t>(params) % kParamAlignment) != 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((slot_capacity < report.slot_count) || (node_capacity < report.node_count) ||
        (edge_capacity < report.edge_count) || (param_capacity < report.param_bytes)) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    uint64_t live_nodes[kDceNodeBitsetWords]{};
    const uint64_t* live_filter = nullptr;
    FoldSlots fold{};
    const FoldSlots* fold_filter = nullptr;
    uint32_t dropped_node_count = 0U;
    if (((report.pass_mask & static_cast<uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD)) != 0U) &&
        plan_live_nodes(blob, live_nodes, &dropped_node_count, &fold)) {
        live_filter = live_nodes;
        fold_filter = &fold;
    }
    BuildSink sink;
    sink.slots = slots;
    sink.nodes = nodes;
    sink.edges = edges;
    sink.arena = static_cast<uint8_t*>(params);
    uint32_t slot_count = 0U;
    const infr_status built = walk_translation(blob, nullptr, sink, &slot_count, live_filter, fold_filter);
    if (built != INFR_OK) {
        return built;
    }
    if ((slot_count != report.slot_count) || (sink.node_cursor != report.node_count) ||
        (sink.edge_cursor != report.edge_count) || (sink.param_cursor != report.param_bytes)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

infr_status infr_blob_graph_to_runtime(const infr_blob_graph* blob, infr_graph_slot* slots, infr_graph_node* nodes,
                                       uint32_t* refs, uint32_t refs_capacity) {
    if ((blob == nullptr) || (slots == nullptr) || (nodes == nullptr) || (refs == nullptr) || (blob->ready == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (blob_has_shape_table(blob)) {
        /* An image that declares allowed shapes must be planned with a shape
         * bound; the raw-slot transcription path has no shape choice to make.
         * 声明了允许形状的映像必须带着绑定形状规划；原始槽转录路径没有形状可选。 */
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t needed = infr_blob_graph_ref_capacity(blob);
    if ((needed == 0U) || (refs_capacity < needed)) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    }

    for (uint32_t i = 0U; i < blob->slot_count; ++i) {
        infr_blob_slot slot{};
        if (infr_blob_graph_slot(blob, i, &slot) != INFR_OK) {
            return INFR_ERR_UNSUPPORTED;
        }
        fill_graph_slot(slot, nullptr, &slots[i]);
    }

    uint32_t* cursor = refs;
    for (uint32_t i = 0U; i < blob->node_count; ++i) {
        infr_blob_node node{};
        if (infr_blob_graph_node(blob, i, &node) != INFR_OK) {
            return INFR_ERR_UNSUPPORTED;
        }
        memset(&nodes[i], 0, sizeof(nodes[i]));
        nodes[i].op = node.op;
        for (uint32_t k = 0U; k < node.input_count; ++k) {
            cursor[k] = node.inputs[k];
        }
        nodes[i].inputs = cursor;
        nodes[i].input_count = node.input_count;
        cursor += node.input_count;
        for (uint32_t k = 0U; k < node.output_count; ++k) {
            cursor[k] = node.outputs[k];
        }
        nodes[i].outputs = cursor;
        nodes[i].output_count = node.output_count;
        cursor += node.output_count;
    }
    return INFR_OK;
}

int32_t infr_blob_graph_constants_plan(const infr_blob_graph* blob, const infr_plan_options* options,
                                       infr_graph* graph) {
    if ((blob == nullptr) || (graph == nullptr) || (blob->ready == 0U)) {
        return static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT);
    }
    const infr_status bound = inspect_external_records(blob, nullptr, nullptr, graph);
    if (bound != INFR_OK) {
        return static_cast<int32_t>(bound);
    }
    uint32_t applied = static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE);
    if (options != nullptr) {
        if ((options->struct_size != 0U) && (options->struct_size < static_cast<uint32_t>(sizeof(*options)))) {
            return static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT);
        }
        if ((options->version != 0U) && (options->version != INFR_PLAN_OPTIONS_VERSION)) {
            return static_cast<int32_t>(INFR_ERR_UNSUPPORTED);
        }
        if (options->flags != 0U) {
            return static_cast<int32_t>(INFR_ERR_UNSUPPORTED);
        }
        const uint32_t supported = static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE) |
                                   static_cast<uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE) |
                                   static_cast<uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD) |
                                   static_cast<uint32_t>(INFR_PLAN_PASS_P3_FUSE_DECISION) |
                                   static_cast<uint32_t>(INFR_PLAN_PASS_P4_VENDOR);
        const uint32_t requested =
            options->pass_mask == 0U ? static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE) : options->pass_mask;
        if ((requested & ~supported) != 0U) {
            return static_cast<int32_t>(INFR_ERR_UNSUPPORTED);
        }
        applied = requested | static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE);
    }
    const bool dce = (applied & static_cast<uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD)) != 0U;
    uint64_t live_nodes[kDceNodeBitsetWords]{};
    const uint64_t* live_filter = nullptr;
    FoldSlots fold{};
    const FoldSlots* fold_filter = nullptr;
    uint32_t dropped = 0U;
    if (dce && plan_live_nodes(blob, live_nodes, &dropped, &fold)) {
        live_filter = live_nodes;
        fold_filter = &fold;
    }
    int32_t copied = 0;
    for (uint32_t i = 0U; i < blob->slot_count; ++i) {
        infr_blob_slot slot{};
        if (infr_blob_graph_slot(blob, i, &slot) != INFR_OK) {
            return static_cast<int32_t>(INFR_ERR_UNSUPPORTED);
        }
        if (slot.byte_len == 0U) {
            continue;
        }
        if ((graph->slots != nullptr) && (i < graph->slot_count) && (graph->slots[i].external_data != nullptr)) {
            continue;
        }
        void* destination = infr_graph_slot_data(graph, i);
        if (destination == nullptr) {
            return static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT);
        }
        /* slot.byte_len was validated by infr_blob_graph_slot against the blob bounds;
         * destination is the graph slot of the same recorded geometry.
         * slot.byte_len 已由 infr_blob_graph_slot 按 blob 边界校验；目标是同一几何记录的图 slot。 */
        memcpy(destination, slot.payload, slot.byte_len); /* DevSkim: ignore DS121708 */
        copied += 1;
    }
    if (fold_filter != nullptr) {
        if (graph->slots == nullptr) {
            return static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT);
        }
        for (uint32_t f = 0U; f < fold_filter->count; ++f) {
            const uint32_t in_slot = fold_filter->input[f];
            const uint32_t out_slot = fold_filter->output[f];
            const auto* source = static_cast<const float*>(infr_graph_slot_data(graph, in_slot));
            auto* destination = static_cast<float*>(infr_graph_slot_data(graph, out_slot));
            if ((source == nullptr) || (destination == nullptr) || (out_slot >= graph->slot_count)) {
                return static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT);
            }
            const uint32_t elems = graph->slots[out_slot].elem_count;
            for (uint32_t i = 0U; i < elems; ++i) {
                destination[i] = source[i] > 0.0F ? source[i] : 0.0F;
            }
            copied += 1;
        }
    }
    ConstantsSink sink;
    sink.graph = graph;
    uint32_t slot_count = 0U;
    const infr_status status = walk_translation(blob, nullptr, sink, &slot_count, live_filter, fold_filter, true);
    if (status == INFR_ERR_UNSUPPORTED) {
        /* A graph built by the raw transcription has no invented slots, and an image outside the
         * translation's vocabulary keeps the payload copy it always had.
         *
         * 由原始誊本搭出的图没有自造槽；翻译词表之外的映像保留它一直有的那份载荷拷贝。 */
        return copied;
    }
    if (status != INFR_OK) {
        return static_cast<int32_t>(status);
    }
    return copied + sink.filled;
}

infr_status infr_blob_graph_bind_external(const infr_blob_graph* blob, const void* memory, uint64_t memory_len,
                                          infr_graph_slot* slots, uint32_t slot_count) {
    if ((blob == nullptr) || (blob->ready == 0U) || (slots == nullptr) || (slot_count == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((blob->container == 0U) || (blob->image == nullptr) || (blob->image_len == 0U)) {
        return INFR_OK;
    }
    infr_container container{};
    infr_status status = infr_container_open(&container, blob->image, blob->image_len, nullptr);
    if (status != INFR_OK) {
        return status;
    }
    uint32_t count = 0U;
    status = infr_container_external_count(&container, &count, nullptr);
    if (status != INFR_OK) {
        return status;
    }
    if (count == 0U) {
        return INFR_OK;
    }
    if (blob->version < kVersionMax) {
        return INFR_ERR_UNSUPPORTED;
    }
    if ((memory == nullptr) || (slot_count < blob->slot_count)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const VersionShape* shape = version_shape(blob->version);
    if (shape == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    /* Validate every record and the caller's bytes before touching any slot, so a refused
     * call leaves the table unchanged. Slot geometry is decoded directly rather than through
     * an `infr_blob_slot` local (88 bytes): this TU is stack-gated and the binding loop needs
     * only byte_len and element width.
     * 先校验全部记录与调用方字节再写槽，因此被拒的调用不会改动槽表。槽几何直接解码而不
     * 声明 `infr_blob_slot` 局部量（88 字节）：本翻译单元受栈门禁约束，绑定循环只需要
     * byte_len 与元素宽度。 */
    for (uint32_t i = 0U; i < count; ++i) {
        infr_external_weight record{};
        status = infr_container_external_at(&container, i, &record, nullptr);
        if (status != INFR_OK) {
            return status;
        }
        if (record.slot_index >= blob->slot_count) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        uint64_t at = kHeaderSize + (static_cast<uint64_t>(blob->node_count) * shape->node_size);
        for (uint32_t prior = 0U; prior < record.slot_index; ++prior) {
            const uint8_t* slot_at = blob->graph + at;
            const uint32_t byte_len = read_u32(slot_at + kSlotByteLenOffset);
            uint32_t channels = 0U;
            if (shape->slot_quant_offset != 0U) {
                channels = read_u32(slot_at + kSlotChannelCountOffset);
            }
            at += shape->slot_header + byte_len + (static_cast<uint64_t>(channels) * 4U);
        }
        const uint8_t* slot_at = blob->graph + at;
        const uint32_t stored = read_u32(slot_at + kSlotDtypeOffset);
        const uint32_t rank = read_u32(slot_at + kSlotRankOffset);
        if ((rank > INFR_BLOB_MAX_DIMS) || (stored == 0U) || (stored > kDtypeCount) ||
            ((blob->version == 2U) && (stored != 1U)) || ((stored > kDtypeCountV6) && (blob->version < 7U))) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (shape->slot_quant_offset != 0U) {
            const uint32_t kind = slot_at[kSlotQuantKindOffset];
            bool known = false;
            for (uint32_t q = 0U; q < kQuantCount; ++q) {
                if (kQuantRows[q].code == kind) {
                    known = true;
                    break;
                }
            }
            if (!known) {
                return INFR_ERR_UNSUPPORTED;
            }
        }
        const uint32_t byte_len = read_u32(slot_at + kSlotByteLenOffset);
        uint32_t elem_count = 1U;
        for (uint32_t axis = 0U; axis < rank; ++axis) {
            elem_count *= read_u32(slot_at + kSlotDimsOffset + (axis * 4U));
        }
        const uint64_t expected = static_cast<uint64_t>(elem_count) * kDtypes[stored - 1U].width;
        if (byte_len == 0U) {
            if (record.length != expected) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            /* A payload-less slot is only a constant when no node writes it. Input/output
             * declarations and produced runtime buffers name slots that nodes write, so an
             * external record for one of those is refused rather than turning a writable buffer
             * into caller-owned constant storage.
             * 无载荷槽只有在没有任何节点写它时才是常量。input/output 声明与节点产出的运行期
             * 缓冲都指向被写的槽，因此拒绝给它们绑定外部记录，而不是把可写缓冲变成调用方
             * 拥有的常量存储。 */
            for (uint32_t n = 0U; n < blob->node_count; ++n) {
                const uint8_t* node_at = blob->graph + kHeaderSize + (static_cast<uint64_t>(n) * shape->node_size);
                const uint32_t in_count = node_at[kNodeInCountOffset];
                const uint32_t out_count = node_at[kNodeOutCountOffset];
                if ((in_count > shape->ref_max) || (out_count > shape->ref_max) ||
                    ((in_count + out_count) > shape->ref_max)) {
                    return INFR_ERR_UNSUPPORTED;
                }
                for (uint32_t o = 0U; o < out_count; ++o) {
                    const uint32_t ref = read_u32(node_at + shape->node_refs_offset + ((in_count + o) * 4U));
                    if (ref == record.slot_index) {
                        return INFR_ERR_INVALID_ARGUMENT;
                    }
                }
            }
        } else if ((record.length != static_cast<uint64_t>(byte_len)) || (record.length != expected)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if ((record.offset > static_cast<uint64_t>(SIZE_MAX)) || (record.length > static_cast<uint64_t>(SIZE_MAX))) {
            return INFR_ERR_BUFFER_TOO_SMALL;
        }
        const infr_graph_slot& bound = slots[record.slot_index];
        const infr_dtype runtime_dtype = bound.dtype == static_cast<infr_dtype>(0) ? INFR_DTYPE_F32 : bound.dtype;
        if ((bound.elem_count == 0U) ||
            (static_cast<uint64_t>(bound.elem_count) * element_width(runtime_dtype) != record.length) ||
            ((byte_len != 0U) && (bound.is_parameter == 0U))) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        status = infr_container_external_verify(&container, i, memory, memory_len, nullptr);
        if (status != INFR_OK) {
            return status;
        }
    }
    const auto* base = static_cast<const unsigned char*>(memory);
    for (uint32_t i = 0U; i < count; ++i) {
        infr_external_weight record{};
        status = infr_container_external_at(&container, i, &record, nullptr);
        if (status != INFR_OK) {
            return status;
        }
        slots[record.slot_index].external_data = base + static_cast<size_t>(record.offset);
        slots[record.slot_index].is_parameter = 1U;
    }
    return INFR_OK;
}

int32_t infr_blob_graph_constants(const infr_blob_graph* blob, infr_graph* graph) {
    return infr_blob_graph_constants_plan(blob, nullptr, graph);
}

} /* extern "C" */
