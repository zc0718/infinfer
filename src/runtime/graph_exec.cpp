// Conan::ImportStart
#include <infinfer/runtime/backend.h>
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>
#include <infinfer/runtime/profile.h>
// Conan::ImportEnd

#include <cstddef>
#include <cstring>
#include <cstdint>

#include "builtin_handlers_internal.hpp"
#include "graph_internal.hpp"

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Graph object: allocation across the three legs, table-driven
 * forward dispatch, the reverse pass over the node list, and one SGD step.
 * @brief [zh]
 * 图对象：跨三条腿的分配、表驱动的内置前向派发、沿节点表反向的一趟，以及一步 SGD。
 * @since 0.1.0
 */

using infr_detail::find_op;
using infr_detail::graph_mode_mask;
using infr_detail::op_mode_mask;
using infr_detail::op_row;
using infr_detail::slot_dtype;
using infr_detail::slot_shape;
using infr_detail::slot_view;

namespace infr_detail {

/* Built-in handler table. Operator-name metadata still comes from the H-01 manifest and `kOps`;
 * this table maps each built-in name to callbacks implemented next to the operator family. A
 * registered public handler with the same name still shadows these because `find_handler` is
 * consulted first.
 *
 * 内置处理器表。算子名元数据仍来自 H-01 manifest 与 `kOps`；本表把每个内置名映射到紧邻算子族
 * 实现的回调。同名公开注册处理器仍会遮蔽这些条目，因为先查询 `find_handler`。 */
struct builtin_handler_entry {
    const char* op;
    infr_op_handler_validate_fn validate;
    infr_op_handler_execute_fn execute;
    uint32_t flags;
};

const builtin_handler_entry kBuiltinHandlers[] = {
#if defined(KAT_BUILTIN_HANDLERS_TABLE)
/* The KAT build passes its trimmed handler table as an unquoted path; the
 * two-step stringify turns it into the `"..."` spelling `#include` needs and
 * keeps cppcheck from reading the directive as an empty include.
 *
 * KAT 构建传入不带引号的裁剪处理器表路径；两级字符串化把它变成 `#include`
 * 需要的 `"..."` 拼法，也让 cppcheck 不会把这条指令读成空的 include。 */
#define INFR_KAT_HANDLERS_STR_(text) #text                       /* NOLINT(cppcoreguidelines-macro-usage) */
#define INFR_KAT_HANDLERS_STR(text) INFR_KAT_HANDLERS_STR_(text) /* NOLINT(cppcoreguidelines-macro-usage) */
#include INFR_KAT_HANDLERS_STR(KAT_BUILTIN_HANDLERS_TABLE)
#else
    {"relu", builtin_validate_generic, builtin_execute_generic, 0U},
    {"exp", builtin_validate_generic, builtin_execute_generic, 0U},
    {"sigmoid", builtin_validate_generic, builtin_execute_generic, 0U},
    {"tanh", builtin_validate_generic, builtin_execute_generic, 0U},
    {"rsqrt", builtin_validate_generic, builtin_execute_generic, 0U},
    {"copy", builtin_validate_generic, builtin_execute_generic, 0U},
    {"sum", builtin_validate_reduce, builtin_execute_reduce, 0U},
    {"max", builtin_validate_reduce, builtin_execute_reduce, 0U},
    {"mul", builtin_validate_binary, builtin_execute_i8_binary, 0U},
    {"sub", builtin_validate_binary, builtin_execute_i8_binary, 0U},
    {"maximum", builtin_validate_binary, builtin_execute_generic, 0U},
    {"minimum", builtin_validate_binary, builtin_execute_generic, 0U},
    {"div", builtin_validate_binary, builtin_execute_generic, 0U},
    {"slice", builtin_validate_slice, builtin_execute_slice, 0U},
    {"transpose", builtin_validate_transpose, builtin_execute_transpose, 0U},
    {"mean", builtin_validate_mean, builtin_execute_mean, 0U},
    {"lut", builtin_validate_lut, builtin_execute_generic, 0U},
    {"shape", builtin_shape_validate, builtin_shape_execute, 0U},
    {"reshape", builtin_validate_reshape, builtin_execute_reshape, builtin_flag_view},
    {"lstm_fused", builtin_validate_lstm_fused, builtin_execute_lstm_fused, 0U},
    {"svdf", builtin_validate_svdf, builtin_execute_svdf, 0U},
    {"split", builtin_validate_split, builtin_execute_split, 0U},
    {"pad", builtin_validate_pad, builtin_execute_pad, 0U},
    {"softmax", builtin_validate_softmax, builtin_execute_softmax, 0U},
    {"conv2d", builtin_validate_conv, builtin_execute_conv, 0U},
    {"dwconv2d", builtin_validate_conv, builtin_execute_conv, 0U},
    {"concat", builtin_validate_concat, builtin_execute_concat, 0U},
    {"pack", builtin_validate_pack, builtin_execute_pack, 0U},
    {"max_pool2d", builtin_max_pool2d_validate, builtin_max_pool2d_execute, 0U},
    {"resize", builtin_resize_validate, builtin_resize_execute, 0U},
    {"transpose_conv", builtin_validate_transpose_conv, builtin_execute_transpose_conv, 0U},
    {"embedding", builtin_validate_embedding, builtin_execute_embedding, 0U},
    {"rope", builtin_validate_rope, builtin_execute_rope, 0U},
    {"matmul", builtin_validate_matmul, builtin_execute_matmul, 0U},
    {"leaky_relu", builtin_validate_generic, builtin_execute_generic, 0U},
    {"relu6", builtin_validate_activation, builtin_execute_activation, 0U},
    {"hard_swish", builtin_validate_activation, builtin_execute_activation, 0U},
    {"rms_norm", builtin_validate_rms_norm, builtin_execute_structured, 0U},
    {"layer_norm", builtin_validate_layer_norm, builtin_execute_structured, 0U},
    {"attention", builtin_validate_attention, builtin_execute_structured, 0U},
    {"attention_cache", builtin_validate_attention_cache, builtin_execute_structured, 0U},
    {"add", builtin_validate_binary, builtin_execute_i8_binary, 0U},
    {"shift", builtin_validate_generic, builtin_execute_generic, 0U},
    {"scale", builtin_validate_generic, builtin_execute_i8_scale, 0U},
    {"fc", builtin_validate_fc, builtin_execute_fc, 0U},
    {"quantize", builtin_validate_generic, builtin_execute_generic, 0U},
    {"dequantize", builtin_validate_generic, builtin_execute_generic, 0U},
    {"dequantize_i4", builtin_validate_dequantize_i4, builtin_execute_dequantize_i4, 0U},
    {"fc_i4", builtin_validate_fc_i4, builtin_execute_fc_i4, 0U},
    {"stateful_scan", builtin_validate_stateful_scan, builtin_execute_stateful_scan, 0U},
    {"sparse_conditional", builtin_validate_sparse_conditional, builtin_execute_sparse_conditional, 0U},
    {"gather", builtin_validate_gather, builtin_execute_gather, 0U},
#endif
};

const builtin_handler_entry* find_builtin_handler(const char* op) {
    if (op == nullptr) {
        return nullptr;
    }
    for (const builtin_handler_entry& entry : kBuiltinHandlers) {
        if (std::strcmp(entry.op, op) == 0) {
            return &entry;
        }
    }
    return nullptr;
}

} // namespace infr_detail

using infr_detail::builtin_handler_entry;
using infr_detail::find_builtin_handler;

namespace {

/* Fixed, heap-free custom handler table. Registration copies the descriptor and its name; the
 * callback addresses and `node->params` stay the caller's. A new operator reaches `infr_graph_init`
 * through this table before any built-in row is consulted, so adding a handler needs no new branch
 * in the executor.
 *
 * 固定、无堆的自定义处理器表。注册复制描述符与名字；回调地址和 `node->params` 仍归调用方。
 * 新算子在查任何内置行之前先经过这张表，因此增加处理器不必在执行器里写新分支。 */
constexpr uint32_t kOpHandlerCapacity = 16U;
constexpr std::size_t kOpHandlerNameCapacity = 48U;

struct op_handler_entry {
    infr_op_handler handler;
    char name[kOpHandlerNameCapacity];
};

op_handler_entry g_op_handlers[kOpHandlerCapacity];
uint32_t g_op_handler_count = 0U;

const infr_op_handler* find_handler(const char* op) {
    if (op == nullptr) {
        return nullptr;
    }
    for (uint32_t i = 0U; i < g_op_handler_count; ++i) {
        if (std::strcmp(g_op_handlers[i].name, op) == 0) {
            return &g_op_handlers[i].handler;
        }
    }
    return nullptr;
}

bool same_handler(const infr_op_handler& lhs, const infr_op_handler& rhs) {
    return lhs.arity_min == rhs.arity_min && lhs.arity == rhs.arity && lhs.outputs == rhs.outputs &&
           lhs.validate == rhs.validate && lhs.deduce == rhs.deduce && lhs.scratch == rhs.scratch &&
           lhs.plan == rhs.plan && lhs.execute == rhs.execute && lhs.param_kind == rhs.param_kind &&
           lhs.modes == rhs.modes && lhs.backward == rhs.backward;
}

void set_why(const char** why, const char* reason) {
    if (why != nullptr) {
        *why = reason;
    }
}

bool attr_token_equals(const char* token, std::size_t token_len, const char* value) {
    if (value == nullptr) {
        return false;
    }
    for (std::size_t i = 0U; i < token_len; ++i) {
        if (value[i] == '\0' || value[i] != token[i]) {
            return false;
        }
    }
    return value[token_len] == '\0';
}

bool attr_csv_has(const char* csv, const char* value) {
    if (csv == nullptr || value == nullptr || value[0] == '\0') {
        return false;
    }
    const char* cursor = csv;
    while (*cursor != '\0') {
        const char* begin = cursor;
        while (*cursor != '\0' && *cursor != ',') {
            ++cursor;
        }
        if (attr_token_equals(begin, static_cast<std::size_t>(cursor - begin), value)) {
            return true;
        }
        if (*cursor == ',') {
            ++cursor;
        }
    }
    return false;
}

const infr_attr_descriptor* attr_descriptor_by_token(const char* token, std::size_t token_len) {
    for (uint32_t i = 0U; i < infr_attr_count(); ++i) {
        const infr_attr_descriptor* descriptor = infr_attr_get_info_at(i);
        if (descriptor != nullptr && attr_token_equals(token, token_len, descriptor->name)) {
            return descriptor;
        }
    }
    return nullptr;
}

bool attr_numeric_shape(infr_attr_type type, uint32_t& count, uint32_t& bytes) {
    switch (type) {
    case INFR_ATTR_U32:
    case INFR_ATTR_I32:
    case INFR_ATTR_F32:
        count = 1U;
        bytes = static_cast<uint32_t>(sizeof(uint32_t));
        return true;
    case INFR_ATTR_BOOL:
        count = 1U;
        bytes = 1U;
        return true;
    case INFR_ATTR_U32X2:
        count = 2U;
        bytes = 2U * static_cast<uint32_t>(sizeof(uint32_t));
        return true;
    case INFR_ATTR_U32X4:
        count = 4U;
        bytes = 4U * static_cast<uint32_t>(sizeof(uint32_t));
        return true;
    case INFR_ATTR_U32X8:
        count = 8U;
        bytes = 8U * static_cast<uint32_t>(sizeof(uint32_t));
        return true;
    case INFR_ATTR_I64X4:
        count = 4U;
        bytes = 4U * static_cast<uint32_t>(sizeof(int64_t));
        return true;
    default:
        return false;
    }
}

bool attr_text_allowed(const infr_attr_descriptor& descriptor, const infr_attr_record& record, const char** why) {
    const auto* text = static_cast<const char*>(record.data);
    std::size_t length = 0U;
    bool terminated = false;
    for (; length < record.data_bytes; ++length) {
        if (text[length] == '\0') {
            terminated = true;
            break;
        }
    }
    if (!terminated) {
        set_why(why, "attribute text is missing a bounded NUL terminator");
        return false;
    }
    if (length == 0U) {
        set_why(why, "attribute text is empty");
        return false;
    }
    if (!attr_csv_has(descriptor.values, text)) {
        set_why(why, "attribute value is not allowed by the schema");
        return false;
    }
    return true;
}

bool attr_records_name(const infr_attr_record* records, uint32_t count, const infr_attr_descriptor* descriptor) {
    for (uint32_t i = 0U; i < count; ++i) {
        if (infr_attr_get_info(records[i].name) == descriptor) {
            return true;
        }
    }
    return false;
}

} // namespace

namespace infr_detail {

uint32_t g_registered_handler_count = 0U;

const infr_op_handler* find_registered_handler(const char* op) { return find_handler(op); }

infr_tensor slot_view(const infr_graph_slot& slot, void* data) {
    infr_tensor view{};
    const infr_shape shape = slot_shape(slot);
    (void)infr_tensor_init(&view, data, slot_dtype(slot), &shape);
    view.quant = slot.quant;
    return view;
}

} // namespace infr_detail

/**
 * @brief [en] Implements the public `infr_op_attrs_validate` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_op_attrs_validate` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_op_attrs_validate(const char* op, const infr_op_attrs* attrs, const char** why) {
    set_why(why, nullptr);
    if (op == nullptr) {
        set_why(why, "operator name is null");
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_op_descriptor* op_info = infr_op_get_info_by_name(op);
    if (op_info == nullptr) {
        set_why(why, "unknown operator");
        return INFR_ERR_UNSUPPORTED;
    }
    if (attrs != nullptr) {
        if (attrs->struct_size != sizeof(infr_op_attrs) || attrs->version != INFR_OP_ATTRS_VERSION) {
            set_why(why, "malformed attribute set");
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (attrs->record_count > infr_attr_count()) {
            set_why(why, "too many attribute records");
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (attrs->record_count > 0U && attrs->records == nullptr) {
            set_why(why, "attribute records are missing");
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    const uint32_t record_count = attrs == nullptr ? 0U : attrs->record_count;
    const infr_attr_record* records = attrs == nullptr ? nullptr : attrs->records;
    for (uint32_t i = 0U; i < record_count; ++i) {
        const infr_attr_record& record = records[i];
        if (record.struct_size != sizeof(infr_attr_record) || record.version != INFR_ATTR_RECORD_VERSION) {
            set_why(why, "malformed attribute record");
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (record.name == nullptr) {
            set_why(why, "attribute name is null");
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_attr_descriptor* descriptor = infr_attr_get_info(record.name);
        if (descriptor == nullptr) {
            set_why(why, "unknown attribute");
            return INFR_ERR_UNSUPPORTED;
        }
        if (!attr_csv_has(op_info->attrs, record.name)) {
            set_why(why, "attribute is not declared by this operator");
            return INFR_ERR_UNSUPPORTED;
        }
        for (uint32_t j = 0U; j < i; ++j) {
            if (infr_attr_get_info(records[j].name) == descriptor) {
                set_why(why, "duplicate attribute");
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        if (record.type != descriptor->type) {
            set_why(why, "attribute type mismatch");
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (record.data == nullptr) {
            set_why(why, "attribute payload is missing");
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (descriptor->type == INFR_ATTR_ACTIVATION || descriptor->type == INFR_ATTR_ENUM) {
            if (record.element_count != 1U || record.data_bytes == 0U) {
                set_why(why, "attribute text shape is invalid");
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (!attr_text_allowed(*descriptor, record, why)) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            continue;
        }
        uint32_t expected_count = 0U;
        uint32_t expected_bytes = 0U;
        if (!attr_numeric_shape(descriptor->type, expected_count, expected_bytes)) {
            set_why(why, "unsupported attribute type");
            return INFR_ERR_UNSUPPORTED;
        }
        if (record.element_count != expected_count || record.data_bytes != expected_bytes) {
            set_why(why, "attribute payload size mismatch");
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    const char* cursor = op_info->attrs;
    while (*cursor != '\0') {
        const char* begin = cursor;
        while (*cursor != '\0' && *cursor != ',') {
            ++cursor;
        }
        const std::size_t length = static_cast<std::size_t>(cursor - begin);
        const infr_attr_descriptor* descriptor = attr_descriptor_by_token(begin, length);
        if (descriptor == nullptr) {
            set_why(why, "operator schema references an unknown attribute");
            return INFR_ERR_UNSUPPORTED;
        }
        if ((descriptor->flags & INFR_ATTR_FLAG_REQUIRED) != 0U &&
            !attr_records_name(records, record_count, descriptor)) {
            set_why(why, "required attribute is missing");
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (*cursor == ',') {
            ++cursor;
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] Bind a graph to its tables and allocate every buffer from the
 * legs.
 * @brief [zh] 把图绑定到各表，并从各条腿分配全部缓冲。
 * @since 0.1.0
 */
/**
 * @brief [en] A node that **declares** something about the graph rather than computing.
 * @brief [zh] **声明**图的一件事、而不是做计算的节点。
 * @since 0.1.0
 *
 * @note [en] `input` and `output` are records in a blob, not kernels: a blob has to say where the
 *            graph starts and which slot is the answer, and it says so with nodes. They are not in
 *            the operator table because there is nothing to dispatch -- so every loop below has to
 *            skip them explicitly. Without that, `find_op` answers null on the **first** node of
 *            every imported model and the whole graph is refused with UNSUPPORTED, which is
 *            precisely how loading a committed `.blob` failed.
 * @note [zh] `input` 与 `output` 是 blob 里的**记录**而不是内核：blob 必须说明图从哪开始、哪个槽是
 *           答案，而它用节点来说。它们不在算子表里，因为没有东西可派发——所以下面每个循环都必须显式
 *           跳过它们。不这么做，`find_op` 会在每一个导入模型的**第一个**节点上答 null，整张图被
 *           UNSUPPORTED 拒掉——加载一个已提交 `.blob` 时失败的原因正是这个。
 */
bool is_declaration(const char* op) {
    return (op != nullptr) && ((strcmp(op, "input") == 0) || (strcmp(op, "output") == 0));
}

/**
 * @brief [en] The slot a `reshape` node's output views, or `UINT32_MAX` when no node reshapes into
 *            `slot`.
 * @brief [zh] 某个 `reshape` 节点的输出所视图的那个槽；没有节点 reshape 进 `slot` 时返回
 *            `UINT32_MAX`。
 * @note [en] A slot has at most one writer, so at most one node can answer here -- the same rule
 *           `infr_graph_init` already enforces elsewhere.
 * @note [zh] 一个槽最多一个写入者，所以最多一个节点会在这里作答——与 `infr_graph_init` 在别处已经
 *           执行的规则相同。
 * @since 0.1.0
 */
uint32_t reshape_source_of(const infr_graph_node* nodes, uint32_t node_count, uint32_t slot) {
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        const builtin_handler_entry* handler = find_builtin_handler(node.op);
        if (handler != nullptr && (handler->flags & infr_detail::builtin_flag_view) != 0U && node.output_count == 1U &&
            node.outputs[0] == slot && node.input_count == 1U) {
            return node.inputs[0];
        }
    }
    return UINT32_MAX;
}

/**
 * @brief [en] Validate one node's operator-specific geometry and dtypes before allocation.
 * @brief [zh] 在分配前校验单个节点的算子特定几何与 dtype。
 * @param node [en] Node to validate.
 * @param node [zh] 要校验的节点。
 * @param slots [en] Slot table the node index refers to.
 * @param slots [zh] 节点索引引用的槽表。
 * @param slot_count [en] Number of slots in the table.
 * @param slot_count [zh] 槽表中的槽数。
 * @param out [en] Output slot id (`node.outputs[0]`).
 * @param out [zh] 输出槽 id（`node.outputs[0]`）。
 * @return [en] `INFR_OK` when valid; otherwise the refusal status.
 * @return [zh] 合法时为 `INFR_OK`；否则为拒绝状态。
 * @since 0.1.0
 */
static infr_status validate_node_geometry(const infr_graph_node& node, const infr_graph_slot* slots,
                                          uint32_t slot_count, uint32_t out) {
    (void)out;
    const builtin_handler_entry* builtin = find_builtin_handler(node.op);
    if (builtin == nullptr || builtin->validate == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    const char* why = nullptr;
    return builtin->validate(slots, slot_count, &node, &why);
}

/**
 * @brief [en] Implements the public `infr_op_handler_register` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_op_handler_register` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_op_handler_register(const infr_op_handler* handler, const char** why) {
    if (why != nullptr) {
        *why = nullptr;
    }
    if (handler == nullptr) {
        if (why != nullptr) {
            *why = "operator handler is null";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::size_t legacy_v1_bytes = offsetof(infr_op_handler, param_kind);
    const std::size_t legacy_v2_fields = offsetof(infr_op_handler, modes);
    const std::size_t legacy_v2_size =
        ((legacy_v2_fields + alignof(infr_op_handler) - 1U) / alignof(infr_op_handler)) * alignof(infr_op_handler);
    const bool legacy_v1 = handler->version == 1U && handler->struct_size == legacy_v1_bytes;
    const bool legacy_v2 =
        handler->version == 2U && (handler->struct_size == legacy_v2_size || handler->struct_size == legacy_v2_fields);
    const bool current_v3 =
        handler->version == INFR_OP_HANDLER_VERSION && handler->struct_size == sizeof(infr_op_handler);
    if (!legacy_v1 && !legacy_v2 && !current_v3) {
        if (why != nullptr) {
            *why = "operator handler struct_size or version is unsupported";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_op_handler normalized{};
    if (legacy_v1) {
        std::memcpy(&normalized, handler, legacy_v1_bytes); /* DevSkim: ignore DS121708 */
        normalized.struct_size = sizeof(infr_op_handler);
        normalized.version = INFR_OP_HANDLER_VERSION;
        normalized.param_kind = INFR_OP_HANDLER_PARAM_OPAQUE;
        normalized.modes = INFR_OP_MODE_EVAL;
    } else if (legacy_v2) {
        std::memcpy(&normalized, handler, legacy_v2_fields); /* DevSkim: ignore DS121708 */
        normalized.struct_size = sizeof(infr_op_handler);
        normalized.version = INFR_OP_HANDLER_VERSION;
        normalized.modes = INFR_OP_MODE_EVAL;
    } else {
        normalized = *handler;
    }
    if (normalized.modes == 0U) {
        normalized.modes = INFR_OP_MODE_EVAL;
    }
    if (normalized.param_kind != INFR_OP_HANDLER_PARAM_OPAQUE && normalized.param_kind != INFR_OP_HANDLER_PARAM_ATTRS) {
        if (why != nullptr) {
            *why = "operator handler param_kind is invalid";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t known_modes = INFR_OP_MODE_EVAL | INFR_OP_MODE_GRAD | INFR_OP_MODE_STEP;
    if ((normalized.modes & ~known_modes) != 0U || (normalized.modes & INFR_OP_MODE_EVAL) == 0U ||
        ((normalized.modes & INFR_OP_MODE_STEP) != 0U && (normalized.modes & INFR_OP_MODE_GRAD) == 0U) ||
        ((normalized.modes & (INFR_OP_MODE_GRAD | INFR_OP_MODE_STEP)) != 0U && normalized.backward == nullptr)) {
        if (why != nullptr) {
            *why = "operator handler modes or backward hook is invalid";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (normalized.name == nullptr || normalized.name[0] == '\0') {
        if (why != nullptr) {
            *why = "operator handler has no name";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (normalized.arity_min > normalized.arity || normalized.outputs == 0U || normalized.outputs > 16U ||
        normalized.execute == nullptr) {
        if (why != nullptr) {
            *why = "operator handler arity, outputs or execute hook is invalid";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::size_t name_len = std::strlen(normalized.name); /* DevSkim: ignore DS140021 */
    if (name_len >= kOpHandlerNameCapacity) {
        if (why != nullptr) {
            *why = "operator handler name is too long";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < g_op_handler_count; ++i) {
        if (std::strcmp(g_op_handlers[i].name, normalized.name) == 0) {
            if (same_handler(g_op_handlers[i].handler, normalized)) {
                return INFR_OK;
            }
            if (why != nullptr) {
                *why = "a conflicting handler is already registered for this operator";
            }
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    if (g_op_handler_count >= kOpHandlerCapacity) {
        if (why != nullptr) {
            *why = "the operator handler table is full";
        }
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    op_handler_entry& entry = g_op_handlers[g_op_handler_count];
    entry.handler = normalized;
    std::memcpy(entry.name, normalized.name, name_len + 1U); /* DevSkim: ignore DS121708 */
    entry.handler.name = entry.name;
    ++g_op_handler_count;
    infr_detail::g_registered_handler_count = g_op_handler_count;
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_op_handler_unregister` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_op_handler_unregister` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_op_handler_unregister(const char* name) {
    if (name == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < g_op_handler_count; ++i) {
        if (std::strcmp(g_op_handlers[i].name, name) == 0) {
            for (uint32_t j = i + 1U; j < g_op_handler_count; ++j) {
                g_op_handlers[j - 1U] = g_op_handlers[j];
            }
            g_op_handlers[g_op_handler_count - 1U] = op_handler_entry{};
            --g_op_handler_count;
            infr_detail::g_registered_handler_count = g_op_handler_count;
            return INFR_OK;
        }
    }
    return INFR_OK;
}

namespace {

constexpr uint32_t kReuseMaxSlots = 96U;
constexpr uint32_t kReuseNodeLimit = 254U;
constexpr uint32_t kReuseMaxSlotBytes = 0xFFFFU * 4U;
constexpr uint8_t kReuseSlotUsed = 1U;
constexpr uint8_t kReuseSlotOutput = 2U;

infr_status plan_eval_workspace_reuse(const infr_graph_slot* slots, uint32_t slot_count, const infr_graph_node* nodes,
                                      uint32_t node_count, infr_workspace* workspace, infr_graph* graph) {
    if ((slot_count > kReuseMaxSlots) || (node_count > kReuseNodeLimit)) {
        return INFR_OK;
    }
    for (uint32_t s = 0U; s < slot_count; ++s) {
        if (reshape_source_of(nodes, node_count, s) != UINT32_MAX) {
            return INFR_OK;
        }
    }
    uint16_t first[kReuseMaxSlots]{};
    uint16_t last[kReuseMaxSlots]{};
    uint8_t flags[kReuseMaxSlots]{};
    for (uint32_t s = 0U; s < kReuseMaxSlots; ++s) {
        first[s] = UINT16_MAX;
    }
    for (uint32_t s = 0U; s < slot_count; ++s) {
        if ((slots[s].is_parameter == 0U) && (slots[s].persistent == 0U)) {
            flags[s] = kReuseSlotUsed;
            const uint64_t raw =
                static_cast<uint64_t>(slots[s].elem_count) * infr_detail_dtype_size(slot_dtype(slots[s]));
            const uint64_t aligned = (raw + (alignof(float) - 1U)) & ~(alignof(float) - 1U);
            if (aligned > kReuseMaxSlotBytes) {
                return INFR_OK;
            }
        }
    }
    const uint16_t total = static_cast<uint16_t>(node_count);
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        const uint16_t at = static_cast<uint16_t>(n);
        const bool input_decl = (node.op != nullptr) && (std::strcmp(node.op, "input") == 0);
        const bool output_decl = (node.op != nullptr) && (std::strcmp(node.op, "output") == 0);
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            const uint32_t id = node.inputs[i];
            if ((id < slot_count) && ((flags[id] & kReuseSlotUsed) != 0U)) {
                if (at > last[id]) {
                    last[id] = at;
                }
                if (output_decl) {
                    flags[id] = static_cast<uint8_t>(flags[id] | kReuseSlotOutput);
                }
            }
        }
        for (uint32_t i = 0U; i < node.output_count; ++i) {
            const uint32_t id = node.outputs[i];
            if ((id < slot_count) && ((flags[id] & kReuseSlotUsed) != 0U)) {
                const uint16_t first_at = input_decl ? 0U : at;
                if (first_at < first[id]) {
                    first[id] = first_at;
                }
                if (at > last[id]) {
                    last[id] = at;
                }
            }
        }
    }

    uint8_t order[kReuseMaxSlots]{};
    uint32_t order_count = 0U;
    for (uint32_t s = 0U; s < slot_count; ++s) {
        if ((flags[s] & kReuseSlotUsed) == 0U) {
            continue;
        }
        if (first[s] == UINT16_MAX) {
            first[s] = 0U;
        }
        if (((flags[s] & kReuseSlotOutput) != 0U) && (total > last[s])) {
            last[s] = total;
        }
        if (last[s] < first[s]) {
            last[s] = first[s];
        }
        order[order_count++] = static_cast<uint8_t>(s);
    }
    auto less = [&](uint8_t a, uint8_t b) {
        if (first[a] != first[b]) {
            return first[a] < first[b];
        }
        if (last[a] != last[b]) {
            return last[a] < last[b];
        }
        return a < b;
    };
    for (uint32_t i = 1U; i < order_count; ++i) {
        const uint8_t key = order[i];
        uint32_t j = i;
        while ((j > 0U) && less(key, order[j - 1U])) {
            order[j] = order[j - 1U];
            --j;
        }
        order[j] = key;
    }

    uint32_t lane_bytes[kReuseMaxSlots]{};
    uint16_t lane_free[kReuseMaxSlots]{};
    uint8_t lane_of[kReuseMaxSlots]{};
    uint32_t lane_count = 0U;
    for (uint32_t k = 0U; k < order_count; ++k) {
        const uint32_t id = order[k];
        const size_t raw = static_cast<size_t>(slots[id].elem_count) * infr_detail_dtype_size(slot_dtype(slots[id]));
        const uint32_t bytes = static_cast<uint32_t>((raw + (alignof(float) - 1U)) & ~(alignof(float) - 1U));
        uint32_t best_ge = UINT32_MAX;
        uint32_t best_ge_bytes = UINT32_MAX;
        uint32_t best_lt = UINT32_MAX;
        uint32_t best_lt_bytes = 0U;
        for (uint32_t l = 0U; l < lane_count; ++l) {
            if (lane_free[l] >= first[id]) {
                continue;
            }
            if (lane_bytes[l] >= bytes) {
                if ((best_ge == UINT32_MAX) || (lane_bytes[l] < best_ge_bytes)) {
                    best_ge = l;
                    best_ge_bytes = lane_bytes[l];
                }
            } else if ((best_lt == UINT32_MAX) || (lane_bytes[l] > best_lt_bytes)) {
                best_lt = l;
                best_lt_bytes = lane_bytes[l];
            }
        }
        const uint32_t chosen = best_ge != UINT32_MAX ? best_ge : best_lt;
        if (chosen != UINT32_MAX) {
            if (bytes > lane_bytes[chosen]) {
                lane_bytes[chosen] = bytes;
            }
            lane_free[chosen] = last[id];
            lane_of[id] = static_cast<uint8_t>(chosen + 1U);
        } else {
            if (lane_count >= kReuseMaxSlots) {
                return INFR_OK;
            }
            lane_free[lane_count] = last[id];
            lane_bytes[lane_count] = bytes;
            lane_of[id] = static_cast<uint8_t>(lane_count + 1U);
            lane_count += 1U;
        }
    }
    for (uint32_t l = 0U; l < lane_count; ++l) {
        void* base = nullptr;
        const infr_status status = infr_workspace_alloc(workspace, lane_bytes[l], alignof(float), &base);
        if (status != INFR_OK) {
            return status;
        }
        graph->grad[l] = base;
    }
    for (uint32_t s = 0U; s < slot_count; ++s) {
        if ((flags[s] & kReuseSlotUsed) == 0U) {
            continue;
        }
        const uint8_t tag = lane_of[s];
        if ((tag == 0U) || (tag > lane_count)) {
            return INFR_ERR_UNSUPPORTED;
        }
        graph->data[s] = graph->grad[tag - 1U];
    }
    for (uint32_t l = 0U; l < lane_count; ++l) {
        graph->grad[l] = nullptr;
    }
    return INFR_OK;
}

} // namespace

static infr_status graph_init_impl(infr_graph* graph, infr_graph_mode mode, const infr_graph_slot* slots,
                                   uint32_t slot_count, const infr_graph_node* nodes, uint32_t node_count,
                                   infr_workspace* workspace, infr_activation_region* activation,
                                   infr_state_region* state, uint32_t flags) {
    if (graph == nullptr || slots == nullptr || nodes == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (slot_count == 0U || slot_count > INFR_GRAPH_MAX_SLOTS) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (node_count == 0U || node_count > INFR_GRAPH_MAX_NODES) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((flags & ~static_cast<uint32_t>(INFR_GRAPH_INIT_REUSE_WORKSPACE)) != 0U) {
        return INFR_ERR_UNSUPPORTED;
    }
    const bool retains = mode == INFR_GRAPH_GRAD || mode == INFR_GRAPH_STEP;
    if (mode != INFR_GRAPH_EVAL && !retains) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool reuse_workspace = (flags & static_cast<uint32_t>(INFR_GRAPH_INIT_REUSE_WORKSPACE)) != 0U;
    if (reuse_workspace && retains) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (retains ? activation == nullptr : workspace == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    /* Every slot is checked once, before anything is allocated: a graph that
   * would fail halfway leaves the legs with holes that no later call can
   * attribute.
   *
   * 每个槽在任何分配之前先查一遍：半途失败的图会在腿上留下没人能归因的洞。 */
    uint32_t widest = 0U;
    for (uint32_t s = 0U; s < slot_count; ++s) {
        if (slots[s].elem_count == 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        const infr_dtype dtype = slot_dtype(slots[s]);
        const uint32_t dtype_size = infr_detail_dtype_size(dtype);
        if (dtype_size == 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* Reverse bodies and RMSProp/SGD index every slot through `float*`, so a slot narrower
         * than a float cannot safely hold a gradient or the scratch buffer. Refusing those
         * narrow slots here keeps the whole training allocation type-safe; width-4 slots such
         * as the embedding index stay legal because a float-sized write is still in bounds.
         * A trainable parameter must be F32 because both optimisers update it as a float.
         *
         * 反向体与 RMSProp/SGD 都用 `float*` 索引每个槽，所以比 float 更窄的槽装不下梯度或
         * scratch。在这里拒绝窄槽，才能让整个训练分配类型安全；embedding 下标这类 4 字节槽仍
         * 合法，因为按 float 宽写仍在界内。可训参数必须是 F32，因为两个优化器都按 float 更新它。 */
        if (retains && (dtype_size < sizeof(float) || (slots[s].is_parameter != 0U && dtype != INFR_DTYPE_F32))) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (slots[s].external_data != nullptr) {
            /* A bound slot stands in for a parameter's state-leg allocation. Training writes
             * parameters in place through `infr_graph_step`, so bound slots are EVAL-only; the
             * pointer must also honour the float alignment the state leg would have given it.
             *
             * 绑定槽代替参数的持久腿分配。训练会通过 `infr_graph_step` 原地写参数，所以绑定槽
             * 只允许 EVAL；指针还必须满足持久腿本来给出的 float 对齐。 */
            if (slots[s].is_parameter == 0U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (retains) {
                return INFR_ERR_UNSUPPORTED;
            }
            if ((reinterpret_cast<uintptr_t>(slots[s].external_data) % alignof(float)) != 0U) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        if ((slots[s].is_parameter != 0U || slots[s].persistent != 0U) && state == nullptr &&
            slots[s].external_data == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (slots[s].elem_count > widest) {
            widest = slots[s].elem_count;
        }
    }
    /* Who produces each slot. A slot with no producer is a **graph input**: the
   * caller fills it, so reading it is legal from the first node. Requiring
   * every input to be written by an earlier node instead would reject every
   * graph that has one -- which is all of them.
   *
   * 每个槽由谁产出。没有产出者的槽是**图输入**：调用方填它，所以第一个节点读它就是合法的。反过来
   * 要求每个输入都由更早的节点写过，会拒绝掉每一张带输入的图——也就是所有的图。
   */
    int32_t producer[INFR_GRAPH_MAX_SLOTS];
    for (uint32_t s = 0U; s < INFR_GRAPH_MAX_SLOTS; ++s) {
        producer[s] = -1;
    }
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        if (is_declaration(node.op)) {
            /* A declaration has no operator to check and no arithmetic to type-check; its slot
             * stays a graph input or a declared answer, which is what `producer == -1` already
             * means below.
             * 声明既没有算子可查、也没有算术要定类型；它占的槽保持"图输入"或"被声明的答案"，
             * 而那正是下面 `producer == -1` 已经表达的意思。 */
            continue;
        }
        const infr_op_handler* custom = find_handler(node.op);
        if (custom != nullptr) {
            if ((node.input_count > 0U && node.inputs == nullptr) || node.outputs == nullptr) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            const uint32_t minimum = custom->arity_min == 0U ? custom->arity : custom->arity_min;
            if (node.input_count > custom->arity || node.input_count < minimum ||
                node.output_count != custom->outputs) {
                return INFR_ERR_UNSUPPORTED;
            }
            for (uint32_t i = 0U; i < node.input_count; ++i) {
                if (node.inputs[i] >= slot_count) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            }
            for (uint32_t o = 0U; o < node.output_count; ++o) {
                if (node.outputs[o] >= slot_count) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            }
            if ((custom->modes & graph_mode_mask(mode)) == 0U ||
                (graph_mode_mask(mode) != INFR_OP_MODE_EVAL && custom->backward == nullptr)) {
                return INFR_ERR_UNSUPPORTED;
            }
            if (custom->param_kind == INFR_OP_HANDLER_PARAM_ATTRS) {
                const char* attr_why = nullptr;
                const infr_status attr_status =
                    infr_op_attrs_validate(node.op, static_cast<const infr_op_attrs*>(node.params), &attr_why);
                if (attr_status != INFR_OK) {
                    return attr_status;
                }
            }
            const char* hook_why = nullptr;
            infr_status hook_status = INFR_OK;
            if (custom->validate != nullptr) {
                hook_status = custom->validate(slots, slot_count, &node, &hook_why);
            }
            if (hook_status == INFR_OK && custom->deduce != nullptr) {
                hook_status = custom->deduce(slots, slot_count, &node, &hook_why);
            }
            if (hook_status == INFR_OK && custom->plan != nullptr) {
                hook_status = custom->plan(slots, slot_count, &node, &hook_why);
            }
            if (hook_status != INFR_OK) {
                return hook_status;
            }
            for (uint32_t o = 0U; o < node.output_count; ++o) {
                const uint32_t produced = node.outputs[o];
                if (producer[produced] != -1) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
                producer[produced] = static_cast<int32_t>(n);
            }
            continue;
        }
        const op_row* row = find_op(node.op);
        if (row == nullptr || node.inputs == nullptr || node.outputs == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        if ((op_mode_mask(node.op) & graph_mode_mask(mode)) == 0U) {
            return INFR_ERR_UNSUPPORTED;
        }
        /* `row->outputs` is 1 for every row but `svdf`, so this is the same refusal it has always
         * been for every other node -- the comparison result cannot change for a graph that exists.
         *
         * 除 `svdf` 外每一行的 `row->outputs` 都是 1，所以对其它任何节点这仍是它一直有的那条拒绝
         * ——对一张已经存在的图，比较结果不可能改变。 */
        if (node.input_count > row->arity || node.output_count != row->outputs ||
            node.input_count < (row->arity_min == 0U ? row->arity : row->arity_min)) {
            return INFR_ERR_UNSUPPORTED;
        }
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            if (node.inputs[i] >= slot_count) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        const uint32_t out = node.outputs[0];
        /* One dtype per node, checked rather than assumed: an int8 kernel body casts its pointers
         * without looking, so a node that mixes an f32 input with an i8 output would produce silent
         * garbage rather than an error.
         *
         * The two **boundary operators** are the exception, and the exception is a cell in the op
         * table (`mixed_dtype`), not a name comparison here: `quantize` (f32 -> i8) and
         * `dequantize` (i8 -> f32) are exactly the mixed nodes a quantised pipeline needs, and
         * refusing them wholesale was what kept a mixed-precision graph inexpressible (ADR-011).
         * Their dispatch is keyed by the **input** dtype, and the quantisation record comes from
         * whichever side is integer -- both consequences are spelled out where they happen.
         *
         * 本版本每个节点一种 dtype，而且是**检查**出来的：int8 内核体直接强转指针、不做判断，于是
         * "f32 进、i8 出"的节点会产出静默的垃圾而不是一个错误。
         *
         * **边界算子**是例外，而这个例外是算子表里的一个单元（`mixed_dtype`），不是这里的名字比较：
         * `quantize`（f32 -> i8）与 `dequantize`（i8 -> f32）正是量化流水线要的混合节点，把它们整
         * 体拒掉才是"混合精度图不可表达"的原因（ADR-011）。它们的派发按**输入** dtype 建键，量化
         * 记录取自**整数的那一侧**——两条后果都写在它们发生的地方。 */
        if (row->mixed_dtype) {
            /* The inputs must still agree with each other: a boundary operator has one integer side
             * and one float side, so "two inputs of different types" is a graph this rule cannot
             * describe -- not a case to guess at.
             * 输入之间仍要彼此一致：边界算子一侧整数、一侧浮点，"两个输入类型不同"是这条规则描述
             * 不了的事，不是可以猜的情形。
             *
             * The operand a row names as `float_operand` is the one exception,
             * and it is the row's own cell rather than this loop's judgement: a
             * packed-weight decode carries its scales in a second operand that is
             * float **by design**, and the operator's own validation already says
             * which dtypes those two operands must be. Without the cell the rule
             * refused every such graph while the body existed, which is a refusal
             * no caller could act on.
             *
             * 行里点名 `float_operand` 的那个操作数是唯一例外，而它是行自己的单元、不是这个
             * 循环的判断：打包权重解码把 scale 放在第二个操作数里，那是**设计上**的浮点，而算子
             * 自己的校验已经说过这两个操作数必须是什么类型。没有这一格，规则会拒掉每一张这样的
             * 图，而体是存在的——那是一种调用方无法据以行动拒绝。 */
            for (uint32_t i = 1U; i < node.input_count; ++i) {
                if ((row->float_operands & (1U << i)) != 0U) {
                    continue;
                }
                if (slot_dtype(slots[node.inputs[i]]) != slot_dtype(slots[node.inputs[0]])) {
                    return INFR_ERR_UNSUPPORTED;
                }
            }
            if (slot_dtype(slots[out]) == slot_dtype(slots[node.inputs[0]])) {
                /* A boundary node that does not change the type is a mistake with no meaning: the
                 * caller meant `copy`, and saying so here keeps the arithmetic honest instead of
                 * silently reinterpreting bytes.
                 * 不改变类型的边界节点是没有意义的笔误：调用方要的是 `copy`，在这里点明才能让算术
                 * 诚实，而不是悄悄重新解释字节。 */
                return INFR_ERR_UNSUPPORTED;
            }
        } else {
            /* A row that declares an **index output** (`shape`) keeps the rule for its operands and
             * exempts the slot it writes: the values it stores are extents, not samples, so they are
             * int32 whatever the operand is. The exemption is the cell; which type the output must
             * be is the operator's own validation.
             *
             * 声明了**下标输出**（`shape`）的行对它的操作数保留这条规则、只豁免它写的那个槽：它存的
             * 值是各轴长度而不是采样值，所以无论操作数是什么类型，它们都是 int32。豁免是那一格；输出
             * 必须是什么类型由算子自己的校验说。 */
            const infr_dtype node_dtype = slot_dtype(slots[out]);
            const infr_dtype operand_dtype = row->index_output ? slot_dtype(slots[node.inputs[0]]) : node_dtype;
            for (uint32_t i = 0U; i < node.input_count; ++i) {
                if (row->index_operand == i) {
                    /* Exempt, not unchecked: which type this operand must be is the operator's own
                     * question, answered where the operator's other geometry is checked. Exempting it
                     * here is what lets the rule above stay unconditional for every other operand.
                     *
                     * 豁免，而不是不查：这个操作数必须是什么类型是**算子自己**的问题，答在它别的几何
                     * 被检查的地方。在这里豁免它，正是上面那条规则能对其余每个操作数保持无条件的原因。 */
                    continue;
                }
                if (row->i32_operand == i) {
                    /* Same exemption, different question: an int8 convolution's bias is an int32
                     * accumulator with no scale, so it cannot be compared to the output's dtype.
                     * The cell also removes the need for a quantisation record on that slot -- the
                     * "an integer slot needs a scale" rule below looks at the **output** only, and
                     * a bias has no scale to give.
                     *
                     * 同一个豁免、不同的问题：int8 卷积的偏置是一个没有 scale 的 int32 累加量，所以
                     * 它没法与输出的 dtype 相比。这一格同时也免掉了那个槽的量化记录——下面"整数槽需要
                     * scale"那条规则只看**输出**，而偏置没有 scale 可给。 */
                    continue;
                }
                if (slot_dtype(slots[node.inputs[i]]) != operand_dtype) {
                    return INFR_ERR_UNSUPPORTED;
                }
            }
        }
        const infr_dtype node_dtype = slot_dtype(slots[out]);
        /* An **index output** is the second exception to "an integer slot needs a scale": a dims
         * vector is not a quantised activation, so there is nothing for a scale to describe. Every
         * other integer slot still has to say where its scale came from.
         *
         * **下标输出**是"整数槽需要 scale"的第二处例外：一条各轴长度不是量化激活，没有任何东西需要
         * scale 来描述。其它每一个整数槽仍然要说清它的 scale 从哪来。 */
        if (infr_detail_dtype_is_float(node_dtype) == 0 && slots[out].quant.kind == INFR_QUANT_NONE &&
            !row->index_output) {
            /* An integer slot with no quantisation record has no scale, so every kernel that reads
             * one would reject it at run time -- after the graph was declared well formed. Refusing
             * it here keeps `infr_graph_init` the one place that says whether a graph is runnable.
             *
             * 没有量化记录的整数槽没有 scale，于是每个读它的内核都会在运行期拒绝——那是在图被宣布
             * 合法之后。在这里拒绝它，才能让 `infr_graph_init` 成为"这张图能不能跑"的唯一说法。 */
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (row->mixed_dtype && infr_detail_dtype_is_float(slot_dtype(slots[node.inputs[0]])) == 0 &&
            slots[node.inputs[0]].quant.kind == INFR_QUANT_NONE) {
            /* `dequantize` reads an integer slot, so the record it needs is on the **input** side
             * and the check above (which looks at the output) does not see it. A missing scale
             * there is a graph input the caller never filled in -- refused here for the same reason
             * as the output-side check: `infr_graph_init` is the one place that says whether a
             * graph is runnable.
             * `dequantize` 读的是整数槽，所以它需要的记录在**输入**那侧，上面的检查（看输出）看不到
             * 它。那里缺 scale 意味着调用方从没填过的图输入——在这里拒掉，理由与输出侧那条相同。 */
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* Every output this node declares, not just the first: a second slot with no producer would
         * be readable by a later node as if it were a graph input, and would never be checked for
         * being written twice. The loop is one iteration for every row but `svdf`, so the pass over
         * an existing graph is unchanged.
         *
         * 这个节点声明的**每一个**输出，而不只是第一个：一个没有产出者的第二槽会被后面的节点当作
         * 图输入来读，也永远不会被查"写两次"。除 `svdf` 外每一行这个循环都只转一圈，于是对既有图的
         * 这一趟没有变化。 */
        for (uint32_t o = 0U; o < node.output_count; ++o) {
            const uint32_t produced = node.outputs[o];
            if (produced >= slot_count) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (producer[produced] != -1) {
                return INFR_ERR_INVALID_ARGUMENT; /* written twice */
            }
            producer[produced] = static_cast<int32_t>(n);
        }
    }
    for (uint32_t n = 0U; n < node_count; ++n) {
        const infr_graph_node& node = nodes[n];
        if (is_declaration(node.op)) {
            continue;
        }
        if (find_handler(node.op) != nullptr) {
            for (uint32_t i = 0U; i < node.input_count; ++i) {
                const uint32_t in = node.inputs[i];
                if (producer[in] != -1 && producer[in] >= static_cast<int32_t>(n)) {
                    return INFR_ERR_INVALID_ARGUMENT;
                }
            }
            continue;
        }
        const op_row* row = find_op(node.op);
        const uint32_t out = node.outputs[0];
        for (uint32_t i = 0U; i < node.input_count; ++i) {
            const uint32_t in = node.inputs[i];
            /* A producer that has not run yet means the node list is not in execution
       * order: accepting it would read uninitialised memory and produce a
       * plausible model.
       *
       * 产出者还没跑过，说明节点表不是执行序：接受它就会读到未初始化的内存，产出一个看起来
       * 合理的模型。 */
            /* `producer[in] == n` means **this** node produces the slot it reads -- in-place, which
             * only `svdf` declares. It is allowed for exactly the rows that say `outputs > 1`, so
             * the rule for every other row is unchanged: a producer that has not run yet is still
             * refused, and the only relaxed case is the one a row asked for.
             *
             * `producer[in] == n` 表示**这个**节点产出它自己读的槽——就地，只有 `svdf` 会声明它。
             * 它只为声明了 `outputs > 1` 的行放行，于是其它每一行的规则不变：还没跑的产出者照样被拒，
             * 唯一被放宽的情形是某一行主动要求的那一个。 */
            const bool in_place = producer[in] == static_cast<int32_t>(n) && row->outputs > 1U;
            if (producer[in] != -1 && producer[in] >= static_cast<int32_t>(n) && !in_place) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        const infr_status geometry_status = validate_node_geometry(node, slots, slot_count, out);
        if (geometry_status != INFR_OK) {
            return geometry_status;
        }
        /* Only the two elementwise pairs must have equal extents. `scale` and
     * `shift` read a single scalar from `inputs[1]`, so requiring equality
     * there would reject every use of them -- which is how this check first
     * failed.
     *
     * 只有两对逐元素算子要求等长。`scale` 与 `shift` 从 `inputs[1]`
     * 读一个标量，在那里要求等长
     * 会拒绝它们的每一次使用——这条检查第一次就是这么失败的。 */
    }

    /* Graph fields are written only after every validation passes, so a rejected
     * declaration leaves the caller's graph untouched.
     *
     * 只有全部校验通过后才写图字段，于是被拒绝的声明不会改动调用方的图。 */
    graph->mode = mode;
    graph->slots = slots;
    graph->slot_count = slot_count;
    graph->nodes = nodes;
    graph->node_count = node_count;
    graph->workspace = workspace;
    graph->activation = activation;
    graph->state = state;
    graph->scratch = nullptr;
    graph->scratch_count = 0U;
    for (uint32_t s = 0U; s < INFR_GRAPH_MAX_SLOTS; ++s) {
        graph->data[s] = nullptr;
        graph->grad[s] = nullptr;
        /* Trainable by default: a caller that never calls `infr_graph_set_trainable` keeps the
         * behaviour this library had before the mask existed, so adding it could not change the
         * meaning of an existing graph.
         *
         * 默认全可训：从不调用 `infr_graph_set_trainable` 的调用方保持掩码存在之前的行为，
         * 于是加这张掩码不可能改变任何既存图的含义。 */
        graph->trainable[s] = 1U;
    }

    /* Allocation failure must not leave half a graph in the legs: remember where each
     * leg started and rewind all of them, then clear the graph so a failed init is not
     * mistaken for a runnable graph.
     *
     * 分配失败不能让腿里留下半张图：记住每条腿的起点，失败时全部回卷，并清空图，
     * 避免失败的 init 被误认为可运行的图。 */
    const size_t workspace_before = workspace != nullptr ? infr_workspace_used(workspace) : 0U;
    const size_t state_before = state != nullptr ? infr_state_used(state) : 0U;
    const size_t activation_before = activation != nullptr ? infr_activation_used(activation) : 0U;
    auto rollback = [&]() {
        if (workspace != nullptr) {
            (void)infr_workspace_release(workspace, workspace_before);
        }
        if (state != nullptr) {
            state->used_bytes = state_before;
        }
        if (activation != nullptr) {
            activation->used_bytes = activation_before;
        }
        *graph = infr_graph{};
    };

    if (reuse_workspace) {
        const infr_status reuse_status =
            plan_eval_workspace_reuse(slots, slot_count, nodes, node_count, workspace, graph);
        if (reuse_status != INFR_OK) {
            rollback();
            return reuse_status;
        }
    }
    /* Allocation happens only after the whole graph is known to be well formed.
   * Parameters go to the persist leg, everything else to whichever leg the mode
   * names, and gradients get their own buffers because `exp`/`sigmoid`/`tanh`'s
   * reverse bodies read `y` -- overwriting it in place would destroy the value
   * they need.
   *
   * 只有在整张图被确认合法之后才分配。参数进持久腿，其余按模式进对应的腿；梯度单独占缓冲，因为
   * `exp`/`sigmoid`/`tanh` 的反向体读的是 `y`——原地覆盖会毁掉它们需要的值。 */
    for (uint32_t s = 0U; s < slot_count; ++s) {
        /* A `reshape` output owns nothing: its bytes are the input's. Skipping the allocation is
         * the difference between a view and a copy at the only place the difference is observable
         * -- the budget. The pointer is filled in by the second pass below, because the source slot
         * may have a higher id than the view it feeds.
         *
         * `reshape` 的输出什么也不拥有：它的字节就是输入的。跳过这次分配，正是"视图"与"拷贝"
         * 在唯一能被观察到的地方——预算——上的差别。指针由下面的第二趟填，因为源槽的 id 可能比它
         * 喂的那个视图更大。 */
        if (reshape_source_of(nodes, node_count, s) != UINT32_MAX) {
            continue;
        }
        if (graph->data[s] != nullptr) {
            continue;
        }
        if (slots[s].external_data != nullptr) {
            /* Zero-copy binding: the caller owns this parameter's bytes (flash, PSRAM, or a
             * mapped image), so the state leg allocates nothing for it and the graph points at
             * the caller's pointer directly.
             *
             * 零拷贝绑定：该参数的字节由调用方拥有（flash、PSRAM 或映射映像），所以持久腿
             * 不为它分配，图直接指向调用方的指针。 */
            graph->data[s] = const_cast<void*>(slots[s].external_data);
            continue;
        }
        /* Sized by the slot's own element width. Before this line every slot got four bytes per
         * element, which for an int8 activation is a 4x over-allocation: harmless on a host and the
         * difference between fitting and not on a 128 KiB part.
         *
         * 按槽自己的元素宽度定尺寸。这一行之前每个槽都按每元素四字节分配，对 int8 激活就是 4 倍
         * 过量占用：在宿主上无害，在 128 KiB 的片子上是"装得下"与"装不下"的差别。 */
        const size_t bytes = static_cast<size_t>(slots[s].elem_count) * infr_detail_dtype_size(slot_dtype(slots[s]));
        infr_status status;
        if (slots[s].is_parameter != 0U || slots[s].persistent != 0U) {
            status = infr_state_alloc(state, bytes, alignof(float), &graph->data[s]);
        } else if (retains) {
            status = infr_activation_alloc(activation, bytes, alignof(float), &graph->data[s]);
        } else {
            status = infr_workspace_alloc(workspace, bytes, alignof(float), &graph->data[s]);
        }
        if (status != INFR_OK) {
            rollback();
            return status;
        }
        if (retains) {
            status = infr_activation_alloc(activation, bytes, alignof(float), &graph->grad[s]);
            if (status != INFR_OK) {
                rollback();
                return status;
            }
        }
    }
    if (retains) {
        /* One scratch of the widest slot: a reverse body writes its result there
     * and the pass adds it into the target's gradient, which is what makes
     * accumulation order-independent.
     *
     * 一块最宽槽大小的临时区：反向体把结果写在那里，本趟再把它累加进目标梯度——累加因此与顺序无关。
     */
        const size_t bytes = static_cast<size_t>(widest) * sizeof(float);
        const infr_status status = infr_activation_alloc(activation, bytes, alignof(float), &graph->scratch);
        if (status != INFR_OK) {
            rollback();
            return status;
        }
        graph->scratch_count = widest;
    }
    /* Second pass: a view points at its source. After the first pass every owning slot has its
     * buffer, so the order of the two slot ids no longer matters.
     *
     * 第二趟：视图指向它的源。第一趟之后每个"拥有字节"的槽都有缓冲了，于是两个槽 id 的先后
     * 顺序不再影响结果。 */
    for (uint32_t s = 0U; s < slot_count; ++s) {
        const uint32_t source = reshape_source_of(nodes, node_count, s);
        if (source != UINT32_MAX) {
            graph->data[s] = graph->data[source];
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_graph_init` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_graph_init` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_init(infr_graph* graph, infr_graph_mode mode, const infr_graph_slot* slots, uint32_t slot_count,
                            const infr_graph_node* nodes, uint32_t node_count, infr_workspace* workspace,
                            infr_activation_region* activation, infr_state_region* state) {
    return graph_init_impl(graph, mode, slots, slot_count, nodes, node_count, workspace, activation, state, 0U);
}

/**
 * @brief [en] Implements the public `infr_graph_init_ex` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_graph_init_ex` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_init_ex(infr_graph* graph, infr_graph_mode mode, const infr_graph_slot* slots,
                               uint32_t slot_count, const infr_graph_node* nodes, uint32_t node_count,
                               infr_workspace* workspace, infr_activation_region* activation, infr_state_region* state,
                               uint32_t flags) {
    return graph_init_impl(graph, mode, slots, slot_count, nodes, node_count, workspace, activation, state, flags);
}

/**
 * @brief [en] Implements the public `infr_graph_init_profile` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_graph_init_profile` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_init_profile(infr_graph* graph, infr_graph_mode mode, const infr_graph_slot* slots,
                                    uint32_t slot_count, const infr_graph_node* nodes, uint32_t node_count,
                                    infr_workspace* workspace, infr_activation_region* activation,
                                    infr_state_region* state, const char* profile_id, const char* profile_hash) {
    if (profile_id == nullptr || profile_hash == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    infr_runtime_profile profile{};
    const infr_status profile_status = infr_runtime_limits(&profile);
    if (profile_status != INFR_OK) {
        return profile_status;
    }
    if (std::strcmp(profile_id, profile.profile_id) != 0 || std::strcmp(profile_hash, profile.profile_hash) != 0) {
        return INFR_ERR_UNSUPPORTED;
    }
    return infr_graph_init(graph, mode, slots, slot_count, nodes, node_count, workspace, activation, state);
}

/**
 * @brief [en] Address of a slot's forward buffer, or null for an out-of-range
 * slot.
 * @brief [zh] 某槽前向缓冲的地址；槽 id 越界时为空。
 * @since 0.1.0
 * @attacher
 */
void* infr_graph_slot_data(const infr_graph* graph, uint32_t slot) {
    if (graph == nullptr || slot >= graph->slot_count || slot >= INFR_GRAPH_MAX_SLOTS) {
        return nullptr;
    }
    return graph->data[slot];
}

/**
 * @brief [en] Address of a slot's gradient buffer, or null in `EVAL` or for an
 * out-of-range slot.
 * @brief [zh] 某槽梯度缓冲的地址；`EVAL` 下或槽 id 越界时为空。
 * @since 0.1.0
 * @attacher
 */
void* infr_graph_grad_data(const infr_graph* graph, uint32_t slot) {
    if (graph == nullptr || slot >= graph->slot_count || slot >= INFR_GRAPH_MAX_SLOTS) {
        return nullptr;
    }
    return graph->grad[slot];
}

/**
 * @brief [en] Run the nodes in order; built-ins dispatch through the handler
 * table and registered handlers shadow them by name.
 * @brief [zh] 按顺序执行节点；内置算子走处理器表，已注册处理器按名字遮蔽内置条目。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_forward(infr_graph* graph) {
    if (graph == nullptr || graph->slots == nullptr || graph->nodes == nullptr || graph->data[0] == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t n = 0U; n < graph->node_count; ++n) {
        const infr_graph_node& node = graph->nodes[n];
        if (is_declaration(node.op)) {
            continue;
        }
        const infr_op_handler* custom = find_handler(node.op);
        if (custom != nullptr) {
            if ((custom->modes & graph_mode_mask(graph->mode)) == 0U) {
                return INFR_ERR_UNSUPPORTED;
            }
            uint32_t scratch_bytes = 0U;
            const char* hook_why = nullptr;
            infr_status hook_status = INFR_OK;
            if (custom->scratch != nullptr) {
                hook_status = custom->scratch(graph->slots, graph->slot_count, &node, &scratch_bytes, &hook_why);
            }
            if (hook_status != INFR_OK) {
                return hook_status;
            }
            void* scratch = nullptr;
            size_t mark = 0U;
            bool borrowed_activation = false;
            if (scratch_bytes > 0U) {
                if (graph->workspace != nullptr) {
                    mark = infr_workspace_mark(graph->workspace);
                    hook_status =
                        infr_workspace_alloc(graph->workspace, scratch_bytes, alignof(std::max_align_t), &scratch);
                    if (hook_status != INFR_OK) {
                        return hook_status;
                    }
                } else if (graph->activation != nullptr) {
                    /* In GRAD/STEP the reusable workspace leg is optional; borrow a
                     * per-call scratch tail from the retain leg and restore the
                     * cursor after execution. All slot buffers are already
                     * allocated below this mark, so the tail is free for the call.
                     *
                     * GRAD/STEP 下复用工作区腿可为空；从保留腿尾部借一块每次调用的
                     * scratch，执行后恢复游标。槽缓冲都在该水位以下分配，尾部本次调用可用。 */
                    mark = graph->activation->used_bytes;
                    hook_status =
                        infr_activation_alloc(graph->activation, scratch_bytes, alignof(std::max_align_t), &scratch);
                    if (hook_status != INFR_OK) {
                        graph->activation->used_bytes = mark;
                        return hook_status;
                    }
                    borrowed_activation = true;
                } else {
                    return INFR_ERR_UNSUPPORTED;
                }
            }
            const infr_status executed = custom->execute(graph, &node, scratch, scratch_bytes, &hook_why);
            if (scratch_bytes > 0U) {
                if (borrowed_activation) {
                    graph->activation->used_bytes = mark;
                } else {
                    const infr_status released = infr_workspace_release(graph->workspace, mark);
                    if (executed == INFR_OK && released != INFR_OK) {
                        return released;
                    }
                }
            }
            if (executed != INFR_OK) {
                return executed;
            }
            continue;
        }
        const builtin_handler_entry* builtin = find_builtin_handler(node.op);
        if (builtin == nullptr || builtin->execute == nullptr) {
            return INFR_ERR_UNSUPPORTED;
        }
        const char* why = nullptr;
        const infr_status executed = builtin->execute(graph, &node, nullptr, 0U, &why);
        if (executed != INFR_OK) {
            return executed;
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_graph_advance` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_graph_advance` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_graph_advance(infr_graph* graph, uint32_t n_tokens) {
    if (graph == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* One pass per repetition, and the loop is the whole function: the driver adds a stop rule, not
     * an execution model. A zero count leaves the graph untouched -- not even an empty pass, because
     * "run nothing" should not cost a walk over the node list.
     *
     * 每次重复一遍，而循环就是整个函数：这个驱动加的是停止规则，不是第二种执行模型。计数为零时
     * 完全不碰图——连一次空跑都不做，因为"什么都不跑"不该花一次节点表遍历的代价。 */
    for (uint32_t token = 0U; token < n_tokens; ++token) {
        const infr_status status = infr_graph_forward(graph);
        if (status != INFR_OK) {
            /* The first failure is the answer: a caller told `INFR_OK` after a partial run would
             * read slots that half a graph produced.
             *
             * 第一次失败就是答案：部分跑过之后还告诉调用方 `INFR_OK`，它会去读半张图产出的槽。 */
            return status;
        }
    }
    return INFR_OK;
}
