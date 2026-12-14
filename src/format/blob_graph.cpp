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

namespace {

/* --------------------------------------------------------------------------------------------
 * Record shapes. Each of these is a constant from the writer, quoted with the version it came in.
 * 记录形状。每一条都是写入器的常量，并注明它属于哪个版本。
 * ------------------------------------------------------------------------------------------ */

constexpr uint8_t kMagic[8] = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};
constexpr uint32_t kHeaderSize = 24U;
constexpr uint32_t kNodeSizeV2 = 36U;
constexpr uint32_t kNodeSizeV4 = 60U;
constexpr uint32_t kNodeSizeV5 = 84U;
/* v6 is v5 plus the two words a dilated convolution needs: eight bytes, nothing else.
 *
 * v6 就是 v5 多两个词（扩张卷积用）：八个字节，别的都不变。 */
constexpr uint32_t kNodeSizeV6 = 92U;
constexpr uint32_t kSlotHeaderV2 = 44U;
constexpr uint32_t kSlotHeaderV3 = 60U;
constexpr uint32_t kRefMax = 10U;
constexpr uint32_t kRefMaxV5 = 16U;
constexpr uint32_t kNoSlot = 0xFFFFFFFFU;

/* Element width per stored dtype. Only widths are needed to check that a slot's header agrees with
 * its own payload length -- the translation to `infr_dtype` is a separate table because the two
 * enums number their values differently, and copying one onto the other is a silent way to call
 * int32 "u8".
 *
 * 每种存储 dtype 的元素宽度。宽度只用来检查槽头与自己的载荷长度是否自洽——翻译成 `infr_dtype`
 * 是另一张表，因为两个枚举的编号不同，直接照抄会把 int32 叫成 u8。 */
struct DtypeRow {
    uint32_t stored;
    uint32_t width;
    infr_dtype mapped;
};

constexpr DtypeRow kDtypes[] = {
    {1U, 4U, INFR_DTYPE_F32}, /* fp32 */
    {2U, 1U, INFR_DTYPE_I8},  /* int8 */
    {3U, 4U, INFR_DTYPE_I32}, /* int32 */
};

constexpr uint32_t kDtypeCount = sizeof(kDtypes) / sizeof(kDtypes[0]);

/* The operator table, in the file's numbering. The names are the ones this library registers, so a
 * decoded node can be handed to `infr_graph_init` without a second translation step.
 *
 * 算子表，按文件里的编号。名字就是本库注册的那些，于是解出来的节点可以直接交给 `infr_graph_init`
 * 而不用再翻译一次。 */
struct OpRow {
    uint8_t code;
    const char* name;
};

constexpr OpRow kOps[] = {
    {0U, "input"},
    {1U, "conv2d"},
    {2U, "max_pool2d"},
    {3U, "mean_hw"},
    {4U, "fc"},
    {5U, "mul"},
    {6U, "add"},
    {7U, "slice"},
    {8U, "transpose"},
    {9U, "concat"},
    {10U, "resize"},
    {11U, "softmax"},
    {12U, "layer_norm"},
    {13U, "lstm"},
    {14U, "sub"},
    {15U, "maximum"},
    {16U, "minimum"},
    {17U, "div"},
    {18U, "pad"},
    {19U, "lstm_fused"},
    {20U, "transpose_conv"},
    {21U, "svdf"},
    {22U, "embedding"},
    {23U, "attention"},
    {24U, "attention_cache"},
    {25U, "rms_norm"},
    {26U, "rope"},
    {27U, "nms"},
    {28U, "output"},
    {29U, "activation"},
    {30U, "quantize"},
    {31U, "dequantize"},
    {32U, "matmul"},
    {33U, "leaky_relu"},
    {34U, "lut"},
    /* Packed weights: four bits per value with one float scale per group. It is a
     * **format word** rather than a parameter of `dequantize` for the same reason
     * `lut` is a word: a node whose meaning lives in a parameter record cannot be
     * read by an executor that does not share the writer's conventions, and the
     * whole claim of this operator is that the packing is visible in the file.
     *
     * 打包权重：每个值四比特、每组一个 float scale。它是一个**格式词**而不是 `dequantize`
     * 的参数，理由与 `lut` 是一个词相同：含义住在参数记录里的节点，无法被一个不共享写
     * 入器约定的执行器读取，而这个算子的全部主张正是"打包在文件里看得见"。 */
    {35U, "dequantize_i4"},
    /* Two equal halves along one axis, appended for the same reason the code above it was: an image
     * written before this line has to keep decoding to the same graph. The shape that needs it is
     * YOLOv8's C2f block, which splits the channel axis in half and concatenates the halves back.
     *
     * 沿一条轴切成两个相等的半，追加的理由与上面那个码相同：这一行之前写出的映像必须仍解成同一
     * 张图。需要它的形状是 YOLOv8 的 C2f 块——把通道轴对半切开、再把两半拼回去。 */
    {36U, "split"},
};

constexpr uint32_t kOpCount = sizeof(kOps) / sizeof(kOps[0]);

constexpr const char* kActs[] = {"none",     "relu",       "relu_n1_to_1", "relu6", "tanh",
                                 "sign_bit", "hard_swish", "hard_sigmoid", "silu",  "sigmoid"};

constexpr uint32_t kActCount = sizeof(kActs) / sizeof(kActs[0]);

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

const char* act_name(uint8_t code) { return code < kActCount ? kActs[code] : nullptr; }

} // namespace

extern "C" {

infr_status infr_blob_graph_open(const void* bytes, uint32_t byte_len, infr_blob_graph* out) {
    if ((bytes == nullptr) || (out == nullptr) || (byte_len < kHeaderSize)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const auto* image = static_cast<const uint8_t*>(bytes);
    const uint8_t* graph = image;
    uint32_t graph_len = byte_len;

    /* A `.infr` is a container around a graph, but the ONNX importer writes the bare graph first
     * and the container is wrapped around it afterwards, so both land here. The container check is
     * tried first and its failure is not an error: it means "this one is already a graph".
     *
     * `.infr` 是套在图上的一层容器，但 ONNX 导入器先写裸图、之后才包容器，所以两种形态都会到
     * 这里。先试容器，它失败不算错误——那只表示"这一份本来就是图"。 */
    infr_container container{};
    const char* why = nullptr;
    if (infr_container_open(&container, bytes, byte_len, &why) == INFR_OK) {
        infr_container_section section{};
        if (infr_container_find_section(&container, INFR_SECTION_GRAPH, &section) != INFR_OK) {
            return INFR_ERR_UNSUPPORTED;
        }
        graph = section.data;
        graph_len = section.size;
    }

    if ((graph == nullptr) || (graph_len < kHeaderSize) || (memcmp(graph, kMagic, sizeof(kMagic)) != 0)) {
        return INFR_ERR_UNSUPPORTED;
    }

    const uint32_t version = read_u32(graph + 8U);
    const uint32_t node_count = read_u32(graph + 12U);
    const uint32_t slot_count = read_u32(graph + 16U);
    if ((version < 2U) || (version > 6U)) {
        return INFR_ERR_UNSUPPORTED;
    }

    /* Every record is a fixed size, so the declared counts have to fit in the section exactly
     * before anything is walked. Checking the whole extent here is what lets the per-record
     * readers below trust their own offsets.
     *
     * 每条记录都是定长，所以声明出来的条数必须在段内**恰好**放得下。在这里一次核对总长度，
     * 下面的逐条读取才敢相信自己的偏移。 */
    uint32_t node_size = kNodeSizeV2;
    if (version == 4U) {
        node_size = kNodeSizeV4;
    } else if (version == 5U) {
        node_size = kNodeSizeV5;
    } else if (version == 6U) {
        node_size = kNodeSizeV6;
    }

    uint64_t extent = kHeaderSize;
    extent += static_cast<uint64_t>(node_count) * node_size;
    for (uint32_t i = 0U; i < slot_count; ++i) {
        /* Slot headers are not fixed enough to skip without walking: each one is followed by its
         * own payload and possibly a per-channel table. The walk below validates as it goes.
         * 槽头不能靠定长跳过：每条后面跟着自己的载荷、可能还有逐通道表。下面的遍历边走边校验。 */
        if (extent + kSlotHeaderV2 > graph_len) {
            return INFR_ERR_UNSUPPORTED;
        }
        const uint8_t* at = graph + extent;
        const uint32_t byte_len = read_u32(at + 40U);
        uint32_t header = kSlotHeaderV2;
        uint32_t channels = 0U;
        if (version >= 3U) {
            header = kSlotHeaderV3;
            channels = read_u32(at + 56U);
        }
        extent += header + byte_len + (static_cast<uint64_t>(channels) * 4U);
    }
    if (extent != graph_len) {
        return INFR_ERR_UNSUPPORTED;
    }

    out->graph = graph;
    out->graph_len = graph_len;
    out->version = version;
    out->node_count = node_count;
    out->slot_count = slot_count;
    out->ready = 1U;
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
    uint32_t node_size = kNodeSizeV2;
    if (blob->version == 4U) {
        node_size = kNodeSizeV4;
    } else if (blob->version == 5U) {
        node_size = kNodeSizeV5;
    } else if (blob->version == 6U) {
        node_size = kNodeSizeV6;
    }
    uint64_t at = kHeaderSize + (static_cast<uint64_t>(blob->node_count) * node_size);
    for (uint32_t i = 0U; i < index; ++i) {
        const uint8_t* slot_at = blob->graph + at;
        const uint32_t byte_len = read_u32(slot_at + 40U);
        const uint32_t header = blob->version >= 3U ? kSlotHeaderV3 : kSlotHeaderV2;
        uint32_t channels = 0U;
        if (blob->version >= 3U) {
            channels = read_u32(slot_at + 56U);
        }
        at += header + byte_len + (static_cast<uint64_t>(channels) * 4U);
    }

    const uint8_t* slot_at = blob->graph + at;
    memset(out, 0, sizeof(*out));
    memcpy(out->name, slot_at, 15U);
    out->name[15] = '\0';

    const uint32_t stored = read_u32(slot_at + 16U);
    out->rank = read_u32(slot_at + 20U);
    if ((out->rank > INFR_BLOB_MAX_DIMS) || (stored == 0U) || (stored > 3U)) {
        return INFR_ERR_UNSUPPORTED;
    }
    out->dtype = kDtypes[stored - 1U].mapped;
    const uint32_t width = kDtypes[stored - 1U].width;
    for (uint32_t axis = 0U; axis < INFR_BLOB_MAX_DIMS; ++axis) {
        out->dims[axis] = read_u32(slot_at + 24U + (axis * 4U));
    }
    out->byte_len = read_u32(slot_at + 40U);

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

    const uint32_t header = blob->version >= 3U ? kSlotHeaderV3 : kSlotHeaderV2;
    out->payload = slot_at + header;
    if (blob->version >= 3U) {
        const uint32_t kind = slot_at[44U];
        out->flags = slot_at[45U];
        float tensor_scale = 0.0F;
        memcpy(&tensor_scale, slot_at + 48U, sizeof(tensor_scale));
        out->scale = tensor_scale;
        out->zero_point = static_cast<int32_t>(read_u32(slot_at + 52U));
        out->channel_count = read_u32(slot_at + 56U);
        out->channel_scales =
            out->channel_count == 0U ? nullptr : reinterpret_cast<const float*>(slot_at + header + out->byte_len);
        switch (kind) {
        case 0U:
            out->quant_kind = INFR_QUANT_NONE;
            break;
        case 1U:
            out->quant_kind = INFR_QUANT_PER_TENSOR;
            break;
        case 2U:
            out->quant_kind = INFR_QUANT_PER_CHANNEL;
            break;
        /* Grouped scales over a **packed** payload. The record carries no group
         * size on purpose: the group count is the length of the scale table, which
         * is a slot of its own, so the size is the quotient of two extents that are
         * both checked -- a second copy in the record would be a number that could
         * disagree with them.
         *
         * **打包**载荷上的逐组 scale。记录刻意不带组大小：组数就是 scale 表的长度，而
         * 那是它自己的槽，于是组大小是两个都已被检查的范围的商——在记录里再放一份，就是
         * 一个可以与它们不一致的数。 */
        case 3U:
            out->quant_kind = INFR_QUANT_PER_GROUP;
            break;
        default:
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
    uint32_t node_size = kNodeSizeV2;
    uint32_t ref_max = kRefMax;
    if (blob->version == 4U) {
        node_size = kNodeSizeV4;
    } else if (blob->version == 5U) {
        node_size = kNodeSizeV5;
        ref_max = kRefMaxV5;
    } else if (blob->version == 6U) {
        /* v6 is v5 plus two words, so the reference limit is v5's sixteen -- not v2's ten. Sizing
         * only the version check and leaving 6 out is what made every offset in a v6 image wrong.
         *
         * v6 就是 v5 多两个词，所以引用上限是 v5 的十六——不是 v2 的十。只写版本检查、把 6 落下，
         * 正是 v6 映像里每个偏移都错的原因。 */
        node_size = kNodeSizeV6;
        ref_max = kRefMaxV5;
    }
    const uint8_t* at = blob->graph + kHeaderSize + (static_cast<uint64_t>(index) * node_size);
    memset(out, 0, sizeof(*out));
    out->op = op_name(at[0]);
    out->act = act_name(at[1]);
    if ((out->op == nullptr) || (out->act == nullptr)) {
        return INFR_ERR_UNSUPPORTED;
    }

    if (blob->version >= 4U) {
        const uint32_t in_count = at[2];
        const uint32_t out_count = at[3];
        if ((in_count + out_count) > ref_max) {
            return INFR_ERR_UNSUPPORTED;
        }
        out->input_count = in_count;
        out->output_count = out_count;
        for (uint32_t i = 0U; i < in_count; ++i) {
            out->inputs[i] = read_u32(at + 4U + (i * 4U));
        }
        for (uint32_t i = 0U; i < out_count; ++i) {
            out->outputs[i] = read_u32(at + 4U + ((in_count + i) * 4U));
        }
        for (uint32_t i = 0U; i < 4U; ++i) {
            out->params[i] = read_u32(at + 4U + (ref_max * 4U) + (i * 4U));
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
        const uint32_t in_ref = read_u32(at + 4U);
        const uint32_t out_ref = read_u32(at + 8U);
        const uint32_t w_ref = read_u32(at + 12U);
        const uint32_t b_ref = read_u32(at + 16U);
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
            out->params[i] = read_u32(at + 20U + (i * 4U));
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
    if (blob->version >= 6U) {
        out->dilation_h = read_u32(at + 84U);
        out->dilation_w = read_u32(at + 88U);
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

infr_status infr_blob_graph_to_runtime(const infr_blob_graph* blob, infr_graph_slot* slots, infr_graph_node* nodes,
                                       uint32_t* refs, uint32_t refs_capacity) {
    if ((blob == nullptr) || (slots == nullptr) || (nodes == nullptr) || (refs == nullptr) || (blob->ready == 0U)) {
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
        memset(&slots[i], 0, sizeof(slots[i]));
        uint32_t elem_count = 1U;
        for (uint32_t axis = 0U; axis < slot.rank; ++axis) {
            elem_count *= slot.dims[axis];
            slots[i].shape.dims[axis] = slot.dims[axis];
        }
        slots[i].shape.rank = static_cast<uint8_t>(slot.rank);
        slots[i].shape.elem_count = elem_count;
        slots[i].elem_count = elem_count;
        if (slot.rank >= 2U) {
            slots[i].rows = slot.dims[0];
            slots[i].cols = slot.dims[1];
        }
        slots[i].is_parameter = slot.byte_len == 0U ? 0U : 1U;
        slots[i].dtype = slot.dtype;
        slots[i].quant.kind = slot.quant_kind;
        slots[i].quant.scale = slot.scale;
        slots[i].quant.zero_point = slot.zero_point;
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

int32_t infr_blob_graph_constants(const infr_blob_graph* blob, infr_graph* graph) {
    if ((blob == nullptr) || (graph == nullptr) || (blob->ready == 0U)) {
        return static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT);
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
        void* destination = infr_graph_slot_data(graph, i);
        if (destination == nullptr) {
            return static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT);
        }
        memcpy(destination, slot.payload, slot.byte_len);
        copied += 1;
    }
    return copied;
}

} /* extern "C" */
