// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/format/container.h>
#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/graph_exec.h>
// Conan::ImportEnd

// C linkage, because this header is included from C and from the C++ core.
// 见 kernel.h 的说明：头文件自带保护，树内与装机两种消费方式一致。
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * @ingroup group_format
 * @file
 * @brief [en] Read the graph out of an `.infr` image: container, node records, slot records.
 * @brief [zh] 从 `.infr` 映像里读出图：容器、节点记录、槽记录。
 * @note [en] Claim `case-k2-blob-graph` (L2), pinned by `k2_conv_micro` (KAT chain `k2`).
 * @note [zh] 主张 `case-k2-blob-graph`（L2），由 `k2_conv_micro`（KAT 链 `k2`）钉住。
 * @since 0.1.0
 *
 * @note [en] This header is the answer to "the library can execute a graph but cannot read its own
 *            file". Before it existed the only decoder lived in the QA tree
 *            (`.github/project/qa/kat/blob_graph.c`), which meant a consumer holding a `.onnx` had
 *            to vendor test infrastructure to get started -- and, worse, that "can the library read
 *            what the library writes" was a question the QA tree answered about itself, where a
 *            writer and a reader are free to share the same misunderstanding.
 * @note [zh] 这个头文件回答的是"库能执行图、却读不了自己的文件"。在它之前唯一的解码器住在 QA
 *           树里（ `.github/project/qa/kat/blob_graph.c` ），于是拿着 `.onnx` 的消费者必须把测试
 *           设施搬进自己项目才能开始；更糟的是，"库能不能读自己写的东西"由 QA 树自证——写器和读器
 *           可以共享同一个误解。
 *
 * @note [en] **How a decoded image becomes a runnable graph.** Decoding gives records only;
 *            `infr_blob_graph_plan` and `infr_blob_graph_build` translate them into the slot and
 *            node tables `infr_graph_init` takes, lowering fused activations into kernel chains
 *            and copying any per-channel scale tables into the caller's parameter buffer, and
 *            `infr_blob_graph_constants` copies every payload into the storage `infr_graph_init`
 *            allocated. `infr_graph_slot` carries no data pointer, so that copy costs RAM equal
 *            to the parameters; reading them in place is a separate change, tracked rather than
 *            pretended.
 * @note [zh] **解出来的映像怎么变成可运行的图。** 解码只给记录；`infr_blob_graph_plan` 与
 *           `infr_blob_graph_build` 把它们翻译成 `infr_graph_init` 要的槽表与节点表，把融合激活
 *           降级成内核链、把逐通道 scale 表拷进调用方的参数缓冲，`infr_blob_graph_constants` 再把
 *           每份载荷拷进 `infr_graph_init` 分配的存储。`infr_graph_slot` 不带数据指针，所以这份
 *           拷贝的代价等于参数量；原地读是另一件事，记在账上而不是假装做了。
 */

/**
 * @brief [en] Most dims a slot may carry, and most operands a node may reference.
 * @brief [zh] 槽最多几维，节点最多引用几个操作数。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_blob_limits { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                                INFR_BLOB_MAX_DIMS = 4,
                                INFR_BLOB_MAX_REFS = 16
} infr_blob_limits;

/**
 * @brief [en] One slot record, pointing into the image it was decoded from.
 * @brief [zh] 一条槽记录，指向它被解出来的那份映像。
 * @since 0.1.0
 *
 * @note [en] `payload` and `channel_scales` are **borrowed**: they are pointers into the caller's
 *            image, valid exactly as long as that image is. Nothing here copies.
 * @note [zh] `payload` 与 `channel_scales` 都是**借来的**：它们指向调用方的映像，映像活着就有效。
 *           这里没有任何拷贝。
 * @exporter
 */
typedef struct infr_blob_slot {
    /**
     * @brief [en] The slot's short name, NUL-terminated, at most 15 characters.
     * @brief [zh] 槽的短名，以 NUL 结尾，最长 15 个字符。
     */
    char name[16];
    /**
     * @brief [en] The stored element type, translated to this library's `infr_dtype`.
     * @brief [zh] 存储的元素类型，已翻译成本库的 `infr_dtype`。
     */
    infr_dtype dtype;
    /**
     * @brief [en] Rank 0..4; `dims` is written out to `INFR_BLOB_MAX_DIMS` entries.
     * @brief [zh] 0..4 维；`dims` 写出到 `INFR_BLOB_MAX_DIMS` 项。
     */
    uint32_t rank;
    uint32_t dims[INFR_BLOB_MAX_DIMS];
    /**
     * @brief [en] Payload bytes. Zero means a runtime buffer the graph itself writes.
     * @brief [zh] 载荷字节数。0 表示这是图自己写的运行期缓冲。
     */
    uint32_t byte_len;
    /**
     * @brief [en] First payload byte inside the image, or null for a runtime buffer.
     * @brief [zh] 载荷在映像内的首字节；运行期缓冲为 null。
     */
    const uint8_t *payload;
    /**
     * @brief [en] The quantisation record as the file spells it.
     * @brief [zh] 量化记录，按文件里的写法。
     */
    infr_quant_kind quant_kind;
    float scale;
    int32_t zero_point;
    /**
     * @brief [en] Per-channel scales, one per outermost-axis entry; null when the kind is not
     *        `INFR_QUANT_CHANNEL`. Borrowed from the image.
     * @brief [zh] 逐通道 scale，最外层轴每项一个；kind 不是 `INFR_QUANT_CHANNEL` 时为 null。借自
     *       映像。
     */
    uint32_t channel_count;
    const float *channel_scales;
    /**
     * @brief [en] The raw flags byte, v3 and later.
     * @brief [zh] 标志字节原值，v3 起。
     * @note [en] The named bits below are the decoded view of this byte; the raw
     *            byte stays so a caller can preserve unknown future flags.
     * @note [zh] 下面的具名位是这个字节的解码视图；保留原值，供调用方保留未来未知标志。
     */
    uint8_t flags;
    /**
     * @brief [en] Nonzero when bit 0 is set: the graph keeps this buffer across calls.
     * @brief [zh] 非零表示第 0 位置位：该缓冲区由图跨调用保留。
     */
    uint8_t persistent;
    /**
     * @brief [en] Nonzero when bit 1 is set: the payload is already in `K_MAJOR_TILE4` order.
     * @brief [zh] 非零表示第 1 位置位：载荷已经是 `K_MAJOR_TILE4` 顺序。
     */
    uint8_t weight_layout;
} infr_blob_slot;

/**
 * @brief [en] One node record, with operands already translated to slot ids.
 * @brief [zh] 一条节点记录，操作数已翻译成槽编号。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_blob_node {
    /**
     * @brief [en] The kernel name this library registers (`conv2d`, `fc`, ...); points at a
     *        static string, never at the image.
     * @brief [zh] 本库注册的内核名（`conv2d`、`fc` ……）；指向静态字符串，不指向映像。
     */
    const char *op;
    /**
     * @brief [en] The fused activation's name (`none` when the node fuses nothing).
     * @brief [zh] 融合激活的名字（不融时为 `none`）。
     */
    const char *act;
    /**
     * @brief [en] Slot ids, written out to `INFR_BLOB_MAX_REFS` entries so a caller can point
     *        `infr_graph_node` straight at them.
     * @brief [zh] 槽编号，写出到 `INFR_BLOB_MAX_REFS` 项，调用方可以直接让 `infr_graph_node`
     *       指向它们。
     */
    uint32_t inputs[INFR_BLOB_MAX_REFS];
    uint32_t input_count;
    uint32_t outputs[INFR_BLOB_MAX_REFS];
    uint32_t output_count;
    /**
     * @brief [en] Up to four operator parameters, as the file stores them.
     * @brief [zh] 最多四个算子参数，按文件里的存法。
     */
    uint32_t params[4];
    /**
     * @brief [en] The two words v6 appends: a convolution's dilation. `1` for every image written
     *        before v6, which is what the reader fills in -- not `0`, because a zero dilation
     *        would tell the gather that a filter reads one element.
     *
     * A v6 image could be *written* from the day the importer learned `dilations`; what kept the
     * operator out of reach was this reader: `infr_blob_graph_node` sized versions 4 and 5 and
     * let 6 fall through to the 36-byte v2 record, so every offset in a v6 image was wrong.
     * @brief [zh] v6 追加的两个词：卷积的扩张。v6 之前的映像都是 `1`——读取器填的就是 `1`，不是
     *        `0`，因为扩张为零等于告诉采集“滤波器只读一个元素”。
     *
     * v6 映像从导入器学会 `dilations` 那天起就**写得出来**；让算子够不着的正是这个读取器：
     * `infr_blob_graph_node` 只为版本 4 和 5 算了记录尺寸，让 6 落回 36 字节的 v2 记录，于是
     * v6 映像里的每一个偏移都是错的。
     * @since 0.1.0
     */
    uint32_t dilation_h;
    uint32_t dilation_w;
} infr_blob_node;

/**
 * @brief [en] What a decoded image holds. Counts only; records are read one at a time.
 * @brief [zh] 解出来的映像里有什么。只有计数；记录按条读。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_blob_graph {
    /**
     * @brief [en] The graph section's bytes inside the caller's image; borrowed.
     * @brief [zh] 图段在调用方映像内的字节；借来的。
     */
    const uint8_t *graph;
    uint32_t graph_len;
    uint32_t version;
    uint32_t node_count;
    uint32_t slot_count;
    /**
     * @brief [en] `1` once `infr_blob_graph_open` has validated the header.
     * @brief [zh] `infr_blob_graph_open` 校验过头文件之后为 `1`。
     */
    uint8_t ready;
    /**
     * @brief [en] The original bytes passed to `infr_blob_graph_open`; borrowed. Equal to
     *        `graph` for a bare graph and the container start for a `.infr` image.
     * @brief [zh] 传给 `infr_blob_graph_open` 的原始字节；借来的。裸图时与 `graph` 相同，
     *        `.infr` 映像时指向容器起点。
     */
    const uint8_t *image;
    /**
     * @brief [en] Byte length of `image`.
     * @brief [zh] `image` 的字节长度。
     */
    uint32_t image_len;
    /**
     * @brief [en] Nonzero when `image` is an `.infr` container rather than a bare graph.
     * @brief [zh] 非零表示 `image` 是 `.infr` 容器而不是裸图。
     */
    uint8_t container;
} infr_blob_graph;

/**
 * @brief [en] What a runnable graph built from a decoded image needs: table extents, operand ids,
 *        parameter bytes and both leg floors.
 * @brief [zh] 从解出来的映像搭一张可运行图所需的规模：表项数、操作数编号数、参数字节数与两条腿的
 *        下界。
 * @since 0.1.0
 *
 * @note [en] `slot_count` and `node_count` can exceed the image's own counts. A fused activation
 *            is an attribute on its producer in the file, while `infr_graph_node` names kernels
 *            and has no activation field: the producer is redirected to a scratch slot and a chain
 *            of kernels writes the slot the image named. The tables are laid out in record order,
 *            so the same image always translates to the same slots, nodes and bytes.
 * @note [zh] `slot_count` 与 `node_count` 可以超过映像自己的计数。融合激活在文件里是产出者身上的
 *           属性，而 `infr_graph_node` 只点名内核、没有激活字段：产出者被改写到临时槽，再由一条内核
 *           链写出映像点名的槽。表按记录顺序排布，所以同一份映像总是翻译成同样的槽、节点与字节。
 *
 * @note [en] `state_bytes` and `workspace_bytes` are **floors**, not forward-time budgets. Each
 *            slot is counted at its element width, rounded up to `alignof(float)` -- the exact
 *            amount `infr_graph_init` consumes from the leg it allocates from: parameters and
 *            `persistent` runtime slots from the state leg, everything else from the workspace
 *            leg (or the activation leg in a training graph). Scratch a composed operator
 *            allocates **during** forward out of the same workspace (a convolution's im2col
 *            window, for one) is not included; a caller that knows that peak adds it, and
 *            `infr_graph_forward` answers `INFR_ERR_BUFFER_TOO_SMALL` when the leg is short at
 *            that moment.
 * @note [zh] `state_bytes` 与 `workspace_bytes` 是**下界**，不是前向预算。每个槽按元素宽度计、并向上
 *           取整到 `alignof(float)`——这正是 `infr_graph_init` 从对应腿上拿走的量：参数与
 *           `persistent` 运行期槽取自持久腿，其余取自工作区腿（训练图取自激活腿）。组合算子在前向
 *           调用中从同一工作区分配的临时空间（例如卷积的 im2col 窗口）没有计入；知道那个峰值的
 *           调用方自行加上，腿不够时 `infr_graph_forward` 会答 `INFR_ERR_BUFFER_TOO_SMALL`。
 *
 * @note [en] `param_bytes` covers both the typed per-node parameter structs and copies of any
 *            per-channel scale table the image carries. A graph slot's quantisation record points
 *            at its channel table, so the parameter buffer must stay alive with the graph.
 * @note [zh] `param_bytes` 既含每个节点的定型参数结构体，也含映像携带的逐通道 scale 表的副本。图槽的
 *           量化记录指向它的通道表，所以参数缓冲必须与图活同样久。
 * @exporter
 */
typedef struct infr_blob_plan {
    /**
     * @brief [en] Slots the translated graph uses.
     * @brief [zh] 翻译后图使用的槽数。
     */
    uint32_t slot_count;
    /**
     * @brief [en] Nodes the translated graph uses, lowering chains included.
     * @brief [zh] 翻译后图使用的节点数，含降级链。
     */
    uint32_t node_count;
    /**
     * @brief [en] Operand ids the translated nodes name, `inputs` and `outputs` together.
     * @brief [zh] 翻译后的节点点名的操作数编号总数，`inputs` 与 `outputs` 合计。
     */
    uint32_t edge_count;
    /**
     * @brief [en] Bytes `infr_blob_graph_build` writes into `params`: typed parameter blocks and
     *        per-channel scale tables, each aligned to 8.
     * @brief [zh] `infr_blob_graph_build` 写入 `params` 的字节数：定型参数块与逐通道 scale 表，各自
     *        按 8 字节对齐。
     */
    uint32_t param_bytes;
    /**
     * @brief [en] Minimum bytes for the state leg: every parameter slot and persistent runtime
     *        slot, each rounded up to `alignof(float)`.
     * @brief [zh] 持久腿的最小字节数：所有参数槽与持久运行期槽，各自向上取整到 `alignof(float)`。
     */
    uint32_t state_bytes;
    /**
     * @brief [en] Minimum bytes for the workspace (or activation) leg: every non-parameter,
     *        non-persistent slot, each rounded up to `alignof(float)`. Forward scratch is not
     *        included.
     * @brief [zh] 工作区（或激活）腿的最小字节数：所有非参数、非持久槽，各自向上取整到
     *        `alignof(float)`。前向临时空间不计入。
     */
    uint32_t workspace_bytes;
    /**
     * @brief [en] Declared v8 external-weight records; zero for bare or inline-only images.
     * @brief [zh] 声明式 v8 外部权重记录数；裸图或纯内联映像为零。
     */
    uint32_t external_count;
    /**
     * @brief [en] Total declared external-weight payload bytes; zero for bare or inline-only
     *        images.
     * @brief [zh] 声明式外部权重载荷总字节数；裸图或纯内联映像为零。
     */
    uint64_t external_bytes;
} infr_blob_plan;

/**
 * @brief [en] Version stamped into the public plan-preflight record.
 * @brief [zh] 写入公开计划预检记录的版本号。
 * @since 0.1.0
 */
#define INFR_PLAN_PREFLIGHT_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Needs-vs-caps preflight for translating a decoded image into a
 *            runnable graph.
 * @brief [zh] 把解码映像翻译成可运行图时的需求对容量预检。
 * @note [en] `plan` is filled even when the answer is `INFR_ERR_BUFFER_TOO_SMALL`,
 *            so a caller can report the exact slot and node deficit instead of only
 *            learning that the image is too large.
 * @note [zh] 即使答案为 `INFR_ERR_BUFFER_TOO_SMALL`，`plan` 也会填好，调用方因此能报告
 *            确切的槽与节点缺口，而不是只得知映像过大。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_plan_preflight {
    /**
     * @brief [en] Size of this record in bytes; set by the preflight call.
     * @brief [zh] 本记录的字节数；由预检调用写入。
     */
    uint32_t struct_size;
    /**
     * @brief [en] Record contract version (`INFR_PLAN_PREFLIGHT_VERSION`).
     * @brief [zh] 记录契约版本（`INFR_PLAN_PREFLIGHT_VERSION`）。
     */
    uint32_t version;
    /**
     * @brief [en] Resource sizes the translated graph needs.
     * @brief [zh] 翻译后图所需的资源规模。
     */
    infr_blob_plan plan;
    /**
     * @brief [en] Slots available under the compiled profile (`INFR_GRAPH_MAX_SLOTS`).
     * @brief [zh] 编译入 profile 下可用的槽数（`INFR_GRAPH_MAX_SLOTS`）。
     */
    uint32_t available_slots;
    /**
     * @brief [en] Nodes available under the compiled profile (`INFR_GRAPH_MAX_NODES`).
     * @brief [zh] 编译入 profile 下可用的节点数（`INFR_GRAPH_MAX_NODES`）。
     */
    uint32_t available_nodes;
    /**
     * @brief [en] Slots over capacity; zero when the plan fits.
     * @brief [zh] 超出容量的槽数；计划放得下时为 0。
     */
    uint32_t deficit_slots;
    /**
     * @brief [en] Nodes over capacity; zero when the plan fits.
     * @brief [zh] 超出容量的节点数；计划放得下时为 0。
     */
    uint32_t deficit_nodes;
} infr_plan_preflight;

/**
 * @brief [en] Version stamped into `infr_plan_options` and `infr_plan_report`.
 * @brief [zh] 写入 `infr_plan_options` 与 `infr_plan_report` 的版本号。
 * @since 0.1.0
 */
#define INFR_PLAN_OPTIONS_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */
#define INFR_PLAN_REPORT_VERSION 1U  /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Plan passes selected through `infr_plan_options.pass_mask`.
 * @brief [zh] 通过 `infr_plan_options.pass_mask` 选择的计划阶段。
 * @since 0.1.0
 * @note [en] P0 is the default and always applied; P1..P4 are explicit opt-ins. P2 performs
 *       reachability DCE plus bounded atomic constant folding (F32 ReLU over constant inputs,
 *       small fixed budget); P3 records fusion decisions (the runtime has no fused activation
 *       path, so P3 keeps the lowered chain); P4 records report-only vendor/fallback decisions
 *       for the bounded F32 add/mul cell from backend capability queries (prepack/scratch bytes
 *       stay zero for this slice).
 * @note [zh] P0 是默认且始终执行；P1..P4 需显式选择。P2 执行 reachability DCE 加有界原子
 *       常量折叠（作用于常量输入的 F32 ReLU，固定小预算）；P3 记录融合决策（运行时没有融合
 *       激活路径，因此 P3 保留降级链）；P4 通过后端能力查询为有界 F32 add/mul 格记录仅报告的
 *       vendor/fallback 决策（本切片 prepack/scratch 字节保持为零）。
 * @exporter
 */
typedef enum infr_plan_pass { /* NOLINT(performance-enum-size) */
                              INFR_PLAN_PASS_P0_CANONICALIZE = 1,
                              INFR_PLAN_PASS_P1_LIVENESS_REUSE = 2,
                              INFR_PLAN_PASS_P2_DCE_FOLD = 4,
                              INFR_PLAN_PASS_P3_FUSE_DECISION = 8,
                              INFR_PLAN_PASS_P4_VENDOR = 16
} infr_plan_pass;

/**
 * @brief [en] Stable choices recorded in `infr_plan_decision.choice`.
 * @brief [zh] 写入 `infr_plan_decision.choice` 的稳定选择码。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_plan_decision_choice { /* NOLINT(performance-enum-size) */
                                         INFR_PLAN_DECISION_CHOICE_NONE = 0,
                                         INFR_PLAN_DECISION_CHOICE_KEEP_LOWERED = 1,
                                         INFR_PLAN_DECISION_CHOICE_SCALAR_FALLBACK = 2,
                                         INFR_PLAN_DECISION_CHOICE_VENDOR = 3
} infr_plan_decision_choice;

/**
 * @brief [en] How an advisory v8 `INFRPLAN` hint related to the graph-derived report.
 * @brief [zh] v8 `INFRPLAN` 提示与图推导报告之间的关系。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_plan_hint_state { /* NOLINT(performance-enum-size) */
                                    INFR_PLAN_HINT_NONE = 0,
                                    INFR_PLAN_HINT_MATCH = 1,
                                    INFR_PLAN_HINT_MISMATCH = 2
} infr_plan_hint_state;

/**
 * @brief [en] Bits in `infr_plan_report.hint_mismatch_mask`.
 * @brief [zh] `infr_plan_report.hint_mismatch_mask` 中的位。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_plan_hint_mismatch { /* NOLINT(performance-enum-size) */
                                       INFR_PLAN_HINT_MISMATCH_SLOT_COUNT = 1,
                                       INFR_PLAN_HINT_MISMATCH_NODE_COUNT = 2,
                                       INFR_PLAN_HINT_MISMATCH_WORKSPACE_BYTES = 4
} infr_plan_hint_mismatch;

/**
 * @brief [en] Caller-owned options for the Plan report entry point.
 * @brief [zh] Plan 报告入口的调用方选项。
 * @since 0.1.0
 * @note [en] A null options pointer or an all-zero record means P0 canonicalize only.
 * @note [zh] options 为空指针或全零记录时表示只执行 P0 canonicalize。
 * @exporter
 */
typedef struct infr_plan_options {
    /** @brief [en] Size of this record; zero means legacy default. @brief [zh] 本记录字节数；0 表示默认。 */
    uint32_t struct_size;
    /** @brief [en] Options contract version; zero or `INFR_PLAN_OPTIONS_VERSION`. @brief [zh] 选项契约版本；0 或 `INFR_PLAN_OPTIONS_VERSION`。 */
    uint32_t version;
    /** @brief [en] Requested pass bits. @brief [zh] 请求的阶段位。 */
    uint32_t pass_mask;
    /** @brief [en] Reserved flags; schema 1 requires zero. @brief [zh] 保留标志；schema 1 要求为零。 */
    uint32_t flags;
    /** @brief [en] Capacity of the optional decision array. @brief [zh] 可选决策数组的容量。 */
    uint32_t decision_capacity;
} infr_plan_options;

/**
 * @brief [en] Caller-owned Plan report counters; deterministic and pointer-free.
 * @brief [zh] 调用方拥有的 Plan 报告计数；确定且不含指针。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_plan_report {
    /** @brief [en] Size of this record; set by the call. @brief [zh] 本记录字节数；由调用写入。 */
    uint32_t struct_size;
    /** @brief [en] Report contract version (`INFR_PLAN_REPORT_VERSION`). @brief [zh] 报告契约版本（`INFR_PLAN_REPORT_VERSION`）。 */
    uint32_t version;
    /** @brief [en] Passes actually applied. @brief [zh] 实际应用的阶段位。 */
    uint32_t pass_mask;
    /** @brief [en] Translated slot count. @brief [zh] 翻译后的槽数。 */
    uint32_t slot_count;
    /** @brief [en] Translated node count, lowering chains included. @brief [zh] 翻译后的节点数，含降级链。 */
    uint32_t node_count;
    /** @brief [en] Operand-id entries. @brief [zh] 操作数编号项数。 */
    uint32_t edge_count;
    /** @brief [en] Inline parameter and channel-table bytes. @brief [zh] 内联参数与通道表字节数。 */
    uint32_t param_bytes;
    /** @brief [en] Declared external-weight records. @brief [zh] 声明式外部权重记录数。 */
    uint32_t external_count;
    /** @brief [en] Total declared external-weight payload bytes. @brief [zh] 声明式外部权重载荷总字节数。 */
    uint64_t external_bytes;
    /** @brief [en] Caller-owned prepacked bytes planned; zero when none. @brief [zh] 计划中的调用方预打包字节数；没有则为 0。 */
    uint32_t prepack_bytes;
    /** @brief [en] Persistent-leg floor. @brief [zh] 持久腿下界。 */
    uint32_t state_floor;
    /** @brief [en] Persistent-leg planned peak. @brief [zh] 持久腿计划峰值。 */
    uint32_t state_peak;
    /** @brief [en] Workspace/activation-leg floor. @brief [zh] 工作区/激活腿下界。 */
    uint32_t workspace_floor;
    /** @brief [en] Workspace/activation-leg planned peak. @brief [zh] 工作区/激活腿计划峰值。 */
    uint32_t workspace_peak;
    /** @brief [en] Forward scratch planned beyond the slot table; zero under P0. @brief [zh] 槽表之外计划的前向 scratch；P0 为 0。 */
    uint32_t scratch_peak;
    /** @brief [en] Slots sharing a buffer under reuse; zero under P0. @brief [zh] 复用下共享缓冲的槽数；P0 为 0。 */
    uint32_t reused_slot_count;
    /** @brief [en] View aliases preserved in the plan; zero under P0. @brief [zh] 计划中保留的视图别名数；P0 为 0。 */
    uint32_t alias_count;
    /** @brief [en] Nodes removed by P2 reachability DCE or bounded constant folding; zero under P0 or when P2 is not requested. @brief [zh] P2 reachability DCE 或有界常量折叠删除的节点数；P0 或未请求 P2 时为 0。 */
    uint32_t dropped_node_count;
    /** @brief [en] Stable decision records written. @brief [zh] 写入的稳定决策记录数。 */
    uint32_t decision_count;
    /** @brief [en] `infr_plan_hint_state` value. @brief [zh] `infr_plan_hint_state` 值。 */
    uint32_t hint_state;
    /** @brief [en] `infr_plan_hint_mismatch` mask. @brief [zh] `infr_plan_hint_mismatch` 掩码。 */
    uint32_t hint_mismatch_mask;
} infr_plan_report;

/**
 * @brief [en] One pointer-free Plan decision record.
 * @brief [zh] 一条不含指针的 Plan 决策记录。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_plan_decision {
    /** @brief [en] Pass bit that produced the decision. @brief [zh] 产生该决策的阶段位。 */
    uint32_t pass;
    /** @brief [en] Node index; the blob record index for P3 and P4 records. @brief [zh] 节点下标；P3 与 P4 记录为 blob 记录下标。 */
    uint32_t node_index;
    /** @brief [en] Stable choice code (`infr_plan_decision_choice`). @brief [zh] 稳定的选择码（`infr_plan_decision_choice`）。 */
    uint32_t choice;
    /** @brief [en] Stable detail code; zero when the choice has no detail. P4 VENDOR uses bit0 for thread-pool eligibility; fallback detail is zero. @brief [zh] 稳定的细节码；无细节时为 0。P4 VENDOR 的 bit0 表示可能使用线程池；fallback 的 detail 为 0。 */
    uint32_t detail;
} infr_plan_decision;

/**
 * @brief [en] Find the graph inside an `.infr` container and validate its header.
 * @brief [zh] 在 `.infr` 容器里找到图并校验其头。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL pointer, an image shorter than
 *         the fixed header, or a malformed plan-hint section; INFR_ERR_UNSUPPORTED when no graph
 *         section is found, the magic is wrong, the version is outside 2..8, or the record extent
 *         does not match the section.
 * @return [zh] INFR_OK；空指针或映像短于固定头部时返回 INFR_ERR_INVALID_ARGUMENT；找不到图段、
 *         魔数不对、版本不在 2..7、或记录总长与段长不符时返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 *
 * @note [en] Both shapes are accepted: a container (what `.infr` files are) and a bare graph image
 *            (what the ONNX importer writes before it is wrapped). Telling them apart is a magic
 *            comparison, not a guess. A container's advisory plan-hint section is validated when it
 *            is present: malformed/duplicate/bad-CRC hints are refused, while an absent, empty,
 *            legacy or unknown-schema hint remains advisory and does not block opening.
 * @note [zh] 两种形态都接受：容器（ `.infr` 就是）与裸图映像（ONNX 导入器包容器之前写的东西）。
 *           区分靠魔数比较，不靠猜。
 *
 * @note [en] v7 keeps v6's slot and node record shapes and appends stored dtype codes `4=F16` and
 *            `5=BF16`; v2 accepts only `F32`, v3..v6 accept codes 1..3 (`F32`, `I8`, `I32`), and a
 *            slot that claims a code its version predates is refused as unsupported rather than
 *            reinterpreted.
 * @note [zh] v7 保持 v6 的槽与节点记录形状，只追加存储 dtype 码 `4=F16` 与 `5=BF16`；v2 只接受
 *           `F32`，v3..v6 接受 1..3（`F32`、`I8`、`I32`），声称版本不支持的码的槽会按不支持拒绝
 *           而不是被重新解释。
 * @exporter
 */
infr_status infr_blob_graph_open(const void *bytes, uint32_t byte_len, infr_blob_graph *out);

/**
 * @brief [en] Read one slot record by index.
 * @brief [zh] 按编号读一条槽记录。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL pointer, an unopened graph or an
 *         index at or past `slot_count`; INFR_ERR_UNSUPPORTED for a rank or dtype/quant word the
 *         reader does not accept.
 * @return [zh] INFR_OK；空指针、未打开的图或下标不小于 `slot_count` 时返回
 *         INFR_ERR_INVALID_ARGUMENT；秩或 dtype/quant 字不被读取器接受时返回
 *         INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_blob_graph_slot(const infr_blob_graph *blob, uint32_t index, infr_blob_slot *out);

/**
 * @brief [en] Read one node record by index.
 * @brief [zh] 按编号读一条节点记录。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL pointer, an unopened graph or an
 *         index at or past `node_count`; INFR_ERR_UNSUPPORTED for an operator or activation code
 *         the reader does not know, or an operand count over the record's limit.
 * @return [zh] INFR_OK；空指针、未打开的图或下标不小于 `node_count` 时返回
 *         INFR_ERR_INVALID_ARGUMENT；算子或激活码不在读取器表里、或操作数个数超过记录上限时
 *         返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_blob_graph_node(const infr_blob_graph *blob, uint32_t index, infr_blob_node *out);

/**
 * @brief [en] A slot's index from its short name, or `INFR_ERR_UNSUPPORTED`.
 * @brief [zh] 按短名查槽编号，查不到给 `INFR_ERR_UNSUPPORTED`。
 * @since 0.1.0
 *
 * @note [en] The search is linear: a graph has tens of slots, and a hash table here would be a
 *            second thing to keep correct for no measurable gain.
 * @note [zh] 线性查找：一张图几十个槽，在这里放哈希表只是多一样要维护正确的东西，换不到可测的
 *           收益。
 * @exporter
 */
infr_status infr_blob_graph_slot_index(const infr_blob_graph *blob, const char *name, uint32_t *index);

/**
 * @brief [en] Translate a decoded image into the sizes a runnable graph needs.
 * @brief [zh] 把解出来的映像翻译成一张可运行图所需的规模。
 * @since 0.1.0
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param out [en] Receives the counts and both leg floors.
 * @param out [zh] 接收计数与两条腿的下界。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL pointer, an unopened graph or a
 *         record whose structure cannot be translated (a convolution without its filter, an
 *         activation node with more than one input or output, a per-channel quantisation record
 *         with no table); INFR_ERR_UNSUPPORTED for an image outside the translation's vocabulary
 *         -- an operator the executor has no row for (`lstm`, `nms`), the `sign_bit` activation,
 *         the per-channel form of an elementwise operator (`p[0] == 1`), or a graph larger than
 *         the executor's slot and node tables.
 * @return [zh] INFR_OK；空指针、未打开的图或结构无法翻译的记录（没有滤波器的卷积、输入或输出多于
 *         一个的激活节点、声明逐通道量化却没有表的槽）返回 INFR_ERR_INVALID_ARGUMENT；翻译覆盖不了
 *         的映像返回 INFR_ERR_UNSUPPORTED——执行器没有行的算子（`lstm`、`nms`）、`sign_bit` 激活、
 *         逐元素算子的逐通道形式（`p[0] == 1`），或超过执行器槽表与节点表上限的图。
 * @note [en] `external_count` / `external_bytes` mirror the container's declared v8
 *       external-weight table (zero for bare or inline-only images); they do not bind caller
 *       memory, so `state_bytes` remains the inline plan floor until `infr_blob_graph_bind_external`
 *       plus `infr_graph_init` skip the bound parameter slots.
 * @note [zh] `external_count` / `external_bytes` 只镜像容器声明的 v8 外部权重表（裸图或纯内联
 *       映像为零），不绑定调用方内存；因此 `state_bytes` 仍是内联计划下界，直到
 *       `infr_blob_graph_bind_external` 与 `infr_graph_init` 跳过已绑定的参数槽。
 * @exporter
 */
infr_status infr_blob_graph_plan(const infr_blob_graph *blob, infr_blob_plan *out);

/**
 * @brief [en] Number of allowed shapes in an image's bounded shape table (structure class E).
 * @brief [zh] 映像有界形状表（结构 E 类）中的允许形状个数。
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param count [en] Receives the entry count (1..`INFR_SHAPE_TABLE_MAX_ENTRIES`).
 * @param count [zh] 接收表项个数（1..`INFR_SHAPE_TABLE_MAX_ENTRIES`）。
 * @return [en] `INFR_OK` when the image carries a bounded shape table; `INFR_ERR_UNSUPPORTED` for a
 *         bare graph, a container without the `shape_table` record or an unknown schema;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null pointer or an unopened graph.
 * @return [zh] 映像携带良构有界形状表时返回 `INFR_OK`；裸图、没有 `shape_table` 记录的容器或
 *         未知 schema 返回 `INFR_ERR_UNSUPPORTED`；空指针或未打开的图返回
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] An image that carries a shape table is refused by the unbound entry points
 *            (`infr_blob_graph_plan`, `infr_blob_graph_plan_preflight`, `infr_blob_graph_plan_report`,
 *            `infr_blob_graph_build`, `infr_blob_graph_build_plan`, `infr_blob_graph_to_runtime`) with
 *            `INFR_ERR_INVALID_ARGUMENT`: the caller must name one allowed shape through
 *            `infr_blob_graph_plan_shape` and `infr_blob_graph_build_shape`. `infr_blob_graph_constants`
 *            stays usable because overrides only rename runtime slots, never payload slots.
 * @note [zh] 携带形状表的映像会被未绑定入口（`infr_blob_graph_plan`、`infr_blob_graph_plan_preflight`、
 *            `infr_blob_graph_plan_report`、`infr_blob_graph_build`、`infr_blob_graph_build_plan`、
 *            `infr_blob_graph_to_runtime`）以 `INFR_ERR_INVALID_ARGUMENT` 拒绝：调用方必须通过
 *            `infr_blob_graph_plan_shape` 与 `infr_blob_graph_build_shape` 点名一个允许形状。
 *            `infr_blob_graph_constants` 仍可用，因为覆盖只改运行期槽、从不改有载荷的槽。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_blob_graph_shape_count(const infr_blob_graph *blob, uint32_t *count);

/**
 * @brief [en] Translate a decoded image with one allowed shape bound.
 * @brief [zh] 绑定一个允许形状后翻译解码映像。
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param shape_index [en] Zero-based shape index from `infr_blob_graph_shape_count`.
 * @param shape_index [zh] 来自 `infr_blob_graph_shape_count` 的从 0 开始的形状下标。
 * @param out [en] Receives the plan for the bound shape: layout, state and workspace floors
 *            reflect the overridden slot dims.
 * @param out [zh] 接收绑定形状下的计划：布局、状态与工作区下界都反映被覆盖的槽 dim。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` when the image carries no shape table or the
 *         translation does not cover it; `INFR_ERR_INVALID_ARGUMENT` for a null pointer, an
 *         unopened graph, an out-of-range `shape_index` or a malformed translation.
 * @return [zh] `INFR_OK`；映像没有形状表或翻译覆盖不了时返回 `INFR_ERR_UNSUPPORTED`；空指针、
 *         未打开的图、越界的 `shape_index` 或畸形翻译返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] The bound shape is a fixed layout choice: the same bound plan and build always produce
 *            the same slot geometry, and nothing is allocated or cached per call.
 * @note [zh] 绑定形状是固定布局选择：同一绑定下的 plan 与 build 总是产出同一槽几何，每次
 *            调用都不分配、不缓存。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_blob_graph_plan_shape(const infr_blob_graph *blob, uint32_t shape_index, infr_blob_plan *out);

/**
 * @brief [en] Plan a decoded image and report its slot/node needs against the
 *            compiled profile capacities.
 * @brief [zh] 为解码映像做计划，并报告其槽/节点需求与编译入 profile 容量的差值。
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param out [en] Receives needs, available caps and deficits; `struct_size` may
 *            be zero or at least `sizeof(infr_plan_preflight)`.
 * @param out [zh] 接收需求、可用容量与缺口；`struct_size` 可以为 0，或者不小于
 *            `sizeof(infr_plan_preflight)`。
 * @return [en] `INFR_OK` when the translation succeeds and fits; `INFR_ERR_BUFFER_TOO_SMALL`
 *         when it succeeds but exceeds the compiled slot or node capacity (the
 *         record is still filled with exact needs and deficits);
 *         `INFR_ERR_INVALID_ARGUMENT` for a NULL pointer, unopened graph or invalid
 *         `struct_size`; otherwise the same translation status as
 *         `infr_blob_graph_plan`.
 * @return [zh] 翻译成功且放得下时返回 `INFR_OK`；翻译成功但超出编译入的槽或节点容量时返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`（记录仍填写确切需求与缺口）；空指针、未打开的图或
 *         非法 `struct_size` 返回 `INFR_ERR_INVALID_ARGUMENT`；其他翻译状态与
 *         `infr_blob_graph_plan` 相同。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_blob_graph_plan_preflight(const infr_blob_graph *blob, infr_plan_preflight *out);

/**
 * @brief [en] Run the deterministic P0 plan with optional P1/P2/P3 analysis and fill a resource
 *        report.
 * @brief [zh] 运行确定性的 P0 计划及可选 P1/P2/P3 分析并填写资源报告。
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param options [en] Optional options; null or an all-zero record means P0 only.
 * @param options [zh] 可选选项；空指针或全零记录表示只执行 P0。
 * @param report [en] Receives the deterministic report; `struct_size` may be zero or at least
 *        `sizeof(infr_plan_report)`.
 * @param report [zh] 接收确定性报告；`struct_size` 可以为 0，或者不小于
 *        `sizeof(infr_plan_report)`。
 * @param decisions [en] Optional caller array for stable decision records; at least
 *        `options->decision_capacity` entries when that capacity is nonzero.
 * @param decisions [zh] 可选的调用方决策记录数组；当 `options->decision_capacity` 非零时至少
 *        提供该数量的项。
 * @return [en] `INFR_OK` when P0 translation succeeds and fits the compiled capacities;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null report/blob, an unopened graph, a short
 *         `struct_size`, or a missing decision array for a nonzero capacity;
 *         `INFR_ERR_UNSUPPORTED` for an unknown options version/flags/pass bit or an image
 *         outside the translation's vocabulary; otherwise the same translation status as
 *         `infr_blob_graph_plan`. Malformed optional v8 external-weight or plan-hint data
 *         returns the container reader's refusal status.
 * @return [zh] P0 翻译成功且不超过编译入容量时返回 `INFR_OK`；空报告/blob、未打开的图、
 *         `struct_size` 过短或非零容量却没有决策数组时返回 `INFR_ERR_INVALID_ARGUMENT`；
 *         选项版本/标志/阶段位未知或映像超出翻译词表时返回 `INFR_ERR_UNSUPPORTED`；其他
 *         翻译状态与 `infr_blob_graph_plan` 相同。畸形的可选 v8 外部权重或 plan-hint 数据
 *         会返回容器读取器的拒绝状态。
 * @note [en] The report never trusts a v8 `INFRPLAN` hint: counts come from the graph walk and
 *       the hint is compared afterwards. External weights are reported, not bound; binding is
 *       C-02. P2 removes unreachable nodes from the reported/emitted plan (so its counts describe
 *       the post-DCE tables) and `dropped_node_count` reports the translated nodes removed,
 *       including lowered activation chains and bounded folded records. P3 writes one decision
 *       per surviving activation-bearing record into the caller array up to `decision_capacity`;
 *       P4 appends one vendor/fallback decision per surviving computation record after P3;
 *       `decision_count` reports the total and a short array is not an error.
 * @note [zh] 报告绝不信任 v8 `INFRPLAN` 提示：计数来自图遍历，提示只用于事后比对。外部权重
 *       只报告不绑定；绑定属于 C-02。P2 从报告/生成计划中移除不可达节点（因此计数描述 DCE
 *       后的表），`dropped_node_count` 报告移除的翻译节点数（含激活降级链与有界折叠记录）。P3
 *       为每个仍保留的带激活记录写入一条决策；P4 在 P3 之后为每个仍保留的计算记录追加一条
 *       vendor/fallback 决策；最多写入 `decision_capacity` 条，`decision_count` 报告总数，
 *       数组过短不是错误。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_blob_graph_plan_report(const infr_blob_graph *blob, const infr_plan_options *options,
                                        infr_plan_report *report, infr_plan_decision *decisions);

/**
 * @brief [en] Fill the two tables `infr_graph_init` wants from a decoded image: typed parameters
 *        translated and fused activations lowered into kernel chains.
 * @brief [zh] 从解出来的映像填出 `infr_graph_init` 要的两张表：定型参数翻译好、融合激活降级成内核链。
 * @since 0.1.0
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param slots [en] Caller's array, at least `infr_blob_plan.slot_count` entries.
 * @param slots [zh] 调用方的数组，至少 `infr_blob_plan.slot_count` 项。
 * @param slot_capacity [en] Entries available in `slots`.
 * @param slot_capacity [zh] `slots` 里可用的项数。
 * @param nodes [en] Caller's array, at least `infr_blob_plan.node_count` entries.
 * @param nodes [zh] 调用方的数组，至少 `infr_blob_plan.node_count` 项。
 * @param node_capacity [en] Entries available in `nodes`.
 * @param node_capacity [zh] `nodes` 里可用的项数。
 * @param edges [en] Operand-id storage, at least `infr_blob_plan.edge_count` entries; every
 *        node's `inputs` and `outputs` point into it.
 * @param edges [zh] 操作数编号存储，至少 `infr_blob_plan.edge_count` 项；每个节点的 `inputs` 与
 *        `outputs` 都指向它。
 * @param edge_capacity [en] Entries available in `edges`.
 * @param edge_capacity [zh] `edges` 里可用的项数。
 * @param params [en] Byte storage for typed parameter blocks and per-channel scale tables: at
 *        least `infr_blob_plan.param_bytes` bytes, aligned to 8; may be NULL when that is zero.
 * @param params [zh] 定型参数块与逐通道 scale 表的字节存储：至少 `infr_blob_plan.param_bytes` 字节、
 *        按 8 字节对齐；该值为零时可以是 NULL。
 * @param param_capacity [en] Bytes available in `params`.
 * @param param_capacity [zh] `params` 里可用的字节数。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL pointer where the plan needs storage,
 *         an unopened graph, a `params` buffer not aligned to 8, or a record the translation
 *         cannot express; INFR_ERR_BUFFER_TOO_SMALL when any capacity is below the plan;
 *         INFR_ERR_UNSUPPORTED for an image outside the translation's vocabulary (the same cases
 *         `infr_blob_graph_plan` refuses).
 * @return [zh] INFR_OK；计划需要存储却给了空指针、图未打开、`params` 缓冲未按 8 字节对齐，或记录
 *         无法翻译时返回 INFR_ERR_INVALID_ARGUMENT；任一容量低于计划时返回
 *         INFR_ERR_BUFFER_TOO_SMALL；映像超出翻译词表时返回 INFR_ERR_UNSUPPORTED（与
 *         `infr_blob_graph_plan` 拒绝的同一批情形）。
 *
 * @note [en] Every node's `params` and every slot's `quant.channel_scales` points into `params`,
 *            so that buffer must outlive the graph. The call order that works is
 *            `plan`, `build`, `infr_graph_init`, `infr_blob_graph_constants`, then run; the
 *            constants call must happen **before** `infr_state_seal`, because sealing freezes the
 *            leg the parameter slots live in.
 * @note [zh] 每个节点的 `params` 与每个槽的 `quant.channel_scales` 都指向 `params`，所以那块缓冲
 *            必须比图活得更久。能跑通的顺序是 `plan`、`build`、`infr_graph_init`、
 *            `infr_blob_graph_constants`，然后运行；常量拷贝必须在 `infr_state_seal` **之前**，
 *            因为封存会冻住参数槽所住的腿。
 * @exporter
 */
infr_status infr_blob_graph_build(const infr_blob_graph *blob, infr_graph_slot *slots, uint32_t slot_capacity,
                                  infr_graph_node *nodes, uint32_t node_capacity, uint32_t *edges,
                                  uint32_t edge_capacity, void *params, uint32_t param_capacity);

/**
 * @brief [en] Fill the graph tables from a decoded image with one allowed shape bound.
 * @brief [zh] 绑定一个允许形状后从解码映像填出图表。
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param shape_index [en] Zero-based shape index; out of range is refused, not clamped.
 * @param shape_index [zh] 从 0 开始的形状下标；越界被拒绝而不是钳位。
 * @param slots [en] Caller's array; built slot shapes carry the bound shape's overrides.
 * @param slots [zh] 调用方的数组；建出的槽形状带绑定形状的覆盖。
 * @param slot_capacity [en] Entries available in `slots`.
 * @param slot_capacity [zh] `slots` 里可用的项数。
 * @param nodes [en] Caller's array for the translated nodes.
 * @param nodes [zh] 调用方的数组，接收翻译后的节点。
 * @param node_capacity [en] Entries available in `nodes`.
 * @param node_capacity [zh] `nodes` 里可用的项数。
 * @param edges [en] Operand-id storage.
 * @param edges [zh] 操作数编号存储。
 * @param edge_capacity [en] Entries available in `edges`.
 * @param edge_capacity [zh] `edges` 里可用的项数。
 * @param params [en] Typed parameter storage, aligned to 8; may be NULL when the plan needs none.
 * @param params [zh] 定型参数存储，按 8 字节对齐；计划不需要时可为 NULL。
 * @param param_capacity [en] Bytes available in `params`.
 * @param param_capacity [zh] `params` 里可用的字节数。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` when the image carries no shape table or the
 *         translation does not cover it; `INFR_ERR_INVALID_ARGUMENT` for a null pointer, an
 *         unopened graph, an out-of-range shape index, misaligned `params` or an inconsistency;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when a capacity is below the bound plan.
 * @return [zh] `INFR_OK`；映像没有形状表或翻译覆盖不了时返回 `INFR_ERR_UNSUPPORTED`；空指针、
 *         未打开的图、越界形状下标、`params` 未对齐或翻译不一致返回
 *         `INFR_ERR_INVALID_ARGUMENT`；容量低于绑定计划时返回 `INFR_ERR_BUFFER_TOO_SMALL`。
 * @note [en] The bound plan is computed first, so a caller that sizes the tables from
 *            `infr_blob_graph_plan_shape` and then calls this entry point with `shape_index` sees the
 *            same layout; a shape index outside the table is refused before any table is written.
 * @note [zh] 先算绑定计划，所以先用 `infr_blob_graph_plan_shape` 定表尺寸、再用同一
 *            `shape_index` 调本入口的调用方看到同一布局；表外形状下标在写任何表之前就被拒绝。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_blob_graph_build_shape(const infr_blob_graph *blob, uint32_t shape_index, infr_graph_slot *slots,
                                        uint32_t slot_capacity, infr_graph_node *nodes, uint32_t node_capacity,
                                        uint32_t *edges, uint32_t edge_capacity, void *params, uint32_t param_capacity);

/**
 * @brief [en] Fill the graph tables using the optional Plan passes.
 * @brief [zh] 按可选 Plan 阶段填充图表。
 * @since 0.1.0
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param options [en] Optional options; null or an all-zero record means P0 canonicalize only;
 *        `decision_capacity` is ignored because this entry point writes no decision records.
 * @param options [zh] 可选选项；空指针或全零记录表示只执行 P0 canonicalize；此入口不写决策记录，
 *        因此忽略 `decision_capacity`。
 * @param slots [en] Caller's array, at least the report's `slot_count` entries.
 * @param slots [zh] 调用方的数组，至少报告中的 `slot_count` 项。
 * @param slot_capacity [en] Entries available in `slots`.
 * @param slot_capacity [zh] `slots` 里可用的项数。
 * @param nodes [en] Caller's array, at least the report's `node_count` entries.
 * @param nodes [zh] 调用方的数组，至少报告中的 `node_count` 项。
 * @param node_capacity [en] Entries available in `nodes`.
 * @param node_capacity [zh] `nodes` 里可用的项数。
 * @param edges [en] Operand-id storage, at least the report's `edge_count` entries.
 * @param edges [zh] 操作数编号存储，至少报告中的 `edge_count` 项。
 * @param edge_capacity [en] Entries available in `edges`.
 * @param edge_capacity [zh] `edges` 里可用的项数。
 * @param params [en] Typed parameter and channel-table storage, at least the report's
 *        `param_bytes` bytes and aligned to 8; may be NULL when that is zero.
 * @param params [zh] 定型参数与通道表存储，至少报告中的 `param_bytes` 字节且按 8 字节对齐；
 *        该值为零时可以是 NULL。
 * @param param_capacity [en] Bytes available in `params`.
 * @param param_capacity [zh] `params` 里可用的字节数。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null pointer where the plan needs
 *         storage, an unopened graph, misaligned `params`, or a translation inconsistency;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when a capacity is below the report; otherwise the same
 *         options/translation status as `infr_blob_graph_plan_report`.
 * @return [zh] `INFR_OK`；计划需要存储却给空指针、图未打开、`params` 未按 8 字节对齐或翻译不一致时
 *         返回 `INFR_ERR_INVALID_ARGUMENT`；容量低于报告时返回 `INFR_ERR_BUFFER_TOO_SMALL`；
 *         其余选项/翻译状态与 `infr_blob_graph_plan_report` 相同。
 * @note [en] With P0 or absent options the tables are identical to `infr_blob_graph_build`. With
 *       P2 unreachable computation records and bounded constant-ReLU records are omitted (folded
 *       output slots become parameter slots), so allocate from a P2
 *       `infr_blob_graph_plan_report` for the same options and fill constants with
 *       `infr_blob_graph_constants_plan` using those options. P1/P3/P4 do not change the table
 *       extents; P4 is report-only and records vendor/fallback decisions without changing tables.
 * @note [zh] 使用 P0 或空选项时，这些表与 `infr_blob_graph_build` 逐字节相同。使用 P2 时不可达
 *       计算记录与有界常量 ReLU 记录被省略（折叠输出槽变为参数槽），因此应按同一选项的 P2
 *       `infr_blob_graph_plan_report` 分配容量，并用同一选项的
 *       `infr_blob_graph_constants_plan` 填充常量。P1/P3/P4 不改变表规模；P4 仅报告
 *       vendor/fallback 决策而不改变表。
 * @exporter
 */
infr_status infr_blob_graph_build_plan(const infr_blob_graph *blob, const infr_plan_options *options,
                                       infr_graph_slot *slots, uint32_t slot_capacity, infr_graph_node *nodes,
                                       uint32_t node_capacity, uint32_t *edges, uint32_t edge_capacity, void *params,
                                       uint32_t param_capacity);

/**
 * @brief [en] Decode the image's slots and nodes as raw records: a transcription, not a translation.
 * @brief [zh] 把映像的槽与节点按原始记录直接解出：是誊本，不是翻译。
 * @since 0.1.0
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param slots [en] Caller's array, `slot_count` entries.
 * @param slots [zh] 调用方的数组，`slot_count` 项。
 * @param nodes [en] Caller's array, `node_count` entries.
 * @param nodes [zh] 调用方的数组，`node_count` 项。
 * @param refs [en] Scratch for every node's operand ids: at least
 *        `infr_blob_graph_ref_capacity` entries.
 * @param refs [zh] 装每个节点操作数编号的临时区：至少 `infr_blob_graph_ref_capacity` 项。
 * @param refs_capacity [en] Entries available in `refs`.
 * @param refs_capacity [zh] `refs` 里可用的项数。
 * @return INFR_OK, or `INFR_ERR_INVALID_ARGUMENT` when a capacity is short.
 *
 * @note [en] Only slot metadata and operand ids are copied. `nodes[i].params` stays NULL and
 *            `infr_graph_node` has no activation field, so an image containing an operator with
 *            typed parameters (`conv2d`, `slice`, ...) or a fused activation needs
 *            `infr_blob_graph_plan` followed by `infr_blob_graph_build`; this call is for
 *            records-only consumers and for graphs whose operators carry no parameters and fuse
 *            nothing. Per-channel scale tables are not copied either, so a slot quantised that way
 *            carries no table through this path.
 * @note [zh] 它只拷槽元数据与操作数编号。`nodes[i].params` 留空，而 `infr_graph_node` 没有激活
 *           字段，所以带定型参数算子（`conv2d`、`slice`……）或融合激活的映像要走
 *           `infr_blob_graph_plan` 与 `infr_blob_graph_build`；本调用是给只看记录的消费者和
 *           不需要参数、也不融激活的图用的。逐通道 scale 表同样不拷，因此那样量化的槽在这条路上
 *           没有通道表。
 * @exporter
 */
infr_status infr_blob_graph_to_runtime(const infr_blob_graph *blob, infr_graph_slot *slots, infr_graph_node *nodes,
                                       uint32_t *refs, uint32_t refs_capacity);

/**
 * @brief [en] How many operand ids the whole graph needs, i.e. the scratch size.
 * @brief [zh] 整张图需要多少个操作数编号，也就是暂存区大小。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_blob_graph_ref_capacity(const infr_blob_graph *blob);

/**
 * @brief [en] Copy every constant payload into the slots an initialised graph owns, including the
 *        constants a lowered activation invented.
 * @brief [zh] 把每份常量载荷拷进已初始化图自己的槽里，含激活降级自造的常量。
 * @since 0.1.0
 *
 * @return the number of constant slots filled (image payloads plus synthetic constants), or a
 *         negative `infr_status` on failure.
 *
 * @note [en] This is the step that costs RAM, and it is a separate call rather than something
 *            hidden inside `infr_graph_init` so that the cost is visible in the caller's code. A
 *            graph built by `infr_blob_graph_build` owns slots beyond `blob->slot_count` whose
 *            values come from the lowering rather than the image; this call fills both kinds. It
 *            must run **before** `infr_state_seal`, while the persist leg still accepts writes.
 *            For graphs built with P2 use `infr_blob_graph_constants_plan` with the same options.
 * @note [zh] 这就是花 RAM 的那一步，而且它被做成单独一次调用、而不是藏进 `infr_graph_init`
 *           里，为的是让这份代价在调用方代码里看得见。`infr_blob_graph_build` 搭出的图拥有
 *           超出 `blob->slot_count` 的槽，它们的值来自降级而不是映像；本调用两种都填。它必须在
 *           `infr_state_seal` **之前**运行，趁持久腿还接受写入。用 P2 建立的图应使用同一选项的
 *           `infr_blob_graph_constants_plan`。
 * @note [en] Slots bound by `infr_blob_graph_bind_external` are skipped and not counted. A blob
 *       that declares external-weight records with any unbound slot is refused rather than
 *       silently falling back to an inline copy.
 * @note [zh] 经 `infr_blob_graph_bind_external` 绑定的槽会被跳过且不计入填充数。若 blob 声明
 *       了外部权重记录但存在未绑定槽，本调用会拒绝而不是静默退回内联拷贝。
 * @exporter
 */
int32_t infr_blob_graph_constants(const infr_blob_graph *blob, infr_graph *graph);

/**
 * @brief [en] Fill constants for a graph built with `infr_blob_graph_build_plan`.
 * @brief [zh] 为 `infr_blob_graph_build_plan` 建立的图填充常量。
 * @since 0.1.0
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param options [en] Optional Plan options; null or all-zero means P0. The pass mask and
 *        validation match `infr_blob_graph_plan_report`; `decision_capacity` is ignored.
 * @param options [zh] 可选 Plan 选项；空指针或全零表示 P0。pass mask 与校验同
 *        `infr_blob_graph_plan_report`；忽略 `decision_capacity`。
 * @param graph [en] An initialised graph whose tables came from `infr_blob_graph_build_plan`
 *        with the same options.
 * @param graph [zh] 已初始化的图，其表来自同一选项的 `infr_blob_graph_build_plan`。
 * @return [en] Number of constant slots filled (image payloads, bounded folded ReLU slots and
 *         synthetic lowering constants), or a negative `infr_status` on failure.
 * @return [zh] 填充的常量槽数（映像载荷、有界折叠 ReLU 槽与降级合成常量），失败时返回负的
 *         `infr_status`。
 * @note [en] With P0 or absent options this is identical to `infr_blob_graph_constants`. Under
 *       P2 it writes the bounded folded ReLU values in record order and skips records the plan
 *       removed when filling synthetic lowering constants. Pair it with the same options used
 *       for `infr_blob_graph_build_plan`, and call it before `infr_state_seal`.
 * @note [zh] 使用 P0 或空选项时与 `infr_blob_graph_constants` 相同。P2 下按记录顺序写入有界
 *       折叠 ReLU 的值，并在填降级合成常量时跳过计划移除的记录。请与
 *       `infr_blob_graph_build_plan` 使用同一选项，并在 `infr_state_seal` 之前调用。
 * @note [en] Slots bound by `infr_blob_graph_bind_external` carry a non-null
 *       `infr_graph_slot.external_data` and are skipped (not counted as filled). If the blob
 *       declares external-weight records and any of their slots is unbound, this entry point
 *       refuses instead of silently copying the inline payload over the declaration.
 * @note [zh] 经 `infr_blob_graph_bind_external` 绑定的槽带有非空的
 *       `infr_graph_slot.external_data`，本入口跳过它们（不计入填充数）。如果 blob 声明了
 *       外部权重记录而其槽未绑定，本入口会拒绝，而不是把内联载荷悄悄拷进去。
 * @exporter
 */
int32_t infr_blob_graph_constants_plan(const infr_blob_graph *blob, const infr_plan_options *options,
                                       infr_graph *graph);

/**
 * @brief [en] Verify the image's declared external weights against caller memory and bind them
 *        to the caller's translated graph slots.
 * @brief [zh] 用调用方内存校验映像声明的外部权重，并把它们绑定到调用方翻译好的图槽上。
 * @since 0.1.0
 * @param blob [en] A graph opened by `infr_blob_graph_open`.
 * @param blob [zh] 由 `infr_blob_graph_open` 打开的图。
 * @param memory [en] Caller-owned buffer holding the declared payloads; must be non-null when
 *        at least one external-weight record is declared.
 * @param memory [zh] 持有声明载荷的调用方缓冲区；存在外部权重记录时不得为空。
 * @param memory_len [en] Byte length of `memory`.
 * @param memory_len [zh] `memory` 的字节长度。
 * @param slots [en] Caller's translated graph slot array (`infr_blob_graph_build` /
 *        `infr_blob_graph_build_plan` / `infr_blob_graph_to_runtime`); must be non-null and
 *        have at least `blob->slot_count` entries.
 * @param slots [zh] 调用方翻译出的图槽数组（`infr_blob_graph_build` /
 *        `infr_blob_graph_build_plan` / `infr_blob_graph_to_runtime`）；不得为空，且至少包含
 *        `blob->slot_count` 项。
 * @param slot_count [en] Entries available in `slots`.
 * @param slot_count [zh] `slots` 中的可用项数。
 * @return [en] `INFR_OK` when every declared record is validated and bound; an image with no
 *         external table (including a bare graph) is a no-op. `INFR_ERR_INVALID_ARGUMENT` for a
 *         null argument, an inline record naming a non-parameter slot, a payload-less record
 *         naming a slot some node writes (including graph `input`/`output` declarations), a
 *         record length that disagrees with the slot geometry, a malformed table or a CRC32
 *         mismatch; `INFR_ERR_BUFFER_TOO_SMALL` when a declared range runs past `memory_len`;
 *         `INFR_ERR_UNSUPPORTED` when a v2..v7 image carries a table, the table uses an
 *         unsupported word/flag, or a bound slot header has an unsupported dtype, rank or
 *         quantisation code.
 * @return [zh] 所有声明记录通过校验并绑定后返回 `INFR_OK`；没有外部权重表（含裸图）时为空
 *         操作。空参数、内联记录指向非参数槽、无载荷记录指向被节点写入的槽（含图
 *         `input`/`output` 声明）、记录长度与槽几何不符、表畸形或 CRC32 不匹配返回
 *         `INFR_ERR_INVALID_ARGUMENT`；声明区间越过 `memory_len` 返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`；v2..v7 映像带表、表字/标志不支持，或绑定槽头的
 *         dtype、rank、量化码不支持返回 `INFR_ERR_UNSUPPORTED`。
 * @note [en] Validation is completed for every record before any slot is modified, so a refused
 *       call leaves `slots` untouched. The binding sets `slots[slot_index].external_data` to
 *       `memory + record.offset` and marks the slot as a parameter; it never allocates or copies
 *       bytes. A slot with an inline payload must already be a parameter. A payload-less slot
 *       (`byte_len == 0`) is accepted only when no node writes it: its record `length` must equal
 *       the slot's `dims`/dtype geometry, and its bytes live only in `memory`. The bound slots
 *       must be used with `INFR_GRAPH_EVAL`: `infr_graph_init` rejects bound slots in
 *       `GRAD`/`STEP` because `infr_graph_step` writes parameter buffers in place.
 * @note [zh] 先在全部记录都通过校验之后才修改槽，因此被拒绝的调用不会改动 `slots`。绑定把
 *       `slots[slot_index].external_data` 设为 `memory + record.offset` 并把该槽标记为参数；
 *       不分配也不拷贝字节。带内联载荷的槽必须本来就是参数。无载荷槽（`byte_len == 0`）只
 *       在没有节点写它时接受：记录 `length` 必须等于该槽 `dims`/dtype 推出的几何长度，其字节
 *       只存在于 `memory` 中。绑定槽只能用于 `INFR_GRAPH_EVAL`：`infr_graph_init` 会拒绝
 *       `GRAD`/`STEP` 的绑定槽，因为 `infr_graph_step` 会原地写参数缓冲。
 * @exporter
 */
infr_status infr_blob_graph_bind_external(const infr_blob_graph *blob, const void *memory, uint64_t memory_len,
                                          infr_graph_slot *slots, uint32_t slot_count);

#ifdef __cplusplus
} /* extern "C" */
#endif
