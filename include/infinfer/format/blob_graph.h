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
 * @since 0.1.0
 *
 * @note [en] This header is the answer to "the library can execute a graph but cannot read its own
 *            file". Before it existed the only decoder lived in the QA tree
 *            (`.github/project/qa/kat/blob_graph.c`), which meant a consumer holding a `.onnx` had
 *            to vendor test infrastructure to get started -- and, worse, that "can the library read
 *            what the library writes" was a question the QA tree answered about itself, where a
 *            writer and a reader are free to share the same misunderstanding.
 * @note [zh] 这个头文件回答的是"库能执行图、却读不了自己的文件"。在它之前唯一的解码器住在 QA
 *           树里（`.github/project/qa/kat/blob_graph.c`），于是拿着 `.onnx` 的消费者必须把测试
 *           设施搬进自己项目才能开始；更糟的是，"库能不能读自己写的东西"由 QA 树自证——写器和读器
 *           可以共享同一个误解。
 *
 * @note [en] **What this does not do.** Decoding gives you records; it does not put the constants
 *            where the executor wants them. `infr_graph_slot` carries no data pointer: every slot's
 *            storage is allocated by `infr_graph_init` from the legs, and a caller fills it through
 *            `infr_graph_slot_data`. So a decoded blob is run by copying each payload into the slot
 *            it belongs to -- which costs RAM equal to the parameters. Reading them in place is a
 *            separate change, tracked rather than pretended.
 * @note [zh] **它不做什么。** 解码只交给你记录，不把常量放到执行器要的位置。`infr_graph_slot` 没有
 *           数据指针：每个槽的存储都由 `infr_graph_init` 从腿上分配，调用方通过
 *           `infr_graph_slot_data` 填。所以跑一个解出来的 blob 要把每份载荷拷进它自己的槽——代价
 *           是等于参数量的 RAM。原地读是另一件事，记在账上而不是假装做了。
 */

/**
 * @brief [en] Most dims a slot may carry, and most operands a node may reference.
 * @brief [zh] 槽最多几维，节点最多引用几个操作数。
 * @since 0.1.0
 */
typedef enum infr_blob_limits { INFR_BLOB_MAX_DIMS = 4, INFR_BLOB_MAX_REFS = 16 } infr_blob_limits;

/**
 * @brief [en] One slot record, pointing into the image it was decoded from.
 * @brief [zh] 一条槽记录，指向它被解出来的那份映像。
 * @since 0.1.0
 *
 * @note [en] `payload` and `channel_scales` are **borrowed**: they are pointers into the caller's
 *            image, valid exactly as long as that image is. Nothing here copies.
 * @note [zh] `payload` 与 `channel_scales` 都是**借来的**：它们指向调用方的映像，映像活着就有效。
 *           这里没有任何拷贝。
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
     * @brief [en] The flags byte, v3 and later. Bit 0 is a buffer the graph keeps across calls.
     * @brief [zh] 标志字节，v3 起。位 0 表示图跨调用保留的缓冲。
     */
    uint8_t flags;
} infr_blob_slot;

/**
 * @brief [en] One node record, with operands already translated to slot ids.
 * @brief [zh] 一条节点记录，操作数已翻译成槽编号。
 * @since 0.1.0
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
} infr_blob_graph;

/**
 * @brief [en] Find the graph inside an `.infr` container and validate its header.
 * @brief [zh] 在 `.infr` 容器里找到图并校验其头。
 * @since 0.1.0
 *
 * @note [en] Both shapes are accepted: a container (what `.infr` files are) and a bare graph image
 *            (what the ONNX importer writes before it is wrapped). Telling them apart is a magic
 *            comparison, not a guess.
 * @note [zh] 两种形态都接受：容器（`.infr` 就是）与裸图映像（ONNX 导入器包容器之前写的东西）。
 *           区分靠魔数比较，不靠猜。
 */
infr_status infr_blob_graph_open(const void *bytes, uint32_t byte_len, infr_blob_graph *out);

/**
 * @brief [en] Read one slot record by index.
 * @brief [zh] 按编号读一条槽记录。
 * @since 0.1.0
 */
infr_status infr_blob_graph_slot(const infr_blob_graph *blob, uint32_t index, infr_blob_slot *out);

/**
 * @brief [en] Read one node record by index.
 * @brief [zh] 按编号读一条节点记录。
 * @since 0.1.0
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
 */
infr_status infr_blob_graph_slot_index(const infr_blob_graph *blob, const char *name, uint32_t *index);

/**
 * @brief [en] Decode the whole graph straight into the two arrays `infr_graph_init` wants.
 * @brief [zh] 把整张图直接解成 `infr_graph_init` 要的那两个数组。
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
 * @note [en] The slots come back with `dtype` and `quant` filled and **no data**: `infr_graph_init`
 *            allocates each slot's storage, and the caller copies the payloads in through
 *            `infr_graph_slot_data`. `infr_blob_graph_constants` is the loop that does it.
 * @note [zh] 交回的槽带 `dtype` 与 `quant`，但**没有数据**：每个槽的存储由 `infr_graph_init`
 *           分配，调用方通过 `infr_graph_slot_data` 把载荷拷进去。`infr_blob_graph_constants`
 *           就是做这件事的那个循环。
 */
infr_status infr_blob_graph_to_runtime(const infr_blob_graph *blob, infr_graph_slot *slots, infr_graph_node *nodes,
                                       uint32_t *refs, uint32_t refs_capacity);

/**
 * @brief [en] How many operand ids the whole graph needs, i.e. the scratch size.
 * @brief [zh] 整张图需要多少个操作数编号，也就是暂存区大小。
 * @since 0.1.0
 */
uint32_t infr_blob_graph_ref_capacity(const infr_blob_graph *blob);

/**
 * @brief [en] Copy every constant payload into the slots an initialised graph owns.
 * @brief [zh] 把每份常量载荷拷进已初始化图自己的槽里。
 * @since 0.1.0
 *
 * @return the number of constant slots copied, or a negative `infr_status` on failure.
 *
 * @note [en] This is the step that costs RAM, and it is a separate call rather than something
 *            hidden inside `infr_graph_init` so that the cost is visible in the caller's code.
 * @note [zh] 这就是花 RAM 的那一步，而且它被做成单独一次调用、而不是藏进 `infr_graph_init`
 *           里，为的是让这份代价在调用方代码里看得见。
 */
int32_t infr_blob_graph_constants(const infr_blob_graph *blob, infr_graph *graph);

#ifdef __cplusplus
} /* extern "C" */
#endif
