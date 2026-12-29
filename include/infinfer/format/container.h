// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

// C linkage, because this header is included from C and from the C++ core.
// 见 kernel.h 的说明：头文件自带保护，树内与装机两种消费方式一致。
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * @ingroup group_format
 * @file container.h
 *
 * @brief [en] The v0 `.infr` container: a section table in front of the payloads, and the checks a
 *            reader performs before it hands anything out.
 * @brief [zh] v0 `.infr` 容器：载荷前面一张段表，以及读取器在交出任何东西之前做的检查。
 * @note [en] The container carries **no new graph semantics**. Its `GRAPH` section is an
 *            `INFRKAT` payload and is read by the graph reader; the container's job is to say where
 *            each section is, prove the arithmetic that leads there cannot leave the file, and hand
 *            out pointers that a caller cannot use to escape it.
 * @note [zh] 容器**不新增图语义**：它的 `GRAPH` 段就是 `INFRKAT` 载荷，由图读取器去读。容器的
 *            职责是说清每段在哪、证明"算到那里的算术不会跑出文件"，并交出调用方无法借以越界的
 *            指针。
 * @note [en] Every rule here was found by a fuzz sweep, not by review. The 2026-12-03 sweep ran
 *            1,200 single-byte container mutations and 400 graph mutations with a recalculated CRC
 *            under ASan/UBSan; ten of the graph mutations indexed a slot table with a malicious
 *            reference, and the prototype container accepted trailing bytes, overlapping sections,
 *            and a 32-bit wrap in `16 + 32 * section_count`. Each of those is a named check below,
 *            and each has a negative case in the unit test.
 * @note [zh] 这里的每条规则都来自一次 fuzz，而不是来自评审。2026-12-03 那次在 ASan/UBSan 下跑了
 *            1,200 个容器单字节变异与 400 个重算 CRC 的图变异：其中十个图变异用恶意引用索引槽表，
 *            而原型容器还接受尾随字节、重叠的段，以及 `16 + 32 * section_count` 的 32 位回绕。
 *            它们各自对应下面一条具名检查，并各有一条负例用例。
 * @note [en] Claim `case-k2-blob-graph` (L2), pinned by `k2_conv_micro` (KAT chain `k2`).
 * @note [zh] 主张 `case-k2-blob-graph`（L2），由 `k2_conv_micro`（KAT 链 `k2`）钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] Section types the v0 container defines; `flags` bit 0 marks a section required.
 * @brief [zh] v0 容器定义的段类型；`flags` 的第 0 位表示该段是必需段。
 * @note [en] Only `GRAPH` is mandatory today: the metadata, arena-budget, state and checksum
 *           sections are carried when the writer has them. Every type this reader has not been
 *           taught is **refused** (INFR_ERR_UNSUPPORTED), required or not -- skipping an unknown
 *           optional section would let a file that grew a meaning-changing section be read as a
 *           success. A new section therefore bumps the container version, which this reader
 *           refuses by version.
 * @note [zh] 今天只有 `GRAPH` 是必需的：元数据、arena 预算、状态与校验和三类段由写入方按需携带。
 *           本读取器没学过的**每一种**类型都拒绝（INFR_ERR_UNSUPPORTED），无论是否标了必需——
 *           跳过未知的可选段会让一个长出语义相关新段的文件被读成成功。所以新段必须抬容器版本，
 *           由版本检查拒绝。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_section_type { /* NOLINT(performance-enum-size): C ABI enum and the header must parse as
                                 * C99, where a fixed narrower base type cannot be written; see the note above
                                 * `infr_status` in kernel.h for the same reasoning and the same suppression. */
                                 /**
     * @brief [en] Producer, source model, licence, creation time -- TLV, not JSON.
     * @brief [zh] 生产者、源模型、许可、创建时间——TLV，不是 JSON。
     */
                                 INFR_SECTION_META = 1,
                                 /**
     * @brief [en] The `INFRKAT` payload whose version is independent of the container's.
     * @brief [zh] `INFRKAT` 载荷，其版本与容器版本相互独立。
     */
                                 INFR_SECTION_GRAPH = 2,
                                 /**
     * @brief [en] Tensor payloads. In v0 they stay inside the `GRAPH` slots, so this section is
     *            empty; v1 moves compressed payloads here, with their parameters in the same
     *            section.
     * @brief [zh] 张量载荷。v0 里它们仍在 `GRAPH` 的槽内，所以本段为空；v1 才把压缩载荷挪过来，
     *            并把压缩参数放在同一段。
     */
                                 INFR_SECTION_TENSORS = 3,
                                 /**
     * @brief [en] Arena budgets and the profile id; a hint the runtime may recompute.
     * @brief [zh] arena 预算与 profile id；运行期可以重算的提示。
     * @note [en] The section is a **hint**: a runtime that recomputes the budgets is conforming.
     * @note [zh] 本段是**提示**：重算预算的运行期同样合规。
     * @note [en] A payload whose first eight bytes are `INFRSEQ` and a NUL names the file a
     *            **sequence** model (the marker `infr_container_kind` reads). The marker is a
     *            payload convention inside an existing section rather than a new section type, so
     *            the wire layout is unchanged and a v0 reader that treats the plan as a hint ignores
     *            it exactly as before.
     * @note [zh] 载荷前八个字节为 `INFRSEQ` 加 NUL，则把文件标记为**序列**模型（这正是
     *            `infr_container_kind` 读的标记）。标记是**既有段内的载荷约定**而不是新段类型，
     *            所以 wire 布局不变，把 plan 当提示的 v0 读取器与从前一样忽略它。
     */
                                 INFR_SECTION_PLAN = 4,
                                 /**
     * @brief [en] Trainable/persistent state layout; omitted by an inference-only model.
     * @brief [zh] 可训练/持久状态布局；纯推理模型省略。
     */
                                 INFR_SECTION_STATE = 5,
                                 /**
     * @brief [en] SHA-256 over the canonical bytes; host-side provenance, not run on the target.
     * @brief [zh] 规范字节上的 SHA-256；宿主侧溯源，目标端不跑。
     */
                                 INFR_SECTION_CHECKSUM = 6
} infr_section_type;

/**
 * @brief [en] One section as the reader found it.
 * @brief [zh] 读取器找到的一段。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_container_section {
    /**
     * @brief [en] The type from the section table, verbatim (unknown types are preserved).
     * @brief [zh] 段表里的类型，原样保留（未知类型也保留）。
     */
    uint32_t type;
    /**
     * @brief [en] Flags from the section table; bit 0 means "required".
     * @brief [zh] 段表里的标志；第 0 位表示"必需"。
     */
    uint32_t flags;
    /**
     * @brief [en] Payload start inside the caller's buffer.
     * @brief [zh] 载荷在调用方缓冲区中的起点。
     */
    const uint8_t *data;
    /**
     * @brief [en] Payload length in bytes.
     * @brief [zh] 载荷字节数。
     */
    uint32_t size;
} infr_container_section;

/**
 * @brief [en] An opened container: the caller's bytes plus the one section every reader needs.
 * @brief [zh] 打开后的容器：调用方的字节，加上每个读取器都要的那一段。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_container {
    /**
     * @brief [en] The validated bytes; owned by the caller and outliving this struct.
     * @brief [zh] 已校验的字节；归调用方所有，寿命长于本结构。
     */
    const uint8_t *bytes;
    /**
     * @brief [en] Total file length, as passed to `infr_container_open`.
     * @brief [zh] 文件总长，即传给 `infr_container_open` 的长度。
     */
    uint32_t len;
    /**
     * @brief [en] Header length: the section table lies in `[16, header_size)`.
     * @brief [zh] 头部长度：段表落在 `[16, header_size)` 内。
     */
    uint32_t header_size;
    /**
     * @brief [en] Number of section table entries (`<= INFR_CONTAINER_MAX_SECTIONS`).
     * @brief [zh] 段表条目数（`<= INFR_CONTAINER_MAX_SECTIONS`）。
     */
    uint32_t section_count;
    /**
     * @brief [en] The `GRAPH` payload, after its CRC32 and its `INFRKAT` magic were checked.
     * @brief [zh] `GRAPH` 载荷，其 CRC32 与 `INFRKAT` 魔数都已校验。
     */
    const uint8_t *graph;
    /**
     * @brief [en] Length of the `GRAPH` payload in bytes.
     * @brief [zh] `GRAPH` 载荷的字节数。
     */
    uint32_t graph_len;
} infr_container;

/**
 * @brief [en] Section table entry stride in bytes: type, flags, 64-bit offset and size, CRC32.
 * @brief [zh] 段表条目步长（字节）：类型、标志、64 位偏移与长度、CRC32。
 * @since 0.1.0
 */
#define INFR_CONTAINER_SECTION_STRIDE 32U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Header length up to the section table: magic, version, flags, header size, count.
 * @brief [zh] 段表之前那截头部的长度：魔数、版本、标志、头部长度、段数。
 * @since 0.1.0
 */
#define INFR_CONTAINER_HEADER_FIXED 16U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Section count ceiling. A reader that accepts an unbounded table has to size an array
 *            from the file, which is the defect this constant exists to prevent.
 * @brief [zh] 段数上限。接受无界段表的读取器只能照文件内容给数组定尺寸，而这个常量就是为了
 *            避免那个缺陷而存在。
 * @since 0.1.0
 */
#define INFR_CONTAINER_MAX_SECTIONS 32U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Entry ceiling of a bounded shape table (structure class E, ADR-E9). The table is
 *            finite by the file's own payload, and this ceiling keeps a planner from walking an
 *            attacker-chosen number of shapes on a microcontroller.
 * @brief [zh] 有界形状表（结构 E 类，ADR-E9）的表项上限。表本身受文件载荷限制，而这个上限
 *            防止规划器在微控制器上遍历攻击者选定的任意多个形状。
 * @since 0.1.0
 */
#define INFR_SHAPE_TABLE_MAX_ENTRIES 16U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Open a v0 container and validate it end to end.
 * @brief [zh] 打开并端到端校验一个 v0 容器。
 * @param out [en] Receives the opened container; must not be null.
 * @param out [zh] 接收打开后的容器；不得为空。
 * @param bytes [en] The file bytes; must not be null.
 * @param bytes [zh] 文件字节；不得为空。
 * @param len [en] File length in bytes.
 * @param len [zh] 文件长度，字节。
 * @param why [en] Optional. Receives a static string naming the first failed check, or null on
 *                 success. Static strings, so nothing is allocated and nothing is owned.
 * @param why [zh] 可选。接收第一个未通过检查的静态说明串，成功时为 NULL。静态串，既不分配也不
 *                 持有任何东西。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null argument or a table that does not
 *         describe ranges inside the file; `INFR_ERR_UNSUPPORTED` for a magic, container version,
 *         section type or required section this reader does not implement; `INFR_ERR_BUFFER_TOO_SMALL` when the
 *         buffer ends before the sections it declares.
 * @return [zh] `INFR_OK`；空参数或段表描述的区间不在文件内时 `INFR_ERR_INVALID_ARGUMENT`；魔数、
 *         容器版本、段类型或必需段本读取器不实现时 `INFR_ERR_UNSUPPORTED`；缓冲区在其声明的段之前就
 *         结束时 `INFR_ERR_BUFFER_TOO_SMALL`。
 * @note [en] `why` exists because `infr_status` has five values and this reader has a dozen ways to
 *            refuse. A test that can only assert "it refused" cannot tell a fixed rule from a
 *            missing one; the string is the difference, and it is static so it costs nothing at
 *            run time.
 * @note [zh] `why` 的存在理由：`infr_status` 只有五个值，而本读取器有十几种拒绝方式。只能断言
 *           "它拒绝了"的用例，分不清"规则被修好了"与"规则根本没写"；这个字符串就是那份区别，
 *           而且它是静态串，运行期不花代价。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_open(infr_container *out, const void *bytes, uint32_t len, const char **why);

/**
 * @brief [en] Find a section by type.
 * @brief [zh] 按类型查找一个段。
 * @param container [en] The opened container.
 * @param container [zh] 打开后的容器。
 * @param type [en] Section type; unknown types may be looked up too.
 * @param type [zh] 段类型；未知类型也可以查。
 * @param section [en] Receives the first section of that type, or null if there is none.
 * @param section [zh] 接收该类型的第一个段；没有时写入空。
 * @return [en] `INFR_OK` when the section was found; `INFR_ERR_INVALID_ARGUMENT` for a null
 *         argument or when no section carries that type.
 * @return [zh] 找到时 `INFR_OK`；参数为空或没有该类型的段时 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Opening the container already proved the table describes ranges inside the file, so
 *            this only copies numbers; it does **not** re-check the section's CRC32. A caller that
 *            needs a section to be intact checks it, and today only `GRAPH` is checked, by
 *            `infr_container_open`.
 * @note [zh] 打开容器时已经证明段表描述的都是文件内的区间，所以这里只复制数字，**不**重算该段的
 *           CRC32。需要"这段完好"的调用方自己校验；今天只有 `GRAPH` 由 `infr_container_open`
 *           校验。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_find_section(const infr_container *container, uint32_t type,
                                        infr_container_section *section);

/**
 * @brief [en] CRC32 (IEEE 802.3, reflected, as zlib computes it) over a memory range.
 * @brief [zh] 一段内存上的 CRC32（IEEE 802.3、反射，与 zlib 一致）。
 * @param data [en] The bytes; null with a zero length is allowed.
 * @param data [zh] 字节；长度为零时允许为空。
 * @param len [en] Length in bytes.
 * @param len [zh] 长度，字节。
 * @return [en] The CRC32 of the range.
 * @return [zh] 该区间的 CRC32。
 * @note [en] Table driven on purpose: the 2026-12-03 measurement has bit-at-a-time CRC32 at
 *            **20.46%** of decode on Renode RV64 (over the 20% gate) and the table driven one at
 *            **4.09%**. The public spec must require a table or a hardware CRC32 for the same
 *            reason, or `infr_decode` fails on that target.
 * @note [zh] 刻意用查表：2026-12-03 的实测里，逐位 CRC32 在 Renode RV64 上占解码的 **20.46%**
 *           （超过 20% 的门），查表版是 **4.09%**。公共 spec 必须出于同一理由要求查表或硬件
 *            CRC32，否则 `infr_decode` 在那个目标上过不去。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_container_crc32(const void *data, uint32_t len);

/**
 * @brief [en] What kind of model a container carries, derived from which sections it holds.
 * @brief [zh] 容器携带的模型种类，由它持有哪几条段推导。
 * @note [en] The derivation follows IE's `ie_model_kind()` discipline of the same discipline IE uses: the
 *           `GRAPH` section means a graph model, a `INFR_SEQ_MARKER` payload
 *           means a sequence model, and **both together are refused** -- a file that claims two
 *           execution models has no meaning to a reader, and guessing which one wins is how a
 *           decoder runs the wrong half.
 * @note [zh] 推导遵循 IE `ie_model_kind()` 的纪律（与 IE 同一纪律）：`GRAPH` 段意味着图
 *           模型、带 `INFR_SEQ_MARKER` 标记的载荷意味着序列模型，而**两者同时存在则拒绝**——
 *           一份文件声称两种执行模型，对读取器就没有意义，而猜哪一个胜出正是把解码器跑错一半的
 *           方式。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_model_kind { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                               /**
     * @brief [en] The container carries a graph (`GRAPH` section).
     * @brief [zh] 容器携带一张图（`GRAPH` 段）。
     */
                               INFR_MODEL_KIND_GRAPH = 0,
                               /**
     * @brief [en] The container carries a sequence model (the `INFR_SEQ_MARKER` payload).
     * @brief [zh] 容器携带序列模型（带 `INFR_SEQ_MARKER` 标记的载荷）。
     */
                               INFR_MODEL_KIND_SEQUENCE = 1
} infr_model_kind;

/**
 * @brief [en] The eight payload bytes that mark a plan section as belonging to a sequence model.
 * @brief [zh] 把 plan 段标记为属于序列模型的八个载荷字节。
 * @note [en] A plan payload **shorter** than eight bytes cannot carry the marker and is read as
 *           a hint-only plan, which is what every plan written before this marker was.
 * @note [zh] 短于八个字节的 plan 载荷装不下标记，按纯提示的 plan 读——这正是本标记出现之前
 *           写下的每一个 plan 的样子。
 * @since 0.1.0
 */
#define INFR_SEQ_MARKER "INFRSEQ" /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Classify an opened container by the sections it carries.
 * @brief [zh] 按容器携带的段给它分类。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param kind [en] Receives the kind; untouched on failure.
 * @param kind [zh] 接收种类；失败时不改动。
 * @param why [en] Optional static reason, as in `infr_container_open`.
 * @param why [zh] 可选的静态理由，同 `infr_container_open`。
 * @return [en] `INFR_OK` with `kind` set; `INFR_ERR_UNSUPPORTED` when **both** the graph and the
 *         sequence marker are present ("a file cannot be two models"); `INFR_ERR_INVALID_ARGUMENT`
 *         for a null argument or a container with neither marker.
 * @return [zh] `INFR_OK` 并写好 `kind`；图与序列标记**同时存在**时 `INFR_ERR_UNSUPPORTED`
 *         （“一份文件不能是两种模型”）；空参数或两种标记都没有时 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] The `SEQUENCE` arm is not reachable through `infr_container_open` yet: v0 makes
 *           `GRAPH` mandatory, so a sequence-only file is refused as "no GRAPH section" before a
 *           caller can ask. The arm exists so the classification rule -- including "both present
 *           is invalid" -- lives in one place; P1-3b changes only which section is mandatory.
 * @note [zh] `SEQUENCE` 这一支现在还不能经 `infr_container_open` 到达：v0 把 `GRAPH` 定为必需，
 *           于是纯序列文件在调用方提问之前就被 "no GRAPH section" 拒掉。该分支存在的意义是让
 *           分类规则（包括“两者同在即非法”）只住在一处；P1-3b 只需改“哪段是必需的”。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_kind(const infr_container *container, infr_model_kind *kind, const char **why);

/**
 * @brief [en] One section as the writer should lay it out.
 * @brief [zh] 写入器要排布的一段。
 * @note [en] `data` is borrowed for the duration of `infr_container_build` and never retained, so a
 *            caller can build from a stack payload.
 * @note [zh] `data` 只在 `infr_container_build` 期间借用、绝不保留，所以调用方可以从栈上的
 *           载荷直接构建。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_container_input {
    /**
     * @brief [en] Section type from `infr_section_type`; unknown types are packed verbatim.
     * @brief [zh] `infr_section_type` 的段类型；未知类型原样打包。
     */
    uint32_t type;
    /**
     * @brief [en] Flags; bit 0 means "required".
     * @brief [zh] 标志；第 0 位表示"必需"。
     */
    uint32_t flags;
    /**
     * @brief [en] Payload bytes, or null when `size` is zero.
     * @brief [zh] 载荷字节；`size` 为零时可为空。
     */
    const void *data;
    /**
     * @brief [en] Payload length in bytes.
     * @brief [zh] 载荷字节数。
     */
    uint32_t size;
} infr_container_input;

/**
 * @brief [en] The buffer `infr_container_build` needs for these sections.
 * @brief [zh] 这些段让 `infr_container_build` 需要的缓冲区大小。
 * @param sections [en] Sections in the order they should appear.
 * @param sections [zh] 段，按希望出现的顺序。
 * @param count [en] How many; at most `INFR_CONTAINER_MAX_SECTIONS`.
 * @param count [zh] 段数；至多 `INFR_CONTAINER_MAX_SECTIONS`。
 * @return [en] The exact byte count, or 0 when the input cannot be packed (null with a non-zero
 *         count, too many sections, or a size that overflows 32 bits with its padding).
 * @return [zh] 精确字节数；输入无法打包时（非零段数配空指针、段数超上限、或长度连对齐一起
 *         溢出 32 位）返回 0。
 * @note [en] Each section starts on an 8-byte boundary and the last one ends exactly at the end of
 *            the buffer: the reader refuses trailing bytes and overlapping sections, so the writer
 *            pads **between** sections and never after the last one. Alignment is spelled out
 *            because the plan and tensor payloads are read through aligned loads on some targets.
 * @note [zh] 每段从 8 字节边界开始，最后一段正好结束在缓冲区末尾：读取器拒绝尾随字节与重叠
 *           段，所以写入器只在**段与段之间**填充，绝不在最后一段之后补。对齐写明白是因为
 *           计划段与张量段的载荷在某些目标上按对齐宽度读。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_container_required(const infr_container_input *sections, uint32_t count);

/**
 * @brief [en] Pack sections into a container that `infr_container_open` accepts.
 * @brief [zh] 把若干段打成 `infr_container_open` 能接受的容器。
 * @param out [en] The buffer to fill; owned by the caller.
 * @param out [zh] 要填的缓冲区；归调用方所有。
 * @param capacity [en] Its size in bytes; must be at least `infr_container_required(...)`.
 * @param capacity [zh] 它的字节数；必须不小于 `infr_container_required(...)`。
 * @param sections [en] Sections in the order they should appear.
 * @param sections [zh] 段，按希望出现的顺序。
 * @param count [en] How many; at most `INFR_CONTAINER_MAX_SECTIONS`.
 * @param count [zh] 段数；至多 `INFR_CONTAINER_MAX_SECTIONS`。
 * @param written [en] Receives the exact byte count; may be null.
 * @param written [zh] 接收精确字节数；可为空。
 * @param why [en] Optional refusal reason, as in `infr_container_open`.
 * @param why [zh] 可选的拒绝原因，同 `infr_container_open`。
 * @return [en] `INFR_OK` when packed; `INFR_ERR_INVALID_ARGUMENT` for a null argument or a
 *         caller field the reader would refuse (a null payload with a non-zero size);
 *         `INFR_ERR_BUFFER_TOO_SMALL` when `capacity` is short; `INFR_ERR_UNSUPPORTED` for more
 *         sections than the ceiling.
 * @return [zh] 打包成功时 `INFR_OK`；参数为空、或调用方给的域会被读取器拒绝（长度非零而载荷为
 *         空）时 `INFR_ERR_INVALID_ARGUMENT`；`capacity` 不够时 `INFR_ERR_BUFFER_TOO_SMALL`；
 *         段数超过上限时 `INFR_ERR_UNSUPPORTED`。
 * @note [en] The writer exists so the format is two-way **inside the library**: until 2026-12-09
 *            the reader was shipped and the only writer was a Python prototype in `/tmp`, which
 *            meant every `.infr` in the tree had been produced by a script that could not be tested
 *            from the C++ suite. The per-section CRC32 is computed here, so a container built by
 *            this function and then refused by `infr_container_open` is a bug in one of the two,
 *            and `container_v0.cpp` asserts exactly that round trip.
 * @note [zh] 写入器存在的理由：让格式在**库内**就是双向的。2026-12-09 之前读取器已出货，而唯一
 *           的写入器是 `/tmp` 里的 Python 原型——这意味着树里每一个 `.infr` 都由一个无法从
 *           C++ 用例里测试的脚本产生。每段 CRC32 在本地计算，所以"本函数造出的容器被
 *           `infr_container_open` 拒绝"只可能是二者之一的缺陷，`container_v0.cpp` 断言的正是
 *           这条往返。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_build(void *out, uint32_t capacity, const infr_container_input *sections, uint32_t count,
                                 uint32_t *written, const char **why);

/**
 * @brief [en] Record kinds in an `.infr` self-description META payload.
 * @brief [zh] `.infr` 自描述 META 载荷中的记录种类。
 * @note [en] The numeric values are wire constants from `src/spec/format.yml`.
 * @note [zh] 数值来自 `src/spec/format.yml`，是线格式常量。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_meta_kind { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                              /**
     * @brief [en] Producer name and version.
     * @brief [zh] 产出方名称与版本。
     */
                              INFR_META_PRODUCER = 1,
                              /**
     * @brief [en] Required operator capability.
     * @brief [zh] 必需的算子能力。
     */
                              INFR_META_REQUIRE_OP = 2,
                              /**
     * @brief [en] Required stored dtype capability.
     * @brief [zh] 必需的存储 dtype 能力。
     */
                              INFR_META_REQUIRE_DTYPE = 3,
                              /**
     * @brief [en] Required graph/format feature capability.
     * @brief [zh] 必需的图/格式特性能力。
     */
                              INFR_META_REQUIRE_FEATURE = 4,
                              /**
     * @brief [en] Required backend capability.
     * @brief [zh] 必需的后端能力。
     */
                              INFR_META_REQUIRE_BACKEND = 5,
                              /**
     * @brief [en] Optional or required extension, with an opaque payload.
     * @brief [zh] 可选或必需的扩展，携带不透明载荷。
     */
                              INFR_META_EXTENSION = 6,
                              /**
     * @brief [en] Optional opaque resource/planning hint.
     * @brief [zh] 可选的资源/规划提示，载荷不透明。
     */
                              INFR_META_HINT = 7
} infr_meta_kind;

/**
 * @brief [en] Flags on one self-description record.
 * @brief [zh] 单条自描述记录上的标志。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_meta_flags { /* NOLINT(performance-enum-size): C ABI enum, see the note above `infr_status`. */
                               /**
     * @brief [en] The record must be honoured; an unknown one is refused.
     * @brief [zh] 该记录必须被遵守；不认识的记录会被拒绝。
     */
                               INFR_META_FLAG_REQUIRED = 1
} infr_meta_flags;

/**
 * @brief [en] One parsed record from an `.infr` self-description META payload.
 * @brief [zh] 从 `.infr` 自描述 META 载荷解出的一条记录。
 * @note [en] `name` and `payload` are borrowed slices into the opened image; they
 *            are valid while that image is alive and are not NUL-terminated.
 * @note [zh] `name` 与 `payload` 是打开映像内的借来切片；映像活着时有效，且不以 NUL 结尾。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_meta_record {
    /**
     * @brief [en] Record kind (`infr_meta_kind`).
     * @brief [zh] 记录种类（`infr_meta_kind`）。
     */
    uint16_t kind;
    /**
     * @brief [en] Record flags (`infr_meta_flags`).
     * @brief [zh] 记录标志（`infr_meta_flags`）。
     */
    uint16_t flags;
    /**
     * @brief [en] Producer version or minimum capability version.
     * @brief [zh] 产出方版本或最低能力版本。
     */
    uint16_t version;
    /**
     * @brief [en] Length of `name` in bytes.
     * @brief [zh] `name` 的字节数。
     */
    uint16_t name_len;
    /**
     * @brief [en] Printable-ASCII capability/extension name.
     * @brief [zh] 可打印 ASCII 的能力/扩展名。
     */
    const char *name;
    /**
     * @brief [en] Opaque payload length in bytes.
     * @brief [zh] 不透明载荷的字节数。
     */
    uint32_t payload_len;
    /**
     * @brief [en] Opaque payload bytes, or null when the payload is empty.
     * @brief [zh] 不透明载荷字节；载荷为空时为空指针。
     */
    const uint8_t *payload;
} infr_meta_record;

/**
 * @brief [en] The first required capability an artifact asks for but this reader lacks.
 * @brief [zh] 产物要求、但本读取器缺少的第一项能力。
 * @note [en] `name` is a borrowed slice into the caller's image, matching the
 *            metadata record that named it.
 * @note [zh] `name` 是调用方映像内的借来切片，指向点名它的那条元数据记录。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_capability_gap {
    /**
     * @brief [en] Record kind that could not be satisfied.
     * @brief [zh] 无法满足的记录种类。
     */
    uint16_t kind;
    /**
     * @brief [en] Minimum version the artifact required.
     * @brief [zh] 产物要求的最低版本。
     */
    uint16_t required_version;
    /**
     * @brief [en] Highest version this reader supports (0 when unknown).
     * @brief [zh] 本读取器支持的最高版本（未知时为 0）。
     */
    uint16_t supported_version;
    /**
     * @brief [en] Length of `name` in bytes.
     * @brief [zh] `name` 的字节数。
     */
    uint32_t name_len;
    /**
     * @brief [en] Missing capability/extension name, borrowed from the image.
     * @brief [zh] 缺失的能力/扩展名，借自映像。
     */
    const char *name;
} infr_capability_gap;

/**
 * @brief [en] Number of records in an opened container's self-description.
 * @brief [zh] 打开容器中自描述记录的条数。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param count [en] Receives the record count; 0 for a container without a
 *              structured self-description (legacy opaque META bytes).
 * @param count [zh] 接收记录条数；没有结构化自描述（旧式不透明 META 字节）时为 0。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null argument or
 *         malformed metadata.
 * @return [zh] `INFR_OK`；参数为空或元数据损坏时 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_meta_count(const infr_container *container, uint32_t *count, const char **why);

/**
 * @brief [en] Read one self-description record by index.
 * @brief [zh] 按编号读一条自描述记录。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param index [en] Zero-based record index.
 * @param index [zh] 从 0 开始的记录下标。
 * @param record [en] Receives the borrowed record view.
 * @param record [zh] 接收借用的记录视图。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null argument, an
 *         out-of-range index or malformed metadata.
 * @return [zh] `INFR_OK`；参数为空、下标越界或元数据损坏时 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_meta_at(const infr_container *container, uint32_t index, infr_meta_record *record,
                                   const char **why);

/**
 * @brief [en] Decode one extension record that declares an out-of-tree dtype or
 *        packed weight format.
 * @brief [zh] 解码一条声明树外 dtype 或打包权重格式的扩展记录。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param name [en] Extension name bytes to match (not NUL-terminated).
 * @param name [zh] 要匹配的扩展名字节（不以 NUL 结尾）。
 * @param name_len [en] Length of `name` in bytes.
 * @param name_len [zh] `name` 的字节数。
 * @param out [en] Receives the decoded descriptor with copied NUL-terminated
 *            text and `struct_size` set.
 * @param out [zh] 接收解码后的描述符；文本被复制并以 NUL 结尾，且设置
 *            `struct_size`。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK` when the named extension record decodes; `INFR_ERR_UNSUPPORTED`
 *         when the extension is absent, its payload is not
 *         `INFR_EXTENSION_DESCRIPTOR_BYTES` bytes, or its declaration is malformed;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null container/name/out or an empty name.
 * @return [zh] 具名扩展记录可解码时返回 `INFR_OK`；扩展不存在、载荷不是
 *         `INFR_EXTENSION_DESCRIPTOR_BYTES` 字节或声明畸形时返回
 *         `INFR_ERR_UNSUPPORTED`；空容器/名字/输出或空名字返回
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] This only decodes the declaration. Whether a target can execute it
 *            is answered by `infr_extension_query`; unknown required extensions
 *            stay fail-closed in `infr_container_check_requirements`.
 * @note [zh] 这里只解码声明。目标能否执行由 `infr_extension_query` 回答；未知的
 *            必需扩展在 `infr_container_check_requirements` 中保持 fail-closed。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_extension_find(const infr_container *container, const char *name, uint32_t name_len,
                                          infr_extension_descriptor *out, const char **why);

/**
 * @brief [en] Flags on one external-weight table record.
 * @brief [zh] 外部权重表记录上的标志。
 * @note [en] Bit 0 mirrors `record_flag_external` in `src/spec/format.yml`; unknown bits are refused.
 * @note [zh] 第 0 位对应 `src/spec/format.yml` 的 `record_flag_external`；未知位一律拒绝。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_external_weight_flags { /* NOLINT(performance-enum-size) */
                                          /**
                                           * @brief [en] External memory is required.
                                           * @brief [zh] 需要外部内存。
                                           */
                                          INFR_EXTERNAL_WEIGHT_FLAG_REQUIRED = 1
} infr_external_weight_flags;

/**
 * @brief [en] One decoded record from the optional external-weight table in `INFR_SECTION_TENSORS`.
 * @brief [zh] 从 `INFR_SECTION_TENSORS` 中可选外部权重表解出的一条记录。
 * @note [en] `offset` and `length` are relative to a caller-owned memory buffer, not to the `.infr`
 *            file. This reader only validates and reports the declaration; binding it to a runtime
 *            slot is deferred to C-02 (ADR-E3).
 * @note [zh] `offset` 与 `length` 相对于调用方拥有的内存缓冲区，而不是 `.infr` 文件。本读取器
 *            只校验并报告声明；把它绑定到运行期槽位留待 C-02（ADR-E3）。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_external_weight {
    /**
     * @brief [en] Graph slot index this record describes.
     * @brief [zh] 本记录描述的图槽位下标。
     */
    uint32_t slot_index;
    /**
     * @brief [en] Record flags (`infr_external_weight_flags`).
     * @brief [zh] 记录标志（`infr_external_weight_flags`）。
     */
    uint32_t flags;
    /**
     * @brief [en] Byte offset into the caller's memory buffer.
     * @brief [zh] 在调用方内存缓冲区中的字节偏移。
     */
    uint64_t offset;
    /**
     * @brief [en] Byte length of the external payload.
     * @brief [zh] 外部载荷的字节长度。
     */
    uint64_t length;
    /**
     * @brief [en] Expected CRC32 (IEEE 802.3) of the external payload bytes.
     * @brief [zh] 外部载荷字节的期望 CRC32（IEEE 802.3）。
     */
    uint32_t crc32;
} infr_external_weight;

/**
 * @brief [en] Number of records in the optional external-weight table.
 * @brief [zh] 可选外部权重表中的记录条数。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param count [en] Receives the record count; zero when the container has no table.
 * @param count [zh] 接收记录条数；容器没有该表时为零。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null argument, a duplicate section or a
 *         malformed/truncated table; `INFR_ERR_UNSUPPORTED` for an unknown magic, schema version,
 *         record flag or a table shape this reader does not implement.
 * @return [zh] `INFR_OK`；参数为空、重复段或表畸形/截断时 `INFR_ERR_INVALID_ARGUMENT`；魔数、
 *         schema 版本、记录标志未知或表形状不实现时 `INFR_ERR_UNSUPPORTED`。
 * @note [en] The section CRC32 is verified before any record is returned. v8 is the first graph
 *            version that reserves this table; a table in a v2..v7 file is still reported so a
 *            caller can refuse it explicitly instead of discovering it silently.
 * @note [zh] 返回任何记录前会先校验段 CRC32。v8 是首个保留该表的图版本；v2..v7 文件中的表仍会
 *            报告出来，让调用方显式拒绝，而不是悄悄忽略。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_external_count(const infr_container *container, uint32_t *count, const char **why);

/**
 * @brief [en] Read one external-weight table record by index.
 * @brief [zh] 按编号读取一条外部权重表记录。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param index [en] Zero-based record index.
 * @param index [zh] 从 0 开始的记录下标。
 * @param out [en] Receives the decoded record fields.
 * @param out [zh] 接收解码后的记录字段。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null argument, no table, an
 *         out-of-range index or malformed table; `INFR_ERR_UNSUPPORTED` for an unknown wire word or
 *         flag.
 * @return [zh] `INFR_OK`；参数为空、没有表、下标越界或表畸形时 `INFR_ERR_INVALID_ARGUMENT`；
 *         线格式字或标志未知时 `INFR_ERR_UNSUPPORTED`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_external_at(const infr_container *container, uint32_t index, infr_external_weight *out,
                                       const char **why);

/**
 * @brief [en] Verify one external-weight record against caller-owned memory.
 * @brief [zh] 用调用方内存校验一条外部权重记录。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param index [en] Zero-based record index.
 * @param index [zh] 从 0 开始的记录下标。
 * @param memory [en] Caller-owned external memory buffer; must not be null.
 * @param memory [zh] 调用方拥有的外部内存缓冲区；不得为空。
 * @param memory_len [en] Length of `memory` in bytes.
 * @param memory_len [zh] `memory` 的字节长度。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK` when the declared range fits `memory` and its CRC32 matches;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the range runs past `memory_len`;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null argument, invalid record or CRC32 mismatch;
 *         `INFR_ERR_UNSUPPORTED` for an unsupported table word/flag.
 * @return [zh] 声明区间在 `memory` 内且 CRC32 一致时 `INFR_OK`；区间越过 `memory_len` 时
 *         `INFR_ERR_BUFFER_TOO_SMALL`；参数为空、记录非法或 CRC32 不匹配时
 *         `INFR_ERR_INVALID_ARGUMENT`；表字/标志不支持时 `INFR_ERR_UNSUPPORTED`。
 * @note [en] The reader never retains `memory` and never allocates; CRC32 is table-driven. A
 *            mismatching payload is refused with the same discipline as a corrupt `GRAPH` section.
 * @note [zh] 读取器不保留 `memory`、不分配内存；CRC32 使用查表实现。载荷不匹配时按与损坏
 *            `GRAPH` 段相同的纪律拒绝。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_external_verify(const infr_container *container, uint32_t index, const void *memory,
                                           uint64_t memory_len, const char **why);

/**
 * @brief [en] Decoded advisory plan hint from an `INFRPLAN` payload in `INFR_SECTION_PLAN`.
 * @brief [zh] 从 `INFR_SECTION_PLAN` 中 `INFRPLAN` 载荷解出的可选计划提示。
 * @note [en] Every count is advisory: a runtime may recompute it from the graph. The reader validates
 *            the payload shape only and never forces these values onto planning or execution.
 * @note [zh] 所有计数都是提示：运行期可以根据图重新计算。本读取器只校验载荷形状，绝不把这些值
 *            强加给规划或执行。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_plan_hint {
    /** @brief [en] Size of this structure in bytes. @brief [zh] 本结构的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Plan hint schema version. @brief [zh] 计划提示 schema 版本。 */
    uint32_t version;
    /** @brief [en] Hint flags; schema 1 defines none and requires zero. @brief [zh] 提示标志；schema 1 未定义标志，必须为零。 */
    uint32_t flags;
    /** @brief [en] Advisory slot count. @brief [zh] 提示槽数。 */
    uint32_t slot_count;
    /** @brief [en] Advisory node count. @brief [zh] 提示节点数。 */
    uint32_t node_count;
    /** @brief [en] Advisory workspace byte estimate. @brief [zh] 提示工作区字节估计。 */
    uint32_t workspace_bytes;
} infr_plan_hint;

/**
 * @brief [en] Decode the optional `INFRPLAN` advisory hint from `INFR_SECTION_PLAN`.
 * @brief [zh] 从 `INFR_SECTION_PLAN` 解码可选的 `INFRPLAN` 计划提示。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param out [en] Receives the decoded hint with `struct_size` set.
 * @param out [zh] 接收解码后的提示并设置 `struct_size`。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK` when an `INFRPLAN` payload decodes; `INFR_ERR_UNSUPPORTED` when no plan
 *         hint is present, the payload is opaque or the legacy `INFRSEQ` marker, or its schema/flags
 *         are unknown; `INFR_ERR_INVALID_ARGUMENT` for a null argument, duplicate plan-hint section,
 *         CRC32 mismatch or malformed/truncated/trailing payload.
 * @return [zh] `INFRPLAN` 载荷可解码时返回 `INFR_OK`；没有计划提示、载荷不透明或为旧式
 *         `INFRSEQ` 标记、schema/标志未知时返回 `INFR_ERR_UNSUPPORTED`；空参数、重复 plan-hint 段、
 *         CRC32 不匹配或载荷畸形/截断/尾随时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] The section CRC32 is verified before any field is returned. Old containers whose plan-hint
 *            section is empty, opaque, or the `INFRSEQ` marker remain valid: this query simply
 *            reports that no structured hint exists.
 * @note [zh] 返回任何字段前先校验段 CRC32。plan-hint 段为空、不透明或携带 `INFRSEQ` 标记的旧容器
 *            仍然合法：本查询只是报告没有结构化提示。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_plan_hint(const infr_container *container, infr_plan_hint *out, const char **why);

/**
 * @brief [en] One slot override inside a bounded shape-table entry (structure class E).
 * @brief [zh] 一条有界形状表表项里的单个槽覆盖（结构 E 类）。
 * @note [en] `dims` is filled out to four entries; axes at or past `rank` are zero. The record
 *            only narrows or widens **runtime** slots (payload-less slots); a constant slot keeps
 *            the shape its payload bytes define.
 * @note [zh] `dims` 写满四项，`rank` 及之后的轴为零。覆盖只作用于**运行期**槽（无载荷的
 *            槽）；常量槽保持其载荷字节定义的形状。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_shape_override {
    /** @brief [en] Zero-based slot index in the image's slot table. @brief [zh] 映像槽表中的从 0 开始槽下标。 */
    uint32_t slot_index;
    /** @brief [en] Overridden rank, 1..4. @brief [zh] 覆盖后的秩，1..4。 */
    uint32_t rank;
    /** @brief [en] Overridden dims, padded with zero past `rank`. @brief [zh] 覆盖后的 dim，超出 `rank` 的补零。 */
    uint32_t dims[4];
} infr_shape_override;

/**
 * @brief [en] Number of allowed shapes in a bounded shape table carried as a META record.
 * @brief [zh] 作为 META 记录携带的有界形状表中的允许形状个数。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param count [en] Receives the entry count (1..`INFR_SHAPE_TABLE_MAX_ENTRIES`).
 * @param count [zh] 接收表项个数（1..`INFR_SHAPE_TABLE_MAX_ENTRIES`）。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK` when a well-formed shape table is present; `INFR_ERR_UNSUPPORTED` when
 *         the container carries none or its schema/record version is unknown;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null argument, duplicate record, malformed payload or
 *         a count outside the bounded range.
 * @return [zh] 存在良构形状表时 `INFR_OK`；容器没有形状表或其 schema/记录版本未知时
 *         `INFR_ERR_UNSUPPORTED`；空参数、重复记录、载荷畸形或计数超出有界范围时
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_shape_table_count(const infr_container *container, uint32_t *count, const char **why);

/**
 * @brief [en] Number of slot overrides in one allowed shape.
 * @brief [zh] 一个允许形状里的槽覆盖条数。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param shape_index [en] Zero-based shape index; out of range is `INFR_ERR_INVALID_ARGUMENT`.
 * @param shape_index [zh] 从 0 开始的形状下标；越界返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @param count [en] Receives the override count (at least one).
 * @param count [zh] 接收覆盖条数（至少一条）。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` when no table exists;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null argument, malformed table or out-of-range shape.
 * @return [zh] `INFR_OK`；没有表时 `INFR_ERR_UNSUPPORTED`；空参数、表畸形或形状下标越界时
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_shape_slot_count(const infr_container *container, uint32_t shape_index, uint32_t *count,
                                            const char **why);

/**
 * @brief [en] Read one slot override of one allowed shape by index.
 * @brief [zh] 按编号读取一个允许形状中的一条槽覆盖。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param shape_index [en] Zero-based shape index.
 * @param shape_index [zh] 从 0 开始的形状下标。
 * @param override_index [en] Zero-based override index inside that shape.
 * @param override_index [zh] 该形状内从 0 开始的覆盖下标。
 * @param out [en] Receives the decoded override.
 * @param out [zh] 接收解码后的覆盖。
 * @param why [en] Optional static refusal reason.
 * @param why [zh] 可选的静态拒绝理由。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` when no table exists;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null argument, malformed table or an out-of-range
 *         shape/override index.
 * @return [zh] `INFR_OK`；没有表时 `INFR_ERR_UNSUPPORTED`；空参数、表畸形或形状/覆盖下标
 *         越界时 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_shape_slot_at(const infr_container *container, uint32_t shape_index, uint32_t override_index,
                                         infr_shape_override *out, const char **why);

/**
 * @brief [en] Check all required capabilities in an opened container's self-description.
 * @brief [zh] 检查打开容器自描述中的全部必需能力。
 * @param container [en] An opened container.
 * @param container [zh] 打开后的容器。
 * @param gap [en] Optional; receives the first unsatisfied required capability.
 * @param gap [zh] 可选；接收第一项未满足的必需能力。
 * @param why [en] Optional static refusal reason naming the missing kind.
 * @param why [zh] 可选的静态拒绝理由，点名缺失的种类。
 * @return [en] `INFR_OK` when all required capabilities are known (or the
 *         container has no structured description); `INFR_ERR_UNSUPPORTED` when
 *         a required op/dtype/feature/backend/extension is missing or too new;
 *         `INFR_ERR_INVALID_ARGUMENT` for a null container or malformed metadata.
 * @return [zh] 全部必需能力都被认识（或容器没有结构化自描述）时 `INFR_OK`；缺少或版本过高的
 *         必需 op/dtype/feature/backend/extension 返回 `INFR_ERR_UNSUPPORTED`；容器为空或
 *         元数据损坏返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] This is the fail-closed check: `infr_blob_graph_open` calls it on
 *            the container path, and a caller that opens only the container can
 *            call it explicitly to obtain the named gap in `gap`.
 * @note [zh] 这是 fail-closed 检查：`infr_blob_graph_open` 在容器路径上会调用它，
 *           只打开容器的调用方也可显式调用，通过 `gap` 得到具名缺口。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_container_check_requirements(const infr_container *container, infr_capability_gap *gap,
                                              const char **why);

#ifdef __cplusplus
}
#endif
