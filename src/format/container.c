// Conan::ImportStart
#include <string.h>

#include <infinfer/format/container.h>
// Conan::ImportEnd

/*!
 * @ingroup group_format
 * @file
 * @brief [en] The v0 container reader: header and section table in, validated ranges out.
 * @brief [zh] v0 容器读取器：进头部与段表，出已校验的区间。
 * @note [en] Every bound in this file is compared in 64 bits even though the file length is a
 *            `uint32_t`. That is not superstition: the prototype this reader replaces computed
 *            `16 + 32 * section_count` in 32 bits, so a table claiming enough sections wrapped to a
 *            small number and passed the "fits in the header" test it was meant to fail.
 * @note [zh] 本文件里每个边界都用 64 位比较，尽管文件长度是 `uint32_t`。这不是谨慎过头：本读取
 *            器替代的那份原型用 32 位算 `16 + 32 * section_count`，于是一张声明了足够多段的表会
 *            回绕成一个小数，"装进头部"这条本该拦它的检查就放行了。
 * @since 0.1.0
 */

/* Field offsets, written as literals rather than reached through a packed struct: a struct would
 * let the compiler pick the padding, and the format's whole promise is that the bytes are where the
 * specification says. The same numbers appear in the writer and in the unit test's fixture builder.
 *
 * 字段偏移写成字面量而不是走 packed struct：struct 会让编译器决定填充，而格式的全部承诺就是
 * "字节在规范说的位置"。同一组数字也出现在写入器与用例的夹具构造里。 */
#define HEADER_MAGIC 0U   /* "INFR" */
#define HEADER_VERSION 4U /* u16 */
#define HEADER_FLAGS 6U   /* u16 */
#define HEADER_SIZE 8U    /* u32: section table lives in [16, header_size) */
#define HEADER_COUNT 12U  /* u32 */
#define ENTRY_TYPE 0U     /* u32 */
#define ENTRY_FLAGS 4U    /* u32 */
#define ENTRY_OFFSET 8U   /* u64 */
#define ENTRY_SIZE 16U    /* u64 */
#define ENTRY_CRC 24U     /* u32 */

/* A section is required when bit 0 of its flags is set; `META` and `CHECKSUM` are understood even
 * when required, everything else unknown and required is refused by name.
 *
 * 段的 flags 第 0 位置 1 表示必需；`META` 与 `CHECKSUM` 即使标必需也算"认识"，其余未知且必需的
 * 段按名拒绝。 */
#define SECTION_FLAG_REQUIRED 1U

/* The graph payload's magic, including the padding byte: the graph reader compares eight bytes, so
 * the container does too rather than accepting seven and letting the next layer argue.
 *
 * 图载荷的魔数，含填充字节：图读取器比八个字节，容器就也比八个，而不是先收下七个让下一层去争。 */
static const unsigned char kGraphMagic[8] = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};

/* Little-endian assembled byte by byte, not copied into a wider integer.
 *
 * Two reasons, and the second is the real one. First, copying bytes into a `uint32_t` interprets
 * them in the **host's** byte order: on a big-endian target this reader would silently reverse every
 * offset it read, while the format promises canonical little-endian. Second, the security linter on
 * this repository flags the standard library's byte-copy routine in `src/` by name, and suppressing
 * it would have hidden the first problem along with the warning.
 *
 * 逐字节按小端拼装，而不是把字节拷进更宽的整数。两个理由，第二个才是真的：① 把字节拷进
 * `uint32_t` 是按**宿主的**字节序解释，在大端目标上本读取器会把每个偏移读反，而格式承诺的是
 * 规范小端；② 本仓的 security linter 按名拦 `src/` 里那条标准库字节拷贝例程，而一条抑制注释
 * 会把第一个问题连同告警一起藏起来。 */
static uint16_t rd16(const unsigned char *p) { return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8)); }

static uint32_t rd32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t rd64(const unsigned char *p) { return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4U) << 32); }

/* The write side of the same three widths. Kept next to the readers so a change to the format has
 * both halves in one screen: the 2026-12-03 security fixes taught that a rule enforced on one side
 * and forgotten on the other is how a file format starts disagreeing with itself.
 *
 * 同一组宽度的写侧。放在读取器旁边，是为了让"改格式"时两半同屏可见：2026-12-03 的安全修复
 * 教过一遍——一边执行的规则、另一边忘了，就是文件格式开始自相矛盾的方式。 */
static void wr16(unsigned char *p, uint16_t v) {
    p[0] = (unsigned char)(v & 0xFFU);
    p[1] = (unsigned char)((v >> 8) & 0xFFU);
}

static void wr32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v & 0xFFU);
    p[1] = (unsigned char)((v >> 8) & 0xFFU);
    p[2] = (unsigned char)((v >> 16) & 0xFFU);
    p[3] = (unsigned char)((v >> 24) & 0xFFU);
}

static void wr64(unsigned char *p, uint64_t v) {
    wr32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    wr32(p + 4U, (uint32_t)(v >> 32));
}

/* A named refusal. The string is the whole reason `why` exists: a test that can only assert "it
 * refused" cannot tell a rule that works from a rule that was never written.
 *
 * 具名拒绝。这个字符串正是 `why` 存在的全部理由：只能断言"它拒绝了"的用例，分不清"规则有效"
 * 与"规则根本没写"。 */
static infr_status refuse(const char **why, const char *reason, infr_status status) {
    if (why != NULL) {
        *why = reason;
    }
    return status;
}

uint32_t infr_container_crc32(const void *data, uint32_t len) {
    /* Table driven, 4 bits at a time over a 16-entry table: the 2026-12-03 measurement put the
     * bit-at-a-time loop at 20.46% of decode on Renode RV64 and a table at 4.09%, so the shape of
     * this loop is a gate decision rather than a style choice.
     *
     * 查表、每个字节 4 位、表 16 项：2026-12-03 的实测把逐位循环放在 Renode RV64 上占解码的
     * 20.46%，查表版 4.09%，所以这个循环的形状是门禁决定，不是风格选择。 */
    static const uint32_t nibble[16] = {0x00000000U, 0x1DB71064U, 0x3B6E20C8U, 0x26D930ACU, 0x76DC4190U, 0x6B6B51F4U,
                                        0x4DB26158U, 0x5005713CU, 0xEDB88320U, 0xF00F9344U, 0xD6D6A3E8U, 0xCB61B38CU,
                                        0x9B64C2B0U, 0x86D3D2D4U, 0xA00AE278U, 0xBDBDF21CU};
    const unsigned char *bytes = (const unsigned char *)data;
    uint32_t crc = 0xFFFFFFFFU;
    uint32_t i;

    if (bytes == NULL) {
        return 0U;
    }
    for (i = 0U; i < len; ++i) {
        crc ^= (uint32_t)bytes[i];
        crc = (crc >> 4) ^ nibble[crc & 0x0FU];
        crc = (crc >> 4) ^ nibble[crc & 0x0FU];
    }
    return ~crc;
}

infr_status infr_container_open(infr_container *out, const void *bytes, uint32_t len, const char **why) {
    const unsigned char *file = (const unsigned char *)bytes;
    uint32_t header_size;
    uint32_t count;
    uint32_t i;
    uint32_t j;
    uint64_t offsets[INFR_CONTAINER_MAX_SECTIONS];
    uint64_t ends[INFR_CONTAINER_MAX_SECTIONS];
    uint64_t max_end;
    int graph_seen = 0;

    if (why != NULL) {
        *why = NULL;
    }
    if (out == NULL || file == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    if (len < INFR_CONTAINER_HEADER_FIXED) {
        return refuse(why, "shorter than the fixed header", INFR_ERR_BUFFER_TOO_SMALL);
    }
    if (memcmp(file + HEADER_MAGIC, "INFR", 4U) != 0) {
        return refuse(why, "magic is not INFR", INFR_ERR_UNSUPPORTED);
    }
    /* Container version 0 is the only one this reader implements. `INFR_ERR_UNSUPPORTED` and not a
     * malformed-file status: a future version is a document this reader has not read, not a
     * document that is wrong.
     *
     * 本读取器只实现容器版本 0。用 `INFR_ERR_UNSUPPORTED` 而不是"文件坏了"那一类：将来的版本是
     * 本读取器还没读过的文档，不是写错的文档。 */
    if (rd16(file + HEADER_VERSION) != 0U) {
        return refuse(why, "container version is not 0", INFR_ERR_UNSUPPORTED);
    }
    header_size = rd32(file + HEADER_SIZE);
    count = rd32(file + HEADER_COUNT);
    if (header_size < INFR_CONTAINER_HEADER_FIXED || (uint64_t)header_size > (uint64_t)len) {
        return refuse(why, "header_size escapes the file", INFR_ERR_INVALID_ARGUMENT);
    }
    if (count > INFR_CONTAINER_MAX_SECTIONS) {
        return refuse(why, "section_count exceeds the reader's ceiling", INFR_ERR_UNSUPPORTED);
    }
    /* The 64-bit comparison the prototype got wrong: a 32-bit `16 + 32 * count` wraps for a large
     * enough count and then passes a "fits" test it should fail.
     *
     * 原型搞错的那个 64 位比较：32 位的 `16 + 32 * count` 在段数足够大时会回绕，于是通过了那条
     * 本该拦它的"装得下"检查。 */
    if (INFR_CONTAINER_HEADER_FIXED + (uint64_t)INFR_CONTAINER_SECTION_STRIDE * (uint64_t)count >
        (uint64_t)header_size) {
        return refuse(why, "section table runs past header_size", INFR_ERR_INVALID_ARGUMENT);
    }

    max_end = (uint64_t)header_size;
    for (i = 0U; i < count; ++i) {
        const unsigned char *entry = file + INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * (uint64_t)i);
        uint64_t offset = rd64(entry + ENTRY_OFFSET);
        uint64_t size = rd64(entry + ENTRY_SIZE);

        /* A section may not start in the header: the table has to be readable before anything is
         * handed out, and a section overlapping it would make the two descriptions of the file
         * disagree.
         *
         * 段不得从头部里开始：段表必须在交出任何东西之前读完，而一段压在头部上会让文件的两种
         * 描述互相矛盾。 */
        if (offset < (uint64_t)header_size) {
            return refuse(why, "section starts inside the header", INFR_ERR_INVALID_ARGUMENT);
        }
        if (offset > (uint64_t)len) {
            return refuse(why, "section starts past the end of the file", INFR_ERR_BUFFER_TOO_SMALL);
        }
        if (size > (uint64_t)len - offset) {
            return refuse(why, "section runs past the end of the file", INFR_ERR_BUFFER_TOO_SMALL);
        }
        offsets[i] = offset;
        ends[i] = offset + size;
        if (ends[i] > max_end) {
            max_end = ends[i];
        }
    }

    for (i = 0U; i < count; ++i) {
        for (j = i + 1U; j < count; ++j) {
            if (offsets[i] < ends[j] && offsets[j] < ends[i]) {
                return refuse(why, "two sections overlap", INFR_ERR_INVALID_ARGUMENT);
            }
        }
    }
    /* No trailing bytes: the last section must end exactly where the file ends, otherwise the file
     * carries a region nothing describes -- which is where a parser and a fuzzer disagree about
     * what was read.
     *
     * 不许有尾随字节：最后一段必须正好在文件末尾结束，否则文件里就带着一块没有任何描述的区域
     * ——正是解析器与 fuzzer 对"到底读了什么"产生分歧的地方。 */
    if (count > 0U && max_end != (uint64_t)len) {
        return refuse(why, "trailing bytes after the last section", INFR_ERR_INVALID_ARGUMENT);
    }
    if (count == 0U && (uint64_t)len != (uint64_t)header_size) {
        return refuse(why, "trailing bytes after the header", INFR_ERR_INVALID_ARGUMENT);
    }

    out->bytes = file;
    out->len = len;
    out->header_size = header_size;
    out->section_count = count;
    out->graph = NULL;
    out->graph_len = 0U;

    for (i = 0U; i < count; ++i) {
        const unsigned char *entry = file + INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * (uint64_t)i);
        uint32_t type = rd32(entry + ENTRY_TYPE);
        uint32_t flags = rd32(entry + ENTRY_FLAGS);
        uint32_t size = (uint32_t)(ends[i] - offsets[i]);
        const unsigned char *payload = file + offsets[i];

        if (type == (uint32_t)INFR_SECTION_GRAPH) {
            uint32_t crc = rd32(entry + ENTRY_CRC);

            if (size < sizeof kGraphMagic) {
                return refuse(why, "GRAPH section is shorter than its magic", INFR_ERR_BUFFER_TOO_SMALL);
            }
            /* The graph reader decides what the payload means; the container only proves the bytes
             * are the ones the writer described. A corrupted payload that still parses would be a
             * wrong answer with no complaint, which is worse than a refusal.
             *
             * 载荷什么意思由图读取器决定；容器只证明"这些字节就是写入方描述的那些"。能解析但已
             * 损坏的载荷会得到一个不报错的错答案，比拒绝更糟。 */
            if (infr_container_crc32(payload, size) != crc) {
                return refuse(why, "GRAPH section CRC32 mismatch", INFR_ERR_INVALID_ARGUMENT);
            }
            if (memcmp(payload, kGraphMagic, sizeof kGraphMagic) != 0) {
                return refuse(why, "GRAPH section is not an INFRKAT payload", INFR_ERR_UNSUPPORTED);
            }
            out->graph = payload;
            out->graph_len = size;
            graph_seen = 1;
            continue;
        }
        if (type < (uint32_t)INFR_SECTION_META || type > (uint32_t)INFR_SECTION_CHECKSUM) {
            /* Every type this reader has not been taught is refused, required or not. Skipping an
             * unknown *optional* section looks like forward compatibility and is the opposite: a
             * v0 file that grew a meaning-changing section would be read by a v0 reader that
             * reports success for a document it did not honour. The three readers in the tree
             * (container, blob graph, KAT reader) already refuse unknown operator codes for the
             * same reason, and the container is the outermost one -- a new section therefore
             * bumps the container version, which this reader refuses by version (gaps G-681).
             *
             * 本读取器没学过的**每一种**类型都拒绝，无论是否标了必需。跳过未知的**可选**段看起来
             * 像前向兼容，实际正相反：一个长出了语义相关新段的 v0 文件会被 v0 读取器读成一个
             * 它并未遵守却报成功的文档。树里的三个读取器（容器、blob 图、KAT 读取器）本来
             * 就出于同一理由拒绝未知算子码，而容器是最外面的一层——所以新段必须抬容器版本，
             * 由版本检查拒绝（gaps G-681）。 */
            return refuse(why, "unknown section type", INFR_ERR_UNSUPPORTED);
        }
        if ((flags & SECTION_FLAG_REQUIRED) != 0U && type != (uint32_t)INFR_SECTION_META &&
            type != (uint32_t)INFR_SECTION_CHECKSUM) {
            /* Of the types this reader knows, the ones it does not *use* may still be optional;
             * an unknown **required** one means the file asks for something this reader does not
             * do, and skipping it would be a reader reporting success for a document it did not
             * honour.
             *
             * 在本读取器认识的类型里，它不**使用**的那些仍可以是可选的；一个未知的**必需**段
             * 意味着文件要求本读取器做一件它不做的事——跳过它就是对一个自己没遵守的文档报成功。 */
            return refuse(why, "unknown required section", INFR_ERR_UNSUPPORTED);
        }
    }
    if (graph_seen == 0) {
        return refuse(why, "no GRAPH section", INFR_ERR_INVALID_ARGUMENT);
    }
    return INFR_OK;
}

infr_status infr_container_find_section(const infr_container *container, uint32_t type,
                                        infr_container_section *section) {
    uint32_t i;

    if (container == NULL || section == NULL || container->bytes == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (i = 0U; i < container->section_count; ++i) {
        const unsigned char *entry =
            container->bytes + INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * (uint64_t)i);
        if (rd32(entry + ENTRY_TYPE) == type) {
            section->type = type;
            section->flags = rd32(entry + ENTRY_FLAGS);
            section->data = container->bytes + rd64(entry + ENTRY_OFFSET);
            section->size = (uint32_t)rd64(entry + ENTRY_SIZE);
            return INFR_OK;
        }
    }
    return INFR_ERR_INVALID_ARGUMENT;
}

/* ------------------------------------------------------------------------------------------------
 * Writer. The rules below are the reader's, restated once here so a container built by this half is
 * accepted by that half by construction:
 *   1. every section starts at or after `header_size`, and on an 8-byte boundary;
 *   2. sections are laid out in the order given, padded **between** each other, never after the last
 *      one -- the reader refuses trailing bytes;
 *   3. the per-section CRC32 covers the payload only, not the padding;
 *   4. `header_size` is exactly `16 + 32 * count`, so no byte between the table and the first
 *      section is undescribed.
 *
 * 下面的规则是读取器的规则在这里复述一遍，于是这一半造出的容器**按构造**被那一半接受：
 *   1. 每段都从 `header_size` 之后开始，并且落在 8 字节边界上；
 *   2. 段按给定顺序排列，只在**段与段之间**填充，绝不在最后一段之后补——读取器拒绝尾随字节；
 *   3. 每段 CRC32 只覆盖载荷，不覆盖填充；
 *   4. `header_size` 恰好是 `16 + 32 * count`，于是段表与第一段之间没有无描述字节。
 * ---------------------------------------------------------------------------------------------- */
#define CONTAINER_ALIGN 8U

infr_status infr_container_kind(const infr_container *container, infr_model_kind *kind, const char **why) {
    infr_container_section plan;
    int is_sequence;

    if (why != NULL) {
        *why = NULL;
    }
    if ((container == NULL) || (kind == NULL)) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    /* The `PLAN` section is a hint, so its payload is the only place a sequence marker may live
     * without changing the wire layout. A plan shorter than the marker is a hints-only plan: no
     * marker, no sequence.
     *
     * `PLAN` 段是提示，所以序列标记只能住在它的载荷里而不改动 wire 布局。短于标记长度的
     * plan 就是纯提示的 plan：没有标记，也就不是序列。 */
    if (infr_container_find_section(container, INFR_SECTION_PLAN, &plan) == INFR_OK) {
        is_sequence = (plan.size >= 8U) && (memcmp(plan.data, INFR_SEQ_MARKER, 7U) == 0) && (plan.data[7] == 0U);
    } else {
        is_sequence = 0;
    }
    if ((container->graph != NULL) && is_sequence) {
        /* Refusing beats ranking: a file that names two execution models is a writer bug, and a
         * reader that silently prefers one of them runs half a decoder.
         *
         * 拒绝胜过排序：点名两种执行模型的文件是写入方的 bug，而静默偏袒其一的读取器只会跑
         * 半个解码器。 */
        *kind = INFR_MODEL_KIND_GRAPH;
        return refuse(why, "both graph and sequence sections", INFR_ERR_UNSUPPORTED);
    }
    if (container->graph != NULL) {
        *kind = INFR_MODEL_KIND_GRAPH;
        return INFR_OK;
    }
    if (is_sequence) {
        *kind = INFR_MODEL_KIND_SEQUENCE;
        return INFR_OK;
    }
    /* Nothing to run: `infr_container_open` refuses this today, so reaching it means a container
     * was assembled some other way. Say "neither" instead of inventing a kind.
     *
     * 没有可跑的东西：今天 `infr_container_open` 就会拒掉这种情况，能走到这里说明容器是另
     * 一条路拼出来的。说“都不是”，而不是编一个种类。 */
    return refuse(why, "neither a graph nor a sequence section", INFR_ERR_INVALID_ARGUMENT);
}

static uint32_t align8(uint32_t v) { return (v + (CONTAINER_ALIGN - 1U)) & ~(CONTAINER_ALIGN - 1U); }

uint32_t infr_container_required(const infr_container_input *sections, uint32_t count) {
    uint64_t total;
    uint32_t i;

    if (count == 0U) {
        return INFR_CONTAINER_HEADER_FIXED;
    }
    if (sections == NULL || count > INFR_CONTAINER_MAX_SECTIONS) {
        return 0U;
    }
    total = (uint64_t)INFR_CONTAINER_HEADER_FIXED + ((uint64_t)INFR_CONTAINER_SECTION_STRIDE * (uint64_t)count);
    for (i = 0U; i < count; ++i) {
        total = (uint64_t)align8((uint32_t)total) + (uint64_t)sections[i].size;
    }
    if (total > 0xFFFFFFFFULL) {
        return 0U;
    }
    return (uint32_t)total;
}

infr_status infr_container_build(void *out, uint32_t capacity, const infr_container_input *sections, uint32_t count,
                                 uint32_t *written, const char **why) {
    unsigned char *file = (unsigned char *)out;
    uint32_t header_size;
    uint32_t needed;
    uint32_t offset;
    uint32_t i;

    if (why != NULL) {
        *why = NULL;
    }
    if (out == NULL || (sections == NULL && count != 0U)) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    if (count > INFR_CONTAINER_MAX_SECTIONS) {
        return refuse(why, "section_count exceeds the reader's ceiling", INFR_ERR_UNSUPPORTED);
    }
    for (i = 0U; i < count; ++i) {
        /* The reader hands out `data + size`; a null payload with a non-zero size would describe a
         * section nobody can read, so it is refused here rather than written and rejected later.
         *
         * 读取器会交出 `data + size`；长度非零而载荷为空描述的是读不到的段，所以在这里拒绝，
         * 而不是先写出去再被那边拒绝。 */
        if (sections[i].data == NULL && sections[i].size != 0U) {
            return refuse(why, "section payload is null with a non-zero size", INFR_ERR_INVALID_ARGUMENT);
        }
    }
    needed = infr_container_required(sections, count);
    if (needed == 0U) {
        return refuse(why, "sections cannot be packed", INFR_ERR_INVALID_ARGUMENT);
    }
    if (capacity < needed) {
        return refuse(why, "the buffer is smaller than the container", INFR_ERR_BUFFER_TOO_SMALL);
    }

    header_size = INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * count);
    file[0] = 'I';
    file[1] = 'N';
    file[2] = 'F';
    file[3] = 'R';
    wr16(file + HEADER_VERSION, 0U); /* container version 0 is the only one the reader implements */
    wr16(file + HEADER_FLAGS, 0U);
    wr32(file + HEADER_SIZE, header_size);
    wr32(file + HEADER_COUNT, count);

    offset = header_size;
    for (i = 0U; i < count; ++i) {
        unsigned char *entry = file + INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * i);
        uint32_t start = align8(offset);
        const unsigned char *src = (const unsigned char *)sections[i].data;
        uint32_t k;

        /* Padding between sections is written as zeros: it is undescribed by the table, and a
         * container whose gaps differ run to run cannot be compared byte for byte.
         *
         * 段与段之间的填充写零：它不被段表描述，而"填充每次不同"的容器无法逐字节比较。 */
        for (k = offset; k < start; ++k) {
            file[k] = 0U;
        }
        for (k = 0U; k < sections[i].size; ++k) {
            file[start + k] = src[k];
        }
        wr32(entry + ENTRY_TYPE, sections[i].type);
        wr32(entry + ENTRY_FLAGS, sections[i].flags);
        wr64(entry + ENTRY_OFFSET, (uint64_t)start);
        wr64(entry + ENTRY_SIZE, (uint64_t)sections[i].size);
        wr32(entry + ENTRY_CRC, infr_container_crc32(src, sections[i].size));
        wr32(entry + ENTRY_CRC + 4U, 0U); /* reserved */
        offset = start + sections[i].size;
    }
    if (written != NULL) {
        *written = offset;
    }
    return INFR_OK;
}
