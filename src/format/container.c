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

/* Field offsets, section codes and magic bytes come from `src/spec/format.yml`
 * through the generated C header.  Keeping the definitions there is what
 * prevents this reader, the C++ decoder and the Python writer from drifting on
 * a field offset; a packed struct would let the compiler choose padding and is
 * deliberately not used.
 *
 * 字段偏移、段码与魔数字节由 `src/spec/format.yml` 经生成的 C 头文件提供；
 * 定义集中在那里，正是为了防止本读取器、C++ 解码器与 Python 写出器在字段偏移
 * 上分叉。刻意不用 packed struct，因为那会让编译器决定填充。 */
#include "format_c_generated.h"

#define HEADER_MAGIC INFR_FMT_CONTAINER_HEADER_MAGIC_OFFSET
#define HEADER_VERSION INFR_FMT_CONTAINER_HEADER_VERSION_OFFSET
#define HEADER_FLAGS INFR_FMT_CONTAINER_HEADER_FLAGS_OFFSET
#define HEADER_SIZE INFR_FMT_CONTAINER_HEADER_HEADER_SIZE_OFFSET
#define HEADER_COUNT INFR_FMT_CONTAINER_HEADER_COUNT_OFFSET
#define ENTRY_TYPE INFR_FMT_CONTAINER_ENTRY_TYPE_OFFSET
#define ENTRY_FLAGS INFR_FMT_CONTAINER_ENTRY_FLAGS_OFFSET
#define ENTRY_OFFSET INFR_FMT_CONTAINER_ENTRY_OFFSET_OFFSET
#define ENTRY_SIZE INFR_FMT_CONTAINER_ENTRY_SIZE_OFFSET
#define ENTRY_CRC INFR_FMT_CONTAINER_ENTRY_CRC32_OFFSET

#define SECTION_FLAG_REQUIRED INFR_FMT_SECTION_FLAG_REQUIRED
#define kGraphMagic kInfrFmtGraphMagic
#define kContainerMagic kInfrFmtContainerMagic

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

/* ------------------------------------------------------------------------------------------------
 * Metadata self-description helpers.
 *
 * A META payload that does not start with the `INFRMETA` magic is legacy opaque metadata and is
 * accepted unchanged; only a payload that opts in by magic is parsed strictly.  That is what keeps
 * every pre-description `.infr` readable while giving new producers a fail-closed negotiation path.
 *
 * 自描述辅助：不是以 `INFRMETA` 开头的旧式不透明 META 原样接受；只有带魔数声明自己的载荷才严格
 * 解析。旧映像保持可读，新产物走 fail-closed 协商。
 * ---------------------------------------------------------------------------------------------- */
static int ascii_name_ok(const unsigned char *name, uint32_t len) {
    uint32_t i;
    if (name == NULL || len == 0U) {
        return 0;
    }
    for (i = 0U; i < len; ++i) {
        if (name[i] < 0x21U || name[i] > 0x7EU) {
            return 0;
        }
    }
    return 1;
}

static int meta_is_structured(const unsigned char *data, uint32_t size) {
    return (data != NULL) && (size >= sizeof kInfrFmtMetaMagic) &&
           (memcmp(data, kInfrFmtMetaMagic, sizeof kInfrFmtMetaMagic) == 0);
}

static infr_status meta_validate_payload(const unsigned char *data, uint32_t size, uint32_t *record_count,
                                         const char **why) {
    uint64_t offset;
    uint32_t header_size;
    uint32_t flags;
    uint32_t count;
    uint32_t i;

    if (why != NULL) {
        *why = NULL;
    }
    if (!meta_is_structured(data, size)) {
        if (record_count != NULL) {
            *record_count = 0U;
        }
        return INFR_OK;
    }
    if (size < INFR_FMT_META_HEADER_SIZE) {
        return refuse(why, "metadata header is truncated", INFR_ERR_INVALID_ARGUMENT);
    }
    if (rd16(data + INFR_FMT_META_HEADER_SCHEMA_VERSION_OFFSET) != INFR_FMT_META_SCHEMA_VERSION) {
        return refuse(why, "metadata schema version is not supported", INFR_ERR_UNSUPPORTED);
    }
    header_size = rd16(data + INFR_FMT_META_HEADER_HEADER_SIZE_OFFSET);
    flags = rd16(data + INFR_FMT_META_HEADER_FLAGS_OFFSET);
    count = rd16(data + INFR_FMT_META_HEADER_RECORD_COUNT_OFFSET);
    if (header_size != INFR_FMT_META_HEADER_SIZE || header_size > size) {
        return refuse(why, "metadata header_size is invalid", INFR_ERR_INVALID_ARGUMENT);
    }
    if (flags != 0U) {
        return refuse(why, "metadata header flags are unknown", INFR_ERR_UNSUPPORTED);
    }
    offset = header_size;
    for (i = 0U; i < count; ++i) {
        const unsigned char *record;
        uint32_t kind;
        uint32_t rflags;
        uint32_t name_len;
        uint32_t payload_len;
        uint16_t reserved;

        if (offset + INFR_FMT_META_RECORD_HEADER_SIZE > (uint64_t)size) {
            return refuse(why, "metadata record header runs past the payload", INFR_ERR_INVALID_ARGUMENT);
        }
        record = data + offset;
        kind = record[INFR_FMT_META_RECORD_KIND_OFFSET];
        rflags = record[INFR_FMT_META_RECORD_FLAGS_OFFSET];
        name_len = rd16(record + INFR_FMT_META_RECORD_NAME_LEN_OFFSET);
        reserved = rd16(record + INFR_FMT_META_RECORD_RESERVED_OFFSET);
        payload_len = rd32(record + INFR_FMT_META_RECORD_PAYLOAD_LEN_OFFSET);
        if (kind < INFR_FMT_META_KIND_PRODUCER || kind > INFR_FMT_META_KIND_SHAPE_TABLE) {
            return refuse(why, "metadata record kind is unknown", INFR_ERR_UNSUPPORTED);
        }
        if ((rflags & ~((uint32_t)INFR_FMT_META_FLAG_REQUIRED)) != 0U) {
            return refuse(why, "metadata record flags are unknown", INFR_ERR_UNSUPPORTED);
        }
        if (reserved != 0U) {
            return refuse(why, "metadata record reserved field is not zero", INFR_ERR_INVALID_ARGUMENT);
        }
        offset += INFR_FMT_META_RECORD_HEADER_SIZE;
        if ((uint64_t)name_len == 0U || (uint64_t)name_len > (uint64_t)size - offset) {
            return refuse(why, "metadata record name runs past the payload", INFR_ERR_INVALID_ARGUMENT);
        }
        if (!ascii_name_ok(data + offset, name_len)) {
            return refuse(why, "metadata record name is not printable ASCII", INFR_ERR_INVALID_ARGUMENT);
        }
        offset += name_len;
        if ((uint64_t)payload_len > (uint64_t)size - offset) {
            return refuse(why, "metadata record payload runs past the payload", INFR_ERR_INVALID_ARGUMENT);
        }
        offset += payload_len;
    }
    if (offset != (uint64_t)size) {
        return refuse(why, "trailing bytes after metadata records", INFR_ERR_INVALID_ARGUMENT);
    }
    if (record_count != NULL) {
        *record_count = count;
    }
    return INFR_OK;
}

static infr_status meta_section_view(const infr_container *container, const unsigned char **data, uint32_t *size) {
    uint32_t i;

    if (container == NULL || data == NULL || size == NULL || container->bytes == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    *data = NULL;
    *size = 0U;
    for (i = 0U; i < container->section_count; ++i) {
        const unsigned char *entry =
            container->bytes + INFR_FMT_CONTAINER_HEADER_SIZE + (INFR_FMT_CONTAINER_ENTRY_STRIDE * (uint64_t)i);
        if (rd32(entry + ENTRY_TYPE) == (uint32_t)INFR_FMT_SECTION_META) {
            *data = container->bytes + rd64(entry + ENTRY_OFFSET);
            *size = (uint32_t)rd64(entry + ENTRY_SIZE);
            return INFR_OK;
        }
    }
    return INFR_OK;
}

static int meta_next_record(const unsigned char *meta, uint32_t size, uint64_t *offset, infr_meta_record *out) {
    const unsigned char *record;
    uint32_t name_len;
    uint32_t payload_len;

    if (*offset + INFR_FMT_META_RECORD_HEADER_SIZE > (uint64_t)size) {
        return 0;
    }
    record = meta + *offset;
    name_len = rd16(record + INFR_FMT_META_RECORD_NAME_LEN_OFFSET);
    payload_len = rd32(record + INFR_FMT_META_RECORD_PAYLOAD_LEN_OFFSET);
    *offset += INFR_FMT_META_RECORD_HEADER_SIZE;
    if (*offset + name_len > (uint64_t)size) {
        return 0;
    }
    out->kind = record[INFR_FMT_META_RECORD_KIND_OFFSET];
    out->flags = record[INFR_FMT_META_RECORD_FLAGS_OFFSET];
    out->version = rd16(record + INFR_FMT_META_RECORD_VERSION_OFFSET);
    out->name_len = (uint16_t)name_len;
    out->name = (const char *)(meta + *offset);
    *offset += name_len;
    if (*offset + payload_len > (uint64_t)size) {
        return 0;
    }
    out->payload_len = payload_len;
    out->payload = payload_len == 0U ? NULL : (meta + *offset);
    *offset += payload_len;
    return 1;
}

static int table_has_name(const char *name, uint32_t name_len, const char *const *table, uint32_t count) {
    uint32_t i;
    for (i = 0U; i < count; ++i) {
        if (strlen(table[i]) == name_len && /* DevSkim: ignore DS140021 */
            memcmp(table[i], name, name_len) == 0) {
            return 1;
        }
    }
    return 0;
}

static const infr_fmt_feature_row *table_find_row(const char *name, uint32_t name_len,
                                                  const infr_fmt_feature_row *table, uint32_t count) {
    uint32_t i;
    for (i = 0U; i < count; ++i) {
        if (strlen(table[i].name) == name_len && /* DevSkim: ignore DS140021 */
            memcmp(table[i].name, name, name_len) == 0) {
            return &table[i];
        }
    }
    return NULL;
}

/**
 * @brief [en] Implements the public `infr_container_crc32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_crc32` API。
 * @since 0.1.0
 * @attacher
 */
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

/**
 * @brief [en] Implements the public `infr_container_open` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_open` API。
 * @since 0.1.0
 * @attacher
 */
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
    int meta_seen = 0;

    if (why != NULL) {
        *why = NULL;
    }
    if (out == NULL || file == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    if (len < INFR_CONTAINER_HEADER_FIXED) {
        return refuse(why, "shorter than the fixed header", INFR_ERR_BUFFER_TOO_SMALL);
    }
    if (memcmp(file + HEADER_MAGIC, kContainerMagic, sizeof kContainerMagic) != 0) {
        return refuse(why, "magic is not INFR", INFR_ERR_UNSUPPORTED);
    }
    /* Container version 0 is the only one this reader implements. `INFR_ERR_UNSUPPORTED` and not a
     * malformed-file status: a future version is a document this reader has not read, not a
     * document that is wrong.
     *
     * 本读取器只实现容器版本 0。用 `INFR_ERR_UNSUPPORTED` 而不是"文件坏了"那一类：将来的版本是
     * 本读取器还没读过的文档，不是写错的文档。 */
    if (rd16(file + HEADER_VERSION) != INFR_FMT_CONTAINER_VERSION) {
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

        if (type == (uint32_t)INFR_FMT_SECTION_META) {
            uint32_t ignored_count = 0U;
            if (meta_seen != 0) {
                return refuse(why, "duplicate META section", INFR_ERR_INVALID_ARGUMENT);
            }
            meta_seen = 1;
            {
                const infr_status meta_status = meta_validate_payload(payload, size, &ignored_count, why);
                if (meta_status != INFR_OK) {
                    return meta_status;
                }
            }
            continue;
        }
        if (type == (uint32_t)INFR_FMT_SECTION_GRAPH) {
            uint32_t crc = rd32(entry + ENTRY_CRC);

            if (graph_seen != 0) {
                return refuse(why, "duplicate GRAPH section", INFR_ERR_INVALID_ARGUMENT);
            }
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
        if (type < (uint32_t)INFR_FMT_SECTION_META || type > (uint32_t)INFR_FMT_SECTION_CHECKSUM) {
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
        if ((flags & SECTION_FLAG_REQUIRED) != 0U && type != (uint32_t)INFR_FMT_SECTION_META &&
            type != (uint32_t)INFR_FMT_SECTION_CHECKSUM) {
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

/**
 * @brief [en] Implements the public `infr_container_find_section` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_find_section` API。
 * @since 0.1.0
 * @attacher
 */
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
#define CONTAINER_ALIGN INFR_FMT_CONTAINER_ALIGN

/**
 * @brief [en] Implements the public `infr_container_kind` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_kind` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_kind(const infr_container *container, infr_model_kind *kind, const char **why) {
    infr_container_section plan;
    int is_sequence;

    if (why != NULL) {
        *why = NULL;
    }
    if ((container == NULL) || (kind == NULL)) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    /* The plan section is a hint, so its payload is the only place a sequence marker may live
     * without changing the wire layout. A plan shorter than the marker is a hints-only plan: no
     * marker, no sequence.
     *
     * plan 段是提示，所以序列标记只能住在它的载荷里而不改动 wire 布局。短于标记长度的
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

/**
 * @brief [en] Implements the public `infr_container_required` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_required` API。
 * @since 0.1.0
 * @attacher
 */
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

/**
 * @brief [en] Implements the public `infr_container_build` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_build` API。
 * @since 0.1.0
 * @attacher
 */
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
    wr16(file + HEADER_VERSION, (uint16_t)INFR_FMT_CONTAINER_VERSION);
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

/**
 * @brief [en] Implements the public `infr_container_meta_count` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_meta_count` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_meta_count(const infr_container *container, uint32_t *count, const char **why) {
    const unsigned char *meta = NULL;
    uint32_t size = 0U;
    uint32_t parsed = 0U;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if (container == NULL || count == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = meta_section_view(container, &meta, &size);
    if (status != INFR_OK) {
        return status;
    }
    if (meta == NULL || !meta_is_structured(meta, size)) {
        *count = 0U;
        return INFR_OK;
    }
    status = meta_validate_payload(meta, size, &parsed, why);
    if (status != INFR_OK) {
        return status;
    }
    *count = parsed;
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_container_meta_at` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_meta_at` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_meta_at(const infr_container *container, uint32_t index, infr_meta_record *record,
                                   const char **why) {
    const unsigned char *meta = NULL;
    uint32_t size = 0U;
    uint32_t count = 0U;
    uint64_t offset;
    uint32_t i;
    infr_meta_record current;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if (container == NULL || record == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = meta_section_view(container, &meta, &size);
    if (status != INFR_OK) {
        return status;
    }
    if (meta == NULL || !meta_is_structured(meta, size)) {
        return refuse(why, "container has no structured self-description", INFR_ERR_INVALID_ARGUMENT);
    }
    status = meta_validate_payload(meta, size, &count, why);
    if (status != INFR_OK) {
        return status;
    }
    if (index >= count) {
        return refuse(why, "metadata record index is out of range", INFR_ERR_INVALID_ARGUMENT);
    }
    offset = INFR_FMT_META_HEADER_SIZE;
    for (i = 0U; i <= index; ++i) {
        if (!meta_next_record(meta, size, &offset, &current)) {
            return refuse(why, "metadata record cannot be walked", INFR_ERR_INVALID_ARGUMENT);
        }
    }
    *record = current;
    return INFR_OK;
}

/* The format manifest owns the payload offsets; the public header owns the
 * descriptor byte count. This fails the build if the two ever drift.
 *
 * 线格式 manifest 拥有载荷偏移，公开头拥有描述符字节数；两者一旦分叉，
 * 就在这里编译失败。 */
typedef char
    infr_container_extension_desc_size_check[(INFR_FMT_EXT_DESC_SIZE == INFR_EXTENSION_DESCRIPTOR_BYTES) ? 1 : -1];

static void copy_extension_text(char *dst, size_t capacity, const unsigned char *src, size_t len) {
    size_t i;
    for (i = 0U; i < len; ++i) {
        dst[i] = (char)src[i];
    }
    for (; i < capacity; ++i) {
        dst[i] = '\0';
    }
}

/**
 * @brief [en] Implements the public `infr_container_extension_find` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_extension_find` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_extension_find(const infr_container *container, const char *name, uint32_t name_len,
                                          infr_extension_descriptor *out, const char **why) {
    const unsigned char *meta = NULL;
    uint32_t size = 0U;
    uint32_t count = 0U;
    uint32_t i;
    uint64_t offset;
    infr_meta_record record;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if ((container == NULL) || (name == NULL) || (out == NULL) || (name_len == 0U)) {
        return refuse(why, "null argument or empty extension name", INFR_ERR_INVALID_ARGUMENT);
    }
    status = meta_section_view(container, &meta, &size);
    if (status != INFR_OK) {
        return status;
    }
    if ((meta == NULL) || !meta_is_structured(meta, size)) {
        return refuse(why, "container has no structured self-description", INFR_ERR_UNSUPPORTED);
    }
    status = meta_validate_payload(meta, size, &count, why);
    if (status != INFR_OK) {
        return status;
    }
    offset = INFR_FMT_META_HEADER_SIZE;
    for (i = 0U; i < count; ++i) {
        uint16_t kind;
        uint16_t flags;
        uint16_t element_bits;
        uint16_t pack_bits;
        uint16_t group_size;
        size_t cap_len;
        size_t j;
        int cap_terminated = 0;
        if (!meta_next_record(meta, size, &offset, &record)) {
            return refuse(why, "metadata record cannot be walked", INFR_ERR_INVALID_ARGUMENT);
        }
        if ((record.kind != INFR_FMT_META_KIND_EXTENSION) || (record.name_len != name_len) ||
            (memcmp(record.name, name, name_len) != 0)) {
            continue;
        }
        if (record.payload_len != INFR_EXTENSION_DESCRIPTOR_BYTES) {
            return refuse(why, "extension descriptor payload has the wrong size", INFR_ERR_UNSUPPORTED);
        }
        if (record.name_len > (sizeof(out->name) - 1U)) {
            return refuse(why, "extension name is too long", INFR_ERR_UNSUPPORTED);
        }
        memset(out, 0, sizeof(*out));
        kind = rd16(record.payload + INFR_FMT_EXT_DESC_KIND_OFFSET);
        flags = rd16(record.payload + INFR_FMT_EXT_DESC_FLAGS_OFFSET);
        element_bits = rd16(record.payload + INFR_FMT_EXT_DESC_ELEMENT_BITS_OFFSET);
        pack_bits = rd16(record.payload + INFR_FMT_EXT_DESC_PACK_BITS_OFFSET);
        group_size = rd16(record.payload + INFR_FMT_EXT_DESC_GROUP_SIZE_OFFSET);
        if (rd16(record.payload + INFR_FMT_EXT_DESC_RESERVED_OFFSET) != 0U) {
            return refuse(why, "extension descriptor reserved field is nonzero", INFR_ERR_UNSUPPORTED);
        }
        if ((kind != (uint16_t)INFR_EXTENSION_DTYPE) && (kind != (uint16_t)INFR_EXTENSION_WEIGHT_FORMAT)) {
            return refuse(why, "extension descriptor kind is unknown", INFR_ERR_UNSUPPORTED);
        }
        if ((element_bits == 0U) || (element_bits > 64U)) {
            return refuse(why, "extension descriptor element_bits is outside 1..64", INFR_ERR_UNSUPPORTED);
        }
        cap_len = INFR_FMT_EXT_DESC_CAPABILITY_WIDTH;
        for (j = 0U; j < cap_len; ++j) {
            if (record.payload[INFR_FMT_EXT_DESC_CAPABILITY_OFFSET + j] == 0U) {
                cap_terminated = 1;
                cap_len = j;
                break;
            }
        }
        if (cap_terminated == 0) {
            return refuse(why, "extension capability is not NUL-terminated", INFR_ERR_UNSUPPORTED);
        }
        if (cap_len == 0U) {
            return refuse(why, "extension capability is empty", INFR_ERR_UNSUPPORTED);
        }
        out->struct_size = (uint32_t)sizeof(*out);
        out->version = record.version;
        out->kind = (infr_extension_kind)kind;
        out->flags = flags;
        out->element_bits = element_bits;
        out->pack_bits = pack_bits;
        out->group_size = group_size;
        copy_extension_text(out->name, sizeof(out->name), (const unsigned char *)record.name, record.name_len);
        copy_extension_text(out->capability, sizeof(out->capability),
                            record.payload + INFR_FMT_EXT_DESC_CAPABILITY_OFFSET, cap_len);
        return INFR_OK;
    }
    return refuse(why, "extension record not found", INFR_ERR_UNSUPPORTED);
}

/* ------------------------------------------------------------------------------------------------
 * Optional external-weight table (`INFR_SECTION_TENSORS`, ADR-E3).
 *
 * The table is a declaration, not a payload: offsets are relative to caller-owned memory, so the
 * reader can validate all of its arithmetic and CRC32 without allocating or retaining that memory.
 * Unknown magic/schema/flags are refused rather than skipped for the same reason the container
 * refuses unknown sections -- a table with a meaning this reader does not understand must not be
 * mistaken for an empty one.
 *
 * 可选外部权重表（`INFR_SECTION_TENSORS`，ADR-E3）。表是声明而不是载荷：偏移相对于调用方内存，
 * 因此读取器不分配、不保留内存也能校验全部算术与 CRC32。未知魔数/schema/标志一律拒绝，理由与
 * 容器拒绝未知段相同——读不懂其含义的表不能被误当成空表。
 * ---------------------------------------------------------------------------------------------- */
static infr_status tensors_section_view(const infr_container *container, const unsigned char **data, uint32_t *size,
                                        const char **why) {
    uint32_t i;
    int seen = 0;

    *data = NULL;
    *size = 0U;
    for (i = 0U; i < container->section_count; ++i) {
        const unsigned char *entry =
            container->bytes + INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * (uint64_t)i);
        uint64_t offset;
        uint64_t section_size;
        uint32_t crc;
        const unsigned char *payload;

        if (rd32(entry + ENTRY_TYPE) != (uint32_t)INFR_FMT_SECTION_TENSORS) {
            continue;
        }
        if (seen != 0) {
            return refuse(why, "duplicate TENSORS section", INFR_ERR_INVALID_ARGUMENT);
        }
        seen = 1;
        offset = rd64(entry + ENTRY_OFFSET);
        section_size = rd64(entry + ENTRY_SIZE);
        crc = rd32(entry + ENTRY_CRC);
        if ((section_size > (uint64_t)UINT32_MAX) || (offset > (uint64_t)container->len) ||
            (section_size > (uint64_t)container->len - offset)) {
            return refuse(why, "TENSORS section escapes the container", INFR_ERR_INVALID_ARGUMENT);
        }
        payload = container->bytes + offset;
        if (infr_container_crc32(payload, (uint32_t)section_size) != crc) {
            return refuse(why, "TENSORS section CRC32 mismatch", INFR_ERR_INVALID_ARGUMENT);
        }
        *data = payload;
        *size = (uint32_t)section_size;
    }
    return INFR_OK;
}

static infr_status tensors_validate(const unsigned char *data, uint32_t size, uint32_t *record_count,
                                    const char **why) {
    uint32_t i;
    uint64_t total;

    if (record_count != NULL) {
        *record_count = 0U;
    }
    if ((data == NULL) || (size == 0U)) {
        return INFR_OK;
    }
    if (size < INFR_FMT_TENSORS_HEADER_SIZE) {
        return refuse(why, "external weight table header is truncated", INFR_ERR_INVALID_ARGUMENT);
    }
    if (memcmp(data, kInfrFmtTensorsMagic, sizeof kInfrFmtTensorsMagic) != 0) {
        return refuse(why, "external weight table magic is not supported", INFR_ERR_UNSUPPORTED);
    }
    if (rd16(data + INFR_FMT_TENSORS_HEADER_SCHEMA_VERSION_OFFSET) != INFR_FMT_TENSORS_SCHEMA_VERSION) {
        return refuse(why, "external weight table schema version is not supported", INFR_ERR_UNSUPPORTED);
    }
    if (rd16(data + INFR_FMT_TENSORS_HEADER_HEADER_SIZE_OFFSET) != INFR_FMT_TENSORS_HEADER_SIZE) {
        return refuse(why, "external weight table header_size is invalid", INFR_ERR_INVALID_ARGUMENT);
    }
    total = (uint64_t)INFR_FMT_TENSORS_HEADER_SIZE;
    {
        uint32_t count = rd32(data + INFR_FMT_TENSORS_HEADER_RECORD_COUNT_OFFSET);
        if (count > (uint32_t)INFR_FMT_TENSORS_MAX_RECORDS) {
            return refuse(why, "external weight table record count exceeds the ceiling", INFR_ERR_UNSUPPORTED);
        }
        total += (uint64_t)count * (uint64_t)INFR_FMT_TENSORS_RECORD_STRIDE;
        if (total != (uint64_t)size) {
            return refuse(why, "external weight table length does not match its record count",
                          INFR_ERR_INVALID_ARGUMENT);
        }
        for (i = 0U; i < count; ++i) {
            const unsigned char *record =
                data + INFR_FMT_TENSORS_HEADER_SIZE + (INFR_FMT_TENSORS_RECORD_STRIDE * (uint64_t)i);
            uint32_t flags = rd32(record + INFR_FMT_TENSORS_RECORD_FLAGS_OFFSET);
            uint64_t offset = rd64(record + INFR_FMT_TENSORS_RECORD_OFFSET_OFFSET);
            uint64_t length = rd64(record + INFR_FMT_TENSORS_RECORD_LENGTH_OFFSET);
            uint32_t slot_index = rd32(record + INFR_FMT_TENSORS_RECORD_SLOT_INDEX_OFFSET);
            uint32_t reserved = rd32(record + INFR_FMT_TENSORS_RECORD_RESERVED_OFFSET);
            uint32_t j;

            if ((flags & ~((uint32_t)INFR_FMT_TENSORS_FLAG_EXTERNAL)) != 0U) {
                return refuse(why, "external weight record flags are unknown", INFR_ERR_UNSUPPORTED);
            }
            if (reserved != 0U) {
                return refuse(why, "external weight record reserved field is not zero", INFR_ERR_INVALID_ARGUMENT);
            }
            if (length == 0U) {
                return refuse(why, "external weight record length is zero", INFR_ERR_INVALID_ARGUMENT);
            }
            if (length > (uint64_t)UINT32_MAX) {
                return refuse(why, "external weight record length exceeds 32-bit range", INFR_ERR_UNSUPPORTED);
            }
            if (offset > (UINT64_MAX - length)) {
                return refuse(why, "external weight range overflows", INFR_ERR_INVALID_ARGUMENT);
            }
            for (j = 0U; j < i; ++j) {
                const unsigned char *prior =
                    data + INFR_FMT_TENSORS_HEADER_SIZE + (INFR_FMT_TENSORS_RECORD_STRIDE * (uint64_t)j);
                if (rd32(prior + INFR_FMT_TENSORS_RECORD_SLOT_INDEX_OFFSET) == slot_index) {
                    return refuse(why, "duplicate external weight slot index", INFR_ERR_INVALID_ARGUMENT);
                }
            }
        }
        if (record_count != NULL) {
            *record_count = count;
        }
    }
    return INFR_OK;
}

static void tensors_read_record(const unsigned char *data, uint32_t index, infr_external_weight *out) {
    const unsigned char *record =
        data + INFR_FMT_TENSORS_HEADER_SIZE + (INFR_FMT_TENSORS_RECORD_STRIDE * (uint64_t)index);
    out->slot_index = rd32(record + INFR_FMT_TENSORS_RECORD_SLOT_INDEX_OFFSET);
    out->flags = rd32(record + INFR_FMT_TENSORS_RECORD_FLAGS_OFFSET);
    out->offset = rd64(record + INFR_FMT_TENSORS_RECORD_OFFSET_OFFSET);
    out->length = rd64(record + INFR_FMT_TENSORS_RECORD_LENGTH_OFFSET);
    out->crc32 = rd32(record + INFR_FMT_TENSORS_RECORD_CRC32_OFFSET);
}

/**
 * @brief [en] Implements the public `infr_container_external_count` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_external_count` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_external_count(const infr_container *container, uint32_t *count, const char **why) {
    const unsigned char *data = NULL;
    uint32_t size = 0U;
    uint32_t records = 0U;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if ((container == NULL) || (container->bytes == NULL) || (count == NULL)) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = tensors_section_view(container, &data, &size, why);
    if (status != INFR_OK) {
        return status;
    }
    status = tensors_validate(data, size, &records, why);
    if (status != INFR_OK) {
        return status;
    }
    *count = records;
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_container_external_at` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_external_at` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_external_at(const infr_container *container, uint32_t index, infr_external_weight *out,
                                       const char **why) {
    const unsigned char *data = NULL;
    uint32_t size = 0U;
    uint32_t records = 0U;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if ((container == NULL) || (container->bytes == NULL) || (out == NULL)) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = tensors_section_view(container, &data, &size, why);
    if (status != INFR_OK) {
        return status;
    }
    if ((data == NULL) || (size == 0U)) {
        return refuse(why, "container has no external weight table", INFR_ERR_INVALID_ARGUMENT);
    }
    status = tensors_validate(data, size, &records, why);
    if (status != INFR_OK) {
        return status;
    }
    if (index >= records) {
        return refuse(why, "external weight index is out of range", INFR_ERR_INVALID_ARGUMENT);
    }
    tensors_read_record(data, index, out);
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_container_external_verify` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_external_verify` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_external_verify(const infr_container *container, uint32_t index, const void *memory,
                                           uint64_t memory_len, const char **why) {
    infr_external_weight record;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if ((container == NULL) || (container->bytes == NULL) || (memory == NULL)) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = infr_container_external_at(container, index, &record, why);
    if (status != INFR_OK) {
        return status;
    }
    if ((record.offset > memory_len) || (record.length > (memory_len - record.offset))) {
        return refuse(why, "external weight range runs past caller memory", INFR_ERR_BUFFER_TOO_SMALL);
    }
    if (record.offset > (uint64_t)SIZE_MAX) {
        return refuse(why, "external weight offset exceeds the address space", INFR_ERR_BUFFER_TOO_SMALL);
    }
    if (infr_container_crc32((const unsigned char *)memory + (size_t)record.offset, (uint32_t)record.length) !=
        record.crc32) {
        return refuse(why, "external weight CRC32 mismatch", INFR_ERR_INVALID_ARGUMENT);
    }
    return INFR_OK;
}

/* ------------------------------------------------------------------------------------------------
 * Optional advisory plan hint (`INFR_SECTION_PLAN`, format v8 / ADR-E3).
 *
 * The payload is a fixed 32-byte header with an `INFRPLAN` magic; empty, opaque or `INFRSEQ`
 * payloads remain valid legacy plan data and simply report "no structured hint". Every value is
 * advisory: the reader checks structure and section CRC32, never pretending the hint is enforced.
 *
 * 可选计划提示（`INFR_SECTION_PLAN`，格式 v8 / ADR-E3）。载荷是一个带 `INFRPLAN` 魔数的固定
 * 32 字节头；空、不透明或 `INFRSEQ` 载荷仍是合法的旧式 plan 数据，只报告"没有结构化提示"。
 * 所有值都是提示：读取器校验结构与段 CRC32，绝不假装提示被强制执行。
 * ---------------------------------------------------------------------------------------------- */
static infr_status plan_section_view(const infr_container *container, const unsigned char **data, uint32_t *size,
                                     const char **why) {
    uint32_t i;
    int seen = 0;

    *data = NULL;
    *size = 0U;
    for (i = 0U; i < container->section_count; ++i) {
        const unsigned char *entry =
            container->bytes + INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * (uint64_t)i);
        uint64_t offset;
        uint64_t section_size;
        uint32_t crc;
        const unsigned char *payload;

        if (rd32(entry + ENTRY_TYPE) != (uint32_t)INFR_FMT_SECTION_PLAN) {
            continue;
        }
        if (seen != 0) {
            return refuse(why, "duplicate plan-hint section", INFR_ERR_INVALID_ARGUMENT);
        }
        seen = 1;
        offset = rd64(entry + ENTRY_OFFSET);
        section_size = rd64(entry + ENTRY_SIZE);
        crc = rd32(entry + ENTRY_CRC);
        if ((section_size > (uint64_t)UINT32_MAX) || (offset > (uint64_t)container->len) ||
            (section_size > (uint64_t)container->len - offset)) {
            return refuse(why, "plan-hint section escapes the container", INFR_ERR_INVALID_ARGUMENT);
        }
        payload = container->bytes + offset;
        if (infr_container_crc32(payload, (uint32_t)section_size) != crc) {
            return refuse(why, "plan-hint section CRC32 mismatch", INFR_ERR_INVALID_ARGUMENT);
        }
        *data = payload;
        *size = (uint32_t)section_size;
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_container_plan_hint` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_plan_hint` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_plan_hint(const infr_container *container, infr_plan_hint *out, const char **why) {
    const unsigned char *data = NULL;
    uint32_t size = 0U;
    infr_status status;
    uint32_t flags;
    uint16_t schema;

    if (why != NULL) {
        *why = NULL;
    }
    if ((container == NULL) || (container->bytes == NULL) || (out == NULL)) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = plan_section_view(container, &data, &size, why);
    if (status != INFR_OK) {
        return status;
    }
    if ((data == NULL) || (size == 0U) || (size < sizeof kInfrFmtPlanMagic) ||
        (memcmp(data, kInfrFmtPlanMagic, sizeof kInfrFmtPlanMagic) != 0)) {
        return refuse(why, "container has no structured plan hint", INFR_ERR_UNSUPPORTED);
    }
    if (size < INFR_FMT_PLAN_HEADER_SIZE) {
        return refuse(why, "plan hint header is truncated", INFR_ERR_INVALID_ARGUMENT);
    }
    schema = rd16(data + INFR_FMT_PLAN_HEADER_SCHEMA_VERSION_OFFSET);
    if (schema != INFR_FMT_PLAN_SCHEMA_VERSION) {
        return refuse(why, "plan hint schema version is not supported", INFR_ERR_UNSUPPORTED);
    }
    if (rd16(data + INFR_FMT_PLAN_HEADER_HEADER_SIZE_OFFSET) != INFR_FMT_PLAN_HEADER_SIZE) {
        return refuse(why, "plan hint header_size is invalid", INFR_ERR_INVALID_ARGUMENT);
    }
    if (size != INFR_FMT_PLAN_HEADER_SIZE) {
        return refuse(why, "trailing bytes after plan hint", INFR_ERR_INVALID_ARGUMENT);
    }
    flags = rd32(data + INFR_FMT_PLAN_HEADER_FLAGS_OFFSET);
    if (flags != 0U) {
        return refuse(why, "plan hint flags are unknown", INFR_ERR_UNSUPPORTED);
    }
    if (rd32(data + INFR_FMT_PLAN_HEADER_RESERVED_OFFSET) != 0U) {
        return refuse(why, "plan hint reserved field is not zero", INFR_ERR_INVALID_ARGUMENT);
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->version = schema;
    out->flags = flags;
    out->slot_count = rd32(data + INFR_FMT_PLAN_HEADER_SLOT_COUNT_OFFSET);
    out->node_count = rd32(data + INFR_FMT_PLAN_HEADER_NODE_COUNT_OFFSET);
    out->workspace_bytes = rd32(data + INFR_FMT_PLAN_HEADER_WORKSPACE_BYTES_OFFSET);
    return INFR_OK;
}

/* -----------------------------------------------------------------------------
-------------------
 * Bounded shape table (`INFR_FMT_META_KIND_SHAPE_TABLE`, structure class E / ADR-E9 ).
 *
 * The record carries a finite, bounded list of allowed shapes: a 16-byte header (magic `INFRCHPS`,
 * schema, header size, entry count), then per entry a u32 override count and that many 24-byte
 * slot overrides (slot index, rank, four dims).  Nothing here allocates: every count is compared
 * against the payload bytes that are actually there, and the entry count is capped by
 * `INFR_SHAPE_TABLE_MAX_ENTRIES`.
 *
 * 有界形状表（`INFR_FMT_META_KIND_SHAPE_TABLE`，结构 E 类 / ADR-E9）。记录携带一份有限、有界的
 * 允许形状表：16 字节头（魔数 `INFRCHPS`、schema、头长度、表项数），随后每个表项是一个 u32
 * 覆盖计数与那么多条 24 字节槽覆盖（槽下标、秩、四个 dim）。这里不分配任何内存：每个计数都
 * 对着实际存在的载荷字节比对，表项数受 `INFR_SHAPE_TABLE_MAX_ENTRIES` 限制。
 * -----------------------------------------------------------------------------
----------------- */
typedef char
    infr_container_shape_max_check[(INFR_FMT_SHAPE_TABLE_MAX_ENTRIES == INFR_SHAPE_TABLE_MAX_ENTRIES) ? 1 : -1];

static infr_status shape_table_payload_view(const infr_container *container, const unsigned char **payload,
                                            uint32_t *size, const char **why) {
    const unsigned char *meta = NULL;
    uint32_t meta_size = 0U;
    uint32_t count = 0U;
    uint64_t offset;
    uint32_t i;
    infr_meta_record record;
    infr_status status;
    int seen = 0;

    *payload = NULL;
    *size = 0U;
    if (container == NULL || container->bytes == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = meta_section_view(container, &meta, &meta_size);
    if (status != INFR_OK) {
        return status;
    }
    if (meta == NULL || !meta_is_structured(meta, meta_size)) {
        return refuse(why, "container has no bounded shape table", INFR_ERR_UNSUPPORTED);
    }
    status = meta_validate_payload(meta, meta_size, &count, why);
    if (status != INFR_OK) {
        return status;
    }
    offset = INFR_FMT_META_HEADER_SIZE;
    for (i = 0U; i < count; ++i) {
        if (!meta_next_record(meta, meta_size, &offset, &record)) {
            return refuse(why, "metadata record cannot be walked", INFR_ERR_INVALID_ARGUMENT);
        }
        if (record.kind != INFR_FMT_META_KIND_SHAPE_TABLE) {
            continue;
        }
        if (seen != 0) {
            return refuse(why, "duplicate shape_table metadata record", INFR_ERR_INVALID_ARGUMENT);
        }
        seen = 1;
        if (record.version != INFR_FMT_SHAPE_TABLE_SCHEMA_VERSION) {
            return refuse(why, "shape_table record version is not supported", INFR_ERR_UNSUPPORTED);
        }
        *payload = record.payload;
        *size = record.payload_len;
    }
    if (seen == 0) {
        return refuse(why, "container has no bounded shape table", INFR_ERR_UNSUPPORTED);
    }
    return INFR_OK;
}

static infr_status shape_table_validate_payload(const unsigned char *payload, uint32_t size, uint32_t *entry_count_out,
                                                const char **why) {
    uint32_t header_size;
    uint32_t entries;
    uint64_t offset;
    uint32_t i;

    if (payload == NULL || size < INFR_FMT_SHAPE_TABLE_HEADER_SIZE) {
        return refuse(why, "shape table header is truncated", INFR_ERR_INVALID_ARGUMENT);
    }
    if (memcmp(payload, kInfrFmtShapeTableMagic, sizeof kInfrFmtShapeTableMagic) != 0) {
        return refuse(why, "shape table magic is not INFRCHPS", INFR_ERR_INVALID_ARGUMENT);
    }
    if (rd16(payload + INFR_FMT_SHAPE_TABLE_HEADER_SCHEMA_VERSION_OFFSET) != INFR_FMT_SHAPE_TABLE_SCHEMA_VERSION) {
        return refuse(why, "shape table schema version is not supported", INFR_ERR_UNSUPPORTED);
    }
    header_size = rd16(payload + INFR_FMT_SHAPE_TABLE_HEADER_HEADER_SIZE_OFFSET);
    if (header_size != INFR_FMT_SHAPE_TABLE_HEADER_SIZE) {
        return refuse(why, "shape table header_size is invalid", INFR_ERR_INVALID_ARGUMENT);
    }
    entries = rd32(payload + INFR_FMT_SHAPE_TABLE_HEADER_ENTRY_COUNT_OFFSET);
    if (entries == 0U || entries > INFR_SHAPE_TABLE_MAX_ENTRIES) {
        return refuse(why, "shape table entry_count is outside the bounded range", INFR_ERR_INVALID_ARGUMENT);
    }
    offset = header_size;
    for (i = 0U; i < entries; ++i) {
        uint32_t overrides;
        uint32_t j;
        uint32_t previous = 0U;

        if (offset + INFR_FMT_SHAPE_TABLE_ENTRY_COUNT_WIDTH > (uint64_t)size) {
            return refuse(why, "shape table entry count runs past the payload", INFR_ERR_INVALID_ARGUMENT);
        }
        overrides = rd32(payload + (size_t)offset);
        offset += INFR_FMT_SHAPE_TABLE_ENTRY_COUNT_WIDTH;
        if (overrides == 0U || offset + ((uint64_t)overrides * INFR_FMT_SHAPE_TABLE_OVERRIDE_STRIDE) > (uint64_t)size) {
            return refuse(why, "shape table overrides run past the payload", INFR_ERR_INVALID_ARGUMENT);
        }
        for (j = 0U; j < overrides; ++j) {
            const unsigned char *at = payload + (size_t)offset;
            const uint32_t slot_index = rd32(at + INFR_FMT_SHAPE_TABLE_OVERRIDE_SLOT_INDEX_OFFSET);
            const uint32_t rank = rd32(at + INFR_FMT_SHAPE_TABLE_OVERRIDE_RANK_OFFSET);
            uint64_t elements = 1U;
            uint32_t axis;

            if (rank == 0U || rank > 4U) {
                return refuse(why, "shape table override rank is outside 1..4", INFR_ERR_INVALID_ARGUMENT);
            }
            if (j != 0U && slot_index <= previous) {
                return refuse(why, "shape table overrides are not in strictly ascending slot order",
                              INFR_ERR_INVALID_ARGUMENT);
            }
            previous = slot_index;
            for (axis = 0U; axis < 4U; ++axis) {
                const uint32_t dim = rd32(at + INFR_FMT_SHAPE_TABLE_OVERRIDE_DIMS_OFFSET + (4U * axis));
                if (axis < rank) {
                    if (dim == 0U) {
                        return refuse(why, "shape table override dim is zero", INFR_ERR_INVALID_ARGUMENT);
                    }
                    elements *= dim;
                    if (elements > (uint64_t)UINT32_MAX) {
                        return refuse(why, "shape table override element count overflows uint32",
                                      INFR_ERR_INVALID_ARGUMENT);
                    }
                } else if (dim != 0U) {
                    return refuse(why, "shape table override padding dim is not zero", INFR_ERR_INVALID_ARGUMENT);
                }
            }
            offset += INFR_FMT_SHAPE_TABLE_OVERRIDE_STRIDE;
        }
    }
    if (offset != (uint64_t)size) {
        return refuse(why, "trailing bytes after the shape table", INFR_ERR_INVALID_ARGUMENT);
    }
    *entry_count_out = entries;
    return INFR_OK;
}

static infr_status shape_table_entry_view(const unsigned char *payload, uint32_t shape_index,
                                          const unsigned char **overrides, uint32_t *override_count, const char **why) {
    const uint32_t entries = rd32(payload + INFR_FMT_SHAPE_TABLE_HEADER_ENTRY_COUNT_OFFSET);
    uint64_t offset = INFR_FMT_SHAPE_TABLE_HEADER_SIZE;
    uint32_t i;

    if (shape_index >= entries) {
        return refuse(why, "shape table shape index is out of range", INFR_ERR_INVALID_ARGUMENT);
    }
    for (i = 0U; i <= shape_index; ++i) {
        const uint32_t count = rd32(payload + (size_t)offset);
        offset += INFR_FMT_SHAPE_TABLE_ENTRY_COUNT_WIDTH;
        if (i == shape_index) {
            *overrides = payload + (size_t)offset;
            *override_count = count;
            return INFR_OK;
        }
        offset += (uint64_t)count * INFR_FMT_SHAPE_TABLE_OVERRIDE_STRIDE;
    }
    return refuse(why, "shape table entry cannot be walked", INFR_ERR_INVALID_ARGUMENT);
}

/**
 * @brief [en] Implements the public `infr_container_shape_table_count` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_shape_table_count` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_shape_table_count(const infr_container *container, uint32_t *count, const char **why) {
    const unsigned char *payload = NULL;
    uint32_t size = 0U;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if (container == NULL || count == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = shape_table_payload_view(container, &payload, &size, why);
    if (status != INFR_OK) {
        return status;
    }
    return shape_table_validate_payload(payload, size, count, why);
}

/**
 * @brief [en] Implements the public `infr_container_shape_slot_count` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_shape_slot_count` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_shape_slot_count(const infr_container *container, uint32_t shape_index, uint32_t *count,
                                            const char **why) {
    const unsigned char *payload = NULL;
    const unsigned char *overrides = NULL;
    uint32_t size = 0U;
    uint32_t entries = 0U;
    uint32_t overrides_count = 0U;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if (container == NULL || count == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = shape_table_payload_view(container, &payload, &size, why);
    if (status != INFR_OK) {
        return status;
    }
    status = shape_table_validate_payload(payload, size, &entries, why);
    if (status != INFR_OK) {
        return status;
    }
    status = shape_table_entry_view(payload, shape_index, &overrides, &overrides_count, why);
    if (status != INFR_OK) {
        return status;
    }
    *count = overrides_count;
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_container_shape_slot_at` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_shape_slot_at` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_shape_slot_at(const infr_container *container, uint32_t shape_index, uint32_t override_index,
                                         infr_shape_override *out, const char **why) {
    const unsigned char *payload = NULL;
    const unsigned char *overrides = NULL;
    uint32_t size = 0U;
    uint32_t entries = 0U;
    uint32_t overrides_count = 0U;
    uint32_t axis;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if (container == NULL || out == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = shape_table_payload_view(container, &payload, &size, why);
    if (status != INFR_OK) {
        return status;
    }
    status = shape_table_validate_payload(payload, size, &entries, why);
    if (status != INFR_OK) {
        return status;
    }
    status = shape_table_entry_view(payload, shape_index, &overrides, &overrides_count, why);
    if (status != INFR_OK) {
        return status;
    }
    if (override_index >= overrides_count) {
        return refuse(why, "shape table override index is out of range", INFR_ERR_INVALID_ARGUMENT);
    }
    {
        const unsigned char *at = overrides + ((size_t)override_index * INFR_FMT_SHAPE_TABLE_OVERRIDE_STRIDE);
        out->slot_index = rd32(at + INFR_FMT_SHAPE_TABLE_OVERRIDE_SLOT_INDEX_OFFSET);
        out->rank = rd32(at + INFR_FMT_SHAPE_TABLE_OVERRIDE_RANK_OFFSET);
        for (axis = 0U; axis < 4U; ++axis) {
            out->dims[axis] = rd32(at + INFR_FMT_SHAPE_TABLE_OVERRIDE_DIMS_OFFSET + (4U * axis));
        }
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_container_check_requirements` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_container_check_requirements` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_container_check_requirements(const infr_container *container, infr_capability_gap *gap,
                                              const char **why) {
    const unsigned char *meta = NULL;
    uint32_t size = 0U;
    uint32_t count = 0U;
    uint32_t i;
    uint64_t offset;
    infr_meta_record record;
    infr_status status;

    if (why != NULL) {
        *why = NULL;
    }
    if (gap != NULL) {
        memset(gap, 0, sizeof(*gap));
    }
    if (container == NULL) {
        return refuse(why, "null argument", INFR_ERR_INVALID_ARGUMENT);
    }
    status = meta_section_view(container, &meta, &size);
    if (status != INFR_OK) {
        return status;
    }
    if (meta == NULL || !meta_is_structured(meta, size)) {
        return INFR_OK;
    }
    status = meta_validate_payload(meta, size, &count, why);
    if (status != INFR_OK) {
        return status;
    }
    offset = INFR_FMT_META_HEADER_SIZE;
    for (i = 0U; i < count; ++i) {
        uint32_t supported = 0U;
        int known = 0;
        const char *reason = NULL;

        if (!meta_next_record(meta, size, &offset, &record)) {
            return refuse(why, "metadata record cannot be walked", INFR_ERR_INVALID_ARGUMENT);
        }
        switch (record.kind) {
        case INFR_FMT_META_KIND_REQUIRE_OP:
            known = table_has_name(record.name, record.name_len, kInfrFmtOpNames, kInfrFmtOpCount);
            supported = known ? 1U : 0U;
            if (!known) {
                reason = "required operator is not supported";
            } else if (record.version > 1U) {
                reason = "required operator version is too high";
            }
            break;
        case INFR_FMT_META_KIND_REQUIRE_DTYPE:
            known = table_has_name(record.name, record.name_len, kInfrFmtDtypeNames, kInfrFmtDtypeCount);
            supported = known ? 1U : 0U;
            if (!known) {
                reason = "required dtype is not supported";
            } else if (record.version > 1U) {
                reason = "required dtype version is too high";
            }
            break;
        case INFR_FMT_META_KIND_REQUIRE_FEATURE: {
            const infr_fmt_feature_row *row =
                table_find_row(record.name, record.name_len, kInfrFmtFeatures, kInfrFmtFeatureCount);
            known = row != NULL;
            supported = row == NULL ? 0U : row->version;
            if (!known) {
                reason = "required feature is not supported";
            } else if (record.version > row->version) {
                reason = "required feature version is too high";
            }
            break;
        }
        case INFR_FMT_META_KIND_REQUIRE_BACKEND: {
            const infr_fmt_feature_row *row =
                table_find_row(record.name, record.name_len, kInfrFmtBackends, kInfrFmtBackendCount);
            known = row != NULL;
            supported = row == NULL ? 0U : row->version;
            if (!known) {
                reason = "required backend is not supported";
            } else if (record.version > row->version) {
                reason = "required backend version is too high";
            }
            break;
        }
        case INFR_FMT_META_KIND_EXTENSION:
            if ((record.flags & INFR_FMT_META_FLAG_REQUIRED) != 0U) {
                reason = "required extension is not supported";
            }
            break;
        case INFR_FMT_META_KIND_PRODUCER:
        case INFR_FMT_META_KIND_HINT:
            break;
        case INFR_FMT_META_KIND_SHAPE_TABLE: {
            uint32_t shape_entries = 0U;
            infr_status shape_status;
            if (record.version != INFR_FMT_SHAPE_TABLE_SCHEMA_VERSION) {
                return refuse(why, "shape_table record version is not supported", INFR_ERR_UNSUPPORTED);
            }
            shape_status = shape_table_validate_payload(record.payload, record.payload_len, &shape_entries, why);
            if (shape_status != INFR_OK) {
                return shape_status;
            }
            break;
        }
        default:
            return refuse(why, "metadata record kind is unknown", INFR_ERR_UNSUPPORTED);
        }
        if (reason != NULL) {
            if (gap != NULL) {
                gap->kind = record.kind;
                gap->required_version = record.version;
                gap->supported_version = (uint16_t)supported;
                gap->name_len = record.name_len;
                gap->name = record.name;
            }
            return refuse(why, reason, INFR_ERR_UNSUPPORTED);
        }
    }
    return INFR_OK;
}
