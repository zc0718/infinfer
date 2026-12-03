/* Host-side `.infr` container fuzz driver.
 *
 * Why this file exists: the 2026-12-03 sweep found the prototype container accepted trailing bytes,
 * overlapping sections and a 32-bit wrap in `16 + 32 * section_count`, and that ten CRC-valid graph
 * mutations indexed a slot table with a malicious reference. The rules were fixed in `/tmp` and in
 * the C graph reader, but a fix that lives in `/tmp` is a fix nobody can re-run. This driver is the
 * repo's copy of the harness, and it calls the **shipped** reader (`infinfer/format/container.h`)
 * rather than a second copy of the rules -- a gate that validates its own private parser would pass
 * while the product was broken.
 *
 * 本文件存在的理由：2026-12-03 那次查出原型容器接受尾随字节、重叠的段与 `16 + 32 * section_count`
 * 的 32 位回绕，另有十个 CRC 合法的图变异用恶意引用索引槽表。规则在 `/tmp` 与 C 图读取器里修好了，
 * 但只在 `/tmp` 里的修复是没人能重跑的修复。本驱动是那份骨架在仓库里的副本，并且调用**已出货**的
 * 读取器（`infinfer/format/container.h`），而不是第二份规则副本——校验自己私有解析器的门禁会在
 * 产品坏掉时依然变绿。
 *
 * Exit codes（退出码）:
 *   0  OPENED    the container opened; the graph payload's INFRKAT header was consistent
 *   2  REFUSED   the reader refused it (the expected outcome for every malformed input)
 *   3  INCONSISTENT the container opened but its GRAPH header describes more than the payload holds
 * Any signal or sanitizer abort is a crash, which the Python runner records as a failure.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <infinfer/format/container.h>

/* The payload is an `INFRKAT` record whose table arithmetic this driver checks without linking the
 * graph reader. That is deliberate: the graph reader is exercised on every target by the KAT chains,
 * and dragging the whole runtime into a sanitizer build here would make this gate slow enough that
 * it stops being run. What this gate owns is the container.
 *
 * 载荷是 `INFRKAT` 记录，其表算术在这里核对，但不链接图读取器。这是刻意的：图读取器由 KAT 链在
 * 每个目标上跑，把整个运行期拖进一个 sanitizer 构建会让这道门慢到没人跑。这道门负责的是容器。
 *
 * 布局：magic[8] | version u32 | node_count u32 | slot_count u32 | reserved u32 = 24 B 头，
 *       节点 36 B/个，槽 60 B/个（头部）加各自载荷。
 */
#define INFRKAT_HEADER 24U
#define INFRKAT_NODE 36U
#define INFRKAT_SLOT_HEADER 60U
#define INFRKAT_MAX_NODES 256U
#define INFRKAT_MAX_SLOTS 256U

static uint32_t rd32(const unsigned char *p)
{
    uint32_t value = 0U;
    memcpy(&value, p, sizeof value);
    return value;
}

/* Checks the payload's own table arithmetic with 64-bit compares: the graph section is attacker
 * controlled too, and `24 + 36 * nodes + 60 * slots` in 32 bits wraps exactly like the container
 * table did.
 *
 * 用 64 位比较核对载荷自己的表算术：图段同样受攻击者控制，而 32 位的
 * `24 + 36 * nodes + 60 * slots` 会和容器段表一样回绕。
 */
static int graph_header_consistent(const unsigned char *graph, uint32_t len)
{
    uint32_t version;
    uint32_t nodes;
    uint32_t slots;
    uint64_t need;

    if (graph == 0 || len < INFRKAT_HEADER) {
        return 0;
    }
    if (memcmp(graph, "INFRKAT", 7U) != 0 || graph[7] != 0U) {
        return 0;
    }
    version = rd32(graph + 8U);
    nodes = rd32(graph + 12U);
    slots = rd32(graph + 16U);
    if (version < 2U || version > 5U) {
        return 0;
    }
    if (nodes > INFRKAT_MAX_NODES || slots > INFRKAT_MAX_SLOTS) {
        return 0;
    }
    need = (uint64_t)INFRKAT_HEADER + (uint64_t)INFRKAT_NODE * (uint64_t)nodes +
           (uint64_t)INFRKAT_SLOT_HEADER * (uint64_t)slots;
    return need <= (uint64_t)len;
}

static unsigned char *read_file(const char *path, uint32_t *len)
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf;
    long size;

    if (f == 0) {
        return 0;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 0;
    }
    size = ftell(f);
    if (size <= 0 || size > 0x7FFFFFFF || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return 0;
    }
    buf = (unsigned char *)malloc((size_t)size);
    if (buf == 0) {
        fclose(f);
        return 0;
    }
    if (fread(buf, 1U, (size_t)size, f) != (size_t)size) {
        free(buf);
        fclose(f);
        return 0;
    }
    fclose(f);
    *len = (uint32_t)size;
    return buf;
}

int main(int argc, char **argv)
{
    unsigned char *bytes;
    uint32_t len = 0U;
    infr_container container;
    const char *why = "unset";
    infr_status status;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <file.infr>\n", argv[0]);
        return 64;
    }
    bytes = read_file(argv[1], &len);
    if (bytes == 0) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 65;
    }
    status = infr_container_open(&container, bytes, len, &why);
    if (status != INFR_OK) {
        /* Every malformed input is expected to end here, and the reason is printed so a run that
         * refuses everything for the wrong reason is visible in the log.
         *
         * 每个畸形输入都应止步于此；打印理由，于是"因为错的原因拒绝了一切"在日志里看得见。 */
        printf("REFUSED %d %s\n", (int)status, why == 0 ? "(no reason)" : why);
        free(bytes);
        return 2;
    }
    if (!graph_header_consistent(container.graph, container.graph_len)) {
        printf("INCONSISTENT graph_len=%u\n", container.graph_len);
        free(bytes);
        return 3;
    }
    printf("OPENED graph_len=%u\n", container.graph_len);
    free(bytes);
    return 0;
}
