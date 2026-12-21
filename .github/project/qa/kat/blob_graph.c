// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "blob_graph.h"
// Conan::ImportEnd

/* Generated op and stored-dtype codes from src/spec/vocab.yml; do not hand-edit. */
#include "vocab_generated_kat.h"

/*!
 * @brief [en] The C executor for `INFRKAT` v2 blobs (see `blob_graph.h`).
 * @brief [zh] `INFRKAT` v2 blob 的 C 执行器（见 `blob_graph.h`）。
 * @note [en] Ordered the way the format is: header, node table, slot table. The slot
 *            table is walked first because it is the payload that tells us where the
 *            weights are, and the nodes then only carry indices.
 * @note [zh] 顺序与格式一致：头、节点表、槽表。先走槽表，因为权重的位置写在槽里；节点只带
 *            索引。
 * @since 0.1.0
 */

#define KAT_BLOB_HEADER 24U
#define KAT_BLOB_NODE 36U
/* v5 widens the record to sixteen references: the fused LSTM reads fifteen operands and writes one
 * (gaps G-245), which is four more than the ceiling v4 chose for a one-step LSTM.
 *
 * v5 把记录加宽到十六个引用：fused LSTM 读十五个操作数、写一个（gaps G-245），比 v4 为一步 LSTM
 * 定的上限多四个。 */
#define KAT_BLOB_NODE_V5 84U
#define KAT_BLOB_NODE_V6 92U
#define KAT_BLOB_NODE_V4 60U
#define KAT_BLOB_SLOT_V2 44U
#define KAT_BLOB_SLOT_V3 60U

/* The executor's tables are static, and their size is **what the biggest graph this build must decode
 * needs** -- not a number that every chain pays. A 256-node MobileNet needs 256; a 25-node decoder
 * needs 25, and on a 32 KB Cortex-M the difference is the whole RAM (measured: the 256/256 tables
 * alone are 21,504 B of nodes plus 9,216 B of slots, and the nano decoder then overflowed a 32 KB
 * part by 7,304 bytes with everything else already small). So the ceiling is per build, defaulted
 * to the wide value every existing chain was measured with.
 *
 * 执行器的表是静态的，而它的大小应该是**本次构建要解的最大图**需要的量，而不是每条链都付的常数。
 * 256 节点的 MobileNet 需要 256；25 节点的解码器需要 25，而在 32 KB 的 Cortex-M 上这个差就是全部
 * RAM（实测：光 256/256 两张表就是 21,504 B 节点 + 9,216 B 槽，于是 nano 解码器在其余部分都已经很小
 * 的情况下仍然溢出 32 KB 板 7,304 字节）。所以上限按构建给，默认值就是每条既有链被量过时的那个宽值。 */
#if !defined(KAT_BLOB_MAX_NODES)
#define KAT_BLOB_MAX_NODES 256U
#endif
#if !defined(KAT_BLOB_MAX_SLOTS)
#define KAT_BLOB_MAX_SLOTS 256U
#endif

#define KAT_BLOB_NO_SLOT 0xFFFFFFFFU
/* A **declaration** node: `inputs = [slot...]`, no outputs, nothing computed. It is how a blob
 * says "these slots are the answer" when the answer is more than the last node's output -- a
 * detector's `boxes` and `scores`. A blob without one keeps the older rule, so every image built
 * before this line decodes to the same graph (G-304).
 *
 * 一个**声明**节点：`inputs = [槽...]`、无输出、不算任何东西。当答案不止最后一个节点的输出时
 * （检测器的 `boxes` 与 `scores`），blob 靠它说"这些槽是答案"。没有它的 blob 沿用旧规则，于是
 * 这一行之前构建的每个镜像解出同一张图（G-304）。 */
/* Attention over a prompt and one decode step over a key/value cache. Appended, as always.
 *
 * `attention`        p = (heads, scale bits, causal, 0), inputs = [q, k, v]
 * `attention_cache`  p = (heads, position, scale bits, 0), inputs = [q, k, v, k_cache, v_cache]
 *
 * 整段提示上的注意力，以及在一份键/值缓存上的一步解码。一如既往是追加。
 *
 * `attention`        p = (头数, scale 的位, 是否因果, 0)，inputs = [q, k, v]
 * `attention_cache`  p = (头数, 槽位, scale 的位, 0)，inputs = [q, k, v, 键缓存, 值缓存] */
/* The three words a decoder's whole graph needs and a convolutional model never did.
 *
 * `embedding`  p = (tokens, 0, 0, 0), inputs = [table, **int32** indices]
 * `rms_norm`   p = (epsilon bits, 0, 0, 0), inputs = [x, weight]
 * `rope`       p = (positions, start, 0, 0), inputs = [x, cos, sin]
 *
 * 解码器的整图需要、而卷积模型从不需要的三个词。
 *
 * `embedding`  p = (词数, 0, 0, 0)，inputs = [词表, **int32** 下标]
 * `rms_norm`   p = (epsilon 的位, 0, 0, 0)，inputs = [x, 权重]
 * `rope`       p = (位置数, 起点, 0, 0)，inputs = [x, cos, sin] */
/* The first operator whose outputs are int32 rather than its inputs. Its answers are indices, so
 * there is no fp32 view to bind: the two output slots are reached as raw int32.
 *
 * 第一个**输出**（而非输入）为 int32 的算子。它的答案是下标，所以没有 fp32 视图可绑：两个输出槽按
 * int32 直接取。 */
/* The fused activation as an operator: `in` = pre-activation slot, `out` = post-activation slot,
 * `act` names the curve. Appended to the vocabulary (blobfmt.OP), so a blob without it keeps
 * its old meaning. The on-target executor needs it because a **bounded** curve has to write a
 * slot sized on what it produces, and the emitter splits such producers (G-365/G-366).
 *
 * 作为算子的融合激活：`in` = 激活前的槽、`out` = 激活后的槽、`act` 说明是哪条曲线。词表追加项
 * （blobfmt.OP），没有它的 blob 保留旧含义。目标端执行器需要它，是因为**有界**曲线必须写一个按
 * 它产出范围定尺寸的槽，而发射器会把这样的生产者拆开（G-365/G-366）。 */
/* The boundary operator pair ADR-011 added, of which only `dequantize` is runnable here: its output
 * is fp32, and this executor's arena is planned in floats. `quantize` writes an int8 runtime slot,
 * which would need the byte-planned arena the int8 reader has; it stays absent by name rather than
 * silently mis-sized.
 *
 * ADR-011 加的边界算子对，这里只有 `dequantize` 可跑：它的输出是 fp32，而本执行器的 arena 按
 * float 规划。`quantize` 写的是 int8 运行期槽，那需要一个按字节规划的 arena（int8 读取器有）；
 * 它按名字缺席，而不是静默地算错尺寸。 */
/* The code exists and the **arm does not**, on purpose: `quantize` writes an int8 runtime slot and
 * this executor's arena is planned in floats (the same reason the dequantise arm states for the
 * other direction). The pair is asymmetric on purpose -- a graph that stores weights as int8 needs
 * only the way back. `blob_vocab_gate.py` keeps that absence named rather than letting the constant
 * be forgotten, which is exactly what had happened: this file had no `quantize` code at all while
 * the other two tables had one.
 *
 * 码在、**分支不在**，这是有意的：`quantize` 写的是 int8 运行期槽，而本执行器的 arena 按 float
 * 规划（反量化那一支对另一个方向写的是同一个理由）。这对算子刻意不对称——把权重存成 int8 的图只
 * 需要回来的那一条路。`blob_vocab_gate.py` 让这个缺席有名字，而不是让常量被忘掉——而那正是已经
 * 发生过的事：这个文件里根本没有 `quantize` 的码，另外两张表都有。 */
/* The code exists and the **arm does not**, for the same reason `quantize` has no arm here: this
 * reader runs a graph for a target that has no rank-2 slot form to bind `a` and `b` to, and the
 * `fc` row it would compose is already reachable through the `fc` node. A blob that carries this
 * code is refused **by name** (`KAT_BLOB_ERR_OP`) rather than mis-run, and `blob_vocab_gate.py`
 * keeps that absence named so the constant cannot be forgotten.
 *
 * 码在、**分支不在**，理由与这里的 `quantize` 一致：本读取器服务的目标没有可用来绑 `a`、`b`
 * 的秩 2 槽形态，而它要组合的 `fc` 行已经可以经由 `fc` 节点到达。带这个码的 blob 会**按名**被
 * 拒绝（`KAT_BLOB_ERR_OP`）而不是跑错，而 `blob_vocab_gate.py` 让这个缺席有名字，常量不会被忘掉。 */
/* The code exists and the **arm does not**: the target executor reaches `leaky_relu` through the
 * composed graph path this reader does not run (it only binds the fused node kinds its chains
 * ask for), so a blob carrying the code is refused **by name** (`KAT_BLOB_ERR_OP`) rather than
 * mis-run, and `blob_vocab_gate.py` keeps the absence named.
 *
 * 码在、**分支不在**：目标端执行器走的是本读取器不跑的组合图路径（它只绑自己的链点名过的融合
 * 节点种类），所以带这个码的 blob 会**按名**被拒绝（`KAT_BLOB_ERR_OP`）而不是跑错，
 * `blob_vocab_gate.py` 让这个缺席有名字。 */
/* The code exists and the **arm does not**: a lookup table is a node the composed graph path runs,
 * and this reader binds only the fused node kinds its chains ask for. A blob carrying it is refused
 * **by name** (`KAT_BLOB_ERR_OP`) rather than mis-run, and `blob_vocab_gate.py` keeps the absence
 * named so the constant cannot be forgotten.
 *
 * 码在、**分支不在**：查表是组合图路径跑的节点，而本读取器只绑自己的链点名过的融合节点种类。
 * 带这个码的 blob 会**按名**被拒绝（`KAT_BLOB_ERR_OP`）而不是跑错，`blob_vocab_gate.py` 让
 * 这个缺席有名字，常量不会被忘掉。 */
/* Packed four-bit weights with one scale per group. This reader does not run the
 * composed path that decodes them -- the committed fixture runs the **product**
 * executor -- but the word has to be spelled here: the vocabulary gate compares
 * the three tables, and an op that is missing from one of them is a word the
 * format does not actually have.
 *
 * 每組一个 scale 的四比特打包权重。本读取器不跑解码它的组合路径——已提交的夹具跑的是
 * **产品**执行器——但这个词必须在这里拼出来：词表门禁比较三张表，缺在任何一张里的算子
 * 都是格式并不真的拥有的词。 */
/* Two equal halves along one axis, with two outputs. This reader binds the fused node kinds its
 * chains ask for and none of them splits, so the arm is not here -- but the word has to be spelled
 * out: the vocabulary gate compares the three tables, and an op missing from one of them is a word
 * the format does not actually have.
 *
 * 沿一条轴切成两个相等的半，两个输出。本读取器只绑定它的链要的融合节点种类，没有一条会切分，所以
 * 分支不在这里——但这个词必须拼出来：词表门禁比较三张表，缺在任何一张里的算子都是格式并不真的拥有的词。 */
/* The arm is compiled in only when a chain asks for it, the same rule the LSTM arm follows and for
 * the same reason: the MobileNet image already sits against a 32 KiB window, and a reader that
 * cannot run a node has to say so (`KAT_BLOB_ERR_OP`) rather than carry the code anyway.
 *
 * 这个分支只在链要求时才编进来，与 LSTM 分支同一条规则、同一个理由：MobileNet 的镜像已经顶在
 * 32 KiB 的窗口上，而跑不了某个节点的读取器应当照实说（`KAT_BLOB_ERR_OP`），而不是照样带着代码。 */
/* The slot flag bit the format states; mirrors `blobfmt.SLOT_FLAG_PERSISTENT`. */
#define KAT_BLOB_SLOT_PERSISTENT 1U
/* Bytes per slot header: id, dtype, rank, four dims, byte length, quant kind, scale, zero point and
 * scale count. Defined here because both the fp32 reader and the int8 one step over it.
 *
 * 每个槽头的字节数：id、dtype、rank、四个维度、字节数、量化类型、scale、零点与 scale 个数。放在
 * 这里是因为 fp32 读取器和 int8 读取器都要跨过它。 */
#define KAT_BLOB_SLOT_HEADER 60U
/* The two slot dtypes the fp32 executor can address. The numbers are the format's, not an
 * enum's: `blobfmt.DTYPE_F32` and `blobfmt.DTYPE_I32`.
 *
 * fp32 执行器能寻址的两种槽类型。数字是格式的，不是某个枚举的：`blobfmt.DTYPE_F32` 与
 * `blobfmt.DTYPE_I32`。 */
/* The LSTM arm is compiled in only when the chain asks for it. Not a size guess: with the arm
 * present the k2 MobileNet image overflows AN505's 32 KiB sram0 window by 524 bytes, and 32 KiB is
 * what the board has, not a number to raise. A build without the macro reports `KAT_BLOB_ERR_OP`
 * for an LSTM node, which is the honest answer for a reader that cannot run it.
 *
 * LSTM 分支只在链要求时才编进来。这不是凭空的体积顾虑：带着它时 k2 的 MobileNet 镜像会超出
 * AN505 的 32 KiB sram0 窗口 524 字节，而 32 KiB 是那块板子的事实，不是可以调大的数字。没有这个宏
 * 的构建对 LSTM 节点报 `KAT_BLOB_ERR_OP`，对一个跑不了它的读取器来说这是诚实的答复。 */
#if defined(KAT_BLOB_WITH_LSTM)
#define KAT_BLOB_LSTM_ENABLED 1U
#else
#define KAT_BLOB_LSTM_ENABLED 0U
#endif

/* Per-chain arm trimming (G-382). Without `KAT_BLOB_TRIM` every arm that used to be
 * unconditional stays compiled, so every existing image is unchanged. A small board defines
 * `KAT_BLOB_TRIM` and names only the arms its chain reaches (`KAT_BLOB_FP32_*` or
 * `KAT_BLOB_I8_*`); an unrequested arm still matches its dispatch condition and returns
 * `KAT_BLOB_ERR_OP`, so a graph that needs it fails by name instead of falling into a
 * neighbouring arm. The big optional arms keep their existing `KAT_BLOB_WITH_*` switches.
 *
 * 按链裁剪分支（G-382）。不定义 `KAT_BLOB_TRIM` 时，原先无条件编译的分支全部保留，
 * 已有镜像不变。小容量板定义 `KAT_BLOB_TRIM`，并只点名本链走得到的分支
 *（`KAT_BLOB_FP32_*` 或 `KAT_BLOB_I8_*`）；未点名的分支仍由分派条件匹配并返回
 * `KAT_BLOB_ERR_OP`，需要它的图会按名失败，而不是落进相邻分支。大的可选分支沿用
 * 原有的 `KAT_BLOB_WITH_*` 开关。 */

/* One place maps a binary op code to the kernel that computes it, so the C reader and the C++
 * twin cannot drift: the op table, the name and the arm that uses it are one decision.
 *
 * 二元算子码到内核名的映射只写一处，C 版与 C++ 版就不会漂：算子表、名字、用它的分支是同一个决定。 */
static const char *binary_kernel_name(uint8_t op) {
    switch (op) {
    case KAT_BLOB_OP_MUL:
        return "mul";
    case KAT_BLOB_OP_ADD:
        return "add";
    case KAT_BLOB_OP_SUB:
        return "sub";
    case KAT_BLOB_OP_DIV:
        return "div";
    case KAT_BLOB_OP_MAXIMUM:
        return "maximum";
    case KAT_BLOB_OP_MINIMUM:
        return "minimum";
    default:
        return 0;
    }
}

/* v4's node record: `in_count` inputs followed by `out_count` outputs, ten references in all. The
 * ceiling is ten rather than eight because one LSTM step with peepholes is seven inputs
 * (`x, h, c, W, R, B, P`) plus two outputs, and a ceiling the first real user already exceeds would
 * be a ceiling chosen for looks.
 *
 * v4 的节点记录：`in_count` 个输入后接 `out_count` 个输出，一共十个引用。取十而不是八，是因为
 * 带窥孔的一步 LSTM 是七个输入（`x, h, c, W, R, B, P`）加两个输出；第一个真实用户就会撑破的上限
 * 只是为了好看才定的上限。 */
#define KAT_BLOB_REF_MAX 16U
/* v4's record still carries ten, and its parameter block still starts right after those ten, so
 * the count is kept per version rather than reusing the widened one.
 *
 * v4 的记录仍然只带十个引用，它的参数块也仍然紧跟在那十个之后，所以是**按版本**记这个数目，而不是
 * 拿加宽后的那个顶上。 */
#define KAT_BLOB_REF_V4 10U
#define KAT_BLOB_VERSION_V2 2U
#define KAT_BLOB_VERSION_V3 3U
#define KAT_BLOB_VERSION_V4 4U
#define KAT_BLOB_VERSION_V5 5U
#define KAT_BLOB_VERSION_V6 6U
#define KAT_BLOB_VERSION_V7 7U
#define KAT_BLOB_VERSION_V8 8U
/* Packing rules for the multi-value operands; the format states them, this mirrors them. */
#define KAT_BLOB_PERM_OF(packed, axis) (((packed) >> (3U * (axis))) & 0x7U)
#define KAT_BLOB_DIM_OF(packed, axis) (((packed) >> (8U * (axis))) & 0xFFU)
/* `p[2]` in a slice node: end of that axis, spelled as "to the end". */
#define KAT_BLOB_SLICE_TO_END 0xFFFFFFFFU

typedef struct kat_blob_slot {
    uint32_t rank;
    /* Bit 0: persistent -- the graph owns this buffer across calls, so it is not a caller input.
     *
     * 位 0：持久——这块缓冲区跨调用由图持有，所以它不是调用方输入。 */
    uint32_t flags;
    uint32_t dims[4];
    uint32_t byte_len;
    uint32_t offset;
    uint32_t arena;
    /* The v3+ quantisation record. Kept on the slot because the boundary operator reads it: the
     * kind decides whether the table is walked, and a record dropped here would make per-channel
     * unrepresentable rather than merely unhandled.
     *
     * v3+ 的量化记录。存在槽上是因为边界算子读它：种类决定是否走那张表，而在这里丢掉记录只会
     * 让逐通道变得无法表达，而不是"尚未处理"。 */
    uint32_t dtype;
    uint8_t quant_kind;
    float scale;
    int32_t zero_point;
    uint32_t scales_at;
    uint32_t scale_count;
} kat_blob_slot;

/* One node, whatever version it was read from: the executor only ever sees the variadic form. A
 * v2/v3 record is translated on the way in (`in, out, w, b` -> inputs `in, w, b` + one output), so
 * the thirteen operator arms below have exactly one shape to handle.
 *
 * 一个节点，不管读自哪个版本：执行器只看得到变长形态。v2/v3 记录在读入时被翻译
 *（`in, out, w, b` -> 输入 `in, w, b` 加一个输出），于是下面十三个算子分支只需要处理一种形状。 */
typedef struct kat_blob_node {
    uint8_t op;
    uint8_t act;
    uint8_t in_count;
    uint8_t out_count;
    uint32_t refs[KAT_BLOB_REF_MAX];
    uint32_t p[4];
    uint32_t dilation_h;
    uint32_t dilation_w;
} kat_blob_node;

static uint32_t rd_u32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* The two typed readers the **slot record** needs, and the reason they live up here rather than
 * next to the int8 executor that also uses them: a per-channel boundary slot carries its scales as
 * floats in the record, so the fp32 reader parses them too.
 *
 * 槽记录需要的两个带类型读取器。它们放在这里而不是挨着同样用它们的 int8 执行器，是因为逐通道
 * 边界槽把 scale 以 float 放在记录里，于是 fp32 读取器也要解析它们。 */
static float rd_f32(const unsigned char *p) {
    float value = 0.0F;
    memcpy(&value, p, sizeof value);
    return value;
}

static int32_t rd_i32(const unsigned char *p) { return (int32_t)rd_u32(p); }

#if defined(KAT_BLOB_FIELD_DIGEST)
/* Field-digest hook used by `.github/project/format_schema_gate.py` to compare
 * the KAT reader's decoded fields with the schema, Python, product and test-hpp
 * readers. It is compiled only for that probe; normal KAT images carry none of
 * this code. 字段摘要钩子只给 format_schema_gate 对拍用，正常 KAT 镜像不带。 */
static uint64_t kat_field_digest = 1469598103934665603ULL;
static int kat_field_digest_active = 0;
static uint64_t *kat_field_digest_out = 0;

static void kat_field_mix_bytes(const unsigned char *data, uint32_t len) {
    uint32_t i;
    for (i = 0U; i < len; ++i) {
        kat_field_digest ^= (uint64_t)data[i];
        kat_field_digest *= 1099511628211ULL;
    }
}

static void kat_field_mix_u32(uint32_t value) {
    unsigned char bytes[4];
    bytes[0] = (unsigned char)(value & 0xFFU);
    bytes[1] = (unsigned char)((value >> 8) & 0xFFU);
    bytes[2] = (unsigned char)((value >> 16) & 0xFFU);
    bytes[3] = (unsigned char)((value >> 24) & 0xFFU);
    kat_field_mix_bytes(bytes, 4U);
}

static void kat_field_mix_f32(float value) {
    uint32_t bits = 0U;
    memcpy(&bits, &value, sizeof bits);
    kat_field_mix_u32(bits);
}

static void kat_field_mix_name(const unsigned char *name) {
    uint32_t len = 0U;
    while (len < 15U && name[len] != 0U) {
        ++len;
    }
    kat_field_mix_u32(len);
    kat_field_mix_bytes(name, len);
}

static uint32_t kat_field_dtype(uint32_t wire) {
    switch (wire) {
    case 1U:
        return (uint32_t)INFR_DTYPE_F32;
    case 2U:
        return (uint32_t)INFR_DTYPE_I8;
    case 3U:
        return (uint32_t)INFR_DTYPE_I32;
    case 4U:
        return (uint32_t)INFR_DTYPE_F16;
    case 5U:
        return (uint32_t)INFR_DTYPE_BF16;
    default:
        return 0U;
    }
}
#endif

static uint32_t slot_floats(const kat_blob_slot *slot) {
    uint32_t count = 1U;
    uint32_t axis;
    for (axis = 0U; axis < slot->rank; ++axis) {
        count *= slot->dims[axis];
    }
    return count;
}

static int same_dims(const kat_blob_slot *slot, const infr_shape *shape) {
    uint32_t axis;
    if (slot->rank != (uint32_t)shape->rank) {
        return 0;
    }
    for (axis = 0U; axis < slot->rank; ++axis) {
        if (slot->dims[axis] != shape->dims[axis]) {
            return 0;
        }
    }
    return 1;
}

/* A tensor view over a slot. Constants live in the blob, runtime slots in the arena;
 * the cast drops const only because `infr_tensor_init` has no const form. */
static int bind_slot(const unsigned char *bytes, const kat_blob_slot *slot, float *arena, infr_tensor *tensor) {
    infr_shape shape;
    void *data;
    if (infr_shape_init(&shape, (uint8_t)slot->rank, slot->dims) != INFR_OK) {
        return 0;
    }
    data =
        slot->byte_len != 0U ? (void *)(uintptr_t)(const void *)(bytes + slot->offset) : (void *)(arena + slot->arena);
    return infr_tensor_init(tensor, data, INFR_DTYPE_F32, &shape) == INFR_OK;
}

static const float *constant_of(const unsigned char *bytes, const kat_blob_slot *slot) {
    return (const float *)(const void *)(bytes + slot->offset);
}

static const int8_t *codes_of(const unsigned char *bytes, const kat_blob_slot *slot) {
    return (const int8_t *)(const void *)(bytes + slot->offset);
}

/* A slot's numbers, wherever they live: constants in the blob's flash image, runtime slots in
 * the arena. The per-channel gate needs both cases -- a stored factor vector, and one a previous
 * node computed (a real squeeze-and-excite block computes its gate; a constant one is not SE).
 *
 * 一个槽的数字，不管它住在哪里：常量在 blob 的 flash 映像里，运行期槽在 arena 里。逐通道门
 * 两种都需要——存起来的因子向量，以及上一个节点算出来的那个（真的 SE 块是算出来的；常量门
 * 不是 SE）。 */
static const float *floats_of(const unsigned char *bytes, const kat_blob_slot *slot, const float *arena) {
    return slot->byte_len != 0U ? constant_of(bytes, slot) : (arena + slot->arena);
}

int kat_blob_run(const unsigned char *bytes, uint32_t byte_len, const float *input, uint32_t input_len, float *arena,
                 uint32_t arena_len, infr_workspace *workspace, kat_blob_view *view) {
    /* The narrow spelling, unchanged at the call site: `input_count == 1`, or `0` when the graph has
     * no input at all. A graph with two or more inputs refuses it with `KAT_BLOB_ERR_INPUT`, which
     * is the honest answer -- a caller that brought one buffer cannot run it.
     *
     * 窄写法，调用点不变：`input_count == 1`，图完全没有输入时是 `0`。两个以上输入的图会以
     * `KAT_BLOB_ERR_INPUT` 拒绝它，这是诚实的答复——只带了一块缓冲区的调用方跑不了它。 */
    return kat_blob_run_multi(bytes, byte_len, input == 0 ? 0 : &input, input == 0 ? 0U : 1U,
                              input == 0 ? 0 : &input_len, arena, arena_len, workspace, view);
}

int kat_blob_run_multi(const unsigned char *bytes, uint32_t byte_len, const float *const *inputs, uint32_t input_count,
                       const uint32_t *input_lens, float *arena, uint32_t arena_len, infr_workspace *workspace,
                       kat_blob_view *view) {
    static const unsigned char magic[8] = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};
    /* `static`, not automatic: at 256 slots these tables are ~18 KB, which is a normal
     * .bss reservation on an MCU but a stack overflow waiting to happen. The price is
     * that `kat_blob_run` is **not reentrant** -- one graph at a time, which is what a
     * single-counter inference job is. 256 is not a guess either: the MobileNetV3-Small
     * blob is 80 nodes / 188 slots, so 32 (the old ceiling) could not express it and the
     * network was therefore never actually executed.
     *
     * 用 `static` 而不是自动变量：256 个槽时这两张表约 18 KB，在 MCU 上是一块正常的 .bss，
     * 放在栈上就是等着溢出。代价是 `kat_blob_run` **不可重入**——一次跑一张图，而单片机的
     * 推理作业本来就是这样。256 也不是拍的：MobileNetV3-Small 的 blob 是 80 个节点 / 188
     * 个槽，旧上限 32 根本表达不了它，那张网络因此从未被真正执行过。 */
    static kat_blob_slot slots[KAT_BLOB_MAX_SLOTS];
    static kat_blob_node nodes[KAT_BLOB_MAX_NODES];
    static uint32_t last_use[KAT_BLOB_MAX_SLOTS];
    static uint8_t written[KAT_BLOB_MAX_SLOTS];
    static uint8_t computed[KAT_BLOB_MAX_SLOTS];
    static uint8_t placed_at[KAT_BLOB_MAX_SLOTS];
    static uint32_t graph_input[KAT_BLOB_MAX_SLOTS];
    /* One extra: while node i's output is being placed, every slot it releases is
     * inserted into a list that may already hold all the others.
     *
     * 多一格：给第 i 个节点定位输出时，它释放的槽要插进一个"可能已经装了其余全部"的表里。 */
    static uint32_t free_off[KAT_BLOB_MAX_SLOTS + 1U];
    static uint32_t free_len[KAT_BLOB_MAX_SLOTS + 1U];
    uint32_t free_count;
    uint32_t node_count;
    uint32_t slot_count;
    uint32_t offset;
    uint32_t cursor = 0U;
    uint32_t version;
    uint32_t node_stride;
    uint32_t slot_stride;
    uint32_t named[3];
    uint32_t graph_input_count;
    uint32_t i;
    uint32_t k;

    if (bytes == 0 || view == 0 || workspace == 0 || arena == 0) {
        return KAT_BLOB_ERR_HEADER;
    }
    view->out = 0;
    view->out_len = 0U;
    view->arena_floats = 0U;
    view->out_count = 0U;
    for (i = 0U; i < KAT_BLOB_MAX_OUTPUTS; ++i) {
        view->outs[i] = 0;
        view->out_lens[i] = 0U;
    }
    if (byte_len < KAT_BLOB_HEADER || memcmp(bytes, magic, sizeof magic) != 0) {
        return KAT_BLOB_ERR_HEADER;
    }
    version = rd_u32(bytes + 8);
#if defined(KAT_BLOB_FIELD_DIGEST)
    if ((version < KAT_BLOB_VERSION_V2 ||
         version > (kat_field_digest_active ? KAT_BLOB_VERSION_V8 : KAT_BLOB_VERSION_V5)) ||
        rd_u32(bytes + 20) != 0U) {
        return KAT_BLOB_ERR_VERSION;
    }
#else
    if ((version != KAT_BLOB_VERSION_V2 && version != KAT_BLOB_VERSION_V3 && version != KAT_BLOB_VERSION_V4 &&
         version != KAT_BLOB_VERSION_V5) ||
        rd_u32(bytes + 20) != 0U) {
        return KAT_BLOB_ERR_VERSION;
    }
#endif
    node_count = rd_u32(bytes + 12);
    slot_count = rd_u32(bytes + 16);
    if (node_count > KAT_BLOB_MAX_NODES || slot_count > KAT_BLOB_MAX_SLOTS) {
        return KAT_BLOB_ERR_TABLE;
    }
#if defined(KAT_BLOB_FIELD_DIGEST)
    if (kat_field_digest_active) {
        kat_field_digest = 1469598103934665603ULL;
        kat_field_mix_u32(version);
        kat_field_mix_u32(node_count);
        kat_field_mix_u32(slot_count);
    }
#endif
    node_stride = version >= KAT_BLOB_VERSION_V6
                      ? KAT_BLOB_NODE_V6
                      : (version == KAT_BLOB_VERSION_V5 ? KAT_BLOB_NODE_V5
                                                        : (version == KAT_BLOB_VERSION_V4 ? KAT_BLOB_NODE_V4
                                                                                          : KAT_BLOB_NODE));
    slot_stride = version == KAT_BLOB_VERSION_V2 ? KAT_BLOB_SLOT_V2 : KAT_BLOB_SLOT_V3;
    offset = KAT_BLOB_HEADER + (node_count * node_stride);
    if (offset > byte_len) {
        return KAT_BLOB_ERR_TABLE;
    }
    for (i = 0U; i < node_count; ++i) {
        const unsigned char *p = bytes + KAT_BLOB_HEADER + (i * node_stride);
        uint32_t at = 0U;
        nodes[i].dilation_h = 1U;
        nodes[i].dilation_w = 1U;
        if (version >= KAT_BLOB_VERSION_V4) {
            uint32_t limit = version >= KAT_BLOB_VERSION_V5 ? KAT_BLOB_REF_MAX : KAT_BLOB_REF_V4;
            nodes[i].op = p[0];
            nodes[i].act = p[1];
            nodes[i].in_count = p[2];
            nodes[i].out_count = p[3];
            /* An `input` node is the one operator with no operands: it names the slot the graph
             * starts from, and demanding one would refuse the only node shape that has none.
             *
             * `input` 是唯一没有操作数的算子：它点名图从哪个槽开始，要求它有操作数会拒掉唯一一种
             * 本来就没有的形状。 */
            if ((nodes[i].in_count == 0U && nodes[i].op != KAT_BLOB_OP_INPUT) ||
                (nodes[i].out_count == 0U && nodes[i].op != KAT_BLOB_OP_OUTPUT) ||
                ((uint32_t)nodes[i].in_count + (uint32_t)nodes[i].out_count) > limit ||
                (uint32_t)nodes[i].out_count > KAT_BLOB_MAX_OUTPUTS) {
                return KAT_BLOB_ERR_TABLE;
            }
            for (k = 0U; k < limit; ++k) {
                nodes[i].refs[k] = rd_u32(p + 4 + (4U * k));
            }
            for (k = limit; k < KAT_BLOB_REF_MAX; ++k) {
                nodes[i].refs[k] = KAT_BLOB_NO_SLOT;
            }
            for (k = (uint32_t)nodes[i].in_count + (uint32_t)nodes[i].out_count; k < limit; ++k) {
                if (nodes[i].refs[k] != KAT_BLOB_NO_SLOT) {
                    return KAT_BLOB_ERR_TABLE;
                }
            }
            for (k = 0U; k < 4U; ++k) {
                nodes[i].p[k] = rd_u32(p + 4 + (4U * limit) + (4U * k));
            }
            if (version >= KAT_BLOB_VERSION_V6) {
                nodes[i].dilation_h = rd_u32(p + 84);
                nodes[i].dilation_w = rd_u32(p + 88);
            }
            continue;
        }
        if ((uint32_t)p[2] != 0U || (uint32_t)p[3] != 0U) {
            return KAT_BLOB_ERR_TABLE;
        }
        /* v2/v3 order is `in, out, w, b`; translate to inputs `in, w, b` (absent ones dropped) and
         * one output. This is the whole cost of supporting the old record: one translation, so the
         * operator arms never see two shapes.
         *
         * v2/v3 的顺序是 `in, out, w, b`；翻译成输入 `in, w, b`（缺席的丢掉）加一个输出。这就是
         * 支持旧记录的全部代价：一次翻译，算子分支永远只看到一种形状。 */
        nodes[i].op = p[0];
        nodes[i].act = p[1];
        named[0] = rd_u32(p + 4);
        named[1] = rd_u32(p + 12);
        named[2] = rd_u32(p + 16);
        for (k = 0U; k < 3U; ++k) {
            if (named[k] != KAT_BLOB_NO_SLOT) {
                nodes[i].refs[at] = named[k];
                ++at;
            }
        }
        nodes[i].in_count = (uint8_t)at;
        nodes[i].out_count = 1U;
        nodes[i].refs[at] = rd_u32(p + 8);
        for (k = at + 1U; k < KAT_BLOB_REF_MAX; ++k) {
            nodes[i].refs[k] = KAT_BLOB_NO_SLOT;
        }
        for (k = 0U; k < 4U; ++k) {
            nodes[i].p[k] = rd_u32(p + 20 + (4U * k));
        }
    }

    /* Slot table: payload offsets first, arena layout second. */
    for (i = 0U; i < slot_count; ++i) {
        const unsigned char *p;
        if (offset + slot_stride > byte_len) {
            return KAT_BLOB_ERR_SLOT;
        }
        p = bytes + offset;
        slots[i].rank = rd_u32(p + 20);
        for (k = 0U; k < 4U; ++k) {
            slots[i].dims[k] = rd_u32(p + 24 + (4U * k));
        }
        slots[i].byte_len = rd_u32(p + 40);
        /* v2's header has no flag byte; v3 and later carry it right after the quant kind.
         *
         * v2 的头没有标志字节；v3 及以后把它放在量化种类之后。 */
        slots[i].flags = version == KAT_BLOB_VERSION_V2 ? 0U : (uint32_t)p[45];
        slots[i].dtype = rd_u32(p + 16);
        slots[i].quant_kind = 0U;
        slots[i].scale = 0.0F;
        slots[i].zero_point = 0;
        slots[i].scales_at = 0U;
        slots[i].scale_count = 0U;
        /* The record is read for every version **except v2**, whose header has no room for it. The
         * stride is 60 for v3, v4 and v5 alike -- that constant names the layout, not the version --
         * so keying this on the stride silently skipped v5 and left every quantised slot with no
         * kind, which the dequantise arm then refused as a bad slot.
         *
         * 除 v2 之外的每个版本都要读这条记录，而 v2 的头里没有它的位置。60 这个步长对 v3、v4、v5
         * 都一样——那个常量说的是布局不是版本——所以按步长判断会静默跳过 v5、让每个量化槽都没有
         * 种类，反量化分支随后把它当成坏槽拒绝掉。 */
#if defined(KAT_BLOB_WITH_DEQUANTIZE)
        /* Read only in a build that can **use** the record. An image without the arm cannot act on
         * a quantised constant, so it refuses the slot instead of carrying the parse -- measured
         * on `m33-an505`: the ungated version pushed `transconv` from 4,432 to 5,180 bytes of
         * overflow on a 32 KiB flash window, for a code path that image cannot reach.
         *
         * 只在**用得上**这条记录的构建里读。没有那条臂的镜像对量化常量无能为力，于是它拒绝该槽
         * 而不是背着这段解析——在 `m33-an505` 上实测：不门控的版本把 `transconv` 的溢出从 4,432
         * 推到 5,180 字节，而那条镜像根本走不到这段代码。 */
        if (version != KAT_BLOB_VERSION_V2) {
            slots[i].quant_kind = p[44];
            slots[i].scale = rd_f32(p + 48);
            slots[i].zero_point = rd_i32(p + 52);
            slots[i].scale_count = rd_u32(p + 56);
        }
#endif /* KAT_BLOB_WITH_DEQUANTIZE */
        /* Two four-byte types are readable here: fp32, and int32 for the **index list** an
         * embedding consumes. Every size computation below is in four-byte units either way, and
         * the operand that must be an index list is checked at its node rather than here -- a
         * reader that refused the slot outright could not run a decoder at all.
         *
         * 这里可读两种四字节类型：fp32，以及嵌入消费的 **int32 下标表**。下面每个尺寸计算都是四
         * 字节为单位，而"这个操作数必须是下标表"在它的节点上检查而不是这里——一个直接拒绝该槽的
         * 读取器根本跑不了解码器。 */
        {
            int digest_narrow_float = 0;
#if defined(KAT_BLOB_FIELD_DIGEST)
            if (kat_field_digest_active) {
                digest_narrow_float = slots[i].dtype == KAT_BLOB_DTYPE_F16 ||
                                      slots[i].dtype == KAT_BLOB_DTYPE_BF16;
            }
#endif
            if ((slots[i].dtype != KAT_BLOB_DTYPE_F32 && slots[i].dtype != KAT_BLOB_DTYPE_I32
#if defined(KAT_BLOB_WITH_DEQUANTIZE)
                 && slots[i].dtype != KAT_BLOB_DTYPE_I8
#endif
                 && !digest_narrow_float) ||
                slots[i].rank > 4U) {
                return KAT_BLOB_ERR_SLOT;
            }
        }
        /* An int8 slot is only ever a **constant image** here, for the reason the dequantise arm
         * states: this arena is planned in floats.
         *
         * 这里的 int8 槽只能是**常量映像**，理由由反量化分支写明：本 arena 按 float 规划。 */
#if defined(KAT_BLOB_WITH_DEQUANTIZE)
        if (slots[i].dtype == KAT_BLOB_DTYPE_I8 && slots[i].byte_len == 0U) {
            return KAT_BLOB_ERR_SLOT;
        }
#endif
        offset += slot_stride;
        if (slots[i].byte_len != 0U) {
#if defined(KAT_BLOB_WITH_DEQUANTIZE)
            const uint32_t width = slots[i].dtype == KAT_BLOB_DTYPE_I8
                                       ? 1U
                                       : ((slots[i].dtype == KAT_BLOB_DTYPE_F16 ||
                                           slots[i].dtype == KAT_BLOB_DTYPE_BF16)
                                              ? 2U
                                              : (uint32_t)sizeof(float));
#else
            const uint32_t width = (slots[i].dtype == KAT_BLOB_DTYPE_F16 ||
                                     slots[i].dtype == KAT_BLOB_DTYPE_BF16)
                                        ? 2U
                                        : (uint32_t)sizeof(float);
#endif
            if (slots[i].byte_len != slot_floats(&slots[i]) * width) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (offset + slots[i].byte_len > byte_len) {
                return KAT_BLOB_ERR_SLOT;
            }
            slots[i].offset = offset;
            slots[i].arena = 0U;
            offset += slots[i].byte_len;
        } else {
            slots[i].offset = 0U;
            slots[i].arena = 0U; /* assigned by the layout pass below */
        }
        /* The per-channel table travels **after** the payload in the same record, so it is stepped
         * over here rather than looked for elsewhere; the trailing-byte check below would
         * otherwise reject every per-channel slot.
         *
         * 逐通道表在同一个记录的载荷**之后**，所以在这里跨过去而不是去别处找；否则下面的尾随
         * 字节检查会拒绝每一个逐通道槽。 */
#if defined(KAT_BLOB_WITH_DEQUANTIZE)
        if (slots[i].scale_count != 0U) {
            if (offset + (slots[i].scale_count * 4U) > byte_len) {
                return KAT_BLOB_ERR_SLOT;
            }
            slots[i].scales_at = offset;
            offset += slots[i].scale_count * 4U;
        }
#endif /* KAT_BLOB_WITH_DEQUANTIZE */
#if defined(KAT_BLOB_FIELD_DIGEST)
        if (kat_field_digest_active) {
            uint32_t c;
            kat_field_mix_name(p);
            kat_field_mix_u32(kat_field_dtype(slots[i].dtype));
            kat_field_mix_u32(slots[i].rank);
            for (k = 0U; k < 4U; ++k) {
                kat_field_mix_u32(slots[i].dims[k]);
            }
            kat_field_mix_u32(slots[i].byte_len);
            kat_field_mix_u32((uint32_t)slots[i].quant_kind);
            kat_field_mix_f32(slots[i].scale);
            kat_field_mix_u32((uint32_t)slots[i].zero_point);
            kat_field_mix_u32(slots[i].scale_count);
            kat_field_mix_u32(slots[i].flags);
            kat_field_mix_u32((slots[i].flags & KAT_BLOB_SLOT_PERSISTENT) != 0U ? 1U : 0U);
            kat_field_mix_u32((slots[i].flags & 2U) != 0U ? 1U : 0U);
            for (c = 0U; c < slots[i].scale_count; ++c) {
                kat_field_mix_f32(rd_f32(bytes + slots[i].scales_at + (4U * c)));
            }
            if (slots[i].byte_len != 0U) {
                kat_field_mix_bytes(bytes + slots[i].offset, slots[i].byte_len);
            }
        }
#endif
    }
    if (offset != byte_len) {
        return KAT_BLOB_ERR_SLOT;
    }
#if defined(KAT_BLOB_FIELD_DIGEST)
    if (kat_field_digest_active) {
        for (i = 0U; i < node_count; ++i) {
            uint32_t kk;
            kat_field_mix_u32((uint32_t)nodes[i].op);
            kat_field_mix_u32((uint32_t)nodes[i].act);
            kat_field_mix_u32((uint32_t)nodes[i].in_count);
            for (kk = 0U; kk < (uint32_t)nodes[i].in_count; ++kk) {
                kat_field_mix_u32(nodes[i].refs[kk]);
            }
            kat_field_mix_u32((uint32_t)nodes[i].out_count);
            for (kk = 0U; kk < (uint32_t)nodes[i].out_count; ++kk) {
                kat_field_mix_u32(nodes[i].refs[(uint32_t)nodes[i].in_count + kk]);
            }
            for (kk = 0U; kk < 4U; ++kk) {
                kat_field_mix_u32(nodes[i].p[kk]);
            }
            kat_field_mix_u32(nodes[i].dilation_h);
            kat_field_mix_u32(nodes[i].dilation_w);
        }
        *kat_field_digest_out = kat_field_digest;
        kat_field_digest_active = 0;
        return KAT_BLOB_OK;
    }
#endif

    /* Layout: first-fit reuse over live ranges. A runtime slot goes back into the free
     * list after the node that last touches it, so node i's output may land on a slot
     * whose last use was node i-1. Slots that are live at the same time never overlap,
     * and a node never lands on its own input (the release happens after the node).
     *
     * 布局：按活跃区间首次适配复用。槽在最后一个碰它的节点之后才回到空闲表，所以第 i 个
     * 节点的输出可以落在第 i-1 个节点最后用过的槽上。同时活跃的槽永不重叠，节点也永不会
     * 覆盖自己的输入（释放发生在节点之后）。 */
    /* Every reference is validated before the planner touches the slot tables. The
     * 2026-12-03 fuzz harness found this planner indexing `slots[ref]` and
     * `last_use[ref]` with a CRC-valid but malicious ref before the later check
     * below; the C++ reader already rejects the same graph at parse time. Keep
     * the two readers in step.
     *
     * 每个引用在规划器碰槽表之前就校验。2026-12-03 的 fuzz 发现：一个 CRC 合法但
     * 恶意的引用会让规划器在下面那条检查之前就索引 `slots[ref]` / `last_use[ref]`；
     * C++ 读取器在解析期已经拒绝同一张图。两个读取器必须同步。 */
    for (i = 0U; i < node_count; ++i) {
        for (k = 0U; k < (uint32_t)nodes[i].in_count + (uint32_t)nodes[i].out_count; ++k) {
            if (nodes[i].refs[k] >= slot_count) {
                return KAT_BLOB_ERR_TABLE;
            }
        }
    }
    for (i = 0U; i < slot_count; ++i) {
        last_use[i] = 0U;
        written[i] = 0;
        computed[i] = 0;
        placed_at[i] = 0;
    }
    for (i = 0U; i < node_count; ++i) {
        for (k = 0U; k < (uint32_t)nodes[i].in_count; ++k) {
            const uint32_t ref = nodes[i].refs[k];
            if (slots[ref].byte_len == 0U) {
                last_use[ref] = i;
            }
        }
        for (k = 0U; k < (uint32_t)nodes[i].out_count; ++k) {
            const uint32_t ref = nodes[i].refs[nodes[i].in_count + k];
            last_use[ref] = i;
            written[ref] = 1;
            if (nodes[i].op != KAT_BLOB_OP_INPUT) {
                computed[ref] = 1;
            }
        }
        /* The declaration's inputs are **read at the very end**, so their last use is this node:
         * without this line the arena planner would hand a declared output's memory to a later
         * buffer, and the answer would be overwritten after it was computed.
         *
         * 声明节点的输入是在**最后**读的，所以它们的最后使用就是这个节点：没有这一行，arena 规划器会
         * 把被声明的输出的内存交给后面的缓冲区，答案在算完之后被覆盖。 */
        if (nodes[i].op == KAT_BLOB_OP_OUTPUT) {
            for (k = 0U; k < (uint32_t)nodes[i].in_count; ++k) {
                last_use[nodes[i].refs[k]] = i;
            }
        }
    }
    /* A runtime slot that nothing computes is a **graph input**: its data can only come from the
     * caller. Slots computed solely by `input` nodes are the v2/v3 spelling of the same thing, so
     * one rule covers both versions. Ascending slot index is the order the caller supplies.
     *
     * 没有任何节点算出来的运行期槽是**图的输入**：它的数据只能来自调用方。只有 `input` 节点写它
     * 的槽是同一件事的 v2/v3 写法，于是一条规则覆盖两个版本。按槽下标升序就是调用方交缓冲区的
     * 顺序。 */
    graph_input_count = 0U;
    for (i = 0U; i < slot_count; ++i) {
        /* A flagged slot is the third kind: runtime, uncomputed, and **not the caller's**. It is
         * the graph's own memory across calls, so it is neither asked for nor copied over.
         *
         * 被标记的槽是第三种：运行期、没有写者、但**不是调用方的**。它是图跨调用自己的内存，所以既
         * 不索要也不覆盖。 */
        if (slots[i].byte_len == 0U && computed[i] == 0 && (slots[i].flags & KAT_BLOB_SLOT_PERSISTENT) == 0U) {
            graph_input[graph_input_count] = i;
            ++graph_input_count;
        }
    }
    cursor = 0U;
    free_count = 0U;
    /* Inputs are placed first and never released before their last use, so the first-fit state is
     * still "one tail region" when the node loop starts.
     *
     * 输入最先落位，并且在最后一次使用之前不会被释放，所以节点循环开始时首次适配的状态仍然是
     * "一段尾部区域"。 */
    for (k = 0U; k < graph_input_count; ++k) {
        slots[graph_input[k]].arena = cursor;
        placed_at[graph_input[k]] = 1;
        cursor += slot_floats(&slots[graph_input[k]]);
    }
    /* Persistent slots next, and for the same reason the inputs are first: nothing writes them, so
     * the node loop would never place them -- and an unplaced slot keeps `arena == 0`, which is
     * where the first input lives. The operator then reads and writes the caller's row instead of
     * its own state, which is exactly how the first version of this change failed: the second call
     * disagreed with the reference because the state had been aliased onto the input.
     *
     * 持久槽紧接着放，理由与输入最先放相同：没有节点写它们，于是节点循环永远不会给它们落位——而没落位
     * 的槽 `arena == 0`，那正是第一个输入所在的位置。算子于是读写调用方那一行而不是自己的状态，这正是
     * 这个改法的第一版失败的样子：第二次调用与参考不一致，因为状态被别名到了输入上。 */
    for (i = 0U; i < slot_count; ++i) {
        if (slots[i].byte_len == 0U && computed[i] == 0 && (slots[i].flags & KAT_BLOB_SLOT_PERSISTENT) != 0U) {
            slots[i].arena = cursor;
            placed_at[i] = 1;
            cursor += slot_floats(&slots[i]);
        }
    }
    for (i = 0U; i < node_count; ++i) {
        for (uint32_t which = 0U; which < (uint32_t)nodes[i].out_count; ++which) {
            const uint32_t target = nodes[i].refs[nodes[i].in_count + which];
            uint32_t need;
            uint32_t placed = 0U;
            int found = 0;
            /* An `input` node writes the caller's buffer, which was placed above as a graph input.
         * Placing it a second time would both waste arena and leave two live ranges overlapping.
         *
         * `input` 节点写的就是调用方的缓冲区，而它已在上面作为图输入落位。再落一次既浪费 arena，
         * 又会让两段活跃区间重叠。 */
            if (placed_at[target] != 0U) {
                continue;
            }
            placed_at[target] = 1;
            need = slot_floats(&slots[target]);
            for (k = 0U; k < free_count; ++k) {
                if (free_len[k] >= need) {
                    placed = free_off[k];
                    if (free_len[k] > need) {
                        free_off[k] += need;
                        free_len[k] -= need;
                    } else {
                        uint32_t move;
                        for (move = k; move + 1U < free_count; ++move) {
                            free_off[move] = free_off[move + 1U];
                            free_len[move] = free_len[move + 1U];
                        }
                        --free_count;
                    }
                    found = 1;
                    break;
                }
            }
            if (found == 0) {
                placed = cursor;
                cursor += need;
            }
            slots[target].arena = placed;
        }
        /* Release every slot whose last use was this node -- **after** all of its outputs are
         * placed, not after each one. Releasing inside the output loop lets a node's second output
         * reuse its first one's block: both die at the same node, so the free list looks like a
         * perfectly good place for it. It never showed up because every operator here wrote exactly
         * one slot until NMS, which writes two (`selected` and `count`) -- and the aliasing read as
         * `selected[0]` returning the count.
         *
         * 节点**每个**输出都落位**之后**才释放死槽，而不是每落一个就释放。放在输出循环里，节点的
         * 第二个输出就会复用第一个的块——两者的活跃区间在同一个节点结束，那块内存在空闲表里看着完全
         * 可用。它一直没暴露是因为本库里每个算子都只写一个槽，直到 NMS 写两个（`selected` 与
         * `count`）——而别名读出来是 `selected[0]` 返回了计数。 */
        for (k = 0U; k < slot_count; ++k) {
            /* A persistent slot is never released: its contents have to be there when the graph is
             * called again. The `kvdecode` fixture found this on the host side -- the caches were
             * right at the end of the decode nodes and overwritten by the gathering `concat`s
             * afterwards -- and the executor has to obey the same rule or the two decoders disagree
             * about what "persistent" means.
             *
             * 持久槽永不被释放：它的内容必须在图下次被调用时还在。`kvdecode` 夹具在宿主侧发现了
             * 这一点——缓存在解码节点结束时是对的，之后被收拢的 `concat` 覆盖——执行器也必须守同
             * 一条规则，否则两个解码器对"持久"的理解就不一致。 */
            if (slots[k].byte_len == 0U && last_use[k] == i && written[k] != 0 &&
                (slots[k].flags & KAT_BLOB_SLOT_PERSISTENT) == 0U) {
                uint32_t at = free_count;
                while (at > 0U && free_off[at - 1U] > slots[k].arena) {
                    free_off[at] = free_off[at - 1U];
                    free_len[at] = free_len[at - 1U];
                    --at;
                }
                free_off[at] = slots[k].arena;
                free_len[at] = slot_floats(&slots[k]);
                ++free_count;
            }
        }
    }
    if (cursor > arena_len) {
        return KAT_BLOB_ERR_ARENA;
    }
    view->arena_floats = cursor;

    /* Every reference has to resolve, and no node may write into a constant. */
    for (i = 0U; i < node_count; ++i) {
        for (k = 0U; k < (uint32_t)nodes[i].in_count + (uint32_t)nodes[i].out_count; ++k) {
            if (nodes[i].refs[k] >= slot_count) {
                return KAT_BLOB_ERR_TABLE;
            }
        }
        for (k = 0U; k < (uint32_t)nodes[i].out_count; ++k) {
            if (slots[nodes[i].refs[nodes[i].in_count + k]].byte_len != 0U) {
                return KAT_BLOB_ERR_TABLE;
            }
        }
        if (nodes[i].op != KAT_BLOB_OP_INPUT && nodes[i].in_count == 0U) {
            return KAT_BLOB_ERR_TABLE;
        }
    }

    /* One caller buffer per graph input, in the order the layout pass recorded them. A count
     * mismatch is a caller error and gets its own code, because "I brought the wrong number of
     * buffers" and "the graph is malformed" are different problems.
     *
     * 每个图输入一块调用方缓冲区，顺序即布局阶段记下的顺序。数量不符是调用方的错误，因此单独一个
     * 码——"我带的缓冲区数目不对"和"图是坏的"是两件不同的事。 */
    if (input_count != graph_input_count || (graph_input_count != 0U && inputs == 0)) {
        return KAT_BLOB_ERR_INPUT;
    }
    for (k = 0U; k < graph_input_count; ++k) {
        const uint32_t need = slot_floats(&slots[graph_input[k]]);
        if (inputs[k] == 0 || (input_lens != 0 && input_lens[k] != need)) {
            return KAT_BLOB_ERR_INPUT;
        }
        memcpy(arena + slots[graph_input[k]].arena, inputs[k], (size_t)need * sizeof(float));
    }

    for (i = 0U; i < node_count; ++i) {
        const kat_blob_node *node = &nodes[i];
        const kat_blob_slot *out_slot;
        infr_tensor out_t;
        infr_shape derived;
        infr_status status;
        /* The thirteen arms below were written against v2/v3's four names; deriving them here keeps
         * that shape while the record underneath is variadic. `w` and `b` are simply the second and
         * third inputs, which is what they always were.
         *
         * 下面十三个分支原本是对着 v2/v3 的四个名字写的；在这里派生出来，就让它们保持那个形状，
         * 而底下的记录已经是变长的。`w` 与 `b` 就是第二、第三个输入——它们一直都是。 */
        const uint32_t in_idx = node->in_count > 0U ? node->refs[0] : KAT_BLOB_NO_SLOT;
        const uint32_t out_idx = node->refs[node->in_count];
        const uint32_t w_idx = node->in_count > 1U ? node->refs[1] : KAT_BLOB_NO_SLOT;
        const uint32_t b_idx = node->in_count > 2U ? node->refs[2] : KAT_BLOB_NO_SLOT;
        if (node->op == KAT_BLOB_OP_INPUT || node->op == KAT_BLOB_OP_OUTPUT) {
            continue;
        }
        out_slot = &slots[out_idx];
        if (!bind_slot(bytes, out_slot, arena, &out_t)) {
            return KAT_BLOB_ERR_SLOT;
        }
        if (node->op == KAT_BLOB_OP_CONV2D) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_CONV2D)
            const kat_blob_slot *w_slot = &slots[w_idx];
            infr_tensor in_t;
            infr_tensor w_t;
            infr_conv2d_params params = {0};
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t) || !bind_slot(bytes, w_slot, arena, &w_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (w_slot->rank != 4U || node->p[3] == 0U || in_t.shape.dims[3] % node->p[3] != 0U) {
                return KAT_BLOB_ERR_SHAPE;
            }
            params.kernel_h = node->p[0];
            params.kernel_w = node->p[0];
            params.stride_h = node->p[1];
            params.stride_w = node->p[1];
            params.pad_h = node->p[2];
            params.pad_w = node->p[2];
            params.in_channels = in_t.shape.dims[3];
            params.out_channels = w_slot->dims[0];
            params.groups = node->p[3];
            if (w_slot->dims[1] != node->p[0] || w_slot->dims[2] != node->p[0] ||
                w_slot->dims[3] != params.in_channels / params.groups) {
                return KAT_BLOB_ERR_SHAPE;
            }
            if (infr_conv2d_output_shape(&params, &in_t.shape, &derived) != INFR_OK) {
                return KAT_BLOB_ERR_SHAPE;
            }
            if (!same_dims(out_slot, &derived)) {
                return KAT_BLOB_ERR_SHAPE;
            }
            status = infr_conv2d_f32(&in_t, &w_t, b_idx == KAT_BLOB_NO_SLOT ? 0 : constant_of(bytes, &slots[b_idx]),
                                     &params, &out_t, workspace);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_MAX_POOL2D) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_POOL)
            infr_tensor in_t;
            infr_pool_params params;
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            params.kernel_h = node->p[0];
            params.kernel_w = node->p[0];
            params.stride_h = node->p[1];
            params.stride_w = node->p[1];
            params.pad_h = node->p[2];
            params.pad_w = node->p[2];
            params.channels = in_t.shape.dims[3];
            if (infr_max_pool2d_output_shape(&params, &in_t.shape, &derived) != INFR_OK) {
                return KAT_BLOB_ERR_SHAPE;
            }
            if (!same_dims(out_slot, &derived)) {
                return KAT_BLOB_ERR_SHAPE;
            }
            status = infr_max_pool2d_f32(&in_t, &params, &out_t, workspace);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_MEAN_HW) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_POOL)
            infr_tensor in_t;
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            status = infr_mean_hw_f32(&in_t, &out_t, workspace);
#else
            return KAT_BLOB_ERR_OP;
#endif
#if defined(KAT_BLOB_WITH_DEQUANTIZE)
        } else if (node->op == KAT_BLOB_OP_DEQUANTIZE) {
            /* int8 constant in, fp32 out: the one arm that reads a slot whose payload is not four
             * bytes wide, and the only way this executor can hold a decoder's weights as int8 at
             * rest while computing in fp32 (P4.10 A2).
             *
             * The per-channel table is walked here rather than by a kernel, for the reason
             * `conv2d` states: no kernel signature carries an axis, so resolving one slice's
             * parameters is the graph layer's job. Reading the whole matrix with one scale still
             * produces plausible logits, which is why the fixture's expectation was computed from
             * the very bytes in the blob.
             *
             * int8 常量进、fp32 出：唯一读非四字节载荷的分支，也是本执行器能把解码器权重以 int8
             * 静态存放、却用 fp32 计算的唯一路径（P4.10 A2）。
             *
             * 逐通道表在这里被走过而不是由内核走，理由 `conv2d` 已写明：内核签名不带轴，所以解析
             * 某一片的参数是图层的职责。整张矩阵用一个 scale 去读仍然产出看起来合理的 logits，
             * 这正是夹具的期望值从 blob 里那些字节算出来的原因。 */
            const kat_blob_slot *x_slot = &slots[in_idx];
            const uint32_t n = slot_floats(out_slot);
            const int8_t *codes;
            float *floats;
            if (x_slot->dtype != KAT_BLOB_DTYPE_I8 || x_slot->byte_len == 0U || x_slot->quant_kind == 0U ||
                slot_floats(x_slot) != n) {
                return KAT_BLOB_ERR_SLOT;
            }
            codes = codes_of(bytes, x_slot);
            floats = arena + out_slot->arena;
            status = INFR_OK;
            if (x_slot->quant_kind == 2U) {
                const uint32_t channels = x_slot->rank == 0U ? 0U : x_slot->dims[0];
                uint32_t channel;
                if (channels == 0U || x_slot->scale_count != channels || (n % channels) != 0U) {
                    return KAT_BLOB_ERR_SLOT;
                }
                for (channel = 0U; channel < channels && status == INFR_OK; ++channel) {
                    infr_quant one;
                    one.kind = INFR_QUANT_PER_TENSOR;
                    one.scale = rd_f32(bytes + x_slot->scales_at + (4U * channel));
                    one.zero_point = x_slot->zero_point;
                    one.requant_multiplier = 0.0F;
                    one.requant_multiplier_q31 = 0;
                    one.requant_shift = 0;
                    one.channel_scales = 0;
                    one.channel_zero_points = 0;
                    one.channel_count = 1U;
                    one.axis = 0U;
                    status = infr_dequantize_i8(codes + (channel * (n / channels)), floats + (channel * (n / channels)),
                                                n / channels, &one);
                }
            } else {
                infr_quant one;
                one.kind = INFR_QUANT_PER_TENSOR;
                one.scale = x_slot->scale;
                one.zero_point = x_slot->zero_point;
                one.requant_multiplier = 0.0F;
                one.requant_multiplier_q31 = 0;
                one.requant_shift = 0;
                one.channel_scales = 0;
                one.channel_zero_points = 0;
                one.channel_count = 1U;
                one.axis = 0U;
                status = infr_dequantize_i8(codes, floats, n, &one);
            }
#endif
        } else if (node->op == KAT_BLOB_OP_DEQUANTIZE_I4) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_DEQUANTIZE_I4)
            /* Four bits per value, one scale per group: the packing a weight-heavy decoder ships
             * with, decoded here **by this reader's own arithmetic** rather than by
             * `infr_dequantize_i4`. A chain that called the product kernel would agree with the
             * library by construction, and the whole point of a second implementation is that it
             * does not.
             *
             * The group size is a quotient -- the decoded extent divided by the table's length --
             * and the offset lives here, not in the record, the same two decisions the kernel
             * documents. Nibble order is low first, which is the order `measure_int4_decode.c`
             * priced.
             *
             * 每个值四比特、每组一个 scale：权重占主体的解码器所携带的打包，在这里由**本读取器自己的
             * 算术**解出，而不是调 `infr_dequantize_i4`。调用产品内核的链在构造上就会与本库一致，而
             * 第二份实现的要义正是不一致。
             *
             * 组大小是两个范围的商——解码后的个数除以表长——偏移住在这里而不在记录里，这两条与内核
             * 写下的相同。半字节顺序是低在前，也就是 `measure_int4_decode.c` 定过价的顺序。 */
            const kat_blob_slot *packed = &slots[in_idx];
            const kat_blob_slot *table = &slots[w_idx];
            const uint8_t *codes;
            const float *scales;
            float *floats;
            uint32_t n = slot_floats(out_slot);
            uint32_t groups = slot_floats(table);
            uint32_t per_group;
            uint32_t i;
            if (packed->dtype != KAT_BLOB_DTYPE_I8 || packed->quant_kind != 3U || packed->byte_len == 0U ||
                (2U * packed->byte_len) != n) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (table->dtype != KAT_BLOB_DTYPE_F32 || groups == 0U || table->byte_len != (4U * groups) ||
                (n % groups) != 0U) {
                return KAT_BLOB_ERR_SLOT;
            }
            per_group = n / groups;
            codes = codes_of(bytes, packed);
            scales = constant_of(bytes, table);
            floats = arena + out_slot->arena;
            if (codes == NULL || scales == NULL || floats == NULL) {
                return KAT_BLOB_ERR_SLOT;
            }
            for (i = 0U; i < n; ++i) {
                const uint32_t shift = (i & 1U) != 0U ? 4U : 0U;
                const int32_t code = (int32_t)((codes[i / 2U] >> shift) & 0x0FU) - 8;
                floats[i] = (float)code * scales[i / per_group];
            }
            status = INFR_OK;
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_FC) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_FC)
            const kat_blob_slot *w_slot = &slots[w_idx];
            const infr_kernel_desc *fc;
            infr_tensor in_t;
            infr_tensor w_t;
            const float *w_data;
            const float *b_data;
            float *out_data = arena + out_slot->arena;
            const float *in_data = arena + slots[in_idx].arena;
            uint32_t oc;
            uint32_t row;
            uint32_t rows;
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t) || !bind_slot(bytes, w_slot, arena, &w_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            /* Several **rows** per node: a decoder's projections are `[tokens, in]`, and the per-row
             * spelling needs one node and one slot per token per projection. `rows` comes from the
             * operands the caller declared, so `rows == 1` is the single-vector case every blob
             * written before this line uses.
             *
             * 一个节点处理**多行**：解码器的投影是 `[tokens, in]`，逐行写法要为每个词、每个投影各备
             * 一个节点和一个槽。`rows` 由调用方声明的操作数推出，`rows == 1` 就是这一行之前每个 blob
             * 都在用的单向量情形。 */
            if (w_slot->rank != 2U || w_slot->dims[1] == 0U || slot_floats(&slots[in_idx]) % w_slot->dims[1] != 0U ||
                (slot_floats(&slots[in_idx]) / w_slot->dims[1]) * w_slot->dims[0] != slot_floats(out_slot)) {
                return KAT_BLOB_ERR_SHAPE;
            }
            rows = slot_floats(&slots[in_idx]) / w_slot->dims[1];
            if (infr_kernel_register_scalar() != INFR_OK) {
                return INFR_ERR_NOT_IMPLEMENTED;
            }
            fc = infr_kernel_find("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
            if (fc == 0) {
                return INFR_ERR_NOT_IMPLEMENTED;
            }
            w_data = floats_of(bytes, w_slot, arena);
            b_data = b_idx == KAT_BLOB_NO_SLOT ? 0 : constant_of(bytes, &slots[b_idx]);
            status = INFR_OK;
            for (row = 0U; row < rows && status == INFR_OK; ++row) {
                const float *row_in = in_data + (row * w_slot->dims[1]);
                float *row_out = out_data + (row * w_slot->dims[0]);
                for (oc = 0U; oc < w_slot->dims[0]; ++oc) {
                    const void *inputs[2];
                    void *outputs[1];
                    float acc = 0.0F;
                    inputs[0] = row_in;
                    inputs[1] = &w_data[oc * w_slot->dims[1]];
                    outputs[0] = &acc;
                    status = fc->fn(inputs, outputs, w_slot->dims[1], 0);
                    if (status != INFR_OK) {
                        break;
                    }
                    row_out[oc] = acc + (b_data == 0 ? 0.0F : b_data[oc]);
                }
            }
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_SLICE) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_LAYOUT)
            /* One axis, four numbers: `p[0]` axis, `p[1]` start, `p[2]` end (`TO_END` for the
             * whole axis), `p[3]` step (`0` means 1). Non-negative indices only -- a signed
             * encoding in a `u32` field would be a rule nobody remembers.
             *
             * 一条轴、四个数：`p[0]` 轴，`p[1]` 起点，`p[2]` 终点（`TO_END` 表示整轴），`p[3]`
             * 步长（`0` 表示 1）。只接受非负下标——在 `u32` 里编码负数会变成一条没人记得住的规则。 */
            infr_tensor in_t;
            infr_slice_params params;
            memset(&params, 0, sizeof(params));
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            params.axis_count = 1U;
            params.axis[0] = node->p[0];
            params.start[0] = (int64_t)node->p[1];
            params.end[0] = node->p[2] == KAT_BLOB_SLICE_TO_END ? INT64_MAX : (int64_t)node->p[2];
            params.step[0] = node->p[3] == 0U ? 1 : (int64_t)node->p[3];
            if (infr_slice_output_shape(&in_t.shape, &params, &derived) != INFR_OK) {
                return KAT_BLOB_ERR_SHAPE;
            }
            if (!same_dims(out_slot, &derived)) {
                return KAT_BLOB_ERR_SHAPE;
            }
            status = infr_slice_f32(&in_t, &params, &out_t, workspace);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_TRANSPOSE) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_LAYOUT)
            /* `p[0]` rank, `p[1]` the permutation packed 3 bits per axis. */
            infr_tensor in_t;
            infr_transpose_params params;
            uint32_t a;
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            memset(&params, 0, sizeof(params));
            params.rank = node->p[0];
            if (params.rank > 4U) {
                return KAT_BLOB_ERR_SHAPE;
            }
            for (a = 0U; a < params.rank; ++a) {
                params.perm[a] = KAT_BLOB_PERM_OF(node->p[1], a);
            }
            if (infr_transpose_output_shape(&in_t.shape, &params, &derived) != INFR_OK ||
                !same_dims(out_slot, &derived)) {
                return KAT_BLOB_ERR_SHAPE;
            }
            status = infr_transpose_f32(&in_t, &params, &out_t, workspace);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_CONCAT) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_LAYOUT)
            /* Two inputs (`in` and `w`) joined along `p[0]`. */
            infr_tensor a_t;
            infr_tensor b_t;
            const infr_tensor *inputs[2];
            infr_concat_params params;
            if (!bind_slot(bytes, &slots[in_idx], arena, &a_t) || !bind_slot(bytes, &slots[w_idx], arena, &b_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            inputs[0] = &a_t;
            inputs[1] = &b_t;
            memset(&params, 0, sizeof(params));
            params.axis = node->p[0];
            params.input_count = 2U;
            if (infr_concat_output_shape(inputs, &params, &derived) != INFR_OK || !same_dims(out_slot, &derived)) {
                return KAT_BLOB_ERR_SHAPE;
            }
            status = infr_concat_f32(inputs, &params, &out_t, workspace);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_RESIZE) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_LAYOUT)
            /* `p[0]` mode (0 = nearest), `p[1]` the output extents packed 8 bits per axis. */
            infr_tensor in_t;
            infr_resize_params params;
            int64_t extents[4];
            uint32_t a;
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            memset(&params, 0, sizeof(params));
            params.rank = in_t.shape.rank;
            for (a = 0U; a < params.rank; ++a) {
                extents[a] = (int64_t)KAT_BLOB_DIM_OF(node->p[1], a);
            }
            for (a = params.rank; a < 4U; ++a) {
                extents[a] = 0;
            }
            for (a = 0U; a < params.rank; ++a) {
                params.out_dims[a] = extents[a];
            }
            if (node->p[0] != 0U) {
                /* The library implements nearest only, deliberately: bilinear is window arithmetic
                 * that belongs to `conv2d`'s family, so a mode this vocabulary cannot mean is a
                 * malformed node rather than a fallback.
                 *
                 * 本库只实现最近邻（双线性属于 `conv2d` 那套窗口算术），所以词表里表达不出的模式
                 * 是坏节点，而不是一个可回退的选项。 */
                return KAT_BLOB_ERR_SHAPE;
            }
            params.mode = INFR_RESIZE_NEAREST;
            if (infr_resize_output_shape(&in_t.shape, &params, &derived) != INFR_OK || !same_dims(out_slot, &derived)) {
                return KAT_BLOB_ERR_SHAPE;
            }
            status = infr_resize_f32(&in_t, &params, &out_t);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_PAD) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_LAYOUT)
            /* `p[a] = before << 16 | after`, the packing `blobfmt` states next to the code. */
            infr_tensor in_t;
            infr_pad_params params;
            uint32_t axis;
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (in_t.shape.rank > 4U) {
                return KAT_BLOB_ERR_SHAPE;
            }
            memset(&params, 0, sizeof params);
            params.rank = in_t.shape.rank;
            for (axis = 0U; axis < params.rank; ++axis) {
                params.before[axis] = node->p[axis] >> 16;
                params.after[axis] = node->p[axis] & 0xFFFFU;
            }
            status = infr_pad_f32(&in_t, &params, &out_t);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_SOFTMAX) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_LAYOUT)
            infr_tensor in_t;
            infr_softmax_params params;
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            params.axis = node->p[0];
            status = infr_softmax_f32(&in_t, &params, &out_t, workspace);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (node->op == KAT_BLOB_OP_LAYER_NORM) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_LAYOUT)
            /* `w`/`b` are the second and third operands, which is where a v2/v3 record has always
             * kept a weight and a bias -- this arm simply never asked for them, so a node that
             * named them was decoded as a bare normalisation. A node that names neither keeps
             * that behaviour exactly (NULL, NULL), so every blob written before this line means
             * what it meant then; a node that names one gets it bound, because the operator takes
             * an optional scale and an optional bias independently.
             *
             * `w`/`b` 是第二、第三个操作数——v2/v3 记录一直把权重与偏置放在那里，只是这个分支从没
             * 去取，于是点名了它们的节点被解码成了裸归一化。两个都不点名的节点行为逐字不变
             *（NULL、NULL），所以这一行之前写下的每个 blob 含义都不变；点名了的上一个就被绑定，
             * 因为算子对 scale 与 bias 是各自可选的。 */
            infr_tensor in_t;
            infr_tensor scale_t;
            infr_tensor bias_t;
            infr_layer_norm_params params;
            const infr_tensor *scale = NULL;
            const infr_tensor *bias = NULL;
            if (!bind_slot(bytes, &slots[in_idx], arena, &in_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (w_idx != KAT_BLOB_NO_SLOT) {
                if (!bind_slot(bytes, &slots[w_idx], arena, &scale_t)) {
                    return KAT_BLOB_ERR_SLOT;
                }
                scale = &scale_t;
            }
            if (b_idx != KAT_BLOB_NO_SLOT) {
                if (!bind_slot(bytes, &slots[b_idx], arena, &bias_t)) {
                    return KAT_BLOB_ERR_SLOT;
                }
                bias = &bias_t;
            }
            params.axis = node->p[0];
            memcpy(&params.epsilon, &node->p[1], sizeof(params.epsilon));
            status = infr_layer_norm_f32(&in_t, scale, bias, &params, &out_t);
#else
            return KAT_BLOB_ERR_OP;
#endif
        } else if (binary_kernel_name(node->op) != 0) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_BINARY)
            /* Binary node: `in_slot` and `w_slot` are the two operands (the field a
             * weightful node uses for its filter), `b_slot` stays empty. */
            const kat_blob_slot *a_slot = &slots[in_idx];
            const kat_blob_slot *b_slot = &slots[w_idx];
            const infr_kernel_desc *binary;
            const char *kernel = binary_kernel_name(node->op);
            const uint32_t count = slot_floats(out_slot);
            const void *operands[2];
            void *product[1];
            if (infr_kernel_register_scalar() != INFR_OK) {
                return INFR_ERR_NOT_IMPLEMENTED;
            }
            /* `p[0] == 1`: the right operand is **one factor per output channel** rather
             * than a tensor of the same shape -- MobileNet's squeeze-and-excite gate is
             * exactly that (a 1x1xC vector times an HxWxC feature map), and writing it as
             * a full-size constant would cost 1.7 MB of weights to say 96 numbers.
             *
             * The map is NHWC, so the elements that share a factor sit at `pixel * C + c`
             * for a fixed `c`: they are **C apart**, not adjacent. `scale` multiplies one
             * contiguous run by one factor, so calling it once per channel would take
             * channel 0's first element, channel 1's first element, ... as one run -- the
             * wrong factors, on a map with more than one pixel. `mul` over one pixel's C
             * elements is the same arithmetic with the access pattern the layout really
             * has: one call per pixel, no new claim, and no materialised gate.
             *
             * `p[0] == 1`：右操作数是**每个输出通道一个因子**而不是同形状张量——MobileNet
             * 的 SE 门正是这个形状，写成整尺寸常量等于花 1.7 MB 权重去表达 96 个数。特征图
             * 是 NHWC，共享同一因子的元素下标为 `pixel * C + c`，**相隔 C** 而不是相邻；
             * `scale` 是“一段连续元素乘同一个因子”，按通道各调一次等于把各通道首元素当成
             * 同一通道。改为对一个像素的 C 个元素调一次 `mul`：算术相同、访问顺序正确，
             * 不需要新 claim，也不需要物化门向量。旧写法乘错因子这件事见 gaps G-103。 */
            if (node->p[0] == 1U) {
                const uint32_t channels = out_slot->dims[3];
                const uint32_t pixels = channels == 0U ? 0U : count / channels;
                const infr_kernel_desc *gate;
                float *out_data = arena + out_slot->arena;
                const float *in_data = arena + a_slot->arena;
                const float *factors = floats_of(bytes, b_slot, arena);
                uint32_t pixel;
                if (count == 0U || channels == 0U || pixels * channels != count || slot_floats(a_slot) != count ||
                    slot_floats(b_slot) != channels) {
                    return KAT_BLOB_ERR_SHAPE;
                }
                gate = infr_kernel_find(kernel, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
                if (gate == 0) {
                    return INFR_ERR_NOT_IMPLEMENTED;
                }
                status = INFR_OK;
                for (pixel = 0U; pixel < pixels; ++pixel) {
                    const void *gate_in[2];
                    void *gate_out[1];
                    gate_in[0] = in_data + ((size_t)pixel * channels);
                    gate_in[1] = factors;
                    gate_out[0] = out_data + ((size_t)pixel * channels);
                    status = gate->fn(gate_in, gate_out, channels, 0);
                    if (status != INFR_OK) {
                        break;
                    }
                }
                if (status != INFR_OK) {
                    return (int)status;
                }
                if (node->act != 0U) {
                    const infr_act_f32_fn act = infr_activation_f32((infr_activation)node->act);
                    if (act == 0) {
                        return KAT_BLOB_ERR_OP;
                    }
                    act(out_data, out_data, count);
                }
                continue;
            }
            if (slot_floats(a_slot) != count || slot_floats(b_slot) != count) {
                return KAT_BLOB_ERR_SHAPE;
            }
            binary = infr_kernel_find(kernel, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
            if (binary == 0) {
                return INFR_ERR_NOT_IMPLEMENTED;
            }
            /* Both operands through `floats_of`: a residual `add` has two runtime slots and an
             * equal-extent `mul` against a stored tensor has one of each. Reading the arena for
             * a constant (or the flash image for a runtime slot) is a wrong pointer either way.
             *
             * 两个操作数都走 `floats_of`：残差 `add` 两侧都是运行期槽，而等长的 `mul` 对着存好的
             * 常量时一侧是常量。对常量读 arena（或对运行期槽读 flash 映像）都是错指针。 */
            operands[0] = floats_of(bytes, a_slot, arena);
            operands[1] = floats_of(bytes, b_slot, arena);
            product[0] = arena + out_slot->arena;
            status = binary->fn(operands, product, count, 0);
#else
            return KAT_BLOB_ERR_OP;
#endif
#if defined(KAT_BLOB_WITH_LSTM)
        } else if (node->op == KAT_BLOB_OP_LSTM) {
            /* ONNX `LSTM` at `seq_length == 1`. Input order is positional, so the two optional
             * operands come last: `[x, h, c, W, R]`, then `B`, then `P`. `w_idx`/`b_idx` above do
             * not apply here -- ONNX's `B` is the fourth operand, not the second.
             *
             * ONNX 的 `LSTM` 在 `seq_length == 1`。输入是按下标定位的，所以两个可选操作数排在最后：
             * `[x, h, c, W, R]`，然后 `B`，然后 `P`。上面派生的 `w_idx`/`b_idx` 在这里不适用——
             * ONNX 的 `B` 是第四个操作数，不是第二个。 */
            infr_lstm_params params;
            infr_tensor x_t;
            infr_tensor h_t;
            infr_tensor c_t;
            infr_tensor w_t;
            infr_tensor r_t;
            infr_tensor b_t;
            infr_tensor p_t;
            infr_tensor h_next;
            infr_tensor c_next;
            const infr_tensor *optional_b = 0;
            const infr_tensor *optional_p = 0;
            union {
                uint32_t u;
                float f;
            } clip_bits;
            if (node->in_count < 5U || node->in_count > 7U || node->out_count != 2U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &x_t) ||
                !bind_slot(bytes, &slots[node->refs[1]], arena, &h_t) ||
                !bind_slot(bytes, &slots[node->refs[2]], arena, &c_t) ||
                !bind_slot(bytes, &slots[node->refs[3]], arena, &w_t) ||
                !bind_slot(bytes, &slots[node->refs[4]], arena, &r_t)) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (node->in_count > 5U) {
                if (!bind_slot(bytes, &slots[node->refs[5]], arena, &b_t)) {
                    return KAT_BLOB_ERR_SLOT;
                }
                optional_b = &b_t;
            }
            if (node->in_count > 6U) {
                if (!bind_slot(bytes, &slots[node->refs[6]], arena, &p_t)) {
                    return KAT_BLOB_ERR_SLOT;
                }
                optional_p = &p_t;
            }
            if (!bind_slot(bytes, &slots[node->refs[node->in_count + 0U]], arena, &h_next) ||
                !bind_slot(bytes, &slots[node->refs[node->in_count + 1U]], arena, &c_next)) {
                return KAT_BLOB_ERR_SLOT;
            }
            params.hidden = node->p[0];
            params.dirs = node->p[1];
            clip_bits.u = node->p[2];
            params.clip = clip_bits.f;
            status = infr_lstm_f32(&x_t, &w_t, &r_t, optional_b, &h_t, &c_t, optional_p, &params, &h_next, &c_next,
                                   workspace);
#endif /* KAT_BLOB_WITH_LSTM */
#if defined(KAT_BLOB_WITH_SVDF)
        } else if (node->op == KAT_BLOB_OP_SVDF) {
            /* `[input, weights_feature, weights_time, bias?, state]`, and the last one is written by
             * the operator: a constant state slot is refused here for the same reason the reader
             * refuses it on the host -- the blob's bytes do not take writes.
             *
             * `[输入, 特征权重, 时间权重, 偏置?, 状态]`，最后那个由算子写入：常量状态槽在这里被拒绝，
             * 理由与宿主读取器相同——blob 自己的字节不接受写入。 */
            infr_svdf_params svdf_params;
            infr_tensor svdf_in;
            infr_tensor svdf_feature;
            infr_tensor svdf_time;
            infr_tensor svdf_bias;
            infr_tensor svdf_state;
            infr_tensor svdf_out;
            const float *svdf_bias_ptr = 0;
            if (node->in_count < 4U || node->in_count > 5U || node->out_count != 1U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &svdf_in) ||
                !bind_slot(bytes, &slots[node->refs[1]], arena, &svdf_feature) ||
                !bind_slot(bytes, &slots[node->refs[2]], arena, &svdf_time) ||
                !bind_slot(bytes, &slots[node->refs[node->in_count - 1U]], arena, &svdf_state) ||
                !bind_slot(bytes, &slots[node->refs[node->in_count]], arena, &svdf_out)) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (slots[node->refs[node->in_count - 1U]].byte_len != 0U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (node->in_count == 5U) {
                if (!bind_slot(bytes, &slots[node->refs[3]], arena, &svdf_bias)) {
                    return KAT_BLOB_ERR_SLOT;
                }
                svdf_bias_ptr = (const float *)svdf_bias.data;
            }
            svdf_params.num_filters = node->p[0];
            svdf_params.num_units = node->p[1];
            svdf_params.memory_size = node->p[2];
            status = infr_svdf_f32(&svdf_in, &svdf_feature, &svdf_time, svdf_bias_ptr, &svdf_state, &svdf_params,
                                   &svdf_out, workspace);
#endif /* KAT_BLOB_WITH_SVDF */
#if defined(KAT_BLOB_WITH_ATTENTION)
        } else if (node->op == KAT_BLOB_OP_ATTENTION) {
            /* The two extents a slot cannot state -- how many query heads there are and the score
             * scale -- plus whether the mask is causal. Everything else comes from the slots.
             *
             * 槽说不出来的两个尺寸——几个查询头与分数缩放——加上掩码是否因果。其余全部来自槽。 */
            infr_attention_params attention_params;
            infr_tensor attention_q;
            infr_tensor attention_k;
            infr_tensor attention_v;
            infr_tensor attention_out;
            union {
                uint32_t u;
                float f;
            } attention_scale;
            if (node->in_count != 3U || node->out_count != 1U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &attention_q) ||
                !bind_slot(bytes, &slots[node->refs[1]], arena, &attention_k) ||
                !bind_slot(bytes, &slots[node->refs[2]], arena, &attention_v) ||
                !bind_slot(bytes, &slots[node->refs[3]], arena, &attention_out)) {
                return KAT_BLOB_ERR_SLOT;
            }
            attention_params.heads = node->p[0];
            attention_scale.u = node->p[1];
            attention_params.scale = attention_scale.f;
            attention_params.causal = (uint8_t)node->p[2];
            status = infr_attention_f32(&attention_q, &attention_k, &attention_v, &attention_params, &attention_out,
                                        workspace);
        } else if (node->op == KAT_BLOB_OP_ATTENTION_CACHE) {
            /* The caches are written operands, so a constant one would be a write into the blob's own
             * bytes; the executor refuses it here for the same reason the host reader does.
             *
             * 缓存是被写入的操作数，所以常量缓存等于往 blob 自己的字节里写；执行器在这里拒绝它，
             * 理由与宿主读取器相同。 */
            infr_attention_cache_params cache_params;
            infr_tensor cache_q;
            infr_tensor cache_k;
            infr_tensor cache_v;
            infr_tensor cache_key;
            infr_tensor cache_value;
            infr_tensor cache_out;
            union {
                uint32_t u;
                float f;
            } cache_scale;
            if (node->in_count != 5U || node->out_count != 1U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (slots[node->refs[3]].byte_len != 0U || slots[node->refs[4]].byte_len != 0U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &cache_q) ||
                !bind_slot(bytes, &slots[node->refs[1]], arena, &cache_k) ||
                !bind_slot(bytes, &slots[node->refs[2]], arena, &cache_v) ||
                !bind_slot(bytes, &slots[node->refs[3]], arena, &cache_key) ||
                !bind_slot(bytes, &slots[node->refs[4]], arena, &cache_value) ||
                !bind_slot(bytes, &slots[node->refs[5]], arena, &cache_out)) {
                return KAT_BLOB_ERR_SLOT;
            }
            cache_params.heads = node->p[0];
            cache_params.position = node->p[1];
            cache_scale.u = node->p[2];
            cache_params.scale = cache_scale.f;
            status = infr_attention_cache_f32(&cache_q, &cache_k, &cache_v, &cache_key, &cache_value, &cache_params,
                                              &cache_out, workspace);
#endif /* KAT_BLOB_WITH_ATTENTION */
#if defined(KAT_BLOB_WITH_MINIMIND)
        } else if (node->op == KAT_BLOB_OP_EMBEDDING) {
            /* The indices are not a tensor: they are read straight out of the blob's bytes as int32,
             * which is the one place a reader here touches a non-fp32 payload.
             *
             * 下标不是张量：直接从 blob 的字节里按 int32 读，这是这里唯一接触非 fp32 载荷的地方。 */
            infr_embedding_params emb_params;
            infr_tensor emb_table;
            infr_tensor emb_out;
            if (node->in_count != 2U || node->out_count != 1U) {
                return KAT_BLOB_ERR_TABLE;
            }
            /* The fp32 slot record keeps the payload offset, not the dtype, so the index slot's type is
             * read back out of the header the offset was derived from -- one word, at a fixed place,
             * rather than a second copy of the slot table.
             *
             * fp32 的槽记录只留载荷偏移、不留 dtype，所以索引槽的类型要从推导该偏移的那段头里读回来
             * ——一个固定位置的词，而不是再存一份槽表。 */
            if (slots[node->refs[1]].offset < KAT_BLOB_SLOT_HEADER ||
                rd_u32(bytes + slots[node->refs[1]].offset - KAT_BLOB_SLOT_HEADER + 16U) != 3U) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &emb_table) ||
                !bind_slot(bytes, &slots[node->refs[2]], arena, &emb_out)) {
                return KAT_BLOB_ERR_SLOT;
            }
            emb_params.tokens = node->p[0];
            status = infr_embedding_f32(&emb_table, (const int32_t *)(bytes + slots[node->refs[1]].offset), &emb_params,
                                        &emb_out);
        } else if (node->op == KAT_BLOB_OP_RMS_NORM) {
            infr_rms_norm_params rms_params;
            infr_tensor rms_x;
            infr_tensor rms_w;
            infr_tensor rms_out;
            union {
                uint32_t u;
                float f;
            } rms_epsilon;
            if (node->in_count != 2U || node->out_count != 1U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &rms_x) ||
                !bind_slot(bytes, &slots[node->refs[1]], arena, &rms_w) ||
                !bind_slot(bytes, &slots[node->refs[2]], arena, &rms_out)) {
                return KAT_BLOB_ERR_SLOT;
            }
            rms_epsilon.u = node->p[0];
            rms_params.epsilon = rms_epsilon.f;
            status = infr_rms_norm_f32(&rms_x, &rms_w, &rms_params, &rms_out, workspace);
        } else if (node->op == KAT_BLOB_OP_ROPE) {
            infr_rope_params rope_params;
            infr_tensor rope_x;
            infr_tensor rope_cos;
            infr_tensor rope_sin;
            infr_tensor rope_out;
            if (node->in_count != 3U || node->out_count != 1U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &rope_x) ||
                !bind_slot(bytes, &slots[node->refs[1]], arena, &rope_cos) ||
                !bind_slot(bytes, &slots[node->refs[2]], arena, &rope_sin) ||
                !bind_slot(bytes, &slots[node->refs[3]], arena, &rope_out)) {
                return KAT_BLOB_ERR_SLOT;
            }
            rope_params.positions = node->p[0];
            rope_params.start = node->p[1];
            status = infr_rope_f32(&rope_x, &rope_cos, &rope_sin, &rope_params, &rope_out, workspace);
#endif /* KAT_BLOB_WITH_MINIMIND */
#if defined(KAT_BLOB_WITH_NMS)
        } else if (node->op == KAT_BLOB_OP_NMS) {
            infr_nms_params nms_params;
            infr_tensor nms_boxes;
            infr_tensor nms_scores;
            union {
                uint32_t u;
                float f;
            } nms_scale;
            int32_t *nms_selected;
            uint32_t *nms_count;
            if (node->in_count != 2U || node->out_count != 2U) {
                return KAT_BLOB_ERR_TABLE;
            }
            /* Both outputs are int32 **runtime** slots. `bind_slot` builds an fp32 view, so it is
             * not used for them: the slot's arena offset is the address, and the dtype was already
             * accepted by the layout pass because int32 is four bytes wide like fp32.
             *
             * 两个输出都是 int32 的**运行期**槽。`bind_slot` 造的是 fp32 视图，所以不用于它们：
             * 槽的 arena 偏移就是地址，而布局阶段已经接受了这个 dtype——int32 与 fp32 一样是四字节。
             */
            if (slots[node->refs[2]].byte_len != 0U || slots[node->refs[3]].byte_len != 0U) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &nms_boxes) ||
                !bind_slot(bytes, &slots[node->refs[1]], arena, &nms_scores)) {
                return KAT_BLOB_ERR_SLOT;
            }
            nms_selected = (int32_t *)(arena + slots[node->refs[2]].arena);
            nms_count = (uint32_t *)(arena + slots[node->refs[3]].arena);
            nms_params.max_output_size = node->p[0];
            nms_scale.u = node->p[1];
            nms_params.iou_threshold = nms_scale.f;
            nms_scale.u = node->p[2];
            nms_params.score_threshold = nms_scale.f;
            status = infr_nms_f32(&nms_boxes, &nms_scores, &nms_params, nms_selected, nms_count, workspace);
#endif /* KAT_BLOB_WITH_NMS */
#if defined(KAT_BLOB_WITH_TRANSPOSE_CONV)
        } else if (node->op == KAT_BLOB_OP_TRANSPOSE_CONV) {
            /* `inputs = [input, filter, bias?]`; the four parameters pack the geometry in pairs, and
             * the channel counts come from the slots. The data type is a single `ctx` rather than a
             * registry lookup: the transpose convolution is an L2 operator, not a kernel.
             *
             * `inputs = [输入, 滤波器, 偏置?]`；四个参数把几何按对打包，通道数来自槽。dtype 是一次
             * `ctx` 而不是注册表查找：转置卷积是 L2 算子，不是内核。 */
            infr_conv_transpose_params tconv_params;
            infr_tensor tconv_in;
            infr_tensor tconv_w;
            infr_tensor tconv_b;
            infr_tensor tconv_out;
            const float *tconv_bias = 0;
            if (node->in_count < 2U || node->in_count > 3U || node->out_count != 1U) {
                return KAT_BLOB_ERR_TABLE;
            }
            if (!bind_slot(bytes, &slots[node->refs[0]], arena, &tconv_in) ||
                !bind_slot(bytes, &slots[node->refs[1]], arena, &tconv_w) ||
                !bind_slot(bytes, &slots[node->refs[node->in_count]], arena, &tconv_out)) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (node->in_count > 2U) {
                if (!bind_slot(bytes, &slots[node->refs[2]], arena, &tconv_b)) {
                    return KAT_BLOB_ERR_SLOT;
                }
                tconv_bias = (const float *)tconv_b.data;
            }
            tconv_params.kernel_h = node->p[0] >> 16;
            tconv_params.kernel_w = node->p[0] & 0xFFFFU;
            tconv_params.stride_h = node->p[1] >> 16;
            tconv_params.stride_w = node->p[1] & 0xFFFFU;
            tconv_params.pad_top = node->p[2] >> 16;
            tconv_params.pad_bottom = node->p[2] & 0xFFFFU;
            tconv_params.pad_left = node->p[3] >> 16;
            tconv_params.pad_right = node->p[3] & 0xFFFFU;
            tconv_params.in_channels = tconv_in.shape.dims[3];
            tconv_params.out_channels = tconv_w.shape.dims[0];
            status = infr_conv_transpose_f32(&tconv_in, &tconv_w, tconv_bias, &tconv_params, &tconv_out, workspace);
#endif /* KAT_BLOB_WITH_TRANSPOSE_CONV */
#if defined(KAT_BLOB_WITH_LSTM_FUSED)
        } else if (node->op == KAT_BLOB_OP_LSTM_FUSED) {
            /* The whole sequence in one call: fifteen operands in the operator's own order --
             * activation, four input-to-gate matrices (`i, f, c, o`), four recurrent ones, four
             * biases, then the two carried states -- and one output covering every timestep.
             *
             * 整段序列一次调用：十五个操作数按算子自己的顺序——激活、四个输入门矩阵（`i, f, c, o`）、
             * 四个循环矩阵、四个偏置，最后是两个携带状态——输出覆盖全部时间步。
             *
             * The states are operands 13 and 14 rather than 1 and 2, which is what a first reading
             * of the operator's signature suggests. They are last because that is the record the
             * importer writes (TFLite's own operand order), and reading them from 1 and 2 would
             * silently use two weight matrices as state -- the kind of mistake that produces
             * finite, plausible numbers.
             *
             * 状态是第 13、14 个操作数而不是第 1、2 个——那是照着算子签名第一眼的错觉。它们在最后，
             * 因为导入器写的就是这个顺序（TFLite 自己的操作数顺序），而把 1、2 当状态会让两个权重
             * 矩阵悄悄充当状态——那种会产出一堆有限且看起来合理的数字的错误。 */
            infr_lstm_fused_params fused_params;
            infr_lstm_fused_weights fused_weights;
            infr_tensor fused_operands[15];
            infr_tensor fused_out;
            uint32_t fused_at;
            if (node->in_count != 15U || node->out_count != 1U) {
                return KAT_BLOB_ERR_TABLE;
            }
            for (fused_at = 0U; fused_at < 15U; ++fused_at) {
                if (!bind_slot(bytes, &slots[node->refs[fused_at]], arena, &fused_operands[fused_at])) {
                    return KAT_BLOB_ERR_SLOT;
                }
            }
            if (!bind_slot(bytes, &slots[node->refs[15]], arena, &fused_out)) {
                return KAT_BLOB_ERR_SLOT;
            }
            fused_weights.input_to_input = &fused_operands[1];
            fused_weights.input_to_forget = &fused_operands[2];
            fused_weights.input_to_cell = &fused_operands[3];
            fused_weights.input_to_output = &fused_operands[4];
            fused_weights.recurrent_to_input = &fused_operands[5];
            fused_weights.recurrent_to_forget = &fused_operands[6];
            fused_weights.recurrent_to_cell = &fused_operands[7];
            fused_weights.recurrent_to_output = &fused_operands[8];
            fused_weights.input_gate_bias = &fused_operands[9];
            fused_weights.forget_gate_bias = &fused_operands[10];
            fused_weights.cell_gate_bias = &fused_operands[11];
            fused_weights.output_gate_bias = &fused_operands[12];
            fused_weights.cell_to_input = 0;
            fused_weights.cell_to_forget = 0;
            fused_weights.cell_to_output = 0;
            fused_weights.projection = 0;
            fused_weights.input_layer_norm_coefficient = 0;
            fused_weights.forget_layer_norm_coefficient = 0;
            fused_weights.cell_layer_norm_coefficient = 0;
            fused_weights.output_layer_norm_coefficient = 0;
            fused_params.timesteps = node->p[0];
            fused_params.input_size = node->p[1];
            fused_params.hidden_size = node->p[2];
            status = infr_lstm_fused_f32(&fused_operands[0], &fused_operands[13], &fused_operands[14], &fused_weights,
                                         &fused_params, &fused_out, workspace);
#endif /* KAT_BLOB_WITH_LSTM_FUSED */
        } else {
            return KAT_BLOB_ERR_OP;
        }
        if (status != INFR_OK) {
            return (int)status;
        }
        if (node->act != 0U) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_FP32_ACTIVATION)
            const infr_act_f32_fn act = infr_activation_f32((infr_activation)node->act);
            if (act == 0) {
                return KAT_BLOB_ERR_OP;
            }
            act(arena + out_slot->arena, arena + out_slot->arena, slot_floats(out_slot));
#else
            return KAT_BLOB_ERR_OP;
#endif
        }
    }

    if (node_count == 0U) {
        return KAT_BLOB_ERR_TABLE;
    }
    /* Every output of the last node, in order; `out`/`out_len` stay the first so a single-output
     * caller reads what it always read.
     *
     * 最后一个节点的每个输出，按顺序；`out`/`out_len` 仍是第一个，于是单输出的调用方读到的永远是
     * 它以前读到的。 */
    {
        const kat_blob_node *last = &nodes[node_count - 1U];
        /* An `output` node **declares** the answer (its inputs, in order); without one the last
         * node's outputs are the answer, which is what every image written before the code decodes
         * to.
         *
         * `output` 节点**声明**答案（它的输入，按顺序）；没有它时最后一个节点的输出就是答案，那正是
         * 这个码出现之前写下的每个镜像所解码成的样子。 */
        const int declared = last->op == KAT_BLOB_OP_OUTPUT;
        view->out_count = declared ? (uint32_t)last->in_count : (uint32_t)last->out_count;
        for (k = 0U; k < view->out_count; ++k) {
            const uint32_t ref = declared ? last->refs[k] : last->refs[last->in_count + k];
            view->outs[k] = arena + slots[ref].arena;
            view->out_lens[k] = slot_floats(&slots[ref]);
        }
        view->out = view->outs[0];
        view->out_len = view->out_lens[0];
    }
    return KAT_BLOB_OK;
}

#if defined(KAT_BLOB_FIELD_DIGEST)
int kat_blob_field_digest(const unsigned char *bytes, uint32_t byte_len, uint64_t *out) {
    float arena[1] = {0.0F};
    infr_workspace workspace;
    kat_blob_view view;
    int status;
    if (bytes == 0 || out == 0) {
        return KAT_BLOB_ERR_HEADER;
    }
    memset(&workspace, 0, sizeof workspace);
    memset(&view, 0, sizeof view);
    kat_field_digest_out = out;
    kat_field_digest_active = 1;
    status = kat_blob_run_multi(bytes, byte_len, 0, 0U, 0, arena, 1U, &workspace, &view);
    kat_field_digest_active = 0;
    return status;
}
#endif

/* ---------------------------------------------------------------------------------------------
 * v3, int8. One operator, byte-addressed arena, and the field offsets the format froze.
 *
 * The offsets are written out as `+16`, `+44` and so on rather than reached through a packed
 * struct: a struct would make the compiler pick the padding, and the format's whole promise is
 * that the bytes are where the specification says. The C++ twin uses the same numbers, and the
 * host test that compares them is what keeps the two from drifting.
 *
 * 字段偏移写成 `+16`、`+44` 这样的字面量而不是走 packed struct：struct 会让编译器决定填充，
 * 而格式的全部承诺就是"字节在规范说的位置"。C++ 那份用的是同一组数字，比对两者的宿主测试
 * 就是它们不漂移的保证。
 * ------------------------------------------------------------------------------------------- */

#define NO_SLOT_I8 0xFFFFFFFFU
/* The default is what the **smallest** target that runs an int8 chain can afford, and the ceiling is
 * a build-time knob, not a fact of the reader: `k2i8` runs on a 32 KiB part, so a default sized for
 * the detector would be a default that does not link there. A build that needs more passes it, the
 * same way `KAT_BLOB_MAX_NODES` / `KAT_BLOB_MAX_SLOTS` work for the v3-f32 path (G-295).
 *
 * The numbers behind 16 and 8: `hello_world_int8` is three `fc` layers and ten slots -- an input,
 * three weights, three biases, two intermediates and an output -- which is more than eight, and the
 * first version of this file said 8 and failed with `KAT_BLOB_ERR_TABLE`. The tables cost about
 * 1.3 KB here (52 B per slot record plus 44 B per node, both on the stack).
 *
 * What the knob is for: the detector is 50 nodes / 65 slots. `helloi8` therefore passes 16 / 40 and
 * runs `i8_wide` -- ten identity `fc` stages, 11 nodes / 31 slots -- so the tables are indexed past
 * the default by something that runs, rather than the raise being a number in a comment.
 *
 * 默认值取**跑 int8 链的最小目标**能承受的那个，上限是构建期旋钮而不是读取器的事实：`k2i8`
 * 跑在 32 KiB 的片上，按检测器定的默认值在那边根本链接不过。需要更多的构建自己传，与 v3-f32 路
 * 径的 `KAT_BLOB_MAX_NODES` / `KAT_BLOB_MAX_SLOTS` 同一套做法（G-295）。
 *
 * 16 与 8 的来历：`hello_world_int8` 是三层 `fc`、十个槽——输入、三份权重、三份偏置、两个中间
 * 结果、一个输出——超过 8，而本文件初版写的就是 8，以 `KAT_BLOB_ERR_TABLE` 失败。这两张表在这里
 * 约 1.3 KB（每槽 52 B、每节点 44 B，都在栈上）。
 *
 * 这个旋钮是给谁的：检测器是 50 节点 / 65 槽。所以 `helloi8` 传 16 / 40，并跑 `i8_wide`——十级
 * 恒等 `fc`、11 节点 / 31 槽——于是那两张表是被**跑过的东西**索引到默认值之外的，而不是靠注释里
 * 的一个数字。 */
/* Sized for the **detector**: 70 slots and 55 nodes. The old defaults (16/8) were sized for the
 * fixture chains that existed when this reader was written, and a graph one slot over the cap was
 * refused by the table rather than by anything about the graph. A chain may still narrow them with
 * `-D`, which is how a board with a small stack declares that it cannot host a graph this wide.
 *
 * 按**检测器**定的尺寸：70 槽、55 节点。原先的默认值（16/8）是给这个读取器写下时存在的夹具链定的，
 * 而多出一个槽的图会被表拒绝、不是因为图本身有任何问题。链仍可用 `-D` 收窄它们——板子装不下这么宽的
 * 图时，这就是它说话的方式。
 */
#if !defined(KAT_I8_MAX_SLOTS)
#define KAT_I8_MAX_SLOTS 80U
#endif
#if !defined(KAT_I8_MAX_NODES)
#define KAT_I8_MAX_NODES 64U
#endif
#define KAT_I8_DTYPE_F32 1U
#define KAT_I8_DTYPE_I8 2U
#define KAT_I8_DTYPE_I32 3U

typedef struct kat_i8_slot {
    uint32_t dtype;
    uint32_t rank;
    uint32_t dims[4];
    uint32_t byte_len;
    uint32_t payload;
    uint8_t quant_kind;
    float scale;
    int32_t zero_point;
    uint32_t scales_at;
    uint32_t scale_count;
} kat_i8_slot;

/* The node's activation, applied in the int8 domain. `RELU` is `max(q, zero_point)` and not a
 * clamp at 0: zero is not the int8 zero, the zero point is -- `max(q, 0)` would turn every negative
 * dequantised value into `q = 0`, a large positive number. Every other activation is refused by
 * name, because silently skipping one is a reader reporting success for arithmetic it did not do.
 *
 * 节点的激活，在 int8 域里应用。`RELU` 是 `max(q, 零点)` 而不是对 0 截断：int8 的零不是 0，是零点
 * ——`max(q, 0)` 会把每个负的反量化值变成 `q = 0`，那是个很大的正数。其它激活按名拒绝：静默跳过
 * 一个激活，就是对自己没做的算术报成功的读取器。
 */
/* The fused activation a node carries, applied in place under the tensor's own record.
 *
 * This used to implement `relu` and refuse everything else, which was honest but made the detector's
 * nine `silu` convolutions unrunnable on a target. The **library** now answers the same question
 * through `infr_activation_i8` -- one table, one place to be wrong -- so this hands the curve over
 * instead of spelling it out a second time.
 *
 * 节点自带的融合激活，在张量自己的记录下就地施加。
 *
 * 这里原先实现 `relu`、其余一律拒绝——诚实，但让检测器的九个 `silu` 卷积在目标端跑不起来。现在**库**
 * 通过 `infr_activation_i8` 回答同一个问题——一张表、一处会错的地方——所以这里把曲线交出去，而不是再写
 * 一遍。
 */
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_ACTIVATION)
static int apply_i8_activation(uint32_t act, int8_t *data, uint32_t count, float scale, int32_t zero_point) {
    infr_act_i8_fn body;
    infr_quant quant = {0};
    if (act == 0U) {
        return 0;
    }
    body = infr_activation_i8((infr_activation)act);
    if (body == NULL) {
        return -1;
    }
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = scale;
    quant.zero_point = zero_point;
    return body(data, data, count, &quant) == INFR_OK ? 0 : -1;
}
#endif

/* Bind an int8 tensor view over a slot: the caller's buffer, the blob's image, or the arena.
 *
 * Where a slot's bytes live is a **rule**, not a per-arm choice -- the host reader learned that the
 * expensive way (G-362): an operand that is computed rather than stored lives in the arena, and
 * reading it out of the constant region adds somebody else's bytes.
 *
 * 绑定一个槽上的 int8 张量视图：调用方的缓冲区、blob 映像，或 arena。一个槽的字节住在哪里是一条
 * **规则**，不是每个臂各选一次——宿主读取器是花代价学到这一点的（G-362）：算出来的操作数住在
 * arena 里，从常量区读它会加上别人的字节。
 */
/* Element count of a slot, from its declared dims -- works for constants too, whose
 * `slot_count_of` is never filled because they are not placed in the arena. That gap is what made
 * the residual `sub` report a shape error: its first operand is a **constant**, so its count looked
 * like zero against a 1,024-element output.
 *
 * 一个槽的元素个数，按它声明的维度算——常量也适用，因为常量不进 arena、`slot_count_of` 从不为它们填。
 * 这个缺口正是残差 `sub` 报形状错的原因：它的第一个操作数是**常量**，于是个数看起来是零，而输出是 1,024。
 */
static uint32_t i8_slot_count(const kat_i8_slot *slot) {
    uint32_t total = 1U;
    uint32_t axis;
    for (axis = 0U; axis < slot->rank; ++axis) {
        total *= slot->dims[axis];
    }
    return total;
}

/* Where an operand's bytes are: the caller's buffer, the blob's image, or the arena. */
static const void *i8_slot_operand(const unsigned char *bytes, const kat_i8_slot *slot, const int8_t *input,
                                   uint32_t input_slot, uint32_t index, unsigned char *arena, const uint32_t *slot_at) {
    if (index == input_slot) {
        return (const void *)input;
    }
    if (slot->byte_len != 0U) {
        return (const void *)(bytes + slot->payload);
    }
    return (const void *)(arena + slot_at[index]);
}

static int i8_bind_tensor(const unsigned char *bytes, const kat_i8_slot *slot, const int8_t *input, uint32_t input_slot,
                          uint32_t index, unsigned char *arena, const uint32_t *slot_at, infr_tensor *tensor,
                          infr_shape *shape) {
    void *data;
    if (infr_shape_init(shape, (uint8_t)slot->rank, slot->dims) != INFR_OK) {
        return -1;
    }
    if (index == input_slot) {
        data = (void *)(uintptr_t)(const void *)input;
    } else if (slot->byte_len != 0U) {
        data = (void *)(uintptr_t)(const void *)(bytes + slot->payload);
    } else {
        data = (void *)(arena + slot_at[index]);
    }
    if (infr_tensor_init(tensor, data, INFR_DTYPE_I8, shape) != INFR_OK) {
        return -1;
    }
    tensor->quant.kind = INFR_QUANT_PER_TENSOR;
    tensor->quant.scale = slot->scale;
    tensor->quant.zero_point = slot->zero_point;
    return 0;
}

/* Diagnostic while the quantised chain is brought up: which node refused. Set at the top of the
 * loop, so a failure code can name it instead of only saying "an operator returned not-OK".
 *
 * 量化链调试期用：是哪个节点拒绝的。在循环开头赋值，失败码就能点名，而不只是说「某个算子返回了
 * 非 OK」。 */
int kat_i8_last_node = -1;

int kat_blob_run_i8(const unsigned char *bytes, uint32_t byte_len, const int8_t *input, uint32_t input_len,
                    unsigned char *arena, uint32_t arena_len, infr_workspace *workspace, int8_t *out,
                    uint32_t out_len) {
    static const unsigned char magic[8] = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};
    kat_i8_slot slots[KAT_I8_MAX_SLOTS];
    uint32_t node_out_slot[KAT_I8_MAX_NODES];
    uint32_t node_op[KAT_I8_MAX_NODES];
    uint32_t node_in_slot[KAT_I8_MAX_NODES];
    uint32_t node_w_slot[KAT_I8_MAX_NODES];
    uint32_t node_b_slot[KAT_I8_MAX_NODES];
    uint32_t node_p[KAT_I8_MAX_NODES][4];
    uint32_t node_act[KAT_I8_MAX_NODES];
    uint32_t node_count;
    uint32_t slot_count;
    uint32_t offset;
    uint32_t index;
    uint32_t input_slot = NO_SLOT_I8;
    uint32_t op_order[KAT_I8_MAX_NODES];
    uint32_t op_count = 0U;
    uint32_t slot_count_of[KAT_I8_MAX_SLOTS];
    uint32_t slot_at[KAT_I8_MAX_SLOTS];
    uint8_t slot_placed[KAT_I8_MAX_SLOTS];
    uint32_t arena_need;
    uint32_t final_slot;
    int32_t bias_local[32];
    float scales_local[32];
    infr_shape in_shape;
    infr_shape w_shape;
    infr_shape out_shape;
    infr_tensor in_tensor;
    infr_tensor w_tensor;
    infr_tensor out_tensor;
    infr_conv2d_params params = {0};
    infr_status status;
    uint32_t axis;

    if (bytes == NULL || input == NULL || arena == NULL || workspace == NULL || out == NULL) {
        return KAT_BLOB_ERR_INPUT;
    }
    if (byte_len < 24U || memcmp(bytes, magic, sizeof magic) != 0) {
        return KAT_BLOB_ERR_HEADER;
    }
    if (rd_u32(bytes + 8) != 3U) {
        return KAT_BLOB_ERR_VERSION;
    }
    node_count = rd_u32(bytes + 12);
    slot_count = rd_u32(bytes + 16);
    if (node_count > KAT_I8_MAX_NODES || slot_count > KAT_I8_MAX_SLOTS) {
        return KAT_BLOB_ERR_TABLE;
    }
    offset = 24U;
    if (byte_len < offset + (node_count * 36U)) {
        return KAT_BLOB_ERR_TABLE;
    }
    for (index = 0U; index < node_count; ++index) {
        const unsigned char *p = bytes + offset + (index * 36U);
        uint32_t k;
        node_op[index] = (uint32_t)p[0];
        node_act[index] = (uint32_t)p[1];
        node_in_slot[index] = rd_u32(p + 4);
        node_out_slot[index] = rd_u32(p + 8);
        node_w_slot[index] = rd_u32(p + 12);
        node_b_slot[index] = rd_u32(p + 16);
        for (k = 0U; k < 4U; ++k) {
            node_p[index][k] = rd_u32(p + 20U + (4U * k));
        }
    }
    offset += node_count * 36U;
    for (index = 0U; index < slot_count; ++index) {
        const unsigned char *p = bytes + offset;
        uint32_t k;
        if (byte_len < offset + KAT_BLOB_SLOT_HEADER) {
            return KAT_BLOB_ERR_SLOT;
        }
        slots[index].dtype = rd_u32(p + 16);
        slots[index].rank = rd_u32(p + 20);
        for (k = 0U; k < 4U; ++k) {
            slots[index].dims[k] = rd_u32(p + 24U + (4U * k));
        }
        slots[index].byte_len = rd_u32(p + 40);
        slots[index].quant_kind = p[44];
        slots[index].scale = rd_f32(p + 48);
        slots[index].zero_point = rd_i32(p + 52);
        slots[index].scale_count = rd_u32(p + 56);
        offset += KAT_BLOB_SLOT_HEADER;
        slots[index].payload = offset;
        if (byte_len < offset + slots[index].byte_len) {
            return KAT_BLOB_ERR_SLOT;
        }
        offset += slots[index].byte_len;
        slots[index].scales_at = offset;
        if (byte_len < offset + (slots[index].scale_count * 4U)) {
            return KAT_BLOB_ERR_SLOT;
        }
        offset += slots[index].scale_count * 4U;
        if (slots[index].dtype != KAT_I8_DTYPE_F32 && slots[index].dtype != KAT_I8_DTYPE_I8 &&
            slots[index].dtype != KAT_I8_DTYPE_I32) {
            return KAT_BLOB_ERR_SLOT;
        }
    }
    if (offset != byte_len) {
        return KAT_BLOB_ERR_SLOT;
    }

    /* Resolve the graph: one input node, then convolution nodes in order. Anything else is refused
     * by name, because a reader that silently skips an operator is a reader that reports success
     * for a graph it did not run.
     *
     * 解析图：一个输入节点，随后按顺序是卷积节点。其它算子按名拒绝——静默跳过一个算子的读取器，
     * 就是会对一张自己没跑的图报成功的读取器。 */
    memset(slot_count_of, 0, sizeof slot_count_of);
    memset(slot_at, 0, sizeof slot_at);
    memset(slot_placed, 0, sizeof slot_placed);
    for (index = 0U; index < node_count; ++index) {
        if (node_op[index] == 0U) { /* input */
            input_slot = node_out_slot[index];
        } else if (node_op[index] == KAT_BLOB_OP_OUTPUT) {
            /* A declaration: it produces no slot and computes nothing. */
        } else if (node_op[index] == 1U || node_op[index] == 2U || node_op[index] == 4U || node_op[index] == 5U ||
                   node_op[index] == 6U || node_op[index] == 7U || node_op[index] == 8U || node_op[index] == 9U ||
                   node_op[index] == 10U || node_op[index] == 11U || node_op[index] == 14U || node_op[index] == 18U ||
                   node_op[index] == KAT_BLOB_OP_ACTIVATION) {
            /* Everything the vocabulary can run goes in **node order**, whether or not its arm is
             * written yet: an operator that is still refused says so when it is reached, with the
             * node index, instead of failing the whole graph at parse time and hiding how far the
             * port has got.
             *
             * This list is a second spelling of the arm dispatch, and it has already cost one
             * debugging round: `mul` (5) and `pad` (18) had arms but were not listed here, so a
             * graph containing them died at parse time with `KAT_BLOB_ERR_OP` and a node index of
             * `-1` -- which reads as "the graph is malformed", not "this list is stale".
             *
             * 词表里能跑的都按**节点顺序**记下来，不管它的臂写了没有：还没写的算子在被执行到时自己
             * 说不行、并给出节点下标，而不是在解析期就把整张图否掉、把移植进度藏起来。
             *
             * 这份清单是臂分派的第二处拼写，已经花掉过一轮调试：`mul`(5) 与 `pad`(18) 有臂却不在这
             * 里，于是含它们的图在解析期以 `KAT_BLOB_ERR_OP` 加节点下标 `-1` 收场——读起来像"图坏了"，
             * 而不是"这份清单过期了"。 */
            if (op_count >= KAT_I8_MAX_NODES) {
                return KAT_BLOB_ERR_TABLE;
            }
            op_order[op_count] = index;
            op_count += 1U;
        } else {
            return KAT_BLOB_ERR_OP;
        }
    }
    if (input_slot == NO_SLOT_I8 || op_count == 0U) {
        return KAT_BLOB_ERR_OP;
    }

    /* One arena buffer per runtime slot, in node order, no liveness reuse: handing a buffer to a
     * later node while an earlier one still reads it is the classic graph-executor defect, and this
     * reader is sized for graphs where the solver is not worth the risk.
     *
     * 每个运行期槽一块 arena 缓冲区、按节点顺序、不做存活复用：后一个节点还在读就复用掉缓冲区，
     * 是图执行器的经典缺陷；本读取器面向的图不值得为求解器担这个风险。 */
    arena_need = 0U;
    for (index = 0U; index < op_count; ++index) {
        const uint32_t slot_index = node_out_slot[op_order[index]];
        if (slot_index == NO_SLOT_I8) {
            return KAT_BLOB_ERR_OP;
        }
        if (!slot_placed[slot_index]) {
            uint32_t total = 1U;
            uint32_t axis;
            for (axis = 0U; axis < slots[slot_index].rank; ++axis) {
                total *= slots[slot_index].dims[axis];
            }
            slot_count_of[slot_index] = total;
            slot_at[slot_index] = arena_need;
            slot_placed[slot_index] = 1U;
            arena_need += total;
        }
    }
    {
        uint32_t axis;
        uint32_t total = 1U;
        for (axis = 0U; axis < slots[input_slot].rank; ++axis) {
            total *= slots[input_slot].dims[axis];
        }
        slot_count_of[input_slot] = total;
    }
    final_slot = node_out_slot[op_order[op_count - 1U]];
    if (slot_count_of[input_slot] != input_len || slot_count_of[final_slot] != out_len || arena_len < arena_need) {
        return KAT_BLOB_ERR_ARENA;
    }

    for (index = 0U; index < op_count; ++index) {
        const uint32_t node = op_order[index];
        kat_i8_last_node = (int)node;

        if (node_op[node] == KAT_BLOB_OP_ACTIVATION) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_ACTIVATION)
            /* Two records: the producer's step in, the curve's own step out. An int8 body that takes
             * one `infr_quant` cannot serve, so this dequantises, takes the **fp32** curve (whose
             * int8 twin a half-step test pins), and requantises -- G-366.
             *
             * 两份记录：生产者的步长进、曲线自己的步长出。只吃一个 `infr_quant` 的 int8 本体服务不了，
             * 所以这里反量化、取 **fp32** 曲线（它的 int8 孪生由半步测试钉住）、再重新量化——G-366。 */
            const uint32_t act_in = node_in_slot[node];
            const uint32_t act_out = node_out_slot[node];
            const kat_i8_slot *src = &slots[act_in];
            const kat_i8_slot *dst = &slots[act_out];
            infr_act_f32_fn curve = infr_activation_f32((infr_activation)node_act[node]);
            const int8_t *src_data;
            int8_t *dst_data;
            uint32_t k;
            if (curve == NULL || slot_count_of[act_in] != slot_count_of[act_out] || !(src->scale > 0.0F) ||
                !(dst->scale > 0.0F)) {
                return KAT_BLOB_ERR_OP;
            }
            src_data = act_in == input_slot ? input : (const int8_t *)(arena + slot_at[act_in]);
            dst_data = (int8_t *)(arena + slot_at[act_out]);
            for (k = 0U; k < slot_count_of[act_out]; ++k) {
                const float x = ((float)src_data[k] - (float)src->zero_point) * src->scale;
                float y = 0.0F;
                curve(&x, &y, 1U);
                {
                    const float step = y / dst->scale;
                    float where = step >= 0.0F ? (float)((int)(step + 0.5F)) : (float)((int)(step - 0.5F));
                    where += (float)dst->zero_point;
                    if (where < -128.0F) {
                        where = -128.0F;
                    }
                    if (where > 127.0F) {
                        where = 127.0F;
                    }
                    dst_data[k] = (int8_t)where;
                }
            }
            continue;
#else
            return KAT_BLOB_ERR_OP;
#endif
        }

        if (node_op[node] == 9U) { /* concat */
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_LAYOUT)
            infr_tensor a_tensor;
            infr_tensor b_tensor;
            infr_tensor out_tensor;
            infr_shape a_shape;
            infr_shape b_shape;
            infr_shape out_shape;
            const infr_tensor *inputs[2];
            infr_concat_params params;
            const uint32_t a_index = node_in_slot[node];
            const uint32_t b_index = node_w_slot[node];
            const uint32_t out_index = node_out_slot[node];
            if (b_index == NO_SLOT_I8 ||
                i8_bind_tensor(bytes, &slots[a_index], input, input_slot, a_index, arena, slot_at, &a_tensor,
                               &a_shape) != 0 ||
                i8_bind_tensor(bytes, &slots[b_index], input, input_slot, b_index, arena, slot_at, &b_tensor,
                               &b_shape) != 0 ||
                i8_bind_tensor(bytes, &slots[out_index], input, input_slot, out_index, arena, slot_at, &out_tensor,
                               &out_shape) != 0) {
                return KAT_BLOB_ERR_SHAPE;
            }
            params.axis = node_p[node][0];
            params.input_count = 2U;
            inputs[0] = &a_tensor;
            inputs[1] = &b_tensor;
            if (infr_concat_f32(inputs, &params, &out_tensor, workspace) != INFR_OK) {
                return KAT_BLOB_ERR_OP;
            }
            continue;
#else
            return KAT_BLOB_ERR_OP;
#endif
        }

        if (node_op[node] == 6U || node_op[node] == 14U) { /* add / sub */
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_BINARY)
            /* The two operators that fold a zero point: `add` computes `a + b - zp`, `sub`
             * `a - b + zp`, and both are only correct when the three slots share one mapping. That is
             * checked rather than assumed -- an operator that does no requantisation cannot serve a
             * graph that needs one (G-339).
             *
             * 折零点的两个算子：`add` 算 `a + b - zp`、`sub` 算 `a - b + zp`，两者都只在三个槽共用
             * 一份映射时才正确。这一点是**查**的而不是假定的——不做再量化的算子服务不了需要它的图
             * （G-339）。 */
            const uint32_t a_index = node_in_slot[node];
            const uint32_t b_index = node_w_slot[node];
            const uint32_t out_index = node_out_slot[node];
            const char *name = node_op[node] == 6U ? "add" : "sub";
            const infr_kernel_desc *body;
            const void *operands[2];
            void *results[1];
            infr_quant cell = {0};
            if (b_index == NO_SLOT_I8 || i8_slot_count(&slots[a_index]) != i8_slot_count(&slots[out_index]) ||
                i8_slot_count(&slots[b_index]) != i8_slot_count(&slots[out_index])) {
                return KAT_BLOB_ERR_SHAPE;
            }
            if (slots[a_index].scale != slots[out_index].scale || slots[b_index].scale != slots[out_index].scale ||
                slots[a_index].zero_point != slots[out_index].zero_point ||
                slots[b_index].zero_point != slots[out_index].zero_point) {
                /* Three **different** records: the model was quantised by a converter that gave each
                 * operand its own step, so the one-record row cannot serve it. Same choice the host
                 * reader makes, and the same entry points: scale each term with its own record and
                 * clamp once.
                 *
                 * 三份**不同**的记录：模型是被一个给每个操作数各自步长的转换器量化的，单记录的行服务
                 * 不了。与宿主读取器同一个选择、同一批入口：用各自的记录缩放每一项、只截断一次。 */
                infr_quant quant_a;
                infr_quant quant_b;
                infr_quant quant_y;
                infr_status requant;
                memset(&quant_a, 0, sizeof quant_a);
                memset(&quant_b, 0, sizeof quant_b);
                memset(&quant_y, 0, sizeof quant_y);
                quant_a.kind = INFR_QUANT_PER_TENSOR;
                quant_a.scale = slots[a_index].scale;
                quant_a.zero_point = slots[a_index].zero_point;
                quant_b.kind = INFR_QUANT_PER_TENSOR;
                quant_b.scale = slots[b_index].scale;
                quant_b.zero_point = slots[b_index].zero_point;
                quant_y.kind = INFR_QUANT_PER_TENSOR;
                quant_y.scale = slots[out_index].scale;
                quant_y.zero_point = slots[out_index].zero_point;
                if (node_op[node] == 6U) {
                    requant = infr_add_i8_requant((const int8_t *)i8_slot_operand(bytes, &slots[a_index], input,
                                                                                  input_slot, a_index, arena, slot_at),
                                                  (const int8_t *)i8_slot_operand(bytes, &slots[b_index], input,
                                                                                  input_slot, b_index, arena, slot_at),
                                                  (int8_t *)(arena + slot_at[out_index]),
                                                  i8_slot_count(&slots[out_index]), &quant_a, &quant_b, &quant_y);
                } else {
                    requant = infr_sub_i8_requant((const int8_t *)i8_slot_operand(bytes, &slots[a_index], input,
                                                                                  input_slot, a_index, arena, slot_at),
                                                  (const int8_t *)i8_slot_operand(bytes, &slots[b_index], input,
                                                                                  input_slot, b_index, arena, slot_at),
                                                  (int8_t *)(arena + slot_at[out_index]),
                                                  i8_slot_count(&slots[out_index]), &quant_a, &quant_b, &quant_y);
                }
                if (requant != INFR_OK) {
                    return KAT_BLOB_ERR_OP;
                }
                continue;
            }
            if (infr_kernel_register_scalar() != INFR_OK) {
                return KAT_BLOB_ERR_OP;
            }
            body = infr_kernel_find_best(name, INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR);
            if (body == NULL) {
                return KAT_BLOB_ERR_OP;
            }
            operands[0] = i8_slot_operand(bytes, &slots[a_index], input, input_slot, a_index, arena, slot_at);
            operands[1] = i8_slot_operand(bytes, &slots[b_index], input, input_slot, b_index, arena, slot_at);
            results[0] = (void *)(arena + slot_at[out_index]);
            cell.kind = INFR_QUANT_PER_TENSOR;
            cell.scale = slots[out_index].scale;
            cell.zero_point = slots[out_index].zero_point;
            if (body->fn(operands, results, i8_slot_count(&slots[out_index]), &cell) != INFR_OK) {
                return KAT_BLOB_ERR_OP;
            }
            continue;
#else
            return KAT_BLOB_ERR_OP;
#endif
        }

        if (node_op[node] == 5U) { /* mul, three records wide */
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_BINARY)
            /* The quantised multiply, which the TFLite detector's `silu` needs: `MUL(x, sigmoid(x))`
             * leaves two operands with their own steps and stores the product in a third. A node
             * whose three records happen to agree is served by the same entry point -- it is the
             * general case, and a second path for the special one would be a second rounding rule.
             *
             * 量化乘法，TFLite 检测器的 `silu` 需要它：`MUL(x, sigmoid(x))` 留下两个各有步长的操作数、
             * 把乘积存进第三步。三份记录恰好相同的节点也走同一个入口——那是一般情形，为特例再开一条路
             * 等于第二个舍入规则。 */
            const uint32_t a_index = node_in_slot[node];
            const uint32_t b_index = node_w_slot[node];
            const uint32_t out_index = node_out_slot[node];
            infr_quant quant_a;
            infr_quant quant_b;
            infr_quant quant_y;
            if (b_index == NO_SLOT_I8 || i8_slot_count(&slots[a_index]) != i8_slot_count(&slots[out_index]) ||
                i8_slot_count(&slots[b_index]) != i8_slot_count(&slots[out_index])) {
                return KAT_BLOB_ERR_SHAPE;
            }
            memset(&quant_a, 0, sizeof quant_a);
            memset(&quant_b, 0, sizeof quant_b);
            memset(&quant_y, 0, sizeof quant_y);
            quant_a.kind = INFR_QUANT_PER_TENSOR;
            quant_a.scale = slots[a_index].scale;
            quant_a.zero_point = slots[a_index].zero_point;
            quant_b.kind = INFR_QUANT_PER_TENSOR;
            quant_b.scale = slots[b_index].scale;
            quant_b.zero_point = slots[b_index].zero_point;
            quant_y.kind = INFR_QUANT_PER_TENSOR;
            quant_y.scale = slots[out_index].scale;
            quant_y.zero_point = slots[out_index].zero_point;
            if (infr_mul_i8_requant(
                    (const int8_t *)i8_slot_operand(bytes, &slots[a_index], input, input_slot, a_index, arena, slot_at),
                    (const int8_t *)i8_slot_operand(bytes, &slots[b_index], input, input_slot, b_index, arena, slot_at),
                    (int8_t *)(arena + slot_at[out_index]), i8_slot_count(&slots[out_index]), &quant_a, &quant_b,
                    &quant_y) != INFR_OK) {
                return KAT_BLOB_ERR_OP;
            }
            continue;
#else
            return KAT_BLOB_ERR_OP;
#endif
        }

        if (node_op[node] == 18U) { /* pad */
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_PAD)
            /* `p[a] = before << 16 | after`. The int8 entry point writes the border in the tensor's
             * own quantisation, which is the whole reason it exists: a zero-byte fill would put a
             * real value one step off zero on the frame of any tensor whose zero point is not 0.
             *
             * `p[a] = before << 16 | after`。int8 入口把边框按张量自己的量化写下，这正是它存在的理由：
             * 零字节填充会在任何零点不为 0 的张量边框上放一个差一步的实值。 */
            infr_tensor x_tensor;
            infr_tensor y_tensor;
            infr_shape x_shape;
            infr_shape y_shape;
            infr_pad_params params;
            const uint32_t x_index = node_in_slot[node];
            const uint32_t y_index = node_out_slot[node];
            if (i8_bind_tensor(bytes, &slots[x_index], input, input_slot, x_index, arena, slot_at, &x_tensor,
                               &x_shape) != 0 ||
                i8_bind_tensor(bytes, &slots[y_index], input, input_slot, y_index, arena, slot_at, &y_tensor,
                               &y_shape) != 0) {
                return KAT_BLOB_ERR_SHAPE;
            }
            if (x_shape.rank > 4U) {
                return KAT_BLOB_ERR_SHAPE;
            }
            memset(&params, 0, sizeof params);
            params.rank = x_shape.rank;
            for (axis = 0U; axis < params.rank; ++axis) {
                params.before[axis] = node_p[node][axis] >> 16;
                params.after[axis] = node_p[node][axis] & 0xFFFFU;
            }
            if (infr_pad_i8(&x_tensor, &params, &y_tensor) != INFR_OK) {
                return KAT_BLOB_ERR_OP;
            }
            continue;
#else
            return KAT_BLOB_ERR_OP;
#endif
        }

        if (node_op[node] == 7U || node_op[node] == 8U || node_op[node] == 10U || node_op[node] == 2U ||
            node_op[node] == 11U) { /* slice / transpose / resize / max_pool2d / softmax */
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_LAYOUT)
            infr_tensor x_tensor;
            infr_tensor y_tensor;
            infr_shape x_shape;
            infr_shape y_shape;
            const uint32_t x_index = node_in_slot[node];
            const uint32_t y_index = node_out_slot[node];
            if (i8_bind_tensor(bytes, &slots[x_index], input, input_slot, x_index, arena, slot_at, &x_tensor,
                               &x_shape) != 0 ||
                i8_bind_tensor(bytes, &slots[y_index], input, input_slot, y_index, arena, slot_at, &y_tensor,
                               &y_shape) != 0) {
                return KAT_BLOB_ERR_SHAPE;
            }
            if (node_op[node] == 7U) { /* slice */
                infr_slice_params params = {0};
                params.axis_count = 1U;
                params.axis[0] = node_p[node][0];
                params.start[0] = (int64_t)node_p[node][1];
                params.end[0] = node_p[node][2] == 0xFFFFFFFFU ? INT64_MAX : (int64_t)node_p[node][2];
                params.step[0] = node_p[node][3] == 0U ? 1 : (int64_t)node_p[node][3];
                if (infr_slice_f32(&x_tensor, &params, &y_tensor, workspace) != INFR_OK) {
                    return KAT_BLOB_ERR_OP;
                }
            } else if (node_op[node] == 8U) { /* transpose */
                infr_transpose_params params = {0};
                uint32_t a;
                params.rank = node_p[node][0];
                if (params.rank > 4U) {
                    return KAT_BLOB_ERR_SHAPE;
                }
                for (a = 0U; a < params.rank; ++a) {
                    params.perm[a] = (node_p[node][1] >> (3U * a)) & 0x7U;
                }
                if (infr_transpose_f32(&x_tensor, &params, &y_tensor, workspace) != INFR_OK) {
                    return KAT_BLOB_ERR_OP;
                }
            } else if (node_op[node] == 10U) { /* resize */
                /* `p[1]` carries the output extents **packed eight bits per axis**, the packing the
                 * format states next to the code; leaving them at zero is a resize to nothing, which
                 * the operator refuses -- correctly, and that is how this line was found.
                 *
                 * `p[1]` 按**每轴 8 位**打包输出尺寸，那是格式在码旁边写明的打包方式；把它们留成零
                 * 就是缩放到零，算子会拒绝——拒绝是对的，这一行正是这样被发现的。 */
                infr_resize_params params = {0};
                uint32_t axis_index;
                params.rank = x_shape.rank;
                if (node_p[node][0] != 0U) {
                    return KAT_BLOB_ERR_OP;
                }
                for (axis_index = 0U; axis_index < params.rank; ++axis_index) {
                    params.out_dims[axis_index] = (int64_t)((node_p[node][1] >> (8U * axis_index)) & 0xFFU);
                }
                params.mode = INFR_RESIZE_NEAREST;
                if (infr_resize_f32(&x_tensor, &params, &y_tensor) != INFR_OK) {
                    return KAT_BLOB_ERR_OP;
                }
            } else if (node_op[node] == 2U) { /* max_pool2d */
                infr_pool_params params = {0};
                params.kernel_h = node_p[node][0];
                params.kernel_w = node_p[node][0];
                params.stride_h = node_p[node][1];
                params.stride_w = node_p[node][1];
                params.pad_h = node_p[node][2];
                params.pad_w = node_p[node][2];
                params.channels = x_shape.dims[3];
                if (infr_max_pool2d_f32(&x_tensor, &params, &y_tensor, workspace) != INFR_OK) {
                    return KAT_BLOB_ERR_OP;
                }
            } else { /* softmax */
                infr_softmax_params params = {0};
                params.axis = node_p[node][0];
                if (infr_softmax_f32(&x_tensor, &params, &y_tensor, workspace) != INFR_OK) {
                    return KAT_BLOB_ERR_OP;
                }
            }
            continue;
#else
            return KAT_BLOB_ERR_OP;
#endif
        }

        if (node_op[node] != 1U && node_op[node] != 4U) {
            /* Not ported yet: say which node, rather than pretending. */
            return KAT_BLOB_ERR_OP;
        }
#if defined(KAT_BLOB_TRIM) && !defined(KAT_BLOB_I8_CONV)
        if (node_op[node] == 1U) {
            return KAT_BLOB_ERR_OP;
        }
#endif
#if defined(KAT_BLOB_TRIM) && !defined(KAT_BLOB_I8_FC)
        if (node_op[node] == 4U) {
            return KAT_BLOB_ERR_OP;
        }
#endif

        const uint32_t in_index = node_in_slot[node];
        const uint32_t out_index = node_out_slot[node];
        const kat_i8_slot *in_slot = &slots[in_index];
        const kat_i8_slot *w_slot = &slots[node_w_slot[node]];
        /* A convolution **without a bias** spells `NO_SLOT` here, and indexing the table with it
         * read past the end -- the crash that found this. The fp32 detector's convs all carry one,
         * so the old reader never met the case; the quantised graph's do not.
         *
         * 没有偏置的卷积在这里写的是 `NO_SLOT`，拿它索引表就读到了表外——正是这次崩溃发现它的地方。
         * fp32 检测器的卷积都带偏置，所以旧读取器从没遇到过；量化图里的不带。 */
        const uint32_t b_index_raw = node_b_slot[node];
        const kat_i8_slot *b_slot = b_index_raw == NO_SLOT_I8 ? NULL : &slots[b_index_raw];
        const kat_i8_slot *out_slot = &slots[out_index];
        void *in_data;
        void *out_data;

        if (w_slot->scale_count > 32U || (b_slot != NULL && b_slot->dims[0] > 32U)) {
            return KAT_BLOB_ERR_SLOT;
        }
        if (infr_shape_init(&in_shape, (uint8_t)in_slot->rank, in_slot->dims) != INFR_OK ||
            infr_shape_init(&w_shape, (uint8_t)w_slot->rank, w_slot->dims) != INFR_OK ||
            infr_shape_init(&out_shape, (uint8_t)out_slot->rank, out_slot->dims) != INFR_OK) {
            return KAT_BLOB_ERR_SHAPE;
        }
        in_data = in_index == input_slot ? (void *)(uintptr_t)(const void *)input : (void *)(arena + slot_at[in_index]);
        out_data = (void *)(arena + slot_at[out_index]);
        if (infr_tensor_init(&in_tensor, in_data, INFR_DTYPE_I8, &in_shape) != INFR_OK ||
            infr_tensor_init(&w_tensor, (void *)(uintptr_t)(const void *)(bytes + w_slot->payload), INFR_DTYPE_I8,
                             &w_shape) != INFR_OK ||
            infr_tensor_init(&out_tensor, out_data, INFR_DTYPE_I8, &out_shape) != INFR_OK) {
            return KAT_BLOB_ERR_SLOT;
        }
        in_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
        in_tensor.quant.scale = in_slot->scale;
        in_tensor.quant.zero_point = in_slot->zero_point;
        w_tensor.quant.kind = w_slot->quant_kind == 2U ? INFR_QUANT_PER_CHANNEL : INFR_QUANT_PER_TENSOR;
        w_tensor.quant.scale = w_slot->scale;
        w_tensor.quant.zero_point = w_slot->zero_point;
        for (axis = 0U; axis < w_slot->scale_count; ++axis) {
            scales_local[axis] = rd_f32(bytes + w_slot->scales_at + (4U * axis));
        }
        if (w_slot->scale_count != 0U) {
            w_tensor.quant.channel_scales = scales_local;
        }
        out_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
        out_tensor.quant.scale = out_slot->scale;
        out_tensor.quant.zero_point = out_slot->zero_point;

        if (b_slot != NULL) {
            for (axis = 0U; axis < b_slot->dims[0]; ++axis) {
                bias_local[axis] = rd_i32(bytes + b_slot->payload + (4U * axis));
            }
        }
        if (node_op[node] == 4U) {
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_FC)
            /* Fully connected: the same two cells a convolution is built from -- a raw integer dot
             * product into an int32 accumulator, then one requantisation that adds the bias -- and
             * the input zero point folded into the bias per output channel, which is the only way
             * "the quantised zero" disappears before a pure integer dot product.
             *
             * 全连接：与卷积同两个格子——纯整数点积进 int32 累加器，再一次加入偏置的再量化；输入
             * 零点按输出通道折进偏置，这是“量化零”在纯整数点积之前消失的唯一位置。 */
            const infr_kernel_desc *dot;
            const infr_kernel_desc *requant;
            const uint32_t in_count = slot_count_of[in_index];
            const uint32_t out_count = slot_count_of[out_index];
            uint32_t oc;
            if (w_slot->payload == 0U || (uint64_t)in_count * (uint64_t)out_count != (uint64_t)w_slot->byte_len) {
                return KAT_BLOB_ERR_SLOT;
            }
            if (infr_kernel_register_scalar() != INFR_OK) {
                return KAT_BLOB_ERR_OP;
            }
            dot = infr_kernel_find_best("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR);
            requant = infr_kernel_find_best("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR);
            if (dot == NULL || requant == NULL) {
                return KAT_BLOB_ERR_OP;
            }
            for (oc = 0U; oc < out_count; ++oc) {
                const int8_t *row = (const int8_t *)(const void *)(bytes + w_slot->payload + (oc * in_count));
                const void *dot_inputs[2] = {(const void *)in_data, (const void *)row};
                int32_t accumulator = 0;
                void *dot_outputs[1] = {(void *)&accumulator};
                infr_quant cell = {0};
                int32_t channel_bias = b_slot == NULL ? 0 : bias_local[oc];
                const void *requant_inputs[2];
                void *requant_outputs[1];
                float weight_scale = w_slot->scale;
                if (w_slot->scale_count != 0U) {
                    weight_scale = rd_f32(bytes + w_slot->scales_at + (4U * oc));
                }
                if (dot->fn(dot_inputs, dot_outputs, in_count, NULL) != INFR_OK) {
                    return KAT_BLOB_ERR_OP;
                }
                if (in_slot->zero_point != 0) {
                    int32_t weight_sum = 0;
                    uint32_t i;
                    for (i = 0U; i < in_count; ++i) {
                        weight_sum += (int32_t)row[i];
                    }
                    channel_bias -= in_slot->zero_point * weight_sum;
                }
                cell.kind = INFR_QUANT_PER_TENSOR;
                cell.scale = out_slot->scale;
                cell.zero_point = out_slot->zero_point;
                infr_quant_set_requant(&cell,
                                       ((double)in_slot->scale * (double)weight_scale) / (double)out_slot->scale);
                requant_inputs[0] = (const void *)&accumulator;
                requant_inputs[1] = (const void *)&channel_bias;
                requant_outputs[0] = (void *)((int8_t *)out_data + oc);
                if (requant->fn(requant_inputs, requant_outputs, 1U, &cell) != INFR_OK) {
                    return KAT_BLOB_ERR_OP;
                }
            }
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_ACTIVATION)
            if (apply_i8_activation(node_act[node], (int8_t *)out_data, out_count, out_slot->scale,
                                    out_slot->zero_point) != 0) {
                return KAT_BLOB_ERR_OP;
            }
#else
            if (node_act[node] != 0U) {
                return KAT_BLOB_ERR_OP;
            }
#endif
            continue;
#else
            return KAT_BLOB_ERR_OP;
#endif
        }
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_CONV)
        params.kernel_h = node_p[node][0];
        params.kernel_w = node_p[node][0];
        params.stride_h = node_p[node][1];
        params.stride_w = node_p[node][1];
        params.pad_h = node_p[node][2];
        params.pad_w = node_p[node][2];
        params.in_channels = in_slot->dims[3];
        params.out_channels = out_slot->dims[3];
        params.groups = node_p[node][3] != 0U ? node_p[node][3] : 1U;

        status =
            infr_conv2d_i8(&in_tensor, &w_tensor, b_slot == NULL ? NULL : bias_local, &params, &out_tensor, workspace);
        if (status != INFR_OK) {
            return KAT_BLOB_ERR_OP;
        }
#if !defined(KAT_BLOB_TRIM) || defined(KAT_BLOB_I8_ACTIVATION)
        if (apply_i8_activation(node_act[node], (int8_t *)out_data, slot_count_of[out_index], out_slot->scale,
                                out_slot->zero_point) != 0) {
            return KAT_BLOB_ERR_OP;
        }
#else
        if (node_act[node] != 0U) {
            return KAT_BLOB_ERR_OP;
        }
#endif
#else
        return KAT_BLOB_ERR_OP;
#endif
    }
    memcpy(out, arena + slot_at[final_slot], slot_count_of[final_slot]);
    return KAT_BLOB_OK;
}
