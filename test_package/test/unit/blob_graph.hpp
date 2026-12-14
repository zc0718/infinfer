// Graph blob executor: read a `INFRKAT` v2 blob (graph nodes + tensor slots) and run
// it through the public L2 operators, so the *model* owns the graph and the runner
// does not have to be rewritten per model.
//
// 图 blob 执行器：读入 `INFRKAT` v2 blob（图节点 + 张量槽），通过公开的 L2 算子执行，
// 让**模型**拥有图，执行器不必按模型重写一遍。
//
// Why this exists：KAT 从 k0 到 k2 一直是"权重在 blob 里、图写死在 C/C++ 里"。写死一张图
// 是可行的，但覆盖面（PLAN §2.2.1）要求同一份代码跑 MobileNetV3 / YOLO / 时序网，那就
// 只能把图变成数据。v1 blob 只有张量表，v2 加了一张节点表，本文件是它唯一的执行者。
//
// Format v2 (little endian), header 24 B:
//
//   "INFRKAT\0"        8 B
//   u32 version = 2
//   u32 node_count
//   u32 slot_count
//   u32 reserved = 0
//
// nodes[node_count], 36 B each:
//
//   u8  op              0=input 1=conv2d 2=max_pool2d 3=mean_hw 4=fc
//   u8  act             `infr_activation` applied in place to the output, 0 = none
//   u16 reserved = 0
//   u32 in_slot         kNoSlot for `input`
//   u32 out_slot
//   u32 w_slot          kNoSlot when the op has no weight
//   u32 b_slot          kNoSlot when the op has no bias
//   u32 p[4]            op-specific: conv2d {kernel, stride, pad, groups},
//                       max_pool2d {kernel, stride, pad, -}, fc {-, -, -, -}
//
// slots[slot_count]:
//
//   char name[16]       NUL padded
//   u32  dtype          1 = F32 (mirrors infr_dtype)
//   u32  rank
//   u32  dims[4]
//   u32  byte_len       payload bytes; 0 means "runtime buffer", read/written by run()
//   bytes payload       only when byte_len > 0 (weights, biases)
//
// 两条设计约束：① 每个算子都**重新推导**输出形状并与槽里声明的形状比对——生成器把形状
// 写错时这里红，而不是把垃圾浮点数喂给下游；② 所有非恒定槽都落在一块**调用方给的**
// arena 上，图跑完 arena 用量不变，这正是 INV-8 要的性质在最外层被观测到。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

namespace infrb {

constexpr std::uint32_t kNoSlot = 0xFFFFFFFFU;

// A slot that is not in the int8 reader's arena: the graph input, which the caller owns.
// 不在 int8 读取器 arena 里的槽：图输入，它由调用方持有。
constexpr std::size_t kNotInArena = static_cast<std::size_t>(-1);
constexpr std::uint8_t kOpInput = 0;
constexpr std::uint8_t kOpConv2d = 1;
constexpr std::uint8_t kOpMaxPool2d = 2;
constexpr std::uint8_t kOpMeanHw = 3;
constexpr std::uint8_t kOpFc = 4;
constexpr std::uint8_t kOpMul = 5;
constexpr std::uint8_t kOpAdd = 6;
// Single-axis slice: `p = (axis, start, end, step)`; `kSliceToEnd` in the end field means the rest
// of that axis, and a zero step means 1. The operator takes many axes; the node carries one,
// because four parameters cannot hold four arrays -- the subset is stated, not implied.
//
// 单轴 slice：`p = (轴, 起点, 终点, 步长)`；终点字段写 `kSliceToEnd` 表示该轴剩余部分，步长为 0
// 表示 1。算子支持多条轴；节点只带一条，因为四个参数装不下四个数组——子集是被说明的，不是暗示的。
constexpr std::uint8_t kOpSlice = 7;
constexpr std::uint32_t kSliceToEnd = 0xFFFFFFFFU;
// The layout and reduction families. Four u32 parameters per node, so a multi-value operand is
// packed and the packing is written down (mirrors `blobfmt.py`):
//   transpose  p = (rank, permutation packed 3 bits per axis, 0, 0)
//   concat     p = (axis, 0, 0, 0), the two inputs are `in` and `w`
//   resize     p = (mode, output extents packed 8 bits per axis, 0, 0)
//   softmax    p = (axis, 0, 0, 0)
//   layernorm  p = (first normalised axis, epsilon as float bits, 0, 0)
// The limits are real (rank <= 4, extent <= 255) and they are stated rather than discovered.
//
// 布局族与归约族。每节点四个 u32 参数，所以多值操作数要打包并写明规则（与 `blobfmt.py` 一致）。
// 限制（秩 ≤ 4、长度 ≤ 255）是真的，因此写出来而不是等它被发现。
constexpr std::uint8_t kOpTranspose = 8;
constexpr std::uint8_t kOpConcat = 9;
constexpr std::uint8_t kOpResize = 10;
constexpr std::uint8_t kOpSoftmax = 11;
constexpr std::uint8_t kOpLayerNorm = 12;
// The first operator that needs the variadic record: ONNX `LSTM` at `seq_length == 1`.
// 第一个需要变长记录的算子：ONNX 的 `LSTM` 在 `seq_length == 1`。
constexpr std::uint8_t kOpLstm = 13;
// The fused LSTM: fifteen operands, one output. It shares nothing with `kOpLstm` but the
// arithmetic, and that arithmetic lives in the L2 operators, not here.
// fused LSTM：十五个操作数、一个输出。它与 `kOpLstm` 只共享算术，而那份算术住在 L2 算子里，不在
// 这里。
constexpr std::uint8_t kOpLstmFused = 19;
// Transpose convolution. The four parameters pack the geometry in pairs, the same way `pad` packs
// its amounts; the channel counts come from the slots rather than the record.
// 转置卷积。四个参数把几何按对打包，与 `pad` 打包填充量是同一种做法；通道数来自槽而不是记录。
constexpr std::uint8_t kOpTransposeConv = 20;
// The singular-value filter. Its state operand is the reason this one is interesting: the operator
// **writes** to it, so the slot has to be runtime memory and a caller that wants the layer to
// remember something between calls keeps the arena.
// 奇异值滤波器。它的状态操作数才是这一个有意思的地方：算子**写**它，所以那个槽必须是运行期内存，而
// 想让这一层跨调用记住东西的调用方要自己留住 arena。
constexpr std::uint8_t kOpSvdf = 21;
// Attention over a prompt, and one decode step over a key/value cache. Appended, never inserted:
// a code is a decoder contract.
// `attention`        `p = (heads, scale bits, causal, 0)`, `inputs = [query, key, value]`
// `attention_cache`  `p = (heads, position, scale bits, 0)`, `inputs = [query, key, value, k_cache,
//                    v_cache]` -- the two caches are written operands, so they must be persistent
//                    runtime slots; a constant cache would be a write into the blob's own bytes.
//
// 整段提示上的注意力，以及在一份键/值缓存上的一步解码。追加而不插入：码是解码器的契约。
// `attention`       `p = (头数, scale 的位, 是否因果, 0)`，`inputs = [查询, 键, 值]`
// `attention_cache` `p = (头数, 槽位, scale 的位, 0)`，`inputs = [查询, 键, 值, 键缓存, 值缓存]`——
//                   两个缓存是被写入的操作数，所以必须是持久的运行期槽；常量缓存意味着往 blob 自己的
//                   字节里写。
constexpr std::uint8_t kOpAttention = 23;
constexpr std::uint8_t kOpAttentionCache = 24;
// Embedding, RMS normalisation and RoPE: the three words a decoder's graph needs that a convolutional
// model never did. `embedding` is the only node that consumes an **int32** slot -- its indices -- and
// that is the only place the readers accept a non-fp32 dtype.
// 嵌入、均方根归一化与 RoPE：解码器的图需要而卷积模型从不需要的三个词。`embedding` 是唯一消费
// **int32** 槽的节点——它的下标——那也是两个读取器接受非 fp32 类型的唯一地方。
constexpr std::uint8_t kOpEmbedding = 22;
constexpr std::uint8_t kOpRmsNorm = 25;
constexpr std::uint8_t kOpRope = 26;
// Non-maximum suppression, and the first node whose **output** is int32 rather than its input. The
// `embedding` note above says int32 is accepted "only where the operand is an index list"; this is
// the other end of the same channel -- a list of indices the graph produces -- so `bind()` still
// refuses it, and the arm below reaches the slot's bytes directly.
//
// 非极大值抑制，也是第一个**输出**（而非输入）为 int32 的节点。上面 `embedding` 那条注释说
// int32"只在操作数是下标表的地方"被接受；这里是同一条通道的另一端——一张由图**产出**的下标表——
// 所以 `bind()` 仍然拒绝它，下面的分支直接取槽的字节。
constexpr std::uint8_t kOpNms = 27;
/* A **declaration**, not a computation**: `inputs = [slot...]`, `outputs = []`, and running it does
 * nothing at all. It exists because "a blob's output is its last node's" cannot say `boxes` *and*
 * `scores`, which is every detector's graph. Append-only like every code above it: a blob with no
 * `output` node keeps the old meaning, byte for byte (G-304).
 *
 * 一个**声明**而不是计算：`inputs = [槽...]`、`outputs = []`，跑它什么也不做。它存在的原因是
 * "blob 的输出就是最后一个节点的输出"说不出 `boxes` **和** `scores`，而那是每张检测器的图都有的事。
 * 与上面每个码一样是追加：没有 `output` 节点的 blob 逐字节保留旧含义（G-304）。 */
constexpr std::uint8_t kOpOutput = 28;
// The fused activation as an **operator**: in = pre-activation slot, out = post-activation
// slot, `act` names the curve. A fused activation on a producer runs in place under the
// producer's step; this op exists so a bounded curve can write a slot sized on the range it
// actually produces (G-365). Appended to the vocabulary like every code before it.
//
// 作为**算子**的融合激活：in = 激活前的槽、out = 激活后的槽、`act` 说明是哪条曲线。生产者上的融合
// 激活在生产者自己的步长下就地运行；这个算子的存在，是让有界曲线能写一个按它真正产出范围定尺寸的
// 槽（G-365）。与之前每个码一样追加进词表。
constexpr std::uint8_t kOpActivation = 29;
/* B1: the four elemental operators, appended for the same reason the blob format appended them --
 * a code is a decoder contract, so nothing above this line moves.
 *
 * B1：四个逐元素算子；与 blob 格式一样是追加——码是解码器的契约，所以上一行以上的编号一概不动。 */
constexpr std::uint8_t kOpSub = 14;
constexpr std::uint8_t kOpMaximum = 15;
constexpr std::uint8_t kOpMinimum = 16;
constexpr std::uint8_t kOpDiv = 17;
constexpr std::uint8_t kOpPad = 18;
/* The two boundary operators (ADR-011): the only nodes whose input and output dtypes differ.
 * Appended for the same reason every code above them was: a code is a decoder contract.
 *
 * 两个边界算子（ADR-011）：唯一「输入与输出 dtype 不同」的节点。与上面每个码一样是追加——
 * 码是解码器的契约。 */
constexpr std::uint8_t kOpQuantize = 30;
constexpr std::uint8_t kOpDequantize = 31;
/* The rank-2 product `fc` cannot express: `inputs = [a, b]`, `outputs = [out]`, `p[0]` is
 * `transpose_b`. The C reader carries the code and refuses a blob that uses it by name; this reader
 * runs it, because a host fixture is where the composition is judged.
 *
 * `fc` 表达不了的那个秩 2 乘积：`inputs = [a, b]`、`outputs = [out]`、`p[0]` 是 `transpose_b`。
 * C 读取器带着这个码并按名拒绝使用它的 blob；本读取器跑它，因为宿主夹具正是判定组合的地方。 */
constexpr std::uint8_t kOpMatmul = 32;
/* Leaky ReLU as a node: `inputs = [x, alpha]`. The code is carried here so the vocabulary has one
 * spelling; this interpreter has no arm and says so, because host fixtures for this op run the
 * graph executor -- the product path P1-5 exists to make reachable -- rather than this helper.
 *
 * 作为节点的 leaky ReLU：`inputs = [x, alpha]`。码放在这里是为了词表只有一种拼法；本解释器没有
 * 分支并且明说，因为本算子的宿主夹具走的是图执行器——P1-5 要让可达的正是产品路径——而不是这个
 * 测试侧助手。 */
constexpr std::uint8_t kOpLeakyRelu = 33;
// A 256-entry byte table indexed by an int8 element's unsigned value.
constexpr std::uint8_t kOpLut = 34;

inline std::uint32_t perm_of(std::uint32_t packed, std::uint32_t axis) { return (packed >> (3U * axis)) & 0x7U; }

inline std::uint32_t dim_of(std::uint32_t packed, std::uint32_t axis) { return (packed >> (8U * axis)) & 0xFFU; }
constexpr std::uint32_t kDtypeF32 = 1;
constexpr std::uint32_t kDtypeI8 = 2;
constexpr std::uint32_t kDtypeI32 = 3;

struct Slot {
    std::string name;
    // Bit 0: persistent -- the graph owns this buffer across calls, so it is not a caller input.
    // 位 0：持久——这块缓冲区跨调用由图持有，所以它不是调用方输入。
    std::uint32_t flags = 0;
    std::uint32_t dtype = 0;
    std::uint32_t rank = 0;
    std::uint32_t dims[4] = {0, 0, 0, 0};
    std::uint32_t byte_len = 0;
    std::size_t payload = 0; // byte offset into Blob::bytes
    std::size_t arena = 0;   // float offset into the caller's arena
    /* The v3+ quantisation record, kept because a **boundary** operator has to read it: the
     * dequantising arm needs the kind, the per-tensor pair and the offset of the per-channel
     * table. This reader ignored the record while every slot it ran was fp32; the first int8
     * constant in a graph makes it reachable, and dropping the fields would make the per-channel
     * case unrepresentable rather than merely unhandled.
     *
     * v3+ 的量化记录，留着是因为**边界**算子必须读它：反量化那一支需要种类、逐张量那一对，
     * 以及逐通道表的偏移。本读取器在每个槽都是 fp32 时可以无视这条记录；图里第一次出现 int8
     * 常量就让它变可达，而把字段丢掉只会让逐通道那一格变得无法表达，而不是"尚未处理"。 */
    std::uint32_t quant_kind = 0;
    float scale = 0.0F;
    std::int32_t zero_point = 0;
    std::size_t scales_at = 0; // byte offset into Blob::bytes, zero when absent
    std::uint32_t scale_count = 0;
};

// v4's node record, widened by v5, and the shape every version is translated into: `in_count`
// inputs followed by `out_count` outputs. `parse()` turns the v2/v3 record into this on the way in,
// so the operator arms below have exactly one shape to handle -- the same rule the C executor
// follows. The array is sixteen because the fused LSTM reads fifteen operands (gaps G-245); a v4
// record only carries ten, and `parse()` pads the rest.
//
// v4 的节点记录（v5 又把它加宽），也是所有版本被翻译成的形状：`in_count` 个输入后接 `out_count` 个
// 输出。`parse()` 把 v2/v3 记录转成它，于是下面每个算子分支只需要处理一种形状——与 C 执行器同一
// 条规则。数组取十六，因为 fused LSTM 读十五个操作数（gaps G-245）；v4 记录只带十个，其余由
// `parse()` 补齐。
constexpr std::uint32_t kRefMax = 16;
constexpr std::uint32_t kRefMaxV4 = 10;
constexpr std::uint32_t kMaxOutputs = 4;

struct Node {
    std::uint8_t op = 0;
    std::uint8_t act = 0;
    std::uint8_t in_count = 0;
    std::uint8_t out_count = 0;
    std::uint32_t refs[kRefMax] = {};
    std::uint32_t p[4] = {0, 0, 0, 0};
    /* v6 only: the tap spacing; 1 means the file never said. */
    std::uint32_t dil_h = 1U;
    std::uint32_t dil_w = 1U;
};

// The four v2/v3 names, derived rather than stored: `in` is the first input, `w` and `b` the second
// and third, `out` the first output. Every arm below still reads like the v2 code it was, and the
// record underneath is variadic.
//
// 四个 v2/v3 名字是派生的而不是存下来的：`in` 是第一个输入，`w` 与 `b` 是第二、第三个，`out` 是
// 第一个输出。下面每个分支读起来仍像它本来那份 v2 代码，而底下的记录已经是变长的。
inline std::uint32_t in_of(const Node& node) { return node.in_count > 0 ? node.refs[0] : kNoSlot; }

inline std::uint32_t out_of(const Node& node) { return node.refs[node.in_count]; }

inline std::uint32_t w_of(const Node& node) { return node.in_count > 1 ? node.refs[1] : kNoSlot; }

inline std::uint32_t b_of(const Node& node) { return node.in_count > 2 ? node.refs[2] : kNoSlot; }

struct Blob {
    std::uint32_t version = 0;
    std::vector<Node> nodes;
    std::vector<Slot> slots;
    std::vector<unsigned char> bytes; // owns the payloads
    std::size_t arena_floats = 0;     // required arena length in floats
};

// Every output of the last node, in order: an LSTM step reports `h'` and `c'`.
// 最后一个节点的每个输出，按顺序：一步 LSTM 报 `h'` 与 `c'`。
inline std::vector<std::uint32_t> output_slots(const Blob& blob) {
    std::vector<std::uint32_t> slots;
    if (blob.nodes.empty()) {
        return slots;
    }
    // An `output` node **declares** the answer: one slot per input, in order. Without one the graph
    // keeps the older rule (the last node's outputs), so every blob written before this line decodes
    // to the same list.
    //
    // `output` 节点**声明**答案：每个输入一个槽、按顺序。没有它时图沿用旧规则（最后一个节点的输出），
    // 所以这一行之前写下的每个 blob 解出同一张表。
    if (blob.nodes.back().op == kOpOutput) {
        const Node& declaration = blob.nodes.back();
        for (std::uint32_t k = 0; k < declaration.in_count; ++k) {
            slots.push_back(declaration.refs[k]);
        }
        return slots;
    }
    const Node& last = blob.nodes.back();
    for (std::uint32_t k = 0; k < last.out_count; ++k) {
        slots.push_back(last.refs[last.in_count + k]);
    }
    return slots;
}

// The detector fixture in the layout the **blob** wants.
//
// `image.f32` is stored the way the model's own front end sees it: NCHW, `[1, 3, 32, 32]`, because
// that is `detector.onnx`'s input. Both blobs are NHWC end to end -- slot 0 is `[1, 32, 32, 3]` and
// the first node after the `input` declaration is a `conv2d` reading it, with no transpose in
// front -- so the file has to be transposed on the way in. Feeding it straight into the slot, which
// is what every detector test did until this line, hands the convolution a 32x32x3 "image" whose
// three "channels" are really spatial columns: the graph runs, the numbers are finite, and none of
// them mean anything. Measured against ONNX Runtime: the scrambled feed puts `conv2d_15` near -0.6
// where the real answer is +1.8.
//
// 夹具按模型前端看到的布局存：NCHW `[1, 3, 32, 32]`，因为那是 `detector.onnx` 的输入。两个 blob 全程
// NHWC——槽 0 是 `[1, 32, 32, 3]`，而且 `input` 声明之后第一个节点就是读它的 `conv2d`，前面没有
// transpose——所以进槽之前必须转置。原样灌进槽里（这一行之前每个 detector 测试都这么干）等于把
// 一个 32x32x3 的"图"交给卷积，那三个"通道"其实是空间列：图能跑、数字有限、没有一个有意义。
// 对着 ONNX Runtime 量过：打乱的输入把 `conv2d_15` 放到 -0.6 附近，真值是 +1.8。
inline std::vector<float> detector_image_nhwc(const std::vector<unsigned char>& bytes) {
    constexpr std::uint32_t kSide = 32U;
    constexpr std::uint32_t kChannels = 3U;
    std::vector<float> nchw(kChannels * kSide * kSide, 0.0F);
    if (bytes.size() < nchw.size() * sizeof(float)) {
        return {};
    }
    std::memcpy(nchw.data(), bytes.data(), nchw.size() * sizeof(float));
    std::vector<float> nhwc(nchw.size(), 0.0F);
    for (std::uint32_t c = 0; c < kChannels; ++c) {
        for (std::uint32_t y = 0; y < kSide; ++y) {
            for (std::uint32_t x = 0; x < kSide; ++x) {
                nhwc[((y * kSide) + x) * kChannels + c] = nchw[(c * kSide * kSide) + (y * kSide) + x];
            }
        }
    }
    return nhwc;
}

// Quantised to int8 on the way in, in the same layout: `q = round(x / scale)`, clipped to
// `[-127, 127]` (the symmetric range the emitter uses, so -128 is never produced).
// 同一布局下就量化成 int8：`q = round(x / scale)`，裁到 `[-127, 127]`（发射器用的对称范围，
// 所以永远不会产出 -128）。
inline std::vector<std::int8_t> detector_image_nhwc_i8(const std::vector<unsigned char>& bytes, float scale) {
    const std::vector<float> nhwc = detector_image_nhwc(bytes);
    std::vector<std::int8_t> quantised(nhwc.size(), 0);
    for (std::size_t i = 0; i < nhwc.size(); ++i) {
        const float value = std::nearbyint(nhwc[i] / scale);
        quantised[i] = static_cast<std::int8_t>(std::max(-127.0F, std::min(127.0F, value)));
    }
    return quantised;
}

// The caller's buffers, in the order it fills them: runtime slots that nothing computes. A slot
// written only by an `input` node is the v2/v3 spelling of the same idea, so one rule covers both.
//
// 调用方的缓冲区，按它填写的顺序：没有任何节点算出来的运行期槽。只有 `input` 节点写的槽是同一件
// 事的 v2/v3 写法，于是一条规则覆盖两种记录。
inline std::vector<std::uint32_t> graph_inputs(const Blob& blob) {
    std::vector<bool> computed(blob.slots.size(), false);
    for (const Node& node : blob.nodes) {
        if (node.op == kOpInput) {
            continue;
        }
        for (std::uint32_t k = 0; k < node.out_count; ++k) {
            computed[node.refs[node.in_count + k]] = true;
        }
    }
    std::vector<std::uint32_t> slots;
    for (std::uint32_t index = 0; index < blob.slots.size(); ++index) {
        /* A **persistent** slot is the third kind: runtime, uncomputed, and not the caller's -- it
         * is the graph's own memory across calls, so it is neither asked for nor copied over. The
         * C executor has always said this; this reader did not, and the difference only shows up
         * on a graph whose caches nothing produces, where `input_slot()` pointed at a cache.
         *
         * **持久**槽是第三种：运行期、没有写者、但不是调用方的——它是图跨调用的自己的内存，所以
         * 既不索要也不覆盖。C 执行器一直是这么说的，而本读取器没有；差别只在"缓存没有生产者"的图
         * 上显形，那里 `input_slot()` 会指向一份缓存。 */
        if (blob.slots[index].byte_len == 0 && !computed[index] && (blob.slots[index].flags & 1U) == 0U) {
            slots.push_back(index);
        }
    }
    return slots;
}

namespace detail {


/* The one place a binary op code becomes a kernel name, mirroring `binary_kernel_name()` in the
 * C reader: two implementations of the same decoder, one decision about what the codes mean.
 *
 * 二元算子码变内核名的唯一一处，与 C 版 `binary_kernel_name()` 对应：同一个解码器的两份实现，
 * 但"这些码是什么意思"只有一个决定。 */
inline const char* binary_kernel_name(std::uint8_t op) {
    switch (op) {
    case kOpMul:
        return "mul";
    case kOpAdd:
        return "add";
    case kOpSub:
        return "sub";
    case kOpDiv:
        return "div";
    case kOpMaximum:
        return "maximum";
    case kOpMinimum:
        return "minimum";
    default:
        return nullptr;
    }
}


inline std::uint32_t read_u32(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

inline std::size_t slot_floats(const Slot& slot) {
    std::size_t count = 1;
    for (std::uint32_t axis = 0; axis < slot.rank; ++axis) {
        count *= slot.dims[axis];
    }
    return count;
}

/* Bytes per element of a slot's payload. The fp32 executor's arena is planned in **floats**, so
 * this is only needed where a slot's bytes are read directly -- the constant image and the two
 * sides of a boundary operator, whose whole job is to change the width.
 *
 * 槽载荷的每元素字节数。fp32 执行器的 arena 是按 **float** 规划的，所以只有直接读槽字节的地方
 * 才需要它——常量映像，以及边界算子两侧，而边界算子的全部工作就是改变宽度。 */
inline std::size_t slot_bytes_per_element(const Slot& slot) {
    return slot.dtype == kDtypeI8 ? 1U : sizeof(float);
}

inline bool same_dims(const Slot& slot, const infr_shape& shape) {
    if (slot.rank != shape.rank) {
        return false;
    }
    for (std::uint32_t axis = 0; axis < slot.rank; ++axis) {
        if (slot.dims[axis] != shape.dims[axis]) {
            return false;
        }
    }
    return true;
}

} // namespace detail

// Parse a v2 blob. Every field is bounds-checked and every reference between a node
// and a slot is resolved here, so `run()` can assume a well-formed graph.
//
// 解析 v2 blob：逐字段做边界检查，并在这一步解析掉节点与槽之间的所有引用，于是 run()
// 可以假定图是完好的。返回 false 时 `err` 指出**第一个**出问题的字段。
inline bool parse(std::vector<unsigned char> bytes, Blob* out, std::string* err) {
    static const char kMagic[8] = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};
    if (bytes.size() < 24) {
        *err = "blob shorter than the 24-byte header";
        return false;
    }
    if (std::memcmp(bytes.data(), kMagic, sizeof kMagic) != 0) {
        *err = "bad magic (expected INFRKAT\\0)";
        return false;
    }
    out->version = detail::read_u32(bytes.data() + 8);
    if (out->version != 2 && out->version != 4 && out->version != 5 && out->version != 6) {
        *err = "unsupported blob version " + std::to_string(out->version) +
               " (this reader is v2, v4 or v5; v3 is the int8 path with its own reader)";
        return false;
    }
    const bool variadic = out->version >= 4;
    const std::uint32_t limit = out->version >= 5 ? kRefMax : kRefMaxV4;
    const std::size_t node_stride =
        out->version >= 6 ? 92U : (out->version >= 5 ? 84U : (variadic ? 60U : 36U));
    const std::size_t slot_stride = variadic ? 60U : 44U;
    const std::uint32_t node_count = detail::read_u32(bytes.data() + 12);
    const std::uint32_t slot_count = detail::read_u32(bytes.data() + 16);
    const std::uint32_t reserved = detail::read_u32(bytes.data() + 20);
    if (reserved != 0) {
        *err = "header reserved field is not zero";
        return false;
    }

    std::size_t offset = 24;
    if (bytes.size() < offset + (static_cast<std::size_t>(node_count) * node_stride)) {
        *err = "node table runs past the end of the blob";
        return false;
    }
    out->nodes.resize(node_count);
    for (std::uint32_t i = 0; i < node_count; ++i) {
        const unsigned char* p = bytes.data() + offset;
        Node& node = out->nodes[i];
        node.op = p[0];
        node.act = p[1];
        if (variadic) {
            node.in_count = p[2];
            node.out_count = p[3];
            // `input` is the one operand-less node: it names the slot the graph starts from. Every
            // other operator needs at least one operand.
            // `input` 是唯一没有操作数的节点：它点名图从哪个槽开始。其余算子至少要有一个操作数。
            const bool operand_less_input = node.op == kOpInput && node.in_count == 0;
            // `output` is the mirror image: it names the slots that are the answer and produces
            // none, so it is the one node whose `out_count` may be zero (G-304).
            // `output` 是镜像的那一个：它点名哪些槽是答案、自己不产出槽，所以它是唯一 `out_count`
            // 允许为 0 的节点（G-304）。
            const bool result_less_output = node.op == kOpOutput && node.out_count == 0;
            if ((!operand_less_input && node.in_count == 0) ||
                (node.out_count == 0 && !result_less_output) ||
                static_cast<std::uint32_t>(node.in_count) + node.out_count > limit) {
                *err = "node " + std::to_string(i) + " declares " + std::to_string(node.in_count) + " in / " +
                       std::to_string(node.out_count) + " out";
                return false;
            }
            if (node.out_count > kMaxOutputs) {
                *err = "node " + std::to_string(i) + " has more outputs than a view can carry";
                return false;
            }
            for (std::uint32_t k = 0; k < limit; ++k) {
                node.refs[k] = detail::read_u32(p + 4 + (4U * k));
            }
            for (std::uint32_t k = limit; k < kRefMax; ++k) {
                node.refs[k] = kNoSlot;
            }
            for (std::uint32_t k = static_cast<std::uint32_t>(node.in_count) + node.out_count; k < limit; ++k) {
                if (node.refs[k] != kNoSlot) {
                    *err = "node " + std::to_string(i) + " has a reference past its counts";
                    return false;
                }
            }
            for (std::uint32_t k = 0; k < 4; ++k) {
                node.p[k] = detail::read_u32(p + 4 + (4U * limit) + (4U * k));
            }
            if (out->version >= 6) {
                node.dil_h = detail::read_u32(p + 4U + (4U * limit) + 16U);
                node.dil_w = detail::read_u32(p + 4U + (4U * limit) + 20U);
            }
            offset += node_stride;
            continue;
        }
        const std::uint16_t node_reserved = static_cast<std::uint16_t>(p[2] | (p[3] << 8));
        if (node_reserved != 0) {
            *err = "node " + std::to_string(i) + " reserved field is not zero";
            return false;
        }
        // `in, out, w, b` -> inputs `in, w, b` (absent ones dropped) and one output. One
        // translation, here, so the operator arms never see two shapes.
        //
        // `in, out, w, b` -> 输入 `in, w, b`（缺席的丢掉）加一个输出。翻译只在这里发生一次，算子
        // 分支永远只看到一种形状。
        const std::uint32_t named[3] = {detail::read_u32(p + 4), detail::read_u32(p + 12), detail::read_u32(p + 16)};
        std::uint32_t at = 0;
        for (std::uint32_t ref : named) {
            if (ref != kNoSlot) {
                node.refs[at] = ref;
                ++at;
            }
        }
        node.in_count = static_cast<std::uint8_t>(at);
        node.out_count = 1;
        node.refs[at] = detail::read_u32(p + 8);
        for (std::uint32_t k = at + 1; k < kRefMax; ++k) {
            node.refs[k] = kNoSlot;
        }
        for (std::uint32_t k = 0; k < 4; ++k) {
            node.p[k] = detail::read_u32(p + 20 + (4U * k));
        }
        offset += node_stride;
    }

    out->slots.resize(slot_count);
    for (std::uint32_t i = 0; i < slot_count; ++i) {
        if (bytes.size() < offset + slot_stride) {
            *err = "slot " + std::to_string(i) + " header runs past the end of the blob";
            return false;
        }
        const unsigned char* p = bytes.data() + offset;
        Slot& slot = out->slots[i];
        slot.name.assign(reinterpret_cast<const char*>(p));
        slot.dtype = detail::read_u32(p + 16);
        slot.rank = detail::read_u32(p + 20);
        for (std::uint32_t axis = 0; axis < 4; ++axis) {
            slot.dims[axis] = detail::read_u32(p + 24 + (4U * axis));
        }
        slot.byte_len = detail::read_u32(p + 40);
        /* The flag byte after the quant kind; v4 and v5 carry it, v2 does not, and a v2 record has
         * left `quant_kind` at zero so the byte is read only when a quant record is present.
         *
         * 标志字节在量化种类之后；v4 与 v5 携带它、v2 没有，而 v2 记录的 `quant_kind` 为零，所以
         * 只有存在量化记录时才读那个字节。 */
        slot.flags = variadic ? static_cast<std::uint32_t>(p[45]) : 0U;
        /* The rest of the v3+ record: kind, the per-tensor pair, and how many per-channel scales
         * follow the payload. Kept on the slot so a boundary operator can read it -- see the note
         * on `Slot`.
         *
         * v3+ 记录的其余部分：种类、逐张量那一对，以及载荷之后跟着多少个逐通道 scale。存在槽上
         * 供边界算子读——见 `Slot` 上的注释。 */
        if (variadic) {
            slot.quant_kind = static_cast<std::uint32_t>(p[44]);
            std::memcpy(&slot.scale, p + 48, sizeof(slot.scale));
            std::memcpy(&slot.zero_point, p + 52, sizeof(slot.zero_point));
            slot.scale_count = detail::read_u32(p + 56);
        }
        offset += slot_stride;
        /* F32 for every numeric operand, plus I32 for the **index** channel of an embedding: both are
         * four bytes wide, so every size computation below stays the same, and `bind()` still refuses
         * an int32 slot as a tensor -- the widening reaches the one operand that is not a tensor.
         *
         * 每个数值操作数都是 F32，另加嵌入的**索引**通道可以用 I32：两者都是四字节，所以下面所有尺寸
         * 计算不变；而 `bind()` 仍拒绝把 int32 槽当张量绑——这次放宽只到达那个不是张量的操作数。 */
        if (slot.dtype != kDtypeF32 && slot.dtype != kDtypeI32 && slot.dtype != kDtypeI8) {
            *err = "slot " + slot.name + " dtype " + std::to_string(slot.dtype) +
                   " is none of F32, I8 or I32";
            return false;
        }
        /* An int8 slot is only ever a **constant image** here. This executor plans its arena in
         * floats, so an int8 buffer it has to produce would need the byte-planned arena the int8
         * runner already has; refusing it by name is honest, and the q8 decoder needs the other
         * half only (int8 weights at rest, fp32 activations).
         *
         * 这里的 int8 槽只能是**常量映像**。本执行器按 float 规划 arena，所以需要它产出的 int8
         * 缓冲区得有 int8 运行器那种按字节规划的 arena；按名字拒绝是诚实的，而 q8 解码器只需
         * 要另一半（静态 int8 权重、fp32 激活）。 */
        if (slot.dtype == kDtypeI8 && slot.byte_len == 0) {
            *err = "slot " + slot.name +
                   " is a runtime int8 buffer; this reader's arena is planned in floats";
            return false;
        }
        if (slot.rank > 4) {
            *err = "slot " + slot.name + " rank " + std::to_string(slot.rank) + " exceeds 4";
            return false;
        }
        if (slot.byte_len != 0 &&
            slot.byte_len != detail::slot_floats(slot) * detail::slot_bytes_per_element(slot)) {
            *err = "slot " + slot.name + " byte_len disagrees with its declared dims";
            return false;
        }
        if (bytes.size() < offset + slot.byte_len) {
            *err = "slot " + slot.name + " payload runs past the end of the blob";
            return false;
        }
        slot.payload = offset;
        offset += slot.byte_len;
        /* The per-channel table sits **after** the payload, in the same record, so a quantised
         * tensor and its parameters cannot be separated by an editing mistake (the reason the
         * writer puts it there). Stepping over it is not optional: the trailing-bytes check at
         * the end of this function would otherwise reject every per-channel slot.
         *
         * 逐通道表放在载荷**之后**、同一个记录里，于是量化张量与其参数不可能被一次误编辑分开
         * （写出器把它放那儿的理由）。跳过它不是可选项：否则本函数末尾的"尾随字节"检查会拒绝
         * 每一个逐通道槽。 */
        if (slot.scale_count != 0U) {
            const std::size_t table = static_cast<std::size_t>(slot.scale_count) * sizeof(float);
            if (bytes.size() < offset + table) {
                *err = "slot " + slot.name + " scale table runs past the end of the blob";
                return false;
            }
            slot.scales_at = offset;
            offset += table;
        }
    }
    if (offset != bytes.size()) {
        *err = "trailing bytes after the declared slots";
        return false;
    }

    // Every node's slots must exist, and the output of a node must not be a constant:
    // writing over a weight would make the next run of the same blob disagree.
    std::vector<bool> is_constant(out->slots.size(), false);
    for (std::size_t i = 0; i < out->slots.size(); ++i) {
        is_constant[i] = out->slots[i].byte_len != 0;
    }
    for (std::uint32_t i = 0; i < node_count; ++i) {
        const Node& node = out->nodes[i];
        for (std::uint32_t k = 0; k < static_cast<std::uint32_t>(node.in_count) + node.out_count; ++k) {
            if (node.refs[k] >= out->slots.size()) {
                *err = "node " + std::to_string(i) + " references slot " + std::to_string(node.refs[k]) + " but only " +
                       std::to_string(out->slots.size()) + " exist";
                return false;
            }
        }
        for (std::uint32_t k = 0; k < node.out_count; ++k) {
            const std::uint32_t ref = node.refs[node.in_count + k];
            if (is_constant[ref]) {
                *err = "node " + std::to_string(i) + " writes into constant slot " + out->slots[ref].name;
                return false;
            }
        }
        if (node.op != kOpInput && node.in_count == 0) {
            *err = "node " + std::to_string(i) + " is not an input but has no input slot";
            return false;
        }
    }

    // Arena layout: **first-fit reuse over live ranges**, not the literal sum of every
    // runtime slot. A slot is released into the free list at the end of the node that
    // last touches it, so node i's output may land on a slot whose last use was node
    // i-1; two slots that are live at the same time never overlap, and a node never
    // lands on its own input (the release happens *after* the node runs).
    //
    // 布局是**按活跃区间首次适配复用**，不是"每个中间量各占一段再求和"。槽在其最后一个
    // 使用它的节点执行完之后才回到空闲表，所以第 i 个节点的输出可以落在第 i-1 个节点最后
    // 用过的槽上；同时活跃的两个槽永不重叠，节点也永不会覆盖自己的输入（释放发生在节点
    // 执行之后）。
    const std::size_t count = out->slots.size();
    std::vector<bool> is_runtime(count, false);
    std::vector<bool> is_written(count, false);
    std::vector<std::size_t> last_use(count, 0);
    for (std::size_t index = 0; index < count; ++index) {
        is_runtime[index] = out->slots[index].byte_len == 0;
    }
    std::vector<bool> is_computed(count, false);
    for (std::size_t position = 0; position < out->nodes.size(); ++position) {
        const Node& node = out->nodes[position];
        for (std::uint32_t k = 0; k < node.in_count; ++k) {
            const std::uint32_t ref = node.refs[k];
            if (is_runtime[ref]) {
                last_use[ref] = position;
            }
        }
        for (std::uint32_t k = 0; k < node.out_count; ++k) {
            const std::uint32_t ref = node.refs[node.in_count + k];
            last_use[ref] = position;
            is_written[ref] = true;
            if (node.op != kOpInput) {
                is_computed[ref] = true;
            }
        }
    }
    // A runtime slot nobody computes is a **graph input**: the caller fills it. A slot written only
    // by `input` nodes is the v2/v3 spelling of the same thing, so one rule covers both versions.
    // These are placed first, in ascending slot order, because that is the order the caller uses.
    //
    // 没有任何节点算出来的运行期槽是**图的输入**：由调用方填。只有 `input` 节点写的槽是同一件事的
    // v2/v3 写法，于是一条规则覆盖两个版本。它们按槽下标升序最先落位，因为调用方就是这个顺序。
    std::vector<std::size_t> supplied;
    for (std::size_t index = 0; index < count; ++index) {
        if (is_runtime[index] && !is_computed[index]) {
            supplied.push_back(index);
        }
    }

    struct Free {
        std::size_t offset;
        std::size_t length;
    };
    std::vector<Free> free_blocks;
    std::size_t tail = 0;
    std::vector<bool> placed_slot(count, false);
    for (std::size_t index : supplied) {
        out->slots[index].arena = tail;
        placed_slot[index] = true;
        tail += detail::slot_floats(out->slots[index]);
    }
    for (std::size_t position = 0; position < out->nodes.size(); ++position) {
        const Node& node_at = out->nodes[position];
        for (std::uint32_t which = 0; which < node_at.out_count; ++which) {
            const std::uint32_t target = node_at.refs[node_at.in_count + which];
            // An `input` node writes the caller's buffer, already placed above as a graph input.
            // Placing it twice would waste arena and overlap two live ranges.
            //
            // `input` 节点写的是调用方的缓冲区，已在上面作为图输入落位。落两次既浪费 arena，又让两段
            // 活跃区间重叠。
            if (placed_slot[target]) {
                continue;
            }
            placed_slot[target] = true;
            Slot& produced = out->slots[target];
            const std::size_t need = detail::slot_floats(produced);
            bool placed = false;
            for (std::size_t block = 0; block < free_blocks.size(); ++block) {
                if (free_blocks[block].length >= need) {
                    produced.arena = free_blocks[block].offset;
                    if (free_blocks[block].length > need) {
                        free_blocks[block].offset += need;
                        free_blocks[block].length -= need;
                    } else {
                        free_blocks.erase(free_blocks.begin() + static_cast<std::ptrdiff_t>(block));
                    }
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                produced.arena = tail;
                tail += need;
            }
        }
        /* The dead buffers are released **after** every output of this node is placed, not after
         * each one. Releasing inside the output loop lets the second output of a node reuse the
         * first one's block -- both are dead at the end of the same node, so the free list looks
         * like a fine place to put it. With one output per node the two orderings are identical,
         * which is why this went unnoticed until NMS: it is the first operator here that writes two
         * slots (`selected` and `count`), and the aliasing showed up as `selected[0]` reading the
         * count.
         *
         * 死缓冲区在节点的**每个**输出都落位**之后**才释放，而不是每落一个就释放。放在输出循环里，
         * 节点的第二个输出就会复用第一个的块——两者的活跃区间都在同一个节点结束时到期，于是那块内存在
         * 空闲表里看着完全可用。每个节点只有一个输出时两种次序完全一样，这正是它一直没被发现的原因，
         * 直到 NMS：它是本库里第一个写**两个**槽的算子（`selected` 与 `count`），而别名表现为
         * `selected[0]` 读到了计数。 */
        {
            for (std::size_t index = 0; index < count; ++index) {
                /* A **persistent** slot is never released: its contents have to be there when the graph
                 * is called again, so handing its memory to a later dead buffer would destroy the state
                 * the caller keeps. The `kvdecode` fixture found this: the caches were correct at the
                 * end of the decode nodes and had been overwritten by the gathering `concat`s three
                 * nodes later, which only shows up on the *second* call of a real decoder.
                 *
                 * **持久**槽永不被释放：它的内容必须在图下次被调用时还在，把它的内存交给后面某个死
                 * 缓冲区，等于毁掉调用方留着的状态。`kvdecode` 夹具发现了这一点：缓存在解码节点结束时
                 * 是对的，三个节点之后被收拢的 `concat` 覆盖了——而这在真实解码器的**第二次**调用才
                 * 会显现。 */
                if (is_runtime[index] && last_use[index] == position && (out->slots[index].flags & 1U) == 0U) {
                    free_blocks.push_back(Free{out->slots[index].arena, detail::slot_floats(out->slots[index])});
                }
            }
            std::sort(free_blocks.begin(), free_blocks.end(),
                      [](const Free& lhs, const Free& rhs) { return lhs.offset < rhs.offset; });
        }
    }
    out->arena_floats = tail;
    out->bytes = std::move(bytes);
    return true;
}

// The slot the caller must fill before `run()`: the output of the first `input` node.
inline std::uint32_t input_slot(const Blob& blob) {
    const std::vector<std::uint32_t> slots = graph_inputs(blob);
    return slots.empty() ? kNoSlot : slots.front();
}

// The slot `run()` produces: the **first declared** output, or the last node's when the graph declares
// none. The declaration form exists because a detector answers with `boxes` *and* `scores` (G-304).
// `run()` 产出的槽：**第一个被声明**的输出；图没声明时就是最后一个节点的输出。声明这种写法存在，是因为
// 检测器的答案既有 `boxes` 又有 `scores`（G-304）。
inline std::uint32_t output_slot(const Blob& blob) {
    const std::vector<std::uint32_t> declared = output_slots(blob);
    return declared.empty() ? kNoSlot : declared.front();
}

// Declared here (at `infrb` scope) so the prefix helper inside `detail` can call it; the
// definition is further down, next to the runner itself.
inline bool run(Blob& blob, float* arena, std::size_t arena_len, infr_workspace* workspace,
                std::string* err);

namespace detail {

inline float* slot_data(Blob& blob, float* arena, std::uint32_t index) {
    Slot& slot = blob.slots[index];
    if (slot.byte_len != 0) {
        return reinterpret_cast<float*>(blob.bytes.data() + slot.payload);
    }
    return arena + slot.arena;
}

inline const float* slot_const(const Blob& blob, std::uint32_t index) {
    const Slot& slot = blob.slots[index];
    if (slot.byte_len != 0) {
        return reinterpret_cast<const float*>(blob.bytes.data() + slot.payload);
    }
    return nullptr; // runtime slots are only reachable through slot_data()
}

/* Run only as far as the node that produces `slot`, and copy it out while it is still live.
 * Why this exists: the planner reuses arena buffers by liveness, so a slot read **after** a full run
 * may hold a later node's answer. Measured on the detector: reading the `image` slot after the graph
 * finished reported 17.06 -- the DFL stack's range wearing the input's name. Every slot comparison
 * has to take its snapshot during execution, and a prefix run is the cheapest way to get one
 * without changing `run()`.
 *
 * 为什么需要它：planner 按存活期复用缓冲区，所以**整图跑完之后**读一个槽，读到的可能是后面某个节点
 * 的答案。在 detector 上实测：跑完再读 `image` 槽报出 17.06——DFL 堆叠的量程顶着输入的名字。任何
 * 逐槽比较都必须在执行期间取快照；截断到该槽的前缀跑是拿到快照最便宜的方式，不必改 `run()`。
 */
inline bool run_prefix_to(const Blob& blob, const std::string& slot_name, const std::vector<float>& input,
                          std::vector<float>* out, std::string* err) {
    out->clear();
    std::uint32_t target = kNoSlot;
    for (std::uint32_t index = 0; index < blob.slots.size(); ++index) {
        if (blob.slots[index].name == slot_name) {
            target = index;
            break;
        }
    }
    if (target == kNoSlot) {
        *err = "no slot named " + slot_name;
        return false;
    }
    std::size_t producer = blob.nodes.size();
    for (std::size_t index = 0; index < blob.nodes.size(); ++index) {
        const Node& node = blob.nodes[index];
        for (std::uint32_t k = 0; k < node.out_count; ++k) {
            if (node.refs[node.in_count + k] == target) {
                producer = index;
            }
        }
    }
    if (producer == blob.nodes.size()) {
        *err = slot_name + " is not produced by any node";
        return false;
    }
    Blob prefix = blob;
    prefix.nodes.resize(producer + 1U);
    std::vector<float> arena(static_cast<std::size_t>(prefix.arena_floats), 0.0F);
    std::memcpy(detail::slot_data(prefix, arena.data(), input_slot(prefix)), input.data(),
                input.size() * sizeof(float));
    std::vector<std::uint64_t> workspace_bytes(32768U, 0U); // 256 KiB, 8-byte aligned
    infr_workspace workspace{};
    if (infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size() * sizeof(std::uint64_t)) !=
        INFR_OK) {
        *err = "workspace init failed";
        return false;
    }
    if (!::infrb::run(prefix, arena.data(), arena.size(), &workspace, err)) {
        return false;
    }
    const Slot& slot = prefix.slots[target];
    std::size_t elements = 1U;
    for (std::uint32_t axis = 0; axis < slot.rank; ++axis) {
        elements *= slot.dims[axis];
    }
    const float* data = detail::slot_data(prefix, arena.data(), target);
    out->assign(data, data + elements);
    return true;
}

inline bool bind(Blob& blob, float* arena, std::uint32_t index, infr_tensor* tensor, std::string* err) {
    const Slot& slot = blob.slots[index];
    if (slot.dtype != kDtypeF32) {
        /* An int32 slot is an index list and an int8 slot is a constant image; neither is an fp32
         * tensor, and binding either as one is the lie this check exists to prevent.
         *
         * int32 槽是下标表、int8 槽是常量映像；两者都不是 fp32 张量，把它们当张量绑正是这道
         * 检查要防的谎。 */
        *err = "slot " + slot.name + " is " +
               (slot.dtype == kDtypeI32 ? "int32 and can only be used as embedding indices"
                                        : "int8 and can only be read by a boundary operator");
        return false;
    }
    infr_shape shape{};
    const infr_status status = infr_shape_init(&shape, static_cast<std::uint8_t>(slot.rank), slot.dims);
    if (status != INFR_OK) {
        *err = "slot " + slot.name + ": infr_shape_init failed: " + infr_status_str(status);
        return false;
    }
    const infr_status bound = infr_tensor_init(tensor, slot_data(blob, arena, index), INFR_DTYPE_F32, &shape);
    if (bound != INFR_OK) {
        *err = "slot " + slot.name + ": infr_tensor_init failed: " + infr_status_str(bound);
        return false;
    }
    return true;
}

} // namespace detail

// Execute the graph. `arena` must hold at least `blob.arena_floats` floats and the
// caller fills `input_slot()` before calling. The result lands in `output_slot()`.
//
// 执行图。`arena` 至少要有 `blob.arena_floats` 个 float，调用前填好 `input_slot()`，
// 结果落在 `output_slot()`。形状由每个算子**自己重新推导**并与槽声明比对，所以生成器
// 把形状写错时在这里红，而不是让垃圾浮点数流到下游。
inline bool run(Blob& blob, float* arena, std::size_t arena_len, infr_workspace* workspace, std::string* err) {
    if (arena_len < blob.arena_floats) {
        *err = "arena too small: need " + std::to_string(blob.arena_floats) + " floats";
        return false;
    }
    if (infr_kernel_register_scalar() != INFR_OK) {
        *err = "infr_kernel_register_scalar failed";
        return false;
    }

    for (std::uint32_t i = 0; i < blob.nodes.size(); ++i) {
        const Node& node = blob.nodes[i];
        const std::string where = "node " + std::to_string(i);
        /* NMS is handled before the general path, not inside it: the general path binds the
         * first output as an fp32 tensor and can apply an activation to it, and neither is true
         * here -- the first output is an int32 index list. Handling it here keeps the refusal
         * explicit instead of teaching `bind()` to pretend.
         *
         * NMS 在通用路径**之前**处理，而不是在它里面：通用路径把第一个输出绑成 fp32 张量、还能
         * 给它叠激活，这两件在这里都不成立——第一个输出是 int32 下标表。放在这里让拒绝保持显式，
         * 而不是教 `bind()` 假装。 */
        if (node.op == kOpNms) {
            infr_tensor boxes_t{};
            infr_tensor scores_t{};
            if (node.in_count != 2 || node.out_count != 2 || !detail::bind(blob, arena, node.refs[0], &boxes_t, err) ||
                !detail::bind(blob, arena, node.refs[1], &scores_t, err)) {
                *err = where + ": an nms node takes [boxes, scores] and [selected, count]";
                return false;
            }
            /* The two outputs are int32 and both are **runtime** slots: a constant output would be
         * a write into the blob's own bytes, which is the same reason the attention caches must
         * be persistent. `bind()` refuses int32, so the pointers come from the slot itself --
         * and the selected slot is checked to be wide enough for `max_output_size` entries,
         * because an undersized index list would be a buffer overrun rather than a wrong
         * number.
         *
         * 两个输出都是 int32、且都是**运行期**槽：常量输出等于往 blob 自己的字节里写，与注意力
         * 缓存必须持久是同一个理由。`bind()` 拒绝 int32，所以指针直接从槽上取——并且检查选中槽
         * 放得下 `max_output_size` 个条目，因为放不下会是越界写而不是一个错数。 */
            const Slot& selected_slot = blob.slots[node.refs[2]];
            const Slot& count_slot = blob.slots[node.refs[3]];
            if (selected_slot.dtype != kDtypeI32 || count_slot.dtype != kDtypeI32) {
                *err = where + ": nms outputs must both be int32 slots";
                return false;
            }
            if (selected_slot.byte_len != 0U || count_slot.byte_len != 0U) {
                *err = where + ": nms outputs must be runtime slots, not constants";
                return false;
            }
            const std::uint32_t bound = node.p[0];
            /* A runtime slot's capacity comes from its declared shape, since `byte_len` is zero by
         * definition for one. Both outputs are int32, four bytes each.
         *
         * 运行期槽的容量来自它声明的形状——对运行期槽 `byte_len` 按定义是零。两个输出都是 int32、
         * 各四字节。 */
            const auto capacity = [](const Slot& slot) {
                std::size_t elements = 1U;
                for (std::uint32_t axis = 0U; axis < slot.rank; ++axis) {
                    elements *= slot.dims[axis];
                }
                return elements * sizeof(std::int32_t);
            };
            if (selected_slot.rank != 1U ||
                capacity(selected_slot) < static_cast<std::size_t>(bound) * sizeof(std::int32_t)) {
                *err = where + ": nms selected slot holds " + std::to_string(capacity(selected_slot)) + " B, " +
                       std::to_string(bound) + " indices need more";
                return false;
            }
            if (count_slot.rank != 1U || capacity(count_slot) < sizeof(std::uint32_t)) {
                *err = where + ": nms count slot holds " + std::to_string(capacity(count_slot)) +
                       " B, one counter needs more";
                return false;
            }
            infr_status status = INFR_OK;
            infr_nms_params params{};
            params.max_output_size = bound;
            static_assert(sizeof params.iou_threshold == sizeof node.p[1], "fp32 and uint32 are the same width");
            std::memcpy(&params.iou_threshold, &node.p[1], sizeof params.iou_threshold);
            std::memcpy(&params.score_threshold, &node.p[2], sizeof params.score_threshold);
            auto* selected_ptr = reinterpret_cast<std::int32_t*>(detail::slot_data(blob, arena, node.refs[2]));
            auto* count_ptr = reinterpret_cast<std::uint32_t*>(detail::slot_data(blob, arena, node.refs[3]));
            status = infr_nms_f32(&boxes_t, &scores_t, &params, selected_ptr, count_ptr, workspace);
            if (status != INFR_OK) {
                *err = where + ": operator failed: " + infr_status_str(status);
                return false;
            }
            if (node.act != 0) {
                *err = where + ": an nms node carries no activation";
                return false;
            }
            continue;
        }
        infr_tensor out_t{};
        if (node.op == kOpInput || node.op == kOpOutput) {
            /* A declaration computes nothing, so there is no output tensor to bind. The `output`
             * node writes no slot at all -- `out_count` is zero by design.
             *
             * 声明节点什么都不算，所以没有输出张量可绑。`output` 节点根本不写槽——`out_count` 按定义是零。 */
            continue;
        }
        if (!detail::bind(blob, arena, out_of(node), &out_t, err)) {
            *err = where + ": " + *err;
            return false;
        }
        const Slot& out_slot = blob.slots[out_of(node)];
        infr_status status = INFR_OK;

        if (node.op == kOpDequantize) {
            /* The only arm that reads a slot whose payload is not fp32, and the only one whose
             * whole job is a change of width. `quantize` is deliberately absent: its output is an
             * int8 **runtime** slot, and this executor's arena is planned in floats (the refusal
             * `parse()` states). The q8 decoder needs the other direction only.
             *
             * 唯一一个读非 fp32 槽载荷的分支，也是唯一一个全部工作就是改变宽度的分支。
             * `quantize` 刻意缺席：它的输出是 int8 **运行期**槽，而本执行器的 arena 按 float
             * 规划（`parse()` 里写明的拒绝）。q8 解码器只需要另一个方向。 */
            const Slot& x_slot = blob.slots[in_of(node)];
            if (x_slot.dtype != kDtypeI8 || x_slot.byte_len == 0U) {
                *err = where + ": dequantize reads an int8 constant, and slot " + x_slot.name + " is "
                       "neither";
                return false;
            }
            if (x_slot.quant_kind == 0U) {
                *err = where + ": slot " + x_slot.name + " carries no quantisation record";
                return false;
            }
            const std::size_t n = detail::slot_floats(out_slot);
            if (detail::slot_floats(x_slot) != n) {
                *err = where + ": a boundary node's two slots must hold the same number of elements";
                return false;
            }
            const auto* codes =
                reinterpret_cast<const std::int8_t*>(blob.bytes.data() + x_slot.payload);
            auto* floats = static_cast<float*>(out_t.data);
            infr_quant one{};
            one.kind = INFR_QUANT_PER_TENSOR;
            one.scale = x_slot.scale;
            one.zero_point = x_slot.zero_point;
            /* Per-channel: one slice per outermost-axis entry, with that entry's scale resolved
             * here. Reading the table with one scale for the whole matrix is the wrong-but-
             * plausible failure this whole fixture exists to catch, so the table is walked rather
             * than sampled.
             *
             * 逐通道：最外层轴每个条目一片，该条目的 scale 在这里解析。整张矩阵用一个 scale 去
             * 读表，正是这份夹具存在的全部理由要抓的那种"错了但像对的"失败，所以这张表是被走过
             * 的，而不是被取样。
             */
            if (x_slot.quant_kind == 2U) {
                const std::uint32_t channels = x_slot.rank == 0U ? 0U : x_slot.dims[0];
                if (channels == 0U || x_slot.scale_count != channels || (n % channels) != 0U) {
                    *err = where + ": slot " + x_slot.name + " declares " +
                           std::to_string(x_slot.scale_count) + " scale(s) for " +
                           std::to_string(channels) + " channel(s)";
                    return false;
                }
                const std::size_t slice = n / channels;
                for (std::uint32_t channel = 0U; channel < channels && status == INFR_OK; ++channel) {
                    infr_quant slice_quant = one;
                    std::memcpy(&slice_quant.scale,
                                blob.bytes.data() + x_slot.scales_at + (sizeof(float) * channel),
                                sizeof(slice_quant.scale));
                    status = infr_dequantize_i8(codes + (channel * slice), floats + (channel * slice),
                                                static_cast<std::uint32_t>(slice), &slice_quant);
                }
            } else {
                status = infr_dequantize_i8(codes, floats, static_cast<std::uint32_t>(n), &one);
            }
        } else if (node.op == kOpConv2d) {
            infr_tensor in_t{};
            infr_tensor w_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err) ||
                !detail::bind(blob, arena, w_of(node), &w_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            const Slot& w_slot = blob.slots[w_of(node)];
            if (w_slot.rank != 4 || in_t.shape.dims[3] % node.p[3] != 0) {
                *err = where + ": filter rank or groups do not divide the input channels";
                return false;
            }
            infr_conv2d_params params{};
            params.kernel_h = node.p[0];
            params.kernel_w = node.p[0];
            params.dilation_h = node.dil_h;
            params.dilation_w = node.dil_w;
            params.stride_h = node.p[1];
            params.stride_w = node.p[1];
            params.pad_h = node.p[2];
            params.pad_w = node.p[2];
            params.in_channels = in_t.shape.dims[3];
            params.out_channels = w_slot.dims[0];
            params.groups = node.p[3];
            if (w_slot.dims[1] != node.p[0] || w_slot.dims[2] != node.p[0] ||
                w_slot.dims[3] != params.in_channels / params.groups) {
                *err = where + ": filter dims are not [oc, kernel, kernel, in/groups]";
                return false;
            }
            infr_shape derived{};
            status = infr_conv2d_output_shape(&params, &in_t.shape, &derived);
            if (status != INFR_OK) {
                *err = where + ": infr_conv2d_output_shape: " + infr_status_str(status);
                return false;
            }
            if (!detail::same_dims(out_slot, derived)) {
                *err = where + ": declared output dims disagree with the convolution geometry";
                return false;
            }
            const float* bias = b_of(node) == kNoSlot ? nullptr : detail::slot_const(blob, b_of(node));
            status = infr_conv2d_f32(&in_t, &w_t, bias, &params, &out_t, workspace);
        } else if (node.op == kOpMaxPool2d) {
            infr_tensor in_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            infr_pool_params params{};
            params.kernel_h = node.p[0];
            params.kernel_w = node.p[0];
            params.dilation_h = node.dil_h;
            params.dilation_w = node.dil_w;
            params.stride_h = node.p[1];
            params.stride_w = node.p[1];
            params.pad_h = node.p[2];
            params.pad_w = node.p[2];
            params.channels = in_t.shape.dims[3];
            infr_shape derived{};
            status = infr_max_pool2d_output_shape(&params, &in_t.shape, &derived);
            if (status != INFR_OK) {
                *err = where + ": infr_max_pool2d_output_shape: " + infr_status_str(status);
                return false;
            }
            if (!detail::same_dims(out_slot, derived)) {
                *err = where + ": declared output dims disagree with the pooling geometry";
                return false;
            }
            status = infr_max_pool2d_f32(&in_t, &params, &out_t, workspace);
        } else if (node.op == kOpMeanHw) {
            infr_tensor in_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            status = infr_mean_hw_f32(&in_t, &out_t, workspace);
        } else if (node.op == kOpFc) {
            infr_tensor in_t{};
            infr_tensor w_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err) ||
                !detail::bind(blob, arena, w_of(node), &w_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            const Slot& w_slot = blob.slots[w_of(node)];
            /* Several **rows** per node, because a decoder's projections are `[tokens, in]` and the
             * per-row spelling needs one node and one slot per token per projection -- a two-layer
             * model at six tokens would carry a hundred and twenty of each. `rows` is derived from
             * the operands the caller declared, so a single-row node is the `rows == 1` case and
             * every blob written before this line keeps decoding to the same graph.
             *
             * 一个节点处理**多行**：解码器的投影是 `[tokens, in]`，而逐行写法要为每个词、每个投影各
             * 备一个节点和一个槽——六词两层模型会各带一百多个。`rows` 由调用方声明的那两个操作数推出，
             * 所以单行节点就是 `rows == 1` 的情形，而这一行之前写下的每个 blob 仍解码成同一张图。 */
            const std::size_t in_floats = detail::slot_floats(blob.slots[in_of(node)]);
            const std::size_t out_floats = detail::slot_floats(blob.slots[out_of(node)]);
            if (w_slot.rank != 2 || w_slot.dims[1] == 0U || in_floats % w_slot.dims[1] != 0U ||
                (in_floats / w_slot.dims[1]) * w_slot.dims[0] != out_floats) {
                *err = where + ": fc weight is not [out, in] or its input/output extent disagrees";
                return false;
            }
            const std::size_t rows = in_floats / w_slot.dims[1];
            const infr_kernel_desc* fc = infr_kernel_find("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
            if (fc == nullptr) {
                *err = where + ": the fc kernel is not registered";
                return false;
            }
            float* out_data = detail::slot_data(blob, arena, out_of(node));
            const float* in_data = detail::slot_data(blob, arena, in_of(node));
            /* `slot_data`, not `slot_const`: a weight the graph **dequantises** is a runtime slot,
             * and `slot_const` answers `nullptr` for one of those -- which reaches the kernel as a
             * missing operand and comes back `INFR_ERR_INVALID_ARGUMENT`, looking like a bad
             * shape rather than a bad pointer. The q8 fixture is the first graph whose weights are
             * not all in the constant image.
             *
             * 用 `slot_data` 而不是 `slot_const`：被图**反量化**出来的权重是运行期槽，而
             * `slot_const` 对这种槽回答 `nullptr`——它以"缺少操作数"的形式送到内核，返回
             * `INFR_ERR_INVALID_ARGUMENT`，看起来像形状不对而不是指针不对。q8 夹具是第一张权重
             * 不全在常量映像里的图。 */
            const float* w_data = detail::slot_data(blob, arena, w_of(node));
            const float* b_data =
                b_of(node) == kNoSlot ? nullptr : detail::slot_data(blob, arena, b_of(node));
            for (std::size_t row = 0U; row < rows; ++row) {
                const float* row_in = in_data + (row * w_slot.dims[1]);
                float* row_out = out_data + (row * w_slot.dims[0]);
                for (std::uint32_t oc = 0; oc < w_slot.dims[0]; ++oc) {
                    float acc = 0.0F;
                    const void* dot_inputs[2] = {row_in, w_data + (static_cast<std::size_t>(oc) * w_slot.dims[1])};
                    void* dot_output[1] = {&acc};
                    const infr_status dot = fc->fn(dot_inputs, dot_output, w_slot.dims[1], nullptr);
                    if (dot != INFR_OK) {
                        *err = where + ": fc kernel failed: " + infr_status_str(dot);
                        return false;
                    }
                    row_out[oc] = acc + (b_data == nullptr ? 0.0F : b_data[oc]);
                }
            }
        } else if (node.op == kOpSlice) {
            infr_tensor in_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            infr_slice_params params{};
            params.axis_count = 1U;
            params.axis[0] = node.p[0];
            params.start[0] = static_cast<std::int64_t>(node.p[1]);
            params.end[0] = node.p[2] == kSliceToEnd ? std::numeric_limits<std::int64_t>::max()
                                                     : static_cast<std::int64_t>(node.p[2]);
            params.step[0] = node.p[3] == 0U ? 1 : static_cast<std::int64_t>(node.p[3]);
            infr_shape derived{};
            status = infr_slice_output_shape(&in_t.shape, &params, &derived);
            if (status != INFR_OK) {
                *err = where + ": infr_slice_output_shape: " + infr_status_str(status);
                return false;
            }
            if (!detail::same_dims(out_slot, derived)) {
                *err = where + ": declared output dims disagree with the slice geometry";
                return false;
            }
            status = infr_slice_f32(&in_t, &params, &out_t, workspace);
        } else if (node.op == kOpTranspose) {
            infr_tensor in_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            infr_transpose_params params{};
            params.rank = node.p[0];
            if (params.rank > 4U) {
                *err = where + ": transpose rank above four is not in the node vocabulary";
                return false;
            }
            for (std::uint32_t a = 0U; a < params.rank; ++a) {
                params.perm[a] = perm_of(node.p[1], a);
            }
            infr_shape derived{};
            status = infr_transpose_output_shape(&in_t.shape, &params, &derived);
            if (status != INFR_OK) {
                *err = where + ": infr_transpose_output_shape: " + infr_status_str(status);
                return false;
            }
            if (!detail::same_dims(out_slot, derived)) {
                *err = where + ": declared output dims disagree with the permutation";
                return false;
            }
            status = infr_transpose_f32(&in_t, &params, &out_t, workspace);
        } else if (node.op == kOpConcat) {
            infr_tensor a_t{};
            infr_tensor b_t{};
            if (!detail::bind(blob, arena, in_of(node), &a_t, err) ||
                !detail::bind(blob, arena, w_of(node), &b_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            const infr_tensor* inputs[2] = {&a_t, &b_t};
            infr_concat_params params{};
            params.axis = node.p[0];
            params.input_count = 2U;
            infr_shape derived{};
            status = infr_concat_output_shape(inputs, &params, &derived);
            if (status != INFR_OK) {
                *err = where + ": infr_concat_output_shape: " + infr_status_str(status);
                return false;
            }
            if (!detail::same_dims(out_slot, derived)) {
                *err = where + ": declared output dims disagree with the concatenation";
                return false;
            }
            status = infr_concat_f32(inputs, &params, &out_t, workspace);
        } else if (node.op == kOpResize) {
            infr_tensor in_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            infr_resize_params params{};
            params.rank = in_t.shape.rank;
            for (std::uint32_t a = 0U; a < params.rank; ++a) {
                params.out_dims[a] = static_cast<std::int64_t>(dim_of(node.p[1], a));
            }
            if (node.p[0] != 0U) {
                *err = where + ": resize mode " + std::to_string(node.p[0]) +
                       " is not in the node vocabulary (nearest only)";
                return false;
            }
            params.mode = INFR_RESIZE_NEAREST;
            infr_shape derived{};
            status = infr_resize_output_shape(&in_t.shape, &params, &derived);
            if (status != INFR_OK) {
                *err = where + ": infr_resize_output_shape: " + infr_status_str(status);
                return false;
            }
            if (!detail::same_dims(out_slot, derived)) {
                *err = where + ": declared output dims disagree with the resize";
                return false;
            }
            status = infr_resize_f32(&in_t, &params, &out_t);
        } else if (node.op == kOpPad) {
            /* `p[a] = before << 16 | after`, the packing `blobfmt` states next to the code. */
            infr_tensor in_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            if (in_t.shape.rank > 4U) {
                *err = where + ": pad carries four packed words, so rank <= 4";
                return false;
            }
            infr_pad_params params{};
            params.rank = in_t.shape.rank;
            for (std::uint32_t axis = 0; axis < params.rank; ++axis) {
                params.before[axis] = node.p[axis] >> 16;
                params.after[axis] = node.p[axis] & 0xFFFFU;
            }
            status = infr_pad_f32(&in_t, &params, &out_t);
        } else if (node.op == kOpSoftmax) {
            infr_tensor in_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            infr_softmax_params params{};
            params.axis = node.p[0];
            status = infr_softmax_f32(&in_t, &params, &out_t, workspace);
        } else if (node.op == kOpLayerNorm) {
            /* `w`/`b` are the second and third operands, which is where a v2/v3 record has always
             * kept a weight and a bias -- this arm simply never asked for them, so a node that
             * named them was decoded as a bare normalisation. A node that names neither keeps
             * that behaviour exactly (nullptr, nullptr), so every blob written before this line
             * means what it meant then; a node that names one gets it bound, because the operator
             * takes an optional scale and an optional bias independently.
             *
             * `w`/`b` 是第二、第三个操作数——v2/v3 记录一直把权重与偏置放在那里，只是这个分支从没
             * 去取，于是点名了它们的节点被解码成了裸归一化。两个都不点名的节点行为逐字不变
             *（nullptr、nullptr），所以这一行之前写下的每个 blob 含义都不变；点名了的上一个就被
             * 绑定，因为算子对 scale 与 bias 是各自可选的。 */
            infr_tensor in_t{};
            infr_tensor scale_t{};
            infr_tensor bias_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            const infr_tensor* scale = nullptr;
            const infr_tensor* bias = nullptr;
            if (w_of(node) != kNoSlot) {
                if (!detail::bind(blob, arena, w_of(node), &scale_t, err)) {
                    *err = where + ": " + *err;
                    return false;
                }
                scale = &scale_t;
            }
            if (b_of(node) != kNoSlot) {
                if (!detail::bind(blob, arena, b_of(node), &bias_t, err)) {
                    *err = where + ": " + *err;
                    return false;
                }
                bias = &bias_t;
            }
            infr_layer_norm_params params{};
            params.axis = node.p[0];
            std::memcpy(&params.epsilon, &node.p[1], sizeof(params.epsilon));
            status = infr_layer_norm_f32(&in_t, scale, bias, &params, &out_t);
        } else if (detail::binary_kernel_name(node.op) != nullptr) {
            /* A binary node reuses the two slot references a weightful node already has:
             * `in_slot` and `w_slot` are the operands, `b_slot` stays empty. The slot table
             * keeps working because a runtime slot carries no payload either way. `add` and
             * `mul` differ only in which registered kernel they call. */
            infr_tensor a_t{};
            infr_tensor b_t{};
            if (!detail::bind(blob, arena, in_of(node), &a_t, err) ||
                !detail::bind(blob, arena, w_of(node), &b_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            const std::size_t count = detail::slot_floats(out_slot);
            /* `p[0] == 1`: the right operand is one factor per output channel, not a tensor
             * of the same shape. MobileNet's squeeze-and-excite gate is this shape (a
             * 1x1xC vector times an HxWxC map); spelling it as a full-size constant would
             * cost 1.7 MB of weights to say 96 numbers.
             *
             * The map is NHWC, so the elements sharing a factor are `pixel * C + c` for a
             * fixed `c` -- **C apart**, not adjacent. `scale` multiplies one contiguous run
             * by one factor, so calling it once per channel would read channel 0's first
             * element, channel 1's first element, ... as one run: the wrong factors, on any
             * map with more than one pixel. One `mul` per pixel over its C elements is the
             * same arithmetic with the access pattern the layout really has, and needs
             * neither a new claim nor a materialised gate.
             *
             * `p[0] == 1`：右操作数是每个输出通道一个因子，而不是同形状张量。MobileNet 的
             * SE 门就是这个形状；写成整尺寸常量等于花 1.7 MB 权重去表达 96 个数。特征图是
             * NHWC，共享同一因子的元素**相隔 C** 而不是相邻；`scale` 是“一段连续元素乘同一个
             * 因子”，按通道各调一次等于把各通道首元素当成同一通道。改为对一个像素的 C 个
             * 元素调一次 `mul`：算术相同、访问顺序正确，不需新 claim，也不需物化门向量。
             * 旧写法乘错因子这件事见 gaps G-103。 */
            if (node.p[0] == 1) {
                const std::size_t channels = out_slot.dims[3];
                if (channels == 0 || count == 0 || count % channels != 0 ||
                    detail::slot_floats(blob.slots[in_of(node)]) != count ||
                    detail::slot_floats(blob.slots[w_of(node)]) != channels) {
                    *err = where + ": a per-channel gate needs (H,W,C) times (C,)";
                    return false;
                }
                const std::size_t pixels = count / channels;
                const infr_kernel_desc* gate = infr_kernel_find(detail::binary_kernel_name(node.op), INFR_DTYPE_F32,
                                                                INFR_QUANT_NONE, INFR_TIER_SCALAR);
                if (gate == nullptr) {
                    *err = where + ": the " + detail::binary_kernel_name(node.op) + " kernel is not registered";
                    return false;
                }
                float* out_data = detail::slot_data(blob, arena, out_of(node));
                const float* in_data = detail::slot_data(blob, arena, in_of(node));
                const float* factors = detail::slot_data(blob, arena, w_of(node));
                status = INFR_OK;
                for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
                    const void* gate_in[2] = {in_data + (pixel * channels), factors};
                    void* gate_out[1] = {out_data + (pixel * channels)};
                    status = gate->fn(gate_in, gate_out, static_cast<std::uint32_t>(channels), nullptr);
                    if (status != INFR_OK) {
                        break;
                    }
                }
                if (status != INFR_OK) {
                    *err = where + ": mul (per-channel gate) failed: " + infr_status_str(status);
                    return false;
                }
                if (node.act != 0) {
                    const infr_act_f32_fn act = infr_activation_f32(static_cast<infr_activation>(node.act));
                    if (act == nullptr) {
                        *err = where + ": activation " + std::to_string(node.act) + " is not implemented";
                        return false;
                    }
                    act(out_data, out_data, static_cast<std::uint32_t>(count));
                }
                continue;
            }
            if (detail::slot_floats(blob.slots[in_of(node)]) != count ||
                detail::slot_floats(blob.slots[w_of(node)]) != count) {
                *err = where + ": binary operands disagree with the output extent";
                return false;
            }
            const char* kernel = detail::binary_kernel_name(node.op);
            const infr_kernel_desc* binary =
                infr_kernel_find(kernel, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
            if (binary == nullptr) {
                *err = where + ": the " + kernel + " kernel is not registered";
                return false;
            }
            const void* operands[2] = {detail::slot_data(blob, arena, in_of(node)),
                                       detail::slot_data(blob, arena, w_of(node))};
            void* product[1] = {detail::slot_data(blob, arena, out_of(node))};
            status = binary->fn(operands, product, static_cast<std::uint32_t>(count), nullptr);
        } else if (node.op == kOpLstm) {
            // ONNX `LSTM` at `seq_length == 1`. The input order is positional, so the two optional
            // operands come last: `[x, h, c, W, R]`, then `B`, then `P`. `w_of`/`b_of` do not apply
            // here -- ONNX's `B` is the fourth operand, not the second.
            //
            // ONNX 的 `LSTM` 在 `seq_length == 1`。输入按下标定位，所以两个可选操作数排在最后：
            // `[x, h, c, W, R]`，然后 `B`，然后 `P`。`w_of`/`b_of` 在这里不适用——ONNX 的 `B` 是
            // 第四个操作数，不是第二个。
            infr_lstm_params params{};
            infr_tensor x_t;
            infr_tensor h_t;
            infr_tensor c_t;
            infr_tensor w_t;
            infr_tensor r_t;
            infr_tensor b_t;
            infr_tensor p_t;
            infr_tensor h_next;
            infr_tensor c_next;
            const infr_tensor* optional_b = nullptr;
            const infr_tensor* optional_p = nullptr;
            if (node.in_count < 5 || node.in_count > 7 || node.out_count != 2) {
                *err = where + ": an LSTM node takes 5..7 inputs and exactly 2 outputs";
                return false;
            }
            if (!detail::bind(blob, arena, node.refs[0], &x_t, err) ||
                !detail::bind(blob, arena, node.refs[1], &h_t, err) ||
                !detail::bind(blob, arena, node.refs[2], &c_t, err) ||
                !detail::bind(blob, arena, node.refs[3], &w_t, err) ||
                !detail::bind(blob, arena, node.refs[4], &r_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            if (node.in_count > 5) {
                if (!detail::bind(blob, arena, node.refs[5], &b_t, err)) {
                    *err = where + ": " + *err;
                    return false;
                }
                optional_b = &b_t;
            }
            if (node.in_count > 6) {
                if (!detail::bind(blob, arena, node.refs[6], &p_t, err)) {
                    *err = where + ": " + *err;
                    return false;
                }
                optional_p = &p_t;
            }
            if (!detail::bind(blob, arena, node.refs[node.in_count + 0], &h_next, err) ||
                !detail::bind(blob, arena, node.refs[node.in_count + 1], &c_next, err)) {
                *err = where + ": " + *err;
                return false;
            }
            params.hidden = node.p[0];
            params.dirs = node.p[1];
            const std::uint32_t clip_bits = node.p[2];
            float clip = 0.0F;
            static_assert(sizeof clip == sizeof clip_bits, "fp32 and uint32 are the same width");
            std::memcpy(&clip, &clip_bits, sizeof clip);
            params.clip = clip;
            status = infr_lstm_f32(&x_t, &w_t, &r_t, optional_b, &h_t, &c_t, optional_p, &params, &h_next, &c_next,
                                   workspace);
        } else if (node.op == kOpSvdf) {
            infr_tensor in_t{};
            infr_tensor feature_t{};
            infr_tensor time_t{};
            infr_tensor state_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err) ||
                !detail::bind(blob, arena, w_of(node), &feature_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            /* The variadic spelling carries the rest positionally: `[input, weights_feature,
             * weights_time, bias?, state]`. The last one is always the state.
             *
             * 变长写法把其余操作数按位置携带：`[输入, 特征权重, 时间权重, 偏置?, 状态]`。最后一个永远是
             * 状态。 */
            const std::uint32_t state_ref = node.refs[node.in_count - 1];
            const bool has_bias = node.in_count == 5;
            if (node.in_count < 4 || node.in_count > 5 || !detail::bind(blob, arena, node.refs[2], &time_t, err) ||
                !detail::bind(blob, arena, state_ref, &state_t, err)) {
                *err = where + ": an SVDF node takes [input, feature, time, bias?, state]";
                return false;
            }
            if (state_ref < static_cast<std::uint32_t>(blob.slots.size()) && blob.slots[state_ref].byte_len != 0) {
                *err = where + ": the SVDF state is a constant slot; the operator writes to it and "
                               "flash does not take writes";
                return false;
            }
            infr_svdf_params params{};
            params.num_filters = node.p[0];
            params.num_units = node.p[1];
            params.memory_size = node.p[2];
            const float* bias = nullptr;
            if (has_bias) {
                infr_tensor b_t{};
                if (!detail::bind(blob, arena, node.refs[3], &b_t, err)) {
                    *err = where + ": " + *err;
                    return false;
                }
                bias = static_cast<const float*>(b_t.data);
            }
            infr_status status = infr_svdf_f32(&in_t, &feature_t, &time_t, bias, &state_t, &params, &out_t, workspace);
            if (status != INFR_OK) {
                *err = where + ": infr_svdf_f32: " + infr_status_str(status);
                return false;
            }
        } else if (node.op == kOpTransposeConv) {
            infr_tensor in_t{};
            infr_tensor w_t{};
            if (!detail::bind(blob, arena, in_of(node), &in_t, err) ||
                !detail::bind(blob, arena, w_of(node), &w_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            const Slot& w_slot = blob.slots[w_of(node)];
            if (in_t.shape.rank != 4 || w_slot.rank != 4) {
                *err = where + ": a transpose convolution is a rank-four operator on both sides";
                return false;
            }
            infr_conv_transpose_params params{};
            params.kernel_h = node.p[0] >> 16;
            params.kernel_w = node.p[0] & 0xFFFFU;
            params.stride_h = node.p[1] >> 16;
            params.stride_w = node.p[1] & 0xFFFFU;
            params.pad_top = node.p[2] >> 16;
            params.pad_bottom = node.p[2] & 0xFFFFU;
            params.pad_left = node.p[3] >> 16;
            params.pad_right = node.p[3] & 0xFFFFU;
            params.in_channels = in_t.shape.dims[3];
            params.out_channels = w_slot.dims[0];
            if (w_slot.dims[1] != params.kernel_h || w_slot.dims[2] != params.kernel_w ||
                w_slot.dims[3] != params.in_channels) {
                *err = where + ": filter dims are not [oc, kernel_h, kernel_w, in]";
                return false;
            }
            infr_shape derived{};
            infr_status status = infr_conv_transpose_output_shape(&params, &in_t.shape, &derived);
            if (status != INFR_OK) {
                *err = where + ": infr_conv_transpose_output_shape: " + infr_status_str(status);
                return false;
            }
            if (!detail::same_dims(out_slot, derived)) {
                *err = where + ": declared output dims disagree with the transpose geometry";
                return false;
            }
            const float* bias = nullptr;
            if (node.in_count > 2) {
                infr_tensor b_t{};
                if (!detail::bind(blob, arena, node.refs[2], &b_t, err)) {
                    *err = where + ": " + *err;
                    return false;
                }
                bias = static_cast<const float*>(b_t.data);
            }
            status = infr_conv_transpose_f32(&in_t, &w_t, bias, &params, &out_t, workspace);
        } else if (node.op == kOpLstmFused) {
            // The operator's own input order, position for position: activation, four input
            // matrices (`i, f, c, o`), four recurrent matrices, four biases, two states, and then
            // the single output. The arm binds them by position rather than by name because the
            // blob has no names -- and because a permuted gate would run happily.
            //
            // 该算子自己的输入顺序，逐位置：激活、四个输入矩阵（`i, f, c, o`）、四个循环矩阵、四个
            // 偏置、两个状态，然后那一个输出。本分支按位置而不是名字绑定，因为 blob 里没有名字——
            // 也因为门序错了照样能跑。
            infr_lstm_fused_params params{};
            infr_lstm_fused_weights weights{};
            infr_tensor slots_t[15];
            infr_tensor out_t;
            if (node.in_count != 15 || node.out_count != 1) {
                *err = where + ": a fused LSTM node takes 15 inputs and exactly 1 output";
                return false;
            }
            for (std::uint8_t k = 0; k < 15; ++k) {
                if (!detail::bind(blob, arena, node.refs[k], &slots_t[k], err)) {
                    *err = where + ": " + *err;
                    return false;
                }
            }
            if (!detail::bind(blob, arena, node.refs[15], &out_t, err)) {
                *err = where + ": " + *err;
                return false;
            }
            weights.input_to_input = &slots_t[1];
            weights.input_to_forget = &slots_t[2];
            weights.input_to_cell = &slots_t[3];
            weights.input_to_output = &slots_t[4];
            weights.recurrent_to_input = &slots_t[5];
            weights.recurrent_to_forget = &slots_t[6];
            weights.recurrent_to_cell = &slots_t[7];
            weights.recurrent_to_output = &slots_t[8];
            weights.input_gate_bias = &slots_t[9];
            weights.forget_gate_bias = &slots_t[10];
            weights.cell_gate_bias = &slots_t[11];
            weights.output_gate_bias = &slots_t[12];
            params.timesteps = node.p[0];
            params.input_size = node.p[1];
            params.hidden_size = node.p[2];
            status = infr_lstm_fused_f32(&slots_t[0], &slots_t[13], &slots_t[14], &weights, &params, &out_t, workspace);
        } else if (node.op == kOpAttention) {
            infr_tensor q_t{};
            infr_tensor k_t{};
            infr_tensor v_t{};
            if (node.in_count != 3 || node.out_count != 1 || !detail::bind(blob, arena, node.refs[0], &q_t, err) ||
                !detail::bind(blob, arena, node.refs[1], &k_t, err) ||
                !detail::bind(blob, arena, node.refs[2], &v_t, err)) {
                *err = where + ": " +
                       (node.in_count != 3 || node.out_count != 1
                            ? "an attention node takes [query, key, value] and one output"
                            : *err);
                return false;
            }
            infr_attention_params params{};
            params.heads = node.p[0];
            /* The scale is a float, so it travels as its bit pattern -- the same way `lstm` carries
             * its clip. A blob parameter is four bytes and a float is four bytes; spelling the
             * conversion out at the two places that read it is cheaper than a second field.
             *
             * 缩放是 float，所以以位模式旅行——与 `lstm` 携带 clip 相同。blob 参数是四个字节，float
             * 也是四个字节；在读取它的两处把转换写出来，比多一个字段便宜。 */
            static_assert(sizeof params.scale == sizeof node.p[1], "fp32 and uint32 are the same width");
            std::memcpy(&params.scale, &node.p[1], sizeof params.scale);
            params.causal = static_cast<std::uint8_t>(node.p[2]);
            status = infr_attention_f32(&q_t, &k_t, &v_t, &params, &out_t, workspace);
        } else if (node.op == kOpAttentionCache) {
            infr_tensor q_t{};
            infr_tensor k_t{};
            infr_tensor v_t{};
            infr_tensor k_cache_t{};
            infr_tensor v_cache_t{};
            if (node.in_count != 5 || node.out_count != 1 || !detail::bind(blob, arena, node.refs[0], &q_t, err) ||
                !detail::bind(blob, arena, node.refs[1], &k_t, err) ||
                !detail::bind(blob, arena, node.refs[2], &v_t, err) ||
                !detail::bind(blob, arena, node.refs[3], &k_cache_t, err) ||
                !detail::bind(blob, arena, node.refs[4], &v_cache_t, err)) {
                *err = where + ": " +
                       (node.in_count != 5 || node.out_count != 1
                            ? "a cache-attention node takes [q, k, v, k_cache, v_cache] and one output"
                            : *err);
                return false;
            }
            /* A constant cache would be a write into the blob's own bytes, which flash does not take;
             * a cache the *caller* supplies would be a place the caller can forget to keep. Both are
             * refused for the same reason the SVDF state is: the graph owns it.
             *
             * 常量缓存意味着往 blob 自己的字节里写，而 flash 不接受写入；由**调用方**提供的缓存则是
             * 调用方可以忘记保存的地方。两者被拒绝的理由与 SVDF 的状态相同：它由图持有。 */
            for (const std::uint32_t ref : {node.refs[3], node.refs[4]}) {
                if (ref >= static_cast<std::uint32_t>(blob.slots.size()) || blob.slots[ref].byte_len != 0) {
                    *err = where + ": a key/value cache must be a persistent runtime slot, not a constant";
                    return false;
                }
            }
            infr_attention_cache_params params{};
            params.heads = node.p[0];
            params.position = node.p[1];
            static_assert(sizeof params.scale == sizeof node.p[2], "fp32 and uint32 are the same width");
            std::memcpy(&params.scale, &node.p[2], sizeof params.scale);
            status = infr_attention_cache_f32(&q_t, &k_t, &v_t, &k_cache_t, &v_cache_t, &params, &out_t, workspace);
        } else if (node.op == kOpEmbedding) {
            infr_tensor table_t{};
            infr_tensor out_e{};
            /* The output sits at the reference **after** the two inputs, as in every arm here; writing
             * `refs[1]` would bind the index list as the result.
             *
             * 输出在两个输入**之后**的那个引用上，这里每个分支都是如此；写成 `refs[1]` 会把下标表当成
             * 结果绑上去。 */
            if (node.in_count != 2 || node.out_count != 1 || !detail::bind(blob, arena, node.refs[0], &table_t, err) ||
                !detail::bind(blob, arena, node.refs[2], &out_e, err)) {
                *err = where + ": an embedding node takes [table, indices] and one output";
                return false;
            }
            /* The indices are the one operand that is not a tensor: an int32 constant the reader
             * hands over as an index list, which is why `bind` refuses int32 slots everywhere else.
             *
             * 下标是唯一不是张量的操作数：一个由读取器直接当索引表交出去的 int32 常量——这也是
             * `bind` 在别处一律拒绝 int32 槽的原因。 */
            const Slot& index_slot = blob.slots[node.refs[1]];
            if (index_slot.dtype != kDtypeI32 || index_slot.byte_len == 0U) {
                *err = where + ": embedding indices must be an int32 constant";
                return false;
            }
            infr_embedding_params params{};
            params.tokens = node.p[0];
            status = infr_embedding_f32(&table_t,
                                        reinterpret_cast<const std::int32_t*>(blob.bytes.data() + index_slot.payload),
                                        &params, &out_e);
        } else if (node.op == kOpRmsNorm) {
            infr_tensor x_t{};
            infr_tensor w_t{};
            if (node.in_count != 2 || node.out_count != 1 || !detail::bind(blob, arena, node.refs[0], &x_t, err) ||
                !detail::bind(blob, arena, node.refs[1], &w_t, err)) {
                *err = where + ": an rms_norm node takes [x, weight] and one output";
                return false;
            }
            infr_rms_norm_params params{};
            static_assert(sizeof params.epsilon == sizeof node.p[0], "fp32 and uint32 are the same width");
            std::memcpy(&params.epsilon, &node.p[0], sizeof params.epsilon);
            status = infr_rms_norm_f32(&x_t, &w_t, &params, &out_t, workspace);
        } else if (node.op == kOpRope) {
            infr_tensor x_t{};
            infr_tensor cos_t{};
            infr_tensor sin_t{};
            if (node.in_count != 3 || node.out_count != 1 || !detail::bind(blob, arena, node.refs[0], &x_t, err) ||
                !detail::bind(blob, arena, node.refs[1], &cos_t, err) ||
                !detail::bind(blob, arena, node.refs[2], &sin_t, err)) {
                *err = where + ": a rope node takes [x, cos, sin] and one output";
                return false;
            }
            infr_rope_params params{};
            params.positions = node.p[0];
            params.start = node.p[1];
            status = infr_rope_f32(&x_t, &cos_t, &sin_t, &params, &out_t, workspace);
        } else if (node.op == kOpMatmul) {
            /* `inputs = [a, b]`, `outputs = [out]`, `p[0]` is `transpose_b`. Both operands are
             * tensors — neither is an index or a static weight — which is the whole difference
             * between this node and `fc`.
             *
             * `inputs = [a, b]`、`outputs = [out]`、`p[0]` 是 `transpose_b`。两个操作数都是张量
             * ——都不是下标、也不是静态权重——这就是本节点与 `fc` 的全部差别。 */
            infr_tensor a_t{};
            infr_tensor b_t{};
            if (node.in_count != 2 || node.out_count != 1 || !detail::bind(blob, arena, node.refs[0], &a_t, err) ||
                !detail::bind(blob, arena, node.refs[1], &b_t, err)) {
                *err = where + ": a matmul node takes [a, b] and one output";
                return false;
            }
            infr_matmul_params params{};
            params.transpose_b = node.p[3];
            params.m = node.p[0];
            params.k = node.p[1];
            params.n = node.p[2];
            status = infr_matmul_f32(&a_t, &b_t, &params, &out_t, workspace);
        } else {
            *err = where + ": unknown op " + std::to_string(node.op);
            return false;
        }

        if (status != INFR_OK) {
            *err = where + ": operator failed: " + infr_status_str(status);
            return false;
        }
        if (node.act != 0) {
            const infr_act_f32_fn act = infr_activation_f32(static_cast<infr_activation>(node.act));
            if (act == nullptr) {
                *err = where + ": activation " + std::to_string(node.act) + " is not implemented";
                return false;
            }
            float* out_data = detail::slot_data(blob, arena, out_of(node));
            act(out_data, out_data, static_cast<std::uint32_t>(detail::slot_floats(out_slot)));
        }
    }
    return true;
}


// ---------------------------------------------------------------------------------------------
// The v3 int8 path, deliberately a **separate** reader rather than a branch inside `parse()`.
//
// The fp32 executor above accounts for the arena in floats -- every slot offset, every buffer
// size, the whole placement pass. A v3 blob's arena is bytes, because an int8 slot is one byte
// per element, so folding the two together would mean either converting every float offset or
// pretending bytes are floats. Neither is worth it for a subset that has one operator: this
// reader accepts input -> conv2d -> output, refuses anything else by name, and leaves the fp32
// path byte-for-byte unchanged.
//
// v3 的 int8 路径**单独一个读取器**，而不是在 `parse()` 里加分支：上面的 fp32 执行器整个 arena
// 记账都按 float——每个槽偏移、每个缓冲区尺寸、整趟布局。而 v3 blob 的 arena 是字节，因为 int8
// 槽每元素一字节。合在一起意味着要么换算每个 float 偏移，要么把字节当浮点。对一个只有一种算子的
// 子集，两者都不值得：本读取器只接 input -> conv2d -> output，其它一律按名拒绝，fp32 路径逐字节
// 不变。
// ---------------------------------------------------------------------------------------------

struct I8Slot {
    std::string name;
    std::uint32_t dtype = 0;
    std::uint32_t rank = 0;
    std::uint32_t dims[4] = {0, 0, 0, 0};
    std::uint32_t byte_len = 0;
    std::size_t payload = 0;
    std::uint8_t quant_kind = 0;
    float scale = 0.0F;
    std::int32_t zero_point = 0;
    std::size_t scales_at = 0;
    std::uint32_t scale_count = 0;
};

// The int8 reader is v3-only, so it keeps the fixed four-name node record instead of borrowing the
// variadic one: `parse_i8` refuses anything but `input -> conv2d -> output`, and a struct it shares
// with the fp32 path would have to grow whenever that path does.
//
// int8 读取器只认 v3，所以它保留固定的四字段节点记录，而不是借用变长那份：`parse_i8` 只接
// `input -> conv2d -> output`，而与 fp32 路径共用一个 struct 意味着 fp32 一改它就要跟着长。
struct I8Node {
    std::uint8_t op = 0;
    std::uint8_t act = 0;
    std::uint32_t in_slot = kNoSlot;
    std::uint32_t out_slot = kNoSlot;
    std::uint32_t w_slot = kNoSlot;
    std::uint32_t b_slot = kNoSlot;
    std::uint32_t p[4] = {0, 0, 0, 0};
};

struct I8Blob {
    std::vector<I8Node> nodes;
    std::vector<I8Slot> slots;
    std::vector<unsigned char> bytes;
};

namespace detail {

inline bool parse_i8(std::vector<unsigned char> bytes, I8Blob* out, std::string* err) {
    static const char kMagic[8] = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};
    if (bytes.size() < 24 || std::memcmp(bytes.data(), kMagic, sizeof kMagic) != 0) {
        *err = "not an INFRKAT blob";
        return false;
    }
    const std::uint32_t version = read_u32(bytes.data() + 8);
    if (version != 3) {
        // The v2 reader says the same thing in the other direction, which is what makes "the old
        // runtime refuses a new blob by name" checkable instead of assumed.
        *err = "this reader is v3; blob version is " + std::to_string(version);
        return false;
    }
    const std::uint32_t node_count = read_u32(bytes.data() + 12);
    const std::uint32_t slot_count = read_u32(bytes.data() + 16);
    if (read_u32(bytes.data() + 20) != 0) {
        *err = "header reserved field is not zero";
        return false;
    }
    std::size_t offset = 24;
    if (bytes.size() < offset + (static_cast<std::size_t>(node_count) * 36U)) {
        *err = "node table runs past the end of the blob";
        return false;
    }
    out->nodes.resize(node_count);
    for (std::uint32_t i = 0; i < node_count; ++i) {
        const unsigned char* p = bytes.data() + offset;
        I8Node& node = out->nodes[i];
        node.op = p[0];
        node.act = p[1];
        node.in_slot = read_u32(p + 4);
        node.out_slot = read_u32(p + 8);
        node.w_slot = read_u32(p + 12);
        node.b_slot = read_u32(p + 16);
        for (std::uint32_t k = 0; k < 4; ++k) {
            node.p[k] = read_u32(p + 20 + (4U * k));
        }
        offset += 36;
    }
    constexpr std::size_t kSlotHeader = 60;
    out->slots.resize(slot_count);
    for (std::uint32_t i = 0; i < slot_count; ++i) {
        if (bytes.size() < offset + kSlotHeader) {
            *err = "slot " + std::to_string(i) + " header runs past the end of the blob";
            return false;
        }
        const unsigned char* p = bytes.data() + offset;
        I8Slot& slot = out->slots[i];
        slot.name.assign(reinterpret_cast<const char*>(p));
        slot.dtype = read_u32(p + 16);
        slot.rank = read_u32(p + 20);
        for (std::uint32_t axis = 0; axis < 4; ++axis) {
            slot.dims[axis] = read_u32(p + 24 + (4U * axis));
        }
        slot.byte_len = read_u32(p + 40);
        slot.quant_kind = p[44];
        float scale = 0.0F;
        std::int32_t zero_point = 0;
        std::memcpy(&scale, p + 48, sizeof scale);
        std::memcpy(&zero_point, p + 52, sizeof zero_point);
        slot.scale = scale;
        slot.zero_point = zero_point;
        slot.scale_count = read_u32(p + 56);
        offset += kSlotHeader;
        slot.payload = offset;
        if (bytes.size() < offset + slot.byte_len) {
            *err = "slot " + slot.name + " payload runs past the end of the blob";
            return false;
        }
        offset += slot.byte_len;
        slot.scales_at = offset;
        if (bytes.size() < offset + (static_cast<std::size_t>(slot.scale_count) * 4U)) {
            *err = "slot " + slot.name + " scale table runs past the end of the blob";
            return false;
        }
        offset += static_cast<std::size_t>(slot.scale_count) * 4U;
        if (slot.dtype != kDtypeF32 && slot.dtype != 2U && slot.dtype != 3U) {
            *err = "slot " + slot.name + " has unknown dtype " + std::to_string(slot.dtype);
            return false;
        }
        if (slot.rank > 4) {
            *err = "slot " + slot.name + " rank exceeds 4";
            return false;
        }
    }
    if (offset != bytes.size()) {
        *err = "trailing bytes after the last slot";
        return false;
    }
    out->bytes = std::move(bytes);
    return true;
}

} // namespace detail

/* Bytes per element. The int8 runner never needed this while every slot was one byte wide; a
 * boundary operator is the first four-byte slot to appear in an int8 graph.
 * 每元素字节数。int8 读取器在所有槽都是一字节时不需要它；边界算子是 int8 图里第一个四字节槽。 */
inline std::size_t slot_width(std::uint32_t dtype) { return dtype == kDtypeF32 || dtype == 3U ? 4U : 1U; }

inline std::size_t element_count(const I8Slot& slot) {
    std::size_t total = 1;
    for (std::uint32_t axis = 0; axis < slot.rank; ++axis) {
        total *= slot.dims[axis];
    }
    return total;
}

// A slot's stored parameters become a kernel's resolved ones. The per-channel table is copied into
// the caller's vector because `infr_quant` points at it rather than owning it, and the blob's bytes
// must not be cast away to become a `const float*`.
//
// 槽里存的参数变成内核用的已解析参数。逐通道表拷进调用方的 vector，因为 `infr_quant` 是指向它而
// 不是拥有它，而 blob 的字节不该为变成 `const float*` 而被去掉 const。
inline void apply_quant(const I8Slot& slot, const std::vector<unsigned char>& bytes, std::vector<float>* scales,
                        infr_quant* quant) {
    quant->kind = slot.quant_kind == 2U ? INFR_QUANT_PER_CHANNEL : INFR_QUANT_PER_TENSOR;
    quant->scale = slot.scale;
    quant->zero_point = slot.zero_point;
    quant->requant_multiplier = 0.0F;
    quant->requant_multiplier_q31 = 0;
    quant->requant_shift = 0;
    quant->channel_scales = nullptr;
    if (scales != nullptr && slot.scale_count != 0U) {
        for (std::uint32_t i = 0; i < slot.scale_count; ++i) {
            float value = 0.0F;
            std::memcpy(&value, bytes.data() + slot.scales_at + (4U * i), sizeof value);
            scales->push_back(value);
        }
        quant->channel_scales = scales->data();
    }
}

// The node's activation, in the int8 domain. `RELU` is `max(q, zero_point)` and not a clamp at
// 0: zero is not the int8 zero, the zero point is -- `max(q, 0)` would turn every negative
// dequantised value into `q = 0`, which is a large positive number. The other activations are
// refused by name rather than approximated with this clamp.
//
// 节点的激活，在 int8 域里。`RELU` 是 `max(q, 零点)` 而不是对 0 截断：int8 的零不是 0，是零点——
// `max(q, 0)` 会把每个负的反量化值变成 `q = 0`，那是个很大的正数。其它激活按名字拒绝，而不是拿
// 这个截断去近似。
/* The activation a node carries, applied to what it just wrote.
 *
 * The **library** answers "is there an int8 body for this code" (`infr_activation_i8`); this reader
 * keeps no answer of its own, because a second list is a second thing to be wrong. Until G-359 only
 * `relu` was implemented here and the detector's `silu`/`sigmoid` nodes were emitted as `none`, so
 * the file ran and computed a different network -- a refusal here is what makes that impossible
 * rather than merely unlikely.
 *
 * The quantisation is the **output slot's own record**, which is the contract the int8 bodies state:
 * in and out share one step, so the activation can run in place.
 *
 * 节点自带的激活，作用在它刚写出的结果上。库里回答「这个码有没有 int8 本体」（`infr_activation_i8`），
 * 读取器不保留自己的答案——第二份清单就是第二个会错的东西。G-359 之前这里只实现了 `relu`，而检测器的
 * `silu`/`sigmoid` 节点被发射成 `none`：文件能跑，算的是另一张网络。这里拒绝，才让那件事不可能，而
 * 不只是不常见。
 *
 * 量化就是**输出槽自己的记录**，这正是 int8 本体声明的契约：进出共用一个步长，所以可以就地算。
 */
inline bool apply_i8_activation(std::uint8_t act, std::int8_t* data, std::size_t count, float scale,
                                std::int32_t zero_point, std::string* err) {
    if (act == 0) {
        return true;
    }
    const infr_act_i8_fn body = infr_activation_i8(static_cast<infr_activation>(act));
    if (body == nullptr) {
        *err = "int8 activation " + std::to_string(act) + " has no body in this build";
        return false;
    }
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = scale;
    quant.zero_point = zero_point;
    const infr_status status = body(data, data, static_cast<std::uint32_t>(count), &quant);
    if (status != INFR_OK) {
        *err = std::string("activation: ") + infr_status_str(status);
        return false;
    }
    return true;
}

// Run a v3 blob whose nodes are `input -> conv2d/fc -> ...`, all int8.
//
// `out` receives the output slot's bytes; `out_bytes` must equal its element count. The arena is
// byte-addressed because that is what an int8 slot is, and it only has to hold the output slot:
// the weights and the bias are constants and live in the blob's own image.
//
// 跑一张 v3 blob，节点是 `input -> conv2d/fc -> ...`、全 int8。`out` 收到输出槽的字节，
// `out_bytes` 必须等于它的元素数。arena 按字节寻址，因为 int8 槽就是一字节；它只需要装输出
// 槽——权重与偏置是常量，住在 blob 自己的映像里。
inline bool run_i8(const std::vector<unsigned char>& blob_bytes, const std::int8_t* input, std::size_t input_len,
                   std::int8_t* out, std::size_t out_bytes, std::vector<unsigned char>* arena,
                   infr_workspace* workspace, std::string* err,
                   std::vector<std::size_t>* slot_offsets = nullptr) {
    I8Blob blob;
    if (!detail::parse_i8(blob_bytes, &blob, err)) {
        return false;
    }
    std::uint32_t input_slot_index = kNoSlot;
    std::vector<const I8Node*> ops;
    for (std::size_t i = 0; i < blob.nodes.size(); ++i) {
        const I8Node& node = blob.nodes[i];
        if (node.op == kOpInput) {
            input_slot_index = node.out_slot;
            continue;
        }
        if (node.op == kOpOutput) {
            continue; /* a declaration computes nothing */
        }
        if (node.op != kOpConv2d && node.op != kOpFc && node.op != kOpTransposeConv &&
            node.op != kOpConcat && node.op != kOpMaxPool2d && node.op != kOpSlice &&
            node.op != kOpTranspose && node.op != kOpResize && node.op != kOpAdd && node.op != kOpSub &&
            node.op != kOpSoftmax && node.op != kOpActivation && node.op != kOpPad &&
            node.op != kOpMul && node.op != kOpQuantize && node.op != kOpDequantize) {
            *err = "this reader runs conv2d/fc/transpose_conv plus the byte-moving structural "
                   "operators (concat, max_pool2d, slice); node " +
                   std::to_string(i) + " has op " + std::to_string(node.op);
            return false;
        }
        ops.push_back(&node);
    }
    if (ops.empty() || input_slot_index == kNoSlot) {
        *err = "the graph needs one input node and at least one conv2d, fc or concat node";
        return false;
    }

    // One arena buffer per runtime slot, in node order, with no liveness reuse. Deliberately naive:
    // handing a buffer to a later node while an earlier one still reads it is the classic graph
    // executor bug, and a fixture this small does not pay for the solver.
    //
    // 每个运行期槽一块 arena 缓冲区、按节点顺序、不做存活复用。故意朴素：后一个节点还在读就把缓冲区
    // 复用掉，是图执行器的经典缺陷，而这个尺寸的夹具不为此付代价。
    std::vector<std::size_t> count(blob.slots.size(), 0);
    /* `kNotInArena` is not decoration: a node whose input **is** the graph input reads the caller's
     * buffer directly (`a_data = input` below), so that slot never gets an arena offset. Reporting
     * the default 0 for it claimed the input lived at the first operation's offset, and a reader
     * comparing "slot 0" then compared the input against the first convolution's output -- a sign
     * flip worth 2.0 in the divergence report (G-360).
     *
     * `kNotInArena` 不是装饰：输入就是图输入的节点直接读调用方的缓冲区（下面的 `a_data = input`），
     * 那个槽从不获得 arena 偏移。为它报默认值 0，等于声称输入住在第一个算子的偏移上，于是
     * 「slot 0」的对比其实拿输入比了第一个卷积的输出——分歧报告里那个 2.0 的符号翻转（G-360）。
     */
    std::vector<std::size_t> at(blob.slots.size(), kNotInArena);
    std::vector<bool> placed(blob.slots.size(), false);
    std::size_t arena_need = 0;
    for (const I8Node* node : ops) {
        if (!placed[node->out_slot]) {
            count[node->out_slot] = element_count(blob.slots[node->out_slot]);
            at[node->out_slot] = arena_need;
            placed[node->out_slot] = true;
            /* Byte offsets, not element offsets: this reader never had a float slot before, so
             * one element was one byte and the two were the same number. A boundary operator
             * introduces the first four-byte slot in an int8 graph, and planning in elements
             * would hand it a quarter of the room it needs.
             * 字节偏移而不是元素偏移：本读取器此前没有浮点槽，一元素就是一字节，两个数相等。
             * 边界算子让 int8 图里第一次出现四字节槽，按元素规划只会给它四分之一的房间。 */
            arena_need += count[node->out_slot] * slot_width(blob.slots[node->out_slot].dtype);
        }
    }
    count[input_slot_index] = element_count(blob.slots[input_slot_index]);
    if (count[input_slot_index] != input_len) {
        *err = "input is " + std::to_string(input_len) + " bytes, slot declares " +
               std::to_string(count[input_slot_index]);
        return false;
    }
    /* The arena offsets are the only way to read a slot this function does not return. A detector
     * answers with **two** tensors -- `boxes` and the class map -- and only the last node's slot is
     * copied out, so the comparison against fp32 needs the layout. Exposing it beats teaching every
     * caller to re-derive it.
     *
     * arena 偏移是读取本函数不返回的槽的**唯一**途径。检测器的答案有**两**个张量——`boxes` 与类分数图，
     * 而拷出去的只有最后一个节点的槽，所以与 fp32 的对比需要这个布局。暴露它，好过让每个调用方自己
     * 重推一遍。 */
    if (slot_offsets != nullptr) {
        *slot_offsets = at;
    }
    const std::size_t final_slot = ops.back()->out_slot;
    if (count[final_slot] != out_bytes) {
        *err = "output buffer is " + std::to_string(out_bytes) + " bytes, slot declares " +
               std::to_string(count[final_slot]);
        return false;
    }
    if (arena->size() < arena_need) {
        *err = "arena is " + std::to_string(arena->size()) + " bytes, the plan needs " + std::to_string(arena_need);
        return false;
    }
    /* Bounds first, and by name: a slot reference that is `kNoSlot` or past the table used to be an
     * out-of-range `vector::operator[]` -- a segfault whose only message was "this test crashed". A
     * graph this reader cannot run should say which node and which reference.
     *
     * 先查边界，而且要**点名**：越界或 `kNoSlot` 的槽引用过去就是一次越界的 `vector::operator[]`——一个
     * 只会说「这个测试崩了」的段错误。读取器跑不了的图，应该说清是哪个节点、哪个引用。 */
    for (std::size_t index = 0; index < ops.size(); ++index) {
        const I8Node* node = ops[index];
        const std::uint32_t refs[4] = {node->in_slot, node->w_slot, node->b_slot, node->out_slot};
        for (std::uint32_t ref : refs) {
            if (ref == kNoSlot) {
                continue;
            }
            if (ref >= blob.slots.size()) {
                *err = "node " + std::to_string(index) + " references slot " + std::to_string(ref) +
                       ", the table has " + std::to_string(blob.slots.size());
                return false;
            }
        }
        if (node->out_slot == kNoSlot) {
            *err = "node " + std::to_string(index) + " writes no slot";
            return false;
        }
        for (std::uint32_t ref : {node->in_slot, node->w_slot}) {
            if (ref == kNoSlot || ref == input_slot_index) {
                continue;
            }
            if (blob.slots[ref].byte_len == 0 && !placed[ref]) {
                *err = "node " + std::to_string(index) + " reads slot " + std::to_string(ref) +
                       ", which no earlier node writes and which carries no payload";
                return false;
            }
        }
    }



    for (const I8Node* node : ops) {
        /* The structural operators come **before** the weight/bias preamble, not inside it. That
         * preamble indexes `slots[node->w_slot]` and `slots[node->b_slot]` unconditionally, which is
         * the shape of a convolution: a `concat` has a second *operand* where a convolution has a
         * filter and no bias at all, and a `max_pool2d` has neither. Reading those slots first would
         * index a `kNoSlot`.
         *
         * 结构算子走**前导之前**的独立分支，而不是放进前导里。那段前导无条件地索引
         * `slots[node->w_slot]` 与 `slots[node->b_slot]`，那是卷积的形状：`concat` 在卷积放滤波器的
         * 位置放的是第二个**操作数**、且根本没有偏置，`max_pool2d` 两个都没有。先读那些槽会索引到
         * `kNoSlot`。 */
        if (node->op == kOpActivation) {
            /* The curve as an operator, writing a slot of its own. Its quantisation is the **output**
             * slot's record -- that is the whole point of the split: a bounded curve stores values in
             * a range its producer's step does not have to cover (G-365).
             *
             * 作为算子的曲线，写自己的槽。它的量化是**输出**槽的记录——拆分的意义就在这里：有界曲线存
             * 的值落在生产者的步长不必覆盖的范围里（G-365）。 */
            const I8Slot& src = blob.slots[node->in_slot];
            const I8Slot& dst = blob.slots[node->out_slot];
            if (count[node->out_slot] != count[node->in_slot]) {
                *err = "an activation node must keep its element count";
                return false;
            }
            /* Two records, so the one-quant int8 body cannot serve: the input is quantised under the
             * producer's step and the output under the curve's own. Dequantise, take the **fp32**
             * curve (whose int8 twin is pinned to it by a half-step test), requantise to the output's
             * record. That is the whole reason this op exists.
             *
             * 两份记录，所以「只有一个 quant」的 int8 本体服务不了：输入按生产者的步长量化、输出按曲线
             * 自己的。反量化、取**fp32** 曲线（它的 int8 孪生由半步测试钉住）、再按输出记录重新量化。
             * 这个算子存在的全部理由就在这里。 */
            const infr_act_f32_fn curve = infr_activation_f32(static_cast<infr_activation>(node->act));
            if (curve == nullptr) {
                *err = "activation " + std::to_string(node->act) + " has no body";
                return false;
            }
            if (!(dst.scale > 0.0F) || !(src.scale > 0.0F)) {
                *err = "an activation node needs two positive steps";
                return false;
            }
            const auto* src_data = reinterpret_cast<const std::int8_t*>(arena->data() + at[node->in_slot]);
            auto* dst_data = reinterpret_cast<std::int8_t*>(arena->data() + at[node->out_slot]);
            for (std::size_t k = 0; k < count[node->out_slot]; ++k) {
                const float x = (static_cast<float>(src_data[k]) - static_cast<float>(src.zero_point)) * src.scale;
                float y = 0.0F;
                curve(&x, &y, 1U);
                const float where = std::nearbyint(y / dst.scale) + static_cast<float>(dst.zero_point);
                dst_data[k] = static_cast<std::int8_t>(std::max(-128.0F, std::min(127.0F, where)));
            }
            continue;
        }

        if (node->op == kOpConcat) {
            const I8Slot& a_slot = blob.slots[node->in_slot];
            const I8Slot& b_slot = blob.slots[node->w_slot];
            const I8Slot& y_slot = blob.slots[node->out_slot];
            infr_shape a_shape{};
            infr_shape b_shape{};
            infr_shape y_shape{};
            if (infr_shape_init(&a_shape, static_cast<std::uint8_t>(a_slot.rank), a_slot.dims) != INFR_OK ||
                infr_shape_init(&b_shape, static_cast<std::uint8_t>(b_slot.rank), b_slot.dims) != INFR_OK ||
                infr_shape_init(&y_shape, static_cast<std::uint8_t>(y_slot.rank), y_slot.dims) != INFR_OK) {
                *err = "a slot declares a shape the descriptor cannot hold";
                return false;
            }
            /* Where a slot's bytes live is a **rule**, not a per-branch choice: the graph input is
             * the caller's buffer, a constant lives in the blob's own image, everything else lives
             * in the arena. The first version of this branch assumed the second operand was always
             * a constant and read `blob.bytes + payload` -- for the detector's residual add, whose
             * second operand is computed, that is somebody else's bytes, and every value came out
             * saturated at 127. The fixtures that existed then all added two constants, so the
             * branch looked right (G-362).
             *
             * 一个槽的字节住在哪里是一条**规则**，不是每个分支各选一次：图输入是调用方的缓冲区，常量住在
             * blob 自己的映像里，其余住在 arena 里。这个分支的第一版假定第二个操作数永远是常量、直接读
             * `blob.bytes + payload`——对检测器的残差 add 来说那是别人的字节，于是每个值都饱和在 127。
             * 当时存在的 fixture 都是常量加常量，所以这个分支看起来是对的（G-362）。 */
            const auto slot_bytes = [&](std::uint32_t slot) -> std::int8_t* {
                if (slot == input_slot_index) {
                    return const_cast<std::int8_t*>(input);
                }
                if (blob.slots[slot].byte_len != 0) {
                    return reinterpret_cast<std::int8_t*>(const_cast<unsigned char*>(blob.bytes.data() +
                                                                                        blob.slots[slot].payload));
                }
                return reinterpret_cast<std::int8_t*>(arena->data() + at[slot]);
            };
            void* a_data = slot_bytes(node->in_slot);
            void* b_data = slot_bytes(node->w_slot);
            void* y_data = arena->data() + at[node->out_slot];

            infr_tensor a_tensor{};
            infr_tensor b_tensor{};
            infr_tensor y_tensor{};
            if (infr_tensor_init(&a_tensor, a_data, INFR_DTYPE_I8, &a_shape) != INFR_OK ||
                infr_tensor_init(&b_tensor, b_data, INFR_DTYPE_I8, &b_shape) != INFR_OK ||
                infr_tensor_init(&y_tensor, y_data, INFR_DTYPE_I8, &y_shape) != INFR_OK) {
                *err = "infr_tensor_init rejected a slot";
                return false;
            }
            std::vector<float> a_scales;
            std::vector<float> b_scales;
            apply_quant(a_slot, blob.bytes, &a_scales, &a_tensor.quant);
            apply_quant(b_slot, blob.bytes, &b_scales, &b_tensor.quant);
            apply_quant(y_slot, blob.bytes, nullptr, &y_tensor.quant);

            const infr_tensor* inputs[2] = {&a_tensor, &b_tensor};
            infr_concat_params params{};
            params.axis = node->p[0];
            params.input_count = 2U;
            const infr_status status = infr_concat_f32(inputs, &params, &y_tensor, workspace);
            if (status != INFR_OK) {
                *err = "infr_concat_f32: " + std::string(infr_status_str(status));
                return false;
            }
            continue;
        }

        if (node->op == kOpAdd || node->op == kOpSub) {
            /* The two operators that fold a zero point. They are kernels, not compositions, and the
             * record they read is the **output** slot's: `add` computes `a + b - zero_point` and
             * `sub` `a - b + zero_point`, both of which are only correct when the three tensors
             * share one mapping. That is stated here rather than computed, for the reason G-339
             * gives: an operator that does no requantisation cannot serve a graph that needs one.
             *
             * 两个要折零点的算子。它们是内核而不是组合，而它们读的记录是**输出**槽的：`add` 算
             * `a + b - zero_point`、`sub` 算 `a - b + zero_point`，两者都只在三个张量共用同一映射
             * 时才正确。这一点在这里**写明白**而不是去算，理由与 G-339 相同：不做再量化的算子服务不了
             * 需要再量化的图。 */
            const I8Slot& a_slot = blob.slots[node->in_slot];
            const I8Slot& b_slot = blob.slots[node->w_slot];
            const I8Slot& y_slot = blob.slots[node->out_slot];
            infr_shape a_shape{};
            infr_shape b_shape{};
            infr_shape y_shape{};
            if (infr_shape_init(&a_shape, static_cast<std::uint8_t>(a_slot.rank), a_slot.dims) != INFR_OK ||
                infr_shape_init(&b_shape, static_cast<std::uint8_t>(b_slot.rank), b_slot.dims) != INFR_OK ||
                infr_shape_init(&y_shape, static_cast<std::uint8_t>(y_slot.rank), y_slot.dims) != INFR_OK) {
                *err = "a slot declares a shape the descriptor cannot hold";
                return false;
            }
            /* Where a slot's bytes live is a **rule**, not a per-branch choice: the graph input is
             * the caller's buffer, a constant lives in the blob's own image, everything else lives
             * in the arena. The first version of this branch assumed the second operand was always
             * a constant and read `blob.bytes + payload` -- for the detector's residual add, whose
             * second operand is computed, that is somebody else's bytes, and every value came out
             * saturated at 127. The fixtures that existed then all added two constants, so the
             * branch looked right (G-362).
             *
             * 一个槽的字节住在哪里是一条**规则**，不是每个分支各选一次：图输入是调用方的缓冲区，常量住在
             * blob 自己的映像里，其余住在 arena 里。这个分支的第一版假定第二个操作数永远是常量、直接读
             * `blob.bytes + payload`——对检测器的残差 add 来说那是别人的字节，于是每个值都饱和在 127。
             * 当时存在的 fixture 都是常量加常量，所以这个分支看起来是对的（G-362）。 */
            const auto slot_bytes = [&](std::uint32_t slot) -> std::int8_t* {
                if (slot == input_slot_index) {
                    return const_cast<std::int8_t*>(input);
                }
                if (blob.slots[slot].byte_len != 0) {
                    return reinterpret_cast<std::int8_t*>(const_cast<unsigned char*>(blob.bytes.data() +
                                                                                        blob.slots[slot].payload));
                }
                return reinterpret_cast<std::int8_t*>(arena->data() + at[slot]);
            };
            void* a_data = slot_bytes(node->in_slot);
            void* b_data = slot_bytes(node->w_slot);
            void* y_data = arena->data() + at[node->out_slot];

            infr_tensor a_tensor{};
            infr_tensor b_tensor{};
            infr_tensor y_tensor{};
            if (infr_tensor_init(&a_tensor, a_data, INFR_DTYPE_I8, &a_shape) != INFR_OK ||
                infr_tensor_init(&b_tensor, b_data, INFR_DTYPE_I8, &b_shape) != INFR_OK ||
                infr_tensor_init(&y_tensor, y_data, INFR_DTYPE_I8, &y_shape) != INFR_OK) {
                *err = "infr_tensor_init rejected a slot";
                return false;
            }
            std::vector<float> a_scales;
            std::vector<float> b_scales;
            apply_quant(a_slot, blob.bytes, &a_scales, &a_tensor.quant);
            apply_quant(b_slot, blob.bytes, &b_scales, &b_tensor.quant);
            apply_quant(y_slot, blob.bytes, nullptr, &y_tensor.quant);
            if (a_tensor.quant.kind != y_tensor.quant.kind || b_tensor.quant.kind != y_tensor.quant.kind ||
                a_tensor.quant.scale != y_tensor.quant.scale || b_tensor.quant.scale != y_tensor.quant.scale ||
                a_tensor.quant.zero_point != y_tensor.quant.zero_point ||
                b_tensor.quant.zero_point != y_tensor.quant.zero_point) {
                /* Three **different** records: the model was quantised by a converter that gave
                 * each operand its own step, so the row's one-record body cannot serve it -- and
                 * using it anyway would compute the wrong value rather than fail. The requantising
                 * entry point scales each term with its own record and clamps once, which is what
                 * the reference kernels do.
                 *
                 * 三份**不同**的记录：模型是被一个给每个操作数各自步长的转换器量化的，那一行的
                 * 单记录本体服务不了——而硬用它只会算出错的值而不是失败。再量化入口用各自的记录缩放
                 * 每一项、只截断一次，参考内核就是这样。 */
                const auto* requant_a = static_cast<const std::int8_t*>(a_tensor.data);
                const auto* requant_b = static_cast<const std::int8_t*>(b_tensor.data);
                auto* requant_y = static_cast<std::int8_t*>(y_tensor.data);
                const infr_status requant = node->op == kOpAdd
                                               ? infr_add_i8_requant(requant_a, requant_b, requant_y,
                                                                    static_cast<std::uint32_t>(element_count(y_slot)),
                                                                    &a_tensor.quant, &b_tensor.quant,
                                                                    &y_tensor.quant)
                                               : infr_sub_i8_requant(requant_a, requant_b, requant_y,
                                                                    static_cast<std::uint32_t>(element_count(y_slot)),
                                                                    &a_tensor.quant, &b_tensor.quant,
                                                                    &y_tensor.quant);
                if (requant != INFR_OK) {
                    *err = (node->op == kOpAdd ? "infr_add_i8_requant: " : "infr_sub_i8_requant: ") +
                           std::string(infr_status_str(requant));
                    return false;
                }
                continue;
            }
            if (infr_kernel_register_scalar() != INFR_OK) {
                *err = "the scalar tier did not register";
                return false;
            }
            const char* name = node->op == kOpAdd ? "add" : "sub";
            const infr_kernel_desc* body = infr_kernel_find_best(name, INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR);
            if (body == nullptr) {
                *err = std::string("no registered tier serves ") + name + "/int8";
                return false;
            }
            /* The kernel ABI takes **data pointers**, not tensors: `outputs[0]` is where the bytes
             * go. Passing `&y_tensor` here compiled, wrote four bytes over the tensor struct on the
             * stack, and left the arena at zero -- which the fixture reported as a perfectly uniform
             * softmax, i.e. as the wrong answer one step later rather than as a crash.
             *
             * 内核 ABI 收的是**数据指针**而不是张量：`outputs[0]` 就是字节要写去的地方。传
             * `&y_tensor` 能编译、把四个字节写到了栈上的结构体上，而 arena 保持全零——夹具把它报成
             * 一个「完全均匀的 softmax」，也就是说错误在下一步才现形，而不是当场崩掉。 */
            const void* inputs[2] = {a_tensor.data, b_tensor.data};
            void* outputs[1] = {y_tensor.data};
            const infr_status status = body->fn(inputs, outputs, static_cast<std::uint32_t>(element_count(y_slot)),
                                                &y_tensor.quant);
            if (status != INFR_OK) {
                *err = std::string(name) + ": " + std::string(infr_status_str(status));
                return false;
            }
            continue;
        }

        if (node->op == kOpMul) {
            /* The quantised multiply: **three** records, which is why the library's entry point takes
             * them as arguments instead of through the kernel registry. The output's record decides
             * the step the product is stored in, and `infr_mul_i8_requant` reuses the convolutions'
             * requantisation tail, so this node rounds like every other int8 operator here.
             *
             * 量化乘法：**三份**记录，这正是库的入口把记录当参数收、而不走内核注册表的原因。输出的
             * 记录决定乘积存进哪一步，而 `infr_mul_i8_requant` 复用卷积那条再量化尾部，所以这个节点的舍入与
             * 这里每个 int8 算子相同。 */
            const I8Slot& a_slot = blob.slots[node->in_slot];
            const I8Slot& b_slot = blob.slots[node->w_slot];
            const I8Slot& y_slot = blob.slots[node->out_slot];
            if (element_count(a_slot) != element_count(b_slot) ||
                element_count(a_slot) != element_count(y_slot)) {
                *err = "a multiply over int8 needs three equal element counts";
                return false;
            }
            const auto mul_bytes = [&](std::uint32_t slot) -> std::int8_t* {
                if (slot == input_slot_index) {
                    return const_cast<std::int8_t*>(input);
                }
                if (blob.slots[slot].byte_len != 0) {
                    return reinterpret_cast<std::int8_t*>(const_cast<unsigned char*>(blob.bytes.data() +
                                                                                        blob.slots[slot].payload));
                }
                return reinterpret_cast<std::int8_t*>(arena->data() + at[slot]);
            };
            infr_quant a_quant{};
            infr_quant b_quant{};
            infr_quant y_quant{};
            std::vector<float> a_scales;
            std::vector<float> b_scales;
            apply_quant(a_slot, blob.bytes, &a_scales, &a_quant);
            apply_quant(b_slot, blob.bytes, &b_scales, &b_quant);
            apply_quant(y_slot, blob.bytes, nullptr, &y_quant);
            const infr_status status = infr_mul_i8_requant(mul_bytes(node->in_slot), mul_bytes(node->w_slot),
                                                   reinterpret_cast<std::int8_t*>(arena->data() +
                                                                                  at[node->out_slot]),
                                                   static_cast<std::uint32_t>(element_count(y_slot)),
                                                   &a_quant, &b_quant, &y_quant);
            if (status != INFR_OK) {
                *err = "infr_mul_i8_requant: " + std::string(infr_status_str(status));
                return false;
            }
            continue;
        }

        if (node->op == kOpQuantize || node->op == kOpDequantize) {
            /* The two boundary nodes: the only place this reader may read a slot and write one of
             * a different width. The f32 side is the arena offset scaled by the slot's own width;
             * the quantisation record is the **integer** side's, which is the output for
             * `quantize` and the input for `dequantize` (ADR-011) -- taking the output's record
             * unconditionally, as the executor used to, would hand `dequantize` a null scale.
             *
             * 两个边界节点：本读取器唯一可以读一种宽度、写另一种宽度的地方。f32 侧是 arena 偏移按
             * 槽自己的宽度算出的地址；量化记录取**整数**那侧的，`quantize` 是输出、`dequantize`
             * 是输入（ADR-011）——像执行器原先那样无条件取输出槽的记录，会让 `dequantize` 拿到
             * 空 scale。 */
            const I8Slot& x_slot = blob.slots[node->in_slot];
            const I8Slot& y_slot = blob.slots[node->out_slot];
            const std::size_t n = element_count(y_slot);
            if (element_count(x_slot) != n) {
                *err = "a boundary node's two slots must hold the same number of elements";
                return false;
            }
            const I8Slot& record = node->op == kOpQuantize ? y_slot : x_slot;
            if (record.quant_kind == 0U) {
                *err = "slot " + record.name + " carries no quantisation record, so a boundary node "
                       "has no scale to work with";
                return false;
            }
            /* `apply_quant` rather than a hand-filled per-tensor record: a stored matrix may be
             * quantised **per output row**, and that table is the whole reason the `dequantize`
             * node exists in the q8 fixture. A record built here by copying only `scale` would read
             * every row with the first row's step, which still produces plausible logits -- the
             * wrong-but-plausible failure this file keeps paying for.
             *
             * 用 `apply_quant` 而不是手填一个逐张量记录：存下来的矩阵可能按**输出行**量化，而那张
             * 表正是 q8 夹具里 `dequantize` 节点存在的全部理由。在这里只拷 `scale` 拼出的记录会
             * 让每一行都按第一行的步长读——那仍然产出"看起来合理的 logits"，也就是本文件一再付出
             * 代价的那种"错了但像对的"。
             */
            std::vector<float> boundary_scales;
            infr_quant quant{};
            apply_quant(record, blob.bytes, &boundary_scales, &quant);
            /* A slot's bytes live in one of three places, and this is the **rule**, not a choice
             * each arm makes: the graph input is the caller's buffer, a constant lives in the
             * blob's own image, everything else in the arena. Reading the input from the arena
             * instead is how the add arm once produced a row of 127 (G-362); the first version of
             * this arm made the same mistake and returned zeros for every element.
             * 一个槽的字节住在三处之一，这是**规则**而不是每个臂各选一次：图输入是调用方的缓冲区、
             * 常量住在 blob 自己的映像里、其余在 arena。把输入当 arena 读，正是 add 臂曾经产出一整行
             * 127 的原因（G-362）；本臂第一版犯的也是这个错，于是每个元素都返回 0。 */
            const auto slot_pointer = [&](std::uint32_t slot) -> unsigned char* {
                if (slot == input_slot_index) {
                    return reinterpret_cast<unsigned char*>(const_cast<std::int8_t*>(input));
                }
                if (blob.slots[slot].byte_len != 0) {
                    return const_cast<unsigned char*>(blob.bytes.data() + blob.slots[slot].payload);
                }
                return arena->data() + at[slot];
            };
            auto* y_bytes = slot_pointer(node->out_slot);
            const auto* x_bytes = slot_pointer(node->in_slot);
            infr_status status = INFR_OK;
            /* Per-channel means **one slice per outermost-axis entry**, and resolving the slice's
             * parameters is the graph layer's job -- the rule `apply_quant` exists for and the one
             * `conv2d` states. Kept in one place here so the two branches below stay the two lines
             * they are.
             *
             * 逐通道表示**最外层轴每个条目一片**，而把每片的参数解析出来是图层的职责——正是
             * `apply_quant` 存在的那条规则，也是 `conv2d` 写明的那条。放在这里一处，下面两个分支
             * 才仍然是各自那两行。
             */
            const auto run_slice = [&](std::uint32_t offset_index, std::uint32_t slice,
                                       const infr_quant* one) -> infr_status {
                const auto* slice_in = x_bytes + (offset_index * slice * slot_width(x_slot.dtype));
                auto* slice_out = y_bytes + (offset_index * slice * slot_width(y_slot.dtype));
                if (node->op == kOpQuantize) {
                    return infr_quantize_i8(reinterpret_cast<const float*>(slice_in),
                                            reinterpret_cast<std::int8_t*>(slice_out), slice, one);
                }
                return infr_dequantize_i8(reinterpret_cast<const std::int8_t*>(slice_in),
                                          reinterpret_cast<float*>(slice_out), slice, one);
            };
            if (quant.kind == INFR_QUANT_PER_CHANNEL) {
                const std::uint32_t channels = record.rank == 0U ? 0U : record.dims[0];
                if (channels == 0U || (n % channels) != 0U) {
                    *err = "a per-channel boundary node needs a channel count that divides its "
                           "element count";
                    return false;
                }
                const std::uint32_t slice = static_cast<std::uint32_t>(n) / channels;
                for (std::uint32_t channel = 0U; channel < channels && status == INFR_OK; ++channel) {
                    infr_quant one = quant;
                    one.kind = INFR_QUANT_PER_TENSOR;
                    one.scale = quant.channel_scales[channel];
                    if (quant.channel_zero_points != nullptr) {
                        one.zero_point = quant.channel_zero_points[channel];
                    }
                    one.channel_scales = nullptr;
                    one.channel_zero_points = nullptr;
                    one.channel_count = 1U;
                    status = run_slice(channel, slice, &one);
                }
            } else if (node->op == kOpQuantize) {
                status = infr_quantize_i8(reinterpret_cast<const float*>(x_bytes),
                                          reinterpret_cast<std::int8_t*>(y_bytes),
                                          static_cast<std::uint32_t>(n), &quant);
            } else {
                status = infr_dequantize_i8(reinterpret_cast<const std::int8_t*>(x_bytes),
                                            reinterpret_cast<float*>(y_bytes),
                                            static_cast<std::uint32_t>(n), &quant);
            }
            if (status != INFR_OK) {
                *err = std::string("boundary node ") +
                       (node->op == kOpQuantize ? "quantize: " : "dequantize: ") +
                       infr_status_str(status);
                return false;
            }
            continue;
        }

        if (node->op == kOpPad) {
            /* `p[a] = before << 16 | after`, the packing `blobfmt` states next to the code. The int8
             * entry point exists because the border is written in the tensor's own quantisation: a
             * zero-byte fill would put a real value one step off zero on the border of any tensor
             * whose zero point is not 0, and the detector's first padding does exactly that.
             *
             * `p[a] = before << 16 | after`，就是 `blobfmt` 写在码值旁边的那种打包。int8 单独有
             * 入口，是因为边框按张量自己的量化写下：零字节填充会在任何零点不为 0 的张量边框上放一个
             * 差一步的实值，而检测器的第一个填充正是如此。 */
            const I8Slot& x_slot = blob.slots[node->in_slot];
            const I8Slot& y_slot = blob.slots[node->out_slot];
            infr_shape x_shape{};
            infr_shape y_shape{};
            if (infr_shape_init(&x_shape, static_cast<std::uint8_t>(x_slot.rank), x_slot.dims) != INFR_OK ||
                infr_shape_init(&y_shape, static_cast<std::uint8_t>(y_slot.rank), y_slot.dims) != INFR_OK) {
                *err = "a slot declares a shape the descriptor cannot hold";
                return false;
            }
            if (x_shape.rank > 4U) {
                *err = "pad carries four packed words, so rank <= 4";
                return false;
            }
            void* x_data = node->in_slot == input_slot_index
                               ? static_cast<void*>(const_cast<std::int8_t*>(input))
                               : (blob.slots[node->in_slot].byte_len != 0
                                      ? static_cast<void*>(const_cast<unsigned char*>(blob.bytes.data() +
                                                                                      blob.slots[node->in_slot].payload))
                                      : static_cast<void*>(arena->data() + at[node->in_slot]));
            infr_tensor x_tensor{};
            infr_tensor y_tensor{};
            if (infr_tensor_init(&x_tensor, x_data, INFR_DTYPE_I8, &x_shape) != INFR_OK ||
                infr_tensor_init(&y_tensor, arena->data() + at[node->out_slot], INFR_DTYPE_I8, &y_shape) !=
                    INFR_OK) {
                *err = "infr_tensor_init rejected a slot";
                return false;
            }
            std::vector<float> x_scales;
            std::vector<float> y_scales;
            apply_quant(x_slot, blob.bytes, &x_scales, &x_tensor.quant);
            apply_quant(y_slot, blob.bytes, &y_scales, &y_tensor.quant);
            infr_pad_params params{};
            params.rank = x_tensor.shape.rank;
            for (std::uint32_t axis = 0; axis < params.rank; ++axis) {
                params.before[axis] = node->p[axis] >> 16;
                params.after[axis] = node->p[axis] & 0xFFFFU;
            }
            const infr_status status = infr_pad_i8(&x_tensor, &params, &y_tensor);
            if (status != INFR_OK) {
                *err = "infr_pad_i8: " + std::string(infr_status_str(status));
                return false;
            }
            continue;
        }

        if (node->op == kOpSoftmax) {
            /* One row body per slice, and the operator itself checks that the output carries the
             * convention that body emits (1/256, -128) -- the reader does not restate it.
             *
             * 每个切片一次行体调用，而输出是否携带那个体写出的约定（1/256、-128）由**算子**检查，
             * 读取器不重述。 */
            const I8Slot& x_slot = blob.slots[node->in_slot];
            const I8Slot& y_slot = blob.slots[node->out_slot];
            infr_shape x_shape{};
            infr_shape y_shape{};
            if (infr_shape_init(&x_shape, static_cast<std::uint8_t>(x_slot.rank), x_slot.dims) != INFR_OK ||
                infr_shape_init(&y_shape, static_cast<std::uint8_t>(y_slot.rank), y_slot.dims) != INFR_OK) {
                *err = "a slot declares a shape the descriptor cannot hold";
                return false;
            }
            void* x_data = node->in_slot == input_slot_index ? static_cast<void*>(const_cast<std::int8_t*>(input))
                                                             : static_cast<void*>(arena->data() + at[node->in_slot]);
            void* y_data = arena->data() + at[node->out_slot];
            infr_tensor x_tensor{};
            infr_tensor y_tensor{};
            if (infr_tensor_init(&x_tensor, x_data, INFR_DTYPE_I8, &x_shape) != INFR_OK ||
                infr_tensor_init(&y_tensor, y_data, INFR_DTYPE_I8, &y_shape) != INFR_OK) {
                *err = "infr_tensor_init rejected a slot";
                return false;
            }
            std::vector<float> x_scales;
            apply_quant(x_slot, blob.bytes, &x_scales, &x_tensor.quant);
            apply_quant(y_slot, blob.bytes, nullptr, &y_tensor.quant);
            infr_softmax_params params{};
            params.axis = node->p[0];
            const infr_status status = infr_softmax_f32(&x_tensor, &params, &y_tensor, workspace);
            if (status != INFR_OK) {
                *err = "infr_softmax_f32: " + std::string(infr_status_str(status));
                return false;
            }
            continue;
        }

        if (node->op == kOpMaxPool2d || node->op == kOpSlice || node->op == kOpTranspose ||
            node->op == kOpResize) {
            /* Both are single-input byte moves: the operators themselves are dtype-driven since
             * G-336/G-332, so the reader's whole job is to hand them int8 tensors carrying the
             * slots' own quantisation records. `max_pool2d` and `slice` share a branch because
             * nothing about the binding differs -- only the parameter record does.
             *
             * 两者都是单输入字节搬移：算子自 G-336/G-332 起就按 dtype 分派，所以读取器要做的只是
             * 把带槽自己的量化记录的 int8 张量交给它们。`max_pool2d` 与 `slice` 共用一支，因为
             * 绑定部分毫无差别——不同的只有参数记录。 */
            const I8Slot& x_slot = blob.slots[node->in_slot];
            const I8Slot& y_slot = blob.slots[node->out_slot];
            infr_shape x_shape{};
            infr_shape y_shape{};
            if (infr_shape_init(&x_shape, static_cast<std::uint8_t>(x_slot.rank), x_slot.dims) != INFR_OK ||
                infr_shape_init(&y_shape, static_cast<std::uint8_t>(y_slot.rank), y_slot.dims) != INFR_OK) {
                *err = "a slot declares a shape the descriptor cannot hold";
                return false;
            }
            void* x_data = node->in_slot == input_slot_index ? static_cast<void*>(const_cast<std::int8_t*>(input))
                                                             : static_cast<void*>(arena->data() + at[node->in_slot]);
            void* y_data = arena->data() + at[node->out_slot];

            infr_tensor x_tensor{};
            infr_tensor y_tensor{};
            if (infr_tensor_init(&x_tensor, x_data, INFR_DTYPE_I8, &x_shape) != INFR_OK ||
                infr_tensor_init(&y_tensor, y_data, INFR_DTYPE_I8, &y_shape) != INFR_OK) {
                *err = "infr_tensor_init rejected a slot";
                return false;
            }
            std::vector<float> x_scales;
            apply_quant(x_slot, blob.bytes, &x_scales, &x_tensor.quant);
            apply_quant(y_slot, blob.bytes, nullptr, &y_tensor.quant);

            infr_status status = INFR_OK;
            if (node->op == kOpMaxPool2d) {
                infr_pool_params params{};
                params.kernel_h = node->p[0];
                params.kernel_w = node->p[0];
                params.stride_h = node->p[1];
                params.stride_w = node->p[1];
                params.pad_h = node->p[2];
                params.pad_w = node->p[2];
                params.channels = x_shape.dims[3];
                status = infr_max_pool2d_f32(&x_tensor, &params, &y_tensor, workspace);
                if (status != INFR_OK) {
                    *err = "infr_max_pool2d_f32: " + std::string(infr_status_str(status));
                    return false;
                }
            } else if (node->op == kOpSlice) {
                infr_slice_params params{};
                params.axis_count = 1U;
                params.axis[0] = node->p[0];
                params.start[0] = static_cast<std::int64_t>(node->p[1]);
                params.end[0] = node->p[2] == kSliceToEnd ? std::numeric_limits<std::int64_t>::max()
                                                          : static_cast<std::int64_t>(node->p[2]);
                params.step[0] = node->p[3] == 0U ? 1 : static_cast<std::int64_t>(node->p[3]);
                status = infr_slice_f32(&x_tensor, &params, &y_tensor, workspace);
                if (status != INFR_OK) {
                    *err = "infr_slice_f32: " + std::string(infr_status_str(status));
                    return false;
                }
            } else if (node->op == kOpTranspose) {
                infr_transpose_params params{};
                params.rank = node->p[0];
                if (params.rank > 4U) {
                    *err = "transpose rank above four is not in the node vocabulary";
                    return false;
                }
                for (std::uint32_t axis = 0U; axis < params.rank; ++axis) {
                    params.perm[axis] = perm_of(node->p[1], axis);
                }
                status = infr_transpose_f32(&x_tensor, &params, &y_tensor, workspace);
                if (status != INFR_OK) {
                    *err = "infr_transpose_f32: " + std::string(infr_status_str(status));
                    return false;
                }
            } else {
                if (node->p[0] != 0U) {
                    *err = "resize mode " + std::to_string(node->p[0]) +
                           " is not in the node vocabulary (nearest only)";
                    return false;
                }
                infr_resize_params params{};
                params.rank = x_shape.rank;
                for (std::uint32_t axis = 0U; axis < params.rank; ++axis) {
                    params.out_dims[axis] = static_cast<std::int64_t>(dim_of(node->p[1], axis));
                }
                params.mode = INFR_RESIZE_NEAREST;
                status = infr_resize_f32(&x_tensor, &params, &y_tensor);
                if (status != INFR_OK) {
                    *err = "infr_resize_f32: " + std::string(infr_status_str(status));
                    return false;
                }
            }
            continue;
        }

        const I8Slot& in_slot = blob.slots[node->in_slot];
        const I8Slot& w_slot = blob.slots[node->w_slot];
        /* `kNoSlot` is a value, not an index: binding a reference to `slots[kNoSlot]` is the
         * out-of-range read this line used to perform on every bias-less convolution. */
        static const I8Slot kAbsentSlot{};
        const I8Slot& b_slot = node->b_slot == kNoSlot ? kAbsentSlot : blob.slots[node->b_slot];
        const I8Slot& out_slot = blob.slots[node->out_slot];

        infr_shape in_shape{};
        infr_shape w_shape{};
        infr_shape out_shape{};
        if (infr_shape_init(&in_shape, static_cast<std::uint8_t>(in_slot.rank), in_slot.dims) != INFR_OK ||
            infr_shape_init(&w_shape, static_cast<std::uint8_t>(w_slot.rank), w_slot.dims) != INFR_OK ||
            infr_shape_init(&out_shape, static_cast<std::uint8_t>(out_slot.rank), out_slot.dims) != INFR_OK) {
            *err = "a slot declares a shape the descriptor cannot hold";
            return false;
        }
        void* in_data = node->in_slot == input_slot_index ? static_cast<void*>(const_cast<std::int8_t*>(input))
                                                          : static_cast<void*>(arena->data() + at[node->in_slot]);
        auto* w_data =
            const_cast<std::int8_t*>(reinterpret_cast<const std::int8_t*>(blob.bytes.data() + w_slot.payload));
        void* out_data = arena->data() + at[node->out_slot];

        infr_tensor in_tensor{};
        infr_tensor w_tensor{};
        infr_tensor out_tensor{};
        if (infr_tensor_init(&in_tensor, in_data, INFR_DTYPE_I8, &in_shape) != INFR_OK ||
            infr_tensor_init(&w_tensor, w_data, INFR_DTYPE_I8, &w_shape) != INFR_OK ||
            infr_tensor_init(&out_tensor, out_data, INFR_DTYPE_I8, &out_shape) != INFR_OK) {
            *err = "infr_tensor_init rejected a slot";
            return false;
        }
        std::vector<float> in_scales;
        std::vector<float> w_scales;
        apply_quant(in_slot, blob.bytes, &in_scales, &in_tensor.quant);
        apply_quant(w_slot, blob.bytes, &w_scales, &w_tensor.quant);
        apply_quant(out_slot, blob.bytes, nullptr, &out_tensor.quant);

        /* A convolution without a bias is normal, not an error: the detector's fifteen filters have
         * none, and the fp32 path has always accepted `b_slot == kNoSlot`. This reader indexed the
         * slot table with `kNoSlot` instead, which is an out-of-range `vector::operator[]` -- the
         * segfault that made the int8 detector look unrunnable (G-347).
         *
         * 没有偏置的卷积是常态而不是错误：检测器的十五个滤波器都没有，而 fp32 路径一直接受
         * `b_slot == kNoSlot`。本读取器却拿 `kNoSlot` 去索引槽表，那是越界的 `vector::operator[]`——
         * 正是让 int8 检测器看起来跑不起来的那个段错误（G-347）。 */
        std::vector<std::int32_t> bias;
        if (node->b_slot != kNoSlot) {
            const auto* bias_bytes = reinterpret_cast<const std::int32_t*>(blob.bytes.data() + b_slot.payload);
            bias.assign(bias_bytes, bias_bytes + b_slot.dims[0]);
        }

        // A fully-connected layer is the same two cells a convolution is built from -- `dot` to the
        // int32 accumulator, `requant` to add the bias and round once -- driven with the blob's own
        // dims and scales. It is not a third arithmetic path: the tier that serves `dot` and the one
        // that serves `requant` are the ones the convolution above uses, which is what makes "the
        // reader dispatches on the operator the model declares" a statement about data rather than
        // about a second implementation.
        //
        // 全连接层与卷积用的是同两个格子——`dot` 到 int32 累加器、`requant` 加偏置并只做一次舍入——
        // 参数全部来自 blob 自己的维数与 scale。它不是第三条算术路径：跑 `dot` 和 `requant` 的档位
        // 与上面卷积用的一样，这才让“读取器按模型声明的算子分派”成为一句关于数据的话，而不是关于
        // 第二份实现的话。
        if (node->op == kOpTransposeConv) {
            infr_status status = INFR_OK;
            /* The same shape as the forward convolution above, with the geometry unpacked from the
             * record: `[input, filter, bias]`, and the bias is an int32 slot the operator adds
             * before the requantisation.
             *
             * 与前向卷积同一形状，几何从记录里拆出来：`[输入, 滤波器, 偏置]`，而偏置是 int32 槽，
             * 算子把它加在再量化之前。 */
            if (infr_kernel_register_scalar() != INFR_OK) {
                *err = "the scalar tier did not register";
                return false;
            }
            const std::int32_t* bias_ptr = nullptr;
            if (node->b_slot != kNoSlot) {
                const I8Slot& bias_slot = blob.slots[node->b_slot];
                bias_ptr = reinterpret_cast<const std::int32_t*>(blob.bytes.data() + bias_slot.payload);
            }
            infr_conv_transpose_params params{};
            params.kernel_h = node->p[0] >> 16;
            params.kernel_w = node->p[0] & 0xFFFFU;
            params.stride_h = node->p[1] >> 16;
            params.stride_w = node->p[1] & 0xFFFFU;
            params.pad_top = node->p[2] >> 16;
            params.pad_bottom = node->p[2] & 0xFFFFU;
            params.pad_left = node->p[3] >> 16;
            params.pad_right = node->p[3] & 0xFFFFU;
            params.in_channels = in_slot.dims[3];
            params.out_channels = w_slot.dims[0];
            in_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
            in_tensor.quant.scale = in_slot.scale;
            in_tensor.quant.zero_point = in_slot.zero_point;
            out_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
            out_tensor.quant.scale = out_slot.scale;
            out_tensor.quant.zero_point = out_slot.zero_point;
            if (w_slot.quant_kind == 2U) {
                w_tensor.quant.kind = INFR_QUANT_PER_CHANNEL;
                w_tensor.quant.scale = w_slot.scale;
                w_tensor.quant.channel_scales = reinterpret_cast<const float*>(blob.bytes.data() + w_slot.scales_at);
                w_tensor.quant.channel_count = w_slot.scale_count;
            } else {
                w_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
                w_tensor.quant.scale = w_slot.scale;
                w_tensor.quant.zero_point = w_slot.zero_point;
            }
            in_tensor.dtype = INFR_DTYPE_I8;
            w_tensor.dtype = INFR_DTYPE_I8;
            out_tensor.dtype = INFR_DTYPE_I8;
            status = infr_conv_transpose_i8(&in_tensor, &w_tensor, bias_ptr, &params, &out_tensor, workspace);
            if (status != INFR_OK) {
                *err = std::string("infr_conv_transpose_i8: ") + infr_status_str(status);
                return false;
            }
            /* `continue`, because the forward convolution's code sits *after* this chain rather
             * than in an `else`: a transpose node that fell through it ran the forward
             * convolution over its own operands and reported `infr_conv2d_i8` — which is exactly
             * how this arm failed its first test.
             *
             * `continue`，因为前向卷积那段代码在这条链**之后**而不是放在 `else` 里：一路跌下去的转置
             * 节点会拿自己的操作数跑一遍前向卷积并报出 `infr_conv2d_i8`——这正是本分支第一次跑测试时
             * 的样子。 */
            continue;
        } else if (node->op == kOpFc) {
            // The reference tier is registered explicitly: a reader that only ever ran convolutions
            // never needed to, and "no tier serves this" would otherwise depend on which test ran
            // first in the binary. Registration is idempotent, so doing it per node costs nothing.
            //
            // 参考档显式注册：只跑过卷积的读取器从不需要注册，否则“没有档位能服务”会取决于二进制里哪
            // 个测试先跑。注册是幂等的，所以逐节点调用不花什么。
            if (infr_kernel_register_scalar() != INFR_OK) {
                *err = "the scalar tier did not register";
                return false;
            }
            const infr_kernel_desc* dot = infr_kernel_find_best("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR);
            const infr_kernel_desc* requant = infr_kernel_find_best("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR);
            if (dot == nullptr || requant == nullptr) {
                *err = "no registered tier serves the dot + requant pair";
                return false;
            }
            const std::size_t in_c = element_count(in_slot);
            const std::size_t out_c = element_count(out_slot);
            if (element_count(w_slot) != in_c * out_c) {
                *err = "fc weights are " + std::to_string(element_count(w_slot)) + " bytes, " + std::to_string(in_c) +
                       " x " + std::to_string(out_c) + " expected";
                return false;
            }
            auto* in_bytes = static_cast<const std::int8_t*>(in_data);
            for (std::size_t oc = 0; oc < out_c; ++oc) {
                std::int32_t accumulator = 0;
                const void* dot_inputs[2] = {in_bytes, w_data + (oc * in_c)};
                void* dot_outputs[1] = {&accumulator};
                infr_status status = dot->fn(dot_inputs, dot_outputs, static_cast<std::uint32_t>(in_c), nullptr);
                if (status != INFR_OK) {
                    *err = std::string("dot: ") + infr_status_str(status);
                    return false;
                }
                infr_quant cell{};
                cell.kind = INFR_QUANT_PER_TENSOR;
                cell.scale = out_slot.scale;
                cell.zero_point = out_slot.zero_point;
                // A non-zero input zero point is folded into the bias per output channel
                // (`-zp * sum(w)`), the same correction `infr_conv2d_i8` performs and for the same
                // reason: the accumulator is a raw integer dot product, so "the quantised zero"
                // only disappears if it is subtracted somewhere. Doing it here keeps the dot
                // product itself exact rather than approximating it per element.
                //
                // 非零输入零点按输出通道折进偏置（`-zp * Σw`），与 `infr_conv2d_i8` 做的校正相同、
                // 理由也相同：累加器是纯整数点积，“量化零”只有在某处被减掉才会消失。在这里做掉，
                // 点积本身才保持精确，而不是逐元素近似。
                std::int32_t channel_bias = oc < bias.size() ? bias[oc] : 0;
                if (in_slot.zero_point != 0) {
                    std::int32_t weight_sum = 0;
                    for (std::size_t i = 0; i < in_c; ++i) {
                        weight_sum += static_cast<std::int32_t>(w_data[(oc * in_c) + i]);
                    }
                    channel_bias -= in_slot.zero_point * weight_sum;
                }
                const float weight_scale = w_slot.scale_count != 0U ? w_scales[oc] : w_slot.scale;
                infr_quant_set_requant(&cell, (static_cast<double>(in_slot.scale) * static_cast<double>(weight_scale)) /
                                                  static_cast<double>(out_slot.scale));
                const void* requant_inputs[2] = {&accumulator, &channel_bias};
                void* requant_outputs[1] = {static_cast<std::int8_t*>(out_data) + oc};
                status = requant->fn(requant_inputs, requant_outputs, 1U, &cell);
                if (status != INFR_OK) {
                    *err = std::string("requant: ") + infr_status_str(status);
                    return false;
                }
            }
            if (!apply_i8_activation(node->act, static_cast<std::int8_t*>(out_data), out_c, out_slot.scale,
                                     out_slot.zero_point, err)) {
                return false;
            }
            continue;
        }

        infr_conv2d_params params{};
        params.kernel_h = node->p[0];
        params.kernel_w = node->p[0];
        params.stride_h = node->p[1];
        params.stride_w = node->p[1];
        params.pad_h = node->p[2];
        params.pad_w = node->p[2];
        params.in_channels = in_slot.dims[3];
        params.out_channels = out_slot.dims[3];
        params.groups = node->p[3] != 0U ? node->p[3] : 1U;

        const infr_status status =
            infr_conv2d_i8(&in_tensor, &w_tensor, bias.empty() ? nullptr : bias.data(), &params, &out_tensor,
                           workspace);
        if (status != INFR_OK) {
            *err = std::string("infr_conv2d_i8: ") + infr_status_str(status);
            return false;
        }
        if (!apply_i8_activation(node->act, static_cast<std::int8_t*>(out_data), count[node->out_slot],
                                 out_slot.scale, out_slot.zero_point, err)) {
            return false;
        }
    }
    std::memcpy(out, arena->data() + at[final_slot], count[final_slot]);
    return true;
}

} // namespace infrb
