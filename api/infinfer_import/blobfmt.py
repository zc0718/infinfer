#!/usr/bin/env python3
"""The `INFRKAT` **graph blob** format, in one place (writer + constant reader).

Every producer and consumer on the Python side imports this module, so the 24-byte
header, the 36-byte node record and the 44-byte slot header exist exactly once. The
reader used by CI lives in C++ (`test_package/test/unit/blob_graph.hpp`) on purpose:
the tests must decode the bytes without Python. Those two implementations are kept
honest by the blob's own self-checks (declared dims vs `byte_len`, no trailing bytes,
no writing into a constant slot) rather than by sharing code -- a shared parser would
only prove that one implementation agrees with itself.

`INFRKAT` 图 blob 格式的唯一 Python 定义。CI 侧的读取器故意用 C++ 重写一份
（`test_package/test/unit/blob_graph.hpp`），因为测试必须不依赖 Python 也能解字节；两者
靠 blob 自身的自洽检查（声明形状与 byte_len 相符、无尾随字节、不许写常量槽）互相钉住，
而不是共享同一份解析代码——共享只能证明"一个实现和它自己一致"。

Layout (little endian):

    "INFRKAT\\0"   8 B
    u32 version = 2..7
    u32 node_count
    u32 slot_count
    u32 reserved = 0

    per node, 36 B (v2/v3):
        u8  op, u8 act, u16 reserved = 0
        u32 in_slot, out_slot, w_slot, b_slot      (NO_SLOT = absent)
        u32 p[4]

    per node, 60 B (v4):
        u8  op, u8 act, u8 in_count, u8 out_count
        u32 refs[10]     (in_count inputs, then out_count outputs)
        u32 p[4]

    per node, 84 B (v5) / 92 B (v6 and v7):
        v5 widens refs to 16; v6 appends u32 dilation_h, dilation_w;
        v7 keeps v6's record shape unchanged.

    per slot:
        char name[16], u32 dtype, u32 rank, u32 dims[4], u32 byte_len, payload

    stored slot dtype codes:
        1 = F32, 2 = I8, 3 = I32 (v3+; v2 carries F32 only)
        4 = F16, 5 = BF16 (v7 only; older readers refuse them by slot name)

    v7 is the incremental wire version for the two narrow floating-point dtypes. It keeps every
    v6 record shape and byte layout, appends only the two stored dtype codes, and leaves all
    v2-v6 blobs readable and byte-reproducible.

For a binary node (`mul` / `add`) `in_slot` and `w_slot` are the two operands and `p[0]`
says how they combine: 0 means element-wise over equal extents, 1 means the right operand
is **one factor per output channel** (a `(C,)` constant against an `(H,W,C)` map). The
second form is MobileNet's squeeze-and-excite gate; the executors run it as one `scale`
call per channel rather than through a kernel of its own.

二元节点（`mul` / `add`）的 `in_slot` 与 `w_slot` 是两个操作数，`p[0]` 说明怎么合成：
0 表示等长逐元素；1 表示右操作数是**每个输出通道一个因子**（`(C,)` 常量对 `(H,W,C)`
特征图）。后者正是 MobileNet 的 SE 门，执行时按通道各调一次 `scale`，而不是另立一个核。

Op and activation codes are part of the **file format**, not of the C header: they are
frozen here so that renumbering an enum cannot silently reinterpret a blob that is
already in the tree.
"""
import hashlib
import pathlib
import struct
import sys

MAGIC = b"INFRKAT\0"
# Version 2 is every blob written before quantisation existed: a 44-byte slot header and fp32
# payloads only. Version 3 keeps the same 24-byte file header and 36-byte node record and grows
# only the slot header, to carry a dtype and the parameters that make an int8 slot interpretable.
# Both stay readable here, because a format that reinterprets an existing file is not a format.
#
# v2 是量化之前写下的每个 blob：44 字节槽头、只装 fp32。v3 保留同样的 24 字节文件头与 36 字节
# 节点记录，只把槽头加长，用来携带 dtype 与让 int8 槽可解释的参数。这里**两个版本都读**，
# 因为会重新解释既有文件的格式，就不叫格式。
VERSION_V2 = 2
VERSION = 3
# Version 4 makes the node record **variadic**: `in_count` inputs followed by `out_count` outputs,
# ten references in all. v2/v3 froze one output and three named inputs (`in, w, b`), which covers a
# DAG of single-result operators and does not cover anything shaped like an RNN cell: one LSTM step
# reads `x, h, c, W, R, B` and writes `h'/c'`. Every real interchange format states a node as a list
# of input references and a list of output references -- ONNX `NodeProto` has
# `repeated string input/output`, a TFLite node carries a tensor-index array -- so the variadic form
# is the de facto shape and the fixed three was our own invention. v4 keeps the 24-byte header and
# the v3 slot records; only the node record grows. v2/v3 stay readable, and since the existing
# fixtures are exactly those versions, the old paths are their own regression test.
#
# v4 把节点记录改成**变长**：`in_count` 个输入后接 `out_count` 个输出，一共十个引用。v2/v3 冻住了
# 一个输出与三个具名输入（`in, w, b`），够表达单结果算子的 DAG，但不够表达任何形状像 RNN 单元
# 的东西：一步 LSTM 要读 `x, h, c, W, R, B`、写 `h'/c'`。所有真实交换格式都把节点写成"一组输入
# 引用 + 一组输出引用"——ONNX 的 `NodeProto` 是 `repeated string input/output`，TFLite 的节点带一个
# 张量下标数组——所以变长才是事实形态，固定三个反而是我们自己的发明。v4 保留 24 字节文件头与 v3
# 的槽记录，只有节点记录变长。v2/v3 继续可读，而既有夹具正是这两个版本，于是老路径自带回归。
VERSION_V4 = 4
NODE_SIZE_V4 = 60
# Ten because one LSTM step with peepholes is seven inputs (`x, h, c, W, R, B, P`) and two outputs:
# a ceiling the first real user already exceeds would be a ceiling chosen for looks.
#
# 取十是因为带窥孔的一步 LSTM 是七个输入（`x, h, c, W, R, B, P`）加两个输出：第一个真实用户就会
# 撑破的上限，只是为了好看才定的上限。
REF_MAX = 10
# Version 5 widens that array to sixteen, because the first operator that needed more was TFLite's
# fused LSTM: it reads **fifteen** operands -- the activation, four input matrices, four recurrent
# matrices, four gate biases and two carried states -- and writes one, sixteen in all. The
# alternative to widening the record was to spell the operator as a composed subgraph, and a
# subgraph cannot express a loop that carries state between steps; a format that cannot say "loop"
# cannot claim to serve sequence models. v2/v3/v4 stay readable, and since the committed fixtures
# are exactly those versions, the old paths keep their own regression.
#
# v5 把那个数组加宽到十六：第一个需要更多的算子是 TFLite 的 fused LSTM——它读**十五个**操作数
# （激活、四个输入矩阵、四个循环矩阵、四个门偏置、两个携带状态）并写一个，一共十六个。加宽记录
# 之外的另一种做法是把这个算子写成组合子图，而子图表达不了带状态的循环；一个说不出"循环"的格式
# 也就不能声称服务序列模型。v2/v3/v4 继续可读，而既有夹具正是这几个版本，于是老路径自带回归。
VERSION_V5 = 5
# v6 is v5's record plus the two words a dilated convolution needs: same reference width,
# eight bytes longer. The version says what the file contains, not what wrote it.
#
# v6 就是 v5 的记录多两个词（扩张卷积用）：引用宽度相同、长八个字节。版本说的是文件里有
# 什么，不是谁写的。
VERSION_V6 = 6
# v7 is v6's records plus two stored dtype codes for narrow floating point: 4=F16 and 5=BF16.
# Nothing else moves -- slot headers and node records keep their v6 sizes -- so an existing v6
# reader can reject a v7 image by version without guessing at a different layout. Only v7 may
# carry the new codes; a v2-v6 image that claims one is refused rather than reinterpreted.
#
# v7 就是 v6 的记录加两个窄浮点存储码：4=F16、5=BF16。别的都不动——槽头与节点记录保持 v6
# 的大小——于是既有 v6 读器可以按版本拒收 v7 映像，而不用猜布局。只有 v7 能携带新码；
# v2-v6 映像若声称自己是新码，直接拒绝而不是重新解释。
VERSION_V7 = 7
NODE_SIZE_V5 = 84
NODE_SIZE_V6 = 92  # v5's 84 B plus `dilation_h` and `dilation_w`
NODE_SIZE_V7 = 92  # v7 keeps v6's records; only stored dtype codes 4/5 are new
REF_MAX_V5 = 16
DTYPE_F32 = 1
DTYPE_I8 = 2
DTYPE_I32 = 3
DTYPE_F16 = 4
DTYPE_BF16 = 5
ELEM_SIZE = {DTYPE_F32: 4, DTYPE_I8: 1, DTYPE_I32: 4, DTYPE_F16: 2, DTYPE_BF16: 2}
SUPPORTED_VERSIONS = (VERSION_V2, VERSION, VERSION_V4, VERSION_V5, VERSION_V6, VERSION_V7)


def node_size_for(version: int) -> int:
    """Fixed node-record size for a supported graph version."""
    if version >= VERSION_V7:
        return NODE_SIZE_V7
    if version == VERSION_V6:
        return NODE_SIZE_V6
    if version == VERSION_V5:
        return NODE_SIZE_V5
    if version == VERSION_V4:
        return NODE_SIZE_V4
    return NODE_SIZE
QUANT = {"none": 0, "tensor": 1, "channel": 2,
         # A **packed** payload: one int8 element holds two values, and the scale
         # table travels in a slot of its own. The record says only "four bits
         # per value, one scale per group"; the group size is derived from the
         # two extents (`n` and the table's length), which is why a record and a
         # table that disagree about the group count is a shape error and not a
         # silent misread.
         #
         # **打包**载荷：一个 int8 元素装两个值，scale 表走自己的槽。记录只说"每个值
         # 四比特、每组一个 scale"；组大小由两个范围（`n` 与表长）推出，这正是"记录
         # 与表对组数各说各话"成为形状错误、而不是静默误读的原因。
         "group": 3}
NO_SLOT = 0xFFFFFFFF
HEADER_SIZE = 24
NODE_SIZE = 36
SLOT_HEADER_SIZE = 44
# v3: name[16] + dtype + rank + dims[4] + byte_len + quant_kind + 3 reserved + scale +
# zero_point + channel_scale_count = 60 bytes, followed by the payload and then that many f32
# per-channel scales. The scales come after the payload rather than in a slot of their own so a
# quantised tensor and its parameters cannot be separated by an editing mistake.
#
# v3：name[16] + dtype + rank + dims[4] + byte_len + quant_kind + 3 保留 + scale + zero_point +
# channel_scale_count = 60 字节，其后是载荷，再其后是同样数量的 f32 逐通道 scale。scale 放在
# 载荷之后而不是另立一个槽，是为了让量化张量与它的参数不会因为一次误编辑而分开。
SLOT_HEADER_SIZE_V3 = 60

OP = {"input": 0, "conv2d": 1, "max_pool2d": 2, "mean_hw": 3, "fc": 4, "mul": 5, "add": 6,
      # A **single-axis** slice: `p = (axis, start, end, step)`, with `end = 0xFFFFFFFF` meaning
      # "to the end of that axis" and `step = 0` meaning 1. The operator itself takes many axes;
      # the node vocabulary deliberately carries the one-axis case only, because a node has four
      # parameters and the multi-axis form needs four arrays. Saying the subset out loud beats a
      # node whose parameters silently outgrew their meaning.
      #
      # **单轴** slice：`p = (轴, 起点, 终点, 步长)`，`end = 0xFFFFFFFF` 表示"到该轴末尾"，
      # `step = 0` 表示 1。算子本身支持多条轴；节点词表刻意只带单轴，因为一个节点只有四个参数，
      # 而多轴形式需要四个数组。把子集说出来，好过让参数悄悄超出它的含义。
      "slice": 7,
      # The layout and reduction families. All four parameters are u32, so the multi-value operands
      # are packed and the packing is written down here rather than guessed at each site:
      #   transpose  p = (rank, perm packed as four 3-bit fields, 0, 0)
      #   concat     p = (axis, 0, 0, 0); the two inputs are `in` and `w`
      #   resize     p = (mode, out dims packed as four 8-bit fields, 0, 0)
      #   softmax    p = (axis, 0, 0, 0)
      #   layernorm  p = (first normalised axis, epsilon as float bits, 0, 0)
      # A packing constraint is a real limit and it is stated: a permutation needs 3 bits per axis
      # (rank <= 4), and a resized extent needs 8 bits (<= 255 per axis).
      #
      # 布局族与归约族。四个参数都是 u32，所以多值操作数要打包，而打包规则写在这里而不是让每个
      # 站点自己猜：transpose 3 位/轴（秩 ≤ 4），resize 8 位/轴（每轴 ≤ 255）。打包带来的限制
      # 是真实存在的，因此写出来。
      "transpose": 8, "concat": 9, "resize": 10, "softmax": 11, "layer_norm": 12,
      # The first operator that needs the variadic record: `inputs = [x, h, c, w, r, b]` plus an
      # optional `p` for the peepholes, in ONNX's own order, `outputs = [h', c']`, and
      # `p = (hidden, dirs, clip as float bits, 0)`. An optional `b`/`p` is simply absent from the
      # input list, which is how this format says "not specified" -- the same thing ONNX says by
      # omitting a trailing optional input.
      #
      # 第一个需要变长记录的算子：`inputs = [x, h, c, w, r, b]` 再加可选的 `p`（窥孔），顺序就是
      # ONNX 的；`outputs = [h', c']`；`p = (hidden, dirs, clip 的 float 位, 0)`。可选的 `b`/`p`
      # 直接从输入列表里缺席，这就是本格式表达"未指定"的方式——与 ONNX 省略尾部可选输入是同一件
      # 事。
      "lstm": 13,
      # B1 (gaps G-209/G-210): the four elemental operators the 149-model census asked for
      # after add/mul. They are the same record shape as `add`/`mul` -- two operands, `p[0] == 0`
      # for same-shape and `p[0] == 1` for one factor per channel -- so the codes are appended
      # here and nothing about the record layout changes. Appended rather than inserted: a blob
      # written before this line must keep decoding to the same graph.
      #
      # B1（gaps G-209/G-210）：149 个模型清单在 add/mul 之外要的四个逐元素算子。它们的记录形状与
      # `add`/`mul` 相同——两个操作数，`p[0] == 0` 同形状、`p[0] == 1` 每通道一个因子——所以这里
      # 只是追加编码，记录布局一字未改。**追加**而不是插入：这行之前写下的 blob 必须仍解码成同一张图。
      "sub": 14, "maximum": 15, "minimum": 16, "div": 17,
      # Constant padding. The record's four u32 are exactly enough for a rank-4 tensor if each
      # axis's two pad amounts share one word: `p[a] = before << 16 | after`. The limit that buys
      # is stated rather than discovered -- rank <= 4 and each amount < 65536, which is the same
      # "pack it and write the packing down" rule transpose/resize already follow.
      #
      # 常量填充。一条记录只有四个 u32，而秩 4 的张量每条轴两个填充量，正好可以共用一个字：
      # `p[a] = before << 16 | after`。这个代价写出来而不是留给人撞：秩 ≤ 4、每个量 < 65536，
      # 与 transpose/resize 已有的"打包就把打包规则写下来"是同一条规矩。
      "pad": 18,
      # The fused LSTM: fifteen operands plus one output, which is why v5 exists.
      # fused LSTM：十五个操作数加一个输出，v5 就是为它存在的。
      "lstm_fused": 19,
      # Transpose convolution, `inputs = [input, filter, bias?]`, `outputs = [output]`. The four
      # parameters pack the geometry in pairs, the same way `pad` packs its amounts:
      #   p[0] = kernel_h << 16 | kernel_w
      #   p[1] = stride_h << 16 | stride_w
      #   p[2] = pad_top  << 16 | pad_bottom
      #   p[3] = pad_left << 16 | pad_right
      # The channel counts are **not** in the record: every slot carries its own extent, so the
      # input's last axis is the input channels and the output's last axis is the output channels.
      # A second copy of a number the slots already hold is a second thing that can disagree.
      #
      # 转置卷积，`inputs = [输入, 滤波器, 偏置?]`，`outputs = [输出]`。四个参数按对打包几何，与 `pad`
      # 打包填充量是同一种做法。通道数**不进**记录：每个槽自带尺寸，输入的末轴就是输入通道、输出的末轴
      # 就是输出通道。槽已经持有的数字再写一份，就是第二件可能与它分歧的东西。
      "transpose_conv": 20,
      # SVDF, `inputs = [input, weights_feature, weights_time, bias?, state]`, `outputs = [output]`,
      # `p = (num_filters, num_units, memory_size, 0)`. The **state** is the interesting operand: it
      # is written by the operator, so it must be a runtime slot -- a slot with no writer reads as a
      # graph input, which is exactly right, because a caller that wants the layer to remember
      # something has to bring the memory.
      #
      # SVDF，`inputs = [输入, 特征权重, 时间权重, 偏置?, 状态]`，`outputs = [输出]`，
      # `p = (滤波器数, 单元数, 记忆步数, 0)`。**状态**才是有意思的那个操作数：它由算子写入，所以必须是
      # 运行期槽——没有写者的槽会被读成图输入，而这正是对的：想让这一层记住东西的调用方，得自己带记忆来。
      "svdf": 21,
      # Attention, `inputs = [query, key, value]`, `outputs = [output]`, `p = (heads, scale as float
      # bits, causal, 0)`. Every extent comes from the slots -- heads from the query's first axis,
      # the row counts from the second, the head width from the third -- so the record carries only
      # what a slot cannot say: how many query heads there are, the score scale, and whether the mask
      # is causal. The scale is a **float** and travels as its bit pattern, the same way `lstm`
      # carries its clip.
      #
      # 注意力，`inputs = [查询, 键, 值]`，`outputs = [输出]`，`p = (头数, scale 的 float 位,
      # 是否因果, 0)`。所有尺寸都来自槽——头数读查询的首轴、行数读第二轴、头宽读第三轴——所以记录只
      # 携带槽说不出来的东西：几个查询头、分数缩放、以及掩码是否因果。缩放是 **float**，以位模式旅行，
      # 与 `lstm` 携带 clip 同为一种做法。
      "attention": 23,
      # One decode step: `inputs = [query, key, value, key_cache, value_cache]`, `outputs = [output]`,
      # `p = (heads, position, scale as float bits, 0)`. The caches are **written** operands, so they
      # must be persistent runtime slots: a constant cache would be a write into the blob's own bytes,
      # and a cache the caller supplies would be a place the caller can forget. `position` is static
      # per node -- a decoder therefore emits one node per step, which is what a blob is: a graph
      # specialised to one call.
      #
      # 一步解码：`inputs = [查询, 键, 值, 键缓存, 值缓存]`，`outputs = [输出]`，
      # `p = (头数, 槽位, scale 的 float 位, 0)`。缓存是**被写入**的操作数，所以必须是持久的运行期槽：
      # 常量缓存意味着往 blob 自己的字节里写，而由调用方提供的缓存则是调用方可以忘掉的地方。`position`
      # 每个节点是静态的——所以解码器按步发节点，这正是 blob 的本相：为一次调用特化的图。
      "attention_cache": 24,
      # Embedding lookup: `inputs = [table, indices]`, `outputs = [output]`, `p = (tokens, 0, 0, 0)`.
      # The **indices** are the reason this op needs a slot dtype that is not fp32: they are int32, and
      # the fp32 readers accept exactly one non-f32 dtype -- int32 -- for exactly this operand. A
      # numeric operand in int32 is still refused, so the invariant "every tensor is fp32" survives
      # where it matters and only the index channel is widened.
      #
      # 嵌入查表：`inputs = [表, 下标]`，`outputs = [输出]`，`p = (词数, 0, 0, 0)`。**下标**正是这个算子
      # 需要非 fp32 槽类型的原因：它们是 int32，而 fp32 读取器只接受一种非 f32 类型——int32——且只为
      # 这一个操作数。数值操作数用 int32 仍被拒绝，于是"每个张量都是 fp32"这条不变量在该管用的地方
      # 仍然成立，只有索引这一路被放宽。
      "embedding": 22,
      # RMS normalisation over the last axis: `inputs = [x, weight]`, `outputs = [output]`,
      # `p = (epsilon as float bits, 0, 0, 0)`. The `axis` the operator exposes is not in the record
      # because this vocabulary only ever needs the last axis -- that is what a decoder's norm is, and
      # a second spelling would be a second thing to get wrong.
      #
      # 沿末轴的均方根归一化：`inputs = [x, 权重]`，`outputs = [输出]`，`p = (epsilon 的 float 位, 0, 0, 0)`。
      # 算子暴露的 `axis` 不进记录，因为这个词表只需要末轴——解码器的归一化就是末轴，多一种写法就是多
      # 一处能弄错的地方。
      "rms_norm": 25,
      # Rotary position embedding: `inputs = [x, cos, sin]`, `outputs = [output]`,
      # `p = (positions, start, 0, 0)`. `start` is what makes a decode step expressible: the tables are
      # constants covering every position, and one step reads the row of the token it is producing.
      #
      # 旋转位置编码：`inputs = [x, cos, sin]`，`outputs = [输出]`，`p = (位置数, 起始行, 0, 0)`。
      # `start` 正是让解码一步可表达的东西：表是覆盖所有位置的常量，而一步只读它正在生成的那个词的
      # 那一行。
      "rope": 26,
      # Non-maximum suppression: `inputs = [boxes, scores]`, `outputs = [selected, count]`,
      # `p = (max_output_size, iou_threshold as float bits, score_threshold as float bits, 0)`.
      # This is the first op whose **output** is int32: boxes are `[n, 4]` in TFLite's corner order
      # `[y1, x1, y2, x2]`, `selected` is `max_output_size` int32 indices padded with `0` (TFLite's
      # own padding value, G-298), and
      # `count` is a one-element int32 slot. The bound is a node parameter precisely because a
      # static-shape format cannot carry a list whose length depends on the data -- that was the
      # whole objection, and `max_output_size` is the answer to it rather than a way around it.
      #
      # 非极大值抑制：`inputs = [框, 分数]`，`outputs = [选中下标, 计数]`，
      # `p = (max_output_size, iou 阈值的 float 位, 分数阈值的 float 位, 0)`。这是第一个**输出**
      # 为 int32 的算子：框是 TFLite 角点序 `[y1, x1, y2, x2]` 的 `[n, 4]`，`selected` 是
      # `max_output_size` 个 int32 下标、未用填 `0`（TFLite 自己的填充值，G-298），`count` 是一元
      # int32 槽。上界之所以是节点
      # 参数，正是因为静态形状格式载不动"长度随数据变"的列表——那本来就是全部反对意见，而
      # `max_output_size` 是对它的回答，不是绕开它。
      "nms": 27,
      # A **declaration**, not an operator: `inputs = [slot...]`, no outputs, and running it does
      # nothing. It exists because "a blob's output is its last node's" cannot say `boxes` *and*
      # `scores`, which is every detector. Append-only like every code above it: a blob with no
      # `output` node keeps the old meaning byte for byte (G-304).
      #
      # 一个**声明**而不是算子：`inputs = [槽...]`、无输出、跑它什么也不做。它存在的原因是"blob 的输出
      # 就是最后一个节点的输出"说不出 `boxes` **和** `scores`，而那是每张检测器图都有的事。与上面每个
      # 码一样是追加：没有 `output` 节点的 blob 逐字节保留旧含义（G-304）。
      "output": 28,
      # The fused activation as an **operator**: `in = 激活前的槽`, `out = 激活后的槽`, and the
      # node's `act` attribute says which curve. It exists because a fused activation runs **in
      # place** under the tensor's own step, so a bounded curve (`sigmoid`) can only ever store its
      # result on the step that its *input* needed -- 2.09/127 for a class head, i.e. 60 levels where
      # 255 are available. Naming the curve as a node lets the emitter give it a slot sized on the
      # range it actually produces, which the attribution measured as the whole remaining gap
      # (G-365). Appended like every code above it: a blob without this op keeps its old meaning.
      #
      # 作为**算子**的融合激活：`in = 激活前的槽`、`out = 激活后的槽`，节点上的 `act` 属性说明是哪条曲线。
      # 它存在的原因：融合激活是在张量自己的步长下**就地**跑的，所以有界曲线（`sigmoid`）只能用它的
      # **输入**需要的步长来存结果——分类头是 2.09/127，即 255 级里只用到 60 级。把曲线写成节点，发射器
      # 就能给它一个按实际产出范围定尺寸的槽，而归因测量指出那正是剩余差距的全部（G-365）。
      # 与上面每个码一样是追加：没有这个算子的 blob 保留旧含义。
      "activation": 29,
      # The two boundary operators (ADR-011): the only nodes whose input and output dtypes
      # differ, so the only place a mixed-precision graph changes type. Appended like every
      # code above them. The **host** reader has arms for both; the C reader on a target does
      # not yet, and refuses a blob that carries them by name (`KAT_BLOB_ERR_OP`) rather than
      # running it wrongly -- the honest state until the second arm lands.
      #
      # 两个边界算子（ADR-011）：唯一「输入与输出 dtype 不同」的节点，也就是混合精度图唯一
      # 换类型的地方。与上面每个码一样是追加。**宿主**读取器两条臂都有；目标上的 C 读取器还
      # 没有，它会按名拒绝带这两个码的 blob（`KAT_BLOB_ERR_OP`），而不是跑错——这是第二条臂
      # 落地之前的诚实状态。
      "quantize": 30, "dequantize": 31,
      # A rank-2 product whose second operand is **not** a static weight: `inputs = [a, b]`,
      # `outputs = [out]`, `p = (m, k, n, transpose_b)`. `fc` already covers the case where the
      # second operand is an `[out][in]` weight; this code is for the other case -- the one a
      # segmentation head needs, where the prototype matrix is another node's output. The three
      # extents travel in the record because an operand that arrived through a rank-changing
      # `Reshape` still carries its producer's rank in the slot, and the product is the only place
      # that knows what shape it means -- the same reason `conv2d` carries its kernel and strides.
      #
      # 秩 2 的乘积，其第二操作数**不是**静态权重：`inputs = [a, b]`、`outputs = [out]`、
      # `p = (m, k, n, transpose_b)`。`fc` 已经覆盖了第二操作数是 `[out][in]` 权重的情形；
      # 这个码是给另一种情形的——分割头需要的那一种，原型矩阵是另一个节点的输出。三个尺寸放在记录里，
      # 是因为穿过改秩 `Reshape` 的操作数在槽里仍带着生产者的秩，而乘积是唯一知道它要什么形状的地方——
      # 与 `conv2d` 自带核尺寸和步长同一个理由。
      "matmul": 32,
      # Leaky ReLU as a **node**: `inputs = [x, alpha]`, `outputs = [y]`, no parameters. The
      # slope travels as a single-element operand rather than as an attribute, because the
      # kernel contract carries it as `inputs[1]` (a fourth argument to `infr_act_f32_fn` would
      # change every activation body in every tier to serve one operator). Appended like every
      # code above it: a blob without this op keeps its old meaning.
      #
      # 作为**节点**的 leaky ReLU：`inputs = [x, alpha]`、`outputs = [y]`、无参数。斜率作为单元素
      # 操作数旅行而不是属性，因为内核契约就是把它当 `inputs[1]` 收的（给 `infr_act_f32_fn` 加
      # 第四个参数会为了一个算子改动每一档里每一个激活体）。与上面每个码一样是追加：不带这个算子
      # 的 blob 保留旧含义。
      "leaky_relu": 33,
      # A 256-entry byte table indexed by the unsigned value of an int8 element: the op the
      # `lut` kernel implements, and the one a calibated activation is folded into offline.
      #
      # 一张按 int8 元素的无符号值索引的 256 项字节表：`lut` 内核实现的算子，也是标定过的激活
      # 离线折成的那个东西。
      "lut": 34,
      # Appended after `lut` for the same reason `lut` was appended: a blob written
      # before this line must keep decoding to the same graph. The nine operators
      # above are the vocabulary a customer's blob may name; this one is named by a
      # fixture whose **whole point** is the four-bit packing, so it is a format
      # word rather than a parameter of `dequantize`.
      #
      # 接在 `lut` 之后追加，理由与当年追加 `lut` 相同：这一行之前写出的 blob 必须仍解
      # 成同一张图。上面那些是客户的 blob 可以点名的词表；这一个被一份夹具点名，而那份
      # 夹具的**全部意义**就是四比特打包，所以它是一个格式词、而不是 `dequantize` 的参数。
      "dequantize_i4": 35,
      # Two equal halves along one axis: `p = (axis, 0, 0, 0)`, two outputs. Appended last for the
      # same reason every code above was: a blob written before this line must keep decoding to the
      # same graph. Two and not N because the shape that needs it -- YOLOv8's C2f block -- splits the
      # channel axis in half and concatenates the halves back together.
      #
      # 沿一条轴切成两个相等的半：`p = (axis, 0, 0, 0)`，两个输出。接在最后追加，理由与上面每个码
      # 相同：这一行之前写出的 blob 必须仍解成同一张图。两路而不是 N 路，因为需要它的那个形状
      # ——YOLOv8 的 C2f 块——就是把通道轴对半切开、再把两半拼回去。
      "split": 36,
      }
# The node's fused-activation attribute. `silu` is a **spelling** of `sigmoid` followed by `mul`, not a
# fourth logistic curve: it is here because a detector node's activation is an attribute, and a graph
# that spells the product as a separate node has one more place to get the operand order wrong.
#
# 节点上的融合激活属性。`silu` 是 `sigmoid` 接 `mul` 的一个**写法**，不是第四条逻辑曲线：它在这里是
# 因为检测器节点的激活是一个属性，而把乘积写成单独节点的图，多了一处会把操作数顺序写错的地方。
ACT = {"none": 0, "relu": 1, "relu_n1_to_1": 2, "relu6": 3, "tanh": 4, "sign_bit": 5,
       "hard_swish": 6, "hard_sigmoid": 7, "silu": 8, "sigmoid": 9}


def short_name(name: str) -> str:
    """A slot name that fits the 16-byte field, still distinguishable.

    The field is diagnostic: the node table refers to slots by index, so nothing looks a name up
    at run time. But a real export's names are framework paths (`features.0.0.weight`), and a
    blob whose slots are all `features_0_0` is a blob nobody can debug. So the rule is: keep as
    much of the front as fits, then a `~` and four hex digits of the name's sha1 -- the same
    name always shortens to the same string, and two names that collide in their first ten
    characters almost certainly differ in the hash.

    Names that already fit are returned unchanged, which is why every blob written before this
    rule existed is byte-identical afterwards.

    字段是给人看的：节点表按**下标**引用槽，运行期没有谁按名字查找。但真导出的名字是框架路径
    （`features.0.0.weight`），若全部压成 `features_0_0`，这个 blob 就没人能调了。规则是：能放
    多少放多少前缀，再补一个 `~` 和名字 sha1 的四位十六进制——同名总是缩成同一串，前十个字符
    撞车的两个名字几乎一定在哈希上分开。

    本来就放得下的名字原样返回，所以这条规则之前写下的每个 blob 都逐字节不变。
    """
    if len(name.encode("ascii")) <= 15:
        return name
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:4]
    return name[:10] + "~" + digest


# A slot's flags live in the first of the three bytes the v3+ header reserved. Bit 0 means
# **persistent**: the graph owns that buffer across calls, so it is not a caller input and the
# executor must not treat it as one. Zero is what every blob written before this line carries, so
# nothing that exists changes meaning.
#
# 槽的标志放在 v3+ 头部预留的三个字节里的第一个。位 0 表示**持久**：那块缓冲区跨调用由**图**持有，
# 所以它不是调用方输入，执行器也不能当它是。这一行之前写下的每个 blob 都携带零，所以既有产物没有
# 任何东西改变含义。
SLOT_FLAG_PERSISTENT = 1

# Bit 1 means **the payload is already in `K_MAJOR_TILE4` order** -- the layout `infr_weight_layout`
# names and the ARM fp32 dense body reads with `vld4q_f32`. Writing it at import time is the whole
# point of P5.1: the runtime currently packs a copy on every call (0.036 instructions per MAC,
# gaps G-643), and a blob that says the order up front lets the executor skip that copy. A body
# that does not know the flag answers `ROW_MAJOR`, which is why the flag must live beside the
# layout enum rather than in a tool-private table.
#
# 位 1 表示**载荷已经是 `K_MAJOR_TILE4` 顺序**——`infr_weight_layout` 命名的、ARM fp32 稠密体用
# `vld4q_f32` 读的那种。导入期就写好它正是 P5.1 的全部意义：运行时现在每次调用都打一份拷贝
# （0.036 条/MAC，gaps G-643），而一个把顺序写在前面的 blob 能让执行器跳过那次拷贝。不认识该位
# 的体只答 `ROW_MAJOR`，这也正是这个位必须和布局枚举放在一起、而不是放进工具私有表里的原因。
SLOT_FLAG_WEIGHT_TILE4 = 2


def tile4_pack(weights, rows: int, k: int) -> bytes:
    """Repack `[rows][k]` row-major fp32 into `K_MAJOR_TILE4` order.

    The order is the one `src/runtime/conv2d.cpp` writes at runtime and `src/kernel/arm_neon/fc.c`
    reads: tile `(rb, kb)` holds four rows by four elements, and inside a tile the float at
    `k*4 + rr` is row `rb*4 + rr`, element `kb*4 + k`. Both `rows` and `k` must be multiples of
    four -- the body's condition, so a blob that does not satisfy it must not carry the flag.

    顺序就是 `src/runtime/conv2d.cpp` 运行期写、`src/kernel/arm_neon/fc.c` 读的那一种：块
    `(rb, kb)` 装四行乘四元素，块内第 `k*4 + rr` 个 float 是第 `rb*4 + rr` 行的第
    `kb*4 + k` 个元素。`rows` 与 `k` 都必须是四的倍数——那是体的条件，不满足的 blob 不许带这个位。
    """
    if rows % 4 or k % 4:
        raise SystemExit(f"blobfmt: tile4 needs rows and k to be multiples of 4, got {rows}x{k}")
    if len(weights) != rows * k:
        raise SystemExit(f"blobfmt: tile4 got {len(weights)} weights for {rows}x{k}")
    out = [0.0] * (rows * k)
    k_tiles = k // 4
    for rb in range(rows // 4):
        for kb in range(k_tiles):
            base = (rb * k_tiles + kb) * 16
            for kk in range(4):
                for rr in range(4):
                    out[base + kk * 4 + rr] = weights[(rb * 4 + rr) * k + kb * 4 + kk]
    return struct.pack("<%df" % len(out), *out)


def tile4_unpack(packed: bytes, rows: int, k: int) -> list:
    """The inverse of `tile4_pack`; used by the selftest to prove the two agree."""
    if len(packed) != rows * k * 4:
        raise SystemExit("blobfmt: tile4_unpack size mismatch")
    vals = list(struct.unpack("<%df" % (rows * k), packed))
    out = [0.0] * (rows * k)
    k_tiles = k // 4
    for rb in range(rows // 4):
        for kb in range(k_tiles):
            base = (rb * k_tiles + kb) * 16
            for kk in range(4):
                for rr in range(4):
                    out[(rb * 4 + rr) * k + kb * 4 + kk] = vals[base + kk * 4 + rr]
    return out


def slot(name: str, dims, payload: bytes, dtype: int = DTYPE_F32, quant=None,
         version: int = VERSION_V2, flags: int = 0) -> bytes:
    """One slot record. `payload` empty means a runtime buffer (the graph writes it).

    In v2 an empty payload meant "runtime" and a non-empty one meant "constant, 4 bytes per
    element". In v3 the element width comes from `dtype`, so an int8 constant is as expressible as
    an fp32 one, and `quant` carries the parameters that make those bytes mean something.

    v2 里"载荷为空"就表示运行期缓冲区、"非空"表示常量且每元素 4 字节。v3 的元素宽度来自
    `dtype`，所以 int8 常量和 fp32 常量一样可表达，而 `quant` 携带让这些字节有意义的那组参数。
    """
    name = short_name(name)
    raw = name.encode("ascii")
    if len(raw) > 15:
        raise SystemExit(f"blobfmt: slot name too long even after shortening: {name}")
    if len(dims) > 4:
        raise SystemExit(f"blobfmt: slot {name} has rank {len(dims)}, max 4")
    if version not in SUPPORTED_VERSIONS:
        raise SystemExit(f"blobfmt: unsupported version {version}")
    if dtype not in ELEM_SIZE:
        raise SystemExit(f"blobfmt: slot {name} has unknown dtype {dtype}")
    if dtype in (DTYPE_F16, DTYPE_BF16) and version != VERSION_V7:
        raise SystemExit(f"blobfmt: slot {name} has dtype {dtype} (F16/BF16), which needs "
                         f"v{VERSION_V7} (got v{version})")
    count = 1
    for axis in dims:
        count *= axis
    width = ELEM_SIZE[dtype]
    if payload and len(payload) != count * width:
        raise SystemExit(f"blobfmt: slot {name} payload is {len(payload)} B, dims need {count * width} B")
    padded = list(dims) + [0] * (4 - len(dims))
    if version == VERSION_V2:
        if dtype != DTYPE_F32 or quant is not None or flags != 0:
            raise SystemExit(f"blobfmt: slot {name} needs v3 for a dtype, a quantisation scheme or "
                             "flags (v2's header has no room for them)")
        return (raw.ljust(16, b"\0") +
                struct.pack("<II4II", DTYPE_F32, len(dims), *padded, len(payload)) + payload)

    kind = QUANT["none" if quant is None else quant["kind"]]
    scale = 0.0 if quant is None else float(quant.get("scale", 0.0))
    zero_point = 0 if quant is None else int(quant.get("zero_point", 0))
    channel_scales = [] if quant is None else list(quant.get("channel_scales", ()))
    # Per-channel means one scale per **outermost axis** entry, not per element: an OHWI filter
    # quantised per channel has dims[0] scales, not out_channels*kh*kw*in_per_group. Getting this
    # wrong is invisible -- the table would just be read with the wrong stride -- so it is checked.
    #
    # 逐通道指**最外层轴**每个条目一个 scale，而不是每个元素一个：逐通道量化的 OHWI 滤波器有
    # dims[0] 个 scale，不是 out_channels*kh*kw*in_per_group 个。这里写错是看不出来的——表只是
    # 被按错的步长读过去——所以要检查。
    if kind == QUANT["channel"] and len(channel_scales) != (dims[0] if dims else 0):
        raise SystemExit(
            f"blobfmt: slot {name} declares per-channel quantisation with {len(channel_scales)} "
            f"scale(s), {dims[0] if dims else 0} expected (one per outermost-axis entry)")
    return (raw.ljust(16, b"\0") +
            struct.pack("<II4II", dtype, len(dims), *padded, len(payload)) +
            struct.pack("<BBBBfiI", kind, flags, 0, 0, scale, zero_point, len(channel_scales)) +
            payload + struct.pack(f"<{len(channel_scales)}f", *channel_scales))


def encode_node(index_of, node, version: int = VERSION_V2) -> bytes:
    """One node record. Slot references are names here and indices on disk.

    A v4 node names its operands as two lists, `inputs` and `outputs`; that is the whole point of
    the version, so the old `in`/`out`/`w`/`b` spelling is refused rather than translated. A node
    with two spellings is what this format has spent three versions avoiding.

    v4 节点把操作数写成 `inputs` 与 `outputs` 两个列表；这正是这个版本的全部理由，所以旧的
    `in`/`out`/`w`/`b` 写法被拒绝而不是被翻译——一个节点两种写法，恰好是这套格式用三个版本一直
    在避免的事。
    """
    def ref(key):
        name = node.get(key)
        return NO_SLOT if name is None else index_of[name]

    if version not in SUPPORTED_VERSIONS:
        raise SystemExit(f"blobfmt: unsupported version {version}")
    if version >= VERSION_V4:
        # `>=` and not `==`: v6 has v5's sixteen references. Spelling it as equality is what gave
        # v6 ten of them in the first attempt -- a 68-byte record no reader size matched.
        #
        # 用 `>=` 而不是 `==`：v6 与 v5 同样是十六个引用。写成相等正是第一次尝试里给了 v6 十个
        # 引用的原因——68 字节的记录，任何读者的尺寸都对不上。
        limit = REF_MAX_V5 if version >= VERSION_V5 else REF_MAX
        inputs = list(node.get("inputs", ()))
        outputs = list(node.get("outputs", ()))
        # Remembered before the upward translation below, because "one spelling per node" can only
        # be checked against what the caller actually wrote.
        # 在下面的向上翻译之前先记住，因为"一个节点只用一种写法"只能对着调用方**本来写的**检查。
        spelled_variadic = bool(inputs)
        # The `input` node is written in the v2/v3 spelling (`out`) by both front ends, because it
        # has no operands to list. Accepting that spelling for this one operator keeps the callers
        # from having to know which version their blob will end up being.
        # `input` 节点由两个前端按 v2/v3 的写法（`out`）给出，因为它没有操作数可列。只对这一个算子
        # 接受那种写法，调用方就不必知道自己最终会写出哪个版本。
        if node["op"] == "input" and not outputs and "out" in node:
            outputs = [node["out"]]
        # The v2/v3 spelling is translated **up** rather than refused: a graph that carries one
        # operator needing the wide record still has ordinary nodes written the old way, and making
        # every caller spell every node twice would be a second way to say the same thing. The rule
        # that survives is "a node uses one spelling, not two", which is checked below.
        #
        # v2/v3 的写法是**向上翻译**而不是拒绝：一张图里即便有一个需要宽记录的算子，其余普通节点仍
        # 是旧写法，让每个调用方把每个节点都拼两遍就是同一个东西的第二种说法。保留下来的规则是
        # "一个节点只用一种写法"，那一条在下面检查。
        if not inputs and "in" in node:
            # `is not None` and not just "the key is there": a node written the v2/v3 way carries
            # `"b": None` when it has no bias, and the v2 writer turns that None into `NO_SLOT`.
            # Copying the key straight into the operand list makes it a *reference* instead, and
            # the first wide-record graph with a bias-free conv died on `KeyError: None` -- a
            # message that names nothing, which is what made it worth fixing here rather than at
            # the call site.
            #
            # 用 `is not None` 而不只是"键在"：按 v2/v3 写法给出的节点没有偏置时带着 `"b": None`，
            # v2 写入器会把这个 None 变成 `NO_SLOT`。把键直接抄进操作数表，它就变成一条**引用**，
            # 于是第一张带"无偏置卷积"的宽记录图死于 `KeyError: None`——一条什么都没点名的消息，
            # 这也正是值得在这里修、而不是在调用点修的原因。
            inputs = [node[key] for key in ("in", "w", "b") if node.get(key) is not None]
            if not outputs and node.get("out") is not None:
                outputs = [node["out"]]
        # The `input` node is the one with no operands: it names the slot the graph starts from.
        # Every other operator needs at least one, and the decoder enforces that per-op.
        # `input` 节点是唯一没有操作数的：它点名图从哪个槽开始。其余算子至少要有一个，解码器按算子
        # 分别检查。
        # An `output` declaration names the slots that are the answer and produces none: it is the
        # one operator whose `outputs` list is empty, because satisfying it *is* producing the
        # graph's answer rather than a tensor (G-304).
        #
        # `output` 声明点名"哪些槽是答案"、自己不产出任何槽：它是唯一 `outputs` 为空的算子，因为
        # 满足它就是产出**图的答案**，而不是产出一个张量（G-304）。
        declares_only = node["op"] == "output"
        if (not inputs and node["op"] != "input") or (not outputs and not declares_only):
            raise SystemExit(f"blobfmt: v{version} node {node.get('op')} needs both `inputs` and `outputs`")
        if len(inputs) + len(outputs) > limit:
            raise SystemExit(f"blobfmt: v{version} node {node.get('op')} has {len(inputs) + len(outputs)} "
                             f"references, max {limit}")
        for old_key in (("in", "w", "b") if node["op"] == "input" else ("in", "out", "w", "b")):
            if old_key in node and spelled_variadic:
                raise SystemExit(f"blobfmt: v{version} node {node.get('op')} uses the v2/v3 `{old_key}` spelling")
        refs = [index_of[name] for name in inputs] + [index_of[name] for name in outputs]
        refs += [NO_SLOT] * (limit - len(refs))
        tail = struct.pack("<4I", *node.get("p", (0, 0, 0, 0)))
        if version >= VERSION_V6:
            tail += struct.pack("<2I", *node.get("dil", (1, 1)))
        return (struct.pack("<BBBB", OP[node["op"]], ACT[node.get("act", "none")], len(inputs), len(outputs)) +
                struct.pack(f"<{limit}I", *refs) + tail)

    return (struct.pack("<BBH", OP[node["op"]], ACT[node.get("act", "none")], 0) +
            struct.pack("<IIII", ref("in"), ref("out"), ref("w"), ref("b")) +
            struct.pack("<4I", *node.get("p", (0, 0, 0, 0))))


def build(slot_specs, nodes, version: int = VERSION_V2) -> bytes:
    """Assemble a blob. `slot_specs` is an ordered list of
    `(name, dims, payload)` in v2 or `(name, dims, payload, dtype, quant)` in v3.

    v3 的槽规格多两项：`(name, dims, payload, dtype, quant)`。
    """
    if version not in SUPPORTED_VERSIONS:
        raise SystemExit(f"blobfmt: unsupported version {version}")
    index_of = {spec[0]: i for i, spec in enumerate(slot_specs)}
    parts = []
    for spec in slot_specs:
        if len(spec) == 3:
            parts.append(slot(spec[0], spec[1], spec[2], version=version))
        else:
            # A sixth element, when present, is the slot's flags -- `SLOT_FLAG_PERSISTENT` for a
            # buffer the graph keeps across calls.
            #
            # 第六个元素（如果给出）是槽的标志——跨调用由图持有的缓冲区写 `SLOT_FLAG_PERSISTENT`。
            parts.append(slot(spec[0], spec[1], spec[2], dtype=spec[3], quant=spec[4],
                              version=version, flags=spec[5] if len(spec) > 5 else 0))
    slot_bytes = b"".join(parts)
    node_bytes = b"".join(encode_node(index_of, node, version) for node in nodes)
    return (MAGIC + struct.pack("<IIII", version, len(nodes), len(slot_specs), 0) +
            node_bytes + slot_bytes)


def walk_slots(data: bytes):
    """Every slot, decoded, as a list of dicts -- the one place that knows both header layouts.

    v2 and v3 differ in exactly two ways: the slot header is 44 bytes instead of 60, and there is
    no dtype or quantisation record. Both are handled here, so a caller never sees the difference
    and a second reader cannot grow its own idea of what a version means.

    v2 与 v3 只差两处：槽头 44 字节而不是 60，以及没有 dtype 与量化记录。两处都在这里处理，
    调用方看不到差异，第二个读取器也不会长出自己的一套"版本是什么"的理据。
    """
    if len(data) < HEADER_SIZE or data[:8] != MAGIC:
        raise SystemExit("blobfmt: not an INFRKAT blob")
    version, node_count, slot_count, reserved = struct.unpack_from("<IIII", data, 8)
    if version not in SUPPORTED_VERSIONS:
        raise SystemExit(f"blobfmt: unsupported version {version} (this reader knows v2, v3, v4, "
                         f"v5, v{VERSION_V6} and v{VERSION_V7})")
    if reserved != 0:
        raise SystemExit("blobfmt: header reserved field is not zero")
    header = SLOT_HEADER_SIZE if version == VERSION_V2 else SLOT_HEADER_SIZE_V3
    node_stride = node_size_for(version)
    offset = HEADER_SIZE
    if offset + node_count * node_stride > len(data):
        raise SystemExit("blobfmt: node table runs past the end of the blob")
    offset += node_count * node_stride
    slots = []
    for index in range(slot_count):
        if offset + header > len(data):
            raise SystemExit("blobfmt: slot header runs past the end of the blob")
        name = data[offset:offset + 16].split(b"\0", 1)[0].decode("ascii")
        dtype, rank = struct.unpack_from("<II", data, offset + 16)
        dims = list(struct.unpack_from("<4I", data, offset + 24))
        (byte_len,) = struct.unpack_from("<I", data, offset + 40)
        quant = {"kind": "none", "scale": 0.0, "zero_point": 0, "channel_scales": [], "flags": 0}
        if version >= VERSION:
            kind, flags, _r1, _r2, scale, zero_point, channel_count = struct.unpack_from(
                "<BBBBfiI", data, offset + 44)
            quant = {
                "kind": {0: "none", 1: "tensor", 2: "channel", 3: "group"}.get(kind, f"kind{kind}"),
                "scale": scale,
                "zero_point": zero_point,
                "channel_scales": [],
                "flags": flags,
            }
        else:
            channel_count = 0
        offset += header
        payload_at = offset
        if offset + byte_len > len(data):
            raise SystemExit(f"blobfmt: slot {name} payload runs past the end of the blob")
        offset += byte_len
        if channel_count:
            if offset + (channel_count * 4) > len(data):
                raise SystemExit(f"blobfmt: slot {name} scale table runs past the end of the blob")
            quant["channel_scales"] = list(struct.unpack_from(f"<{channel_count}f", data, offset))
            offset += channel_count * 4
        if dtype not in ELEM_SIZE:
            raise SystemExit(f"blobfmt: slot {name} has unknown dtype {dtype}")
        if version < VERSION_V7 and dtype in (DTYPE_F16, DTYPE_BF16):
            raise SystemExit(f"blobfmt: slot {name} has dtype {dtype} (F16/BF16), which needs "
                             f"v{VERSION_V7}; v{version} predates it")
        if version == VERSION_V2 and dtype != DTYPE_F32:
            raise SystemExit(f"blobfmt: slot {name} has dtype {dtype}, but v2 carries F32 only")
        count = 1
        for axis in range(rank):
            count *= dims[axis]
        if rank > 4:
            raise SystemExit(f"blobfmt: slot {name} rank {rank} exceeds 4")
        if byte_len != 0 and byte_len != count * ELEM_SIZE[dtype]:
            raise SystemExit(f"blobfmt: slot {name} byte_len disagrees with its dims")
        # `flags` is reported **twice on purpose**: under `quant`, because that is where it lives
        # on disk (the first of the three reserved bytes after the quant kind), and at the top
        # level, because `slot()` takes it as an argument of its own. A caller that reads only one
        # of the two shapes gets 0 for the other -- which is how a read-modify-write silently
        # cleared `SLOT_FLAG_PERSISTENT` and dropped a stateful graph's cross-call buffer (G-671).
        # Two names for one byte is a wart; a wart you can read from either side is worth more
        # than a wart that only answers on the side you did not look at.
        #
        # `flags` **故意报两遍**：一遍在 `quant` 下（它在磁盘上的位置），一遍在顶层（因为
        # `slot()` 把它当自己的参数收）。只读其中一种形状的调用方会在另一种上拿到 0——这正是
        # 一次读-改-写悄悄清掉 `SLOT_FLAG_PERSISTENT`、丢掉有状态图缓冲的原因（G-671）。
        # 一个字节两个名字是个瑕疵；但"两边都能读到"的瑕疵，比"只有你没看的那边才答对"的瑕疵
        # 值钱。
        slots.append({"name": name, "dtype": dtype, "rank": rank, "dims": dims,
                      "byte_len": byte_len, "payload": payload_at, "count": count,
                      "quant": quant, "flags": quant.get("flags", 0)})
    if offset != len(data):
        raise SystemExit("blobfmt: trailing bytes after the last slot")
    return version, node_count, slot_count, slots


def nodes(data: bytes):
    """`[(op, act, inputs, outputs, p)]` -- the one node decoder, for every version.

    v2/v3 nodes are translated into the same two lists rather than being special-cased by every
    caller: `in, out, w, b` becomes `inputs = [in, w, b]` (absent ones dropped) and
    `outputs = [out]`. The translation lives here, so no reader grows its own idea of what a
    version means -- the same rule `walk_slots` follows for the slot records.

    v2/v3 的节点被翻译成同样的两个列表，而不是让每个调用方各自特判：`in, out, w, b` 变成
    `inputs = [in, w, b]`（缺席的丢掉）、`outputs = [out]`。翻译放在这里，于是没有哪个读取器会
    长出自己的一套"版本是什么"的理据——与 `walk_slots` 对槽记录遵循的规则相同。
    """
    version, node_count, _slot_count, _slots = walk_slots(data)
    # Three versions carry a wide record, and v6 was added to `encode_node` without being added
    # here: a v6 image fell into the v2 branch, which read four named fields out of a record that
    # has two operand lists, and every reference came out of the wrong offset. The same defect as
    # the v6 *reader* found by `conv-dilation-blob` (G-731), one file over -- the Python side and
    # the C++ side each had one reader that learned about v6 late.
    #
    # 三个版本用的是宽记录，而 v6 加进了 `encode_node` 却没加到这里：一份 v6 映像掉进 v2 分支，从一
    # 条带两个操作数列表的记录里读四个具名字段，于是每个引用都出自错的偏移。与 `conv-dilation-blob`
    # （G-731）找到的 v6 **读取器**是同一个缺陷、隔了一个文件——Python 侧与 C++ 侧各有一个读取器晚学
    # 会了 v6。
    wide = version >= VERSION_V4
    decoded = []
    for index in range(node_count):
        if wide:
            limit = REF_MAX_V5 if version >= VERSION_V5 else REF_MAX
            stride = node_size_for(version)
            base = HEADER_SIZE + (index * stride)
            op, act, in_count, out_count = struct.unpack_from("<BBBB", data, base)
            op_name = {code: name for name, code in OP.items()}.get(op, f"<{op}>")
            # `output` is the one operator that declares without producing, so it is the one with
            # a legal `out_count` of zero.
            # `output` 是唯一"只声明不产出"的算子，所以也是唯一 `out_count` 允许为 0 的算子。
            if ((out_count == 0 and op_name != "output") or (in_count == 0 and op_name != "input")
                    or (in_count + out_count) > limit):
                raise SystemExit(f"blobfmt: v{version} node {index} declares {in_count} in / {out_count} out")
            refs = struct.unpack_from(f"<{limit}I", data, base + 4)
            for slot in refs[in_count + out_count:]:
                if slot != NO_SLOT:
                    raise SystemExit(f"blobfmt: v{version} node {index} has a reference past its counts")
            inputs = tuple(refs[:in_count])
            outputs = tuple(refs[in_count:in_count + out_count])
            params = struct.unpack_from("<4I", data, base + 4 + (limit * 4))
        else:
            base = HEADER_SIZE + (index * NODE_SIZE)
            op = data[base]
            act = data[base + 1]
            in_slot, out_slot, w_slot, b_slot = struct.unpack_from("<IIII", data, base + 4)
            inputs = tuple(ref for ref in (in_slot, w_slot, b_slot) if ref != NO_SLOT)
            outputs = (out_slot,)
            params = struct.unpack_from("<4I", data, base + 20)
        decoded.append((op, act, inputs, outputs, params))
    return decoded


def rebuild(data: bytes, transform=None) -> bytes:
    """Re-emit a blob from what `walk_slots` and `nodes` decoded.

    The two decoders were write-only in one direction until now: `walk_slots` and `nodes` hand back
    slot records and node tuples, while `build` wants `(name, dims, payload, dtype, quant, flags)`
    and nodes as **dicts naming their operands**. So "read a blob, change a slot, write it again"
    had no library path, which is why every emitter in `qa/prep` reconstructs its graph from the
    original model instead of editing a blob.

    Three translations happen here and nowhere else:

    * slot payloads are sliced out of `data` at the offsets `walk_slots` reported, because the
      format keeps payload offsets implicit -- they are found by walking, so a writer has to put
      them back in that same order;
    * a node's operand references come back from `nodes` as **slot indices** while `encode_node`
      wants **slot names**, so the index is mapped through the slot order (the order is the
      contract: `build` builds `index_of` from the spec list);
    * the activation code comes back as an integer and has to be spelled again.

    `transform(slot_dict, payload) -> (payload, dtype, quant)` is called per slot and defaults to
    the identity, which is how the round trip is proven: `rebuild(data)` must return `data` byte
    for byte, and `selftest` asserts exactly that before anything is allowed to lean on it.

    `transform` 按槽调用，默认恒等——往返就是这样被证明的：`rebuild(data)` 必须逐字节返回
    `data`，`selftest` 在任何东西敢依赖它之前先断言这一条。
    """
    version, node_total, _slot_count, slots = walk_slots(data)
    act_name = {code: name for name, code in ACT.items()}
    index_to_name = [item["name"] for item in slots]

    specs, outgoing = [], []
    for item in slots:
        payload = data[item["payload"]:item["payload"] + item["byte_len"]]
        dtype, quant = item["dtype"], item.get("quant")
        # The flags byte is carried inside the quantisation record, not beside it: `slot` takes it
        # as its own argument while `walk_slots` reports it under `quant`, so reading it from the
        # slot dict silently answers 0 -- which is how a read-modify-write used to clear
        # `SLOT_FLAG_PERSISTENT` and drop a stateful graph's cross-call buffer. Four of the
        # committed blobs (kvdecode, svdf, minimind_decode, minimind_decode_nano) differ by one to
        # four bytes for exactly this reason, and they are the stateful ones.
        #
        # 标志字节装在量化记录里，不在槽字典旁边：`slot` 把它当自己的参数收，`walk_slots` 把它
        # 报在 `quant` 下。从槽字典读只会得到 0——一次读-改-写就这样清掉
        # `SLOT_FLAG_PERSISTENT`，把一个有状态图的跨调用缓冲丢掉。四个已提交的 blob
        # （kvdecode、svdf、minimind_decode、minimind_decode_nano）正是为这个差 1–4 字节，
        # 它们也恰好都是有状态的那些。
        flags = (quant or {}).get("flags", 0) or 0
        if transform is not None:
            payload, dtype, quant = transform(item, payload)
        if version == VERSION_V2:
            # A v2 slot header has no room for any of the three, so they are forced back to the
            # defaults rather than passed through -- otherwise `slot` refuses the very blobs it
            # just decoded, and a `transform` that changed a dtype would be silently ignored
            # instead of impossible.
            #
            # v2 的槽头放不下这三样，所以强制回到默认值；否则 `slot` 会拒收它刚解出来的 blob，
            # 而一个改了 dtype 的 `transform` 会变成"被悄悄忽略"而不是"根本做不到"。
            dtype, quant, flags = DTYPE_F32, None, 0
        specs.append((item["name"], item["dims"][:item["rank"]], payload, dtype, quant, flags))
        outgoing.append(item["name"])

    # `nodes` hands the operator back as its **code**, not its name (it resolves the name only to
    # validate the operand counts), so the code is mapped here rather than at every call site.
    # `nodes` 把算子交回的是**编码**而不是名字（它只在检查操作数个数时把名字解出来），所以
    # 就在这里换回名字，而不是让每个调用点各换一次。
    op_name = {code: name for name, code in OP.items()}
    # The v6 record carries two words after its parameters, and `nodes` hands back only the four
    # parameters -- so the round trip wrote the default `(1, 1)` and lost the dilation. Measured on
    # the committed v6 fixture: 988 bytes both ways, **two bytes** different, both the dilation. A
    # length-equal round trip that silently forgets the one field the version was added for is the
    # worst kind, which is why this is decoded here rather than left to the encoder's default.
    #
    # v6 记录在四个参数之后还有两个词，而 `nodes` 只交回那四个参数——于是往返写回了默认的 `(1, 1)`、
    # 把 dilation 丢了。实测于已提交的 v6 夹具：两次都是 988 字节，**两个字节**不同，都是 dilation。
    # 一个长度相等、却静静忘掉这个版本唯一新增字段的往返是最糟的那种，所以这里自己解它，而不是靠写器
    # 的默认值。
    dilations = []
    if version >= VERSION_V6:
        for index in range(node_total):
            base = HEADER_SIZE + (index * node_size_for(version))
            dilations.append(struct.unpack_from("<2I", data, base + 4 + (REF_MAX_V5 * 4) + 16))
    decoded = []
    for position, (op, act, inputs, outputs, params) in enumerate(nodes(data)):
        spell = {"op": op if isinstance(op, str) else op_name[op],
                 "act": act_name.get(act, "none"),
                 "p": tuple(params)}
        if dilations:
            spell["dil"] = dilations[position]
        if version >= VERSION_V4:
            spell["inputs"] = [index_to_name[ref] for ref in inputs]
            spell["outputs"] = [index_to_name[ref] for ref in outputs]
        else:
            # v2/v3 nodes have **no operand list**: they have four named fields, and `encode_node`
            # reads only those names for these versions. Handing it `inputs`/`outputs` leaves all
            # four as "absent" and silently writes NO_SLOT into every operand -- the round trip
            # then has the right length and the wrong references, which is exactly the kind of
            # failure this selftest exists to catch.
            #
            # v2/v3 节点**没有操作数列表**：它们是四个具名字段，`encode_node` 在这些版本上只读那
            # 几个名字。把 `inputs`/`outputs` 交给它就是让四个字段全部"缺席"、于是每个操作数都
            # 被悄悄写成 NO_SLOT——往返的长度对、引用全错，正是这个自检要抓的那种失败。
            names = [index_to_name[ref] for ref in inputs]
            spell["in"] = names[0] if names else None
            spell["w"] = names[1] if len(names) > 1 else None
            spell["b"] = names[2] if len(names) > 2 else None
            spell["out"] = index_to_name[outputs[0]] if outputs else None
        decoded.append(spell)
    return build(specs, decoded, version=version)


def rebuild_check() -> int:
    """`rebuild` on a file whose bytes we know must give those bytes back.

    A round trip that is merely self-consistent proves nothing -- a writer and a reader can share
    the same misunderstanding. So the check is against the committed blobs themselves: for every
    `.blob` under `test_package/resources/kat`, `rebuild(read(path)) == read(path)`.

    自洽的往返什么也证明不了——写器和读器可以共享同一个误解。所以检查对着已提交的 blob 本身。
    """
    root = pathlib.Path(__file__).resolve().parents[2] / "test_package" / "resources" / "kat"
    if not root.is_dir():
        return 0
    seen = same = 0
    failures = 0
    for path in sorted(root.rglob("*.blob")):
        original = path.read_bytes()
        seen += 1
        # Two magics live in this directory and both are fixtures: `INFRKAT` is a bare graph, and
        # `INFR` is a container whose GRAPH section is that same graph. Only the graph is this
        # module's to rebuild -- the other sections carry a plan, state and a checksum, and
        # rebuilding them would compare a layout decision with itself. The first version of this
        # loop only knew the bare magic, so the day a container fixture arrived (the v6 dilation
        # image) the self-test went red and stayed red, which is how this was found.
        #
        # 这个目录里住着两种 magic，两种都是夹具：`INFRKAT` 是裸图，`INFR` 是容器、它的 GRAPH 段就是
        # 同一张图。能由本模块重建的**只有图**——其它段装的是内存计划、状态与校验和，重建它们等于拿一个
        # 布局决策跟它自己比。这个循环的第一版只认裸 magic，于是第一份容器夹具（v6 扩张映像）到货那天
        # 自检就红了、而且一直红着——这个缺陷就是这么被发现的。
        payload = original
        inner = path.name
        # `INFRKAT\0` and `INFR` share their first four bytes, so the container test has to be
        # "the container magic and **not** the graph magic" -- testing the four bytes alone sent
        # every bare graph through `container_sections` and read a container version out of the
        # `KAT\0` bytes (measured: 45 fixtures, version 16715).
        #
        # `INFRKAT\0` 与 `INFR` 共享前四个字节，所以容器判据必须是"容器 magic 且**不是**图 magic"——
        # 只看那四个字节会让每份裸图都进 `container_sections`、并从 `KAT\0` 里读出一个容器版本
        # （实测：45 份夹具，版本号 16715）。
        if original[:4] == CONTAINER_MAGIC and not original.startswith(MAGIC):
            try:
                graphs = [body for kind, _flags, body in container_sections(original)
                          if kind == SECTION_GRAPH]
            except SystemExit as exc:
                print(f"[blobfmt:selftest] FAIL container {path.name}: {exc}")
                failures += 1
                continue
            if len(graphs) != 1:
                print(f"[blobfmt:selftest] FAIL container {path.name}: {len(graphs)} GRAPH "
                      f"section(s), which a fixture cannot be")
                failures += 1
                continue
            payload = graphs[0]
            inner = f"{path.name}[GRAPH]"
        try:
            again = rebuild(payload)
        except SystemExit as exc:
            print(f"[blobfmt:selftest] FAIL rebuild {inner}: {exc}")
            failures += 1
            continue
        if again == payload:
            same += 1
        else:
            print(f"[blobfmt:selftest] FAIL rebuild {path.relative_to(root)} is not byte-identical "
                  f"({len(original)} -> {len(again)} B)")
            failures += 1
    if failures:
        return failures
    print(f"[blobfmt:selftest] PASS rebuild round trip {same}/{seen} byte-identical")
    return 0


def parse_constants(data: bytes) -> dict:
    """The constant fp32 slots of a blob, as `{name: (float, ...)}`.

    A quantised (non-fp32) constant is refused rather than reinterpreted: this function promises
    floats, and the callers that want int8 bytes read them through `walk_slots` where the dtype is
    part of the answer.

    量化（非 fp32）常量会被拒绝，而不是被重新解释：本函数承诺返回浮点，需要 int8 字节的调用方
    走 `walk_slots`——那里 dtype 本身就是答案的一部分。
    """
    _version, _nodes, _slots, slots = walk_slots(data)
    constants = {}
    for entry in slots:
        if entry["byte_len"] == 0:
            continue  # runtime buffer: nothing to bake
        if entry["dtype"] != DTYPE_F32:
            raise SystemExit(f"blobfmt: slot {entry['name']} is not fp32")
        count = entry["byte_len"] // 4
        constants[entry["name"]] = struct.unpack_from(f"<{count}f", data, entry["payload"])
    return constants


def layout(data: bytes):
    """`(slot_counts, node_refs, ops)` -- everything a memory plan needs and nothing else.

    `slot_counts[i]` is the slot's element count, or None when the slot is a constant
    (its payload lives in the blob, i.e. it costs flash and no arena). `node_refs[j]` is
    the node's `(in, out, w, b)` with None for an absent reference; `ops[j]` is its op
    code, so a caller can find the graph's endpoints without parsing the blob twice.

    Element counts, not bytes, because that is what the fp32 callers size floats with. A caller
    that needs bytes asks `layout_bytes`.

    内存计划需要且只需要这两样：每个槽的元素数（常量槽为 None，它花 flash 不花 arena），
    以及每个节点的四个槽引用（缺省为 None）；`ops` 带上算子码，调用方找端点时不必再解析
    一遍。给的是元素数而非字节，因为 fp32 调用方就是按 float 定尺寸的；要字节的调用方问
    `layout_bytes`。
    """
    _version, _node_count, _slot_count, slots = walk_slots(data)
    node_refs = []
    ops = []
    for op, _act, inputs, outputs, _params in nodes(data):
        ops.append(op)
        node_refs.append((inputs, outputs))
    # A four-byte element is one float as far as an arena lane is concerned, so an int32 slot --
    # the embedding index list -- is counted exactly like an fp32 one. Refusing it was right while
    # "every slot is fp32" was true, and it stopped being true when a decoder's index channel
    # arrived; a narrower slot still has to ask `layout_bytes`, because there its element width is
    # genuinely a different unit.
    #
    # 四字节的元素在 arena 通道的意义上就是一个 float，所以 int32 槽——嵌入的下标表——与 fp32 槽
    # 一样计数。拒绝它在"每个槽都是 fp32"成立时是对的，而解码器带来下标通道之后那句话不再成立；
    # 更窄的槽仍然必须去问 `layout_bytes`，因为那里的元素宽度确实是另一个单位。
    for entry in slots:
        if entry["dtype"] not in (DTYPE_F32, DTYPE_I32):
            # A narrow **constant** (int8, F16, BF16) is flash only: it never takes an arena lane,
            # so the float count does not depend on its width. A runtime narrow slot is the case
            # this refusal is for -- an fp32 arena cannot be planned in elements for one of those
            # -- and the mixed-width question has to go to `layout_bytes`.
            #
            # 窄 **常量**（int8、F16、BF16）只占 flash：它从不占 arena 通道，所以 float 计数与它的
            # 宽度无关。这条拒绝针对的是运行期窄槽——fp32 的 arena 没法把那种东西按元素数规划——
            # 而混宽度的账要去问 `layout_bytes`。
            if entry["byte_len"]:
                continue
            raise SystemExit(f"blobfmt: slot {entry['name']} is {entry['dtype']}, neither fp32 nor "
                             "int32; a blob with mismatched element widths has to be sized in bytes")
    slot_counts = [None if entry["byte_len"] else entry["count"] for entry in slots]
    return slot_counts, node_refs, ops


def layout_bytes(data: bytes):
    """`(slot_bytes, slot_dtypes, node_refs, ops)` -- the same plan, sized in bytes.

    An int8 graph's arena is not a float count, so a caller that mixes dtypes cannot express its
    need in `layout`'s units. Kept separate rather than changing `layout`, because changing it
    would silently resize every existing fp32 caller's arena.

    int8 图的 arena 不是 float 个数，混用 dtype 的调用方没法用 `layout` 的单位表达需求。单独
    一份而不是改 `layout`，因为改它会静默改变每个既有 fp32 调用方的 arena 尺寸。
    """
    _version, _node_count, _slot_count, slots = walk_slots(data)
    node_refs = []
    ops = []
    for op, _act, inputs, outputs, _params in nodes(data):
        ops.append(op)
        node_refs.append((inputs, outputs))
    slot_bytes = [None if entry["byte_len"] else entry["count"] * ELEM_SIZE[entry["dtype"]]
                  for entry in slots]
    return slot_bytes, [entry["dtype"] for entry in slots], node_refs, ops


def endpoints(slot_counts, node_refs, ops):
    """`(in_floats, out_floats)` -- the extents a caller has to bring and gets back.

    A chain sizes its buffers from these instead of from constants of its own: the model
    file says how wide the input is, so the C side must not say it a second time.

    调用方要带多少个输入、拿回多少个输出。链用它来定缓冲区，而不是自己再写一遍常数：
    模型文件已经说了输入多宽，C 侧不该再说一次。
    """
    in_floats = 0
    for op, (_inputs, outputs) in zip(ops, node_refs):
        if op == OP["input"]:
            in_floats = slot_counts[outputs[0]]
            break
    # The answer is whatever the graph says it is: an `output` declaration for a graph that has one,
    # the last node's outputs otherwise -- the same two rules both executors follow, restated here
    # because this function is the third reader. It used to index the last node's first output
    # unconditionally, and a declaration **has no outputs**, so the first real two-output graph made
    # it raise `IndexError` from a place that had nothing to do with the operator being added.
    #
    # 答案就是图自己说的：有 `output` 声明时按声明，否则按最后一个节点的输出——两份执行器遵循的同
    # 两条规则，在这里再说一遍，因为这个函数是第三个读取器。它原本无条件取最后一个节点的第一个输
    # 出，而声明**没有输出**，于是第一张真的双输出图让它从一处与"新增算子"毫无关系的地方抛出了
    # `IndexError`。
    if not node_refs:
        return in_floats, 0
    ins, outs = node_refs[-1]
    if ops[-1] == OP["output"]:
        return in_floats, sum(slot_counts[ref] for ref in ins)
    return in_floats, slot_counts[outs[0]]


def graph_inputs(slot_counts, node_refs, ops):
    """Element counts of the caller's buffers, in the order the callers supply them.

    A runtime slot (no payload) that no node writes is a **graph input**: there is nowhere for its
    data to come from except the caller. That is the v4 rule, and it also describes every v2/v3
    graph, whose `input` node is the only writer of the slot it fills -- so one rule serves both
    versions. The order is ascending slot index, which is what both executors assume.

    运行期槽（无载荷）若没有任何节点写它，就是**图的输入**：它的数据只能来自调用方。这是 v4 的
    规则，而每个 v2/v3 图也符合它——那些图里 `input` 节点是它所填槽的唯一写者——于是一条规则同时
    服务两个版本。顺序按槽下标升序，这也是两份执行器共同的假设。
    """
    writers = {}
    for op, (_inputs, outputs) in zip(ops, node_refs):
        for out in outputs:
            writers.setdefault(out, set()).add(op)
    supplied = []
    for index, count in enumerate(slot_counts):
        if count is None:
            continue
        who = writers.get(index, set())
        # No writer, or every writer is the `input` pass-through, means the data can only come from
        # the caller. Anything else is computed by the graph.
        #
        # 没有写者，或者所有写者都是 `input` 这个直通节点，都意味着数据只能来自调用方；其余情况由
        # 图自己算出来。
        if not who or who == {OP["input"]}:
            supplied.append(count)
    return supplied


def plan_arena(slot_counts, node_refs) -> int:
    """Floats a first-fit allocator needs for those live ranges -- the high-water mark.

    A slot is released at the end of the node that last touches it, so node i's output
    may land on a slot whose last use was node i-1, while two slots that are live at the
    same time never overlap. This is the **plan**; the executors derive the same number
    themselves (independently, in C and C++) and the KAT asserts the two agree on every
    target, because a plan nobody executes is just a number in a document.

    槽在最后一个碰它的节点结束时才释放，所以第 i 个节点的输出可以落在第 i-1 个节点最后
    用过的槽上，而同时活跃的两个槽永不重叠。这是**计划**；两份执行器（C 与 C++，彼此
    独立）各自算出同一个数，KAT 在每个目标上断言两者相等——因为没人执行的计划只是文档里
    的一个数字。
    """
    runtime = [index for index, count in enumerate(slot_counts) if count is not None]
    written = set()
    last_use = {}
    for position, (ins, outs) in enumerate(node_refs):
        for ref in ins:
            if slot_counts[ref] is not None:
                last_use[ref] = position
        for ref in outs:
            last_use[ref] = position
            written.add(ref)
    # A runtime slot nobody writes is a graph input, not an error: see `graph_inputs`. It is placed
    # first, in slot order, because that is the order the caller hands its buffers over.
    #
    # 没有写者的运行期槽是图的输入，不是错误（见 `graph_inputs`）。它按槽顺序最先落位，因为调用方
    # 就是按这个顺序交出缓冲区的。
    inputs = [index for index in runtime if index not in written]

    free = [(0, None)]  # (offset, length); None means "the tail", so it always fits
    offsets = {}
    high_water = 0

    def take(count):
        nonlocal high_water
        for index, (offset, length) in enumerate(free):
            if length is None:
                free[index] = (offset + count, None)
                high_water = max(high_water, offset + count)
                return offset
            if length >= count:
                if length > count:
                    free[index] = (offset + count, length - count)
                else:
                    free.pop(index)
                high_water = max(high_water, offset + count)
                return offset
        raise SystemExit("blobfmt: allocator ran out of free list")

    for index in inputs:
        offsets[index] = take(slot_counts[index])
    for position, (_ins, outs) in enumerate(node_refs):
        for out in outs:
            count = slot_counts[out]  # every output is runtime by the format's own rule
            if count is None:
                raise SystemExit("blobfmt: a node writes into a constant slot")
            offsets[out] = take(count)
        for index in sorted(i for i in runtime if last_use.get(i) == position):
            free.append((offsets[index], slot_counts[index]))
            free.sort()
    return high_water


# ------------------------------------------------------------------------------------------------
# The `.infr` container: the wrapper the deployable file is.
#
# `blobfmt` owns the *graph* bytes; this section owns the file that carries them. It is the Python
# half of `src/format/container.c`, and `--selftest` holds the two halves together the only way
# that means anything: it rebuilds every committed `.infr` in the tree from its own sections and
# requires the bytes to come out identical. A Python writer that drifts from the shipped C writer
# turns that red.
#
# `blobfmt` 管的是**图**字节；这一节管装着它的那个**文件**。它是 `src/format/container.c` 的
# Python 半边，而 `--selftest` 用唯一有意义的办法把两半钉在一起：把树里每一个已提交的 `.infr`
# 用**它自己的段**重新拼一遍，要求字节完全相同。Python 写侧若与出货的 C 写侧漂开，这条就红。
# ------------------------------------------------------------------------------------------------

CONTAINER_MAGIC = b"INFR"
CONTAINER_HEADER_FIXED = 16
CONTAINER_SECTION_STRIDE = 32
CONTAINER_MAX_SECTIONS = 32
CONTAINER_ALIGN = 8

SECTION_META, SECTION_GRAPH, SECTION_TENSORS, SECTION_PLAN, SECTION_STATE, SECTION_CHECKSUM = (
    1, 2, 3, 4, 5, 6)
SECTION_FLAG_REQUIRED = 1


def container_crc32(payload: bytes) -> int:
    """CRC32 (IEEE, reflected) with no table: the writer runs once per file, so clarity wins.

    无表的 CRC32（IEEE、反射）：写入每文件只跑一次，可读性优先。
    """
    crc = 0xFFFFFFFF
    for byte in payload:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def container_sections(data: bytes):
    """`[(type, flags, payload), ...]` in table order, applying the reader's rules.

    按段表顺序给出 `[(type, flags, payload), ...]`，并执行读取器的规则。
    """
    if len(data) < CONTAINER_HEADER_FIXED or data[:4] != CONTAINER_MAGIC:
        raise SystemExit("blobfmt: not an INFR container")
    version, _flags = struct.unpack_from("<HH", data, 4)
    if version != 0:
        raise SystemExit(f"blobfmt: container version {version} is not 0")
    header_size, count = struct.unpack_from("<II", data, 8)
    if count > CONTAINER_MAX_SECTIONS:
        raise SystemExit("blobfmt: section_count exceeds the ceiling")
    if header_size < CONTAINER_HEADER_FIXED + CONTAINER_SECTION_STRIDE * count:
        raise SystemExit("blobfmt: section table runs past header_size")
    spans = []
    for index in range(count):
        s_type, s_flags, offset, size, crc, _reserved = struct.unpack_from(
            "<IIQQII", data, CONTAINER_HEADER_FIXED + CONTAINER_SECTION_STRIDE * index)
        if offset < header_size or offset + size > len(data):
            raise SystemExit("blobfmt: a section escapes the file")
        payload = data[offset:offset + size]
        if container_crc32(payload) != crc:
            raise SystemExit(f"blobfmt: section {s_type} fails its CRC32")
        spans.append((offset, offset + size))
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            if spans[i][0] < spans[j][1] and spans[j][0] < spans[i][1]:
                raise SystemExit("blobfmt: two sections overlap")
    if count and max(end for _start, end in spans) != len(data):
        raise SystemExit("blobfmt: trailing bytes after the last section")
    if not count and len(data) != header_size:
        raise SystemExit("blobfmt: trailing bytes after the header")
    sections = []
    for index in range(count):
        s_type, s_flags, offset, size, _crc, _reserved = struct.unpack_from(
            "<IIQQII", data, CONTAINER_HEADER_FIXED + CONTAINER_SECTION_STRIDE * index)
        sections.append((s_type, s_flags, data[offset:offset + size]))
    return sections


def container_build(sections) -> bytes:
    """Pack `[(type, flags, payload), ...]` into a file `container_sections` accepts.

    把 `[(type, flags, payload), ...]` 打包成 `container_sections` 能解析的文件。

    Sections start on an 8-byte boundary and only gaps *between* them are padded: the reader refuses
    trailing bytes, so the last section ends where the file ends.
    段从 8 字节边界开始，只在**段与段之间**填充：读取器拒绝尾随字节，所以最后一段就是文件末尾。
    """
    count = len(sections)
    if count > CONTAINER_MAX_SECTIONS:
        raise SystemExit("blobfmt: section_count exceeds the ceiling")
    header_size = CONTAINER_HEADER_FIXED + CONTAINER_SECTION_STRIDE * count
    table = bytearray()
    body = bytearray()
    offset = header_size
    for s_type, s_flags, payload in sections:
        start = (offset + CONTAINER_ALIGN - 1) & ~(CONTAINER_ALIGN - 1)
        body.extend(b"\0" * (start - offset))
        body.extend(payload)
        table.extend(struct.pack("<IIQQII", s_type, s_flags, start, len(payload),
                                 container_crc32(payload), 0))
        offset = start + len(payload)
    head = CONTAINER_MAGIC + struct.pack("<HHII", 0, 0, header_size, count)
    return bytes(head + table + body)


def container_from_graph(graph: bytes, meta: bytes = b"") -> bytes:
    """A deployable `.infr` from graph bytes: the producer the tree did not have.

    从图字节生成可部署的 `.infr`：树里此前缺的那个生产者。

    The section order and the flags are the committed fixtures' (META and GRAPH required, TENSORS /
    PLAN / STATE present and optional, CHECKSUM last and required). CHECKSUM is the SHA-256 of the
    GRAPH section, which is what the target-side reader never computes -- the containers exist so
    one file feeds every target, not so the MCU spends cycles hashing.
    段顺序与标志取自已提交的夹具（META 与 GRAPH 必需，TENSORS / PLAN / STATE 在但可选，
    CHECKSUM 最后且必需）。CHECKSUM 是 GRAPH 段的 SHA-256——目标端读取器从不计算它：容器是为了
    "一个文件喂所有目标"，不是为了在 MCU 上花周期算哈希。
    """
    if len(graph) < 8 or graph[:8] != MAGIC:
        raise SystemExit("blobfmt: the graph payload is not an INFRKAT blob")
    return container_build([
        (SECTION_META, SECTION_FLAG_REQUIRED, meta),
        (SECTION_GRAPH, SECTION_FLAG_REQUIRED, graph),
        (SECTION_TENSORS, 0, b""),
        (SECTION_PLAN, 0, b""),
        (SECTION_STATE, 0, b""),
        (SECTION_CHECKSUM, SECTION_FLAG_REQUIRED, hashlib.sha256(graph).digest()),
    ])


def dtype_selftest() -> int:
    """v7 F16/BF16 round trip, plus the version gate on the new stored dtype codes.

    The committed v7 fixture is covered by `rebuild_check`; this case names the new rule
    directly: v7 accepts 4=F16 and 5=BF16, an unknown stored code is refused by slot name,
    and an older version refuses the new codes instead of interpreting them.
    """
    failures = 0

    def check(condition, label):
        nonlocal failures
        if condition:
            print(f"[blobfmt:selftest] PASS {label}")
        else:
            print(f"[blobfmt:selftest] FAIL {label}")
            failures += 1

    v7 = build(
        [
            ("x_f16", [2], b"", DTYPE_F16, None),
            ("w_bf16", [2], struct.pack("<HH", 0x3F80, 0x4000), DTYPE_BF16, None),
        ],
        [{"op": "input", "inputs": [], "outputs": ["x_f16"]}],
        version=VERSION_V7,
    )
    version, node_count, _slot_count, slots = walk_slots(v7)
    check(version == VERSION_V7, "v7 is decoded as version 7")
    check([slot["dtype"] for slot in slots] == [DTYPE_F16, DTYPE_BF16],
          "v7 carries stored dtype codes 4 (F16) and 5 (BF16)")
    check(rebuild(v7) == v7, "v7 F16/BF16 blob rebuilds byte-identically")
    slot_bytes, slot_dtypes, _refs, _ops = layout_bytes(v7)
    check(slot_bytes == [4, None] and slot_dtypes == [DTYPE_F16, DTYPE_BF16],
          "layout_bytes sizes F16 runtime slots in bytes and keeps BF16 constants in flash")

    first_slot = HEADER_SIZE + (node_size_for(VERSION_V7) * node_count)
    bad = bytearray(v7)
    struct.pack_into("<I", bad, first_slot + 16, 6)
    try:
        walk_slots(bytes(bad))
    except SystemExit as exc:
        check("x_f16" in str(exc) and "unknown dtype 6" in str(exc),
              "an unknown stored dtype code is refused by slot name")
    else:
        check(False, "an unknown stored dtype code is refused by slot name")

    old = bytearray(v7)
    struct.pack_into("<I", old, 8, VERSION_V6)
    try:
        walk_slots(bytes(old))
    except SystemExit as exc:
        check("x_f16" in str(exc) and "needs v7" in str(exc),
              "v6 refuses the v7-only F16/BF16 codes")
    else:
        check(False, "v6 refuses the v7-only F16/BF16 codes")

    try:
        slot("x_f16", [1], b"", DTYPE_F16, None, version=VERSION_V6)
    except SystemExit as exc:
        check("needs v7" in str(exc), "the v6 writer refuses F16 slots")
    else:
        check(False, "the v6 writer refuses F16 slots")

    return failures


def container_selftest() -> int:
    """Rebuild every committed `.infr` from its own sections and require identical bytes.

    把树里每个已提交的 `.infr` 用它自己的段重拼一遍，要求字节完全相同。
    """
    root = pathlib.Path(__file__).resolve().parents[2]
    fixtures = sorted((root / "test_package" / "resources" / "format").glob("*.infr"))
    if not fixtures:
        print("[blobfmt:selftest] SKIP no .infr fixtures in this clone")
        return 0
    failures = 0
    for path in fixtures:
        original = path.read_bytes()
        rebuilt = container_build(container_sections(original))
        if rebuilt != original:
            print(f"[blobfmt:selftest] FAIL {path.name}: rebuild is not byte-identical")
            failures += 1
        else:
            print(f"[blobfmt:selftest] PASS {path.name} ({len(original)} B, "
                  f"{len(container_sections(original))} section(s))")
        # A payload that moved must not survive a rebuild: the CRC32 is recomputed, so the bytes
        # differ even though the table is regenerated the same way.
        # 载荷动过之后重拼必须不同：CRC32 重算，所以即使段表按同样的方式生成，字节也不一样。
        mutated = list(container_sections(original))
        s_type, s_flags, payload = mutated[1]
        mutated[1] = (s_type, s_flags, bytes([payload[0] ^ 0xFF]) + payload[1:])
        if container_build(mutated) == original:
            print(f"[blobfmt:selftest] FAIL {path.name}: a flipped GRAPH byte rebuilt identically")
            failures += 1
    # The producer path, on the same fixture: wrap the GRAPH section and read it back. The rebuild
    # above proves the writer matches the shipped artifacts; this proves the *entry point* a caller
    # would use produces a file its own reader accepts.
    #
    # 同一条夹具上的生产者路径：把 GRAPH 段包起来再读回去。上面的重拼证明写入器与出货产物一致；
    # 这里证明**调用方会用的那个入口**产出的文件能被自己的读取器接受。
    graph_fixture = root / "test_package" / "resources" / "format" / "hello_i8.infr"
    if graph_fixture.exists():
        graph = container_sections(graph_fixture.read_bytes())[1][2]
        produced = container_from_graph(graph)
        back = container_sections(produced)
        if back[1][2] != graph or back[5][2] != hashlib.sha256(graph).digest():
            print("[blobfmt:selftest] FAIL the producer does not round-trip its own container")
            failures += 1
        else:
            print(f"[blobfmt:selftest] PASS producer round-trip ({len(produced)} B from a "
                  f"{len(graph)} B graph)")

    # The read-modify-write path is checked against every committed blob, not against a fixture
    # this file built itself: a writer and a reader can share the same misunderstanding, and that
    # is the only failure mode this check is worth having.
    #
    # 读-改-写这条路径对着每个已提交的 blob 检查，而不是对着本文件自己造的夹具：写器和读器可以
    # 共享同一个误解，而那正是这个检查值得存在的唯一理由。
    failures += rebuild_check()
    failures += dtype_selftest()

    if failures:
        print(f"[blobfmt:selftest] FAIL ({failures} problem(s))")
        return 1
    print(f"[blobfmt:selftest] OK ({len(fixtures)} fixture(s), byte-identical rebuild)")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(container_selftest())
    sys.exit("blobfmt: usage: blobfmt.py --selftest")
