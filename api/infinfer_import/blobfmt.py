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

try:  # imported as a package
    from .format_py_generated import (
        CONTAINER_ALIGN,
        CONTAINER_HEADER_FIXED,
        CONTAINER_MAGIC,
        CONTAINER_MAX_SECTIONS,
        CONTAINER_SECTION_STRIDE,
        CONTAINER_VERSION,
        CONTAINER_VERSION_OFFSET,
        GRAPH_NODE_COUNT_OFFSET,
        GRAPH_RESERVED_OFFSET,
        GRAPH_SLOT_COUNT_OFFSET,
        GRAPH_VERSION_OFFSET,
        HEADER_SIZE,
        MAGIC,
        META_FEATURES,
        META_FLAG_REQUIRED,
        META_HEADER_SIZE,
        META_KIND_EXTENSION,
        META_KIND_HINT,
        META_KIND_PRODUCER,
        META_KIND_REQUIRE_BACKEND,
        META_KIND_REQUIRE_DTYPE,
        META_KIND_REQUIRE_FEATURE,
        META_KIND_REQUIRE_OP,
        META_KIND_SHAPE_TABLE,
        META_MAGIC,
        META_PRODUCER_NAME,
        META_PRODUCER_VERSION,
        META_RECORD_COUNT_OFFSET,
        META_RECORD_FLAGS_OFFSET,
        META_RECORD_HEADER_SIZE,
        META_RECORD_KIND_OFFSET,
        META_RECORD_NAME_LEN_OFFSET,
        META_RECORD_PAYLOAD_LEN_OFFSET,
        META_RECORD_RESERVED_OFFSET,
        META_RECORD_VERSION_OFFSET,
        META_SCHEMA_VERSION,
        NODE_SIZE,
        NODE_SIZE_BY_VERSION,
        NODE_SIZE_V4,
        NODE_SIZE_V5,
        NODE_SIZE_V6,
        NODE_SIZE_V7,
        REF_MAX,
        REF_MAX_V5,
        SECTION_CHECKSUM,
        SECTION_FLAG_REQUIRED,
        SECTION_GRAPH,
        SECTION_META,
        SECTION_PLAN,
        SECTION_STATE,
        SECTION_TENSORS,
        SHAPE_TABLE_HEADER_PACK,
        SHAPE_TABLE_HEADER_SIZE,
        SHAPE_TABLE_MAGIC,
        SHAPE_TABLE_MAX_ENTRIES,
        SHAPE_TABLE_OVERRIDE_PACK,
        SHAPE_TABLE_OVERRIDE_STRIDE,
        SHAPE_TABLE_SCHEMA_VERSION,
        SLOT_HEADER_SIZE,
        SLOT_HEADER_SIZE_V3,
        SUPPORTED_VERSIONS,
        VERSION,
        VERSION_V2,
        VERSION_V4,
        VERSION_V5,
        VERSION_V6,
        VERSION_V7,
        VERSION_SHAPES,
    )
    from .vocab_py_generated import (
        ACT,
        ATTR_SCHEMA,
        ATTR_SCHEMA_VERSION,
        BUILTIN_DTYPES,
        DTYPE_BF16,
        DTYPE_F16,
        DTYPE_F32,
        DTYPE_I8,
        DTYPE_I32,
        DTYPE_NAMES,
        ELEM_SIZE,
        OP,
        OP_DESCRIPTORS,
        OP_SCHEMA_VERSION,
        QUANT,
        QUANT_INFO,
    )
except ImportError:  # QA scripts import `blobfmt` as a top-level module
    from format_py_generated import (  # type: ignore[no-redef]
        CONTAINER_ALIGN,
        CONTAINER_HEADER_FIXED,
        CONTAINER_MAGIC,
        CONTAINER_MAX_SECTIONS,
        CONTAINER_SECTION_STRIDE,
        CONTAINER_VERSION,
        CONTAINER_VERSION_OFFSET,
        GRAPH_NODE_COUNT_OFFSET,
        GRAPH_RESERVED_OFFSET,
        GRAPH_SLOT_COUNT_OFFSET,
        GRAPH_VERSION_OFFSET,
        HEADER_SIZE,
        MAGIC,
        META_FEATURES,
        META_FLAG_REQUIRED,
        META_HEADER_SIZE,
        META_KIND_EXTENSION,
        META_KIND_HINT,
        META_KIND_PRODUCER,
        META_KIND_REQUIRE_BACKEND,
        META_KIND_REQUIRE_DTYPE,
        META_KIND_REQUIRE_FEATURE,
        META_KIND_REQUIRE_OP,
        META_KIND_SHAPE_TABLE,
        META_MAGIC,
        META_PRODUCER_NAME,
        META_PRODUCER_VERSION,
        META_RECORD_COUNT_OFFSET,
        META_RECORD_FLAGS_OFFSET,
        META_RECORD_HEADER_SIZE,
        META_RECORD_KIND_OFFSET,
        META_RECORD_NAME_LEN_OFFSET,
        META_RECORD_PAYLOAD_LEN_OFFSET,
        META_RECORD_RESERVED_OFFSET,
        META_RECORD_VERSION_OFFSET,
        META_SCHEMA_VERSION,
        NODE_SIZE,
        NODE_SIZE_BY_VERSION,
        NODE_SIZE_V4,
        NODE_SIZE_V5,
        NODE_SIZE_V6,
        NODE_SIZE_V7,
        REF_MAX,
        REF_MAX_V5,
        SECTION_CHECKSUM,
        SECTION_FLAG_REQUIRED,
        SECTION_GRAPH,
        SECTION_META,
        SECTION_PLAN,
        SECTION_STATE,
        SECTION_TENSORS,
        SHAPE_TABLE_HEADER_PACK,
        SHAPE_TABLE_HEADER_SIZE,
        SHAPE_TABLE_MAGIC,
        SHAPE_TABLE_MAX_ENTRIES,
        SHAPE_TABLE_OVERRIDE_PACK,
        SHAPE_TABLE_OVERRIDE_STRIDE,
        SHAPE_TABLE_SCHEMA_VERSION,
        SLOT_HEADER_SIZE,
        SLOT_HEADER_SIZE_V3,
        SUPPORTED_VERSIONS,
        VERSION,
        VERSION_V2,
        VERSION_V4,
        VERSION_V5,
        VERSION_V6,
        VERSION_V7,
        VERSION_SHAPES,
    )
    from vocab_py_generated import (  # type: ignore[no-redef]
        ACT,
        ATTR_SCHEMA,
        ATTR_SCHEMA_VERSION,
        BUILTIN_DTYPES,
        DTYPE_BF16,
        DTYPE_F16,
        DTYPE_F32,
        DTYPE_I8,
        DTYPE_I32,
        DTYPE_NAMES,
        ELEM_SIZE,
        OP,
        OP_DESCRIPTORS,
        OP_SCHEMA_VERSION,
        QUANT,
        QUANT_INFO,
    )
try:  # v8 external-weight table constants
    from .format_py_generated import (
        PLAN_HEADER_PACK,
        PLAN_HEADER_SIZE,
        PLAN_MAGIC,
        PLAN_SCHEMA_VERSION,
        TENSORS_FLAG_EXTERNAL,
        TENSORS_HEADER_HEADER_SIZE_OFFSET,
        TENSORS_HEADER_MAGIC_OFFSET,
        TENSORS_HEADER_RECORD_COUNT_OFFSET,
        TENSORS_HEADER_SCHEMA_VERSION_OFFSET,
        TENSORS_HEADER_SIZE,
        TENSORS_MAGIC,
        TENSORS_MAX_RECORDS,
        TENSORS_RECORD_CRC32_OFFSET,
        TENSORS_RECORD_FLAGS_OFFSET,
        TENSORS_RECORD_LENGTH_OFFSET,
        TENSORS_RECORD_OFFSET_OFFSET,
        TENSORS_RECORD_RESERVED_OFFSET,
        TENSORS_RECORD_SLOT_INDEX_OFFSET,
        TENSORS_RECORD_STRIDE,
        TENSORS_SCHEMA_VERSION,
        VERSION_V8,
    )
except ImportError:
    from format_py_generated import (  # type: ignore[no-redef]
        PLAN_HEADER_PACK,
        PLAN_HEADER_SIZE,
        PLAN_MAGIC,
        PLAN_SCHEMA_VERSION,
        TENSORS_FLAG_EXTERNAL,
        TENSORS_HEADER_HEADER_SIZE_OFFSET,
        TENSORS_HEADER_MAGIC_OFFSET,
        TENSORS_HEADER_RECORD_COUNT_OFFSET,
        TENSORS_HEADER_SCHEMA_VERSION_OFFSET,
        TENSORS_HEADER_SIZE,
        TENSORS_MAGIC,
        TENSORS_MAX_RECORDS,
        TENSORS_RECORD_CRC32_OFFSET,
        TENSORS_RECORD_FLAGS_OFFSET,
        TENSORS_RECORD_LENGTH_OFFSET,
        TENSORS_RECORD_OFFSET_OFFSET,
        TENSORS_RECORD_RESERVED_OFFSET,
        TENSORS_RECORD_SLOT_INDEX_OFFSET,
        TENSORS_RECORD_STRIDE,
        TENSORS_SCHEMA_VERSION,
        VERSION_V8,
    )
try:  # slot/node field offsets consumed by walk_slots/nodes
    from .format_py_generated import (
        CONTAINER_ENTRY_PACK,
        CONTAINER_HEADER_PACK,
        GRAPH_HEADER_PACK,
        META_HEADER_PACK,
        META_RECORD_PACK,
        NODE_LAYOUTS,
        NODE_LAYOUT_PACKS,
        SLOT_LAYOUT_PACKS,
        TENSORS_HEADER_PACK,
        TENSORS_RECORD_PACK,
        SLOT_BYTE_LEN_OFFSET,
        SLOT_CHANNEL_COUNT_OFFSET,
        SLOT_DIMS_OFFSET,
        SLOT_DTYPE_OFFSET,
        SLOT_FLAGS_OFFSET,
        SLOT_NAME_WIDTH,
        SLOT_QUANT_KIND_OFFSET,
        SLOT_RANK_OFFSET,
        SLOT_SCALE_OFFSET,
        SLOT_ZERO_POINT_OFFSET,
    )
except ImportError:
    from format_py_generated import (  # type: ignore[no-redef]
        CONTAINER_ENTRY_PACK,
        CONTAINER_HEADER_PACK,
        GRAPH_HEADER_PACK,
        META_HEADER_PACK,
        META_RECORD_PACK,
        NODE_LAYOUTS,
        NODE_LAYOUT_PACKS,
        SLOT_LAYOUT_PACKS,
        TENSORS_HEADER_PACK,
        TENSORS_RECORD_PACK,
        SLOT_BYTE_LEN_OFFSET,
        SLOT_CHANNEL_COUNT_OFFSET,
        SLOT_DIMS_OFFSET,
        SLOT_DTYPE_OFFSET,
        SLOT_FLAGS_OFFSET,
        SLOT_NAME_WIDTH,
        SLOT_QUANT_KIND_OFFSET,
        SLOT_RANK_OFFSET,
        SLOT_SCALE_OFFSET,
        SLOT_ZERO_POINT_OFFSET,
    )
# Version 2 is every blob written before quantisation existed: a 44-byte slot header and fp32
# payloads only. Version 3 keeps the same 24-byte file header and 36-byte node record and grows
# only the slot header, to carry a dtype and the parameters that make an int8 slot interpretable.
# Both stay readable here, because a format that reinterprets an existing file is not a format.
#
# v2 是量化之前写下的每个 blob：44 字节槽头、只装 fp32。v3 保留同样的 24 字节文件头与 36 字节
# 节点记录，只把槽头加长，用来携带 dtype 与让 int8 槽可解释的参数。这里**两个版本都读**，
# 因为会重新解释既有文件的格式，就不叫格式。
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
# Ten because one LSTM step with peepholes is seven inputs (`x, h, c, W, R, B, P`) and two outputs:
# a ceiling the first real user already exceeds would be a ceiling chosen for looks.
#
# 取十是因为带窥孔的一步 LSTM 是七个输入（`x, h, c, W, R, B, P`）加两个输出：第一个真实用户就会
# 撑破的上限，只是为了好看才定的上限。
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
# v6 is v5's record plus the two words a dilated convolution needs: same reference width,
# eight bytes longer. The version says what the file contains, not what wrote it.
#
# v6 就是 v5 的记录多两个词（扩张卷积用）：引用宽度相同、长八个字节。版本说的是文件里有
# 什么，不是谁写的。
# v7 is v6's records plus two stored dtype codes for narrow floating point: 4=F16 and 5=BF16.
# Nothing else moves -- slot headers and node records keep their v6 sizes -- so an existing v6
# reader can reject a v7 image by version without guessing at a different layout. Only v7 may
# carry the new codes; a v2-v6 image that claims one is refused rather than reinterpreted.
#
# v7 就是 v6 的记录加两个窄浮点存储码：4=F16、5=BF16。别的都不动——槽头与节点记录保持 v6
# 的大小——于是既有 v6 读器可以按版本拒收 v7 映像，而不用猜布局。只有 v7 能携带新码；
# v2-v6 映像若声称自己是新码，直接拒绝而不是重新解释。



def node_size_for(version: int) -> int:
    """Fixed node-record size for a supported graph version."""
    if version >= VERSION_V8:
        return NODE_SIZE_BY_VERSION[version]
    if version >= VERSION_V7:
        return NODE_SIZE_V7
    return NODE_SIZE_BY_VERSION.get(version, NODE_SIZE)
NO_SLOT = 0xFFFFFFFF
# v3: name[16] + dtype + rank + dims[4] + byte_len + quant_kind + 3 reserved + scale +
# zero_point + channel_scale_count = 60 bytes, followed by the payload and then that many f32
# per-channel scales. The scales come after the payload rather than in a slot of their own so a
# quantised tensor and its parameters cannot be separated by an editing mistake.
#
# v3：name[16] + dtype + rank + dims[4] + byte_len + quant_kind + 3 保留 + scale + zero_point +
# channel_scale_count = 60 字节，其后是载荷，再其后是同样数量的 f32 逐通道 scale。scale 放在
# 载荷之后而不是另立一个槽，是为了让量化张量与它的参数不会因为一次误编辑而分开。
# Operator and activation codes are generated from `src/spec/vocab.yml` by
# `.github/project/vocab_gen.py` and imported at the top of this module. The
# manifest is the single source for the writer and every reader; do not add a
# second hand-written table here.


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
    if dtype in (DTYPE_F16, DTYPE_BF16) and version < VERSION_V7:
        raise SystemExit(f"blobfmt: slot {name} has dtype {dtype} (F16/BF16), which needs "
                         f"v{VERSION_V7} or later (got v{version})")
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
        return (struct.pack(SLOT_LAYOUT_PACKS["legacy"], raw.ljust(SLOT_NAME_WIDTH, b"\0"), DTYPE_F32,
                            len(dims), *padded, len(payload)) + payload)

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
    return (struct.pack(SLOT_LAYOUT_PACKS["quantized"], raw.ljust(SLOT_NAME_WIDTH, b"\0"), dtype,
                        len(dims), *padded, len(payload), kind, flags, 0, scale, zero_point,
                        len(channel_scales)) +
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
        values = [OP[node["op"]], ACT[node.get("act", "none")], len(inputs), len(outputs)]
        values.extend(refs)
        values.extend(node.get("p", (0, 0, 0, 0)))
        if version >= VERSION_V6:
            values.extend(node.get("dil", (1, 1)))
        layout = VERSION_SHAPES[version]["node_layout"]
        return struct.pack(NODE_LAYOUT_PACKS[layout], *values)

    values = [OP[node["op"]], ACT[node.get("act", "none")], 0,
              ref("in"), ref("out"), ref("w"), ref("b")]
    values.extend(node.get("p", (0, 0, 0, 0)))
    return struct.pack(NODE_LAYOUT_PACKS["legacy"], *values)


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
    return (struct.pack(GRAPH_HEADER_PACK, MAGIC, version, len(nodes), len(slot_specs), 0) +
            node_bytes + slot_bytes)


def walk_slots(data: bytes):
    """Every slot, decoded, as a list of dicts -- the one place that knows both header layouts.

    v2 and v3 differ in exactly two ways: the slot header is 44 bytes instead of 60, and there is
    no dtype or quantisation record. Both are handled here, so a caller never sees the difference
    and a second reader cannot grow its own idea of what a version means.

    v2 与 v3 只差两处：槽头 44 字节而不是 60，以及没有 dtype 与量化记录。两处都在这里处理，
    调用方看不到差异，第二个读取器也不会长出自己的一套"版本是什么"的理据。
    """
    if len(data) < HEADER_SIZE:
        raise SystemExit("blobfmt: not an INFRKAT blob")
    magic, version, node_count, slot_count, reserved = struct.unpack_from(GRAPH_HEADER_PACK, data, 0)
    if magic != MAGIC:
        raise SystemExit("blobfmt: not an INFRKAT blob")
    if version not in SUPPORTED_VERSIONS:
        raise SystemExit(f"blobfmt: unsupported version {version} (this reader knows v2, v3, v4, "
                         f"v5..v{VERSION_V8})")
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
        name = data[offset:offset + SLOT_NAME_WIDTH].split(b"\0", 1)[0].decode("ascii")
        dtype = struct.unpack_from("<I", data, offset + SLOT_DTYPE_OFFSET)[0]
        rank = struct.unpack_from("<I", data, offset + SLOT_RANK_OFFSET)[0]
        dims = list(struct.unpack_from("<4I", data, offset + SLOT_DIMS_OFFSET))
        byte_len = struct.unpack_from("<I", data, offset + SLOT_BYTE_LEN_OFFSET)[0]
        quant = {"kind": "none", "scale": 0.0, "zero_point": 0, "channel_scales": [], "flags": 0}
        if version >= VERSION:
            kind = data[offset + SLOT_QUANT_KIND_OFFSET]
            flags = data[offset + SLOT_FLAGS_OFFSET]
            scale = struct.unpack_from("<f", data, offset + SLOT_SCALE_OFFSET)[0]
            zero_point = struct.unpack_from("<i", data, offset + SLOT_ZERO_POINT_OFFSET)[0]
            channel_count = struct.unpack_from("<I", data, offset + SLOT_CHANNEL_COUNT_OFFSET)[0]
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
    shape = VERSION_SHAPES[version]
    layout = NODE_LAYOUTS[shape["node_layout"]]
    wide = "in_count" in layout
    decoded = []
    for index in range(node_count):
        base = HEADER_SIZE + (index * shape["node_size"])
        op = data[base + layout["op"][0]]
        act = data[base + layout["act"][0]]
        if wide:
            limit = shape["ref_max"]
            in_count = data[base + layout["in_count"][0]]
            out_count = data[base + layout["out_count"][0]]
            op_name = {code: name for name, code in OP.items()}.get(op, f"<{op}>")
            # `output` is the one operator that declares without producing, so it is the one with
            # a legal `out_count` of zero.
            # `output` 是唯一"只声明不产出"的算子，所以也是唯一 `out_count` 允许为 0 的算子。
            if ((out_count == 0 and op_name != "output") or (in_count == 0 and op_name != "input")
                    or (in_count + out_count) > limit):
                raise SystemExit(f"blobfmt: v{version} node {index} declares {in_count} in / {out_count} out")
            refs = struct.unpack_from(f"<{limit}I", data, base + layout["refs"][0])
            for slot in refs[in_count + out_count:]:
                if slot != NO_SLOT:
                    raise SystemExit(f"blobfmt: v{version} node {index} has a reference past its counts")
            inputs = tuple(refs[:in_count])
            outputs = tuple(refs[in_count:in_count + out_count])
            params = struct.unpack_from("<4I", data, base + layout["params"][0])
        else:
            in_slot = struct.unpack_from("<I", data, base + layout["in"][0])[0]
            out_slot = struct.unpack_from("<I", data, base + layout["out"][0])[0]
            w_slot = struct.unpack_from("<I", data, base + layout["w"][0])[0]
            b_slot = struct.unpack_from("<I", data, base + layout["b"][0])[0]
            inputs = tuple(ref for ref in (in_slot, w_slot, b_slot) if ref != NO_SLOT)
            outputs = (out_slot,)
            params = struct.unpack_from("<4I", data, base + layout["params"][0])
        decoded.append((op, act, inputs, outputs, params))
    return decoded


def node_dilations(data: bytes):
    """The two dilation words of every node, or `(1, 1)` for pre-v6 images."""
    version, node_count, _slot_count, _slots = walk_slots(data)
    shape = VERSION_SHAPES[version]
    off_h = shape.get("node_dilation_offset", 0)
    off_w = shape.get("node_dilation_w_offset", 0)
    if off_h == 0 or off_w == 0:
        return [(1, 1)] * node_count
    out = []
    for index in range(node_count):
        base = HEADER_SIZE + (index * shape["node_size"])
        out.append((struct.unpack_from("<I", data, base + off_h)[0],
                    struct.unpack_from("<I", data, base + off_w)[0]))
    return out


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
    dilation_layout = NODE_LAYOUTS[VERSION_SHAPES[version]["node_layout"]]
    if "dilation_h" in dilation_layout and "dilation_w" in dilation_layout:
        for index in range(node_total):
            base = HEADER_SIZE + (index * VERSION_SHAPES[version]["node_size"])
            dilations.append((
                struct.unpack_from("<I", data, base + dilation_layout["dilation_h"][0])[0],
                struct.unpack_from("<I", data, base + dilation_layout["dilation_w"][0])[0]))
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

# Container constants come from `src/spec/format.yml` through
# `format_py_generated.py` (imported above); a second hand-written copy here
# would be the drift this schema exists to remove.

CONTAINER_MAGIC_BYTES = CONTAINER_MAGIC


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
    if len(data) < CONTAINER_HEADER_FIXED:
        raise SystemExit("blobfmt: not an INFR container")
    magic, version, _flags, header_size, count = struct.unpack_from(CONTAINER_HEADER_PACK, data, 0)
    if magic != CONTAINER_MAGIC:
        raise SystemExit("blobfmt: not an INFR container")
    if version != CONTAINER_VERSION:
        raise SystemExit(f"blobfmt: container version {version} is not {CONTAINER_VERSION}")
    if count > CONTAINER_MAX_SECTIONS:
        raise SystemExit("blobfmt: section_count exceeds the ceiling")
    if header_size < CONTAINER_HEADER_FIXED + CONTAINER_SECTION_STRIDE * count:
        raise SystemExit("blobfmt: section table runs past header_size")
    spans = []
    for index in range(count):
        s_type, s_flags, offset, size, crc, _reserved = struct.unpack_from(
            CONTAINER_ENTRY_PACK, data, CONTAINER_HEADER_FIXED + CONTAINER_SECTION_STRIDE * index)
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
    graph_seen = False
    meta_seen = False
    for index in range(count):
        s_type, s_flags, offset, size, _crc, _reserved = struct.unpack_from(
            CONTAINER_ENTRY_PACK, data, CONTAINER_HEADER_FIXED + CONTAINER_SECTION_STRIDE * index)
        if s_type == SECTION_GRAPH:
            if graph_seen:
                raise SystemExit("blobfmt: duplicate GRAPH section")
            graph_seen = True
        elif s_type == SECTION_META:
            if meta_seen:
                raise SystemExit("blobfmt: duplicate META section")
            meta_seen = True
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
        table.extend(struct.pack(CONTAINER_ENTRY_PACK, s_type, s_flags, start, len(payload),
                                 container_crc32(payload), 0))
        offset = start + len(payload)
    head = struct.pack(CONTAINER_HEADER_PACK, CONTAINER_MAGIC, CONTAINER_VERSION, 0, header_size, count)
    return bytes(head + table + body)


# ------------------------------------------------------------------------------------------------
# Optional external-weight table (`INFR_SECTION_TENSORS`, ADR-E3, graph v8).
#
# `offset`/`length` are relative to a caller-owned memory buffer, not to the container, so this
# module only encodes and validates declarations.  The C reader does the same validation and adds
# CRC32 verification against the caller's memory; `--selftest` pins both halves to one schema.
#
# 可选外部权重表（`INFR_SECTION_TENSORS`，ADR-E3，图 v8）。`offset`/`length` 相对于调用方内存，
# 不是容器，因此本模块只编码并校验声明；C 读取器做同样校验并额外对调用方内存算 CRC32；
# `--selftest` 把两边钉在同一份 schema 上。
# ------------------------------------------------------------------------------------------------
def encode_external_table(records) -> bytes:
    """Canonical external-weight table payload for `INFR_SECTION_TENSORS`.

    `records` is an iterable of mappings with `slot_index`, `offset`, `length`, `crc32` and an
    optional `flags` (default `TENSORS_FLAG_EXTERNAL`).  Duplicate slots, empty payloads, unknown
    flag bits and ranges that overflow 64 bits are refused here for the same reason the C reader
    refuses them: a declaration that cannot be honoured must not be written.
    """
    rows = []
    seen_slots = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise SystemExit(f"blobfmt: external weight record {index} must be a mapping")
        slot_index = record["slot_index"]
        flags = record.get("flags", TENSORS_FLAG_EXTERNAL)
        offset = record["offset"]
        length = record["length"]
        crc32 = record["crc32"]
        if not isinstance(slot_index, int) or not 0 <= slot_index <= 0xFFFFFFFF:
            raise SystemExit(f"blobfmt: external weight record {index} slot_index is outside uint32")
        if slot_index in seen_slots:
            raise SystemExit(f"blobfmt: duplicate external weight slot index {slot_index}")
        seen_slots.add(slot_index)
        if not isinstance(flags, int) or flags & ~TENSORS_FLAG_EXTERNAL:
            raise SystemExit(f"blobfmt: external weight record {index} has unknown flags {flags!r}")
        if not isinstance(offset, int) or not 0 <= offset <= 0xFFFFFFFFFFFFFFFF:
            raise SystemExit(f"blobfmt: external weight record {index} offset is outside uint64")
        if not isinstance(length, int) or not 1 <= length <= 0xFFFFFFFF:
            raise SystemExit(f"blobfmt: external weight record {index} length is outside 1..uint32")
        if offset + length > 0xFFFFFFFFFFFFFFFF:
            raise SystemExit(f"blobfmt: external weight record {index} range overflows uint64")
        if not isinstance(crc32, int) or not 0 <= crc32 <= 0xFFFFFFFF:
            raise SystemExit(f"blobfmt: external weight record {index} crc32 is outside uint32")
        rows.append((slot_index, flags, offset, length, crc32))
    if len(rows) > TENSORS_MAX_RECORDS:
        raise SystemExit("blobfmt: external weight table record count exceeds the ceiling")
    payload = bytearray(TENSORS_HEADER_SIZE + TENSORS_RECORD_STRIDE * len(rows))
    struct.pack_into(TENSORS_HEADER_PACK, payload, 0, TENSORS_MAGIC, TENSORS_SCHEMA_VERSION,
                     TENSORS_HEADER_SIZE, len(rows))
    for index, (slot_index, flags, offset, length, crc32) in enumerate(rows):
        base = TENSORS_HEADER_SIZE + TENSORS_RECORD_STRIDE * index
        struct.pack_into(TENSORS_RECORD_PACK, payload, base, slot_index, flags, offset, length, crc32, 0)
    return bytes(payload)


def decode_external_table(payload: bytes):
    """Decode an external-weight table; an empty TENSORS section means no table."""
    payload = bytes(payload)
    if not payload:
        return []
    if len(payload) < TENSORS_HEADER_SIZE:
        raise SystemExit("blobfmt: external weight table header is truncated")
    magic, schema, header_size, count = struct.unpack_from(TENSORS_HEADER_PACK, payload, 0)
    if magic != TENSORS_MAGIC:
        raise SystemExit("blobfmt: external weight table magic is not supported")
    if schema != TENSORS_SCHEMA_VERSION:
        raise SystemExit(f"blobfmt: external weight table schema {schema} is not {TENSORS_SCHEMA_VERSION}")
    if header_size != TENSORS_HEADER_SIZE:
        raise SystemExit("blobfmt: external weight table header_size is invalid")
    if count > TENSORS_MAX_RECORDS:
        raise SystemExit("blobfmt: external weight table record count exceeds the ceiling")
    if header_size + TENSORS_RECORD_STRIDE * count != len(payload):
        raise SystemExit("blobfmt: external weight table length does not match its record count")
    records = []
    seen_slots = set()
    for index in range(count):
        base = TENSORS_HEADER_SIZE + TENSORS_RECORD_STRIDE * index
        slot_index, flags, offset, length, crc32, reserved = struct.unpack_from(TENSORS_RECORD_PACK, payload, base)
        if flags & ~TENSORS_FLAG_EXTERNAL:
            raise SystemExit(f"blobfmt: external weight record {index} flags are unknown")
        if reserved != 0:
            raise SystemExit(f"blobfmt: external weight record {index} reserved field is not zero")
        if length == 0:
            raise SystemExit(f"blobfmt: external weight record {index} length is zero")
        if length > 0xFFFFFFFF:
            raise SystemExit(f"blobfmt: external weight record {index} length exceeds uint32")
        if offset + length > 0xFFFFFFFFFFFFFFFF:
            raise SystemExit(f"blobfmt: external weight record {index} range overflows uint64")
        if slot_index in seen_slots:
            raise SystemExit(f"blobfmt: duplicate external weight slot index {slot_index}")
        seen_slots.add(slot_index)
        records.append({"slot_index": slot_index, "flags": flags, "offset": offset,
                        "length": length, "crc32": crc32})
    return records


def container_external_table(data: bytes):
    """Decode the external-weight table from an `.infr` container (empty when absent)."""
    sections = container_sections(data)
    found = [(flags, payload) for s_type, flags, payload in sections if s_type == SECTION_TENSORS]
    if len(found) > 1:
        raise SystemExit("blobfmt: duplicate TENSORS section")
    if not found:
        return []
    return decode_external_table(found[0][1])


# ------------------------------------------------------------------------------------------------
# Optional advisory plan hint (`INFR_SECTION_PLAN`, format v8 / ADR-E3).
# ------------------------------------------------------------------------------------------------
def encode_plan_hint(slot_count, node_count, workspace_bytes, flags: int = 0) -> bytes:
    """Canonical `INFRPLAN` advisory hint payload for `INFR_SECTION_PLAN`."""
    if flags != 0:
        raise SystemExit("blobfmt: plan hint flags are unknown")
    for label, value in (("slot_count", slot_count), ("node_count", node_count),
                         ("workspace_bytes", workspace_bytes)):
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFF:
            raise SystemExit(f"blobfmt: plan hint {label} is outside uint32")
    return struct.pack(PLAN_HEADER_PACK, PLAN_MAGIC, PLAN_SCHEMA_VERSION, PLAN_HEADER_SIZE, flags,
                       slot_count, node_count, workspace_bytes, 0)


def decode_plan_hint(payload: bytes):
    """Decode an `INFRPLAN` hint; empty, opaque or `INFRSEQ` payloads return None."""
    payload = bytes(payload)
    if not payload or len(payload) < len(PLAN_MAGIC) or payload[:len(PLAN_MAGIC)] != PLAN_MAGIC:
        return None
    if len(payload) < PLAN_HEADER_SIZE:
        raise SystemExit("blobfmt: plan hint header is truncated")
    _magic, schema, header_size, flags, slots, nodes, workspace, reserved = struct.unpack_from(
        PLAN_HEADER_PACK, payload, 0)
    if schema != PLAN_SCHEMA_VERSION:
        raise SystemExit(f"blobfmt: plan hint schema {schema} is not {PLAN_SCHEMA_VERSION}")
    if header_size != PLAN_HEADER_SIZE:
        raise SystemExit("blobfmt: plan hint header_size is invalid")
    if len(payload) != PLAN_HEADER_SIZE:
        raise SystemExit("blobfmt: trailing bytes after plan hint")
    if flags != 0:
        raise SystemExit("blobfmt: plan hint flags are unknown")
    if reserved != 0:
        raise SystemExit("blobfmt: plan hint reserved field is not zero")
    return {"version": schema, "flags": flags, "slot_count": slots,
            "node_count": nodes, "workspace_bytes": workspace}


def container_plan_hint(data: bytes):
    """Decode the structured plan hint from an `.infr` container (None when absent/opaque)."""
    sections = container_sections(data)
    found = [payload for s_type, _flags, payload in sections if s_type == SECTION_PLAN]
    if len(found) > 1:
        raise SystemExit("blobfmt: duplicate PLAN section")
    if not found:
        return None
    return decode_plan_hint(found[0])


def encode_shape_table(entries) -> bytes:
    """Canonical bounded shape-table payload for a META `shape_table` record.

    `entries` is an ordered list of mappings `{slot_index: dims}` (structure
    class E, ADR-E9).  Each `dims` is a sequence of 1..4 positive integers; the
    slots of one entry are written in ascending slot order so two encoders
    holding the same table produce the same bytes.  The payload is a 16-byte
    header followed by one u32 override count and that many 24-byte override
    records per entry, with no padding and no trailing bytes.
    """
    rows = list(entries)
    if not 1 <= len(rows) <= SHAPE_TABLE_MAX_ENTRIES:
        raise SystemExit(f"blobfmt: shape table needs 1..{SHAPE_TABLE_MAX_ENTRIES} entries, "
                         f"got {len(rows)}")
    out = bytearray(struct.pack(SHAPE_TABLE_HEADER_PACK, SHAPE_TABLE_MAGIC,
                                SHAPE_TABLE_SCHEMA_VERSION, SHAPE_TABLE_HEADER_SIZE, len(rows)))
    for row in rows:
        if not isinstance(row, dict) or not row:
            raise SystemExit("blobfmt: every shape-table entry must be a non-empty slot -> dims mapping")
        slots = sorted(row)
        out.extend(struct.pack("<I", len(slots)))
        for slot_index in slots:
            if not isinstance(slot_index, int) or isinstance(slot_index, bool) or not 0 <= slot_index <= 0xFFFFFFFF:
                raise SystemExit(f"blobfmt: shape-table slot index {slot_index!r} is outside uint32")
            dims = list(row[slot_index])
            if (not 1 <= len(dims) <= 4
                    or any(not isinstance(dim, int) or isinstance(dim, bool) or not 1 <= dim <= 0xFFFFFFFF
                           for dim in dims)):
                raise SystemExit(f"blobfmt: shape-table slot {slot_index} dims {dims!r} must be 1..4 positive uint32")
            padded = dims + [0] * (4 - len(dims))
            out.extend(struct.pack(SHAPE_TABLE_OVERRIDE_PACK, slot_index, len(dims), *padded))
    return bytes(out)


def decode_shape_table(payload: bytes):
    """Decode a bounded shape-table payload into `[{slot_index: [dims...]}, ...]`."""
    if len(payload) < SHAPE_TABLE_HEADER_SIZE:
        raise SystemExit("blobfmt: shape table header is truncated")
    magic, schema, header_size, entry_count = struct.unpack_from(SHAPE_TABLE_HEADER_PACK, payload, 0)
    if magic != SHAPE_TABLE_MAGIC:
        raise SystemExit("blobfmt: shape table magic is not INFRCHPS")
    if schema != SHAPE_TABLE_SCHEMA_VERSION:
        raise SystemExit(f"blobfmt: shape table schema {schema} is not {SHAPE_TABLE_SCHEMA_VERSION}")
    if header_size != SHAPE_TABLE_HEADER_SIZE:
        raise SystemExit("blobfmt: shape table header_size is invalid")
    if not 1 <= entry_count <= SHAPE_TABLE_MAX_ENTRIES:
        raise SystemExit(f"blobfmt: shape table entry_count {entry_count} is outside "
                         f"1..{SHAPE_TABLE_MAX_ENTRIES}")
    offset = header_size
    entries = []
    for index in range(entry_count):
        if offset + 4 > len(payload):
            raise SystemExit(f"blobfmt: shape table entry {index} count runs past the payload")
        (override_count,) = struct.unpack_from("<I", payload, offset)
        offset += 4
        if override_count == 0 or offset + override_count * SHAPE_TABLE_OVERRIDE_STRIDE > len(payload):
            raise SystemExit(f"blobfmt: shape table entry {index} overrides run past the payload")
        row = {}
        previous = -1
        for _ in range(override_count):
            slot_index, rank, *dims = struct.unpack_from(SHAPE_TABLE_OVERRIDE_PACK, payload, offset)
            offset += SHAPE_TABLE_OVERRIDE_STRIDE
            if not 1 <= rank <= 4:
                raise SystemExit(f"blobfmt: shape table override rank {rank} is outside 1..4")
            if slot_index <= previous:
                raise SystemExit("blobfmt: shape table overrides must be in strictly ascending slot order")
            previous = slot_index
            values = list(dims[:rank])
            if any(value == 0 for value in values) or any(value != 0 for value in dims[rank:]):
                raise SystemExit(f"blobfmt: shape table slot {slot_index} dims are malformed")
            row[slot_index] = values
        entries.append(row)
    if offset != len(payload):
        raise SystemExit("blobfmt: trailing bytes after the shape table")
    return entries


def container_shape_table(data: bytes):
    """Decode the bounded shape table from an `.infr` container (None when absent)."""
    sections = container_sections(data)
    meta_payload = next((payload for s_type, _flags, payload in sections
                         if s_type == SECTION_META), b"")
    if not meta_payload:
        return None
    records = decode_meta(meta_payload)
    if records is None:
        return None
    tables = [record for record in records if record["kind"] == META_KIND_SHAPE_TABLE]
    if not tables:
        return None
    if len(tables) > 1:
        raise SystemExit("blobfmt: duplicate shape_table metadata record")
    if tables[0]["version"] != SHAPE_TABLE_SCHEMA_VERSION:
        raise SystemExit(f"blobfmt: shape_table record version {tables[0]['version']} "
                         f"is not {SHAPE_TABLE_SCHEMA_VERSION}")
    return decode_shape_table(tables[0]["payload"])


_META_KIND_NAMES = {
    META_KIND_PRODUCER: "producer",
    META_KIND_REQUIRE_OP: "require_op",
    META_KIND_REQUIRE_DTYPE: "require_dtype",
    META_KIND_REQUIRE_FEATURE: "require_feature",
    META_KIND_REQUIRE_BACKEND: "require_backend",
    META_KIND_EXTENSION: "extension",
    META_KIND_HINT: "hint",
    META_KIND_SHAPE_TABLE: "shape_table",
}


def encode_meta(records) -> bytes:
    """Canonical self-description payload for INFR_SECTION_META.

    `records` is an iterable of `(kind, flags, version, name, payload)` tuples
    or mappings with those keys.  The encoding is intentionally tiny and
    deterministic: a 16-byte header followed by 12-byte record headers, a
    printable-ASCII name and opaque payload bytes, with no padding or trailing
    bytes.  That is enough for op/dtype/feature/backend requirements, producer
    identification and optional extension payloads without adding a heap parser
    to the target.

    规范的自描述载荷：16 字节头 + 12 字节记录头 + 可打印 ASCII 名称 + 不透明载荷，无填充、
    无尾随字节，目标端无需堆分配即可解析。
    """
    rows = []
    for record in records:
        if isinstance(record, dict):
            kind = record["kind"]
            flags = record.get("flags", 0)
            version = record.get("version", 0)
            name = record["name"]
            payload = record.get("payload", b"")
        else:
            kind, flags, version, name, payload = record
        if not isinstance(kind, int) or not 1 <= kind <= 255:
            raise SystemExit(f"blobfmt: metadata record kind {kind!r} is outside 1..255")
        if kind not in _META_KIND_NAMES:
            raise SystemExit(f"blobfmt: unknown metadata record kind {kind}")
        if not isinstance(flags, int) or not 0 <= flags <= 255:
            raise SystemExit(f"blobfmt: metadata flags {flags!r} is outside uint8")
        if not isinstance(version, int) or not 0 <= version <= 0xFFFF:
            raise SystemExit(f"blobfmt: metadata version {version!r} is outside uint16")
        raw_name = name.encode("ascii") if isinstance(name, str) else bytes(name)
        if not raw_name or len(raw_name) > 0xFFFF:
            raise SystemExit("blobfmt: metadata record name must be 1..65535 bytes")
        if any(byte < 0x21 or byte > 0x7E for byte in raw_name):
            raise SystemExit(f"blobfmt: metadata name {name!r} is not printable ASCII")
        raw_payload = bytes(payload)
        if len(raw_payload) > 0xFFFFFFFF:
            raise SystemExit("blobfmt: metadata payload exceeds uint32")
        rows.append((kind, flags, version, raw_name, raw_payload))
    encoded = bytearray(struct.pack(META_HEADER_PACK, META_MAGIC, META_SCHEMA_VERSION,
                                    META_HEADER_SIZE, 0, len(rows)))
    for kind, flags, version, raw_name, raw_payload in rows:
        encoded.extend(struct.pack(META_RECORD_PACK, kind, flags, version, len(raw_name), 0,
                                   len(raw_payload)))
        encoded.extend(raw_name)
        encoded.extend(raw_payload)
    return bytes(encoded)


def decode_meta(payload: bytes):
    """Decode a self-description payload, or return `None` for legacy META bytes.

    解码自描述载荷；不是 `INFRMETA` 的旧 META 字节返回 `None`（保持兼容）。
    """
    if len(payload) < len(META_MAGIC) or payload[:len(META_MAGIC)] != META_MAGIC:
        return None
    if len(payload) < META_HEADER_SIZE:
        raise SystemExit("blobfmt: metadata header is truncated")
    _magic, schema, header_size, flags, count = struct.unpack_from(META_HEADER_PACK, payload, 0)
    if schema != META_SCHEMA_VERSION:
        raise SystemExit(f"blobfmt: metadata schema {schema} is not {META_SCHEMA_VERSION}")
    if header_size != META_HEADER_SIZE or header_size > len(payload):
        raise SystemExit("blobfmt: metadata header_size is invalid")
    if flags != 0:
        raise SystemExit("blobfmt: metadata header flags are not zero")
    offset = header_size
    records = []
    for index in range(count):
        if offset + META_RECORD_HEADER_SIZE > len(payload):
            raise SystemExit(f"blobfmt: metadata record {index} header runs past the payload")
        kind, rflags, version, name_len, reserved, payload_len = struct.unpack_from(
            META_RECORD_PACK, payload, offset)
        offset += META_RECORD_HEADER_SIZE
        if kind not in _META_KIND_NAMES:
            raise SystemExit(f"blobfmt: unknown metadata record kind {kind}")
        if rflags & ~META_FLAG_REQUIRED:
            raise SystemExit(f"blobfmt: metadata record {index} has unknown flags {rflags}")
        if reserved != 0:
            raise SystemExit(f"blobfmt: metadata record {index} reserved field is not zero")
        if name_len == 0 or offset + name_len > len(payload):
            raise SystemExit(f"blobfmt: metadata record {index} name runs past the payload")
        name_bytes = payload[offset:offset + name_len]
        if any(byte < 0x21 or byte > 0x7E for byte in name_bytes):
            raise SystemExit(f"blobfmt: metadata record {index} name is not printable ASCII")
        offset += name_len
        if payload_len > len(payload) - offset:
            raise SystemExit(f"blobfmt: metadata record {index} payload runs past the payload")
        raw_payload = payload[offset:offset + payload_len]
        offset += payload_len
        records.append({
            "kind": kind,
            "flags": rflags,
            "version": version,
            "name": name_bytes.decode("ascii"),
            "payload": raw_payload,
        })
    if offset != len(payload):
        raise SystemExit("blobfmt: trailing bytes after the last metadata record")
    return records


def meta_for_graph(graph: bytes) -> bytes:
    """Self-description for a graph: producer + graph feature + ops + dtypes.

    图的默认自描述：producer、graph 版本要求、用到的算子与存储 dtype，全部排序且确定性。
    """
    version, _node_count, _slot_count, slots = walk_slots(graph)
    op_name = {code: name for name, code in OP.items()}
    used_ops = sorted({op_name[entry[0]] for entry in nodes(graph)})
    used_dtypes = sorted({DTYPE_NAMES[slot["dtype"]] for slot in slots})
    records = [
        (META_KIND_PRODUCER, 0, META_PRODUCER_VERSION, META_PRODUCER_NAME, b""),
        (META_KIND_REQUIRE_FEATURE, 0, version, "graph", b""),
    ]
    records.extend((META_KIND_REQUIRE_OP, 0, 1, name, b"") for name in used_ops)
    records.extend((META_KIND_REQUIRE_DTYPE, 0, 1, name, b"") for name in used_dtypes)
    return encode_meta(records)


def container_from_graph(graph: bytes, meta=None, external_table: bytes = b"", plan_hint: bytes = b"") -> bytes:
    """A deployable `.infr` from graph bytes: the producer the tree did not have.

    从图字节生成可部署的 `.infr`：树里此前缺的那个生产者。

    The section order and the flags are the committed fixtures' (META and GRAPH required, TENSORS /
    PLAN / STATE present and optional, CHECKSUM last and required). CHECKSUM is the SHA-256 of the
    GRAPH section, which is what the target-side reader never computes -- the containers exist so
    one file feeds every target, not so the MCU spends cycles hashing.
    段顺序与标志取自已提交的夹具（META 与 GRAPH 必需，TENSORS / PLAN / STATE 在但可选，
    CHECKSUM 最后且必需）。CHECKSUM 是 GRAPH 段的 SHA-256——目标端读取器从不计算它：容器是为了
    "一个文件喂所有目标"，不是为了在 MCU 上花周期算哈希。

    `meta is None` writes the deterministic self-description derived from the
    graph; an explicit bytes object is preserved (and `b""` keeps legacy opaque
    metadata).  `meta is None` 时写入由图推导出的确定性自描述；显式传入的字节原样保留
    （`b""` 保持旧式不透明 META）。 `external_table` 是 `encode_external_table`
    生成的载荷，默认空段保持旧夹具字节不变。
    """
    if len(graph) < 8 or graph[:8] != MAGIC:
        raise SystemExit("blobfmt: the graph payload is not an INFRKAT blob")
    payload = meta_for_graph(graph) if meta is None else meta
    return container_build([
        (SECTION_META, SECTION_FLAG_REQUIRED, payload),
        (SECTION_GRAPH, SECTION_FLAG_REQUIRED, graph),
        (SECTION_TENSORS, 0, bytes(external_table)),
        (SECTION_PLAN, 0, bytes(plan_hint)),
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

    stored_agree = all(
        item["width"] == ELEM_SIZE[item["stored_code"]]
        and name == DTYPE_NAMES[item["stored_code"]]
        for name, item in BUILTIN_DTYPES.items()
        if item["stored_code"] is not None
    )
    check(len(BUILTIN_DTYPES) == 7 and stored_agree
          and BUILTIN_DTYPES["bf16"]["numpy"] == "uint16"
          and BUILTIN_DTYPES["u8"]["stored_code"] is None
          and BUILTIN_DTYPES["f32"]["onnx_code"] == 1
          and BUILTIN_DTYPES["i8"]["tflite_code"] == 9
          and BUILTIN_DTYPES["i8"]["quant_kinds"] == ["none", "tensor", "channel", "group"]
          and QUANT_INFO["group"]["per_group"] and not QUANT_INFO["group"]["uses_zero_point"],
          "builtin dtype facts agree with the generated stored-dtype table")
    referenced_attrs = {attr for descriptor in OP_DESCRIPTORS.values()
                        for attr in descriptor["attrs"]}
    check(OP_SCHEMA_VERSION == 1 and set(OP_DESCRIPTORS) == set(OP)
          and OP_DESCRIPTORS["conv2d"]["arity"] == 3
          and OP_DESCRIPTORS["conv2d"]["roles"] == ["input", "filter", "bias"]
          and OP_DESCRIPTORS["mean_hw"]["handler"] == "mean"
          and OP_DESCRIPTORS["mean_hw"]["lowering"] == "alias:mean"
          and "fp32/none" in OP_DESCRIPTORS["conv2d"]["dtype_quant"],
          "op descriptors cover every generated op and link their matrix row")
    check(ATTR_SCHEMA_VERSION == 1 and referenced_attrs <= set(ATTR_SCHEMA)
          and ATTR_SCHEMA["stride"] == {"type": "u32x2", "default": [1, 1], "values": []}
          and ATTR_SCHEMA["axis"]["default"] is None
          and ATTR_SCHEMA["act"]["type"] == "activation"
          and "relu" in ATTR_SCHEMA["act"]["values"]
          and ATTR_SCHEMA["mode"]["values"] == ["nearest", "bilinear"],
          "attribute schema covers every descriptor attr with types, values and defaults")

    v8 = build(
        [("x_f16", [2], b"", DTYPE_F16, None)],
        [{"op": "input", "inputs": [], "outputs": ["x_f16"]}],
        version=VERSION_V8,
    )
    version, _node_count, _slot_count, slots = walk_slots(v8)
    check(version == VERSION_V8 and slots[0]["dtype"] == DTYPE_F16 and rebuild(v8) == v8,
          "v8 keeps v7 F16/BF16 records and rebuilds byte-identically")

    table = encode_external_table([
        {"slot_index": 0, "offset": 8, "length": 16, "crc32": 0x12345678},
    ])
    produced = container_from_graph(v8, external_table=table)
    decoded = container_external_table(produced)
    check(len(decoded) == 1 and decoded[0]["slot_index"] == 0 and decoded[0]["offset"] == 8
          and decoded[0]["length"] == 16 and decoded[0]["crc32"] == 0x12345678
          and decoded[0]["flags"] == TENSORS_FLAG_EXTERNAL,
          "v8 external-weight table round-trips through the container")
    check(container_external_table(container_from_graph(v8)) == [],
          "an empty TENSORS section decodes as no external table")
    plan_payload = encode_plan_hint(4, 2, 128)
    plan_produced = container_from_graph(v8, external_table=table, plan_hint=plan_payload)
    check(container_plan_hint(plan_produced) == {
        "version": 1, "flags": 0, "slot_count": 4, "node_count": 2, "workspace_bytes": 128},
        "v8 plan hint round-trips through the container")
    check(container_plan_hint(container_from_graph(v8)) is None,
          "an empty PLAN section decodes as no structured plan hint")
    check(decode_plan_hint(b"INFRSEQ\0") is None,
          "the legacy INFRSEQ marker is not a structured plan hint")
    for label, bad_plan in (
            ("truncated plan", lambda: decode_plan_hint(plan_payload[:-1])),
            ("plan schema", lambda: decode_plan_hint(plan_payload[:8] + b"\x02\x00" + plan_payload[10:])),
            ("plan flags", lambda: decode_plan_hint(plan_payload[:12] + b"\x01\x00\x00\x00" + plan_payload[16:])),
            ("plan reserved", lambda: decode_plan_hint(plan_payload[:28] + b"\x01\x00\x00\x00")),
            ("plan trailing", lambda: decode_plan_hint(plan_payload + b"\x00")),
            ("plan write flags", lambda: encode_plan_hint(1, 1, 0, flags=1))):
        try:
            bad_plan()
        except SystemExit:
            pass
        else:
            check(False, f"plan hint {label} is refused")
    check(True, "malformed plan hint declarations are refused")
    for label, bad_table in (
            ("duplicate slot", lambda: encode_external_table([
                {"slot_index": 0, "offset": 0, "length": 4, "crc32": 0},
                {"slot_index": 0, "offset": 4, "length": 4, "crc32": 0}])),
            ("unknown flag", lambda: encode_external_table([
                {"slot_index": 0, "flags": 4, "offset": 0, "length": 4, "crc32": 0}])),
            ("truncated table", lambda: decode_external_table(table[:-1])),
            ("bad magic", lambda: decode_external_table(b"BADMAGIC" + table[8:]))):
        try:
            bad_table()
        except SystemExit:
            pass
        else:
            check(False, f"external-weight {label} is refused")
    check(True, "external-weight malformed declarations are refused")

    return failures


def tile4_selftest() -> int:
    """Prove the tile4 pack/unpack pair and its shape refusals.

    证明 tile4 打包/解包这一对及其形状拒绝。
    """
    failures = 0
    rows, k = 8, 12
    original = [float(i) * 0.25 - 3.0 for i in range(rows * k)]
    packed = tile4_pack(original, rows, k)
    unpacked = tile4_unpack(packed, rows, k)
    if unpacked != original or len(packed) != rows * k * 4:
        failures += 1
        print("[blobfmt:selftest] FAIL tile4 pack/unpack round trip")
    else:
        k_tiles = k // 4
        agree = all(
            struct.unpack_from("<f", packed, (((rb * k_tiles + kb) * 16) + (kk * 4) + rr) * 4)[0]
            == original[(rb * 4 + rr) * k + (kb * 4 + kk)]
            for rb in range(rows // 4)
            for kb in range(k_tiles)
            for kk in range(4)
            for rr in range(4))
        if agree:
            print("[blobfmt:selftest] PASS tile4 pack/unpack 96/96 elements")
        else:
            failures += 1
            print("[blobfmt:selftest] FAIL tile4 layout disagrees with the documented tile order")
    for bad_rows, bad_k in ((6, 8), (8, 6)):
        try:
            tile4_pack([0.0] * (bad_rows * bad_k), bad_rows, bad_k)
        except SystemExit:
            pass
        else:
            failures += 1
            print(f"[blobfmt:selftest] FAIL tile4 accepted {bad_rows}x{bad_k}")
    try:
        tile4_unpack(packed[:-1], rows, k)
    except SystemExit:
        pass
    else:
        failures += 1
        print("[blobfmt:selftest] FAIL tile4 unpack accepted a truncated payload")
    if not failures:
        print("[blobfmt:selftest] PASS tile4 shape and length refusals")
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
        meta_payload = back[0][2]
        try:
            records = decode_meta(meta_payload)
        except SystemExit as exc:
            print(f"[blobfmt:selftest] FAIL the produced self-description is malformed: {exc}")
            failures += 1
        else:
            if not records or records[0]["kind"] != META_KIND_PRODUCER or \
                    records[0]["name"] != META_PRODUCER_NAME:
                print("[blobfmt:selftest] FAIL the produced self-description lacks its producer")
                failures += 1
            elif not any(item["kind"] == META_KIND_REQUIRE_FEATURE and item["name"] == "graph"
                         and item["version"] == 3 for item in records):
                print("[blobfmt:selftest] FAIL the produced self-description lacks graph@3")
                failures += 1
            else:
                print(f"[blobfmt:selftest] PASS self-description ({len(records)} record(s), "
                      f"deterministic {len(meta_payload)} B)")
            if container_from_graph(graph) != container_from_graph(graph):
                print("[blobfmt:selftest] FAIL the producer is not deterministic")
                failures += 1
            if container_sections(container_from_graph(graph, meta=b""))[0][2] != b"":
                print("[blobfmt:selftest] FAIL explicit empty metadata was not preserved")
                failures += 1
            ext_meta = encode_meta([
                (META_KIND_EXTENSION, META_FLAG_REQUIRED, 2, "vendor:demo", b"\x01\x02"),
                (META_KIND_EXTENSION, 0, 1, "vendor:optional", b""),
            ])
            ext_records = decode_meta(ext_meta)
            if ext_records is None or len(ext_records) != 2 or ext_records[0]["flags"] != META_FLAG_REQUIRED:
                print("[blobfmt:selftest] FAIL metadata extensions do not round-trip")
                failures += 1
    # Duplicate GRAPH and META sections must be refused rather than picking one silently.
    if graph_fixture.exists():
        graph = container_sections(graph_fixture.read_bytes())[1][2]
        duplicate = container_build([
            (SECTION_META, 0, b""),
            (SECTION_GRAPH, SECTION_FLAG_REQUIRED, graph),
            (SECTION_GRAPH, SECTION_FLAG_REQUIRED, graph),
        ])
        try:
            container_sections(duplicate)
        except SystemExit as exc:
            if "duplicate GRAPH section" not in str(exc):
                print(f"[blobfmt:selftest] FAIL duplicate GRAPH gave the wrong reason: {exc}")
                failures += 1
            else:
                print("[blobfmt:selftest] PASS duplicate GRAPH section is refused")
        else:
            print("[blobfmt:selftest] FAIL duplicate GRAPH section was accepted")
            failures += 1

    # The read-modify-write path is checked against every committed blob, not against a fixture
    # this file built itself: a writer and a reader can share the same misunderstanding, and that
    # is the only failure mode this check is worth having.
    #
    # 读-改-写这条路径对着每个已提交的 blob 检查，而不是对着本文件自己造的夹具：写器和读器可以
    # 共享同一个误解，而那正是这个检查值得存在的唯一理由。
    failures += rebuild_check()
    failures += dtype_selftest()
    failures += tile4_selftest()

    if failures:
        print(f"[blobfmt:selftest] FAIL ({failures} problem(s))")
        return 1
    print(f"[blobfmt:selftest] OK ({len(fixtures)} fixture(s), byte-identical rebuild)")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(container_selftest())
    sys.exit("blobfmt: usage: blobfmt.py --selftest")
