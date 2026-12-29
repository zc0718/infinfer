"""Translate a TFLite model into the blob this library executes.

**Why this file exists.** ONNX was the first front end because it is the language exports are
written in, but `.tflite` is the de facto format for exactly the models this library targets --
a quantised network on a microcontroller. A library whose only door is ONNX cannot claim to
consume "the models people actually ship", and the census that produced B1/B2 read `.tflite`
files. So both front ends land in the **same** blob: one interchange format, two producers, and
"the same model from either side behaves the same" becomes something a test can assert rather
than something a document promises.

**What this module is not, yet.** It reads the operators the blob can already carry and refuses
every other one *by name*. That refusal list is the work list, in public, and `census_gate` reads
it the same way it reads `onnx_subset.DEFERRED`: a front-end operator the matrix claims must map
to a blob node, or say here why it does not.

本文件存在的理由：ONNX 是第一个前端，因为导出是用它写的；但 `.tflite` 恰恰是本库所瞄准的那类模型
——单片机上的量化网络——的事实格式。只有一个门的库不能声称"消费人们真正发布的模型"，而产出 B1/B2
那份清点读的就是 `.tflite`。所以两个前端落在**同一个** blob 上：一种交换格式、两个生产者，于是
"同一个模型从哪边进来行为都一样"变成**测试能断言**的东西，而不是文档里的承诺。

本模块现在**不是**什么：它读 blob 已经载得动的算子，其余**逐条按名字拒绝**。那份拒绝清单就是公开
的工作清单，`census_gate` 读它的方式与读 `onnx_subset.DEFERRED` 相同：矩阵声称的前端算子要么映射
到 blob 节点，要么在这里说清为什么还没有。
"""

import math
import pathlib
import struct
import sys

_HERE = pathlib.Path(__file__).resolve().parent
ROOT = _HERE.parents[1]
VENDOR = ROOT / "workspace" / "referential_repos" / "tflite-micro" / "tensorflow" / "lite" / "micro"

# Two places to find the schema, in the order that makes the package work anywhere:
#
#   1. **beside this file**, which is where it is installed. It is a generated file (from TFLite's
#      `schema.fbs`, Apache-2.0) and it ships with the `python_bindings` component so a `.tflite`
#      reader keeps working from an installed package and not only from a source tree;
#   2. the vendored checkout under `workspace/`, which is **not** in the repository and not in any
#      package -- useful while developing against a fresh copy of tflite-micro.
#
# 两个找 schema 的地方，顺序是"让安装好的包在哪里都能用"：

#   1. **本文件旁边**，也就是它被安装的位置。它是一个生成文件（来自 TFLite 的 `schema.fbs`，
#      Apache-2.0），随 `python_bindings` 组件发货，于是 `.tflite` 读器在安装包里也能用，而不只是在
#      源码树里；
#   2. `workspace/` 下那份 vendored 检出——它**不在**仓库里、也不在任何包里，对着一份新的
#      tflite-micro 开发时才有用。
for _candidate in (_HERE, VENDOR / "python"):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def _schema():
    """The schema, imported lazily so a host without it skips rather than fails.

    schema 延迟导入：没有它的机器跳过而不是失败。"""
    import schema_py_generated as schema  # noqa: E402

    return schema


# Operators the importer serves by rewriting the graph rather than by emitting a node: `RELU`
# becomes the producing node's activation byte. Kept apart from `BUILTINS` on purpose -- `BUILTINS`
# maps an operator to a blob op code, and a folded operator has none: listing it there would make
# R13's target check look for an op called `relu` that the frozen table does not have.
#
# 导入器靠**改写图**而不是靠产出节点来服务的算子：`RELU` 会变成产出节点的激活字节。刻意与
# `BUILTINS` 分开——`BUILTINS` 把算子映到 blob 算子码，而折叠型算子没有码：把它列进去会让 R13
# 的目标检查去找一个冻结表里并不存在的 `relu` 算子。
FOLDED = {"RELU"}

# Operators this front end **lowers** into nodes that already exist, rather than translating one to
# one. A lowered operator is neither folded into a producer's activation byte nor passed through: it
# becomes several nodes, so it needs its own bucket and `check()` has to admit it.
#
# `LEAKY_RELU` is here because the ONNX front end has lowered it for as long as the two have existed
# side by side (`maximum(x, alpha * x)`), and the disagreement cost real models: the census counted
# 23 of them as blocked over an operator one importer already handled. Two front ends that disagree
# about what "the subset" contains are two subsets, and the smaller one is not a policy.
#
# 本前端**降级**成已有节点、而不是一对一翻译的算子。降级的算子既不是折进产出者的激活字节，也不是
# 直穿：它变成好几个节点，所以需要自己的桶，`check()` 必须收下它。
#
# `LEAKY_RELU` 在这里，是因为 ONNX 前端自从两者并存以来就一直在降级它（`maximum(x, alpha * x)`），
# 而这份不一致有真实的代价：普查把 23 个模型记成被一个"已经有一个导入器支持"的算子挡住。两个前端对
# "子集包含什么"意见不同，就是两个子集，而小的那个不是策略。
LOWERED = {"LEAKY_RELU"}


class Unsupported(Exception):
    """A model this front end cannot translate, naming the reason."""


# BuiltinOperator -> the blob op this front end emits. The values are the *keys* `blobfmt.OP`
# uses, so a name that is not in the blob format cannot be written here by accident.
#
# BuiltinOperator → 本前端产出的 blob 算子；值是 `blobfmt.OP` 的键，所以 blob 格式里没有的名字写不
# 进来。
BUILTINS = {
    "SOFTMAX": "softmax",
    "PAD": "pad",
    # `PADV2` is the same node whenever its fill is zero; the record has no value field, so a
    # non-zero fill is refused in the branch rather than silently padded with zeros.
    #
    # `PADV2` 在填充为零时就是同一个节点；记录没有值字段，所以非零填充在分支里按名字拒绝，而不是
    # 悄悄按零填充。
    "PADV2": "pad",
    "ADD": "add",
    "MUL": "mul",
    "SUB": "sub",
    "DIV": "div",
    "MAXIMUM": "maximum",
    "MINIMUM": "minimum",
    # The three the first real speech model needed, and the first ones whose filters are described
    # by a TFLite-specific layout: `CONV_2D` is already OHWI (what the blob's conv reads), the
    # depthwise filter is not (see `depthwise_filter`), and `FULLY_CONNECTED` is the same
    # `[out][in]` matrix the ONNX `Gemm` path hands to `fc`.
    #
    # 第一个真实语音模型需要的三个，也是第一批滤波器布局与 TFLite 强相关的算子：`CONV_2D` 本来就是
    # OHWI（blob 的卷积读的布局），深度卷积的滤波器不是（见 `depthwise_filter`），
    # `FULLY_CONNECTED` 则是 ONNX `Gemm` 那条路交给 `fc` 的同一个 `[out][in]` 矩阵。
    # A transpose convolution shares the filter layout with `CONV_2D` -- OHWI, measured on the real
    # models rather than assumed from the operator's name -- so it needs no transformation here,
    # only the geometry, which is derived from the output extent the model asks for.
    #
    # 转置卷积的滤波器布局与 `CONV_2D` 相同——OHWI，是在真实模型上量出来的而不是从算子名字猜的——
    # 所以这里不需要变换，只需要几何，而几何由模型要求的输出尺寸推出来。
    "TRANSPOSE_CONV": "transpose_conv",
    # The singular-value filter: a bank of filters whose activations are remembered for a few steps.
    # Its state is a variable tensor in the model, so the importer keeps it as a **runtime** slot --
    # unlike the fused LSTM's carried states, which are zero-filled because that operator reads them
    # and this one writes to them.
    #
    # 奇异值滤波器：一组滤波器，其激活值被记住若干步。它的状态在模型里是可变张量，所以导入器把它保留为
    # **运行期**槽——与 fused LSTM 的携带状态不同：那个算子读它们，而这个算子写它。
    "SVDF": "svdf",
    "CONV_2D": "conv2d",
    "DEPTHWISE_CONV_2D": "conv2d",
    "FULLY_CONNECTED": "fc",
    # `STRIDED_SLICE` never reaches the binary fallthrough -- it has its own branch and becomes a
    # chain of single-axis `slice` nodes -- but it belongs here so `check()` accepts the operator
    # and the operator's own type rule (integer constants) applies to it.
    #
    # `STRIDED_SLICE` 不会走到二元分支——它有独立分支、会变成一串单轴 `slice` 节点——但仍列在这里，
    # 这样 `check()` 接受这个算子，算子自身的类型规则（整数常量）也会作用到它身上。
    "STRIDED_SLICE": "slice",
    # The fused LSTM. Its fifteen operands are why blob version 5 exists (gaps G-245); `check()`
    # accepts it here so the operator's own type rule applies, and the arm below spells the fifteen
    # references out in the operator's order.
    #
    # fused LSTM。它的十五个操作数就是 blob v5 存在的理由（gaps G-245）；`check()` 在这里接受它，
    # 于是算子自身的类型规则会用上，而下面的分支按该算子的顺序把这十五个引用写出来。
    "UNIDIRECTIONAL_SEQUENCE_LSTM": "lstm_fused",
    # The six whose blob operators already existed and only the TFLite parameter arm was missing.
    # They were the seven entries R13's second door found (gaps G-240): the matrix had claimed them
    # since the front end landed, and nothing had ever asked whether the importer could serve them.
    # `RELU` is not here because it becomes the producing node's activation byte rather than a node
    # of its own.
    #
    # 六个 blob 算子早已存在、只缺 TFLite 参数支的。它们就是 R13 第二扇门找到的那七条（gaps
    # G-240）：矩阵从前端落地起就声称着它们，而"导入器能否服务"从来没人问过。`RELU` 不在此列，
    # 因为它是折成产出节点的激活字节，而不是自成节点。
    "TRANSPOSE": "transpose",
    # Both spellings, because they are the same function with the bounds arriving in different
    # places: V4 carries them as `options`, V5 as **input tensors**. The blob node takes them as
    # parameters either way, so the two arms differ only in where they are read -- and the fact that
    # the blob cannot express a *dynamic* bound is the reason `max_output_size` has to be a constant
    # here, refused by name when it is not.
    #
    # 两种拼写都要，因为它们是同一个函数、只是把边界从不同的地方送进来：V4 用 `options`、V5 用
    # **输入张量**。blob 节点两种情况下都把边界当参数，所以两条分支只差"从哪儿读"——而 blob 表
    # 达不了**动态**上界，正是这里 `max_output_size` 必须为常量、且不是常量时按名拒绝的理由。
    "NON_MAX_SUPPRESSION_V4": "nms",
    "NON_MAX_SUPPRESSION_V5": "nms",
    "CONCATENATION": "concat",
    "SLICE": "slice",
    "MAX_POOL_2D": "max_pool2d",
    "MEAN": "mean_hw",
    "RESIZE_NEAREST_NEIGHBOR": "resize",
    # `LOGISTIC` becomes the blob's **activation operator** (code 29) rather than a fourth
    # spelling of `sigmoid`: the model's logistic writes a tensor of its own, and a consumer
    # (`MUL`, in the detector) reads that tensor as a value. Folding it into a producer's
    # activation byte would only be possible where the producer's output is not also read, and
    # in a `silu` graph both operands of the multiply are read.
    #
    # `LOGISTIC` 变成 blob 的**激活算子**（码 29），而不是 `sigmoid` 的第四种拼写：模型的 logistic
    # 写出一个自己的张量，而消费者（检测器里的 `MUL`）把那个张量当值读。折进生产者的激活字节只在
    # "生产者输出不被别处读"时可行，而 `silu` 图里乘法的两个操作数都被读。
    "LOGISTIC": "activation",
}

# Operators that change how a tensor is spelled, never its numbers. The blob names tensors by slot
# and reads every extent from the slot table, so a reshape that preserves the element count is an
# **alias**: no node, no second buffer, and the downstream operator reads the same slot. This is
# the rule the ONNX front end already applies to `Reshape`/`Flatten`, kept identical on purpose --
# "the same model behaves the same from either side" cannot survive two different reshape rules.
#
# 只改张量拼写、不改数字的算子。blob 按槽命名张量、所有尺寸都从槽表读，所以保持元素个数的 reshape
# 是一个**别名**：没有节点、没有第二块缓冲，下游算子读同一个槽。这就是 ONNX 前端对
# `Reshape`/`Flatten` 已有的规则，故意保持同一套——"同一个模型从哪边进来行为都一样"经不起两套
# reshape 规则。
PASSTHROUGH = {"RESHAPE"}

# Operators a real model uses and this front end does not read yet, with the reason. Same rule as
# `onnx_subset.DEFERRED`: an entry with a reason is a work item, silence is a defect.
#
# 真实模型会用、而本前端还没读的算子，连带理由。规则与 `onnx_subset.DEFERRED` 相同：带理由的条目是
# 工作项，沉默是缺陷。
DEFERRED = {
    # The three operators the 149-model corpus uses and this front end does not read. Each is here
    # with what would remove it, because "not in the subset" without a reason is the silence the rule
    # above refuses -- and the census names all three as blockers, so a reader deserves to know which
    # kind of gap each one is.
    #
    # 149 个模型的语料用到、而本前端不读的三个算子。每一个都带着"什么能把它去掉"，因为不带理由的
    # "不在子集里"正是上面那条规则拒绝的沉默——而普查把这几个都命名为 blocker，读的人有权知道每一个
    # 是哪一种缺口。
    "CUSTOM": "a custom op is a vendor's own kernel under a name only its runtime registry knows; the "
              "blob format has names for *our* operators and no way to carry an implementation, so "
              "this is a boundary rather than a work item -- a model with one can be served only by "
              "the library that registered it",
    # Measured 2026-12-08 rather than guessed, which is what the first version of this note asked
    # for: the two corpus models cast `UINT32 -> INT32` twice, then `INT16 -> FLOAT32` (float model)
    # or `INT16 -> INT32` (int8 model), and the int8 model's output is `INT32 -> INT8`. **None of
    # them keeps the dtype**, so the pass-through rule that covers `RESHAPE` does not apply; and
    # none is the `f32 <-> i8` pair `quantize`/`dequantize` were built for -- these convert 16- and
    # 32-bit integers, which is a change of the numbers, not of their spelling, so a bit copy would
    # be wrong. The models are also blocked by `CUSTOM`, so this is not the binding constraint on
    # either of them: recording why the two obvious rules do not apply is worth more than an
    # operator nothing here would then be able to run.
    #
    # 2026-12-08 量出来的，而不是猜的——这正是本条最初那版要求的那一步：两个语料模型各有两次
    # `UINT32 -> INT32`，随后是 `INT16 -> FLOAT32`（浮点模型）或 `INT16 -> INT32`（int8 模型），
    # 而 int8 模型的输出是 `INT32 -> INT8`。**没有一个保持 dtype**，所以覆盖 `RESHAPE` 的直穿
    # 规则不适用；也没有一个是 `quantize`/`dequantize` 为的 `f32 <-> i8` 那一对——这些转换的是
    # 16 位与 32 位整数，变的是数字本身而不是它的拼写，按字节拷贝会错。这两个模型同时还被
    # `CUSTOM` 挡住，所以本算子不是其中任何一个的约束项：写清两条显然的规则为什么不适用，比
    # 添一个"添完之后这里仍然跑不起来"的算子更有价值。
    # Control flow is a boundary for the same reason `CUSTOM` is: the blob format has no node that
    # carries a *subgraph*, and `resource_variables.tflite` also leans on `VAR_HANDLE` /
    # `READ_VARIABLE` / `CALL_ONCE`, which is a mutable-state model this subset does not have. The
    # operator surfaced only after `lstm_fused` became dispatchable and the census's "one row short"
    # population changed -- which is the point of measuring instead of listing.
    #
    # 控制流与 `CUSTOM` 同因属于边界：blob 格式里没有节点能承载**子图**，而 `resource_variables.tflite`
    # 还依赖 `VAR_HANDLE` / `READ_VARIABLE` / `CALL_ONCE`，那是本子集没有的可变状态模型。这个算子是在
    # `lstm_fused` 变成可派发、普查的"恰好差一行"population 改变**之后**才现身的——这正是"用测量而不是
    # 列清单"的意义。
    "IF": "control flow: a node would have to carry a subgraph, and the blob format has no such "
          "node; the one corpus model that uses it also needs VAR_HANDLE / READ_VARIABLE / "
          "CALL_ONCE, which is mutable state this subset does not have",
    # `PACK` is a stack along an axis **none of its operands has**, and the library has a node for it
    # (`pack`, `p = (axis, values_count)`). What is missing is on this side: the blob format's
    # operator vocabulary is frozen in three places that must agree (the writer's table and both
    # readers' dispatches), and a new code there is a format decision rather than a translation --
    # the same wall `CONV_2D` would hit if it were not already in all three. Deferring it here keeps
    # the matrix's claim honest: the node exists, the path from a model into it does not yet.
    #
    # `PACK` 是沿一条**任何操作数都没有的轴**的堆叠，本库有它的节点（`pack`，`p = (轴, 个数)`）。缺的
    # 在这一侧：blob 格式的算子词表冻结在三个必须一致的地方（写出器的表与两个读取器的分派），在那里加
    # 一个编码是格式决定而不是一次翻译——与 `CONV_2D` 若无缘存在于那三处时会撞上的同一堵墙。在这里
    # defer 它，是为了让矩阵的认领保持诚实：节点有了，从模型进到它的路还没有。
    "PACK": "the library has a `pack` node, but the blob format's operator vocabulary is frozen in "
            "three tables that must agree -- a new code there is a format decision, not a translation",
    # `SHAPE` produces **integer data about a tensor** rather than a value computed from it. The
    # library has a node for it, but this importer emits blobs whose operators are the matrix's
    # rows, and a blob would additionally have to state that the one int32 slot is not a quantised
    # activation. That is an extension of the blob vocabulary rather than a translation, so it is
    # deferred with the reason instead of being translated badly.
    #
    # `SHAPE` 产出的是**关于张量的整数数据**，而不是从张量算出的值。本库有它的节点，但本导入器产出的
    # blob 的算子就是矩阵里的行，而一个 blob 还得额外声明那个 int32 槽不是量化激活。那是 blob 词汇的
    # 一次扩展而不是一次翻译，所以带理由 defer，而不是做一次糟糕的翻译。
    "SHAPE": "the library has a `shape` node, but a blob would also have to state that its int32 "
             "slot is not a quantised activation -- an extension of the blob vocabulary",
    "CAST": "measured: the corpus's four casts are UINT32->INT32 (twice), INT16->FLOAT32 and "
            "INT16->INT32, plus INT32->INT8 at the int8 model's output -- none keeps the dtype, so "
            "the pass-through rule does not apply, and none is the f32<->i8 pair "
            "`quantize`/`dequantize` serve, so those do not either. Both models are blocked by "
            "`CUSTOM` as well, which is why this stays a boundary with a measurement instead of a "
            "work item",
}


def op_name(schema, code):
    """`BuiltinOperator` code -> its name, without a hand-written table that can go stale.

    `BuiltinOperator` 编码 → 名字，不手写会过期的表。"""
    for name in dir(schema.BuiltinOperator):
        if name.isupper() and getattr(schema.BuiltinOperator, name) == code:
            return name
    return f"<builtin {code}>"


def tensor_shape(model, tensor):
    """A tensor's dimensions, preferring the concrete `shape` over the `shape_signature`.

    The signature describes a **dynamic** model and legitimately carries `-1` for an extent that is
    only known at run time; preferring it made every arithmetic that multiplies extents compute a
    negative element count on the first real file (the sine model's first fc reported an input of
    `-1` values). The concrete `shape` is what the exporter wrote, so that is what a translator
    that needs numbers has to read; the signature is the fallback for a tensor whose `shape` is
    empty.

    签名用来描述**动态**模型，合法的携带 `-1`（运行期才知道的尺寸）；优先它会让每个乘尺寸的算术
    在第一个真实文件上算出负的元素个数（正弦模型的第一个 fc 就把输入报成 `-1` 个值）。具体的
    `shape` 才是导出器写下的东西，需要数字的翻译器要读的是它；`shape` 为空时才退回签名。
    """
    shape = list(tensor.shape) if tensor.shape is not None else []
    if shape:
        return shape
    if getattr(tensor, "shapeSignature", None) is not None:
        return list(tensor.shapeSignature)
    return shape


def tensor_name(tensor, index):
    """A tensor's name as `str`.

    A `.tflite` file stores names as **bytes**, while a blob slot's name is a string field; the
    in-memory fixtures this module grew up on used `str`, which is why the difference only showed
    up on the first file read from disk. Decoding here keeps every downstream use one type.

    `.tflite` 文件把名字存成 **bytes**，而 blob 槽的名字是字符串字段；本模块长大的那些内存夹具用的
    是 `str`，所以这个差别只在第一个从磁盘读出的文件上暴露。在这里解码，下游就只有一个类型。
    """
    name = tensor.name
    if isinstance(name, bytes):
        name = name.decode("utf-8", "replace")
    return name or f"t{index}"


def constant_ints(model, schema, tensor):
    """The integers a constant integer tensor holds, or `None` when it is not a constant.

    Throws `Unsupported` for a float tensor: a slice's bounds have to be integers, and reading
    float bytes as integers would produce bounds that look plausible and select the wrong window.

    常量整数张量里的整数；不是常量时返回 `None`。浮点张量抛 `Unsupported`——切片的边界必须是整数，
    把浮点字节当整数读会得到看起来合理、却选中错误窗口的边界。
    """
    import struct

    index = tensor.buffer if tensor.buffer is not None else 0
    holder = model.buffers[index] if 0 <= index < len(model.buffers) else None
    if holder is None or holder.data is None:
        return None
    if tensor.type == schema.TensorType.INT64:
        code = "q"
    elif tensor.type == schema.TensorType.INT32:
        code = "i"
    else:
        raise Unsupported(f"tensor {tensor_name(tensor, 0)!r} has type {tensor.type}; a slice "
                          "bound must be an integer")
    raw = bytes(holder.data)
    count = len(raw) // struct.calcsize(code)
    return list(struct.unpack(f"<{count}{code}", raw[:count * struct.calcsize(code)]))


def tensor_kind(tensor, schema):
    """`"f32"`, `"i8"` or `"i32"` -- the three widths a v3 slot can carry -- or a named refusal.

    The widths are the format's, not the model's: a `.tflite` file may hold `uint8` or `int16`
    activations, and a slot table that cannot say `int16` would silently reinterpret the bytes.

    `"f32"`/`"i8"`/`"i32"`——v3 槽能装的三种宽度——否则按名字拒绝。宽度是**格式**的而不是模型的：
    `.tflite` 里可能有 `uint8` 或 `int16` 激活，而说不清 `int16` 的槽表会把字节悄悄重新解释。
    """
    if tensor.type == schema.TensorType.FLOAT32:
        return "f32"
    if tensor.type == schema.TensorType.INT8:
        return "i8"
    if tensor.type == schema.TensorType.INT32:
        return "i32"
    raise Unsupported(f"tensor {tensor_name(tensor, 0)!r} has type "
                      f"{enum_name(schema.TensorType, tensor.type)}; a v3 slot carries f32, i8 or "
                      "i32, and this front end does not translate another width")


def quant_record(tensor, slot_dims):
    """The blob's quantisation record for a tensor, or `None` when it carries none.

    TFLite states one `scale` per tensor, or one per entry of `quantizedDimension` for a
    per-channel weight. The blob's table is one entry per **outermost** axis entry, so a
    per-channel tensor is accepted only when the count matches `slot_dims[0]` -- which it does
    after the re-layouts this importer already applies (a depthwise filter's scales are per output
    channel, and the re-layout makes output channels the outermost axis). Anything else would be
    read with the wrong stride, which is invisible, so it is refused.

    TFLite 的 `scale` 是每张量一个，或逐通道权重按 `quantizedDimension` 的每个条目一个。blob 的表是
    每个**最外层**轴条目一个，所以逐通道张量只在数量与 `slot_dims[0]` 相符时才被接受——经过本导入器
    已有的重排之后它确实相符（深度卷积的 scale 按输出通道，而重排让输出通道成为最外层轴）。其余情形
    会按错误的步长被读过去，而这种错看不出来，所以按名字拒绝。
    """
    quant = getattr(tensor, "quantization", None)
    scales = [float(v) for v in (quant.scale if quant is not None and quant.scale is not None else [])]
    zero_points = [int(v) for v in
                   (quant.zeroPoint if quant is not None and quant.zeroPoint is not None else [])]
    if not scales:
        return None
    if len(scales) == 1:
        return {"kind": "tensor", "scale": scales[0],
                "zero_point": zero_points[0] if zero_points else 0, "channel_scales": ()}
    if not slot_dims or int(slot_dims[0]) != len(scales):
        raise Unsupported(f"tensor {tensor_name(tensor, 0)!r} carries {len(scales)} per-channel "
                          f"scale(s) but its slot's outermost axis is "
                          f"{int(slot_dims[0]) if slot_dims else 0}")
    return {"kind": "channel", "scale": 0.0, "zero_point": 0, "channel_scales": scales}


def enum_name(owner, code):
    """A schema enum's name for a code, read off the generated module rather than hand-copied.

    由生成的模块读出枚举名，而不是手抄一张会过期的表。"""
    for name in dir(owner):
        if name.isupper() and getattr(owner, name) == code:
            return name
    return f"<{code}>"


# TFLite's fused activations, keyed by the schema's name. Every code the blob's `ACT` table has is
# listed, so an activation that is missing here is a refusal and never a silent `none`.
#
# TFLite 的融合激活，按 schema 的名字做键。blob 的 `ACT` 表里有的编码全部列出，于是这里缺席的激活
# 是拒绝，永远不会悄悄变成 `none`。
FUSED_ACTIVATIONS = {"NONE": "none", "RELU": "relu", "RELU_N1_TO_1": "relu_n1_to_1",
                     "RELU6": "relu6", "TANH": "tanh", "SIGN_BIT": "sign_bit"}


def spatial_padding(padding, in_extent, kernel, stride):
    """`(out_extent, before, after)` for TFLite's SAME and VALID padding.

    SAME is **asymmetric** whenever the input is not a multiple of the stride -- `total =
    (out-1)*stride + kernel - in`, `before = total // 2`, `after = total - before` -- and the blob's
    conv record carries **one** pad value per axis. Pre-padding with a `pad` node and running the
    convolution at pad 0 is exact for every geometry, where rounding `total` into one symmetric
    value would shift the window by a pixel and produce a valid graph with wrong numbers.

    SAME 在输入不是步长整数倍时**不对称**——`total = (out-1)*stride + kernel - in`，
    `before = total // 2`、`after = total - before`——而 blob 的卷积记录每条轴只有**一个**填充值。
    先用 `pad` 节点预填充、再让卷积按 pad 0 跑，对任何几何都精确；把 `total` 折成一个对称值会让
    窗口平移一个像素，产出一张合法但数字错的图。
    """
    if padding == "SAME":
        out = (in_extent + stride - 1) // stride
        total = max((out - 1) * stride + kernel - in_extent, 0)
        return out, total // 2, total - total // 2
    if in_extent < kernel:
        return 0, 0, 0
    return (in_extent - kernel) // stride + 1, 0, 0


def depthwise_filter(model, tensor, payload, kind="f32"):
    """`(1, kh, kw, oc)` -> `(oc, kh, kw, 1)`, the layout the blob's grouped convolution reads.

    This is a real transpose, not a reshape: TFLite's depthwise filter varies the channel fastest
    (`[ky][kx][oc]`), while the blob's filter is `[oc][ky][kx]` with one input channel per group.
    Reshaping instead of transposing would keep every extent and scramble the weights.

    `(1, kh, kw, oc)` -> `(oc, kh, kw, 1)`，即 blob 的分组卷积读的布局。这是**真转置**而不是 reshape：
    TFLite 的深度卷积滤波器让通道变化最快（`[ky][kx][oc]`），而 blob 的滤波器是 `[oc][ky][kx]`、
    每组一个输入通道。用 reshape 代替转置会保住所有尺寸而把权重打乱。
    """
    import numpy as np

    dims = tensor_shape(model, tensor)
    if len(dims) != 4 or dims[0] != 1:
        raise Unsupported(f"depthwise filter {tensor.name!r} is {dims}; (1, kh, kw, oc) expected")
    kh, kw, oc = int(dims[1]), int(dims[2]), int(dims[3])
    # The re-layout is the same arithmetic on whatever width the file holds: a quantised filter is
    # `int8`, and reading its bytes as `float32` would transpose the wrong number of values.
    # 重排对文件持有的任何宽度都是同一件算术：量化滤波器是 `int8`，把它的字节当 `float32` 读会按错误
    # 的元素个数转置。
    element = "<f4" if kind == "f32" else "i1"
    values = np.frombuffer(payload, dtype=element)
    if values.size != kh * kw * oc:
        raise Unsupported(f"depthwise filter {tensor.name!r} holds {values.size} values, "
                          f"{kh}x{kw}x{oc} expected")
    reordered = np.ascontiguousarray(values.reshape(kh, kw, oc).transpose(2, 0, 1), dtype=element)
    return [oc, kh, kw, 1], reordered.tobytes()


# Operators whose quantised form this importer can write into a v3 blob. It is **not** a claim
# that an executor runs them: the blob side and the executor side are separate steps (gaps G-233),
# and the ledger says which one is missing for each. `SOFTMAX` is here because a real quantised
# model contains it and step 1 is judged on the importer's output, not on execution.
#
# 本导入器能写进 v3 blob 的量化算子。它**不是**"执行器能跑它们"的声称：blob 侧与执行器侧是分开的
# 两步（gaps G-233），台账写明每一格缺的是哪一侧。`SOFTMAX` 在这里是因为真实量化模型含它，而第一步
# 的判据是导入器的产出而不是执行。
# The operators the blob has a quantised form for. `TRANSPOSE_CONV` joined when the operator gained
# an int8 body; the two real unet decoders are int8 throughout, so leaving it out was the only thing
# standing between them and a blob.
#
# blob 里有量化形式的算子。`TRANSPOSE_CONV` 在算子有了 int8 本体之后加入；两个真实 unet 解码器从头到尾
# 都是 int8，所以此前拦住它们的只有这一条。
QUANTISED_OPS = {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "RESHAPE", "SOFTMAX",
                 "TRANSPOSE_CONV",
                 # The nine the detector's own int8 model needs, each one added only after the
                 # library could run it: `add`/`sub` as kernels (G-325/G-327), `concat`/`slice`/
                 # `max_pool2d`/`resize`/`softmax` as composed cells (G-331/G-332/G-336/G-337/
                 # G-338), `pad` as the `copy` composition that now dispatches on the tensor's
                 # dtype, `MUL` through `infr_mul_i8`, and `LOGISTIC` through the int8 activation
                 # bodies. Nothing here is a promise: a name on this list that the readers cannot
                 # run becomes a failing model, and this list exists so the failure happens at
                 # translation time with the operator's name in it.
                 #
                 # 检测器自己的 int8 模型需要的九个，每一个都是库先能跑、才加进来的：
                 # `add`/`sub` 是内核（G-325/G-327），`concat`/`slice`/`max_pool2d`/`resize`/
                 # `softmax` 是 composed 格（G-331/G-332/G-336/G-337/G-338），`pad` 是现在按张量
                 # dtype 分派的 `copy` 组合，`MUL` 走 `infr_mul_i8`，`LOGISTIC` 走 int8 激活体。
                 # 这里没有一个名字是承诺：清单上有、读取器跑不了，会变成一个失败的模型；这份
                 # 清单存在的意义就是让失败发生在翻译期，并且带着算子的名字。
                 "ADD", "SUB", "MUL", "PAD", "PADV2", "SLICE", "CONCATENATION",
                 "MAX_POOL_2D", "RESIZE_NEAREST_NEIGHBOR", "LOGISTIC"}


def _tensor_is_constant(model, tensor):
    """Whether a tensor's bytes live in the model file (i.e. it is a constant, not an activation).

    张量的字节是否住在模型文件里（即常量而不是激活）。"""
    index = tensor.buffer if tensor.buffer is not None else 0
    if not (0 <= index < len(model.buffers)):
        return False
    return model.buffers[index].data is not None


def _type_problems(model, subgraph, op, label, schema, builtin):
    """Why this operator's tensors are outside the vocabulary this importer writes.

    Three rules, each with its own reason: a width a v3 slot cannot state is refused by name; an
    `int32` tensor has to be a constant (a computed int32 activation is a shape/argsort result this
    importer has no node for); and an `int8` tensor is only translated where the blob has a
    quantised form of that operator, because a fp32 node reading int8 bytes would compute
    nonsense.

    三条规则，各有各的理由：v3 槽说不出的宽度按名字拒绝；`int32` 张量必须是常量（算出来的 int32
    激活是形状/argsort 的结果，本导入器没有对应节点）；`int8` 只在 blob 里存在该算子的量化形式时
    才翻译，因为 fp32 节点读 int8 字节只会算出乱码。"""
    problems = []
    for position, slot in enumerate(tuple(op.inputs) + tuple(op.outputs)):
        if slot < 0 or slot >= len(subgraph.tensors):
            continue
        # A `TRANSPOSE_CONV`'s first operand is the **output shape**: an int32 tensor that describes
        # the result rather than feeding the arithmetic. It is dropped during translation, so
        # holding it to the "int32 must be a constant" rule would refuse a model for a tensor that
        # never reaches the blob.
        #
        # `TRANSPOSE_CONV` 的第一个操作数是**输出形状**：一个描述结果、并不参与算术的 int32 张量。
        # 它在翻译时被丢掉，所以拿"int32 必须是常量"去要求它，等于为一个根本进不了 blob 的张量拒掉模型。
        if builtin == "TRANSPOSE_CONV" and position == 0:
            continue
        # NMS is the one operator whose **outputs** are int32 by nature -- they are indices, not a
        # shape or an argsort intermediate -- so its outputs are exempt from the "int32 must be a
        # constant" rule. The rule keeps its reason for every other operator: a computed int32
        # activation elsewhere really is a result this importer has no node for.
        #
        # NMS 是唯一一个**输出**天然是 int32 的算子——它们是下标，不是形状也不是 argsort 的中间结果
        # ——所以它的输出不受"int32 必须是常量"这条规则约束。对其余算子这条规则保留它原本的理由：
        # 别处算出来的 int32 激活确实是本导入器没有对应节点的结果。
        if builtin in ("NON_MAX_SUPPRESSION_V4", "NON_MAX_SUPPRESSION_V5") and \
                position >= len(op.inputs):
            continue
        tensor = subgraph.tensors[slot]
        if tensor.type == schema.TensorType.INT64 and _tensor_is_constant(model, tensor):
            continue
        try:
            kind = tensor_kind(tensor, schema)
        except Unsupported as refusal:
            problems.append((label, str(refusal)))
            continue
        if kind == "i32" and not _tensor_is_constant(model, tensor):
            problems.append((label, f"tensor {tensor_name(tensor, slot)!r} is an int32 "
                                    "activation; only integer constants are translated"))
        elif kind == "i8" and builtin not in QUANTISED_OPS:
            problems.append((label, f"tensor {tensor_name(tensor, slot)!r} is int8 and "
                                    f"{builtin} has no quantised form in this importer"))
    return problems


def _scalar_constant(model, schema, tensor, index, what):
    """One float/int32 scalar from a constant tensor, or a refusal that names it.

    V5 carries its bounds as tensors, and the blob can only carry them as node parameters -- so the
    tensor has to be a **constant**. Reading a runtime tensor's buffer here would return zeros and
    the translated graph would then suppress nothing, which is the kind of wrong answer that looks
    like a working model.

    V5 把边界当张量给，而 blob 只能把它们当节点参数——所以那个张量必须是**常量**。在这里读一个运行期
    张量的缓冲区会读到零,译出来的图于是什么都不抑制，这正是那种"看起来能跑"的错答案。
    """
    import numpy as np

    if tensor is None:
        raise Unsupported(f"op{index}: {what} is absent")
    holder = tensor.buffer if tensor.buffer is not None else 0
    raw = bytes(model.buffers[holder].data)
    if not raw:
        raise Unsupported(f"op{index}: {what} is not a constant; a blob node carries its bounds as "
                          "parameters, and a slot's extent is static")
    if tensor.type == schema.TensorType.FLOAT32:
        return float(np.frombuffer(raw, dtype="<f4")[0])
    return int(np.frombuffer(raw, dtype="<i4")[0])


def operator_codes(model, schema):
    """The builtin name of every entry in the model's opcode table, indexed by `opcodeIndex`.

    A `.tflite` file does **not** spell an operator's code on the node: the node carries an
    `opcodeIndex` into `model.operator_codes`, and that table is where the code lives. Reading
    `op.builtinOperator` works only on models a test built through the object API -- which lets any
    attribute be set -- and that is exactly why this front end looked like it worked while every
    file read from disk raised `AttributeError`. The opcode table is the only spelling a real
    model has.

    `.tflite` 文件并不把算子码写在节点上：节点带的是 `opcodeIndex`，码在 `model.operator_codes`
    表里。读 `op.builtinOperator` 只在测试用对象 API 造出来的模型上成立——那允许任意加属性——
    这正是前端"看起来能跑"、而每个从磁盘读出的文件都抛 `AttributeError` 的原因。真实模型只有
    算子表这一种拼写。
    """
    codes = []
    # `operatorCodes` is the object-API spelling of the flatbuffers field `operator_codes`; a
    # dynamic `opcodes` attribute is what the in-memory fixtures used to set, and it is invisible
    # to a model that came from a file.
    # `operatorCodes` 是 flatbuffers 字段 `operator_codes` 的对象 API 拼写；内存夹具过去设的那个
    # 动态 `opcodes` 属性对来自文件的模型是不存在的。
    for entry in model.operatorCodes:
        # `builtinCode` is the current field; `deprecatedBuiltinCode` is the int8 predecessor. Read
        # the current one first so a model that carries both is not interpreted by the stale field.
        # `builtinCode` 是现行字段，`deprecatedBuiltinCode` 是它的 int8 前身。先读现行的，免得
        # 同时带两者的模型用过期字段解释。
        code = int(getattr(entry, "builtinCode", 0) or 0)
        codes.append(op_name(schema, code))
    return codes


def check(model):
    """Every reason this model cannot be translated, as `(node name, reason)` pairs.

    这份模型翻译不过去的每一条理由，`(节点名, 理由)` 对。"""
    schema = _schema()
    problems = []
    if len(model.subgraphs) != 1:
        problems.append((
            "<model>",
            f"the model has {len(model.subgraphs)} subgraphs; this importer translates one graph "
            "and refuses multi-subgraph models rather than silently dropping the others"))
    for subgraph in model.subgraphs:
        codes = operator_codes(model, schema)
        for index, op in enumerate(subgraph.operators):
            name = f"op{index}"
            builtin = codes[op.opcodeIndex]
            if builtin in BUILTINS or builtin in PASSTHROUGH or builtin in FOLDED or builtin in LOWERED:
                problems.extend(_type_problems(model, subgraph, op, name, schema, builtin))
                continue
            reason = DEFERRED.get(builtin)
            if reason is None:
                problems.append((name, f"op {builtin} is not in the subset and is not deferred"))
            else:
                problems.append((name, f"op {builtin} is deferred: {reason}"))
    return problems


def translate(model):
    """TFLite model -> blob bytes. Raises `Unsupported`, naming the first refusal.

    TFLite 模型 → blob 字节。遇到第一条拒绝就抛 `Unsupported`，并点名。"""
    problems = check(model)
    if problems:
        name, reason = problems[0]
        raise Unsupported(f"{name}: {reason}")

    import blobfmt

    schema = _schema()
    subgraph = model.subgraphs[0]
    codes = operator_codes(model, schema)
    slots = []
    slot_of = {}
    shape_of = {}
    nodes = []

    # `RESHAPE` outputs have no slot of their own: every read below goes through this alias map, so
    # a node that names the reshaped tensor reads the slot that actually holds the bytes.
    #
    # `RESHAPE` 的输出没有自己的槽：下面每一次读取都经过这张别名表，于是点名"reshape 之后那个张量"
    # 的节点读到的是真正持有字节的那个槽。
    def named(slot_index):
        """The tensor name of a slot index, as `str` -- see `tensor_name`."""
        return tensor_name(subgraph.tensors[slot_index], slot_index)

    aliases = {}
    for op in subgraph.operators:
        if codes[op.opcodeIndex] in PASSTHROUGH:
            aliases[named(op.outputs[0])] = named(op.inputs[0])

    def resolved(name):
        seen = set()
        while name in aliases:
            if name in seen:
                raise Unsupported(f"<model>: an alias cycle at {name!r}")
            seen.add(name)
            name = aliases[name]
        return name

    # Slot wire codes are the generated stored codes, never a second hand-written map.
    slot_dtype = {short: blobfmt.BUILTIN_DTYPES[short]["stored_code"] for short in ("f32", "i8", "i32")}

    def declare(name, dims, payload, kind="f32"):
        """One slot. `kind` says the width; f32 keeps the three-tuple spelling so every blob this
        importer wrote before quantisation is byte-identical afterwards, and only a quantised
        graph produces a v3 record.

        一个槽。`kind` 说明宽度；f32 保持三元组写法，于是本导入器在量化之前写下的每个 blob 之后都
        逐字节不变，只有量化图才产出 v3 记录。"""
        if name in slot_of:
            return
        slot_of[name] = len(slots)
        if kind == "f32":
            slots.append((name, list(dims), payload))
        else:
            slots.append((name, list(dims), payload, slot_dtype[kind], quant_record(tensor_of[name], dims)))
        shape_of[name] = list(dims)

    # Depthwise filters are declared in the layout the blob's grouped convolution reads, not in
    # TFLite's (see `depthwise_filter`). Collected first because the slot table is written in one
    # pass and a slot's dims are fixed the moment it is declared.
    #
    # 深度卷积的滤波器按 blob 分组卷积读的布局声明，而不是 TFLite 的（见 `depthwise_filter`）。
    # 先收集是因为槽表一次写成，槽的尺寸在声明那一刻就定死了。
    # `declare` needs the tensor behind a slot to read its quantisation, and not every caller has
    # it at hand; one map keeps a single spelling of "which tensor is this slot".
    # `declare` 需要槽背后的张量来读量化参数，而并非每个调用点手边都有它；一张表让"这个槽对应
    # 哪个张量"只有一种写法。
    tensor_of = {tensor_name(tensor, i): tensor for i, tensor in enumerate(subgraph.tensors)}

    def declare_stage(name, dims, source_tensor):
        """A runtime slot the model does not name, holding `source_tensor`'s bytes.

        Three arms synthesise one: a `SAME` convolution's padding, a multi-axis slice's intermediate,
        and a transpose that needs two steps. Each holds the **source's** bytes unchanged, so the
        slot has to carry the source's dtype and quantisation record -- the first version declared
        them as bare fp32, which put an fp32 buffer in the middle of an int8 graph and made `pad`
        refuse the model for two records that were never the same question.

        模型不点名的运行期槽，装的是 `source_tensor` 的字节。三个分支会造一个：`SAME` 卷积的填充、
        多轴切片的中间量、需要两步的转置。每一个都原封不动地装**源**的字节，所以槽必须带源的 dtype
        与量化记录——第一版把它们声明成裸 fp32，于是在 int8 图中间放了一个 fp32 缓冲，`pad` 于是
        以“两份记录不同”为名拒绝了整个模型，而那从来不是同一个问题。"""
        tensor_of[name] = source_tensor
        declare(name, list(dims), b"",
                tensor_kind(source_tensor, schema) if quantised else "f32")

    depthwise_filters = {op.inputs[1] for op in subgraph.operators
                         if codes[op.opcodeIndex] == "DEPTHWISE_CONV_2D"}

    # The blob version follows the slots: a graph whose widths all fit fp32 keeps the v2 record
    # it always had, and only a quantised graph needs v3.
    # blob 版本跟着槽走：宽度都能用 fp32 表达的图保持它一直有的 v2 记录，只有量化图才需要 v3。
    quantised = any(tensor.type == schema.TensorType.INT8 for tensor in subgraph.tensors)

    # A `TRANSPOSE_CONV`'s first operand is the **output shape**, which is a description of the
    # result rather than data the graph computes with. Declaring it as a slot would leave a runtime
    # slot with no writer, and both executors read such a slot as a **graph input** -- so the blob
    # would ask the caller for a buffer the model never had. The extent it carries is not lost: the
    # output tensor declares the same extent statically, and that is where the geometry comes from.
    #
    # `TRANSPOSE_CONV` 的第一个操作数是**输出形状**，它是对结果的描述而不是图用来计算的数据。把它
    # 声明成槽会留下一个没有写者的运行期槽，而两份执行器都把这种槽读成**图输入**——于是 blob 会向
    # 调用方索要一个模型里根本不存在的缓冲区。它携带的尺寸并没有丢：输出张量静态地声明了同一个尺寸，
    # 几何正是从那里来的。
    shape_operands = {op.inputs[0] for op in subgraph.operators
                      if codes[op.opcodeIndex] == "TRANSPOSE_CONV" and op.inputs[0] >= 0}

    # An NMS node is the one place where the generic "every tensor is an fp32 slot" rule is wrong on
    # both sides: its three bounds are read as **node parameters** (a slot for them would be a
    # constant nothing reads), and its two outputs are **int32** index lists (an fp32 slot would make
    # the reader refuse the graph). Both are left to the arm below, which knows the widths.
    #
    # NMS 节点是"每个张量都是 fp32 槽"这条通用规则在两侧都不成立的唯一一处：它的三个边界被当作
    # **节点参数**读（给它们建槽等于留下没人读的常量），它的两个输出是 **int32** 下标表（fp32 槽
    # 会让读取器拒绝这张图）。两者都留给下面那条分支，它知道宽度。
    nms_bounds = set()
    nms_outputs = set()
    for op in subgraph.operators:
        if codes[op.opcodeIndex] in ("NON_MAX_SUPPRESSION_V4", "NON_MAX_SUPPRESSION_V5"):
            nms_outputs.update(int(t) for t in op.outputs if t >= 0)
            if len(op.inputs) >= 5:
                nms_bounds.update(int(t) for t in op.inputs[2:5] if t >= 0)

    for index, tensor in enumerate(subgraph.tensors):
        name = tensor_name(tensor, index)
        if index in shape_operands or index in nms_outputs or index in nms_bounds:
            continue
        if name in aliases:
            # The alias target is declared where it is produced. Declaring the reshape's own name
            # too would leave a runtime slot with no writer, and both executors report such a slot
            # as a **graph input** -- so the blob would ask the caller for a buffer the model never
            # had.
            #
            # 别名目标在它被产出的地方声明。把 reshape 自己的名字也声明成槽，会留下一个没有写者的
            # 运行期槽，而两份执行器都把它当作**图输入**——于是 blob 会向调用方索要一个模型里根本
            # 不存在的缓冲区。
            continue
        dims = tensor_shape(model, tensor)
        # `tensor.buffer` is an **index** into `model.buffers`, not a Buffer -- the field is named
        # like a reference and holds a number, which is the one trap in this schema.
        # `tensor.buffer` 是 `model.buffers` 的**下标**而不是 Buffer 对象——字段名像引用、内容却是
        # 数字，这是这套 schema 里唯一的坑。
        index_buffer = tensor.buffer if tensor.buffer is not None else 0
        holder = model.buffers[index_buffer] if 0 <= index_buffer < len(model.buffers) else None
        payload = bytes(holder.data) if holder is not None and holder.data is not None else b""
        # In a graph with no int8 tensor every non-f32 tensor is an integer constant no node
        # reads (a `RESHAPE` target, a `PAD` amounts array). Those keep the fp32 spelling they
        # always had, so an unquantised graph still produces a v2 blob byte for byte.
        # 在没有 int8 张量的图里，每个非 f32 张量都是没有节点去读的整数常量（`RESHAPE` 的目标、
        # `PAD` 的填充量）。它们保持一直以来的 fp32 拼写，于是未量化的图仍逐字节产出 v2 blob。
        kind = tensor_kind(tensor, schema) if quantised else "f32"
        if index in depthwise_filters:
            dims, payload = depthwise_filter(model, tensor, payload, kind)
        declare(name, dims, payload, kind)

    op_input = schema.BuiltinOperator
    for index, op in enumerate(subgraph.operators):
        builtin = codes[op.opcodeIndex]
        if builtin in PASSTHROUGH:
            # Only the element count is checked, exactly like the ONNX front end: a reshape that
            # keeps it is a statement about spelling, and the blob's slot already carries the
            # extents its producer wrote. One that changes it would reinterpret memory, so it is
            # refused by name instead of being dropped.
            #
            # 只查元素个数，与 ONNX 前端完全一致：保持个数的 reshape 是关于拼写的声明，而 blob 的槽
            # 已经带着产出者写下的尺寸；改变个数的那个会重新解释内存，所以按名字拒绝而不是丢掉。
            source = tensor_shape(model, subgraph.tensors[op.inputs[0]])
            target = tensor_shape(model, subgraph.tensors[op.outputs[0]])
            if any(extent <= 0 for extent in target) or math.prod(target) != math.prod(source):
                raise Unsupported(f"op{index}: RESHAPE changes the element count "
                                  f"({math.prod(source)} -> {math.prod(target)}); only an "
                                  "element-preserving reshape is dropped")
            continue
        out_name = named(op.outputs[0])
        out_dims = tensor_shape(model, subgraph.tensors[op.outputs[0]])
        if builtin in ("PAD", "PADV2"):
            # `paddings` arrives as a constant int32 tensor of `2 * rank` values, and the record
            # wants `p[a] = before << 16 | after` -- the same packing the ONNX path uses, which is
            # the concrete meaning of "both front ends land in one format".
            # `paddings` 是 `2 * rank` 个 int32 值的常量张量，而记录要 `p[a] = before << 16 | after`
            # ——与 ONNX 路径同一个打包，这就是"两个前端落在同一种格式"的具体含义。
            import numpy as np

            if builtin == "PADV2" and op.builtinOptions is not None \
                    and not math.isclose(float(op.builtinOptions.value), 0.0, rel_tol=0.0, abs_tol=1e-6):
                raise Unsupported(f"op{index}: PADV2 fills {op.builtinOptions.value}; the blob's "
                                  "pad node has no value field, and folding the fill into the pad "
                                  "would change which side owns it")
            src = resolved(named(op.inputs[0]))
            holder = subgraph.tensors[op.inputs[1]]
            index_buffer = holder.buffer if holder.buffer is not None else 0
            table = np.frombuffer(bytes(model.buffers[index_buffer].data), dtype="<i4")
            rank = len(out_dims)
            if table.size != 2 * rank:
                raise Unsupported(f"op{index}: {table.size} pad amounts for rank {rank}")
            amounts = [int(v) for v in table]
            # TFLite's `paddings` is `[rank, 2]` -- row `a` is `(before_a, after_a)` -- while
            # ONNX's is `[2, rank]`, begins then ends. Reading this one with the ONNX stride pairs
            # axis 0's before with axis 2's before, and the first detector padding then asks for a
            # `(2, 33, 33, 4)` output where the model declares `(1, 34, 34, 3)`. The operator
            # refused it (`INFR_ERR_INVALID_ARGUMENT`) instead of writing a differently shaped
            # tensor, which is how this was found.
            #
            # TFLite 的 `paddings` 是 `[rank, 2]`——第 `a` 行是 `(before_a, after_a)`——而 ONNX 的是
            # `[2, rank]`、先是 begins 后是 ends。按 ONNX 的步长读这一份，会把轴 0 的 before 与轴 2 的
            # before 配成一对，于是检测器的第一个填充要求的输出是 `(2, 33, 33, 4)`、而模型声明的是
            # `(1, 34, 34, 3)`。算子拒绝了它（`INFR_ERR_INVALID_ARGUMENT`）而不是写出一个形状不同的
            # 张量——这个缺陷就是这么被找到的。
            packed = tuple(((amounts[2 * a] & 0xFFFF) << 16) | (amounts[2 * a + 1] & 0xFFFF)
                           for a in range(min(rank, 4)))
            nodes.append({"op": BUILTINS[builtin], "in": src, "out": out_name,
                          "p": packed + (0,) * (4 - len(packed))})
            continue
        if builtin == "SVDF":
            # `inputs = [input, weights_feature, weights_time, bias, state]`; the state is written by
            # the operator, so it must not be a constant. Keeping it as a slot with no writer is
            # what makes it a graph input, and the extent it carries is the memory the layer keeps.
            #
            # `inputs = [输入, 特征权重, 时间权重, 偏置, 状态]`；状态由算子写入，所以不能是常量。把它保留
            # 成没有写者的槽，就让它成为图输入，而它携带的尺寸就是这一层保留的记忆。
            src = resolved(named(op.inputs[0]))
            feature_name = resolved(named(op.inputs[1]))
            time_name = resolved(named(op.inputs[2]))
            state_name = resolved(named(op.inputs[4]))
            feature_dims = shape_of[feature_name]
            time_dims = shape_of[time_name]
            state_dims = shape_of[state_name]
            if len(feature_dims) != 2 or len(time_dims) != 2 or len(state_dims) != 3:
                raise Unsupported(f"op{index}: SVDF with weights_feature {feature_dims}, weights_time "
                                  f"{time_dims} and state {state_dims}; expected rank 2, 2 and 3")
            options = op.builtinOptions
            if int(getattr(options, "rank", 1) or 1) != 1:
                raise Unsupported(f"op{index}: SVDF rank {options.rank}; the operator here is the "
                                  "rank-one case")
            if int(getattr(options, "fusedActivationFunction", 0) or 0) != 0:
                raise Unsupported(f"op{index}: SVDF fuses activation {options.fusedActivationFunction}")
            # Five operands do not fit the `in/w/b` spelling, so this node uses the variadic one:
            # `[input, weights_feature, weights_time, bias?, state]`, in that order, because the
            # operator reads them positionally and a permutation would run happily.
            #
            # 五个操作数装不进 `in/w/b` 写法，所以这个节点用变长那种：按顺序
            # `[输入, 特征权重, 时间权重, 偏置?, 状态]`——算子按位置读它们，而顺序错位照样能跑。
            operands = [src, feature_name, time_name]
            if len(op.inputs) > 3 and op.inputs[3] >= 0:
                operands.append(resolved(named(op.inputs[3])))
            operands.append(state_name)
            nodes.append({"op": BUILTINS[builtin], "inputs": operands, "outputs": [out_name],
                          "p": (int(feature_dims[0]), int(time_dims[1]), int(state_dims[1]), 0)})
            continue
        if builtin == "TRANSPOSE_CONV":
            # `inputs = [output_shape, filter, input, bias?]`; the first one is a description, not
            # data, and is dropped. The geometry comes from the output tensor's own extents, which
            # are static in every model that can become a blob -- a slot needs a fixed extent, so a
            # model whose output is shaped at run time cannot be one anyway.
            #
            # `inputs = [输出形状, 滤波器, 输入, 偏置?]`；第一个是描述而不是数据，丢掉。几何来自输出
            # 张量自己的尺寸，而在每个能变成 blob 的模型里它都是静态的——槽本来就需要固定尺寸，所以
            # 输出尺寸在运行期才定的模型根本成不了 blob。
            if any(extent <= 0 for extent in out_dims):
                raise Unsupported(f"op{index}: TRANSPOSE_CONV produces {out_dims}; a slot needs a "
                                  "fixed extent, and this model's output is shaped at run time")
            src = resolved(named(op.inputs[2]))
            filter_name = resolved(named(op.inputs[1]))
            filter_dims = shape_of[filter_name]
            if len(filter_dims) != 4 or len(out_dims) != 4:
                raise Unsupported(f"op{index}: TRANSPOSE_CONV with rank {len(filter_dims)} filter and "
                                  f"rank {len(out_dims)} output; both are rank four")
            out_c, kernel_h, kernel_w, in_c = (int(v) for v in filter_dims)
            input_dims = shape_of[src]
            if len(input_dims) != 4 or int(input_dims[3]) != in_c or int(out_dims[3]) != out_c:
                raise Unsupported(f"op{index}: TRANSPOSE_CONV channel counts disagree: input "
                                  f"{input_dims}, filter {filter_dims}, output {out_dims}")
            options = op.builtinOptions
            stride_h = int(getattr(options, "strideH", 1) or 1)
            stride_w = int(getattr(options, "strideW", 1) or 1)
            activation = int(getattr(options, "fusedActivationFunction", 0) or 0)
            if activation != 0:
                raise Unsupported(f"op{index}: TRANSPOSE_CONV fuses activation {activation}; the "
                                  "blob's node carries one activation byte and the fused set is "
                                  "smaller than TFLite's")
            # TFLite states SAME or VALID and then hands the wanted extent; the padding is what is
            # left over, and it is derived here rather than approximated with a half-kernel rule --
            # an odd total does not split evenly, and guessing shifts the whole map.
            #
            # TFLite 说 SAME 或 VALID，然后给出想要的尺寸；填充是**剩下的那部分**，在这里推出来而不是
            # 用"半个核"的规则去近似——总数为奇数时并不平分，猜错就把整张图平移。
            span_h = (int(input_dims[1]) - 1) * stride_h + kernel_h
            span_w = (int(input_dims[2]) - 1) * stride_w + kernel_w
            pad_total_h = span_h - int(out_dims[1])
            pad_total_w = span_w - int(out_dims[2])
            padding = int(getattr(options, "padding", 0) or 0)
            if pad_total_h < 0 or pad_total_w < 0:
                raise Unsupported(f"op{index}: TRANSPOSE_CONV asks for {out_dims}, which is larger "
                                  f"than {(span_h, span_w)} that its input and filter can produce")
            if padding == 1 and (pad_total_h != 0 or pad_total_w != 0):
                raise Unsupported(f"op{index}: TRANSPOSE_CONV is VALID but {out_dims} implies "
                                  f"{(pad_total_h, pad_total_w)} of padding")
            pad_top = pad_total_h // 2
            pad_left = pad_total_w // 2
            node = {"op": BUILTINS[builtin], "in": src, "w": filter_name, "out": out_name,
                    "p": ((kernel_h << 16) | kernel_w, (stride_h << 16) | stride_w,
                          (pad_top << 16) | (pad_total_h - pad_top),
                          (pad_left << 16) | (pad_total_w - pad_left))}
            if len(op.inputs) > 3 and op.inputs[3] >= 0:
                node["b"] = resolved(named(op.inputs[3]))
            nodes.append(node)
            continue
        if builtin == "LEAKY_RELU":
            # `leaky_relu(x) = maximum(x, alpha * x)`, the same two nodes `onnx_subset` emits and
            # for the same reason: `alpha` is a parameter, and a kernel signature carries a pointer,
            # a length and the quantisation -- no room for a scalar. The per-channel `mul` form
            # (`p[0] == 1`) carries alpha as one element per channel, which is a shape a rank-four
            # map already has, so the blob format needs nothing new for this.
            #
            # Unquantised only, and said so by name: the per-channel form above is the fp32 one.
            # An int8 `leaky_relu` is a *requantising* two-input multiply, and lowering it with this
            # form would produce a graph that runs and computes something else.
            #
            # `leaky_relu(x) = maximum(x, alpha * x)`，与 `onnx_subset` 发出的同两个节点、同一理由：
            # `alpha` 是参数，而内核签名里只有指针、长度与量化参数——放不下一个标量。每通道 `mul`
            # 形式（`p[0] == 1`）用\"每通道一个元素\"承载 alpha，正是 4 维特征图本来就有的形状，所以
            # blob 格式不需要为此新增任何东西。
            #
            # 只支持未量化，而且按名字说出来：上面那个每通道形式是 fp32 的那一种。int8 的
            # `leaky_relu` 是一次**需要再量化**的两输入乘法，用这个形式降级会得到一个跑得通、算的是
            # 别的东西的图。
            if quantised:
                raise Unsupported(f"op{index}: LEAKY_RELU on a quantised tensor; the per-channel "
                                  "multiply this lowering uses is the fp32 form")
            src = resolved(named(op.inputs[0]))
            in_dims = shape_of[src]
            if len(in_dims) != 4 or len(out_dims) != 4:
                raise Unsupported(f"op{index}: LEAKY_RELU with rank {len(in_dims)} input and rank "
                                  f"{len(out_dims)} output; the per-channel form is rank four")
            channels = int(in_dims[3])
            if channels <= 0 or int(out_dims[3]) != channels:
                raise Unsupported(f"op{index}: LEAKY_RELU changes the channel count "
                                  f"({in_dims} against {out_dims})")
            options = op.builtinOptions
            alpha = float(getattr(options, "alpha", 0.0) or 0.0)
            # Slots are declared **produced before named**, the rule this file's other branches and
            # the ONNX side both follow: two blobs that mean the same thing must not differ in their
            # bytes because one branch wrote its constants first.
            #
            # 槽按**先产出、后点名**声明，这与本文件其它分支和 ONNX 侧都遵守的规则一致：两个意思相同
            # 的 blob 不能因为某个分支先写了常量而在字节上不同。
            scaled = f"{out_name}~scaled"
            alpha_name = f"{out_name}~alpha"
            declare(scaled, list(out_dims), b"")
            declare(out_name, list(out_dims), b"")
            declare(alpha_name, [1, 1, 1, channels], struct.pack(f"<{channels}f", *([alpha] * channels)))
            nodes.append({"op": BUILTINS["MUL"], "in": src, "w": alpha_name, "out": scaled,
                          "p": (1, 0, 0, 0)})
            nodes.append({"op": BUILTINS["MAXIMUM"], "in": src, "w": scaled, "out": out_name,
                          "p": (0, 0, 0, 0)})
            continue
        if builtin == "SOFTMAX":
            src = resolved(named(op.inputs[0]))
            options = op.builtinOptions
            if options is not None and abs(getattr(options, "beta", 0.0) - 1.0) > 1e-6:
                raise Unsupported(f"op{index}: SoftmaxOptions.beta={options.beta}; the blob's "
                                  "softmax node has no field for it and this library implements "
                                  "beta=1")
            axis = len(out_dims) - 1
            nodes.append({"op": BUILTINS[builtin], "in": src, "out": out_name,
                          "p": (axis, 0, 0, 0)})
            continue
        if builtin == "STRIDED_SLICE":
            # TFLite's multi-axis slice. The blob's node is single-axis, so this **decomposes**
            # exactly like the ONNX `Slice` branch does: one node per axis whose bounds actually
            # cut something. An axis that selects everything emits nothing, which is why the list
            # is built first and the last entry gets the graph output's name.
            #
            # The masks are what make the operands mean something else: `newAxisMask` inserts an
            # axis, `shrinkAxisMask` removes one, and `ellipsisMask` changes which axes `begin`
            # and `end` name at all. None of those is a slice, so any non-zero mask is refused by
            # name instead of being translated into a chain that quietly produces another shape.
            #
            # TFLite 的多轴切片。blob 的节点是单轴的，所以这里与 ONNX `Slice` 分支一样**分解**：
            # 每条真正切掉东西的轴一个节点。整轴全选的轴不产出节点，这也是先收集列表、再让最后一
            # 项拿到图输出名的原因。
            #
            # 掩码才是让操作数换含义的东西：`newAxisMask` 插一条轴、`shrinkAxisMask` 去掉一条、
            # `ellipsisMask` 改的是 `begin`/`end` 到底点哪几条轴。它们都不是切片，所以任何非零
            # 掩码都按名字拒绝，而不是翻译成一串悄悄产出另一种形状的链。
            options = op.builtinOptions
            masks = {} if options is None else {
                name: int(getattr(options, name, 0) or 0)
                for name in ("beginMask", "endMask", "ellipsisMask", "newAxisMask",
                             "shrinkAxisMask")}
            if any(masks.values()):
                raise Unsupported(f"op{index}: STRIDED_SLICE masks {masks}; only an all-zero mask "
                                  "is translated, because an inserted, removed or ellipsis axis "
                                  "changes the shape differently than a slice does")
            src = resolved(named(op.inputs[0]))
            src_dims = shape_of[src]
            rank = len(src_dims)
            bounds = [constant_ints(model, schema, subgraph.tensors[op.inputs[slot]])
                      for slot in (1, 2, 3)]
            if any(values is None for values in bounds):
                raise Unsupported(f"op{index}: begin/end/strides must be static integer tensors")
            begin, end, strides = bounds
            if not len(begin) == len(end) == len(strides):
                raise Unsupported(f"op{index}: begin/end/strides lengths disagree "
                                  f"({len(begin)}/{len(end)}/{len(strides)})")
            if len(begin) > rank:
                raise Unsupported(f"op{index}: {len(begin)} bounds for a rank-{rank} tensor")
            cuts = []
            for axis in range(len(begin)):
                step = int(strides[axis])
                if step < 1:
                    raise Unsupported(f"op{index}: stride {step} on axis {axis}; a reversal is a "
                                      "different index mapping and the record carries a "
                                      "non-negative step")
                dim = int(src_dims[axis])
                start = int(begin[axis])
                stop = int(end[axis])
                if start < 0:
                    start += dim
                if stop < 0:
                    stop += dim
                start = max(0, min(start, dim))
                stop = max(0, min(stop, dim))
                length = 0 if stop <= start else (stop - start + step - 1) // step
                if length == 0:
                    raise Unsupported(f"op{index}: axis {axis} slices to nothing")
                if start == 0 and length == dim and step == 1:
                    continue
                cuts.append((axis, start, stop, step, length))
            if not cuts:
                # A slice that selects everything is an alias, not a node.
                # 什么都没切掉的切片是别名，不是节点。
                alias_of[out_name] = src
                shape_of[out_name] = list(src_dims)
                continue
            current = src
            current_dims = list(src_dims)
            for position, (axis, start, stop, step, length) in enumerate(cuts):
                last = position == len(cuts) - 1
                stage_name = out_name if last else f"{out_name}~a{axis}"
                current_dims[axis] = length
                if not last:
                    declare_stage(stage_name, current_dims, subgraph.tensors[op.inputs[0]])
                nodes.append({"op": "slice", "in": current, "out": stage_name,
                              "p": (axis, start, stop, 0 if step == 1 else step)})
                shape_of[stage_name] = list(current_dims)
                current = stage_name
            continue
        if builtin == "TRANSPOSE":
            # The blob's transpose record is `p = (rank, permutation packed three bits per axis)`.
            # TFLite ships the permutation as a constant tensor; the packing is the same one the
            # ONNX arm uses, which is the concrete meaning of "both front ends land in one format".
            #
            # blob 的转置记录是 `p = (rank, 每轴 3 位的置换打包)`。TFLite 把置换作为常量张量给出；打包
            # 与 ONNX 那条支一样，这就是"两个前端落在同一种格式"的具体含义。
            perm = constant_ints(model, schema, subgraph.tensors[op.inputs[1]])
            if perm is None:
                raise Unsupported(f"op{index}: the permutation must be a static integer tensor")
            rank = len(out_dims)
            if sorted(perm) != list(range(rank)) or rank > 4:
                raise Unsupported(f"op{index}: permutation {list(perm)} is not a rank-{rank} "
                                  "permutation, or the rank exceeds the four the record packs")
            packed = sum((int(axis) & 0x7) << (3 * position) for position, axis in enumerate(perm))
            nodes.append({"op": "transpose", "in": resolved(named(op.inputs[0])), "out": out_name,
                          "p": (rank, packed, 0, 0)})
            continue
        if builtin in ("NON_MAX_SUPPRESSION_V4", "NON_MAX_SUPPRESSION_V5"):
            # `inputs = [boxes, scores]` and `outputs = [selected, count]`, whatever the opcode says.
            #
            # **Which side the bounds arrive on is not decided by the opcode** (G-299). The schema
            # says V4 carries them in `options` and V5 as three extra tensors, but TFLite's own
            # converter today emits `NON_MAX_SUPPRESSION_V4` with **five inputs** and
            # `builtinOptionsType: 0` -- measured on the model in `test_package/resources/kat/nms_kat/`,
            # which this repository generated and then imported. So the arm reads the operand list
            # rather than the name: five inputs means tensors, two means options, and anything else
            # is refused. A translation that trusted the opcode would have refused the only real
            # model this project has.
            #
            # `inputs = [框, 分数]`、`outputs = [选中下标, 计数]`，不论 opcode 说的是什么。
            #
            # **边界从哪一侧进来不是 opcode 决定的**（G-299）。schema 说 V4 放在 `options`、V5 放三个
            # 额外张量，但 TFLite 自己的转换器今天发出的是**五个输入**、`builtinOptionsType: 0` 的
            # `NON_MAX_SUPPRESSION_V4`——这是在 `test_package/resources/kat/nms_kat/` 里那个本仓生成
            # 再导入的模型上量出来的。所以这条分支读的是操作数表而不是名字：五个输入就是张量、两个
            # 就是 options，其它一律拒绝。相信 opcode 的翻译会拒掉本项目唯一一份真实模型。
            if len(op.outputs) != 2:
                raise Unsupported(f"op{index}: {builtin} with {len(op.outputs)} outputs; the blob's "
                                  "node writes [selected, count] and nothing else")
            selected_name = named(op.outputs[0])
            count_name = named(op.outputs[1])
            if len(op.inputs) >= 5:
                # `[boxes, scores, max_output_size, iou_threshold, score_threshold]`, and all three
                # bounds must be **constants**: a blob slot has a fixed extent, so a bound that
                # arrives at run time cannot be a node parameter. Refused by name rather than by
                # reading a buffer that is still empty.
                #
                # `[框, 分数, 最大输出数, iou 阈值, 分数阈值]`，三个边界都必须是**常量**：blob 槽尺寸
                # 固定，于是运行期才到的上界不能是节点参数。按名拒绝，而不是去读一块还空着的缓冲区。
                bound = _scalar_constant(model, schema, subgraph.tensors[op.inputs[2]], index,
                                         "max_output_size")
                iou = _scalar_constant(model, schema, subgraph.tensors[op.inputs[3]], index,
                                       "iou_threshold")
                score = _scalar_constant(model, schema, subgraph.tensors[op.inputs[4]], index,
                                         "score_threshold")
            elif len(op.inputs) == 2 and op.builtinOptions is not None:
                options = op.builtinOptions
                bound = int(getattr(options, "maxOutputSize", 0) or 0)
                iou = float(getattr(options, "iouThreshold", 0.0) or 0.0)
                score = float(getattr(options, "scoreThreshold", 0.0) or 0.0)
            else:
                raise Unsupported(f"op{index}: {builtin} with {len(op.inputs)} inputs and "
                                  f"builtinOptionsType {op.builtinOptionsType}; expected either five "
                                  "inputs (bounds as tensors) or two inputs plus options")
            if bound <= 0:
                raise Unsupported(f"op{index}: {builtin} with max_output_size {bound}; a blob's "
                                  "index slot needs a positive bound to have a width")
            # Both outputs are int32 runtime slots. `declare` with an empty payload is what makes
            # them runtime rather than constant, and int32 is the width the format gained for
            # embedding's indices -- this is the first producer on that channel.
            #
            # 两个输出都是 int32 运行期槽。空载荷的 `declare` 才是把它们做成运行期而不是常量的那一
            # 步，而 int32 正是格式为嵌入下标放宽的那条通道——这里是它上面的第一个产出者。
            declare(selected_name, [bound], b"", "i32")
            declare(count_name, [1], b"", "i32")
            nodes.append({"op": BUILTINS[builtin],
                          "inputs": [resolved(named(op.inputs[0])), resolved(named(op.inputs[1]))],
                          "outputs": [selected_name, count_name],
                          "p": (bound,
                                struct.unpack("<I", struct.pack("<f", iou))[0],
                                struct.unpack("<I", struct.pack("<f", score))[0],
                                0)})
            continue
        if builtin == "CONCATENATION":
            # The blob's node reads `in` and `w` -- two operands -- so an N-way concatenation is
            # N-1 nodes and N-2 runtime slots. The slots are declared here, with the **output**
            # tensor's dtype and record behind them: a concatenation moves bytes and never
            # converts, so every intermediate speaks the output's language by construction (and
            # the runtime refuses the graph if a model ever says otherwise, G-339).
            #
            # blob 的节点读 `in` 与 `w`——两个操作数——所以 N 路拼接是 N-1 个节点、N-2 个运行期
            # 槽。槽在这里声明，背后的 dtype 与记录取自**输出**张量：拼接搬字节、从不转换，所以每个
            # 中间量按构造就说输出的语言（模型若说了别的，运行期会拒绝，G-339）。
            options = op.builtinOptions
            rank = len(out_dims)
            axis = int(getattr(options, "axis", 0) or 0) if options is not None else 0
            axis = axis + rank if axis < 0 else axis
            if axis < 0 or axis >= rank:
                raise Unsupported(f"op{index}: axis {axis} is outside rank {rank}")
            if len(op.inputs) < 2:
                raise Unsupported(f"op{index}: CONCATENATION of {len(op.inputs)} tensor(s); a "
                                  "concatenation needs at least two")
            running = resolved(named(op.inputs[0]))
            running_dims = list(shape_of[running])
            if len(running_dims) != rank:
                raise Unsupported(f"op{index}: CONCATENATION with rank {len(running_dims)} first "
                                  f"operand and rank {rank} output")
            for position in range(1, len(op.inputs)):
                part = resolved(named(op.inputs[position]))
                part_dims = shape_of[part]
                if len(part_dims) != rank:
                    raise Unsupported(f"op{index}: CONCATENATION with rank {len(part_dims)} "
                                      f"operand {position} and rank {rank} output")
                for a in range(rank):
                    if a != axis and part_dims[a] != running_dims[a]:
                        raise Unsupported(f"op{index}: CONCATENATION operands disagree on axis "
                                          f"{a}: {part_dims} against {running_dims}")
                running_dims[axis] += int(part_dims[axis])
                if position == len(op.inputs) - 1:
                    target = out_name
                else:
                    target = f"{out_name}__concat{position}"
                    # The intermediate shares the output's tensor identity for its quantisation
                    # only; it carries no payload, so nothing reads bytes the model does not have.
                    # 中间量只在量化上与输出张量同身份；它没有载荷，所以不会读到模型里没有的字节。
                    tensor_of[target] = subgraph.tensors[op.outputs[0]]
                    declare(target, running_dims, b"",
                            tensor_kind(subgraph.tensors[op.outputs[0]], schema) if quantised
                            else "f32")
                nodes.append({"op": "concat", "in": running, "w": part, "out": target,
                              "p": (axis, 0, 0, 0)})
                running = target
            if running_dims != list(out_dims):
                raise Unsupported(f"op{index}: CONCATENATION chain reaches {running_dims}, the "
                                  f"model declares {list(out_dims)}")
            continue
        if builtin == "SLICE":
            # `begin` + `size` rather than `begin` + `end`, and `size = -1` means "to the end".
            # Once the end is computed this is the same per-axis decomposition STRIDED_SLICE uses,
            # so it calls the same builder instead of growing a second one.
            #
            # 这里是 `begin` + `size` 而不是 `begin` + `end`，且 `size = -1` 表示"到轴末"。算出终点之后
            # 就与 STRIDED_SLICE 的逐轴分解完全一样，所以调用同一个构造器，而不是长出第二份。
            src = resolved(named(op.inputs[0]))
            src_dims = shape_of[src]
            rank = len(src_dims)
            begin = constant_ints(model, schema, subgraph.tensors[op.inputs[1]])
            sizes = constant_ints(model, schema, subgraph.tensors[op.inputs[2]])
            if begin is None or sizes is None:
                raise Unsupported(f"op{index}: SLICE needs static begin and size tensors")
            if not len(begin) == len(sizes) or len(begin) > rank:
                raise Unsupported(f"op{index}: {len(begin)} begin value(s) and {len(sizes)} size(s) "
                                  f"for a rank-{rank} tensor")
            cuts = []
            for axis in range(len(begin)):
                dim = int(src_dims[axis])
                start = int(begin[axis])
                if start < 0:
                    start += dim
                start = max(0, min(start, dim))
                size = int(sizes[axis])
                stop = dim if size == -1 else min(dim, start + size)
                if stop <= start:
                    raise Unsupported(f"op{index}: axis {axis} slices to nothing")
                if start == 0 and stop == dim:
                    continue
                cuts.append((axis, start, stop))
            if not cuts:
                alias_of[out_name] = src
                shape_of[out_name] = list(src_dims)
                continue
            current = src
            current_dims = list(src_dims)
            for position, (axis, start, stop) in enumerate(cuts):
                stage_name = out_name if position == len(cuts) - 1 else f"{out_name}~a{axis}"
                current_dims[axis] = stop - start
                if position != len(cuts) - 1:
                    declare_stage(stage_name, current_dims, subgraph.tensors[op.inputs[0]])
                nodes.append({"op": "slice", "in": current, "out": stage_name,
                              "p": (axis, start, stop, 0)})
                shape_of[stage_name] = list(current_dims)
                current = stage_name
            continue
        if builtin == "MAX_POOL_2D":
            # One pad value per axis in the record, while TFLite's SAME can be asymmetric: the pad
            # total is computed here and an odd total is refused by name, because rounding it
            # would move the window by a pixel and still produce the declared extent.
            #
            # 记录每条轴只有一个填充值，而 TFLite 的 SAME 可以不对称：这里算出填充总量，奇数总量按名
            # 拒绝——把它取整会让窗口挪一个像素、却仍产出声明的尺寸。
            options = op.builtinOptions
            if options is None:
                raise Unsupported(f"op{index}: MAX_POOL_2D without options")
            src = resolved(named(op.inputs[0]))
            src_dims = shape_of[src]
            if len(src_dims) != 4:
                raise Unsupported(f"op{index}: input rank {len(src_dims)}; the blob's pool reads "
                                  "an NHWC tensor")
            kernel_h, kernel_w = int(options.filterHeight), int(options.filterWidth)
            stride_h, stride_w = int(options.strideH), int(options.strideW)
            if kernel_h != kernel_w or stride_h != stride_w:
                raise Unsupported(f"op{index}: pool {kernel_h}x{kernel_w} stride {stride_h}x"
                                  f"{stride_w}; the blob's pool record carries one of each")
            same = enum_name(schema.Padding, int(options.padding)) == "SAME"
            pad = 0
            if same:
                total_h = max((int(src_dims[1]) - 1) // stride_h * stride_h + kernel_h - int(src_dims[1]), 0)
                total_w = max((int(src_dims[2]) - 1) // stride_w * stride_w + kernel_w - int(src_dims[2]), 0)
                if total_h % 2 != 0 or total_w % 2 != 0:
                    raise Unsupported(f"op{index}: SAME needs an uneven pad ({total_h}, {total_w}) "
                                      "and the record carries one symmetric value per axis")
                pad = total_h // 2
            fused = int(getattr(options, "fusedActivationFunction", 0) or 0)
            activation = FUSED_ACTIVATIONS.get(enum_name(schema.ActivationFunctionType, fused))
            if activation is None:
                raise Unsupported(f"op{index}: fused activation "
                                  f"{enum_name(schema.ActivationFunctionType, fused)} has no code")
            nodes.append({"op": "max_pool2d", "in": src, "out": out_name,
                          "p": (kernel_h, stride_h, pad, 0), "act": activation})
            continue
        if builtin == "MEAN":
            # `mean_hw` reduces H and W and nothing else, so only `axes == [1, 2]` on an NHWC
            # tensor is translated. Any other axes list is a different reduction and is refused by
            # name; `keep_dims` must stay on, because the record has no field for dropping them.
            #
            # `mean_hw` 只归约 H 与 W，所以只翻译 NHWC 张量上 `axes == [1, 2]`。别的轴列表是另一种
            # 归约，按名拒绝；`keep_dims` 必须保留，因为记录里没有丢掉维度的字段。
            options = op.builtinOptions
            axes = constant_ints(model, schema, subgraph.tensors[op.inputs[1]])
            if axes is None:
                raise Unsupported(f"op{index}: MEAN needs a static axes tensor")
            if [int(axis) for axis in axes] != [1, 2]:
                raise Unsupported(f"op{index}: MEAN over axes {[int(a) for a in axes]}; the "
                                  "blob's `mean_hw` reduces 1 and 2 (NHWC) and nothing else")
            if options is not None and not bool(getattr(options, "keepDims", True)):
                raise Unsupported(f"op{index}: MEAN with keep_dims=false; the record keeps them")
            nodes.append({"op": "mean_hw", "in": resolved(named(op.inputs[0])), "out": out_name,
                          "p": (0, 0, 0, 0)})
            continue
        if builtin == "RESIZE_NEAREST_NEIGHBOR":
            # The runtime's index rule is `src = (dst * in) / out`, which is what TFLite computes
            # with `half_pixel_centers = false` -- the same rule the ONNX arm accepts as
            # `coordinate_transformation_mode = asymmetric`. The other two settings pick different
            # source pixels, so they are refused rather than translated into other numbers.
            #
            # 运行期的索引规则是 `src = (dst * in) / out`，也就是 TFLite 在 `half_pixel_centers =
            # false` 时算的东西——与 ONNX 那条支接受的 `asymmetric` 是同一条规则。另外两种设置取
            # 不同的源像素，所以按名拒绝，而不是翻译成另一组数。
            options = op.builtinOptions
            if options is not None:
                if bool(getattr(options, "alignCorners", False)):
                    raise Unsupported(f"op{index}: RESIZE_NEAREST_NEIGHBOR with align_corners")
                if bool(getattr(options, "halfPixelCenters", False)):
                    raise Unsupported(f"op{index}: RESIZE_NEAREST_NEIGHBOR with half_pixel_centers")
            if len(out_dims) != 4:
                raise Unsupported(f"op{index}: resize to rank {len(out_dims)}; only NHWC")
            if any(int(extent) < 1 or int(extent) > 255 for extent in out_dims):
                raise Unsupported(f"op{index}: target {list(out_dims)} is outside 1..255, the "
                                  "eight bits per axis the record carries")
            packed = sum((int(out_dims[axis]) & 0xFF) << (8 * axis) for axis in range(4))
            nodes.append({"op": "resize", "in": resolved(named(op.inputs[0])), "out": out_name,
                          "p": (0, packed, 0, 0)})
            continue
        if builtin == "LOGISTIC":
            # The logistic as its own node: `in` is the pre-curve slot, `out` the post-curve one,
            # and the two carry **different** quantisation records (the model's own -- this
            # operator is where the step changes from the producer's to the curve's). The blob
            # has carried this op since G-366 precisely so a graph like this one has somewhere to
            # put a sigmoid whose output is *read* rather than fused away.
            #
            # logistic 自带节点：`in` 是曲线前的槽、`out` 是曲线后的槽，两者带**不同**的量化记录
            # （模型自己的——这个算子正是步长从生产者的换成曲线的地方）。blob 从 G-366 起就有这个
            # 算子，正是为了让这种图有一个地方放下"输出会被读"的 sigmoid，而不是把它融合掉。
            src = resolved(named(op.inputs[0]))
            if math.prod(shape_of[src]) != math.prod(out_dims):
                raise Unsupported(f"op{index}: LOGISTIC changes the element count")
            nodes.append({"op": "activation", "in": src, "out": out_name, "act": "sigmoid",
                          "p": (0, 0, 0, 0)})
            continue
        if builtin == "RELU":
            # Folded into the producing node's activation byte rather than given a node of its own,
            # because that byte is where the blob says "activation". Two cases have no producer to
            # fold into and are refused by name: a relu fed directly by the graph input, and a
            # producer that already carries an activation (folding would overwrite it).
            #
            # 折进产出节点的激活字节，而不是自己成一个节点，因为 blob 就是用那个字节表示"激活"。
            # 两种没有可折叠对象的情况按名拒绝：图输入直接喂的 relu，以及产出节点已经有激活（折进去
            # 会覆盖它）。
            src = resolved(named(op.inputs[0]))
            producer = next((node for node in reversed(nodes) if node.get("out") == src), None)
            if producer is None:
                raise Unsupported(f"op{index}: RELU reads '{src}', which no node produces; folding "
                                  "needs a producer to fold into")
            if str(producer.get("act", "none") or "none") != "none":
                raise Unsupported(f"op{index}: RELU reads '{src}', whose producer already carries "
                                  f"activation {producer.get('act')}")
            if math.prod(shape_of[src]) != math.prod(out_dims):
                raise Unsupported(f"op{index}: RELU changes the element count")
            producer["act"] = "relu"
            producer["out"] = out_name
            shape_of[out_name] = list(out_dims)
            continue
        if builtin == "UNIDIRECTIONAL_SEQUENCE_LSTM":
            # Fifteen operands in the operator's own order: the activation, four input matrices
            # (`i, f, c, o`), four recurrent matrices, four biases, and the two carried states. The
            # order is the operator's -- not ONNX's `i, o, f, c` -- and it is written out here
            # because a permuted gate produces plausible numbers instead of an error.
            #
            # `absent` is spelled `-1` in the model; `present` filters those out, so an operand this
            # format cannot carry (0..19 are the ones it can, 20..23 are the layer-normalisation
            # coefficients) is refused by name rather than shifted into the wrong slot.
            #
            # 十五个操作数按该算子自己的顺序：激活、四个输入矩阵（`i, f, c, o`）、四个循环矩阵、
            # 四个偏置、两个携带状态。顺序是该算子的，**不是** ONNX 的 `i, o, f, c`；写在这里是因为
            # 门序搞错会算出看起来合理的数字而不是报错。
            #
            # `absent` 在模型里是 `-1`，`present` 把它们滤掉；于是本格式装不下的东西（0..19 是它能
            # 装的，20..23 是层归一化系数）会按名拒绝，而不是错位到相邻的槽里。
            # The measured set: every real node in the reference corpus provides exactly these
            # fifteen and leaves the seven optional families absent (gaps G-243). Anything else is
            # named, because a model that carries a peephole would otherwise run with that term
            # silently dropped and still produce plausible numbers.
            #
            # 实测集合：参考语料里每个真实节点都恰好提供这十五个、把七个可选族留空（gaps G-243）。
            # 别的组合按名拒绝，因为带窥孔的模型若悄悄丢掉那一项，仍会算出看起来合理的数字。
            # Positions, not values: an entry holds a *tensor index* and the question is
            # which of the operator's input positions are filled.
            # 要的是**位置**不是值：条目里存的是张量下标，而这里问的是该算子的哪些输入位置被填了。
            present = [position for position, slot in enumerate(op.inputs) if int(slot) >= 0]
            wanted = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 18, 19]
            if present != wanted:
                raise Unsupported(f"op{index}: UNIDIRECTIONAL_SEQUENCE_LSTM provides inputs "
                                  f"{present}; this subset implements {wanted} -- peepholes (9..11), "
                                  "projection (16, 17) and the layer-normalisation coefficients "
                                  "(20..23) are refused by name")
            if len(op.outputs) != 1:
                raise Unsupported(f"op{index}: UNIDIRECTIONAL_SEQUENCE_LSTM with "
                                  f"{len(op.outputs)} outputs; the record carries one -- a model "
                                  "that also wants the final states needs the state region (P4.7)")
            operands = [resolved(named(op.inputs[slot])) for slot in wanted]
            # The two carried states are variable tensors in a real model, and an uninitialised one
            # means "starts at zero" -- which is exactly the value the operator's caller would pass
            # for a single whole-sequence run. So a state with no payload buffer becomes a
            # **zero-filled constant slot** instead of being refused: the graph stays self-contained,
            # and a model that does carry a non-zero initial state keeps that buffer untouched.
            #
            # What this arm still cannot do is *carry state between calls* -- that is the persistent
            # region a blob does not have (P4.7), and it is why the operator refuses a variable
            # state rather than pretending.
            #
            # 两个携带状态在真实模型里是可变张量，而未初始化的那个含义就是"从零开始"——正是调用方
            # 为一次整段运行会传的值。所以没有负载缓冲的状态变成**全零常量槽**而不是被拒：图保持自包含，
            # 而带非零初值的模型原样保留它自己的缓冲。
            #
            # 本分支仍然做不到的是**跨调用携带状态**——那是 blob 没有的持久区（P4.7），也是算子对可变
            # 状态直接拒绝而不是假装的原因。
            for slot, operand in ((18, operands[13]), (19, operands[14])):
                tensor = subgraph.tensors[op.inputs[slot]]
                holder = (model.buffers[tensor.buffer]
                          if tensor.buffer is not None and 0 <= int(tensor.buffer) < len(model.buffers)
                          else None)
                payload = bytes(holder.data or b"") if holder is not None else b""
                if payload:
                    continue
                position = slot_of[operand]
                entry = slots[position]
                width = 4 if len(entry) == 3 else {blobfmt.DTYPE_I8: 1}.get(entry[3], 4)
                elements = 1
                for extent in entry[1]:
                    elements *= int(extent)
                slots[position] = (entry[0], entry[1], b"\0" * (width * elements)) + tuple(entry[3:])
            if subgraph.tensors[op.inputs[0]].type != schema.TensorType.FLOAT32:
                raise Unsupported(f"op{index}: UNIDIRECTIONAL_SEQUENCE_LSTM on "
                                  f"{enum_name(schema.TensorType, subgraph.tensors[op.inputs[0]].type)}; "
                                  "the operator is fp32 in this subset, and an int8 gate requantisation "
                                  "is a separate piece of arithmetic")
            input_dims = shape_of[operands[0]]
            weight_dims = tensor_shape(model, subgraph.tensors[op.inputs[1]])
            if len(input_dims) != 3 or input_dims[0] != 1:
                raise Unsupported(f"op{index}: input {list(input_dims)}; [1, T, I] is what the "
                                  "operator reads")
            if len(weight_dims) != 2:
                raise Unsupported(f"op{index}: input weights rank {len(weight_dims)}; [H, I] expected")
            hidden, input_size = int(weight_dims[0]), int(weight_dims[1])
            if int(input_dims[2]) != input_size:
                raise Unsupported(f"op{index}: input width {int(input_dims[2])} against weights "
                                  f"[{hidden}, {input_size}]")
            nodes.append({"op": "lstm_fused", "inputs": operands, "outputs": [out_name],
                          "p": (int(input_dims[1]), input_size, hidden, 0)})
            continue
        if builtin in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            # Both land on the blob's one `conv2d` node, because the blob's convolution **is**
            # difference the front end has to get right is the filter layout (see
            # `depthwise_filter`) plus the geometry.
            #
            # **Padding is where a wrong answer hides.** The record carries one pad value per axis,
            # TFLite's SAME is asymmetric whenever the input is not a multiple of the stride, and
            # the two disagree by a whole pixel of window placement while producing the same output
            # extent. So SAME is translated by pre-padding with a `pad` node and running the
            # convolution at pad 0, which is exact for every geometry instead of only for the ones
            # where the two halves happen to be equal. The computed extent is then cross-checked
            # against what the model declares, so an arithmetic slip here fails at import.
            #
            # 两者都落到 blob 的同一个 `conv2d` 节点上，因为 blob 的卷积**本来就是**分组卷积：`p[3]`
            # 是分组数，稠密是 `1`、深度卷积是 `in_channels`。前端要弄对的是滤波器布局（见
            # `depthwise_filter`）与几何。
            #
            # **填充才是错答案藏身的地方。** 记录每条轴只有一个填充值，而 TFLite 的 SAME 在输入不是
            # 步长整数倍时不对称，两者在窗口位置上整整差一个像素、却产出同一个输出尺寸。所以 SAME 用
            # 一个 `pad` 节点预填充、卷积按 pad 0 跑：对任何几何都精确，而不是只在两半恰好相等时精确。
            # 算出来的尺寸随后与模型声明的对账，算术滑一脚就在导入期失败。
            options = op.builtinOptions
            if options is None:
                raise Unsupported(f"op{index}: {builtin} without options")
            dilation_h = int(getattr(options, "dilationHFactor", 1) or 1)
            dilation_w = int(getattr(options, "dilationWFactor", 1) or 1)
            if dilation_h <= 0 or dilation_w <= 0:
                raise Unsupported(f"op{index}: dilation {dilation_h}x{dilation_w} must be positive")
            stride_h = int(options.strideH)
            stride_w = int(options.strideW)
            if stride_h != stride_w:
                raise Unsupported(f"op{index}: strides {stride_h}x{stride_w}; the blob's conv "
                                  "record carries one stride")
            fused = int(getattr(options, "fusedActivationFunction", 0) or 0)
            activation = FUSED_ACTIVATIONS.get(enum_name(schema.ActivationFunctionType, fused))
            if activation is None:
                raise Unsupported(f"op{index}: fused activation "
                                  f"{enum_name(schema.ActivationFunctionType, fused)} has no code "
                                  "in the blob's activation table")
            src = resolved(named(op.inputs[0]))
            src_dims = shape_of[src]
            if len(src_dims) != 4:
                raise Unsupported(f"op{index}: input rank {len(src_dims)}; the blob's conv reads "
                                  "an NHWC tensor")
            filter_dims = tensor_shape(model, subgraph.tensors[op.inputs[1]])
            if len(filter_dims) != 4:
                raise Unsupported(f"op{index}: filter rank {len(filter_dims)}")
            kernel_h, kernel_w = int(filter_dims[1]), int(filter_dims[2])
            if kernel_h != kernel_w:
                raise Unsupported(f"op{index}: kernel {kernel_h}x{kernel_w}; the blob's conv "
                                  "record carries one kernel size")
            if builtin == "DEPTHWISE_CONV_2D":
                in_channels = int(src_dims[3])
                multiplier = int(getattr(options, "depthMultiplier", 1) or 1)
                out_channels = in_channels * multiplier
                if int(filter_dims[3]) != out_channels:
                    raise Unsupported(f"op{index}: depthwise filter {filter_dims} does not match "
                                      f"{in_channels} input channel(s) x multiplier {multiplier}")
                groups = in_channels
            else:
                out_channels = int(filter_dims[0])
                if int(filter_dims[3]) != int(src_dims[3]):
                    raise Unsupported(f"op{index}: filter {filter_dims} over a {src_dims[3]}-"
                                      "channel input; grouped CONV_2D is not translated")
                groups = 1
            padding = enum_name(schema.Padding, int(options.padding))
            if padding not in ("SAME", "VALID"):
                raise Unsupported(f"op{index}: padding {padding} is neither SAME nor VALID")
            reach_h = ((kernel_h - 1) * dilation_h) + 1
            reach_w = ((kernel_w - 1) * dilation_w) + 1
            out_h, top, bottom = spatial_padding(padding, int(src_dims[1]), reach_h, stride_h)
            out_w, left, right = spatial_padding(padding, int(src_dims[2]), reach_w, stride_w)
            derived = [int(src_dims[0]), out_h, out_w, out_channels]
            if derived != list(out_dims):
                raise Unsupported(f"op{index}: {padding} geometry gives {derived} but the model "
                                  f"declares {out_dims}")
            conv_input = src
            if top or bottom or left or right:
                conv_input = f"{out_name}~padded"
                declare_stage(conv_input, [int(src_dims[0]), int(src_dims[1]) + top + bottom,
                                            int(src_dims[2]) + left + right, int(src_dims[3])],
                              subgraph.tensors[op.inputs[0]])
                nodes.append({"op": "pad", "in": src, "out": conv_input,
                              "p": (0, (top << 16) | bottom, (left << 16) | right, 0)})
            bias_name = None
            if len(op.inputs) > 2 and op.inputs[2] >= 0:
                bias_tensor = subgraph.tensors[op.inputs[2]]
                index_buffer = bias_tensor.buffer if bias_tensor.buffer is not None else 0
                holder = model.buffers[index_buffer] if 0 <= index_buffer < len(model.buffers) else None
                if holder is None or holder.data is None:
                    raise Unsupported(f"op{index}: a non-constant bias is not supported")
                bias_name = resolved(named(op.inputs[2]))
            nodes.append({"op": "conv2d", "in": conv_input, "out": out_name,
                          "w": resolved(named(op.inputs[1])), "b": bias_name,
                          "p": (kernel_h, stride_h, 0, groups), "act": activation,
                          "dil": (dilation_h, dilation_w)})
            continue
        if builtin == "FULLY_CONNECTED":
            # The blob's `fc` is the same node the ONNX `Gemm` path emits: a `[out][in]` matrix, an
            # optional bias and an activation byte. TFLite's DEFAULT weights format is the same
            # row-major matrix, so nothing is transposed -- what is checked is that the input really
            # holds `in` values and the declared output really holds `out`, because `fc` writes
            # `out` floats and a rank the model spells differently is exactly where a silent
            # mismatch would live.
            #
            # blob 的 `fc` 与 ONNX `Gemm` 那条路产出的是同一个节点：`[out][in]` 矩阵、可选偏置、一个
            # 激活字节。TFLite 的 DEFAULT 权重格式就是同一个行主序矩阵，所以什么都不用转置——要查的是
            # 输入确实有 `in` 个值、声明的输出确实有 `out` 个，因为 `fc` 只写 `out` 个浮点数，而模型
            # 用别的秩拼写正是静默错位会住的地方。
            options = op.builtinOptions
            weights_format = enum_name(schema.FullyConnectedOptionsWeightsFormat,
                                       int(getattr(options, "weightsFormat", 0) or 0)) \
                if options is not None else "DEFAULT"
            if weights_format != "DEFAULT":
                raise Unsupported(f"op{index}: weights format {weights_format}; only DEFAULT "
                                  "(a row-major [out][in] matrix) is translated")
            fused = int(getattr(options, "fusedActivationFunction", 0) or 0) if options is not None else 0
            activation = FUSED_ACTIVATIONS.get(enum_name(schema.ActivationFunctionType, fused))
            if activation is None:
                raise Unsupported(f"op{index}: fused activation "
                                  f"{enum_name(schema.ActivationFunctionType, fused)} has no code "
                                  "in the blob's activation table")
            src = resolved(named(op.inputs[0]))
            weight_dims = tensor_shape(model, subgraph.tensors[op.inputs[1]])
            if len(weight_dims) != 2:
                raise Unsupported(f"op{index}: weights rank {len(weight_dims)}; [out][in] expected")
            out_channels, in_extent = int(weight_dims[0]), int(weight_dims[1])
            if int(math.prod(shape_of[src])) != in_extent:
                raise Unsupported(f"op{index}: the fc reads {in_extent} values, the input holds "
                                  f"{int(math.prod(shape_of[src]))}")
            if int(math.prod(out_dims)) != out_channels:
                raise Unsupported(f"op{index}: the model declares {out_dims} for an fc with "
                                  f"{out_channels} outputs")
            bias_name = None
            if len(op.inputs) > 2 and op.inputs[2] >= 0:
                bias_tensor = subgraph.tensors[op.inputs[2]]
                index_buffer = bias_tensor.buffer if bias_tensor.buffer is not None else 0
                holder = model.buffers[index_buffer] if 0 <= index_buffer < len(model.buffers) else None
                if holder is None or holder.data is None:
                    raise Unsupported(f"op{index}: a non-constant bias is not supported")
                bias_name = resolved(named(op.inputs[2]))
            nodes.append({"op": "fc", "in": src, "out": out_name,
                          "w": resolved(named(op.inputs[1])), "b": bias_name,
                          "act": activation})
            continue
        # The elemental binary operators: TFLite broadcasts, the blob node does not, so the
        # operand extents must match exactly -- the same restriction the ONNX path states.
        #
        # 逐元素二元算子：TFLite 会广播，而 blob 节点不会，所以两个操作数的形状必须完全一致——与
        # ONNX 路径写下的限制相同。
        lhs = resolved(named(op.inputs[0]))
        rhs = resolved(named(op.inputs[1]))
        if shape_of[lhs] != out_dims or shape_of[rhs] != out_dims:
            raise Unsupported(f"op{index}: {builtin} with {shape_of[lhs]} and {shape_of[rhs]} "
                              f"against {out_dims} is a broadcast the executor does not perform")
        nodes.append({"op": BUILTINS[builtin], "in": lhs, "out": out_name, "w": rhs,
                      "p": (0, 0, 0, 0)})

    nodes.insert(0, {"op": "input", "out": resolved(named(subgraph.inputs[0]))})
    # The version follows the widest thing in the blob, not a mode switch: a slot carrying a dtype
    # needs v3, and a node carrying more than v4's ten references needs v5. Stating it that way is
    # what keeps "an unquantised graph that fits in v2 is byte-for-byte what it always was" true.
    #
    # 版本跟着 blob 里**最宽的那个东西**走，而不是一个模式开关：槽带 dtype 就要 v3，节点的引用超过
    # v4 的十个就要 v5。这样写才让"能装在 v2 里的未量化图逐字节与以前一样"这句话继续成立。
    spaced = any(tuple(node.get("dil", (1, 1))) != (1, 1) for node in nodes)
    if spaced:
        version = blobfmt.VERSION_V6
    elif any(len(node.get("inputs", ())) + len(node.get("outputs", ())) > blobfmt.REF_MAX
           for node in nodes):
        version = blobfmt.VERSION_V5
    elif any(node.get("inputs") or node.get("outputs") for node in nodes):
        # The variadic spelling did not exist in v3, and a v3 encoder silently ignores those keys --
        # which is exactly what happened to the first NMS translation: the node came out with an
        # empty reference list and the blob still parsed. Any node that names its operands as lists
        # therefore needs v4 or later, independent of how many there are.
        #
        # 变长写法在 v3 里不存在，而 v3 的编码器会**静默忽略**那两个键——NMS 的第一次翻译就是这样：
        # 节点出来时引用表是空的，而 blob 仍然能解析。所以任何用列表点名操作数的节点都至少要 v4，
        # 与引用个数无关。
        version = blobfmt.VERSION_V4
    elif any(len(spec) > 3 for spec in slots):
        version = blobfmt.VERSION
    else:
        version = blobfmt.VERSION_V2
    return blobfmt.build(slots, nodes, version=version)


def selftest():
    """A one-operator SOFTMAX model, translated, compared against the hand-written blob.

    一个只有 SOFTMAX 的模型，翻译后与手写 blob 比较。"""
    import numpy as np
    import blobfmt

    schema = _schema()
    model = schema.ModelT()
    model.version = 3
    subgraph = schema.SubGraphT()
    subgraph.tensors = []
    for name, dims in (("x", [1, 2, 3, 4]), ("y", [1, 2, 3, 4])):
        tensor = schema.TensorT()
        tensor.name = name
        tensor.shape = dims
        tensor.type = schema.TensorType.FLOAT32
        buffer = schema.BufferT()
        buffer.data = None
        tensor.buffer = len(subgraph.tensors)
        subgraph.tensors.append(tensor)
    subgraph.inputs = [0]
    subgraph.outputs = [1]
    op = schema.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]
    op.outputs = [1]
    options = schema.SoftmaxOptionsT()
    options.beta = 1.0
    op.builtinOptions = options
    op.builtinOptionsType = schema.BuiltinOptions.SoftmaxOptions
    subgraph.operators = [op]
    model.subgraphs = [subgraph]
    model.buffers = [schema.BufferT(), schema.BufferT(), schema.BufferT()]
    # The code lives in the model's opcode table, exactly as it does in a file on disk -- the node
    # only carries its index. Building the fixture the other way round (a `builtinOperator`
    # attribute on the node) is what let this front end look correct while every real file failed.
    # 码住在模型的算子表里，与磁盘上的文件一致——节点只带下标。反过来造夹具（在节点上挂
    # `builtinOperator` 属性）正是让这个前端看起来对、而每个真实文件都失败的原因。
    model.operatorCodes = [schema.OperatorCodeT()]
    model.operatorCodes[0].builtinCode = schema.BuiltinOperator.SOFTMAX

    blob = translate(model)
    want = blobfmt.build(
        [("x", [1, 2, 3, 4], b""), ("y", [1, 2, 3, 4], b"")],
        [{"op": "input", "out": "x"}, {"op": "softmax", "in": "x", "out": "y", "p": (3, 0, 0, 0)}],
    )
    if blob != want:
        raise Unsupported(f"translation differs from the hand-written blob "
                          f"({len(blob)} B vs {len(want)} B)")
    # And the numbers: the same tensor through the blob executor must equal a numpy softmax along
    # the last axis -- the axis the TFLite path defaults to.
    #
    # 然后是数值：同一个张量过一遍 blob 执行器，必须等于沿末轴的 numpy softmax——TFLite 路径默认
    # 就是那条轴。
    counts, refs, ops = blobfmt.layout(blob)
    if list(ops) != [blobfmt.OP["input"], blobfmt.OP["softmax"]]:
        raise Unsupported(f"unexpected op codes {ops}")

    # `PAD` reuses the ONNX packing, and the check is that the tflite side produces the **same** op
    # code the ONNX side does -- the interchange claim in one assertion. `paddings` is a constant
    # int32 tensor in TFLite; the values chosen here are unequal on both sides of both axes so a
    # swapped before/after shows up.
    # `PAD` 复用 ONNX 的打包，所以要查的就是 tflite 侧产出的**同一个**算子码——把互换性主张写成一条
    # 断言。`paddings` 在 TFLite 里是常量 int32 张量；这里选的值在两条轴的两端都不相等，因此
    # before/after 接反会暴露。
    pad_model = schema.ModelT()
    pad_model.version = 3
    pad_graph = schema.SubGraphT()
    pad_graph.tensors = []
    for name, dims, kind in (("x", [1, 2, 3, 4], schema.TensorType.FLOAT32),
                             ("paddings", [8], schema.TensorType.INT32),
                             ("y", [1, 4, 8, 5], schema.TensorType.FLOAT32)):
        tensor = schema.TensorT()
        tensor.name = name
        tensor.shape = dims
        tensor.type = kind
        tensor.buffer = len(pad_graph.tensors)
        pad_graph.tensors.append(tensor)
    pad_graph.inputs = [0]
    pad_graph.outputs = [2]
    pad_op = schema.OperatorT()
    pad_op.opcodeIndex = 0
    pad_op.inputs = [0, 1]
    pad_op.outputs = [2]
    pad_op.builtinOptionsType = schema.BuiltinOptions.PadV2Options
    pad_options = schema.PadV2OptionsT()
    pad_options.value = 0.0
    pad_op.builtinOptions = pad_options
    pad_graph.operators = [pad_op]
    pad_model.subgraphs = [pad_graph]
    pad_model.buffers = [schema.BufferT() for _ in range(4)]
    pad_model.buffers[1].data = np.array([0, 1, 2, 0, 0, 3, 0, 1], dtype="<i4").tobytes()
    pad_model.operatorCodes = [schema.OperatorCodeT()]
    pad_model.operatorCodes[0].builtinCode = schema.BuiltinOperator.PAD
    if check(pad_model):
        raise Unsupported(f"PAD was refused: {check(pad_model)}")
    pad_counts, pad_refs, pad_ops = blobfmt.layout(translate(pad_model))
    if list(pad_ops) != [blobfmt.OP["input"], blobfmt.OP["pad"]]:
        raise Unsupported(f"PAD did not translate to a pad node: {pad_ops}")

    # `PADV2` is claimed next to `PAD` in the matrix and is the same node while its fill is zero;
    # a non-zero fill is refused by name because the record has no value field. Both halves are
    # asserted, because accepting every PADV2 would be a silent wrong answer on the first model
    # that pads with anything but zero.
    #
    # `PADV2` 在矩阵里与 `PAD` 同排声称，填充为零时就是同一个节点；非零填充按名字拒绝，因为记录
    # 没有值字段。两半都要断言——全部接受 PADV2 会在第一个用非零填充的模型上悄悄给出错答案。
    pad_op = pad_model.subgraphs[0].operators[0]
    pad_model.operatorCodes[0].builtinCode = schema.BuiltinOperator.PADV2
    if list(blobfmt.layout(translate(pad_model))[2]) != [blobfmt.OP["input"], blobfmt.OP["pad"]]:
        raise Unsupported("PADV2 with a zero fill did not translate to the same pad node")
    pad_op.builtinOptions.value = 1.0
    try:
        translate(pad_model)
    except Unsupported as exc:
        if "no value field" not in str(exc):
            raise Unsupported(f"PADV2 refused a non-zero fill without naming the reason: {exc}")
    else:
        raise Unsupported("PADV2 with a non-zero fill was accepted")
    pad_op.builtinOptions.value = 0.0

    # `RESHAPE` is an **alias**, and the property worth asserting is that nothing was added: no node
    # for it, and no slot of its own. A leftover slot would have no writer, and both executors treat
    # such a slot as a graph input -- so the sharpest check is that the blob still reports exactly
    # one caller buffer, not that the translation "succeeded".
    #
    # `RESHAPE` 是**别名**，值得断言的性质是"什么都没多出来"：没有它的节点、也没有它自己的槽。多出来
    # 的槽没有写者，而两份执行器都把它当作图输入——所以最锋利的检查是 blob 仍然只报一个调用方缓冲区，
    # 而不是"翻译成功了"。
    def reshape_model(target_dims):
        built = schema.ModelT()
        built.version = 3
        built_graph = schema.SubGraphT()
        built_graph.tensors = []
        for name, dims, kind in (("x", [1, 2, 3], schema.TensorType.FLOAT32),
                                 ("shape", [2], schema.TensorType.INT32),
                                 ("r", target_dims, schema.TensorType.FLOAT32)):
            tensor = schema.TensorT()
            tensor.name = name
            tensor.shape = dims
            tensor.type = kind
            tensor.buffer = len(built_graph.tensors)
            built_graph.tensors.append(tensor)
        built_graph.inputs = [0]
        built_graph.outputs = [2]
        reshape = schema.OperatorT()
        reshape.opcodeIndex = 0
        reshape.inputs = [0, 1]
        reshape.outputs = [2]
        built_graph.operators = [reshape]
        built.subgraphs = [built_graph]
        built.buffers = [schema.BufferT() for _ in range(4)]
        built.buffers[1].data = np.array(target_dims, dtype="<i4").tobytes()
        built.operatorCodes = [schema.OperatorCodeT()]
        built.operatorCodes[0].builtinCode = schema.BuiltinOperator.RESHAPE
        return built

    if check(reshape_model([1, 6])):
        raise Unsupported(f"RESHAPE was refused: {check(reshape_model([1, 6]))}")
    rs_counts, rs_refs, rs_ops = blobfmt.layout(translate(reshape_model([1, 6])))
    if list(rs_ops) != [blobfmt.OP["input"]]:
        raise Unsupported(f"RESHAPE emitted a node instead of an alias: {rs_ops}")
    if len(blobfmt.graph_inputs(rs_counts, rs_refs, rs_ops)) != 1:
        raise Unsupported("RESHAPE's own slot leaked as a second graph input")
    try:
        translate(reshape_model([1, 7]))
    except Unsupported as exc:
        if "element count" not in str(exc):
            raise Unsupported(f"RESHAPE refused a wrong count without saying so: {exc}")
    else:
        raise Unsupported("a RESHAPE that changes the element count was accepted")

    # The convolution family. `make_model` keeps the three cases readable; each assertion is on the
    # **translated node table**, because every one of these can be wrong while still producing a
    # valid blob: a SAME pad rounded into one symmetric value shifts the window by a pixel, a
    # depthwise filter that is reshaped instead of transposed keeps every extent, and an `fc` with
    # the wrong output extent writes `out` floats into a buffer of another size.
    #
    # 卷积一族。`make_model` 让三个用例保持可读；每条断言都打在**翻译后的节点表**上，因为这三处都能
    # 在产出合法 blob 的同时出错：把 SAME 折成一个对称值会让窗口平移一个像素，深度卷积的滤波器用
    # reshape 代替转置会保住所有尺寸，而输出尺寸写错的 `fc` 会往另一种大小的缓冲区里写 `out` 个浮点数。
    def make_model(specs, ops):
        built = schema.ModelT()
        built.version = 3
        graph = schema.SubGraphT()
        graph.tensors = []
        built.buffers = [schema.BufferT()]
        for name, dims, kind, data in specs:
            tensor = schema.TensorT()
            tensor.name = name
            tensor.shape = list(dims)
            tensor.type = kind
            if data is None:
                tensor.buffer = 0
            else:
                tensor.buffer = len(built.buffers)
                buffer = schema.BufferT()
                buffer.data = data
                built.buffers.append(buffer)
            graph.tensors.append(tensor)
        graph.inputs = [0]
        graph.outputs = [len(specs) - 1]
        graph.operators = []
        built.operatorCodes = []
        for builtin, ins, outs, options in ops:
            operator = schema.OperatorT()
            operator.opcodeIndex = len(built.operatorCodes)
            operator.inputs = list(ins)
            operator.outputs = list(outs)
            if options is not None:
                operator.builtinOptions = options
            graph.operators.append(operator)
            code = schema.OperatorCodeT()
            code.builtinCode = getattr(schema.BuiltinOperator, builtin)
            built.operatorCodes.append(code)
        built.subgraphs = [graph]
        return built

    # 6x6 input, 3x3 kernel, stride 2, SAME: out 3x3, total pad 1 -> top 0, bottom 1. The two halves
    # differ, which is exactly the case a single pad value cannot say.
    # 6x6 输入、3x3 核、步长 2、SAME：输出 3x3、总填充 1 ⇒ 上 0 下 1。两半不相等，正是单值填充
    # 说不出的那一档。
    conv_options = schema.Conv2DOptionsT()
    conv_options.padding = schema.Padding.SAME
    conv_options.strideH = 2
    conv_options.strideW = 2
    conv_options.fusedActivationFunction = schema.ActivationFunctionType.RELU6
    conv_model = make_model(
        [("x", [1, 6, 6, 1], schema.TensorType.FLOAT32, None),
         ("w", [2, 3, 3, 1], schema.TensorType.FLOAT32,
          np.arange(18, dtype="<f4").tobytes()),
         ("b", [2], schema.TensorType.FLOAT32, np.array([0.5, -0.5], dtype="<f4").tobytes()),
         ("y", [1, 3, 3, 2], schema.TensorType.FLOAT32, None)],
        [("CONV_2D", [0, 1, 2], [3], conv_options)])
    if check(conv_model):
        raise Unsupported(f"CONV_2D was refused: {check(conv_model)}")
    conv_blob = translate(conv_model)
    conv_nodes = blobfmt.nodes(conv_blob)
    if [entry[0] for entry in conv_nodes] != [blobfmt.OP["input"], blobfmt.OP["pad"],
                                              blobfmt.OP["conv2d"]]:
        raise Unsupported(f"SAME CONV_2D did not become pad + conv2d: "
                          f"{[entry[0] for entry in conv_nodes]}")
    if tuple(conv_nodes[1][4]) != (0, 1, 1, 0):
        raise Unsupported(f"the SAME pad was not packed as top 0 / bottom 1, left 0 / right 1: "
                          f"{conv_nodes[1][4]}")
    if tuple(conv_nodes[2][4]) != (3, 2, 0, 1):
        raise Unsupported(f"the conv node is not (kernel 3, stride 2, pad 0, groups 1): "
                          f"{conv_nodes[2][4]}")
    if conv_nodes[2][1] != blobfmt.ACT["relu6"]:
        raise Unsupported(f"the fused RELU6 did not reach the node's act byte: {conv_nodes[2][1]}")
    _v, _n, _s, conv_slots = blobfmt.walk_slots(conv_blob)
    if list(conv_slots[conv_nodes[1][3][0]]["dims"]) != [1, 7, 7, 1]:
        raise Unsupported(f"the pre-padded slot is "
                          f"{list(conv_slots[conv_nodes[1][3][0]]['dims'])}, [1,7,7,1] expected")

    # Depthwise: the filter is (1,kh,kw,oc) and the blob reads (oc,kh,kw,1), so the values move.
    # The expectation is written out because a reshape would produce the same extents.
    # 深度卷积：滤波器是 (1,kh,kw,oc) 而 blob 读 (oc,kh,kw,1)，值必须搬家。期望值写死，因为 reshape
    # 会产出同样的尺寸。
    dw_options = schema.DepthwiseConv2DOptionsT()
    dw_options.padding = schema.Padding.VALID
    dw_options.strideH = 1
    dw_options.strideW = 1
    dw_options.depthMultiplier = 1
    dw_model = make_model(
        [("x", [1, 3, 3, 2], schema.TensorType.FLOAT32, None),
         ("w", [1, 2, 2, 2], schema.TensorType.FLOAT32,
          np.arange(8, dtype="<f4").tobytes()),
         ("y", [1, 2, 2, 2], schema.TensorType.FLOAT32, None)],
        [("DEPTHWISE_CONV_2D", [0, 1], [2], dw_options)])
    if check(dw_model):
        raise Unsupported(f"DEPTHWISE_CONV_2D was refused: {check(dw_model)}")
    dw_blob = translate(dw_model)
    dw_nodes = blobfmt.nodes(dw_blob)
    if [entry[0] for entry in dw_nodes] != [blobfmt.OP["input"], blobfmt.OP["conv2d"]]:
        raise Unsupported(f"DEPTHWISE_CONV_2D did not become one conv2d: "
                          f"{[entry[0] for entry in dw_nodes]}")
    if tuple(dw_nodes[1][4]) != (2, 1, 0, 2):
        raise Unsupported(f"the depthwise node is not (kernel 2, stride 1, pad 0, groups 2): "
                          f"{dw_nodes[1][4]}")
    _v, _n, _s, dw_slots = blobfmt.walk_slots(dw_blob)
    filter_slot = dw_slots[dw_nodes[1][2][1]]
    if list(filter_slot["dims"]) != [2, 2, 2, 1]:
        raise Unsupported(f"the depthwise filter slot is {list(filter_slot['dims'])}, "
                          "[2,2,2,1] expected")
    filter_values = list(np.frombuffer(dw_blob[filter_slot["payload"]:
                                               filter_slot["payload"] + filter_slot["byte_len"]],
                                       dtype="<f4"))
    if filter_values != [0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]:
        raise Unsupported(f"the depthwise filter was reshaped, not transposed: {filter_values}")

    # Fully connected: TFLite's DEFAULT weights are already [out][in], so the check is the extents
    # the node will write plus the activation byte.
    # 全连接：TFLite 的 DEFAULT 权重本来就是 `[out][in]`，所以查的是节点要写的尺寸与激活字节。
    fc_options = schema.FullyConnectedOptionsT()
    fc_options.fusedActivationFunction = schema.ActivationFunctionType.RELU
    fc_model = make_model(
        [("x", [1, 6], schema.TensorType.FLOAT32, None),
         ("w", [2, 6], schema.TensorType.FLOAT32, np.arange(12, dtype="<f4").tobytes()),
         ("b", [2], schema.TensorType.FLOAT32, np.array([1.0, 2.0], dtype="<f4").tobytes()),
         ("y", [1, 2], schema.TensorType.FLOAT32, None)],
        [("FULLY_CONNECTED", [0, 1, 2], [3], fc_options)])
    if check(fc_model):
        raise Unsupported(f"FULLY_CONNECTED was refused: {check(fc_model)}")
    fc_nodes = blobfmt.nodes(translate(fc_model))
    if [entry[0] for entry in fc_nodes] != [blobfmt.OP["input"], blobfmt.OP["fc"]]:
        raise Unsupported(f"FULLY_CONNECTED did not become one fc: "
                          f"{[entry[0] for entry in fc_nodes]}")
    if fc_nodes[1][1] != blobfmt.ACT["relu"]:
        raise Unsupported(f"the fused RELU did not reach the node's act byte: {fc_nodes[1][1]}")

    # `STRIDED_SLICE` decomposes like the ONNX `Slice`, and the assertion is on the **chain**: a
    # rank-3 [2,3,4] cut on axis 0 (1..2) and axis 2 (1..4 step 2), with axis 1 selecting
    # everything and therefore emitting nothing. Two nodes, and the intermediate slot must shrink
    # on exactly one axis. A mask is refused by name, because an inserted or removed axis is not
    # a slice.
    #
    # `STRIDED_SLICE` 与 ONNX 的 `Slice` 一样分解，断言打在**链**上：秩 3 的 [2,3,4] 在轴 0（1..2）
    # 与轴 2（1..4、步长 2）上切，轴 1 全选因而不产出节点。两个节点，中间槽必须恰好缩一条轴。
    # 掩码按名字拒绝——插入或删除一条轴不是切片。
    import struct as _struct

    ss_options = schema.StridedSliceOptionsT()  # every mask zero
    ss_model = make_model(
        [("x", [2, 3, 4], schema.TensorType.FLOAT32, None),
         ("begin", [3], schema.TensorType.INT32, _struct.pack("<3i", 1, 0, 1)),
         ("end", [3], schema.TensorType.INT32, _struct.pack("<3i", 2, 3, 4)),
         ("strides", [3], schema.TensorType.INT32, _struct.pack("<3i", 1, 1, 2)),
         ("y", [1, 3, 2], schema.TensorType.FLOAT32, None)],
        [("STRIDED_SLICE", [0, 1, 2, 3], [4], ss_options)])
    if check(ss_model):
        raise Unsupported(f"STRIDED_SLICE was refused: {check(ss_model)}")
    ss_blob = translate(ss_model)
    ss_nodes = blobfmt.nodes(ss_blob)
    if [entry[0] for entry in ss_nodes] != [blobfmt.OP["input"], blobfmt.OP["slice"],
                                            blobfmt.OP["slice"]]:
        raise Unsupported(f"STRIDED_SLICE did not decompose into two single-axis nodes: "
                          f"{[entry[0] for entry in ss_nodes]}")
    if tuple(ss_nodes[1][4]) != (0, 1, 2, 0) or tuple(ss_nodes[2][4]) != (2, 1, 4, 2):
        raise Unsupported(f"STRIDED_SLICE packed {ss_nodes[1][4]} then {ss_nodes[2][4]}; wanted "
                          "(0,1,2,0) then (2,1,4,2)")
    _v, _n, _s, ss_slots = blobfmt.walk_slots(ss_blob)
    # `walk_slots` pads dims to four; these fixtures are rank 3, so compare the rank.
    if list(ss_slots[ss_nodes[1][3][0]]["dims"][:3]) != [1, 3, 4]:
        raise Unsupported(f"the intermediate slot is {list(ss_slots[ss_nodes[1][3][0]]['dims'])}, "
                          "[1,3,4] expected")
    if list(ss_slots[ss_nodes[2][3][0]]["dims"][:3]) != [1, 3, 2]:
        raise Unsupported(f"the slice output is {list(ss_slots[ss_nodes[2][3][0]]['dims'])}, "
                          "[1,3,2] expected")
    ss_options.beginMask = 1
    try:
        translate(ss_model)
    except Unsupported as exc:
        if "masks" not in str(exc):
            raise Unsupported(f"STRIDED_SLICE refused a mask without naming it: {exc}")
    else:
        raise Unsupported("a STRIDED_SLICE mask was accepted")
    ss_options.beginMask = 0

    # And the boundary: a non-square kernel cannot be carried by the record's single kernel size,
    # so it is refused by name rather than silently squared.
    # 还有边界：非方核装不进记录的单个核尺寸，所以按名字拒绝，而不是悄悄按方核处理。
    skewed = make_model(
        [("x", [1, 6, 6, 1], schema.TensorType.FLOAT32, None),
         ("w", [2, 3, 2, 1], schema.TensorType.FLOAT32, np.arange(12, dtype="<f4").tobytes()),
         ("y", [1, 2, 5, 2], schema.TensorType.FLOAT32, None)],
        [("CONV_2D", [0, 1], [2], conv_options)])
    try:
        translate(skewed)
    except Unsupported as exc:
        if "kernel 3x2" not in str(exc):
            raise Unsupported(f"a non-square kernel was refused without naming it: {exc}")
    else:
        raise Unsupported("a non-square kernel was accepted")

    # A **real** `.tflite` file. Every model above was built through the object API, and that is
    # precisely what hid the defect: on disk a node carries `opcodeIndex` into the model's opcode
    # table, so reading `op.builtinOperator` raised `AttributeError` on every file this front end
    # was ever pointed at. The hello-world sine model is three `FULLY_CONNECTED` nodes -- inside
    # the subset -- so the assertion is both "check says yes" and "translate produces the nodes".
    #
    # **真实**的 `.tflite` 文件。上面的模型全是用对象 API 造的，而正是这一点盖住了缺陷：磁盘上节点
    # 带的是指向模型算子表的 `opcodeIndex`，于是读 `op.builtinOperator` 在这个前端碰过的每个文件上
    # 都抛 `AttributeError`。hello-world 的正弦模型是三个 `FULLY_CONNECTED` 节点——在子集内——所以
    # 断言既查"check 说可以"也查"translate 产出了那些节点"。
    sine = ROOT / "workspace/referential_repos/tflite-micro/python/tflite_micro/sine_float.tflite"
    if not sine.is_file():
        raise Unsupported(f"the real-model case needs {sine.relative_to(ROOT)}")
    real = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytearray(sine.read_bytes()), 0))
    refused = check(real)
    if refused:
        raise Unsupported(f"the sine model is inside the subset but was refused: {refused[:2]}")
    real_ops = [entry[0] for entry in blobfmt.nodes(translate(real))]
    if real_ops != [blobfmt.OP["input"], blobfmt.OP["fc"], blobfmt.OP["fc"], blobfmt.OP["fc"]]:
        raise Unsupported(f"the sine model did not translate to input + three fc: {real_ops}")
    # A **quantised** real model, which is what the census says almost every model is (144 of 149).
    # Step 1 of the quantised plan is judged here: the importer has to write a v3 blob whose slots
    # carry the model's own widths and quantisation, and it is deliberately **not** claimed that an
    # executor runs it yet -- that is step 3 (gaps G-233), and the ledger says so.
    #
    # **量化**的真实模型，而清点说几乎所有模型都是（149 里的 144）。量化计划的第一步在这里判定：
    # 导入器要写出 v3 blob，槽带上模型自己的宽度与量化参数；这里**不**声称执行器能跑它——那是第三步
    # （gaps G-233），台账写明了这一点。
    int8_path = (ROOT / "workspace/referential_repos/tflite-micro/tensorflow/lite/micro/examples/"
                 "hello_world/models/hello_world_int8.tflite")
    if not int8_path.is_file():
        raise Unsupported(f"the quantised case needs {int8_path.relative_to(ROOT)}")
    int8_model = schema.ModelT.InitFromObj(
        schema.Model.GetRootAsModel(bytearray(int8_path.read_bytes()), 0))
    refused = check(int8_model)
    if refused:
        raise Unsupported(f"the quantised sine model was refused: {refused[:2]}")
    int8_blob = translate(int8_model)
    version, _node_count, _slot_count, int8_slots = blobfmt.walk_slots(int8_blob)
    if version != blobfmt.VERSION:
        raise Unsupported(f"a quantised graph produced a v{version} blob; v3 carries the widths")
    widths = {slot["dtype"] for slot in int8_slots}
    if widths - {blobfmt.DTYPE_I8, blobfmt.DTYPE_I32}:
        raise Unsupported(f"the quantised blob carries widths {widths}; only i8 and i32 expected")
    if blobfmt.DTYPE_I32 not in widths:
        raise Unsupported("the quantised blob has no int32 slot, so the biases lost their width")
    for slot in int8_slots:
        if slot["dtype"] != blobfmt.DTYPE_I8:
            continue
        quant = slot["quant"]
        if quant["kind"] not in ("tensor", "channel") or not (quant["scale"] > 0
                                                              or quant["channel_scales"]):
            raise Unsupported(f"the int8 slot {slot['name']!r} carries no usable quantisation: "
                              f"{quant}")

    # A width a v3 slot cannot state is refused by name rather than reinterpreted.
    # v3 槽说不出的宽度按名字拒绝，而不是重新解释。
    uint8_model = make_model(
        [("x", [1, 2], schema.TensorType.UINT8, None),
         ("y", [1, 2], schema.TensorType.UINT8, None)],
        [("SOFTMAX", [0], [1], schema.SoftmaxOptionsT())])
    try:
        translate(uint8_model)
    except Unsupported as exc:
        if "UINT8" not in str(exc):
            raise Unsupported(f"a uint8 tensor was refused without naming its width: {exc}")
    else:
        raise Unsupported("a uint8 graph was accepted into a slot table that cannot state it")

    # The fused LSTM: the one operator whose graph node needs blob version 5 (gaps G-245). Asserted
    # on the three things a reader would miss -- the version the record forces, the fifteen
    # references in the operator's own order, and the packed `(T, I, H)`.
    #
    # fused LSTM：唯一需要 blob v5 的图节点（gaps G-245）。断在读取者会漏掉的三件事上——记录逼出来
    # 的版本、按算子自己顺序的十五个引用、以及打包的 `(T, I, H)`。
    lstm_names = ["lstm_x"] + [f"lstm_w{i}" for i in range(14)]
    lstm_specs = [("lstm_x", [1, 3, 2], schema.TensorType.FLOAT32, None)]
    lstm_shape = {"wi": [2, 2], "ri": [2, 2], "b": [2], "state": [1, 2]}
    for position in range(1, 15):
        if position <= 4:
            dims, size = lstm_shape["wi"], 4
        elif position <= 8:
            dims, size = lstm_shape["ri"], 4
        elif position <= 12:
            dims, size = lstm_shape["b"], 2
        else:
            dims, size = lstm_shape["state"], 2
        lstm_specs.append((lstm_names[position], dims, schema.TensorType.FLOAT32,
                           np.zeros(size, dtype="<f4").tobytes()))
    lstm_specs.append(("lstm_y", [1, 3, 2], schema.TensorType.FLOAT32, None))
    # Twenty-four entries with `-1` at the optional families, which is how a real model spells it.
    # 二十四个条目、可选族处写 `-1`，真实模型就是这么写的。
    def lstm_inputs(*extra):
        # Slot position -> tensor index. They differ because the operator's input list has gaps:
        # the activation is tensor 0, the eight matrices are 1..8, the four biases 9..12, the two
        # states 13..14, and the output is 15.
        # 位置 -> 张量下标。两者不同，因为该算子的输入表有空位：激活是张量 0，八个矩阵 1..8，
        # 四个偏置 9..12，两个状态 13..14，输出 15。
        entries = [-1] * 24
        mapping = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8,
                   12: 9, 13: 10, 14: 11, 15: 12, 18: 13, 19: 14}
        for slot, index in mapping.items():
            entries[slot] = index
        for slot, index in extra:
            entries[slot] = index
        return entries

    lstm_model = make_model(lstm_specs,
                            [("UNIDIRECTIONAL_SEQUENCE_LSTM", lstm_inputs(), [15], None)])
    if check(lstm_model):
        raise Unsupported(f"UNIDIRECTIONAL_SEQUENCE_LSTM was refused: {check(lstm_model)}")
    lstm_blob = translate(lstm_model)
    lstm_version, _n, _s, _entries = blobfmt.walk_slots(lstm_blob)
    if lstm_version != blobfmt.VERSION_V5:
        raise Unsupported(f"a fused LSTM produced a v{lstm_version} blob; sixteen references need v5")
    lstm_node = blobfmt.nodes(lstm_blob)[1]
    if lstm_node[0] != blobfmt.OP["lstm_fused"] or len(lstm_node[2]) != 15 or len(lstm_node[3]) != 1:
        raise Unsupported(f"the fused LSTM node is {lstm_node[0]} with {len(lstm_node[2])} in / "
                          f"{len(lstm_node[3])} out")
    if lstm_node[4] != (3, 2, 2, 0):
        raise Unsupported(f"the fused LSTM packed {lstm_node[4]}, expected (T, I, H) = (3, 2, 2, 0)")
    # A layer-normalised LSTM carries inputs 20..23, which this subset refuses by name.
    ln_specs = list(lstm_specs)
    ln_specs.append(("lstm_ln", [2], schema.TensorType.FLOAT32, np.zeros(2, dtype="<f4").tobytes()))
    ln_model = make_model(ln_specs,
                          [("UNIDIRECTIONAL_SEQUENCE_LSTM", lstm_inputs((20, 15)), [15], None)])
    try:
        translate(ln_model)
    except Unsupported as exc:
        if "layer-normalisation" not in str(exc):
            raise Unsupported(f"a layer-normalised LSTM was refused without naming the family: {exc}")
    else:
        raise Unsupported("a layer-normalised fused LSTM was translated into the subset that has none")

    # The six arms R13's second door found (gaps G-240), each with the assertion that matters: the
    # **packed value** in the node, not "it translated". A front end that emits the right operator
    # with the wrong packing passes the second kind of check and produces another program.
    #
    # R13 第二扇门找到的六条分支（gaps G-240），每条都断在最要紧的地方：节点里的**打包值**，而不是
    # "它翻译成功了"。产出对的算子、错的打包的前端能过第二种检查，却算出另一个程序。

    transpose_perm = np.array([0, 2, 1, 3], dtype="<i4")
    transpose_model = make_model(
        [("x", [1, 2, 3, 1], schema.TensorType.FLOAT32, None),
         ("perm", [4], schema.TensorType.INT32, transpose_perm.tobytes()),
         ("y", [1, 3, 2, 1], schema.TensorType.FLOAT32, None)],
        [("TRANSPOSE", [0, 1], [2], None)])
    if check(transpose_model):
        raise Unsupported(f"TRANSPOSE was refused: {check(transpose_model)}")
    transpose_node = blobfmt.nodes(translate(transpose_model))[1]
    want_packed = (0 & 7) | (2 << 3) | (1 << 6) | (3 << 9)
    if transpose_node[0] != blobfmt.OP["transpose"] or transpose_node[4] != (4, want_packed, 0, 0):
        raise Unsupported(f"TRANSPOSE packed {transpose_node[4]}, expected (4, {want_packed}, 0, 0)")

    concat_options = schema.ConcatenationOptionsT()
    concat_options.axis = -1
    concat_model = make_model(
        [("a", [1, 2, 2, 1], schema.TensorType.FLOAT32, None),
         ("b", [1, 2, 2, 1], schema.TensorType.FLOAT32, None),
         ("y", [1, 2, 2, 2], schema.TensorType.FLOAT32, None)],
        [("CONCATENATION", [0, 1], [2], concat_options)])
    if check(concat_model):
        raise Unsupported(f"CONCATENATION was refused: {check(concat_model)}")
    concat_node = blobfmt.nodes(translate(concat_model))[1]
    if concat_node[0] != blobfmt.OP["concat"] or concat_node[4][0] != 3:
        raise Unsupported(f"CONCATENATION with axis -1 on rank 4 packed {concat_node[4]}, expected 3")
    three_way = make_model(
        [("a", [1, 2, 2, 1], schema.TensorType.FLOAT32, None),
         ("b", [1, 2, 2, 1], schema.TensorType.FLOAT32, None),
         ("c", [1, 2, 2, 1], schema.TensorType.FLOAT32, None),
         ("y", [1, 2, 2, 3], schema.TensorType.FLOAT32, None)],
        [("CONCATENATION", [0, 1, 2], [3], concat_options)])
    # A node carries two operands, so three operands are a **chain**: two nodes, and one runtime slot
    # between them holding the first two. This used to be a refusal and the selftest asserted the
    # refusal; the detector's int8 graph is what made the chain necessary (its box decode is a
    # four-way concatenation).
    # 节点只带两个操作数，所以三个操作数是一条**链**：两个节点、中间一个运行期槽装前两个。这里
    # 原本是拒绝、而 selftest 断言那条拒绝；检测器的 int8 图让这条链变成必须的（它的框解码是四路拼接）。
    three_way_blob = translate(three_way)
    concat_nodes = [node for node in blobfmt.nodes(three_way_blob) if node[0] == blobfmt.OP["concat"]]
    if len(concat_nodes) != 2:
        raise Unsupported(f"a three-way concat became {len(concat_nodes)} node(s); the node has two "
                          "operands, so it has to be a chain of two")
    if [node[4][0] for node in concat_nodes] != [3, 3]:
        raise Unsupported(f"the chain concatenates on axes {[node[4][0] for node in concat_nodes]}, "
                          "expected [3, 3]")
    _version, _node_count, _slot_count, slots = blobfmt.walk_slots(three_way_blob)
    intermediate = [slot for slot in slots if slot["byte_len"] == 0 and slot["dims"][3] == 2]
    if len(intermediate) != 1:
        raise Unsupported(f"the chain has {len(intermediate)} slot(s) of three-quarter width, expected "
                          "exactly one: the half-built concatenation the first node writes")
    if intermediate[0]["dims"] != [1, 2, 2, 2]:
        raise Unsupported(f"the intermediate slot is {intermediate[0]['dims']}, expected [1, 2, 2, 2]")

    slice_model = make_model(
        [("x", [1, 4, 4, 1], schema.TensorType.FLOAT32, None),
         ("begin", [4], schema.TensorType.INT32, np.array([0, 1, 1, 0], dtype="<i4").tobytes()),
         ("size", [4], schema.TensorType.INT32, np.array([1, 2, -1, 1], dtype="<i4").tobytes()),
         ("y", [1, 2, 3, 1], schema.TensorType.FLOAT32, None)],
        [("SLICE", [0, 1, 2], [3], None)])
    if check(slice_model):
        raise Unsupported(f"SLICE was refused: {check(slice_model)}")
    slice_nodes = [node for node in blobfmt.nodes(translate(slice_model)) if node[0] == blobfmt.OP["slice"]]
    if [node[4] for node in slice_nodes] != [(1, 1, 3, 0), (2, 1, 4, 0)]:
        raise Unsupported(f"SLICE decomposed to {[node[4] for node in slice_nodes]}, expected "
                          "[(1, 1, 3, 0), (2, 1, 4, 0)]")

    transpose_options = schema.TransposeConvOptionsT()
    transpose_options.padding = schema.Padding.SAME
    transpose_options.strideH = 2
    transpose_options.strideW = 2
    # Operand order is TFLite's: `[output_shape, filter, input, bias]`. The shape tensor is a graph
    # **input** here rather than a constant, because the real models carry it that way -- it is
    # produced by a stack op or fed by the caller -- and the arm has to work without ever reading
    # its contents: the output tensor's own extents already say what the geometry is.
    #
    # 操作数顺序是 TFLite 的：`[输出形状, 滤波器, 输入, 偏置]`。形状张量在这里是图**输入**而不是常量，
    # 因为真实模型就是这样带的——由 stack 算子产出或由调用方喂入——而分支必须在完全不读它内容的情况下
    # 工作：输出张量自己的尺寸已经说明了几何。
    transpose_model = make_model(
        [("x", [1, 3, 4, 2], schema.TensorType.FLOAT32, None),
         ("shape", [4], schema.TensorType.INT32, None),
         ("w", [3, 3, 3, 2], schema.TensorType.FLOAT32, None),
         ("b", [3], schema.TensorType.FLOAT32, None),
         ("y", [1, 5, 7, 3], schema.TensorType.FLOAT32, None)],
        [("TRANSPOSE_CONV", [1, 2, 0, 3], [4], transpose_options)])
    if check(transpose_model):
        raise Unsupported(f"TRANSPOSE_CONV was refused: {check(transpose_model)}")
    transpose_blob = translate(transpose_model)
    transpose_nodes = blobfmt.nodes(transpose_blob)
    if [node[0] for node in transpose_nodes] != [blobfmt.OP["input"],
                                                 blobfmt.OP["transpose_conv"]]:
        raise Unsupported(f"TRANSPOSE_CONV emitted {[node[0] for node in transpose_nodes]}, "
                          "expected an input node and its own")
    # 3x3 kernel, stride 2, and an extent that leaves one pixel of padding on each side:
    # `(3 - 1) * 2 + 3 - 5 = 2` rows of padding, split a row on each side.
    #
    # 3×3 核、步长 2，以及一个恰好留下每侧一像素填充的尺寸：`(3 - 1) * 2 + 3 - 5 = 2` 行填充，
    # 上下各一行。
    if transpose_nodes[1][4] != ((3 << 16) | 3, (2 << 16) | 2, (1 << 16) | 1, (1 << 16) | 1):
        raise Unsupported(f"TRANSPOSE_CONV packed {transpose_nodes[1][4]}")
    _version, _nodes, _slots, transpose_slots = blobfmt.walk_slots(transpose_blob)
    if any(slot["name"] == "shape" for slot in transpose_slots):
        raise Unsupported("TRANSPOSE_CONV declared its output_shape operand as a slot; that slot "
                          "has no writer and reads as a graph input")

    pool_options = schema.Pool2DOptionsT()
    pool_options.filterHeight = 2
    pool_options.filterWidth = 2
    pool_options.strideH = 2
    pool_options.strideW = 2
    pool_options.padding = schema.Padding.SAME
    pool_model = make_model(
        [("x", [1, 4, 4, 1], schema.TensorType.FLOAT32, None),
         ("y", [1, 2, 2, 1], schema.TensorType.FLOAT32, None)],
        [("MAX_POOL_2D", [0], [1], pool_options)])
    if check(pool_model):
        raise Unsupported(f"MAX_POOL_2D was refused: {check(pool_model)}")
    pool_node = blobfmt.nodes(translate(pool_model))[1]
    if pool_node[0] != blobfmt.OP["max_pool2d"] or pool_node[4] != (2, 2, 0, 0):
        raise Unsupported(f"MAX_POOL_2D packed {pool_node[4]}, expected (2, 2, 0, 0)")
    if [node[0] for node in blobfmt.nodes(translate(pool_model))] != [blobfmt.OP["input"],
                                                                     blobfmt.OP["max_pool2d"]]:
        raise Unsupported("MAX_POOL_2D emitted more than its own node")
    uneven_pool = schema.Pool2DOptionsT()
    uneven_pool.filterHeight = 3
    uneven_pool.filterWidth = 3
    uneven_pool.strideH = 2
    uneven_pool.strideW = 2
    uneven_pool.padding = schema.Padding.SAME
    uneven_model = make_model(
        [("x", [1, 4, 4, 1], schema.TensorType.FLOAT32, None),
         ("y", [1, 2, 2, 1], schema.TensorType.FLOAT32, None)],
        [("MAX_POOL_2D", [0], [1], uneven_pool)])
    try:
        translate(uneven_model)
    except Unsupported as exc:
        if "uneven" not in str(exc):
            raise Unsupported(f"an asymmetric SAME pool was refused without saying why: {exc}")
    else:
        raise Unsupported("a pool needing an uneven pad was translated into one symmetric value")

    mean_options = schema.ReducerOptionsT()
    mean_options.keepDims = True
    mean_model = make_model(
        [("x", [1, 4, 4, 1], schema.TensorType.FLOAT32, None),
         ("axes", [2], schema.TensorType.INT32, np.array([1, 2], dtype="<i4").tobytes()),
         ("y", [1, 1, 1, 1], schema.TensorType.FLOAT32, None)],
        [("MEAN", [0, 1], [2], mean_options)])
    if check(mean_model):
        raise Unsupported(f"MEAN over [1, 2] was refused: {check(mean_model)}")
    if blobfmt.nodes(translate(mean_model))[1][0] != blobfmt.OP["mean_hw"]:
        raise Unsupported("MEAN over [1, 2] did not become `mean_hw`")
    wrong_axes = make_model(
        [("x", [1, 4, 4, 1], schema.TensorType.FLOAT32, None),
         ("axes", [1], schema.TensorType.INT32, np.array([1], dtype="<i4").tobytes()),
         ("y", [1, 1, 4, 1], schema.TensorType.FLOAT32, None)],
        [("MEAN", [0, 1], [2], mean_options)])
    try:
        translate(wrong_axes)
    except Unsupported as exc:
        if "axes" not in str(exc):
            raise Unsupported(f"MEAN over other axes was refused without naming them: {exc}")
    else:
        raise Unsupported("MEAN over [1] was translated by an operator that reduces 1 and 2")

    resize_options = schema.ResizeNearestNeighborOptionsT()
    resize_options.alignCorners = False
    resize_options.halfPixelCenters = False
    resize_model = make_model(
        [("x", [1, 2, 2, 1], schema.TensorType.FLOAT32, None),
         ("size", [2], schema.TensorType.INT32, np.array([4, 4], dtype="<i4").tobytes()),
         ("y", [1, 4, 4, 1], schema.TensorType.FLOAT32, None)],
        [("RESIZE_NEAREST_NEIGHBOR", [0, 1], [2], resize_options)])
    if check(resize_model):
        raise Unsupported(f"RESIZE_NEAREST_NEIGHBOR was refused: {check(resize_model)}")
    resize_node = blobfmt.nodes(translate(resize_model))[1]
    want_resize = 1 | (4 << 8) | (4 << 16) | (1 << 24)
    if resize_node[0] != blobfmt.OP["resize"] or resize_node[4] != (0, want_resize, 0, 0):
        raise Unsupported(f"RESIZE packed {resize_node[4]}, expected (0, {want_resize}, 0, 0)")
    half_pixel_resize = schema.ResizeNearestNeighborOptionsT()
    half_pixel_resize.halfPixelCenters = True
    shifted_model = make_model(
        [("x", [1, 2, 2, 1], schema.TensorType.FLOAT32, None),
         ("size", [2], schema.TensorType.INT32, np.array([4, 4], dtype="<i4").tobytes()),
         ("y", [1, 4, 4, 1], schema.TensorType.FLOAT32, None)],
        [("RESIZE_NEAREST_NEIGHBOR", [0, 1], [2], half_pixel_resize)])
    try:
        translate(shifted_model)
    except Unsupported as exc:
        if "half_pixel_centers" not in str(exc):
            raise Unsupported(f"a half-pixel resize was refused without naming it: {exc}")
    else:
        raise Unsupported("a half-pixel resize was translated into the asymmetric index rule")

    # `RELU` folds into its producer rather than becoming a node, so what is asserted is that the
    # **producer** gained the activation and now writes the relu's output slot.
    # `RELU` 折进产出节点而不是自成节点，所以断言的是**产出节点**拿到了激活、并且改写成 relu 的输出槽。
    relu_model = make_model(
        [("x", [1, 4], schema.TensorType.FLOAT32, None),
         ("w", [2, 4], schema.TensorType.FLOAT32, np.zeros(8, dtype="<f4").tobytes()),
         ("y", [1, 2], schema.TensorType.FLOAT32, None)],
        [("FULLY_CONNECTED", [0, 1], [2], schema.FullyConnectedOptionsT()),
         ("RELU", [2], [3], None)])
    relu_model.subgraphs[0].tensors.append(schema.TensorT())
    relu_model.subgraphs[0].tensors[-1].name = "z"
    relu_model.subgraphs[0].tensors[-1].shape = [1, 2]
    relu_model.subgraphs[0].tensors[-1].type = schema.TensorType.FLOAT32
    relu_model.subgraphs[0].tensors[-1].buffer = 0
    relu_model.subgraphs[0].outputs = [3]
    if check(relu_model):
        raise Unsupported(f"a folded RELU was refused: {check(relu_model)}")
    folded = blobfmt.nodes(translate(relu_model))
    if [node[0] for node in folded] != [blobfmt.OP["input"], blobfmt.OP["fc"]]:
        raise Unsupported(f"RELU did not fold away: {[node[0] for node in folded]}")
    if folded[1][1] != 1:
        raise Unsupported(f"the producer's activation byte is {folded[1][1]}, expected 1")

    # A dilated convolution is expressible now that the blob has v6's two dilation words. Check
    # both the chosen version and the bytes, because accepting dilation and then writing (1, 1)
    # would still execute -- just with the wrong window.
    # 扩张卷积现在可由 blob v6 的两个 dilation 字表达。版本与字节都要查：接受扩张却在写
    # (1, 1) 的图照样能跑，只是窗口错了。
    dil_options = schema.Conv2DOptionsT()
    dil_options.padding = schema.Padding.VALID
    dil_options.strideH = 1
    dil_options.strideW = 1
    dil_options.dilationHFactor = 2
    dil_options.dilationWFactor = 2
    dil_options.fusedActivationFunction = schema.ActivationFunctionType.NONE
    dil_model = make_model(
        [("x", [1, 5, 5, 1], schema.TensorType.FLOAT32, None),
         ("w", [1, 3, 3, 1], schema.TensorType.FLOAT32, np.arange(9, dtype="<f4").tobytes()),
         ("y", [1, 1, 1, 1], schema.TensorType.FLOAT32, None)],
        [("CONV_2D", [0, 1], [2], dil_options)])
    if check(dil_model):
        raise Unsupported(f"a dilated CONV_2D was refused: {check(dil_model)}")
    dil_blob = translate(dil_model)
    dil_version, _dil_nodes, _dil_slots, _dil_entries = blobfmt.walk_slots(dil_blob)
    if dil_version != blobfmt.VERSION_V6:
        raise Unsupported(f"a dilated convolution produced v{dil_version}; v6 carries dilation")
    dil_node_index = 1
    dil_at = (blobfmt.HEADER_SIZE + (blobfmt.NODE_SIZE_BY_VERSION[dil_version] * dil_node_index) +
              4 + (blobfmt.REF_MAX_V5 * 4) + 16)
    dil_pair = struct.unpack_from("<2I", dil_blob, dil_at)
    if dil_pair != (2, 2):
        raise Unsupported(f"the dilated conv record carries {dil_pair}, expected (2, 2)")

    # Multi-subgraph models used to pass `check()` over every subgraph while `translate()` read
    # only subgraph 0. Refuse them with a named reason instead of silently dropping the rest.
    # 多子图模型过去让 `check()` 检查全部子图、`translate()` 只读第 0 个。现在按名拒绝，绝不静默
    # 丢弃其余子图。
    multi = make_model(
        [("x", [1, 2], schema.TensorType.FLOAT32, None),
         ("y", [1, 2], schema.TensorType.FLOAT32, None)],
        [("SOFTMAX", [0], [1], schema.SoftmaxOptionsT())])
    multi.subgraphs.append(multi.subgraphs[0])
    multi_problems = check(multi)
    if not any("subgraphs" in reason for _name, reason in multi_problems):
        raise Unsupported(f"a multi-subgraph model was not named: {multi_problems}")
    try:
        translate(multi)
    except Unsupported as exc:
        if "subgraphs" not in str(exc):
            raise Unsupported(f"multi-subgraph refusal did not name subgraphs: {exc}")
    else:
        raise Unsupported("a multi-subgraph model was translated by dropping its other subgraphs")

    return blob


def skip_reason():
    """Why this host cannot run the selftest, or `None` when it can.

    Two prerequisites are outside the repository, and neither is a defect: numpy (the fixture
    builder and the layout conversions need it) and the TFLite schema, which is a generated file
    from the referential repo under `workspace/` -- gitignored on purpose, so a **clean clone has
    no copy of it**. A check that cannot run has to say so and be skipped, which is what INV-6
    asks of every step that depends on `workspace/`.

    This was learned the loud way: the CI hook ran this file unconditionally, `workspace/` does not
    exist on a fresh checkout, and every push from the one that wired it in went red -- on the
    first `import numpy`, which only looked like the cause.

    本机为什么跑不了 selftest；能跑时返回 `None`。两个前提都在仓库之外，而且都不是缺陷：numpy
    （夹具构造与布局转换要用）与 TFLite 的 schema——它是参考仓里的生成文件、住在 `workspace/` 下，
    而那里**故意**被 gitignore，所以**干净 clone 没有它的副本**。跑不了的检查必须说出来并被跳过，
    这正是 INV-6 对每一个依赖 `workspace/` 的步骤的要求。

    这一课是撞出来的：CI 钩子无条件地跑本文件，而全新 checkout 没有 `workspace/`，于是从把它接进
    钩子的那次提交起，每次 push 都红——红在第一个 `import numpy` 上，那只是看起来像原因。
    """
    reasons = []
    try:
        import numpy  # noqa: F401  (probe only: the import is what may fail)
    except ModuleNotFoundError as missing:
        reasons.append(f"numpy is not installed here ({missing.name})")
    schema = VENDOR / "python" / "schema_py_generated.py"
    if not schema.is_file():
        reasons.append(f"the TFLite schema is absent ({schema.relative_to(ROOT)}, which is "
                       "gitignored); restore workspace/referential_repos/tflite-micro to run the "
                       "selftest")
    else:
        # The schema is a generated module with its own dependency (`flatbuffers`), so "the file is
        # there" is not the same as "it can be imported" -- and a skip that names the file while the
        # import fails is the same false green this probe exists to prevent.
        # schema 是生成模块、有自己的依赖（`flatbuffers`），所以"文件在"不等于"能导入"——而点名了
        # 文件、导入却失败，正是这个探测本来要防的那种假绿。
        try:
            import schema_py_generated  # noqa: F401  (probe only)
        except ModuleNotFoundError as missing:
            reasons.append(f"the TFLite schema cannot be imported ({missing.name})")
    return "; ".join(reasons) if reasons else None


if __name__ == "__main__":
    reason = skip_reason()
    if reason is not None:
        print(f"[tflite_subset] selftest SKIPPED: {reason}")
        raise SystemExit(0)
    print(f"[tflite_subset] selftest: {len(selftest())} B")
