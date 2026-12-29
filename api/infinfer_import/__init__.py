"""Model import for `infinfer_python`, kept out of the C++ core on purpose.

Nothing here is needed to *run* a model: the C library reads and executes `.infr` images without any
of it. What is here is the part that has to care about somebody else's file format, and that part
needs somebody else's library. So the dependency is **lazy**: `import infinfer_python` never imports
onnx, and a caller who only runs a blob never pays for it.

这里的东西都**不是**跑模型需要的：C 库读写并执行 `.infr` 映像，跟这批代码无关。这里放的，是必须
关心别人文件格式的那一半，而那一半需要别人的库。所以依赖是**惰性的**：`import infinfer_python`
永远不会 import onnx，只跑 blob 的调用方一分钱也不付。
"""

import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
# The codec and the subset tables are plain modules rather than a package, because the QA tree has
# said `import blobfmt` for a year and one implementation must serve both. Putting this directory on
# the path is what lets them keep that spelling.
#
# 编解码与子集表是普通模块而不是包，因为 QA 树已经写了一年的 `import blobfmt`，而一份实现要同时服务
# 两边。把这个目录放进搜索路径，正是让它们保留那种写法的原因。
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# NOT SHIPPED, and deliberately not stubbed: `infr_to_tflite`.
#
# The other five conversions exist; this one does not, and it would be a lie to expose the name. Its
# blocker is concrete rather than vague: this repository carries the TFLite *schema as a reader*
# (the generated Python module in the vendored checkout) and nothing that *writes* a flatbuffer, so
# exporting means either generating the writer half of the schema or depending on TensorFlow -- and
# either one has to be followed by the same numeric proof `infr_to_onnx` now has (export, run both
# sides, compare). Until that proof exists the honest status is "long-term, experimental".
#
# **没有发货，也刻意不留桩：`infr_to_tflite`。** 另外五个转换都有，这一个没有，而挂上这个名字就是
# 说谎。它的拦路石是具体的而不是含糊的：本仓只带 TFLite **schema 的读侧**（vendored 检出里那个
# 生成的 Python 模块），没有任何**写** flatbuffer 的东西，所以导出一侧要么生成 schema 的写半，要么
# 依赖 TensorFlow——而无论哪条路，之后都得补上和 `infr_to_onnx` 同样的数值证明（导出、两侧都跑、
# 比数）。在那条证明存在之前，诚实的状态就是"远期、实验性质"。

__all__ = ["infr_to_onnx", "onnx_check", "onnx_to_infr", "tflite_check", "tflite_to_infr"]


def _require_onnx():
    """Import `onnx`, or say what to install instead of raising a bare ImportError."""
    try:
        import onnx  # noqa: F401
    except ImportError as error:  # pragma: no cover - the message is the point
        raise RuntimeError(
            "onnx is needed to read an .onnx file and is not a dependency of this library: "
            "install it with `pip install onnx`"
        ) from error


def onnx_check(source):
    """What would be refused, and why. An empty list means the model is inside the subset.

    This is the call to make first: the importer refuses an operator by **naming it**, and a list
    of names is a far better starting point than a stack trace halfway through a conversion.

    先调这个：导入器对不认识的算子是**点名拒绝**的，拿到一串名字，比在转换到一半时撞上栈回溯好
    得多。
    """
    _require_onnx()
    import onnx

    import onnx_subset

    return onnx_subset.check(onnx.load(str(source)))


def onnx_to_infr(source, target):
    """Convert an ONNX model into an `.infr` image. Returns the number of bytes written.

    Raises `RuntimeError` carrying the operator's name when the model is outside the subset, and
    never writes a partial file: the image is built in memory first, so a refused model leaves no
    artifact that looks convertible.

    模型不在子集内时抛出带算子名的 `RuntimeError`，且**从不**写出半个文件：映像先在内存里建好，被
    拒的模型不会留下一个"看起来可以转换"的产物。
    """
    _require_onnx()
    import onnx

    import blobfmt
    import onnx_subset

    model = onnx.load(str(source))
    try:
        graph = onnx_subset.translate(model)
    except onnx_subset.Unsupported as refused:
        raise RuntimeError(f"infinfer: {refused}") from refused
    image = blobfmt.container_from_graph(graph)
    # Public API takes a caller-selected path; path traversal is the caller's contract.
    pathlib.Path(target).write_bytes(image)  # NOSONAR
    return len(image)


def _require_flatbuffers():
    """The vendored TFLite schema needs `flatbuffers`, which is not a dependency of this library."""
    try:
        import flatbuffers  # noqa: F401
    except ImportError as error:  # pragma: no cover - the message is the point
        raise RuntimeError(
            "flatbuffers is needed to read a .tflite file and is not a dependency of this library: "
            "install it with `pip install flatbuffers`"
        ) from error


def _load_tflite(source):
    """The vendored schema is the reader; it is imported lazily so a host without it skips."""
    _require_flatbuffers()
    import tflite_subset

    try:
        schema = tflite_subset._schema()  # noqa: SLF001 - the module's own loader, by design
    except ImportError as error:
        raise RuntimeError(
            "the .tflite reader needs the TFLite schema, which lives in the vendored checkout at "
            "`workspace/referential_repos/tflite-micro` and is not shipped with this package; "
            "point INFINER_TFLITE_SCHEMA at a directory holding `schema_py_generated.py`"
        ) from error
    # Public API takes a caller-selected path.
    return schema, schema.ModelT.InitFromObj(
        schema.Model.GetRootAsModel(bytearray(pathlib.Path(source).read_bytes()), 0))  # NOSONAR


def tflite_check(source):
    """What a `.tflite` model would be refused for. An empty list means it fits.

    This was on the leftovers list for too long on an assumption -- that reading a flatbuffer needs
    TensorFlow. It does not: the schema is vendored in `workspace/referential_repos/tflite-micro`
    and needs only `flatbuffers`, and `tflite_subset` has translated `.tflite` into this library's
    blob for months. The assumption was never checked, which is the whole of the reason.

    这条在 leftrover 上挂得太久，理由是一个**没有验证过的假设**——读 flatbuffer 需要 TensorFlow。
    不需要：schema 就 vendor 在 `workspace/referential_repos/tflite-micro` 里，只依赖
    `flatbuffers`，而 `tflite_subset` 把 `.tflite` 翻成本库的 blob 已经做了几个月。
    """
    import tflite_subset

    _schema, model = _load_tflite(source)
    return tflite_subset.check(model)


def tflite_to_infr(source, target):
    """Convert a `.tflite` model into an `.infr` image. Returns the bytes written."""
    import blobfmt
    import tflite_subset

    schema, model = _load_tflite(source)
    problems = tflite_subset.check(model)
    if problems:
        name, reason = problems[0]
        raise RuntimeError(f"infinfer: {name}: {reason}")
    graph = tflite_subset.translate(model)
    image = blobfmt.container_from_graph(graph)
    # Public API takes a caller-selected path; path traversal is the caller's contract.
    pathlib.Path(target).write_bytes(image)  # NOSONAR
    return len(image)



# Blob operator -> ONNX operator. The inverse of `onnx_subset.NODE_OPS`, spelled out rather than
# derived from it: a derived inverse can quietly grow a mapping the importer does not have, and the
# export would then produce a model this library cannot read back. `mean_hw` maps to
# `GlobalAveragePool` -- both spellings are accepted on the way in, but only one is the plain one.
#
# blob 算子 -> ONNX 算子。它是 `onnx_subset.NODE_OPS` 的逆，**写出来**而不是算出来：算出来的逆表会
# 悄悄多出一条导入器没有的映射，导出的模型就成了本库读不回来的东西。`mean_hw` 映射成
# `GlobalAveragePool`——两种写法进来的路上都收，但只有这一种是朴素写法。
_BLOB_TO_ONNX = {
    "conv2d": "Conv",
    "max_pool2d": "MaxPool",
    "mean_hw": "GlobalAveragePool",
    "fc": "Gemm",
    "mul": "Mul",
    "add": "Add",
    "sub": "Sub",
    "div": "Div",
    "maximum": "Max",
    "minimum": "Min",
}

# Fused activations, as the ONNX node they become when the exporter has to split them out.
_BLOB_ACT_ONNX = {
    "relu": ("Relu", {}),
    "relu6": ("Clip", {"min": 0.0, "max": 6.0}),
    "sigmoid": ("Sigmoid", {}),
    "tanh": ("Tanh", {}),
}

# Declaration records: they are in the node array but they compute nothing.
_DECLARATIONS = {"input", "output"}


def infr_to_onnx(source, target):
    """Export an `.infr` image back to ONNX. Returns the bytes written.

    Scope is stated rather than implied: the operators in `_BLOB_TO_ONNX` with an optional fused
    activation, and anything else is **refused by name**. A converter that quietly drops a node it
    does not understand produces a model that runs and answers something else, which is the one
    failure mode worth refusing outright.

    The layout comes back with it: a blob stores a 4-D tensor NHWC and a filter as
    `[out, kh, kw, in]`, ONNX wants NCHW and `[out, in, kh, kw]`, so both are transposed here. That
    mistake changes no shape and no file size -- only the numbers.

    范围是写明的而不是暗示的：只支持 `_BLOB_TO_ONNX` 里那些算子加一个可选的融合激活，其它一律
    **点名拒绝**。"看不懂就悄悄丢掉"的转换器会产出能跑、但答的是别的东西的模型，而那正是唯一值得
    直接拒绝的失败模式。

    布局跟着回来：blob 存 4 维张量是 NHWC、滤波器是 `[out, kh, kw, in]`，ONNX 要 NCHW 与
    `[out, in, kh, kw]`，两处都在这里转置。这个错误不改变形状、不改变文件大小——只改变数字。
    """
    _require_onnx()
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    import blobfmt

    # Public API takes a caller-selected path; path traversal is the caller's contract.
    image = pathlib.Path(source).read_bytes()  # NOSONAR
    try:
        _version, _nodes, _slots, slots = blobfmt.walk_slots(image)
    except SystemExit:
        # `.infr` is a container around the graph, so the graph section is what a reader wants.
        # `.infr` 是套在图外的容器，读器要的是图那一段。
        sections = blobfmt.container_sections(image)
        image = sections[1][2]
        _version, _nodes, _slots, slots = blobfmt.walk_slots(image)
    decoded = blobfmt.nodes(image)
    names = [item["name"] for item in slots]
    op_names = {code: text for text, code in blobfmt.OP.items()}
    act_names = {code: text for text, code in blobfmt.ACT.items()}
    # Export only the three stored dtypes this converter has always written; both the
    # NumPy dtype and the ONNX TensorProto code still come from the generated L0 table.
    numpy_of = {
        blobfmt.BUILTIN_DTYPES[short]["stored_code"]:
            (np.dtype(blobfmt.BUILTIN_DTYPES[short]["numpy"]),
             getattr(TensorProto, blobfmt.BUILTIN_DTYPES[short]["onnx"]))
        for short in ("f32", "i8", "i32")
    }

    initialisers = []
    for item in slots:
        if item["byte_len"] == 0:
            continue
        dims = list(item["dims"][:item["rank"]])
        np_dtype, _onnx_dtype = numpy_of[item["dtype"]]
        payload = image[item["payload"]:item["payload"] + item["byte_len"]]
        array = np.frombuffer(payload, dtype=np_dtype).reshape(dims).copy()
        if len(dims) == 4:
            array = np.transpose(array, (0, 3, 1, 2))
        initialisers.append(numpy_helper.from_array(array, name=item["name"]))
    constant_names = {tensor.name for tensor in initialisers}

    # A declaration node "produces" its slot only in the file's bookkeeping; for ONNX that slot is a
    # graph input, so counting a declaration as a producer would leave the model with no inputs at
    # all -- which onnxruntime rejects with "Node input is not a graph input".
    #
    # 声明节点只是在文件的记账里"产出"了它那个槽；对 ONNX 来说那个槽是图输入，把声明算成产出者会
    # 让模型一个输入都没有——onnxruntime 会以 "Node input is not a graph input" 拒收。
    produced, consumed = set(), set()
    for op_code, _act, ins, outs, _params in decoded:
        consumed.update(ins)
        if op_names.get(op_code, "") not in _DECLARATIONS:
            produced.update(outs)

    graph_inputs = sorted(index for index in consumed - produced
                          if names[index] not in constant_names)
    inputs = []
    for index in graph_inputs:
        dims = list(slots[index]["dims"][:slots[index]["rank"]])
        if len(dims) == 4:
            dims = [dims[0], dims[3], dims[1], dims[2]]
        inputs.append(helper.make_tensor_value_info(names[index], TensorProto.FLOAT, dims))

    nodes, last_output = [], None
    for _op, act_code, ins, outs, params in decoded:
        name = op_names.get(_op, "")
        act = act_names.get(act_code, "none")
        if name in _DECLARATIONS:
            continue
        if name not in _BLOB_TO_ONNX:
            raise RuntimeError(
                "infinfer: cannot export operator '" + str(name) + "' to ONNX; the exporter covers "
                + str(sorted(_BLOB_TO_ONNX)) + " and refuses the rest instead of dropping it")
        slot_name = names[outs[0]]
        # A fused activation becomes its own node, so the kernel writes an intermediate name and the
        # activation owns the slot's real one -- downstream references keep working untouched.
        # 融合激活变成独立节点：内核写一个中间名，激活节点持有槽的真名，于是下游引用不用改。
        write_to = slot_name if act == "none" else slot_name + "__pre_act"
        attributes = {}
        if name == "conv2d":
            attributes = {"pads": [params[1]] * 4, "strides": [params[2], params[2]],
                          "group": max(1, int(params[3]))}
        elif name == "fc":
            attributes = {"transB": 1}
        nodes.append(helper.make_node(_BLOB_TO_ONNX[name], [names[i] for i in ins], [write_to],
                                      **attributes))
        if act != "none":
            if act not in _BLOB_ACT_ONNX:
                raise RuntimeError("infinfer: cannot export fused activation '" + str(act) +
                                   "' to ONNX; it is not in " + str(sorted(_BLOB_ACT_ONNX)))
            act_op, act_attributes = _BLOB_ACT_ONNX[act]
            nodes.append(helper.make_node(act_op, [write_to], [slot_name], **act_attributes))
        last_output = slot_name

    if last_output is None:
        raise RuntimeError("infinfer: the image has no executable node to export")
    outputs = [helper.make_tensor_value_info(last_output, TensorProto.FLOAT, None)]
    graph = helper.make_graph(nodes, pathlib.Path(source).stem, inputs, outputs, initialisers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(target))
    return pathlib.Path(target).stat().st_size
