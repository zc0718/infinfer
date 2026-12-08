#!/usr/bin/env python3
"""Audit a `.tflite` model against the operator subset this library implements.

Why this exists, and why it runs before any code is written: a graph one op outside the
subset does not fail at import, it fails as a wrong number several layers later. So the
first question about a candidate case is "which operators does this model actually use,
and do we have all of them" -- and the answer has to come from the model file, not from
what the model is supposed to contain.

The model is read with the schema module that ships inside
`workspace/referential_repos/tflite-micro/tensorflow/lite/micro/python/`
(`schema_py_generated.py`, generated from that repository's own `schema.fbs`), so nothing
here vendors a copy of the format. The operator vocabulary it prints is compared against
`src/kernel/matrix.yml` -- the same file the rest of the toolchain treats as the single
list of legal operations -- rather than against a second list kept in this script.

审计一个 `.tflite` 模型是否落在本库实现的算子子集内。**先量后写**的理由：一个落在子集之外的算子
不会在导入时报错，而是在几层之后变成一个错数。所以候选案例的第一个问题是"这个模型**实际**用了
哪些算子、我们有没有"——答案必须来自模型文件，而不是"这个模型应该包含什么"。

读取用的是 `workspace/referential_repos/tflite-micro/.../python/schema_py_generated.py`
（由那个仓库自己的 `schema.fbs` 生成），因此本脚本不复制任何格式定义；打印出来的算子表与
`src/kernel/matrix.yml` 对照——与工具链其余部分把矩阵当作唯一合法算子清单的做法一致，而不是
在脚本里再维护第二份清单。

Usage::

    python3 .github/project/qa/prep/tflite_subset_audit.py <model.tflite> [...]
"""

import pathlib
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve()
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
SCHEMA_DIR = ROOT / "workspace/referential_repos/tflite-micro/tensorflow/lite/micro/python"
MATRIX = ROOT / "src/kernel/matrix.yml"

# TFLite's builtin operator names are the vendored schema's own vocabulary; the mapping to
# *our* names happens below, in one place, because a rename is a decision and it should be
# visible rather than scattered through the comparison.
#
# TFLite 的内置算子名来自那份 schema 的词汇；到**我们**名字的映射集中在下面一处，因为"改名"是
# 个决定，应该看得见，而不是散落在比较逻辑里。
OUR_NAMES = {
    "CONV_2D": "conv2d",
    "DEPTHWISE_CONV_2D": "dwconv2d",
    "FULLY_CONNECTED": "fc",
    "AVERAGE_POOL_2D": "mean",
    "MAX_POOL_2D": "max_pool2d",
    "SOFTMAX": "softmax",
    # Names the library already ships under a different spelling. Missing these made the tool
    # under-report coverage on its first run: it called QUANTIZE, DEQUANTIZE, LOGISTIC and MEAN
    # "missing" while the matrix carries `quantize`, `dequantize`, `sigmoid` and `mean`. A coverage
    # tool that is wrong in the pessimistic direction is as misleading as one that is wrong in the
    # optimistic one -- it would have sent the next batch to rebuild operators that exist.
    #
    # 本库已经以另一个名字提供的算子。漏掉这些会让工具在第一次运行时就**低估**覆盖率：它把
    # QUANTIZE/DEQUANTIZE/LOGISTIC/MEAN 报成缺失，而矩阵里就有 `quantize`/`dequantize`/`sigmoid`/
    # `mean`。**偏悲观**的覆盖率工具与偏乐观的一样有害——它会让下一批去重造已经存在的算子。
    "QUANTIZE": "quantize",
    "DEQUANTIZE": "dequantize",
    "LOGISTIC": "sigmoid",
    "MEAN": "mean",
    "RESHAPE": (),
    # An **empty tuple** on purpose: `RESHAPE` is a pass-through, so the importer elides it and no blob
    # ever contains a node for it. Mapping it to a matrix row called `reshape` counted every model
    # that reshapes as blocked on an operator nobody emits -- a measurement artefact that reads like
    # a capability gap, and the same class of mistake as the missing `STRIDED_SLICE` entry (G-470).
    # "Requires none of ours" needs a spelling; this is it.
    #
    # **空元组**是故意的：`RESHAPE` 是直穿，导入器把它消掉，任何 blob 里都不会有它的节点。把它映射
    # 到一个叫 `reshape` 的矩阵行，会让每个做了 reshape 的模型被记成"被一个没人发出的算子挡住"——
    # 一个读起来像能力缺口的度量假象，与漏掉 `STRIDED_SLICE` 条目（G-470）同一类错误。
    # "不需要我们的任何算子"需要一个写法；这就是那个写法。
    "ADD": "add",
    "MUL": "mul",
    "TRANSPOSE": "transpose",
    "CONCATENATION": "concat",
    "SLICE": "slice",
    # The blob calls this operator `transpose_conv` (`tflite_subset.BUILTINS`), and the matrix had no
    # row for it at all until the row was added -- so the fallback `op.lower()` happened to produce
    # the right name, which is exactly why nobody noticed the mapping was missing. Written down now
    # so the name comes from the table rather than from a coincidence.
    #
    # blob 把这个算子叫 `transpose_conv`（`tflite_subset.BUILTINS`），而矩阵在补上那一行之前根本
    # 没有它的行——于是回退 `op.lower()` 恰好产出了正确的名字，这也正是没人注意到映射缺失的原因。
    # 现在写下来，让名字来自表而不是来自一次巧合。
    "TRANSPOSE_CONV": "transpose_conv",
    # The blob op has **its own name**, `lstm_fused`, and the matrix records the capability under that
    # name. The fallback `op.lower()` produced `unidirectional_sequence_lstm`, which is not a matrix
    # row -- so the census reported a name nobody could look up, the same shape of mistake the
    # TRANSPOSE_CONV entry above records. Written here so the name comes from the table.
    #
    # blob 里的算子有**自己的名字** `lstm_fused`，矩阵也按那个名字记录这份能力。回退
    # `op.lower()` 产出的是 `unidirectional_sequence_lstm`，而那不是矩阵里的行——于是普查报出一个
    # 谁都查不到的名字，与上面 TRANSPOSE_CONV 那条记录的同一类错。写在这里，让名字来自表。
    "UNIDIRECTIONAL_SEQUENCE_LSTM": "lstm_fused",
    # A **tuple**: this operator is lowered into these, so it stands for all of them. Mapping it to
    # one of them would credit a model with an operator it never uses while hiding the one it does.
    #
    # 一个**元组**：这个算子被降级成它们，所以它代表它们全体。只映射到其中一个，会让模型凭空多出一个
    # 它没用过的算子，同时把它真正用的那个藏起来。
    "LEAKY_RELU": ("maximum", "mul"),
    # `STRIDED_SLICE` was missing from this table while `tflite_subset` had been translating it (its
    # own branch, one single-axis `slice` node per axis) and the matrix's `slice` row had been
    # claiming it. The census therefore fell back to `op.lower()` and reported `strided_slice` as an
    # operator "no graph node can dispatch" -- a name that is not a matrix row at all. A fallback
    # that invents a vocabulary entry reads exactly like a measured gap, which is why this table has
    # to cover every op the importer handles.
    #
    # `tflite_subset` 早就在翻译 `STRIDED_SLICE`（它自己有分支，每条轴一个单轴 `slice` 节点），矩阵的
    # `slice` 行也一直声明着它，而这张表里缺了这一项。于是普查回退到 `op.lower()`，把
    # `strided_slice` 报成一个"没有图节点能派发"的算子——而那个名字根本不是矩阵里的一行。一个会凭空
    # 造出词汇条目的回退读起来与量出来的缺口一模一样，所以这张表必须覆盖导入器处理的每一个算子。
    "STRIDED_SLICE": "slice",
    "RESIZE_BILINEAR": "resize",
}


def load_schema():
    """Import the vendored generated schema without installing anything."""
    if not (SCHEMA_DIR / "schema_py_generated.py").is_file():
        raise SystemExit(f"tflite: the generated schema is missing from {SCHEMA_DIR}")
    sys.path.insert(0, str(SCHEMA_DIR))
    import schema_py_generated  # noqa: E402  (path has to be set first)

    return schema_py_generated


def our_vocabulary():
    """What this library claims to run: the matrix's kernels plus its composed operators."""
    try:
        import yaml
    except ImportError:
        raise SystemExit("tflite: PyYAML is required to read the matrix")
    data = yaml.safe_load(MATRIX.read_text(encoding="utf-8"))
    return set(data.get("kernels") or {}) | set(data.get("composed") or {})


def enum_names(enum_class):
    """`{int -> name}` for a generated flatbuffers enum class."""
    return {value: name for name, value in vars(enum_class).items() if isinstance(value, int)}


def audit(model_path, schema, ours):
    payload = bytearray(pathlib.Path(model_path).read_bytes())
    model = schema.Model.GetRootAsModel(payload, 0)
    ops = enum_names(schema.BuiltinOperator)
    dtypes = enum_names(schema.TensorType)
    graph = model.Subgraphs(0)
    histogram = Counter()
    versions = {}
    for index in range(graph.OperatorsLength()):
        operator = graph.Operators(index)
        code = model.OperatorCodes(operator.OpcodeIndex())
        # `builtin_code` is the modern field, `deprecated_builtin_code` the one older
        # exporters still fill; a model with either has to be read, and reading only the
        # modern one shows every op as ADD -- which is what happened on the first try.
        #
        # `builtin_code` 是新字段，`deprecated_builtin_code` 是旧导出器仍在填的那个；两种都得读，
        # 只读新字段会把每个算子都显示成 ADD——第一次尝试就是这个结果。
        raw = code.BuiltinCode() or code.DeprecatedBuiltinCode()
        name = ops.get(raw, f"<{raw}>")
        histogram[name] += 1
        versions[name] = code.Version()
    types = Counter(dtypes.get(graph.Tensors(i).Type(), "?") for i in range(graph.TensorsLength()))
    return histogram, versions, types


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    schema = load_schema()
    ours = our_vocabulary()
    status = 0
    for model in argv:
        histogram, versions, types = audit(model, schema, ours)
        print(f"== {model}")
        print(f"   operators: {dict(sorted(histogram.items()))}")
        print(f"   versions : {versions}")
        print(f"   tensors  : {dict(sorted(types.items()))}")
        missing = []
        for name in sorted(histogram):
            mine = OUR_NAMES.get(name)
            if mine is None:
                missing.append(f"{name} (no mapping to our vocabulary)")
                continue
            # A tuple is a lowered operator standing for several; an **empty** tuple is one that
            # requires no operator of ours at all. Both have to be checked element-wise, because
            # `mine not in ours` on a tuple is a TypeError waiting for the first lowered op.
            #
            # 元组是被降级的算子、代表好几个；**空**元组则是不需要我们的任何算子。两者都得逐个检查，
            # 因为对元组做 `mine not in ours` 是在等第一个降级算子来抛 TypeError。
            wanted = (mine,) if isinstance(mine, str) else mine
            for target in wanted:
                if target not in ours:
                    missing.append(f"{name} -> '{target}' is not in the matrix")
        if missing:
            status = 1
            print(f"   NOT COVERED: {'; '.join(missing)}")
        else:
            print("   covered by the matrix")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
