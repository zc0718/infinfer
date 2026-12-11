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

__all__ = ["onnx_check", "onnx_to_infr"]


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
    pathlib.Path(target).write_bytes(image)
    return len(image)
