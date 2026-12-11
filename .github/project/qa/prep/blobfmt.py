"""Re-export of `blobfmt`, which now lives with the library.

Two copies of a record layout (or of a subset table) is how a writer and a reader start disagreeing
about what a version means, so there is exactly one: `python/infinfer_import/blobfmt.py`. This shim
keeps the dozens of QA scripts that say `import blobfmt` working, and it copies the real module's
namespace into itself rather than swapping `sys.modules` -- a swap does not rebind names that were
already imported, which is a silent way to hand a caller an almost-empty module.

记录布局（或子集表）留两份，正是写器与读器开始对"版本是什么意思"产生分歧的起点，所以只有一份：
`python/infinfer_import/blobfmt.py`。这个 shim 让那几十个写着 `import blobfmt` 的脚本继续工作，
并把真模块的命名空间**拷进自身**，而不是替换 `sys.modules`——替换不会重新绑定已经 import 过的
名字，那是一条把"几乎是空的模块"交给调用方的静默路径。
"""

import importlib
import pathlib
import runpy
import sys

_REPO = pathlib.Path(__file__).resolve().parents[4]
_CODE = _REPO / "api" / "infinfer_import"
_TARGET = _CODE / "blobfmt.py"

# The QA scripts put their own directory at the front of `sys.path` and then say `import blobfmt`,
# which resolves back to **this file** -- the shim -- so a plain `import` would hand back the module
# that is still executing. Dropping that entry, and this module's own half-built entry from
# `sys.modules`, is what lets the real one load under its canonical name.
#
# QA 脚本把自己的目录放到 `sys.path` 最前，然后写 `import blobfmt`，于是解析回**本文件**——shim——
# 直接 import 就会拿到"还在执行中的"模块。把这个目录项、以及本模块自己那条半成品 `sys.modules`
# 记录去掉，真模块才能以它的正名加载进来。
_HERE = str(pathlib.Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if str(p) != _HERE]
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
sys.modules.pop("blobfmt", None)
_real = importlib.import_module("blobfmt")
sys.modules["blobfmt"] = _real

# The entry this shim dropped is **put back**: the QA scripts that reach this file did it by naming
# their own directory, and the very next line of those scripts is usually `import emit_…` -- a
# sibling module that lives in that directory. Leaving it out made every such script die on
# `ModuleNotFoundError` the moment this shim started existing, and the failure looked like a missing
# file next to a file that was right there.
#
# 这个 shim 摘掉的那条路径要**放回去**：够到本文件的 QA 脚本正是靠点名自己的目录来 import 的，
# 而那些脚本的下一行通常就是 `import emit_…`——住在那个目录里的兄弟模块。不还回去，那些脚本在本 shim
# 出现的那一刻起全部死于 `ModuleNotFoundError`，而错误看起来像是"文件不见了"，尽管它就躺在旁边。
sys.path.insert(0, _HERE)

globals().update({name: value for name, value in vars(_real).items() if not name.startswith("__")})
__doc__ = _real.__doc__

if __name__ == "__main__":
    sys.argv[0] = str(_TARGET)
    runpy.run_path(str(_TARGET), run_name="__main__")
