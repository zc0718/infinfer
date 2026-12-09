#!/usr/bin/env python3
"""Import a **real-exported-shape** mask product and commit the blob the reader runs.

The case this exists for is the last step of a segmentation head: mask coefficients times the
prototype matrix, where the prototype arrives as `[1, k, h, w]` and the product needs `[k, h*w]`.
A torch export of exactly that shape produces `Reshape` feeding `MatMul` with **both operands
dynamic**, which is why `fc` cannot serve it and why `matmul` exists.

这份夹具为的情形是分割头的最后一步：mask 系数乘原型矩阵，而原型是 `[1, k, h, w]` 进来、乘积需要
`[k, h*w]`。把这种形状用 torch 导出，会得到 `Reshape` 喂 `MatMul` 且**两个操作数都是动态的**——
这正是 `fc` 服务不了、而 `matmul` 存在的原因。

Why the reshape matters. It changes the **rank**, and the importer treats `Reshape` as a pure
alias, which keeps the producer's rank — so the product would read a rank-4 tensor as `[K, N]` and
there would be no slot to point at. The importer now materialises a rank-changing reshape through
the registered `copy`, which costs one pass over the bytes and changes no format.

为什么这个 reshape 要紧。它改变**秩**，而导入器把 `Reshape` 当纯别名，别名保留生产者的秩——于是
乘积会把秩 4 的张量当 `[K, N]` 读，且没有槽可指。导入器现在用已注册的 `copy` 把改秩的 reshape 物化，
代价是一趟字节拷贝、不改任何格式。

The numbers are integers, so the answer is exact and the test compares with equality: a tolerance
would let a wrong reduction extent hide behind a small error.

数字都是整数，于是答案精确、测试用相等比较：容差会让一个错误的归约长度藏在很小的误差后面。

`--selftest` recomputes everything and compares it to the **committed** files.

`--selftest` 重算一切并与**已提交**的文件比较。

Requires `onnx`. 需要 `onnx`。

Usage:
    python3 .github/project/qa/prep/emit_onnx_matmul_blob.py --selftest
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import onnx_subset  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "matmul_onnx"

# A = [[1, 2, 3], [4, 5, 6]]   (2 x 3, reshaped out of a [1,1,2,3] graph input)
# B = [[1, 0], [0, 1], [1, 1]] (3 x 2)      A * B = [[4, 5], [10, 11]]
A = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
EXPECT = (A.reshape(2, 3) @ B).astype(np.float32)


def build_model():
    """The graph a `mask @ protos.view(k, -1)` tail exports to, written out by hand.

    Hand-written rather than exported from torch so the fixture can be regenerated with `onnx`
    alone; the torch export was used to **find** this shape (gaps G-522), not to carry it.

    手写而不是从 torch 导出，好让夹具只用 `onnx` 就能重生成；torch 导出是用来**发现**这个形状的
    （gaps G-522），不是用来携带它的。
    """
    reshape_target = numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="a_shape")
    weight = numpy_helper.from_array(B, name="b")
    nodes = [
        helper.make_node("Reshape", ["x", "a_shape"], ["a"], name="flatten_a"),
        helper.make_node("MatMul", ["a", "b"], ["y"], name="mask_product"),
    ]
    graph = helper.make_graph(
        nodes,
        "matmul_from_onnx",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        initializer=[reshape_target, weight],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def build() -> dict:
    model = build_model()
    onnx.checker.check_model(model)
    blob = onnx_subset.translate(model)
    manifest = {
        "fixture": "matmul_onnx",
        "why": "the mask product of a segmentation head, imported from ONNX: a rank-changing "
               "Reshape feeding a MatMul whose two operands are both dynamic",
        "graph": ["input(x)", "copy(Reshape x -> a [2,3])", "matmul(a, b) -> y [2,2]", "output(y)"],
        "arithmetic": "exact (integer weights), so the test can compare with equality",
    }
    return {
        "model.blob": blob,
        "model.onnx": model.SerializeToString(),
        "input_x.f32": A.tobytes(),
        "expect_y.f32": EXPECT.tobytes(),
        "manifest.json": (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true",
                        help="recompute and compare against the committed files instead of writing")
    args = parser.parse_args()

    files = build()
    if args.selftest:
        problems = 0
        compared = 0
        for name, payload in sorted(files.items()):
            path = FIXTURE / name
            if not path.exists():
                print(f"[matmul-onnx] MISSING {path}")
                problems += 1
                continue
            # `model.onnx` is provenance, not contract: its bytes are the `onnx` package's own
            # serialisation, so two machines with different `onnx` releases write the same graph
            # differently. Measured: this fixture drifted on `.onnx` alone between two interpreters
            # while the blob, the input and the expectation were byte-identical. The graph itself is
            # still covered -- any change to it changes the blob, which *is* compared.
            #
            # `model.onnx` 是出处，不是契约：它的字节是 `onnx` 包自己的序列化结果，所以两台装不同
            # `onnx` 版本的机器会把同一张图写成不同字节。实测：本夹具只在 `.onnx` 上漂，而 blob、
            # 输入与期望逐字节相同。图本身仍被覆盖——图一变 blob 就变，而 blob 是比较的。
            if name == "model.onnx":
                continue
            compared += 1
            if path.read_bytes() != payload:
                print(f"[matmul-onnx] DRIFT {path}")
                problems += 1
        if problems:
            return 1
        print(f"[matmul-onnx] OK ({compared} file(s) match the generator; model.onnx is not compared)")
        return 0

    FIXTURE.mkdir(parents=True, exist_ok=True)
    for name, payload in sorted(files.items()):
        (FIXTURE / name).write_bytes(payload)
        print(f"[matmul-onnx] wrote {FIXTURE / name} ({len(payload)} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
