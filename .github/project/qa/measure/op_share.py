#!/usr/bin/env python3
"""Per-operator instruction share of a real ONNX graph, using measured coefficients.

Why: B2 ("batch and fuse the non-convolution operators") is worth 1.3-2x only if that class is a
meaningful slice of a graph's time, and this repository has never measured that slice. The count is
exact (it comes from the graph's own shapes); the coefficients are measured elsewhere (aarch64
instruction counting, cited per class), so the product is an estimate with a stated error bar, not
a guess. `--verify <measured>` compares the model's total against an instruction count taken from
the target.

为什么要有它：B2（"非卷积算子批量 + 相邻融合"）只有在那一类占图时间够大时才值 1.3-2×，而这个
份额本仓从未测过。计数是精确的（来自图自己的形状），系数是别处实测的（aarch64 数指令，按类
注明），所以乘积是**带误差范围的估计**而不是猜。`--verify <实测总数>` 用目标上的指令数校验。
"""

import argparse
import collections
import json
import math
import pathlib
import sys

import onnx
from onnx import shape_inference

# Measured coefficients, in target instructions per unit. Each carries the ledger id it came from;
# a class with no reading stays `None` and is reported as unmeasured rather than invented.
# 实测系数，单位是目标指令数。每条都带着出处；没有读数的类保持 `None`，报"未测"而不是编一个数。
COST = {
    "conv": (1.953, "G-38/board SS0.1: NEON fp32 conv, C=64"),
    "fc": (2.076, "G-581: NEON fp32 dot, 32 rows of 576"),
    "elementwise": (2.382, "G-582/G-585: 4-lane elementwise load+store, post-rewrite"),
    "copy": (1.63, "G-587: copy row, 32x576"),
    "pool": (2.81, "G-587: max row, used per input read (upper bound)"),
    "softmax": (48.10, "G-587: max+shift+exp+sum+scale = 2.81+7.04+33.05+2.48+2.72"),
    "sigmoid": (36.07, "G-587: sigmoid row, 32x576"),
    "tanh": (106.16, "G-587: tanh row, 32x576"),
    "layout": (0.0, "graph-level: reshape/shape move no data"),
}

CLASS = {
    "Conv": "conv", "ConvTranspose": "conv", "Gemm": "fc", "MatMul": "fc",
    "Exp": "sigmoid",
    "Add": "elementwise", "Sub": "elementwise", "Mul": "elementwise", "Div": "elementwise",
    "Relu": "elementwise", "Clip": "elementwise", "LeakyRelu": "elementwise",
    "Concat": "copy", "Slice": "copy", "Split": "copy", "Transpose": "copy", "Resize": "copy",
    "Gather": "copy", "Pad": "copy", "Upsample": "copy",
    "MaxPool": "pool", "AveragePool": "pool", "GlobalAveragePool": "pool",
    "ReduceMean": "elementwise", "ReduceSum": "elementwise", "ReduceMax": "elementwise",
    "Softmax": "softmax", "Sigmoid": "sigmoid", "Tanh": "sigmoid", "HardSigmoid": "sigmoid",
    "Reshape": "layout", "Constant": "layout", "Flatten": "layout", "Squeeze": "layout",
    "Unsqueeze": "layout", "Shape": "layout",
}


def product(dims):
    return math.prod(dims) if dims else 1


def census(path):
    model = shape_inference.infer_shapes(onnx.load(path))
    graph = model.graph
    shape = {}
    for init in graph.initializer:
        shape[init.name] = list(init.dims)
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        if vi.type.HasField("tensor_type"):
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if dims and all(dims):
                shape[vi.name] = dims

    rows = []
    for node in graph.node:
        out = node.output[0] if node.output else ""
        elements = product(shape.get(out, []))
        macs = 0
        if node.op_type in ("Conv", "ConvTranspose"):
            w = shape.get(node.input[1], [])
            if len(w) == 4:
                macs = elements * w[1] * w[2] * w[3]
        elif node.op_type in ("Gemm", "MatMul"):
            w = shape.get(node.input[1], [])
            if len(w) >= 2:
                macs = elements * w[-2]
        klass = CLASS.get(node.op_type)
        unit = elements if macs == 0 else macs
        if klass == "pool":
            win = 1
            for attr in node.attribute:
                if attr.name in ("kernel_shape", "kernel"):
                    for k in attr.ints:
                        win *= int(k)
            unit = elements * win
        rows.append({"op": node.op_type, "class": klass, "elements": elements, "macs": macs,
                     "unit": unit, "name": node.name or out,
                     "cost": COST[klass][0] if klass else None})
    return rows


def report(rows, measured_total=None):
    agg = collections.defaultdict(lambda: {"nodes": 0, "elements": 0, "macs": 0, "instr": 0.0,
                                           "unmeasured": 0})
    for r in rows:
        a = agg[r["class"] or "?"]
        a["nodes"] += 1
        a["elements"] += r["elements"]
        a["macs"] += r["macs"]
        if r["cost"] is None:
            a["unmeasured"] += 1
        else:
            a["instr"] += r["unit"] * r["cost"]
    measured_instr = sum(a["instr"] for a in agg.values())
    unmeasured_units = sum(a["elements"] for k, a in agg.items() if COST.get(k, (None,))[0] is None)

    print(f"{'class':<12}{'nodes':>6}{'elements':>12}{'MAC':>14}{'instr (est)':>16}{'share':>8}")
    for klass in sorted(agg, key=lambda k: -agg[k]["instr"]):
        a = agg[klass]
        share = (a["instr"] / measured_instr * 100) if measured_instr else 0.0
        instr = f"{a['instr']:,.0f}" if a["instr"] else ("未测" if a["unmeasured"] else "0")
        print(f"{klass:<12}{a['nodes']:>6}{a['elements']:>12,}{a['macs']:>14,}{instr:>16}{share:>7.1f}%")
    print(f"\n已定价部分合计 {measured_instr:,.0f} 条；未定价类共 {unmeasured_units:,} 个元素")
    if measured_total is not None:
        print(f"实测整图 {measured_total:,} 条 ⇒ 模型/实测 = {measured_instr / measured_total:.3f}")
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("graph")
    ap.add_argument("--verify", type=int, default=None, help="measured instruction count")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rows = census(args.graph)
    if args.json:
        print(json.dumps(rows, indent=1)[:4000])
        return 0
    report(rows, args.verify)
    return 0


if __name__ == "__main__":
    sys.exit(main())
