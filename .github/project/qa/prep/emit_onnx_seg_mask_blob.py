#!/usr/bin/env python3
"""Import a **whole segmentation tail** from a real torch export, and commit the blob.

What is in the graph, and why each piece is there:

    x [1,3,8,8] -> Conv 1x1            -> neck   [1,k,8,8]
                -> ConvTranspose 2x2   -> up     [1,k,16,16]
                -> Conv 1x1            -> protos [1,k,16,16]   (graph output 2)
    neck -> ReduceMean(2,3, keepdims=0)-> pooled [1,k]
         -> Gemm                       -> coef   [1,n*k]
         -> Reshape [n,k]              -> masks_in
    protos -> Reshape [k,-1]           -> flat   [k, 256]
    masks_in @ flat                    -> masks  [n,256]       (graph output 1)

This is the operator set a torch export of exactly that structure produces -- it was measured, not
assumed (G-522: `Constant 2 · Conv 2 · Reshape 2 · ConvTranspose 1 · Gemm 1 · MatMul 1 ·
ReduceMean 1`). The point of the fixture is that **the whole tail** runs, not one operator out of it.

这张网格里每个算子都在，是因为一份该结构的 torch 导出**就是这些**（量出来的，不是假设的：G-522）。
夹具的意义是**整条尾巴**能跑，而不是从中挑一个算子。

Requires `torch` **and** `onnx` -- run it with the interpreter that has torch:

需要 `torch` **和** `onnx`——用带 torch 的解释器跑它：

    ~/venv/build/bin/python .github/project/qa/prep/emit_onnx_seg_mask_blob.py --selftest

The numbers are integers where they can be, so both outputs compare with **equality**: a tolerance
would let one operator's error cancel another's, which is the one thing a chain fixture must not do.

数字尽量取整数，于是两个输出都用**相等**比较：容差会让一个算子的误差抵掉另一个的，而那是链式夹具
绝不能做的事。
"""

import argparse
import json
import pathlib
import sys

import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import onnx_subset  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "seg_mask"

K = 8   # prototype channels
N = 4   # masks
H = 8
W = 8


class SegTail(nn.Module):
    """The tail of a segmentation head, in the order a real one has it.

    分割头的尾部，顺序就是真实模型里的顺序。
    """

    def __init__(self) -> None:
        super().__init__()
        self.neck = nn.Conv2d(3, K, 1)
        self.proto_up = nn.ConvTranspose2d(K, K, 2, 2, 0, bias=True)
        self.proto_refine = nn.Conv2d(K, K, 1)
        self.coef = nn.Linear(K, N * K)

    def forward(self, x: torch.Tensor):
        neck = self.neck(x)
        protos = self.proto_refine(self.proto_up(neck))
        pooled = neck.mean(dim=(2, 3))              # ReduceMean(keepdims=0)
        masks_in = self.coef(pooled).view(N, K)     # Gemm, then a rank-changing Reshape
        # The layout is made **explicit** before the view, and the reason is not style: this runtime
        # stores activations NHWC, so a `view(c, -1)` written against NCHW would flatten a different
        # tensor. The importer refuses that combination by name (gaps G-524) instead of producing
        # numbers that are wrong in a way only a real model would show.
        #
        # 在 view 之前把布局**写明**，理由不是风格：本运行期把激活存成 NHWC，所以一个按 NCHW 写的
        # `view(c, -1)` 摊开的是另一个张量。导入器会按名拒绝这种组合（gaps G-524），而不是产出那种
        # 只有真模型才会暴露的错数。
        flat = protos.permute(0, 2, 3, 1).reshape(-1, K).t()   # [K, h*w], NHWC-contiguous
        masks = masks_in @ flat                     # MatMul -- `fc` cannot express it
        return masks, protos


def quantised_model() -> SegTail:
    """Integer weights, so the graph is exact and the comparison can be equality.

    整数权重，于是图是精确的、比较可以用相等。
    """
    torch.manual_seed(0)
    model = SegTail().eval()

    def snap(parameter):
        with torch.no_grad():
            parameter.copy_(torch.round(parameter * 8.0) / 8.0)

    for value in model.parameters():
        snap(value)
    return model


def build() -> dict:
    model = quantised_model()
    # Integer input as well: `x` is a ramp, so every intermediate is a dyadic rational.
    # 输入也取整数：`x` 是一条斜坡，于是每个中间量都是二进分数、可精确表示。
    x = torch.arange(1.0, 1.0 + 3 * H * W, dtype=torch.float32).reshape(1, 3, H, W) / 8.0
    with torch.no_grad():
        masks, protos = model(x)

    import io

    import onnx

    buffer = io.BytesIO()
    torch.onnx.export(model, x, buffer, input_names=["x"], output_names=["masks", "protos"],
                      opset_version=13, dynamo=False)
    buffer.seek(0)
    payload = buffer.read()
    model_proto = onnx.load_from_string(payload)
    blob = onnx_subset.translate(model_proto)

    manifest = {
        "fixture": "seg_mask",
        "why": "a whole segmentation tail imported from a torch export: Conv -> ConvTranspose -> "
               "Conv plus ReduceMean/Gemm/Reshape/MatMul, two graph outputs",
        # The blob's own node list, not the model's: `Reshape` is a shape statement the product
        # carries in `(m, k, n)`, the `(0, 2, 3, 1)` transpose is the layout the runtime already
        # stores, and the `(1, 0)` one is the product's `transpose_b`. Listing the model's nodes
        # here would describe a file that does not exist.
        #
        # 这里是 blob 自己的节点表，不是模型的：`Reshape` 是形状声明、由乘积的 `(m, k, n)` 承载；
        # `(0, 2, 3, 1)` 那个转置就是运行期本来就存着的布局；`(1, 0)` 那个是乘积的
        # `transpose_b`。照抄模型的节点，描述的就是一个不存在的文件。
        "graph": ["input(x)", "conv2d(neck)", "transpose_conv(up)", "conv2d(protos)",
                  "mean_hw(pooled)", "fc(coef)", "matmul(coef @ protos.view(-1, k).T -> masks)",
                  "output(masks, protos)"],
        "node_count": 8,
        "folded": "Transpose(0,2,3,1) is the layout declaration (identity); Reshape is a shape "
                  "statement carried by the product; Transpose(1,0) is `transpose_b`",
        "arithmetic": "dyadic weights and input, compared with equality",
        "requires": "torch + onnx to regenerate; the blob alone to run",
    }
    # Every tensor a test reads is stored the way the blob stores it: NHWC. The input and the
    # prototype output are real image tensors, so their bytes are permuted; the masks are already
    # a rank-2 `[n, h*w]` map and need no layout. Writing torch's NCHW bytes here was the one
    # mistake in this fixture that no tolerance would have caught -- the chain ran, and every
    # number was wrong from the first convolution on.
    #
    # 测试读到的每张量都按 blob 的存法保存：NHWC。输入与原型输出是真正的图像张量，所以字节要置换；
    # masks 本身是秩 2 的 `[n, h*w]` 映射，不需要布局。这里写 torch 的 NCHW 字节，是这个夹具里唯一
    # 一个任何容差都抓不到的错误——链照样跑完，而每个数从第一个卷积起就是错的。
    return {
        "model.onnx": payload,
        "model.blob": blob,
        "input.f32": onnx_subset.nchw_to_nhwc_payload(x.numpy()).tobytes(),
        "expect_masks.f32": masks.reshape(-1).numpy().tobytes(),
        "expect_protos.f32": onnx_subset.nchw_to_nhwc_payload(protos.numpy()).tobytes(),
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
                print(f"[seg-mask] MISSING {path}")
                problems += 1
                continue
            # `model.onnx` is provenance, not contract. Its bytes are the exporter's own -- they
            # carry the torch version in the model's producer stamp -- so two machines running
            # different torch releases serialize the same graph differently. Measured: torch
            # 2.12 and 2.15 disagree on the `.onnx` bytes alone, while the blob, the input and
            # both expectations are byte-identical. Comparing it would make the fixture red on
            # every machine but the one that generated it, and the graph itself is still covered:
            # any change to it changes the blob, which *is* compared.
            #
            # `model.onnx` 是出处，不是契约。它的字节是导出器自己的——生产者标记里带着 torch 版本
            # ——所以两台跑不同 torch 的机器序列化同一张图会得到不同的字节。实测：torch 2.12 与
            # 2.15 只在 `.onnx` 上不同，而 blob、输入与两份期望逐字节相同。比较它会让夹具除了生成
            # 它的那台机器之外处处变红；而图本身仍被覆盖——图一变，blob 就变，blob 是比较的。
            if name == "model.onnx":
                continue
            compared += 1
            if path.read_bytes() != payload:
                print(f"[seg-mask] DRIFT {path}")
                problems += 1
        if problems:
            return 1
        print(f"[seg-mask] OK ({compared} file(s) match the generator; model.onnx is not compared)")
        return 0

    FIXTURE.mkdir(parents=True, exist_ok=True)
    for name, payload in sorted(files.items()):
        (FIXTURE / name).write_bytes(payload)
        print(f"[seg-mask] wrote {FIXTURE / name} ({len(payload)} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
