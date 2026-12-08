#!/usr/bin/env python3
"""Replay a blob in numpy, stage by stage, so a wrong stage names itself.

Not a second implementation to trust: a *probe*. It prints every node's output and shape, so the
numbers can be compared against the reference model one stage at a time instead of only at the end.

本文件是一根探针，不是第二份可信实现：它打印每个节点的输出与形状，于是可以逐级和参考模型对照，
而不是只在末端对一次。
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import blobfmt  # noqa: E402

NAMES = {code: name for name, code in blobfmt.OP.items()}


def conv2d(x, w, b, p):
    kh, stride, pad, groups = p
    n, h, wd, c = x.shape
    oc = w.shape[0]
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (wd + 2 * pad - kh) // stride + 1
    out = np.zeros((n, oh, ow, oc), dtype=np.float64)
    icg, ocg = c // groups, oc // groups
    for g in range(groups):
        for ki in range(kh):
            for kj in range(kh):
                patch = xp[:, ki:ki + stride * oh:stride, kj:kj + stride * ow:stride,
                           g * icg:(g + 1) * icg]
                out[:, :, :, g * ocg:(g + 1) * ocg] += patch @ w[g * ocg:(g + 1) * ocg, ki, kj, :].T
    if b is not None:
        out += b.reshape(1, 1, 1, -1)
    return out


def transpose_conv(x, w, b, p):
    kh, kw = p[0] >> 16, p[0] & 0xFFFF
    sh, sw = p[1] >> 16, p[1] & 0xFFFF
    n, h, wd, _c = x.shape
    # The record carries the filter and the stride; the output geometry follows from them (the
    # executor derives it the same way, `p[2]`/`p[3]` are not used).
    # 记录里带的是滤波器与步长，输出几何由它们推出（执行器同样推，`p[2]`/`p[3]` 不参与）。
    oh, ow = (h - 1) * sh + kh, (wd - 1) * sw + kw
    out = np.zeros((n, oh, ow, w.shape[0]), dtype=np.float64)
    for i in range(h):
        for j in range(wd):
            for ki in range(kh):
                for kj in range(kw):
                    # `w` is `[out, kh, kw, in]`, so one filter tap is `w[:, ki, kj, :]` and the
                    # contribution is `x[:, i, j, :] @ tap.T`.
                    # `w` 是 `[out, kh, kw, in]`，所以一个抽头是 `w[:, ki, kj, :]`，贡献为
                    # `x[:, i, j, :] @ tap.T`。
                    out[:, i * sh + ki, j * sw + kj, :] += x[:, i, j, :] @ w[:, ki, kj, :].T
    if b is not None:
        out += b.reshape(1, 1, 1, -1)
    return out


def apply(name, args, p):
    if name == "conv2d":
        return conv2d(args[0], args[1], args[2] if len(args) > 2 else None, p)
    if name == "transpose_conv":
        return transpose_conv(args[0], args[1], args[2] if len(args) > 2 else None, p)
    if name == "mean_hw":
        x = args[0]
        # `mean_hw` averages the two spatial axes and keeps the channel axis, whatever the rank.
        # `mean_hw` 对两条空间轴取平均，保留通道轴，与秩无关。
        if x.ndim == 4:
            return x.mean(axis=(1, 2), keepdims=True)
        if x.ndim == 3:
            return x.mean(axis=1, keepdims=True)
        return x.mean(axis=0, keepdims=True)
    if name == "fc":
        x, w = args[0], args[1]
        flat = x.reshape(-1, w.shape[-1])
        out = flat @ w.reshape(w.shape[0], -1)[:, :flat.shape[1]].T
        return out + (args[2] if len(args) > 2 else 0.0)
    if name == "transpose":
        rank, packed = p[0], p[1]
        perm = tuple((packed >> (3 * a)) & 0x7 for a in range(rank))
        return np.transpose(args[0], perm)
    if name == "matmul":
        m, k, n, tb = p
        a = args[0].reshape(m, k)
        b = args[1].reshape(n, k) if tb else args[1].reshape(k, n)
        return a @ (b.T if tb else b)
    raise SystemExit(f"probe: no replay for {name}")


def replay(blob_path, overrides=None):
    data = pathlib.Path(blob_path).read_bytes()
    _v, _nc, _sc, entries = blobfmt.walk_slots(data)
    values = {}
    seed = pathlib.Path(blob_path).with_name("input.f32")
    for entry in entries:
        if entry["byte_len"] == 0:
            # A runtime buffer: the fixture keeps its content next to the blob, because a blob is
            # a graph and an input is data.
            # 运行期缓冲：夹具把内容放在 blob 旁边，因为 blob 是图，输入是数据。
            if seed.exists() and entry["name"] == "x":
                seed_raw = np.fromfile(seed, dtype="<f4")
                values[entry["name"]] = seed_raw.reshape(entry["dims"][:entry["rank"]])
            continue
        count = entry["byte_len"] // 4
        raw = np.frombuffer(data, dtype="<f4", count=count, offset=entry["payload"])
        values[entry["name"]] = raw.reshape(entry["dims"][:entry["rank"]]).astype(np.float64)
    values.update(overrides or {})

    traced = {}
    for op, _act, inputs, outputs, p in blobfmt.nodes(data):
        name = NAMES.get(op, f"<{op}>")
        if name in ("input", "output"):
            print(f"{name:14s} p={p} -> {entries[outputs[0]]['name'] if outputs else '-'}")
            continue
        args = [values[entries[ref]["name"]] if ref != blobfmt.NO_SLOT else None for ref in inputs]
        out = apply(name, args, p)
        target = entries[outputs[0]]["name"]
        traced[target] = out
        values[target] = out
        print(f"{name:14s} p={p} -> {target} {out.shape} [0]={out.reshape(-1)[0]:.6f}")
    return traced


if __name__ == "__main__":
    replay(sys.argv[1])
