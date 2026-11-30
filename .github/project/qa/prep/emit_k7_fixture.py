#!/usr/bin/env python3
"""Emit (and check) the `k7_adapt` fixture: one SGD step of a three-layer MLP, in float32.

**Why a reference implementation and not a host run.** A training chain's claim is that every
target performs the *same arithmetic*, and the only way to check that is to have an answer that
does not come from the code under test. `graph_grad_mlp.cpp` already proves the host's gradients
against a finite difference -- a different mechanism, on one machine. This file is the second,
independent implementation the targets are compared to. It mirrors the library's operation order
element by element, because in float32 the order *is* the definition:

    fc          acc += x[i] * w[i], i ascending                (`src/kernel/scalar/fc.c`)
    relu        z > 0 ? z : 0
    scale       x[i] * factor                                  (`negt = t * m1`, m1 = -1)
    add         a[i] + b[i]
    mul         a[i] * b[i]
    sum         acc += x[i], i ascending
    reverse     dX = dy W, dW = dy^T x, both summed in the forward's order

`-ffp-contract=off` on every target build (`run_kat.FP_FLAGS`) plus no FMA on the host's default
`-march` is what makes bit-exact agreement the right assertion rather than a tolerance. If a
target ever disagrees, the disagreement is the finding.

Usage::

    python3 .github/project/qa/prep/emit_k7_fixture.py --write          # rewrite the fixture
    python3 .github/project/qa/prep/emit_k7_fixture.py --check          # the fixture is current
    python3 .github/project/qa/prep/emit_k7_fixture.py --emit-header H  # C arrays for the target
"""

import argparse
import json
import pathlib
import struct
import sys

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "metadata.json").is_file())
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "k7_adapt"

# 4 -> 6 -> 6 -> 2, the same shape `graph_grad_mlp.cpp` trains: small enough to be reviewed by eye,
# deep enough that a gradient has to cross two non-linearities.
#
# 4→6→6→2，与 `graph_grad_mlp.cpp` 训练的形状相同：小到可以用眼睛复核，深到梯度必须穿过两层非线性。
W1_ROWS, W1_COLS = 6, 4
W2_ROWS, W2_COLS = 6, 6
W3_ROWS, W3_COLS = 2, 6
LEARNING_RATE = 0.05
STEPS = 40

# The persist leg holds the 72 parameters; the retain leg holds every non-parameter slot twice
# (value and gradient) plus one scratch of the widest slot. Both are asserted on the target, so
# the memory budget is measured where it matters rather than copied from a host run.
#
# 持久腿装 72 个参数；保留腿装全部非参数槽的两份（值与梯度）再加一块最宽槽的临时区。两者都在目标上
# 断言，于是内存预算是在它该被量的地方量出来的，而不是从宿主运行里抄来的。
PERSIST_BYTES = 72 * 4
# 40 values + 40 gradients for the non-parameter slots, 72 for the parameters' *gradients* (a
# gradient is written every pass, so it does not persist), and one scratch of the widest slot (36).
# The figure is measured, not derived: the first version of this constant added the parameter
# gradients twice and asserted 1040 B against a run that uses 752 (gaps G-176).
#
# 40 个值 + 40 个非参数槽的梯度 + 72 个参数的**梯度**（梯度每趟都重写，所以不持久）+ 一块最宽槽的
# 临时区（36）。这个数是量出来的，不是推出来的：这条常量的第一版把参数梯度算了两遍，于是断言 1040 B，
# 而实际用的是 752（gaps G-176）。
RETAIN_BYTES = (40 + 40 + 72 + 36) * 4


def f32(x):
    """One float32 value, so every intermediate rounds like the C code does."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def weights():
    """The same deterministic mixed-sign weights the gtest uses.

    Copied from `graph_grad_mlp.cpp` on purpose: a zero weight would leave the first layer's
    gradient at zero and make a wrong reverse look right, and two fixtures that disagree about the
    starting point cannot be compared at all.
    """
    out = []
    lcg = 12345
    for _ in range(24 + 36 + 12):
        lcg = (lcg * 1664525 + 1013904223) & 0xFFFFFFFF
        raw = (lcg >> 16) & 0x3FF
        out.append(f32((f32(raw) / 1024.0 - 0.5) * 0.6))
    return out


INPUT = [0.5, -1.0, 0.25, 1.5]
TARGET = [1.0, -0.5]
M1 = -1.0  # `negt = t * m1`


def build():
    """Return (weights0, loss_frames, weights_after_one_step) with the last two derived here."""
    w = list(weights())
    x, t = INPUT, TARGET

    def forward(w):
        w1 = w[0:24]
        w2 = w[24:60]
        w3 = w[60:72]
        z1 = []
        for r in range(W1_ROWS):
            acc = 0.0
            for k in range(W1_COLS):
                acc = f32(acc + f32(w1[r * W1_COLS + k] * x[k]))
            z1.append(acc)
        a1 = [z if z > 0.0 else 0.0 for z in z1]
        z2 = []
        for r in range(W2_ROWS):
            acc = 0.0
            for k in range(W2_COLS):
                acc = f32(acc + f32(w2[r * W2_COLS + k] * a1[k]))
            z2.append(acc)
        a2 = [z if z > 0.0 else 0.0 for z in z2]
        yraw = []
        for c in range(W3_ROWS):
            acc = 0.0
            for k in range(W3_COLS):
                acc = f32(acc + f32(w3[c * W3_COLS + k] * a2[k]))
            yraw.append(acc)
        negt = [f32(t[i] * M1) for i in range(W3_ROWS)]
        y = [f32(yraw[i] + negt[i]) for i in range(W3_ROWS)]
        # `y` *is* the difference: the graph writes `add(yraw, scale(t, -1))` into the slot the
        # square reads, so subtracting `t` here as well was the reference's own bug -- it produced
        # 5.1941 for a loss the library computes as 1.3493, and the library was the one that was
        # right (gaps G-176).
        #
        # `y` 就是差值：图里写的是 `add(yraw, scale(t, -1))` 进平方读取的那个槽，所以在这里再减一次
        # `t` 是参考实现自己的错——它给出 5.1941，而库算的是 1.3493，对的是库（gaps G-176）。
        d = list(y)
        sq = [f32(d[i] * d[i]) for i in range(W3_ROWS)]
        loss = 0.0
        for i in range(W3_ROWS):
            loss = f32(loss + sq[i])
        return {"w1": w1, "w2": w2, "w3": w3, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "d": d, "loss": loss}

    def backward_and_step(w, cache):
        d = cache["d"]
        a1, a2, z1, z2 = cache["a1"], cache["a2"], cache["z1"], cache["z2"]
        w1 = w[0:24]
        w2 = w[24:60]
        w3 = w[60:72]
        # sum: broadcast the seed; mul(diff, diff): two accumulations, each `dy * other`
        g_sq = [1.0] * W3_ROWS
        g_diff = [f32(f32(g_sq[i] * d[i]) + f32(g_sq[i] * d[i])) for i in range(W3_ROWS)]
        # add: both operands take `dy`; scale: d(x) = dy * factor, d(factor) = sum(dy * x)
        g_y = list(g_diff)
        g_negt = list(g_diff)
        del g_negt  # only `t` survives, and its partial is `dy * factor`
        g_t = [f32(g_diff[i] * M1) for i in range(W3_ROWS)]
        del g_t
        # fc3: dX = dy W (contract over the output columns), dW = dy^T x
        g_a2 = []
        for k in range(W3_COLS):
            acc = 0.0
            for c in range(W3_ROWS):
                acc = f32(acc + f32(g_y[c] * w3[c * W3_COLS + k]))
            g_a2.append(acc)
        g_w3 = []
        for c in range(W3_ROWS):
            for k in range(W3_COLS):
                g_w3.append(f32(g_y[c] * a2[k]))
        g_z2 = [g_a2[i] if z2[i] > 0.0 else 0.0 for i in range(W2_ROWS)]
        g_a1 = []
        for k in range(W2_COLS):
            acc = 0.0
            for c in range(W2_ROWS):
                acc = f32(acc + f32(g_z2[c] * w2[c * W2_COLS + k]))
            g_a1.append(acc)
        g_w2 = []
        for c in range(W2_ROWS):
            for k in range(W2_COLS):
                g_w2.append(f32(g_z2[c] * a1[k]))
        g_z1 = [g_a1[i] if z1[i] > 0.0 else 0.0 for i in range(W1_ROWS)]
        g_w1 = []
        for r in range(W1_ROWS):
            for k in range(W1_COLS):
                g_w1.append(f32(g_z1[r] * x[k]))
        lr = f32(LEARNING_RATE)
        updated = []
        for table, grad in ((w1, g_w1), (w2, g_w2), (w3, g_w3)):
            for i, (p, g) in enumerate(zip(table, grad)):
                updated.append(f32(p - f32(lr * g)))
        return updated

    w0 = list(w)
    cache = forward(w)
    loss0 = cache["loss"]
    w_after_one = backward_and_step(w, cache)
    loss1 = forward(w_after_one)["loss"]
    w = list(w_after_one)
    loss_mid = loss1
    for _ in range(STEPS - 1):
        w = backward_and_step(w, forward(w))
        loss_mid = forward(w)["loss"]
    return w0, (loss0, loss1, loss_mid), w_after_one


def _pack(floats):
    return struct.pack(f"<{len(floats)}f", *floats)


def _unpack(blob):
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def write():
    w0, losses, w_after_one = build()
    FIXTURE.mkdir(parents=True, exist_ok=True)
    (FIXTURE / "weights0.bin").write_bytes(_pack(w0))
    (FIXTURE / "input.bin").write_bytes(_pack(INPUT))
    (FIXTURE / "target.bin").write_bytes(_pack(TARGET))
    (FIXTURE / "expect.bin").write_bytes(_pack(list(losses) + w_after_one))
    manifest = {
        "schema": 1,
        "id": "k7_adapt",
        "note": "one SGD step and a 40-step run of a 4->6->6->2 MLP; the expectation is "
        "`emit_k7_fixture.py`'s own float32 reference, never a host run of the library",
        "shapes": {
            "w1": [W1_ROWS, W1_COLS],
            "w2": [W2_ROWS, W2_COLS],
            "w3": [W3_ROWS, W3_COLS],
            "x": [4],
            "t": [2],
        },
        "learning_rate": LEARNING_RATE,
        "steps": STEPS,
        "bytes": {
            "persist": PERSIST_BYTES,
            "retain": RETAIN_BYTES,
        },
        "expect_layout": ["loss0", "loss1", f"loss{STEPS}", "weights_after_step1[72]"],
    }
    (FIXTURE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[k7] wrote {FIXTURE.relative_to(ROOT)} (loss0={losses[0]:.6f} loss1={losses[1]:.6f} "
          f"loss{STEPS}={losses[2]:.6f})")


def check():
    """The committed fixture must equal what this file produces, byte for byte."""
    problems = []
    w0, losses, w_after_one = build()
    expect = {
        "weights0.bin": _pack(w0),
        "input.bin": _pack(INPUT),
        "target.bin": _pack(TARGET),
        "expect.bin": _pack(list(losses) + w_after_one),
    }
    for name, blob in expect.items():
        path = FIXTURE / name
        if not path.is_file():
            problems.append(f"k7: {path.relative_to(ROOT)} is missing -- run --write")
        elif path.read_bytes() != blob:
            problems.append(f"k7: {path.relative_to(ROOT)} differs from the reference")
    if not problems:
        print(f"[k7] OK ({len(expect)} file(s) match the reference)")
    return problems


def emit_header(path):
    """C arrays for the target image: the same bytes the host test reads."""
    w0 = _unpack((FIXTURE / "weights0.bin").read_bytes())
    x = _unpack((FIXTURE / "input.bin").read_bytes())
    t = _unpack((FIXTURE / "target.bin").read_bytes())
    expect = _unpack((FIXTURE / "expect.bin").read_bytes())

    def array(name, values):
        body = ",\n    ".join(f"{v:.9e}F" for v in values)
        return f"static const float {name}[{len(values)}] = {{\n    {body},\n}};\n"

    lines = [
        "/* Generated by qa/prep/emit_k7_fixture.py -- do not edit. */",
        "#ifndef KAT_K7_DATA_H",
        "#define KAT_K7_DATA_H",
        "",
        array("kat_k7_weights0", w0),
        array("kat_k7_input", x),
        array("kat_k7_target", t),
        array("kat_k7_expect", expect),
        f"#define KAT_K7_STEPS {STEPS}U",
        f"#define KAT_K7_LR {LEARNING_RATE!r}F",
        f"#define KAT_K7_PERSIST_BYTES {PERSIST_BYTES}U",
        f"#define KAT_K7_RETAIN_BYTES {RETAIN_BYTES}U",
        "",
        "#endif /* KAT_K7_DATA_H */",
        "",
    ]
    pathlib.Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"[k7] wrote {path}")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="rewrite the fixture from the reference")
    parser.add_argument("--check", action="store_true", help="the fixture matches the reference")
    parser.add_argument("--emit-header", metavar="PATH", help="write the C arrays a target compiles")
    args = parser.parse_args(argv)

    if args.emit_header:
        emit_header(args.emit_header)
        return 0
    if args.check:
        problems = check()
        for problem in problems:
            print(f"[k7] {problem}")
        return 0 if not problems else 1
    if args.write:
        write()
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
