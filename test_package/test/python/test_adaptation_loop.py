#!/usr/bin/env python3
"""The adaptation loop: a frozen encoder, a trainable head, and one number that has to fall.

Why this file exists
--------------------
The library's claim is not "it can compute a gradient" -- `graph_grad_mlp.cpp` covers that -- but
"a released model can keep improving on the device". The shape that makes that true is the one a
practitioner would pick anyway: take a mature framework's pretrained encoder, freeze it, and train a
small head on top. This script is that shape, with the two halves running as two graphs:

  * the encoder lives in an ``EVAL`` graph. It has no gradient buffers at all, which is the same
    property the trimmed-binary measurement pins from the other side;
  * the head lives in a ``STEP`` graph and is the only thing that moves.

The data is synthetic on purpose. A real dataset would make this a report about a dataset; the
claim under test is the *plumbing and the convergence*, and a synthetic target lets the loop be
checked against a closed form: the head is linear in the encoder's features, so numpy's least
squares on those same features is the best loss any linear head can reach. The loop has to get
within a factor of two of it, which a loop that only "goes down" would fail.

Runs inside the ``python_bindings`` consumer (`test_python_bindings.py` imports `run`), so it uses
the module the package actually built.
"""

import numpy as np

import infinfer_python as infr

FEATURES = 8
INPUTS = 3
SAMPLES = 64
EPOCHS = 40
LEARNING_RATE = 0.05


def _lcg_weights(count, seed):
    """The same deterministic generator the C++ fixtures use: a run that cannot be repeated is not
    evidence."""
    out = []
    state = seed
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out.append(((state >> 16) & 0x3FF) / 1024.0 - 0.5)
    return np.asarray(out, dtype=np.float32) * 0.6


def _dataset():
    """Sixty-four samples of a target the head cannot fit with a straight line in x."""
    xs = _lcg_weights(SAMPLES * INPUTS, 7919).reshape(SAMPLES, INPUTS)
    targets = (
        0.8 * xs[:, 0]
        - 1.2 * xs[:, 1]
        + 0.5 * xs[:, 2]
        + 0.9 * xs[:, 0] * xs[:, 1]
        - 0.4 * xs[:, 1] * xs[:, 2]
    )
    return xs, targets.astype(np.float32)


def _encoder():
    """A frozen feature map: two `fc` layers with a `relu` between them, in an `EVAL` graph.

    Nothing here trains. The weights are a fixed random projection, standing in for a pretrained
    encoder -- what matters for the claim is that the graph has no gradient buffers, so a reverse
    pass cannot touch it even by mistake.
    """
    slots = [
        {"elem_count": INPUTS},                                        # 0 x
        {"elem_count": FEATURES * INPUTS, "rows": FEATURES, "cols": INPUTS, "is_parameter": 1},   # 1 w1
        {"elem_count": FEATURES},                                      # 2 z1
        {"elem_count": FEATURES},                                      # 3 a1
        {"elem_count": FEATURES * FEATURES, "rows": FEATURES, "cols": FEATURES, "is_parameter": 1},  # 4 w2
        {"elem_count": FEATURES},                                      # 5 z2
        {"elem_count": FEATURES},                                      # 6 a2 (the features)
    ]
    nodes = [
        {"op": "fc", "inputs": [0, 1], "outputs": [2]},
        {"op": "relu", "inputs": [2], "outputs": [3]},
        {"op": "fc", "inputs": [3, 4], "outputs": [5]},
        {"op": "relu", "inputs": [5], "outputs": [6]},
    ]
    # Every non-parameter slot, once: x plus the two z/a pairs. The first version counted three
    # feature slots instead of four and the graph refused it with BUFFER_TOO_SMALL -- which is the
    # allocator doing its job rather than silently overrunning.
    #
    # 每个非参数槽各一次：x，加上两组 z/a。第一版数成三个特征槽而不是四个，图以
    # BUFFER_TOO_SMALL 拒绝——那是分配器在干活，而不是静默越界。
    workspace_bytes = 4 * (INPUTS + 4 * FEATURES)
    state_bytes = 4 * (FEATURES * INPUTS + FEATURES * FEATURES)
    graph = infr.Graph(slots, nodes, "EVAL", workspace_bytes, 0, state_bytes)
    graph.slot(1)[:] = _lcg_weights(FEATURES * INPUTS, 104729).reshape(FEATURES, INPUTS).ravel()
    graph.slot(4)[:] = _lcg_weights(FEATURES * FEATURES, 130363).reshape(FEATURES, FEATURES).ravel()
    return graph


def _normalise_features(encoder, xs):
    """Give the stand-in encoder a unit output scale, the way a trained one has.

    Two random projections through `relu` shrink the signal to an RMS of about 0.017, and at that
    scale a fixed learning rate crawls: measured, forty epochs at lr=0.05 moved the loss from 0.0774
    to 0.0635, which says more about the stand-in than about the loop. A pretrained encoder's output
    layer is trained, so this one gets the same treatment -- one pass over the data, one scale factor
    folded into its second matrix (rms 0.017 -> 1.0, and the loop then lands at 0.0123).

    两层随机投影加 `relu` 会把信号压到 RMS≈0.017，在这个尺度上固定学习率只会爬：实测 lr=0.05 走四十轮
    只把损失从 0.0774 挪到 0.0635，那说明的是替身而不是循环。真 encoder 的输出层是训出来的，替身也照做
    ——过一遍数据，把比例折进它的第二个矩阵（rms 0.017 → 1.0，循环随即落在 0.0123）。
    """
    features = _features(encoder, xs)
    rms = float(np.sqrt(np.mean(features.astype(np.float64) ** 2)))
    assert rms > 0.0, "the stand-in encoder produced no signal"
    encoder.slot(4)[:] = np.array(encoder.slot(4), copy=True) / np.float32(rms)


def _head():
    """The only trainable part: one `fc` layer from the encoder's features to a scalar."""
    slots = [
        {"elem_count": FEATURES},                                     # 0 features
        {"elem_count": FEATURES, "rows": 1, "cols": FEATURES, "is_parameter": 1},  # 1 w
        {"elem_count": 1},                                            # 2 y
    ]
    nodes = [{"op": "fc", "inputs": [0, 1], "outputs": [2]}]
    retain = 4 * ((FEATURES + 1) * 2 + FEATURES + FEATURES)
    graph = infr.Graph(slots, nodes, "STEP", 0, retain, 4 * FEATURES)
    graph.slot(1)[:] = np.zeros(FEATURES, dtype=np.float32)
    return graph


def _features(encoder, xs):
    """Run the frozen encoder over every sample and keep its features."""
    rows = []
    for sample in xs:
        encoder.slot(0)[:] = sample
        encoder.forward()
        rows.append(np.array(encoder.slot(6), copy=True))
    return np.stack(rows)


def run(verbose=True):
    """Returns a dict of the numbers the page quotes; raises AssertionError on a wrong loop."""
    xs, targets = _dataset()
    encoder = _encoder()
    head = _head()

    _normalise_features(encoder, xs)
    frozen = np.array(encoder.slot(1), copy=True)
    features = _features(encoder, xs)

    # What any linear head can reach on these features -- the loop has to get near it.
    best, *_ = np.linalg.lstsq(features, targets, rcond=None)
    best_loss = float(np.mean((features @ best - targets) ** 2))

    def mean_loss():
        """The loss of the head as it stands, over every sample, with no updates."""
        total = 0.0
        for index in range(SAMPLES):
            head.slot(0)[:] = features[index]
            head.forward()
            error = float(head.slot(2)[0]) - float(targets[index])
            total += error * error / SAMPLES
        return total

    # The baseline has to be measured **before** the first update. Taking it from the first epoch's
    # mean mixed "how bad it was" with "what it had already learned", and the resulting number was
    # so close to the final one that the convergence check could not mean anything.
    #
    # 基线必须在第一次更新**之前**量。取第一轮的均值把"原本多差"与"已经学了多少"混在一起，得到的
    # 数字离终点太近，收敛检查于是失去意义。
    initial = mean_loss()
    losses = []
    for _ in range(EPOCHS):
        for index in range(SAMPLES):
            head.slot(0)[:] = features[index]
            head.forward()
            error = float(head.slot(2)[0]) - float(targets[index])
            # d(err^2)/dy = 2 err, written into the last node's output gradient.
            head.grad(2)[0] = 2.0 * error
            head.backward()
            head.step(LEARNING_RATE)
        losses.append(mean_loss())

    final = losses[-1]

    # 1. The encoder did not move. Byte for byte, because an `EVAL` graph has no gradient buffers to
    #    move it with -- and asking for one has to be an error rather than a silent zero.
    assert np.array_equal(frozen, encoder.slot(1)), "the frozen encoder changed"
    try:
        encoder.grad(1)
        raise AssertionError("an EVAL graph handed out a gradient buffer")
    except ValueError:
        pass

    # 2. The loop converged, and to something near the best a linear head can do.
    #
    # The first bar here was "a tenth of where it started", which is **unreachable**: least squares
    # on the same features reaches 0.0109 from 0.0774, so asking for 0.0077 asks the loop to beat the
    # closed form. Measured on this data the loop lands at 1.13x the optimum, so the bars are "within
    # 1.5x of the best possible" and "at least 4x better than it started" -- both with margin, both
    # checkable, and neither satisfiable by a loop that merely drifts downwards.
    #
    # 这里的第一个判据原来是"降到起点的十分之一"，而那是**达不到**的：同样特征上的最小二乘从 0.0774
    # 只到 0.0109，要求 0.0077 等于要求循环打赢闭式解。实测本数据上循环落在最优的 1.13 倍，所以判据改成
    # "在最优的 1.5 倍以内"与"至少比起点好 4 倍"——都留有余量、都可核对，而且都不是"缓慢下降"能满足的。
    assert final < 1.5 * best_loss + 1e-6, f"{final:.6f} is not within 1.5x of the optimum {best_loss:.6f}"
    assert final < initial / 4.0, f"loss only fell from {initial:.6f} to {final:.6f}"

    legs = {"head": head.legs(), "encoder": encoder.legs()}
    if verbose:
        print(f"[adapt] samples {SAMPLES} features {FEATURES} epochs {EPOCHS}")
        print(f"[adapt] loss {initial:.6f} -> {final:.6f} (least squares {best_loss:.6f})")
        print(f"[adapt] head w {[round(float(v), 4) for v in head.slot(1)]}")
        print(f"[adapt] legs {legs}")
    return {
        "initial_loss": initial,
        "final_loss": final,
        "least_squares_loss": best_loss,
        "losses": losses,
        "legs": legs,
    }


if __name__ == "__main__":
    run()
