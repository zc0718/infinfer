#!/usr/bin/env python3
"""The third consumer: the same graph object, driven from Python.

Why this file exists
--------------------
The frozen case set has a page for it (4.2, "C / C++ / Python, one blob, the same answer") and until
this file existed the page was a stub: the CMake hook that runs this script only fires when the
package really ships an `infinfer_python` module, and the module was still the template's demo, so
"three consumers agree" had two consumers.

What it checks, and why each check can fail on its own:

  1. the module imports and registers kernels -- the template's module name was `fcpp_python`
     against CMake's `infinfer_python`, so an enabled build failed at *import*, not at link;
  2. a forward pass through a two-node graph equals the value computed here in pure Python, which
     makes this a third implementation rather than a second opinion about the library's own output;
  3. the slot accessors really are zero-copy views -- writing through numpy must be visible to the
     next forward, otherwise "drive it from Python" is a copy-with-extra-steps;
  4. one SGD step reproduces the closed-form gradient of a linear layer, and a short loop lowers
     the loss monotonically -- the same claim `graph_grad_mlp.cpp` makes in C++, reached through a
     different interface.

Runs under the `python_bindings` CTest that `test_package/CMakeLists.txt` adds, with `PYTHONPATH`
pointed at the built module.
"""

import math
import sys

try:
    import numpy as np
except ImportError:  # pragma: no cover - the message is the point
    print("[python] numpy is required by the consumer: python3 -m pip install numpy", file=sys.stderr)
    raise SystemExit(2)

import infinfer_python as infr

import test_adaptation_loop

FAILURES = []


def check(condition, message):
    if condition:
        print(f"[python] PASS {message}")
    else:
        print(f"[python] FAIL {message}", file=sys.stderr)
        FAILURES.append(message)


def status_ok(value, what):
    check(value == 0, f"{what} returned {infr.status_name(value)}")


def test_forward_matches_a_third_implementation():
    """mean(x) computed by the graph, against the same mean computed in pure Python."""
    # x -> sum -> mean, with 1/n as an ordinary input slot: the composition `grad_composed.cpp` uses.
    slots = [
        {"elem_count": 4},
        {"elem_count": 1},
        {"elem_count": 1},
        {"elem_count": 1},
    ]
    nodes = [
        {"op": "sum", "inputs": [0], "outputs": [1]},
        {"op": "scale", "inputs": [1, 2], "outputs": [3]},
    ]
    graph = infr.Graph(slots, nodes, "GRAD", 0, 512, 0)
    values = [0.5, -1.0, 0.25, 1.5]
    graph.slot(0)[:] = values
    graph.slot(2)[0] = 1.0 / len(values)
    status_ok(graph.forward(), "forward")
    expected = math.fsum(values) / len(values)
    check(abs(float(graph.slot(3)[0]) - expected) < 1e-6, f"mean {float(graph.slot(3)[0]):.6f} == {expected:.6f}")
    # The gradient of a mean is 1/n for every element, which the reverse pass has to produce.
    graph.grad(3)[0] = 1.0
    status_ok(graph.backward(), "backward")
    analytic = graph.grad(0)
    check(all(abs(float(a) - 0.25) < 1e-6 for a in analytic), f"mean gradient {list(analytic)} is 1/n")


def test_slots_are_views_not_copies():
    """A write through numpy has to reach the leg, or every claim about driving training from
    Python is about a copy."""
    slots = [{"elem_count": 3}, {"elem_count": 3}]
    nodes = [{"op": "relu", "inputs": [0], "outputs": [1]}]
    graph = infr.Graph(slots, nodes, "GRAD", 0, 256, 0)
    graph.slot(0)[:] = [-2.0, 0.5, 3.0]
    status_ok(graph.forward(), "forward")
    produced = [float(v) for v in graph.slot(1)]
    check(produced == [0.0, 0.5, 3.0], f"relu through the view: {produced}")
    # Writing to the output slot and re-reading it proves the view and the leg are one buffer.
    graph.slot(1)[0] = 42.0
    check(float(graph.slot(1)[0]) == 42.0, "a write through the view is visible on the next read")


def test_one_sgd_step_matches_the_closed_form():
    """A single `fc` layer over one sample: dW = dy x^T, dX = W^T dy, both in closed form."""
    x = [0.5, -1.0, 0.25]
    target = 1.0
    learning_rate = 0.1
    slots = [
        {"elem_count": 3},                      # 0 x
        {"elem_count": 3, "rows": 1, "cols": 3, "is_parameter": 1},  # 1 w
        {"elem_count": 1},                      # 2 y
        {"elem_count": 1},                      # 3 loss (the seed lives here)
    ]
    nodes = [
        {"op": "fc", "inputs": [0, 1], "outputs": [2]},
        {"op": "copy", "inputs": [2], "outputs": [3]},
    ]
    graph = infr.Graph(slots, nodes, "STEP", 0, 256, 16)
    weights = [0.2, -0.4, 0.1]
    graph.slot(0)[:] = x
    graph.slot(1)[:] = weights

    status_ok(graph.forward(), "forward")
    prediction = float(graph.slot(3)[0])
    error = prediction - target
    # d(0.5 e^2)/dy = e, written into the last node's output gradient.
    graph.grad(3)[0] = error
    status_ok(graph.backward(), "backward")

    analytic = [error * xi for xi in x]
    for index, (got, want) in enumerate(zip(graph.grad(1), analytic)):
        check(abs(float(got) - want) < 1e-6, f"dW[{index}] {float(got):.6f} == {want:.6f}")

    status_ok(graph.step(learning_rate), "step")
    for index, (old, gradient) in enumerate(zip(weights, analytic)):
        want = old - learning_rate * gradient
        check(abs(float(graph.slot(1)[index]) - want) < 1e-6, f"w[{index}] after the step is {want:.6f}")

    # And the error has to shrink -- comparing the new *prediction* against the old *error* would
    # pass while the head ran away from the target, which is how this check was first written.
    status_ok(graph.forward(), "forward after the step")
    new_error = float(graph.slot(3)[0]) - target
    check(abs(new_error) < abs(error), f"one step reduced the error from {error:.6f} to {new_error:.6f}")


def test_the_loop_converges():
    """Twenty steps on a fixed sample: the loss has to fall and stay fallen."""
    x = [0.5, -1.0, 0.25]
    target = 1.0
    slots = [
        {"elem_count": 3},
        {"elem_count": 3, "rows": 1, "cols": 3, "is_parameter": 1},
        {"elem_count": 1},
    ]
    nodes = [{"op": "fc", "inputs": [0, 1], "outputs": [2]}]
    graph = infr.Graph(slots, nodes, "STEP", 0, 256, 16)
    graph.slot(0)[:] = x
    graph.slot(1)[:] = [0.2, -0.4, 0.1]
    losses = []
    for _ in range(20):
        status_ok(graph.forward(), "forward")
        error = float(graph.slot(2)[0]) - target
        losses.append(0.5 * error * error)
        graph.grad(2)[0] = error
        status_ok(graph.backward(), "backward")
        status_ok(graph.step(0.3), "step")
    check(losses[-1] < losses[0], f"loss fell from {losses[0]:.6f} to {losses[-1]:.6f}")
    check(all(later <= earlier + 1e-7 for earlier, later in zip(losses, losses[1:])), "the loss never rose")
    # The budget the legs reported is the one `budget.json` carries for a 3-parameter head.
    legs = graph.legs()
    check(legs["persist"] == 12, f"persist leg {legs['persist']} B for 3 parameters")
    print(f"[python] losses {[round(value, 6) for value in losses]}")


def test_the_adaptation_loop_converges():
    """The shape the library is released for: a frozen encoder in an `EVAL` graph and a trainable
    head in a `STEP` graph, with the loop driven from here.

    Its own file, because it answers a different question than the four above: those check that
    Python and C++ agree about one graph, this one checks that a released model improves.
    """
    result = test_adaptation_loop.run(verbose=False)
    # The bars live in the loop (they were set from measurement there: 1.5x of the least-squares
    # optimum and 4x better than the starting loss); repeating them here with different numbers is
    # how the two copies disagreed within a minute of being written.
    #
    # 判据住在循环里（那里是量完再定的：最优的 1.5 倍、比起点好 4 倍）；在这里再写一份不同的数字，就是
    # 两份副本在写成后一分钟内开始互相矛盾的方式。
    check(
        result["final_loss"] < 1.5 * result["least_squares_loss"] + 1e-6,
        f"within 1.5x of the best linear head ({result['final_loss']:.6f} vs {result['least_squares_loss']:.6f})",
    )
    check(result["final_loss"] < result["initial_loss"] / 4.0, "the adaptation loop converged")


def main():
    status_ok(infr.kernel_init(), "kernel_init")
    status_ok(infr.kernel_register_grad(), "kernel_register_grad")
    test_forward_matches_a_third_implementation()
    test_slots_are_views_not_copies()
    test_one_sgd_step_matches_the_closed_form()
    test_the_loop_converges()
    test_the_adaptation_loop_converges()
    if FAILURES:
        print(f"[python] {len(FAILURES)} check(s) FAILED", file=sys.stderr)
        return 1
    print("[python] OK (five checks, each able to fail on its own)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
