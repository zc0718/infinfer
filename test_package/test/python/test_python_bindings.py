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
import os
import pathlib
import subprocess
import sys

try:
    import numpy as np
except ImportError:  # pragma: no cover - the message is the point
    print("[python] numpy is required by the consumer: python3 -m pip install numpy", file=sys.stderr)
    raise SystemExit(2)

# The conversion entry points are a lazy trampoline into the python package that ships **beside** the
# module (`api/`), not inside it: the importer needs `onnx`, and a C++ module that linked it would
# make every consumer of an `.infr` pay for a file format they never read. The package goes on the
# path here rather than in the CTest environment, because that environment line belongs to the
# template's own `test_package/CMakeLists.txt` and this file does not -- a fork that lives in a file
# the template does not own costs the scaffold contract nothing.
#
# 转换入口是对**模块旁边**那个 Python 包（`api/`）的惰性跳板，而不是模块内部：导入器需要 `onnx`，
# 而链了它的 C++ 模块会让每个 `.infr` 消费者为一个他永远不读的文件格式付钱。这个包在**本文件里**
# 上路径，而不是在 CTest 的环境变量里，因为那一行属于模板自己的 `test_package/CMakeLists.txt`，
# 而这个文件不属于模板——一份放在模板不拥有的文件里的分叉，对 scaffold 契约不花任何代价。
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "api"))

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


def _cli_env():
    env = os.environ.copy()
    paths = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    api_dir = str(pathlib.Path(__file__).resolve().parents[3] / "api")
    if api_dir not in paths:
        paths.append(api_dir)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def check_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "infinfer_import", "--help"],
        env=_cli_env(), capture_output=True, text=True)
    check(result.returncode == 0 and "onnx-check" in result.stdout and
          "onnx-to-infr" in result.stdout,
          "python -m infinfer_import --help lists the conversion commands")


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


def test_dtype_views_use_each_slots_numpy_type():
    """`slot(i)` must expose the slot's own dtype and stride, not always float32.

    The binding used to return `py::array_t<float>` for every slot, which silently reinterpreted
    int8/uint8/int16 fields and gave a stride four times too large. The extra slots below are not
    read by the relu node -- they exist to check the view mapping for every dtype the C ABI knows.
    BF16 is mapped to raw `uint16` bits because NumPy has no standard bfloat16 dtype; converting
    those bits to float is `infr_bf16_to_f32`'s job, not the view's.
    """
    slots = [
        {"elem_count": 2},
        {"elem_count": 2},
        {"elem_count": 2, "dtype": 2},  # I8
        {"elem_count": 2, "dtype": 3},  # U8
        {"elem_count": 2, "dtype": 4},  # I16
        {"elem_count": 2, "dtype": 5},  # I32
        {"elem_count": 2, "dtype": 6},  # F16
        {"elem_count": 2, "dtype": 7},  # BF16 (raw bits)
    ]
    graph = infr.Graph(slots, [{"op": "relu", "inputs": [0], "outputs": [1]}], "EVAL", 512, 0, 0)
    expected = {
        0: np.float32, 1: np.float32, 2: np.int8, 3: np.uint8,
        4: np.int16, 5: np.int32, 6: np.float16, 7: np.uint16,
    }
    for index, dtype in expected.items():
        view = graph.slot(index)
        check(view.dtype == np.dtype(dtype),
              f"slot {index} view dtype {view.dtype} == {np.dtype(dtype)}")
        check(view.shape == (2,) and view.itemsize == np.dtype(dtype).itemsize,
              f"slot {index} view has 2 elements of {np.dtype(dtype).itemsize} B")
    graph.slot(6)[:] = np.array([1.5, -0.25], dtype=np.float16)
    check(list(graph.slot(6)) == [np.float16(1.5), np.float16(-0.25)],
          "f16 view preserves narrow float values")
    graph.slot(7)[:] = np.array([0x3F80, 0x4000], dtype=np.uint16)
    check(list(graph.slot(7)) == [0x3F80, 0x4000],
          "bf16 view exposes the raw 16-bit payload as uint16")
    graph.slot(2)[:] = np.array([-128, 127], dtype=np.int8)
    check(list(graph.slot(2)) == [-128, 127], "i8 view round-trips its bytes")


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


def check_onnx_import():
    """The conversion entry points exist on the module and refuse honestly.

    The importer itself needs `onnx`, which is **not** a dependency of this library -- so this check
    asserts the two things that must hold either way: the names are there, and when the dependency
    is missing the message says what to install. When `onnx` happens to be present it does the round
    trip as well, because a trampoline that only raises is a name, not a capability.
    """
    check(hasattr(infr, "onnx_check") and hasattr(infr, "onnx_to_infr"),
          "onnx_check/onnx_to_infr are on the module")
    try:
        import onnx  # noqa: F401
    except ImportError:
        try:
            infr.onnx_check("nothing.onnx")
            check(False, "onnx_check without onnx should have raised")
        except RuntimeError as error:
            check("pip install onnx" in str(error),
                  f"without onnx the message says what to install ({error})")
        return

    import tempfile
    import numpy as np
    from onnx import TensorProto, helper

    work = tempfile.mkdtemp(prefix="infr-onnx-")
    src = f"{work}/probe.onnx"
    dst = f"{work}/probe.infr"
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 8, 8])
    w = helper.make_tensor("w", TensorProto.FLOAT, [2, 3, 3, 3],
                           (np.arange(54, dtype=np.float32) * 0.01).tobytes(), raw=True)
    graph = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])],
                              "probe", [x], [y], [w])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), src)
    check(infr.onnx_check(src) == [], "onnx_check accepts a Conv the library implements")
    written = infr.onnx_to_infr(src, dst)
    check(written > 0 and written == len(open(dst, "rb").read()),
          f"onnx_to_infr wrote {written} B")
    cli_dst = f"{work}/probe_cli.infr"
    cli_check = subprocess.run(
        [sys.executable, "-m", "infinfer_import", "onnx-check", src],
        env=_cli_env(), capture_output=True, text=True)
    check(cli_check.returncode == 0 and "inside the subset" in cli_check.stdout,
          "CLI onnx-check accepts a Conv the library implements")
    cli_convert = subprocess.run(
        [sys.executable, "-m", "infinfer_import", "onnx-to-infr", src, cli_dst],
        env=_cli_env(), capture_output=True, text=True)
    check(cli_convert.returncode == 0 and
          pathlib.Path(cli_dst).read_bytes() == pathlib.Path(dst).read_bytes(),
          "CLI onnx-to-infr writes the same .infr as the public API")
    bad_src = f"{work}/bad.onnx"
    bad_y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])
    bad_graph = helper.make_graph([helper.make_node("Sinh", ["x"], ["y"])], "bad", [x], [bad_y])
    onnx.save(helper.make_model(bad_graph, opset_imports=[helper.make_opsetid("", 13)]), bad_src)
    cli_refuse = subprocess.run(
        [sys.executable, "-m", "infinfer_import", "onnx-check", bad_src],
        env=_cli_env(), capture_output=True, text=True)
    check(cli_refuse.returncode == 1 and "Sinh" in cli_refuse.stderr,
          "CLI onnx-check reports an unsupported operator by name")
    # `inspect` decodes the image with the C reader the library ships, so this asserts something
    # about the file rather than about the writer agreeing with itself. `load` is deliberately not
    # used here: putting a whole graph's constants into the executable's legs is a separate open
    # item, and a conversion test should not depend on it.
    #
    # `inspect` 用库自带的 C 读取器解码，所以这条断言说的是文件，而不是"写器跟自己一致"。这里刻意
    # 不用 `load`：把整张图的常量放进执行器的腿是另一个未结项，转换测试不该依赖它。
    version, nodes, slots = infr.inspect(dst)
    # A Conv with a weight initialiser is two records, not one: the graph needs an `input` node to
    # say where it starts. Expecting one node here was wrong, and the assertion said so by printing
    # what it actually found instead of just failing.
    #
    # 带权重初始值的 Conv 是**两条**记录而不是一条：图需要一个 `input` 节点说明它从哪里开始。这里
    # 期望一个节点是错的，而断言是把实际找到的东西打印出来，而不是只报一个失败。
    check((version, nodes) == (2, 2) and slots >= 3,
          f"the image it wrote decodes as v{version}, {nodes} node(s), {slots} slot(s)")


def check_onnx_round_trip():
    """`onnx -> infr -> onnx`, judged by numbers rather than by file shape.

    The exported model is run next to the original under onnxruntime and the two outputs are
    compared. That is the only check that can catch the mistake this export makes possible: a blob
    stores 4-D tensors NHWC and filters `[out, kh, kw, in]`, ONNX wants NCHW and `[out, in, kh, kw]`,
    and getting that transposition wrong changes no shape and no file size -- only the numbers.
    """
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper
    except ImportError:
        check(True, "round trip: skipped, onnx/onnxruntime are not installed here")
        return

    import tempfile
    from pathlib import Path

    work = Path(tempfile.mkdtemp(prefix="infr-rt-"))
    src, blob, back = work / "m.onnx", work / "m.infr", work / "back.onnx"
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 5, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 8, 8])
    w = helper.make_tensor("w", TensorProto.FLOAT, [2, 5, 3, 3],
                           (np.arange(90, dtype=np.float32) * 0.01 - 0.45).tobytes(), raw=True)
    graph = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])],
                              "m", [x], [y], [w])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(src))

    infr.onnx_to_infr(str(src), str(blob))
    infr.infr_to_onnx(str(blob), str(back))

    sample = np.random.RandomState(7).randn(1, 5, 8, 8).astype(np.float32)
    before = ort.InferenceSession(str(src)).run(None, {"x": sample})[0]
    after = ort.InferenceSession(str(back)).run(None, {"x": sample})[0]
    delta = float(np.abs(before - after).max())
    check(before.shape == after.shape and delta == 0.0,
          f"round trip: onnx -> infr -> onnx reproduces the output exactly (max |diff| {delta:g})")


def check_loader():
    """`load()`: build a graph straight out of an `.infr` image, in C++, and run it.

    The image is produced here by `onnx_to_infr`, so this walks the whole chain: import a model,
    load the image, run a forward pass, and compare it against a convolution written out in numpy.
    Two refusals used to sit on this path and each announced itself as a different status: a graph
    whose `conv2d` had no typed parameters, and -- once that was fixed -- a forward pass that kept
    answering BUFFER_TOO_SMALL at any workspace size because the graph was holding a pointer to a
    leg that lived on a constructor's stack frame.

    `ONNX`'s Conv is NCHW, `pads=[1,1,1,1]`, and the image below declares `y` as `[1, 2, 8, 8]`.
    """
    try:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper
    except ImportError:
        check(True, "load(): skipped, onnx is not installed here")
        return

    import tempfile
    from pathlib import Path

    work = Path(tempfile.mkdtemp(prefix="infr-load-"))
    src, blob = work / "m.onnx", work / "m.infr"
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 8, 8])
    weights = (np.arange(54, dtype=np.float32) * 0.01).reshape(2, 3, 3, 3)
    w = helper.make_tensor("w", TensorProto.FLOAT, [2, 3, 3, 3], weights.tobytes(), raw=True)
    graph = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])],
                              "m", [x], [y], [w])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(src))
    infr.onnx_to_infr(str(src), str(blob))

    loaded = infr.load(str(blob))
    check(loaded.node_count == 2 and loaded.slot_count == 3,
          f"load(): {loaded.node_count} node(s), {loaded.slot_count} slot(s) from the imported image")
    # The graph's input is slot 0 and it is a zero-copy view, so feeding it is a numpy write.
    # **In the image's own layout**: `.infr` stores tensors NHWC, so a numpy array written in
    # NCHW order would still be 192 correct-looking floats in the wrong places -- which is what
    # the first version of this check did, and it read as a kernel defect for a while.
    # 图的输入是槽 0，而且是零拷贝视图，所以喂数据就是一次 numpy 写。**按映像自己的布局**：
    # `.infr` 存的是 NHWC，用 NCHW 顺序写进去仍然是 192 个看着对的浮点数、只是位置全错——这个
    # 检查的第一版正是如此，一度被读成内核缺陷。
    source = np.arange(192, dtype=np.float32).reshape(1, 8, 8, 3) * 0.01
    loaded.slot(0)[...] = source.reshape(-1)
    status = loaded.forward()
    check(status == 0, f"load(): forward returned {infr.status_name(status)}")
    if status != 0:
        return

    # Reference: a correlation over the padded NHWC input with the filter in OHWI, the layout the
    # header names -- written the long way so it shares nothing with the importer or the kernel.
    # 参考实现：在补零后的 NHWC 输入上做相关，滤波器按头文件写明的 OHWI——逐项写出，与导入器和内核
    # 不共用任何东西。
    weights_ohwi = weights.transpose(0, 2, 3, 1)
    padded = np.zeros((10, 10, 3), dtype=np.float32)
    padded[1:9, 1:9, :] = source[0]
    expected = np.zeros((8, 8, 2), dtype=np.float32)
    for oh in range(8):
        for ow in range(8):
            for co in range(2):
                expected[oh, ow, co] = float(np.sum(padded[oh:oh + 3, ow:ow + 3, :] * weights_ohwi[co]))
    # The output slot is the one that is neither the input nor the filter; pick it by size rather
    # than by position so a reordering of the image is not mistaken for a wrong answer.
    # 输出槽既不是输入也不是滤波器；按大小挑而不是按位置挑，免得映像重排被误读成答错。
    out_index = next(i for i in range(loaded.slot_count) if loaded.slot(i).size == 8 * 8 * 2)
    produced = np.asarray(loaded.slot(out_index)).reshape(8, 8, 2)
    difference = float(np.max(np.abs(produced - expected)))
    check(difference <= 1e-5,
          f"load(): the loaded graph convolves like the reference (max |diff| = {difference:.3g})")


def _onnx_tools():
    """The three things every import check needs, or `None` when onnx is absent.

    每个导入检查都需要的三样东西；onnx 不在时返回 `None`。
    """
    try:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError:
        return None
    return np, onnx, TensorProto, helper, numpy_helper


def check_loader_kinds():
    """Every operator kind the importer emits, loaded and compared against numpy.

    Why this check exists separately from `check_loader`: that one proves the *chain* (import ->
    load -> forward) on one convolution, and the chain being green says nothing about the other
    operator kinds -- a node whose `params` is null is refused, but a node whose `params` is
    translated **onto the wrong axis** loads, runs, and returns a plausible picture. Two of these
    were wrong on the day this was written: `Pad` and `Transpose` were packed with the ONNX (NCHW)
    axis numbers and then applied to the NHWC image the blob stores, which both of them had done
    since they were written because every committed fixture happened to be symmetric.

    So each case here is asymmetric on purpose -- a ramp input, an odd pad, a non-identity perm --
    and the expectation is computed in numpy from the definition rather than from the library.

    这个检查和 `check_loader` 存在的理由不同：那个只证明**链路**（导入 → 加载 → 前向）在一处卷积
    上通了，而链路绿这件事对其余算子种类什么也没说——`params` 为空的节点会被拒，但 **params 被翻译
    到错轴**上 的节点会加载、会跑、会返回一张像样的图。写这个检查的那天就有两个是错的：`Pad` 与
    `Transpose` 用 ONNX（NCHW）轴号打包、再套到 blob 所存的 NHWC 像上，而它们从写下来起就是这样，
    因为每一份已提交的夹具恰好都是对称的。所以这里每个用例都刻意不对称——斜坡输入、奇数的填充、
    非恒等置换——期望值在 numpy 里按定义算，不取自本库。
    """
    tools = _onnx_tools()
    if tools is None:
        check(True, "loader kinds: skipped, onnx is not installed here")
        return

    import tempfile
    from pathlib import Path

    np, onnx, TensorProto, helper, numpy_helper = tools
    work = Path(tempfile.mkdtemp(prefix="infr-kinds-"))

    def vi(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    def model(nodes, inputs, outputs, inits=(), opset=13):
        return helper.make_model(helper.make_graph(nodes, "m", inputs, outputs, list(inits)),
                                 opset_imports=[helper.make_opsetid("", opset)])

    def run(name, build, reference, nchw=(1, 3, 8, 8)):
        """Import, load, run, and compare in NHWC -- the layout the image declares."""
        src, blob = work / f"{name}.onnx", work / f"{name}.infr"
        onnx.save(build(), str(src))
        infr.onnx_to_infr(str(src), str(blob))
        loaded = infr.load(str(blob))
        # The graph is NHWC; the model is NCHW. The same numbers in a different order, which is
        # exactly the mistake this check is built to catch if the library makes it.
        # 图是 NHWC、模型是 NCHW：同一批数字换个顺序。库若搞错，这个检查就是为抓它而建。
        ramp = (np.arange(int(np.prod(nchw)), dtype=np.float32) * 0.01 - 0.5).reshape(nchw)
        source = np.ascontiguousarray(ramp.transpose(0, 2, 3, 1))
        loaded.slot(0)[...] = source.reshape(-1)
        status = loaded.forward()
        if status != 0:
            check(False, f"loader kinds: {name} forward returned {infr.status_name(status)}")
            return
        expected = np.asarray(reference(source), dtype=np.float32)
        out_index = next(i for i in range(1, loaded.slot_count)
                         if loaded.slot(i).size == expected.size)
        difference = float(np.max(np.abs(np.asarray(loaded.slot(out_index)).ravel() -
                                         expected.ravel())))
        check(difference <= 1e-5,
              f"loader kinds: {name} matches its definition (max |diff| = {difference:.3g})")

    def conv(weights, act=None):
        def build():
            w = numpy_helper.from_array(weights, "w")
            nodes = [helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1])]
            if act is not None:
                nodes.append(helper.make_node(act, ["c"], ["y"]))
                out = "y"
            else:
                out = "c"
            return model(nodes, [vi("x", [1, 3, 8, 8])], [vi(out, [1, 2, 8, 8])], [w])
        return build

    def convolve(source, weights):
        """A correlation over the zero-padded NHWC input, filter in OHWI."""
        padded = np.zeros((10, 10, 3), np.float32)
        padded[1:9, 1:9, :] = source[0]
        out = np.zeros((8, 8, weights.shape[0]), np.float32)
        for oh in range(8):
            for ow in range(8):
                for co in range(weights.shape[0]):
                    out[oh, ow, co] = float(np.sum(padded[oh:oh + 3, ow:ow + 3, :] * weights[co]))
        return out

    weights = (np.arange(54, dtype=np.float32) * 0.01 - 3.0).reshape(2, 3, 3, 3)  # NCHW of OHWI
    ohwi = np.ascontiguousarray(weights.transpose(0, 2, 3, 1))
    run("Conv", conv(weights), lambda x: convolve(x, ohwi))
    negative = np.full((2, 3, 3, 3), -0.5, np.float32)
    run("Conv+Relu", conv(negative, "Relu"),
        lambda x: np.maximum(convolve(x, np.ascontiguousarray(negative.transpose(0, 2, 3, 1))), 0.0))

    def maxpool():
        return model([helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2],
                                       pads=[1, 1, 1, 1])],
                     [vi("x", [1, 3, 8, 8])], [vi("y", [1, 3, 4, 4])])

    def pooling(source):
        padded = np.full((10, 10, 3), -np.inf, np.float32)
        padded[1:9, 1:9, :] = source[0]
        out = np.zeros((4, 4, 3), np.float32)
        for oh in range(4):
            for ow in range(4):
                for c in range(3):
                    out[oh, ow, c] = np.max(padded[oh * 2:oh * 2 + 3, ow * 2:ow * 2 + 3, c])
        return out
    run("MaxPool", maxpool, pooling)

    def gap():
        return model([helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                     [vi("x", [1, 3, 8, 8])], [vi("y", [1, 3, 1, 1])])
    run("GlobalAvgPool", gap, lambda x: np.mean(x, axis=(1, 2), keepdims=True))

    def binary(op, apply):
        def build():
            constant = np.arange(192, dtype=np.float32).reshape(1, 3, 8, 8) * 0.01 + 1.0
            k = numpy_helper.from_array(constant, "k")
            return model([helper.make_node(op, ["x", "k"], ["y"])],
                         [vi("x", [1, 3, 8, 8])], [vi("y", [1, 3, 8, 8])], [k])
        other = np.ascontiguousarray(
            (np.arange(192, dtype=np.float32) * 0.01 + 1.0).reshape(1, 3, 8, 8).transpose(0, 2, 3, 1))
        run(op, build, lambda x: apply(x, other))

    binary("Mul", np.multiply)
    binary("Add", np.add)
    binary("Sub", np.subtract)
    binary("Div", np.divide)
    binary("Max", np.maximum)
    binary("Min", np.minimum)

    def slice_():
        # ONNX slices NCHW axis 2 (height), start 1 end 7 step 2 -> NHWC axis 1.
        s = numpy_helper.from_array(np.array([1], np.int64), "s")
        e = numpy_helper.from_array(np.array([7], np.int64), "e")
        a = numpy_helper.from_array(np.array([2], np.int64), "a")
        st = numpy_helper.from_array(np.array([2], np.int64), "st")
        return model([helper.make_node("Slice", ["x", "s", "e", "a", "st"], ["y"])],
                     [vi("x", [1, 3, 8, 8])], [vi("y", [1, 3, 3, 8])], [s, e, a, st])
    run("Slice", slice_, lambda x: x[:, 1:7:2, :, :])

    def transpose():
        # `perm=(0,1,3,2)` swaps height and width in NCHW; on NHWC axes that is `(0,2,1,3)`.
        return model([helper.make_node("Transpose", ["x"], ["y"], perm=[0, 1, 3, 2])],
                     [vi("x", [1, 3, 8, 4])], [vi("y", [1, 3, 4, 8])])
    run("Transpose", transpose, lambda x: np.swapaxes(x, 1, 2), nchw=(1, 3, 8, 4))

    def concat():
        return model([helper.make_node("Concat", ["x", "x"], ["y"], axis=1)],
                     [vi("x", [1, 3, 8, 8])], [vi("y", [1, 6, 8, 8])])
    run("Concat", concat, lambda x: np.concatenate([x, x], axis=3))

    def resize():
        s = numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 1.5], np.float32), "s")
        return model([helper.make_node("Resize", ["x", "", "s"], ["y"], mode="nearest",
                                       nearest_mode="floor",
                                       coordinate_transformation_mode="asymmetric")],
                     [vi("x", [1, 3, 8, 8])], [vi("y", [1, 3, 16, 12])], [s])

    def upsample(source):
        height, width = source.shape[1:3]
        rows = (np.arange(height * 2) // 2)
        cols = (np.arange(int(width * 1.5)) // 1.5).astype(int)
        return source[:, rows][:, :, cols]
    run("Resize", resize, upsample)

    def softmax():
        # ONNX softmax over NCHW axis 1 (channels) is NHWC axis 3.
        return model([helper.make_node("Softmax", ["x"], ["y"], axis=1)],
                     [vi("x", [1, 3, 8, 8])], [vi("y", [1, 3, 8, 8])])

    def softmax_reference(source):
        shifted = source - np.max(source, axis=3, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / np.sum(exponentiated, axis=3, keepdims=True)
    run("Softmax", softmax, softmax_reference)

    def pad():
        # NCHW pads [N, C, H, W] before/after -> NHWC [N, H, W, C]: odd on both sides.
        p = numpy_helper.from_array(np.array([0, 0, 1, 2, 0, 0, 2, 1], np.int64), "p")
        return model([helper.make_node("Pad", ["x", "p"], ["y"])],
                     [vi("x", [1, 3, 8, 8])], [vi("y", [1, 3, 11, 11])], [p])
    run("Pad", pad, lambda x: np.pad(x, ((0, 0), (1, 2), (2, 1), (0, 0))))

    # --- the fused activations, which the loader has to build out of existing kernels -----------
    # `infr_activation_*` has bodies for every activation the image can name, but a *graph node*
    # can only name a **kernel**, and the registry has no row for `relu6`, `hard_swish`,
    # `hard_sigmoid`, `silu` or `relu_n1_to_1`. So a loaded node's activation becomes a short
    # chain (`relu6` is `min(max(x, 0), 6)`), and each case here checks the composition against
    # the definition rather than against itself.
    # 融合激活：`infr_activation_*` 对映像能点名的每一种激活都有本体，但**图节点**只能点名
    # **内核**，而注册表里没有 `relu6`、`hard_swish`、`hard_sigmoid`、`silu`、`relu_n1_to_1` 的行。
    # 所以加载出来的节点的激活变成一条短链（`relu6` 就是 `min(max(x, 0), 6)`），这里每个用例都用
    # 定义而不是用它自己去核对这条链。
    def hard_sigmoid(values):
        return np.clip(values / 6.0 + 0.5, 0.0, 1.0)

    def charged(kind, opset=13, extra=()):
        def build():
            w = numpy_helper.from_array(weights, "w")
            low = numpy_helper.from_array(np.float32(0.0), "low")
            high = numpy_helper.from_array(np.float32(6.0), "high")
            nodes = [helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1])]
            if kind == "Clip":
                nodes.append(helper.make_node("Clip", ["c", "low", "high"], ["y"]))
            elif kind == "silu":
                nodes.append(helper.make_node("Sigmoid", ["c"], ["s"]))
                nodes.append(helper.make_node("Mul", ["c", "s"], ["y"]))
            elif kind == "HardSigmoid":
                # ONNX's default is `alpha = 0.2`, a different function; the importer accepts only
                # `1/6, 0.5`, which is `relu6(x + 3) / 6`. Spelled out so the fixture says which
                # function it means.
                # ONNX 的默认值是 `alpha = 0.2`，那是另一个函数；导入器只接受 `1/6, 0.5`，也就是
                # `relu6(x + 3) / 6`。写出来，夹具才说清它指的是哪个函数。
                nodes.append(helper.make_node("HardSigmoid", ["c"], ["y"], alpha=1.0 / 6.0, beta=0.5))
            else:
                nodes.append(helper.make_node(kind, ["c"], ["y"]))
            return model(nodes, [vi("x", [1, 3, 8, 8])], [vi("y", [1, 2, 8, 8])],
                         [w, low, high] + list(extra), opset=opset)
        return build

    run("Relu", charged("Relu"), lambda x: np.maximum(convolve(x, ohwi), 0.0))
    run("Relu6", charged("Clip"), lambda x: np.clip(convolve(x, ohwi), 0.0, 6.0))
    run("HardSigmoid", charged("HardSigmoid"), lambda x: hard_sigmoid(convolve(x, ohwi)))
    run("HardSwish", charged("HardSwish", opset=14),
        lambda x: convolve(x, ohwi) * hard_sigmoid(convolve(x, ohwi)))
    run("silu", charged("silu"),
        lambda x: convolve(x, ohwi) / (1.0 + np.exp(-convolve(x, ohwi))))


def main():
    check_cli_help()
    check_onnx_import()
    status_ok(infr.kernel_init(), "kernel_init")
    status_ok(infr.kernel_register_grad(), "kernel_register_grad")
    check_loader()
    check_loader_kinds()
    check_onnx_round_trip()
    test_forward_matches_a_third_implementation()
    test_slots_are_views_not_copies()
    test_dtype_views_use_each_slots_numpy_type()
    test_one_sgd_step_matches_the_closed_form()
    test_the_loop_converges()
    test_the_adaptation_loop_converges()
    if FAILURES:
        print(f"[python] {len(FAILURES)} check(s) FAILED", file=sys.stderr)
        return 1
    print("[python] OK (each check is able to fail on its own)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
