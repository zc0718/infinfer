#!/usr/bin/env python3
"""How far the graph's differentiability actually reaches -- measured, not asserted.

M6 shipped a reverse pass and eleven kernels with a proven gradient. "The graph is
differentiable" then meant whatever the reader imagined, and what a reader imagines
is an MLP, because an MLP is what the eleven kernels happen to cover: `fc`, the
elementwise set, `mean` and `softmax`. The first time the radius was measured
(2026-12-07) it was **23 of the 71 models this library can run** -- the other 48
could be executed and could not be trained, and nothing said so.

So this gate holds three numbers, all derived from the same two inputs: the cached
operator histogram of the model corpus and the matrix's `grad` column.

  R   models the library can **run**: every operator they use is a row of
      `matrix.yml`. A model blocked by a missing *forward* operator is not a
      training failure and is excluded rather than counted against the radius --
      mixing the two would let "we cannot run it" hide inside "we cannot train it".
  D   of those, the models whose every operator has `grad: done`.
  U   of those, the models that also **have a weight to train** -- at least one of
      `fc` / `conv2d` / `dwconv2d`.

`U` is the number that means something, and the first version of this file did not
have it: it reported `D = 23 of 71` and called that the trainable radius. Twenty of
those twenty-three are graphs whose only operator is `add` -- nothing to train, and
counting them made the radius look seven times larger than it was (**3** of 71).
A graph with no weight is not a small model, it is not a model. `D` is still printed
because the gap between it and `U` is the flattering part, and hiding it would make
the flattering easy to repeat.

`D` and `U` are recorded in the histogram file and must match exactly. A drop means
a gradient was withdrawn; a rise means the recorded number is stale. Both are red,
and both print the value to write down -- the same contract `reuse_gate.py` holds
its ledger to, for the same reason: a number nobody re-derives drifts, and a number
that may be edited to match reality is not a measurement.

The histogram is cached in the tree on purpose. The corpus lives under
`workspace/referential_repos/`, which is local-only, so a gate that read it
directly would either fail in CI or pass there by accident. `--refresh` regenerates
the cache from the corpus and prints the digest; the cache carries that digest and
the model count, so a stale cache is visible rather than silent.

ADR-012 要求"复用率"必须由门禁复算，而不是由感觉给。这条门禁对"图可微的半径"
做同一件事：M6 之后"图可微"只是"矩阵里那些 `grad: done` 的行"的人话版本，而读者
心里的那张图是 MLP——因为那十一个内核正好只覆盖 MLP。第一次实测是 **23/71**：能跑
的模型里三分之二能执行、不能训，而没有任何东西说过这件事。

本门禁守住三个数，都由同一组输入算出：缓存的语料算子直方图 + 矩阵的 `grad` 列。
**R** = 能跑的模型数；**D** = 其中每个算子的 `grad` 都是 `done` 的；**U** = 其中
**还有权重可训**的（至少一个 `fc`/`conv2d`/`dwconv2d`）。

**U 才是有意义的那个数，而这个文件的第一版没有它**：它报 `D = 23/71` 并把它叫作可训
半径。那 23 个里有 20 个只有一个 `add` 算子——没有权重可训，把它们算进去让半径看起来
比实际大七倍（真实是 **3/71**）。没有权重的图不是小模型，它不是模型。`D` 仍然打印，
因为**它与 `U` 之间的差距就是美化的那部分**，藏起来等于让下一次美化很容易重演。直方图缓存在树里是刻意的：语料在 `workspace/`
下、不入库，门禁直接读它就会在 CI 里失败或者在这里意外通过；`--refresh` 从语料重建
缓存并打印摘要，缓存带着模型数与摘要，于是"缓存过期"是看得见的。

Usage:
    python3 .github/project/grad_coverage_gate.py             # check (the gate)
    python3 .github/project/grad_coverage_gate.py --table      # per-operator marginal value
    python3 .github/project/grad_coverage_gate.py --next       # which reversible row next
    python3 .github/project/grad_coverage_gate.py --refresh    # rebuild the cache from the corpus
    python3 .github/project/grad_coverage_gate.py --selftest   # prove each rule can fail
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HISTOGRAM = Path(__file__).resolve().parent / "qa" / "prep" / "tflite_op_histogram.json"
AUDIT = Path(__file__).resolve().parent / "qa" / "prep" / "tflite_subset_audit.py"
CORPUS = ROOT / "workspace" / "referential_repos"

# The operators a backward could plausibly be added for, cheapest-yield first is not
# the order that matters -- the greedy loop finds its own order. What matters is that
# the list is *of our own rows*: an entry the matrix does not have is a forward gap,
# not a gradient gap, and would silently inflate the curve.
# 可以补反向的候选只从**我们自己的行**里取：矩阵里没有的条目是前向缺口，不是梯度缺口。

GATE = "grad-coverage"

# A model needs one of these to have anything to train. Without it the graph is a
# chain of arithmetic over its own inputs, and calling that "trainable" is counting
# the shape of a computation, not the possibility of learning.
# 模型必须至少有一个这些算子才有可训的东西；否则它只是一串对输入的算术，把它算进
# "可训"等于在计算的形状，而不是学习的可能。
WEIGHT_OPS = frozenset({"fc", "conv2d", "dwconv2d"})

# A model needs one of these to have anything to train. Without it the graph is a
# chain of arithmetic over its own inputs, and calling that "trainable" is counting
# the shape of a computation, not the possibility of learning.
# 模型必须至少有一个这些算子才有可训的东西；否则它只是一串对输入的算术，把它算进
# "可训"等于在数计算的形状，而不是学习的可能。
WEIGHT_OPS = frozenset({"fc", "conv2d", "dwconv2d"})


def load_audit():
    """Import the audit tool so the TFLite op vocabulary has one definition."""
    spec = importlib.util.spec_from_file_location("tflite_subset_audit", AUDIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_matrix_sections(matrix_path=None):
    """`(kernels, composed, both)` as `name -> grad status`.

    The split is load-bearing rather than tidy. A node in a graph is dispatched by asking the kernel
    registry for a body by name; a **composed** row has no body (`matrix.yml` says so in its own
    header), so a graph cannot run one -- `conv2d`, `mean`, `softmax` and the rest are reachable
    only by calling their routine directly, or by a caller expanding them into nodes by hand.
    Treating "it is a matrix row" as "a graph can run it" is what made the first version of this
    gate report a radius that no graph could reach.
    """
    import yaml

    path = Path(matrix_path) if matrix_path else ROOT / "src" / "kernel" / "matrix.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    kernels = {name: entry.get("grad") for name, entry in (data.get("kernels") or {}).items()}
    composed = {name: entry.get("grad") for name, entry in (data.get("composed") or {}).items()}
    # `kernels` is the **graph-dispatchable** vocabulary, and that stopped being the same thing as
    # "rows under `kernels:`" the moment a composed operator could carry its geometry in a node's
    # `params`. `node: true` is a composed row saying so, and the census has to read it: otherwise a
    # model whose operators are all dispatchable is still counted as blocked, and the number that is
    # supposed to be a measurement becomes a stale guess.
    #
    # `kernels` 是**图可派发**的词汇，而在"组合算子可以把几何放进节点的 `params`"之后，它就不再等于
    # "`kernels:` 节下的行"了。`node: true` 就是组合行在说明这件事，普查必须读它：否则一个算子全部
    # 可派发的模型仍会被计成被挡住，而这个本该是测量的数字会变��一个过时的猜想。
    dispatchable = dict(kernels)
    dispatchable.update({name: entry.get("grad") for name, entry in (data.get("composed") or {}).items()
                         if entry.get("node")})
    return dispatchable, composed, {**kernels, **composed}


def load_matrix_grad(matrix_path=None):
    """`name -> grad status` over both sections (kept for callers that only need the union)."""
    return load_matrix_sections(matrix_path)[2]


def map_ops(model_ops, names):
    """A model's operator set in our vocabulary.

    An entry may be a **tuple**: a lowered operator stands for every operator it becomes, and
    mapping it to just one of them would credit a model with an operator it does not use while
    hiding the one it does.

    一条目可以是**元组**：被降级的算子代表它变成的每一个算子；只映射到其中一个，会让模型凭空多出一个
    它没用过的算子，同时藏起它真正用的那个。
    """
    mapped = set()
    for op in model_ops:
        entry = names.get(op)
        if entry is None:
            mapped.add(op.lower())
        elif isinstance(entry, str):
            mapped.add(entry)
        else:
            mapped.update(entry)
    return mapped


def coverage(models, grad, names, extra=(), vocabulary=None):
    """(runnable, differentiable, usable, blocked) for one set of gradient statuses.

    `extra` is a set of rows to treat as differentiable, so the greedy loop can ask
    "what if this one had a backward" without touching the matrix.

    `usable` is not a refinement of `differentiable` -- it is the correction. A model
    made only of `add` nodes is fully differentiable and has nothing to train.
    """
    runnable = differentiable = usable = 0
    blocked = {}
    for name, ops in models.items():
        mapped = map_ops(ops, names)
        reachable = grad if vocabulary is None else vocabulary
        missing_forward = {op for op in mapped if op not in reachable}
        if missing_forward:
            for op in missing_forward:
                blocked[op] = blocked.get(op, 0) + 1
            continue
        runnable += 1
        if all(grad[op] == "done" or op in extra for op in mapped):
            differentiable += 1
            if mapped & WEIGHT_OPS:
                usable += 1
    return runnable, differentiable, usable, blocked


def curve(models, grad, names, candidates):
    """Greedy: repeatedly add the backward that makes the most models *usable*."""
    done, steps = set(), []
    runnable, _, usable, _ = coverage(models, grad, names)
    while True:
        rest = [c for c in candidates if c not in done]
        if not rest:
            break
        best = max(rest, key=lambda op: coverage(models, grad, names, done | {op})[2])
        graded = coverage(models, grad, names, done | {best})[2]
        if graded <= usable:
            break
        done.add(best)
        usable = graded
        steps.append((best, graded))
    return runnable, steps


def ranking(models, grad, names, kernels):
    """Each **already dispatchable** row's marginal value, largest first.

    Different question from `curve`, and the difference is the point. `curve` asks
    "what if this operator became dispatchable *and* got a backward", so its
    candidates include rows no graph node can name -- `transpose`, `resize`,
    `max_pool2d`. Those two changes are not the same size of job, and rolling them
    into one number is how "give `conv2d` a backward" (arithmetic over data the
    training unit can already read) came to look like the same step as "make
    `transpose` a node first, then reverse it".

    So: hold the vocabulary fixed at what a graph can dispatch today, and ask only
    which `no-grad` row's backward moves the most models. Returns
    `(differentiable_gain, usable_gain, op)`, sorted by both gains.

    每一**已经可派发**的行的边际价值，从大到小。与 `curve` 问的是不同的问题，而这个区别正是要点。
    `curve` 问"若这个算子既可派发又拿到反向"，于是它的候选里混着图节点根本点不了的行——
    `transpose`、`resize`、`max_pool2d`。那两件事不是一个量级的活，把它们滚成一个数字，正是"给
    `conv2d` 一个反向"（对训练单元已经读得到的数据做算术）被看成与"先把 `transpose` 变成节点、
    再反向它"同一步的原因。
    于是：把词汇固定成今天图能派发的那些，只问哪一行的反向能推动最多模型。返回
    `(可微增量, 可学增量, op)`，按两个增量排序。
    """
    runnable, differentiable, usable, _ = coverage(models, grad, names, vocabulary=kernels)
    rows = [name for name, status in grad.items() if status != "done" and name in kernels]
    scored = []
    for op in rows:
        reached = coverage(models, grad, names, extra={op}, vocabulary=kernels)
        scored.append((reached[1] - differentiable, reached[2] - usable, op))
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return (runnable, differentiable, usable), [item for item in scored if item[0] > 0]


def report(document, grad, names, quiet=False, kernels=None):
    """Print both populations and return the problems.

    `kernels` is the graph-dispatchable vocabulary; `grad` is the union (what the matrix claims).
    Both are printed because the gap between them is the finding: a model can be "covered by the
    matrix" and still be unreachable from a graph.
    """
    models = document.get("ops", {})
    recorded = document.get("recorded", {})
    runnable, differentiable, usable, blocked = coverage(models, grad, names, vocabulary=grad)
    problems = []

    if not quiet:
        print(f"[{GATE}] corpus: {document.get('models')} model(s), digest {document.get('corpus_digest')}")
        print(f"[{GATE}] matrix covers: {runnable} model(s) whose operators are all rows of matrix.yml")
        if kernels is not None:
            g_runnable, g_diff, g_usable, g_blocked = coverage(models, grad, names, vocabulary=kernels)
            print(f"[{GATE}] graph can run : {g_runnable} model(s) whose operators a graph node can dispatch")
            print(f"[{GATE}] graph can train: {g_diff} fully differentiable, of which {g_usable}"
                  f" have a weight to train")
            if g_runnable:
                print(f"[{GATE}]                 {100.0 * g_usable / g_runnable:.0f}% of what a graph"
                      f" can run; {runnable - g_runnable} model(s) need a routine call, not a graph")
            print(f"[{GATE}] cannot run     : {sum(g_blocked.values())} model-blocker(s) over an"
                  f" operator no graph node can dispatch --"
                  f" {sorted(g_blocked.items(), key=lambda kv: -kv[1])[:4]}")
            runnable, differentiable, usable = g_runnable, g_diff, g_usable

    measured = {"runnable": runnable, "differentiable": differentiable, "usable": usable}
    for field, value in measured.items():
        want = recorded.get(field)
        if want is None:
            problems.append(f"histogram: 'recorded.{field}' is missing; run --refresh and commit the number")
        elif want != value:
            direction = "dropped" if value < want else "rose"
            hint = " -- a gradient was withdrawn" if value < want else " -- run --refresh and commit the new number"
            problems.append(f"{field} {direction}: measured {value}, recorded {want}{hint}")
    return problems


def refresh():
    """Rebuild the cache from the corpus. The only writer in this file."""
    aud = load_audit()
    schema = aud.load_schema()
    kernels, _, grad = load_matrix_sections()
    names = aud.OUR_NAMES
    if not CORPUS.is_dir():
        raise SystemExit(f"[{GATE}] no corpus at {CORPUS.relative_to(ROOT)}; this command regenerates the cache")
    files = sorted(CORPUS.rglob("*.tflite"))
    models, sizes = {}, []
    for model in files:
        histogram, _, _ = aud.audit(model, schema, set(grad))
        models[str(model.relative_to(CORPUS))] = sorted(histogram)
        sizes.append(f"{model.relative_to(CORPUS)}:{model.stat().st_size}")
    runnable, differentiable, usable, _ = coverage(models, grad, names, vocabulary=kernels)
    recorded = {"runnable": runnable, "differentiable": differentiable, "usable": usable}
    document = {
        "schema": 1,
        "what": "every .tflite model's operator set, cached so a gate can reason about coverage "
                "without the local-only workspace/ tree",
        "source": f"{CORPUS.relative_to(ROOT)}/**/*.tflite",
        "tool": str(AUDIT.relative_to(ROOT)),
        "generated": date.today().isoformat(),
        "models": len(models),
        "corpus_digest": hashlib.sha256("\n".join(sizes).encode()).hexdigest()[:16],
        "recorded": recorded,
        "ops": models,
    }
    HISTOGRAM.write_text(json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print(f"[{GATE}] wrote {HISTOGRAM.relative_to(ROOT)}: {len(models)} model(s), "
          f"runnable {runnable}, differentiable {differentiable}, usable {usable}")
    return 0


def selftest():
    """Four fixtures, the first of which is the reason this file has three numbers.

    An `add`-only graph is differentiable and has nothing to train. If it counts as
    usable, the radius is reported seven times too large -- which is exactly what the
    first version of this file did, and the whole point of measuring is not to do that
    twice.
    """
    grad = {"fc": "done", "relu": "done", "add": "done", "conv2d": "no-grad", "pad": "no-grad"}
    names = {"FULLY_CONNECTED": "fc", "CONV_2D": "conv2d", "ADD": "add"}
    models = {"mlp.tflite": ["FULLY_CONNECTED"], "cnn.tflite": ["CONV_2D"],
              "arith.tflite": ["ADD"], "other.tflite": ["SOMETHING_WE_DO_NOT_HAVE"]}
    failures = 0

    runnable, differentiable, usable, blocked = coverage(models, grad, names)
    if (runnable, differentiable, usable) != (3, 2, 1) or blocked != {"something_we_do_not_have": 1}:
        failures += 1
        print(f"[{GATE}:selftest] FAIL the population rule: {(runnable, differentiable, usable, blocked)}")
    else:
        print(f"[{GATE}:selftest] ok   {runnable} runnable, {differentiable} differentiable,"
              f" {usable} with a weight -- the add-only graph does not count")

    doc = {"models": 4, "corpus_digest": "-", "ops": models,
           "recorded": {"runnable": 3, "differentiable": 2, "usable": 1}}
    if report(doc, grad, names, quiet=True):
        failures += 1
        print(f"[{GATE}:selftest] FAIL a matching record should be green: {report(doc, grad, names, quiet=True)}")
    else:
        print(f"[{GATE}:selftest] ok   a record that matches the tree")

    # Withdraw a gradient a fixture model actually uses: `fc` goes done -> todo.
    withdrawn = dict(grad)
    withdrawn["fc"] = "todo"
    problems = report(doc, withdrawn, names, quiet=True)
    if any("dropped" in p for p in problems):
        print(f"[{GATE}:selftest] ok   a withdrawn gradient -> {problems[0]}")
    else:
        failures += 1
        print(f"[{GATE}:selftest] FAIL a withdrawn gradient should be red, got {problems}")

    stale = dict(doc, recorded={"runnable": 3, "differentiable": 2, "usable": 0})
    problems = report(stale, grad, names, quiet=True)
    if any("rose" in p for p in problems):
        print(f"[{GATE}:selftest] ok   a stale recorded number -> {problems[0]}")
    else:
        failures += 1
        print(f"[{GATE}:selftest] FAIL a stale number should be red, got {problems}")

    # The ranking must hold the vocabulary fixed: `conv2d`'s backward is worth 2 models here, and a
    # row no graph can dispatch (`max_pool2d`) must not appear at all -- crediting it with the models
    # its *forward* would unlock is the conflation this mode exists to undo.
    rank_models = {"a.tflite": ["ADD"], "b.tflite": ["ADD", "CONV_2D"], "c.tflite": ["ADD", "CONV_2D"],
                   "d.tflite": ["MAX_POOL_2D"]}
    rank_grad = {"add": "done", "conv2d": "no-grad", "max_pool2d": "no-grad"}
    rank_names = {"ADD": "add", "CONV_2D": "conv2d", "MAX_POOL_2D": "max_pool2d"}
    _, ranked = ranking(rank_models, rank_grad, rank_names, kernels={"add", "conv2d"})
    if ranked == [(2, 2, "conv2d")]:
        print(f"[{GATE}:selftest] ok   the ranking holds the vocabulary fixed: {ranked}")
    else:
        failures += 1
        print(f"[{GATE}:selftest] FAIL the ranking should name only `conv2d` for +2, got {ranked}")

    if failures:
        print(f"[{GATE}:selftest] FAIL ({failures} fixture(s))")
        return 1
    print(f"[{GATE}:selftest] OK (5 case(s): the denominator, the weight rule, both directions of "
          f"drift, and the ranking's fixed vocabulary)")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="rebuild the cache from the corpus")
    parser.add_argument("--table", action="store_true", help="print each candidate's marginal value")
    parser.add_argument("--next", action="store_true",
                        help="rank the already-dispatchable `no-grad` rows by the models their "
                             "backward would unlock")
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    parser.add_argument("--histogram", default=str(HISTOGRAM), help="cache to read")
    args = parser.parse_args(argv[1:])

    if args.selftest:
        return selftest()
    if args.refresh:
        return refresh()

    document = json.loads(Path(args.histogram).read_text(encoding="utf-8"))
    aud = load_audit()
    kernels, _, grad = load_matrix_sections()
    problems = report(document, grad, aud.OUR_NAMES, kernels=kernels)

    if args.table:
        runnable, _, usable, _ = coverage(document.get("ops", {}), grad, aud.OUR_NAMES, vocabulary=kernels)
        candidates = [name for name, status in grad.items() if status != "done" and name in
                      {"conv2d", "dwconv2d", "max_pool2d", "pad", "slice", "concat", "transpose",
                       "resize", "sub", "div", "maximum", "minimum"}]
        _, steps = curve(document.get("ops", {}), grad, aud.OUR_NAMES, candidates)
        print(f"[{GATE}] hypothetical order if an operator both became dispatchable AND got a"
              f" backward, from {usable}/{runnable} usable:")
        for op, reached in steps:
            print(f"[{GATE}]   +{op:12} -> {reached}/{runnable} usable ({100*reached/runnable:.0f}%)")

    if args.next:
        (n_runnable, n_diff, n_usable), scored = ranking(document.get("ops", {}), grad, aud.OUR_NAMES, kernels)
        print(f"[{GATE}] a backward on a row a graph can already dispatch, from"
              f" {n_diff}/{n_runnable} differentiable ({n_usable} with a weight):")
        for gain, weight_gain, op in scored:
            print(f"[{GATE}]   +{op:16} {gain:3d} differentiable, {weight_gain:3d} with a weight")
        if not scored:
            print(f"[{GATE}]   nothing left: every dispatchable row already has a backward")

    if problems:
        for problem in problems:
            print(f"[{GATE}] FAIL {problem}")
        print(f"[{GATE}] {len(problems)} problem(s): the radius is not the one on record")
        return 1
    print(f"[{GATE}] OK (the recorded radius still holds)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
