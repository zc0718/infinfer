#!/usr/bin/env python3
"""T1-T3 -- an inference-only binary must not carry a single line of gradient code.

**Why this gate exists.** `M6-DESIGN` promised that "not linking `backward` means the binary has
no gradient code", and that promise has a way of being true on paper and false in the artefact.
The mechanism that decides it is not a naming convention but the linker: a registry row holding
the address of a reverse body is a reference `--gc-sections` cannot collect, so as long as those
six rows lived in `infr_kernel_init`'s table, **every** binary carried all six bodies no matter
what the documentation said. The rows now live in `register_grad.c`, which only
`infr_graph_backward` pulls in, and `graph_exec.cpp` no longer defines `backward`/`step` -- two
translation units, so an inference consumer's archive members simply do not mention them.

So this gate does not read the claim, it **measures** it: it compiles the library's own sources,
links two consumers against the same archive -- one that only runs a forward pass, one that also
calls `backward` -- and then looks at what the linker kept.

Rules:

  T1 the forward registry (`src/kernel/scalar/register.c`) holds no reverse row: it is the
     mechanism, and a row that comes back here silently re-links the bodies into everything.
  T2 the inference binary contains **none** of the reverse symbols, while the training binary
     contains **all** of them. The second half is the control: without it, "no symbols found"
     would also be what a broken `nm` invocation produces, and a rule that cannot tell the
     difference is not a rule.
  T3 the inference binary is smaller by at least 1 kB -- a second, name-independent measurement
     of the same fact, because a symbol list and a byte count fail differently.

T1–T3 存在的理由：`M6-DESIGN` 承诺"不链接 `backward` 就没有梯度代码"，而这种承诺很容易在纸
面上成立、在产物里不成立。决定它的不是命名约定而是链接器：一行持有反向体地址的登记表就是
`--gc-sections` 收不掉的引用，所以只要那六行还留在 `infr_kernel_init` 的表里，**每个**二进制
都带着全部六个体，文档怎么写都没用。现在这些行在 `register_grad.c` 里，只有
`infr_graph_backward` 会拉进它，而 `graph_exec.cpp` 不再定义 `backward`/`step`——两个编译单元，
于是只做推理的消费者的归档成员根本不提它们。

所以本门禁不读那句主张，而是**测量**它：编译库自己的源码，用同一个归档链接两个消费者——一个
只跑前向、一个还调用 `backward`——然后看链接器留下了什么。

规则：

  T1 前景注册表（`src/kernel/scalar/register.c`）里没有反向行：那就是机制本身，一行回到这里就
     会静默地把这些体重新链进每个产物。
  T2 推理二进制里**一个**反向符号都没有，而训练二进制里**全部**都有。后半句是对照组：没有它，
     "没找到符号"也正是 `nm` 写错时的输出，分不清这两者的规则不成其为规则。
  T3 推理二进制至少小 1 kB——同一事实的第二种、与名字无关的测量，因为符号表和字节数错的方
     式不同。

Usage: ``python3 .github/project/trim_gate.py`` / ``--selftest`` / ``--keep`` (keep the build).
"""

import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
FORWARD_REGISTRY = ROOT / "src" / "kernel" / "scalar" / "register.c"

# The symbols a reverse pass needs. Named individually rather than matched as `*_grad`: a pattern
# would also hide the day a body is renamed without the row following it.
#
# 反向趟需要的符号，逐个点名而不是按 `*_grad` 匹配：模式匹配会连带掩盖"体改了名、行没跟上"的
# 那一天。
REVERSES = {
    "infr_graph_backward",
    "infr_graph_step",
    "infr_kernel_register_grad",
    "infr_scalar_relu_grad_f32",
    "infr_scalar_exp_grad_f32",
    "infr_scalar_sigmoid_grad_f32",
    "infr_scalar_tanh_grad_f32",
    "infr_scalar_rsqrt_grad_f32",
    "infr_scalar_mul_grad_f32",
}

INFER_PROBE = """\
#include <infinfer/infinfer.h>

/* A forward-only consumer: the same graph object an embedded inference build would carry. */

int main(void) {
    static const infr_graph_slot slots[2] = {
        {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
        {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
    };
    static const uint32_t input_slot[1] = {0};
    static const uint32_t output_slot[1] = {1};
    static const infr_graph_node nodes[1] = {
        {.op = "relu", .inputs = input_slot, .input_count = 1, .outputs = output_slot, .output_count = 1},
    };
    static unsigned char leg[256];
    infr_activation_region activation = {0};
    infr_graph graph = {0};
    if (infr_kernel_init() != INFR_OK) {
        return 1;
    }
    if (infr_activation_init(&activation, leg, sizeof leg) != INFR_OK) {
        return 2;
    }
    if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2, nodes, 1, NULL, &activation, NULL) != INFR_OK) {
        return 3;
    }
    return infr_graph_forward(&graph) == INFR_OK ? 0 : 4;
}
"""

TRAIN_PROBE = """\
#include <infinfer/infinfer.h>

/* The control consumer: the same forward, plus one call into the reverse pass. The call has to be
 * a real one -- taking the function's address and comparing it against NULL is folded away, which
 * is how the first version of this probe linked a binary with no `backward` in it and still
 * claimed to be a training consumer. */

int main(void) {
    static const infr_graph_slot slots[2] = {
        {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
        {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
    };
    static const uint32_t input_slot[1] = {0};
    static const uint32_t output_slot[1] = {1};
    static const infr_graph_node nodes[1] = {
        {.op = "relu", .inputs = input_slot, .input_count = 1, .outputs = output_slot, .output_count = 1},
    };
    static unsigned char leg[256];
    infr_activation_region activation = {0};
    infr_graph graph = {0};
    if (infr_kernel_init() != INFR_OK) {
        return 1;
    }
    if (infr_activation_init(&activation, leg, sizeof leg) != INFR_OK) {
        return 2;
    }
    /* `GRAD` needs a retain leg, which is the point: this consumer is built for training. */
    if (infr_graph_init(&graph, INFR_GRAPH_GRAD, slots, 2, nodes, 1, NULL, &activation, NULL) != INFR_OK) {
        return 3;
    }
    if (infr_graph_forward(&graph) != INFR_OK) {
        return 4;
    }
    ((float *)infr_graph_grad_data(&graph, 1))[0] = 1.0F;
    if (infr_graph_backward(&graph) != INFR_OK) {
        return 5;
    }
    return infr_graph_step(&graph, 0.1F) == INFR_OK ? 0 : 6;
}
"""


def sources():
    """Every C and C++ source of the library, as the build compiles them.

    The plain flags are enough: each tier's rows are inside an ISA guard, so a host build sees the
    scalar (and x86) rows and nothing else -- which is exactly the configuration this claim is
    about.
    """
    found = (sorted((ROOT / "src" / "kernel").rglob("*.c"))
             # The runtime contains both C and C++ translation units: `kv_cache.c` and `dtype.c`
             # are C, and leaving the C half out made `tensor.cpp`'s reference to the shared
             # dtype facts an unresolved symbol the moment the table moved into `dtype.c`.
             #
             # 运行时同时有 C 与 C++ 翻译单元：`kv_cache.c` 与 `dtype.c` 是 C，只收 `.cpp`
             # 会在共享 dtype 事实表搬进 `dtype.c` 的那一刻让 `tensor.cpp` 的引用变成未定义符号。
             + sorted((ROOT / "src" / "runtime").rglob("*.c"))
             + sorted((ROOT / "src" / "runtime").rglob("*.cpp"))
             # The backend is part of the library: off, it compiles to stubs that the runtime
             # calls unconditionally, so leaving it out is a link error rather than a smaller
             # claim (measured: `undefined reference to infr_backend_fc_i8` once the graph
             # seam called the capability).
             #
             # 后端是库的一部分：关掉时它编成桩，而运行时无条件调用它们，所以漏掉它不是
             # "更小的主张"而是链接错误（实测：图层接缝调用能力之后报
             # `undefined reference to infr_backend_fc_i8`）。
             + sorted((ROOT / "src" / "backend").rglob("*.c")))
    return found


def build(workdir):
    """Compile the library into a static archive; return (archive, error)."""
    objects = []
    for path in sources():
        suffix = path.suffix
        compiler = "c++" if suffix == ".cpp" else "cc"
        std = "-std=c++17" if suffix == ".cpp" else "-std=c11"
        out = workdir / (path.relative_to(ROOT).as_posix().replace("/", "_") + ".o")
        done = subprocess.run(
            [compiler, std, "-I", str(ROOT / "include"), "-I", str(ROOT / "src" / "kernel" / "scalar"),
             "-c", str(path), "-o", str(out)],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        if done.returncode != 0:
            return None, f"{path.relative_to(ROOT).as_posix()}: {(done.stderr.strip().splitlines() or ['?'])[-1]}"
        objects.append(out)
    archive = workdir / "libtrim.a"
    done = subprocess.run(["ar", "rcs", str(archive), *[str(o) for o in objects]],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        return None, "ar failed"
    return archive, None


def link(archive, source, name, workdir):
    """Compile and link one probe; return the binary path or an error string.

    The probe is *C* -- it is the shape an embedded inference consumer has -- and it is linked with
    `c++` only because the runtime half of the library is C++. Compiling it as C++ instead would
    reject the designated initialisers that make the node table readable.
    """
    src = workdir / f"{name}.c"
    src.write_text(source, encoding="utf-8")
    obj = workdir / f"{name}.o"
    binary = workdir / name
    done = subprocess.run(
        ["cc", "-std=c11", "-I", str(ROOT / "include"), "-c", str(src), "-o", str(obj)],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        return None, f"the {name} probe does not compile: {(done.stderr.strip().splitlines() or ['?'])[-1]}"
    done = subprocess.run(
        ["c++", str(obj), str(archive), "-o", str(binary)],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        return None, f"the {name} probe does not link: {(done.stderr.strip().splitlines() or ['?'])[-1]}"
    return binary, None


def kept(binary):
    """Defined (`T`/`t`/`W`) symbol names in a binary."""
    done = subprocess.run(["nm", str(binary)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        return None
    names = set()
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-2].upper() in {"T", "W"}:
            names.add(parts[-1])
        elif len(parts) == 2 and parts[0].upper() in {"T", "W"}:
            names.add(parts[1])
    return names


def check(workdir, keep=False):
    problems = []
    text = FORWARD_REGISTRY.read_text(encoding="utf-8")
    # Whole tokens, not substrings with a guessed neighbour: the first version looked for
    # `name + ","` and `name + ")"`, so a row ending `.fn = infr_scalar_relu_grad_f32},` matched
    # neither and T1 stayed silent while T2 caught the consequence. A mechanism rule that cannot
    # see the mechanism is worth less than the measurement it is supposed to explain.
    #
    # 按整词匹配，而不是用猜出来的邻居当子串：第一版找的是 `name + ","` 与 `name + ")"`，于是
    # 以 `.fn = infr_scalar_relu_grad_f32},` 结尾的行两者都不匹配，T1 沉默、由 T2 抓到了后果。
    # 一条看不见机制的机制规则，比它本该解释的那次测量更不值钱。
    strays = sorted({name for name in REVERSES if re.search(rf"\b{name}\b", text)})
    if strays:
        problems.append(
            f"trim: the forward registry still names {strays[:3]} -- every binary links those bodies "
            "again and the trimming promise becomes a sentence instead of a measurement"
        )

    archive, error = build(workdir)
    if error:
        problems.append(f"trim: the library does not compile: {error}")
        return problems
    infer, error = link(archive, INFER_PROBE, "infer", workdir)
    if error:
        problems.append(f"trim: {error}")
        return problems
    train, error = link(archive, TRAIN_PROBE, "train", workdir)
    if error:
        problems.append(f"trim: {error}")
        return problems

    infer_kept = kept(infer)
    train_kept = kept(train)
    if infer_kept is None or train_kept is None:
        problems.append("trim: nm failed on a probe binary")
        return problems
    if kept(infer) is None:
        return problems

    missing_control = sorted(REVERSES - train_kept)
    if missing_control:
        problems.append(
            f"trim: the control binary is missing {missing_control[:3]} -- the symbol lookup is "
            "broken, so its silence about the inference binary would mean nothing"
        )
    leaked = sorted(REVERSES & infer_kept)
    if leaked:
        problems.append(
            f"trim: an inference-only binary carries {leaked[:3]} -- the forward path still reaches "
            "the training translation unit (see gaps/T1)"
        )
    infer_size = infer.stat().st_size
    train_size = train.stat().st_size
    if train_size - infer_size < 1024:
        problems.append(
            f"trim: the inference binary is only {train_size - infer_size} B smaller than the "
            "training one -- the code did not leave, whatever the symbol table says"
        )
    if not keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return problems


def selftest():
    """T2's two halves must each be able to fail on their own.

    The rule below is the same one `check` applies, written against the same `REVERSES` set: a
    selftest that proves a *different* predicate would only show that two different functions
    exist.
    """
    failures = 0
    cases = []

    def rule(infer_kept, train_kept):
        problems = []
        missing = sorted(REVERSES - train_kept)
        if missing:
            problems.append(f"trim: the control binary is missing {missing[:3]}")
        leaked = sorted(REVERSES & infer_kept)
        if leaked:
            problems.append(f"trim: an inference-only binary carries {leaked[:3]}")
        return problems

    cases.append(("a leaked reverse body is red", {"infr_graph_backward"}, REVERSES,
                  "an inference-only binary carries"))
    cases.append(("a broken control is red", set(), {"infr_graph_backward"}, "the control binary is missing"))
    cases.append(("a trimmed binary with a full control is green", set(), REVERSES, "__green__"))
    for name, infer, train, expected in cases:
        problems = rule(infer, train)
        ok = (not problems) if expected == "__green__" else expected in "\n".join(problems)
        print(f"[trim:selftest] {'PASS' if ok else 'FAIL'} {name}")
        if not ok:
            failures += 1
            print(f"[trim:selftest]   expected: {expected!r}\n[trim:selftest]   got: {problems}")
    if failures:
        print(f"[trim:selftest] {failures} case(s) FAILED", file=sys.stderr)
        return 1
    print(f"[trim:selftest] {len(cases)} case(s) behave as specified")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    parser.add_argument("--keep", action="store_true", help="keep the temporary build")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    workdir = pathlib.Path(tempfile.mkdtemp(prefix="infinfer-trim-"))
    if args.keep:
        print(f"[trim] workdir {workdir}")
    problems = check(workdir, keep=args.keep)
    for problem in problems:
        print(f"[trim] {problem}")
    print(f"[trim] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s))")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
