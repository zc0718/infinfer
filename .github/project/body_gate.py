#!/usr/bin/env python3
"""B1-B6 -- a kernel body is the unit the matrix promises, and its text is part of the contract.

**Why this gate exists.** `census_gate` R5 answers "is there a test for this cell" and
`registry_gate` R6 answers "is the row in the table". Neither looks inside the function the row
points at. So the following are all green today: an `_i8` body whose pointers are cast to
`float` (a copy-paste that compiles, because `void *`), a body that starts reading `quant`
while its `(void)quant` line still sits there saying it does not, a body that grows a `stride`
parameter because the author needed one, and an exported kernel that no matrix cell accounts
for at all.

The last one is the defect PLAN P2.9 is about: this repository's whole claim is that
`matrix.yml` is the single list of legal combinations. A body is the most authoritative list
there is -- if it can exist without a cell, the matrix is a comment.

  B1 every `done` cell has exactly one body `infr_<tier>_<kernel>_<dtype>` in
     `src/kernel/<tier>/`, and no name is defined twice (the linker would pick one and the
     matrix would still claim both).
  B2 a kernel body checks its pointers and returns `INFR_ERR_INVALID_ARGUMENT`. This is the
     reference tier's error contract; a body without it turns a caller's bug into a fault.
  B3 `(void)quant` is present exactly when the body never touches `quant`. A body that starts
     reading the struct while the cast-to-void line stays behind is the same kind of stale
     claim as a table row that outlives its kernel.
  B4 the pointer casts name the dtype the suffix claims. `_i8` casts to `int8_t`, not to
     `float`; `void *` means the compiler will not catch this one for us.
  B5 no `shape` / `stride` / `batch` / `dims` token inside a kernel body -- INV-3 as a
     per-body rule rather than a header rule.
  B6a a kernel-shaped name is a matrix cell with status `done`. A body whose cell is `na` or
     `todo`, or which has no cell at all, is red: implementing a tier the matrix calls `na`
     hides a decision, and a body with no cell is the second list.
  B6b an exported function that does *not* have the kernel shape (a typed signature) must be
     declared in `include/infinfer/`. Otherwise it is an accidental export: an ABI nobody
     promised, which `apicontract_gate` cannot see because it reads headers.

**What the rules deliberately do not say.** A `grad: done` row does not require a
`infr_<tier>_<op>_grad_f32` body. Five of the eleven gradient claims (`add`, `scale`, `shift`,
`sum`, `fc`) are proven by finite-difference tests that run the operator through the graph
layer, because their derivative is a copy or a scalar multiply and a per-element kernel would
be ceremony -- see `test_package/test/unit/grad_linear.cpp` and `graph_grad_mlp.cpp`. A gate
that demanded a body for every `grad: done` cell would be red on a correct tree, which is how
a gate teaches people to ignore it. What B6a does enforce is the converse: a `_grad_f32` body
may exist only for a row that claims `grad: done`.

`vendor` is the one declared exception: those bodies are the CMSIS-NN backend, registered
inside the `arm_m` cells behind `INFR_WITH_CMSIS_NN`, so the matrix has no rows for them --
the exception is written down here with its reason rather than silently skipped.

B1-B6 存在的理由：`census_gate` R5 只回答"这一格有没有测试"，`registry_gate` R6 只回答"表里有没有
这一行"，两者都不看行指向的那个函数体里写了什么。于是下面四件事今天都是绿的：`_i8` 的体把指针
cast 成 `float`（`void *` 让编译器管不着）、体开始读 `quant` 却留着 `(void)quant` 那行、体里长出
一个 `stride`、以及一个没有任何矩阵格认领的导出内核。最后一条正是 P2.9 要消灭的东西：**体是这棵树
里最权威的一份清单**，如果它能脱离格存在，矩阵就只是一段注释。

规则刻意不说的一件事：`grad: done` **不要求**存在 `_grad_f32` 体。十一条梯度主张里有五条
（`add`/`scale`/`shift`/`sum`/`fc`）由**图层的有限差分测试**证明（见 `grad_linear.cpp` 与
`graph_grad_mlp.cpp`），因为它们的导数是拷贝或标量乘。B6a 只管反方向：`_grad_f32` 体只能出现在
声明了 `grad: done` 的行上。

Usage: ``python3 .github/project/body_gate.py`` / ``--selftest``.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The closed sets are re-stated rather than imported from `census_gate`: these are sibling
# scripts, not modules on a path, and an import would make one gate's behaviour depend on the
# other having been loaded first. `census_gate` owns the authoritative copy and rejects an
# unknown token; this copy only has to agree with it, and B6a fails loudly if it does not.
#
# 闭集合在这里重述而不是 import：两个门禁是同级脚本，不是包，import 会让一个门禁的行为取决于另一个
# 先被加载过。权威副本在 `census_gate`，这里只需与它一致；不一致时 B6a 会响。
TREES = ("scalar", "x86", "arm_neon", "arm_m", "rvv", "vendor")
DTMAP = {"fp32": "f32", "int8": "i8", "int16": "i16", "u8": "u8", "i32": "i32",
         "fp16": "f16", "bf16": "bf16"}
CTYPE = {"f32": "float", "i8": "int8_t", "i16": "int16_t", "u8": "uint8_t", "i32": "int32_t",
         "f16": "uint16_t", "bf16": "uint16_t"}
# The spellings a body may legitimately use for its own dtype. `float32_t`/`q7_t`/`q15_t` are
# the CMSIS-NN aliases, and `copy` names its element type only through `sizeof`.
#
# 同一个 dtype 在体里可能用的写法：`float32_t`/`q7_t`/`q15_t` 是 CMSIS-NN 的别名，`copy` 只用
# `sizeof` 点名元素类型。
FAMILY = {
    "f32": ("float", "float32_t"),
    "i8": ("int8_t", "q7_t"),
    "i16": ("int16_t", "q15_t"),
    "u8": ("uint8_t",),
    "i32": ("int32_t",),
    "f16": ("uint16_t", "_Float16", "float16_t"),
    "bf16": ("uint16_t",),
}
FIRST_INPUT_CAST = re.compile(r"\(\s*(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\*\s*\)\s*inputs\s*\[\s*0\s*\]")

# Written-down exception, with the reason. A tier the matrix does not model, but whose bodies
# exist and are covered by the other rules below.
#
# 具名例外，带理由：矩阵没有为它建行，但体确实存在、且仍受下面的规则约束。
DECLARED = {
    "vendor": "the CMSIS-NN backend: its bodies are registered inside the `arm_m` cells behind "
    "INFR_WITH_CMSIS_NN, so the matrix has no `vendor` rows to point at them (PLAN P2.5 measures "
    "the vendor surface separately)",
}

DEF_RE = re.compile(r"^infr_status\s+(infr_\w+)\s*\(([^)]*)\)\s*\{", re.M)
DT_SUFFIX = re.compile(r"_(f32|f16|bf16|i8|i16|u8|i32)$")
FORBIDDEN = ("shape", "stride", "batch", "dims")


def load_matrix(path):
    try:
        import yaml
    except ImportError:
        raise SystemExit("body: PyYAML is required (`pip install pyyaml`)")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def tier_and_dtype(name):
    """Split `infr_<tier>_<op>_<dt>` into (tier, op, dtype-suffix) or None when it is not shaped
    like a kernel body. The tier tokens are matched longest-first because `arm_neon` contains an
    underscore and would otherwise never match."""
    if not name.startswith("infr_"):
        return None
    rest = name[len("infr_") :]
    for tier in sorted(TREES, key=len, reverse=True):
        if rest.startswith(tier + "_"):
            tail = rest[len(tier) + 1 :]
            match = DT_SUFFIX.search(tail)
            if match:
                return tier, tail[: match.start()], match.group(1)
    return None


def body_text(text, open_brace):
    """Return the text between `open_brace` and its matching close brace."""
    depth = 0
    for index in range(open_brace, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace : index + 1]
    return text[open_brace:]


def parse_bodies(root):
    """Every exported body under `src/kernel/<tier>/`, with its file and text."""
    found = []
    kernel_root = Path(root) / "src" / "kernel"
    for tier in TREES:
        directory = kernel_root / tier
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.c")):
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in DEF_RE.finditer(text):
                start = match.end() - 1
                found.append(
                    {
                        "file": path.relative_to(Path(root)).as_posix(),
                        "tier": tier,
                        "name": match.group(1),
                        "args": match.group(2),
                        "body": body_text(text, start),
                    }
                )
    return found


def status_for(entry, tier, dtype, quant):
    """The matrix's status for one cell: a kernel-level token, or the per-pair mapping's value."""
    status = (entry.get("tiers") or {}).get(tier)
    if isinstance(status, dict):
        return status.get(f"{dtype}/{quant}")
    return status


def expected_bodies(data):
    """`name -> (tier, kernel, dtype, quant)` for every cell the matrix calls `done`."""
    expected = {}
    for kernel, entry in sorted((data.get("kernels") or {}).items()):
        if not isinstance(entry, dict):
            continue
        for pair in entry.get("dtype_quant") or []:
            dtype, quant = pair if isinstance(pair, (list, tuple)) else (None, None)
            if dtype not in DTMAP:
                continue
            for tier in TREES:
                if status_for(entry, tier, dtype, quant) != "done":
                    continue
                expected[f"infr_{tier}_{kernel}_{DTMAP[dtype]}"] = (tier, kernel, dtype, quant)
    return expected


def header_declarations(root):
    """Every identifier declared in the public headers, so B6b can resolve a typed export."""
    names = set()
    include = Path(root) / "include" / "infinfer"
    if not include.is_dir():
        return names
    for path in include.rglob("*.h"):
        text = path.read_text(encoding="utf-8", errors="replace")
        names.update(re.findall(r"\b(infr_\w+)\s*\(", text))
    return names


def audit(matrix_path=None, root=ROOT):
    """Run B1-B6 over the tree. Returns a problem list; empty means green."""
    matrix_path = Path(matrix_path or (Path(root) / "src" / "kernel" / "matrix.yml"))
    data = load_matrix(matrix_path)
    expected = expected_bodies(data)
    bodies = parse_bodies(root)
    headers = header_declarations(root)
    problems = []

    seen = {}
    for body in bodies:
        seen.setdefault(body["name"], []).append(body["file"])
    for name, files in sorted(seen.items()):
        if len(files) > 1:
            problems.append(
                f"B1 {name} is defined {len(files)} times ({', '.join(files)}) -- one name, one "
                f"body; the linker would keep whichever it saw first while the matrix kept "
                f"claiming both"
            )

    for name in sorted(expected):
        if name not in seen:
            tier, kernel, dtype, quant = expected[name]
            problems.append(
                f"B1 the matrix declares {kernel} {dtype}/{quant} done on tier '{tier}', so "
                f"{name} must exist in src/kernel/{tier}/ -- and it has no definition"
            )

    for body in bodies:
        name, text = body["name"], body["body"]
        shape = tier_and_dtype(name)
        if shape is None:
            # B6b: a typed signature is a public helper, not a kernel; it still has to be
            # declared, or it is an ABI nobody promised.
            if name not in headers:
                problems.append(
                    f"B6b {body['file']}: '{name}' has a typed signature, so it is not a kernel "
                    f"body, but no declaration in include/infinfer/ mentions it -- an exported "
                    f"function the public contract does not name"
                )
            continue

        tier, op, dtype = shape
        if name in expected:
            # B2-B5 apply to bodies that ARE cells: helpers and vendor backends are covered by
            # rules of their own tier, not by the reference-tier error contract.
            if "INFR_ERR_INVALID_ARGUMENT" not in text:
                problems.append(
                    f"B2 {body['file']}: '{name}' never returns INFR_ERR_INVALID_ARGUMENT -- a "
                    f"kernel body checks its pointers before it dereferences them"
                )
            uses_quant = re.search(r"\bquant\b", text.replace("(void)quant;", "").replace("(void) quant;", ""))
            has_void = "(void)quant" in text.replace(" ", "")
            if bool(uses_quant) == has_void:
                problems.append(
                    f"B3 {body['file']}: '{name}' "
                    + (
                        "reads `quant` yet still carries `(void)quant` -- the line says the "
                        "parameter is unused and the body disagrees"
                        if uses_quant
                        else "takes `quant`, never uses it, and never voids it -- an unused "
                        "parameter the compiler is entitled to warn about"
                    )
                )
            # B4 reads the casts applied to `inputs[0]` rather than requiring one: a body may
            # delegate (memcpy) or hand the pointer to a vendor helper that spells the type
            # `float32_t`. What it may not do is treat its own first input as another dtype --
            # that is exactly what copying an `_f32` body and renaming it produces, and `void *`
            # means the compiler will not say a word.
            #
            # B4 看的是作用在 `inputs[0]` 上的 cast，而不是要求必须有一个 cast：体可以委派
            # （memcpy）或把指针交给用 `float32_t` 拼写的厂商函数。它不能做的是把自己的第一个输入
            # 当成别的 dtype——这正是"抄一个 `_f32` 的体改个后缀"会得到的东西，而 `void *` 让编译器
            # 一个字都不说。
            first_casts = FIRST_INPUT_CAST.findall(text)
            if first_casts:
                wrong = sorted({c for c in first_casts if c not in FAMILY[dtype]})
                if wrong:
                    problems.append(
                        f"B4 {body['file']}: '{name}' is the {dtype} instance but casts its first "
                        f"input to {', '.join(wrong)} -- the buffers of an `_{dtype}` "
                        f"body are {CTYPE[dtype]} buffers, and `void *` hides the mistake from the "
                        f"compiler"
                    )
            elif not any(token in text for token in FAMILY[dtype]):
                problems.append(
                    f"B4 {body['file']}: '{name}' is the {dtype} instance, never casts its first "
                    f"input and never names {CTYPE[dtype]} anywhere -- the body gives no evidence "
                    f"which element type it is working on"
                )
            for token in FORBIDDEN:
                if re.search(rf"\b{token}\b", text):
                    problems.append(
                        f"B5 {body['file']}: '{name}' mentions '{token}' -- a kernel body sees a "
                        f"pointer, a length and the quantisation, never a shape (INV-3)"
                    )
            continue

        # Not a cell: either a legitimate declared tier, or the second list.
        if op.endswith("_grad"):
            kernel = op[: -len("_grad")]
            entry = (data.get("kernels") or {}).get(kernel) or {}
            if entry.get("grad") != "done":
                problems.append(
                    f"B6a {body['file']}: '{name}' is a reverse body, but the matrix row for "
                    f"'{kernel}' does not say `grad: done` (it says "
                    f"{entry.get('grad')!r}) -- a derivative nobody claims is a kernel nobody "
                    f"asked for"
                )
            continue
        if tier in DECLARED:
            continue
        status = status_for((data.get("kernels") or {}).get(op) or {}, tier, dtype, None)
        problems.append(
            f"B6a {body['file']}: '{name}' implements {op} {dtype} on tier '{tier}', but the "
            f"matrix has no `done` cell for it"
            + (f" (it says {status!r})" if status else " (no such cell)")
            + " -- a body that the matrix does not account for is the second list P2.9 exists "
            "to remove"
        )
    return problems


def selftest():
    """One fixture per rule. Each writes its own tree, so the rules are exercised independently
    of which cells happen to be `done` today, and each negative fixture is the exact state the
    rule exists for."""
    import tempfile

    good_matrix = (
        "schema: 1\n"
        "kernels:\n"
        "  relu:\n"
        "    dtype_quant: [[fp32, none], [int8, none]]\n"
        "    tiers: { scalar: done }\n"
        "    grad: done\n"
    )
    good_body = """infr_status infr_scalar_relu_f32(const void *const *inputs, void *const *outputs,
                                 uint32_t element_count, const infr_quant *quant) {{
    const float *in;
    float *out;
    (void)quant;
    if (inputs == NULL) {{
        return INFR_ERR_INVALID_ARGUMENT;
    }}
    in = (const float *)inputs[0];
    out = (float *)outputs[0];
    return INFR_OK;
}}
"""
    good_i8 = good_body.replace("relu_f32", "relu_i8").replace("float", "int8_t")
    good_header = "infr_status infr_scalar_relu_f32(const void **in, void **out, unsigned n, const void *q);\n"

    cases = [
        (
            "B1 a done cell with no body is red",
            good_matrix,
            {"scalar/relu.c": good_body},
            good_header,
            "and it has no definition",
        ),
        (
            "B1 one name defined twice is red",
            good_matrix,
            {"scalar/relu.c": good_body, "scalar/copy.c": good_body},
            good_header,
            "is defined 2 times",
        ),
        (
            "B2 a body without the argument check is red",
            good_matrix,
            {"scalar/relu.c": good_body.replace("return INFR_ERR_INVALID_ARGUMENT;", ""),
             "scalar/relu_i8.c": good_i8},
            good_header,
            "never returns INFR_ERR_INVALID_ARGUMENT",
        ),
        (
            "B3 a body that reads quant and still voids it is red",
            good_matrix,
            {"scalar/relu.c": good_body.replace(
                "(void)quant;", "(void)quant;\n    if (quant->scale == 0.0F) { return INFR_OK; }"),
             "scalar/relu_i8.c": good_i8},
            good_header,
            "yet still carries `(void)quant`",
        ),
        (
            "B4 an i8 body cast to float is red",
            good_matrix,
            {"scalar/relu.c": good_body,
             "scalar/relu_i8.c": good_body.replace("relu_f32", "relu_i8").replace(
                 "in = (const float *)inputs[0];", "in = (const float *)inputs[0];")},
            good_header,
            "casts its first input to float",
        ),
        (
            "B5 a body that mentions stride is red",
            good_matrix,
            {"scalar/relu.c": good_body.replace("float *out;", "float *out;\n    int stride = 1;"),
             "scalar/relu_i8.c": good_i8},
            good_header,
            "mentions 'stride'",
        ),
        (
            "B6a a body the matrix does not account for is red",
            good_matrix.replace("tiers: { scalar: done }", "tiers: { scalar: {fp32/none: done, int8/none: na} }"),
            {"scalar/relu.c": good_body, "scalar/relu_i8.c": good_i8},
            good_header,
            "matrix has no `done` cell",
        ),
        (
            "B6b a typed export nobody declared is red",
            good_matrix,
            {"scalar/relu.c": good_body, "scalar/relu_i8.c": good_i8,
             "scalar/quant.c": "infr_status infr_helper_i8(float *out, uint32_t n) {\n"
                               "    (void)n;\n    (void)out;\n    return INFR_OK;\n}\n"},
            good_header,
            "an exported function the public contract does not name",
        ),
        (
            "a body for every done cell, shaped as specified, is green",
            good_matrix,
            {"scalar/relu.c": good_body, "scalar/relu_i8.c": good_i8},
            good_header,
            None,
        ),
    ]

    failures = 0
    for name, matrix, files, header, expected in cases:
        with tempfile.TemporaryDirectory(prefix="body-selftest-") as workdir:
            base = Path(workdir)
            (base / "src" / "kernel" / "scalar").mkdir(parents=True)
            (base / "include" / "infinfer" / "kernel").mkdir(parents=True)
            (base / "src" / "kernel" / "matrix.yml").write_text(matrix, encoding="utf-8")
            (base / "include" / "infinfer" / "kernel" / "kernel.h").write_text(header, encoding="utf-8")
            for rel, text in files.items():
                (base / "src" / "kernel" / rel).write_text(text, encoding="utf-8")
            problems = audit(base / "src" / "kernel" / "matrix.yml", base)
            joined = "\n".join(problems)
            ok = not problems if expected is None else expected in joined
            print(f"[body:selftest] {'PASS' if ok else 'FAIL'} {name}")
            if not ok:
                failures += 1
                print(f"[body:selftest]   expected: {expected!r}\n[body:selftest]   got: {problems}")
    if failures:
        print(f"[body:selftest] {failures} case(s) FAILED", file=sys.stderr)
        return 1
    print(f"[body:selftest] {len(cases)} case(s) behave as specified")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--matrix", default=None, help="matrix.yml to read")
    parser.add_argument("--selftest", action="store_true", help="prove each rule can fail")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    problems = audit(args.matrix, ROOT)
    for problem in problems:
        print(f"[body] {problem}")
    print(f"[body] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s))")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
