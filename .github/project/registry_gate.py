#!/usr/bin/env python3
"""The kernel registry must say exactly what the matrix claims, and nothing else.

`src/kernel/matrix.yml` is the single source of legal combinations (INV-10). `census_gate.py`
ties it to `census.json` (does a `done` cell have a named test?), but the **third** list --
the `builtins[]` table inside each tier's `register.c` -- was tied to nothing. That gap has a
silent failure mode rather than a loud one: a parity test asks the registry for a row, gets
`NULL`, and calls `GTEST_SKIP()`. Drop one row from a registry and the suite still reports
100% passing with a skip nobody reads.

Rules:

  R1 the matrix parses and declares `kernels` with `dtype_quant` and `tiers`
  R2 every `done` cell has a registry row with that (name, dtype, quant, tier)
  R3 every registry row corresponds to a `done` cell -- a row nobody claims is drift too
  R4 a row's `.fn` is `infr_<tier>_<kernel>_<dtype-suffix>`, the convention every tier
     already follows; a mismatch means the row points at some other kernel's body
  R5 no two rows in one tier share a `.fn` -- copy-paste in a table is invisible otherwise
  R6 in a generated file the rows between the markers are exactly the rows the matrix
     implies -- and no row exists outside them; an ungenerated registry file has to be a
     declared exception, so a new tier cannot quietly add a fourth hand-written list

`--emit <tier>` prints the rows the matrix implies; `--write` puts them into the tables
that carry markers (then re-checks in the same run), so R2/R3 stop being the only thing
standing between a typo and a shipped row. `--selftest` proves each rule can fail on its
own fixture.

**为什么它值得存在**：矩阵与 census 之间有门禁，但每个档位 `register.c` 里的 `builtins[]`
第三份清单没有任何东西在管。它的失配是静默的——parity 测试拿不到行就 `GTEST_SKIP()`，
套件照报 100% 通过，只是多了一条没人读的跳过。
"""

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MATRIX = ROOT / "src/kernel/matrix.yml"

REGISTRY_FILES = ("register.c", "register_grad.c")

TIER_DIRS = {
    "scalar": "src/kernel/scalar",
    "x86": "src/kernel/x86",
    "arm_neon": "src/kernel/arm_neon",
    "arm_m": "src/kernel/arm_m",
    "rvv": "src/kernel/rvv",
    "vendor": "src/kernel/vendor",
}
TIER_ENUM = {
    "scalar": "INFR_TIER_SCALAR",
    "autovec": "INFR_TIER_AUTOVEC",
    "x86": "INFR_TIER_X86",
    "arm_neon": "INFR_TIER_ARM_NEON",
    "arm_m": "INFR_TIER_ARM_M",
    "rvv": "INFR_TIER_RVV",
    "vendor": "INFR_TIER_VENDOR",
}
DTYPE_ENUM = {
    "fp32": "INFR_DTYPE_F32",
    "int8": "INFR_DTYPE_I8",
    "int16": "INFR_DTYPE_I16",
    "i32": "INFR_DTYPE_I32",
    "fp16": "INFR_DTYPE_F16",
    "bf16": "INFR_DTYPE_BF16",
}
QUANT_ENUM = {
    "none": "INFR_QUANT_NONE",
    "tensor": "INFR_QUANT_PER_TENSOR",
    "channel": "INFR_QUANT_PER_CHANNEL",
    # `per-group` arrived with the four-bit decoder (B-4). It was missing here for one round, and
    # the two rows that need it declared `[int8, tensor]` instead -- so the matrix said one thing,
    # the registry row said another, and `registry_gate` was right to be red about it. The matrix
    # is the source of legal combinations; a reading the matrix cannot spell is a reading the tree
    # cannot claim.
    #
    # `per-group` 随四位解码器一起来的（B-4）。它在这里缺席了一轮，而那两行只能写成
    # `[int8, tensor]`——于是矩阵说一件事、注册行说另一件，`registry_gate` 红得有理。矩阵是合法
    # 组合的唯一来源；矩阵拼不出来的读法，就是树里认领不了的读法。
    "group": "INFR_QUANT_PER_GROUP",
}
DTYPE_SUFFIX = {"fp32": "f32", "int8": "i8", "int16": "i16", "i32": "i32",
                "fp16": "f16", "bf16": "bf16"}

ROW_RE = re.compile(
    r"\{\.name = \"([a-z0-9_]+)\"\s*,\s*"
    r"\.dtype = (INFR_DTYPE_[A-Z0-9_]+)\s*,\s*"
    r"\.quant = (INFR_QUANT_[A-Z0-9_]+)\s*,\s*"
    r"\.tier = (INFR_TIER_[A-Z0-9_]+)\s*,\s*"
    r"\.fn = ([A-Za-z0-9_]+)\s*,?\s*\}"
)

BEGIN = "INFR-REGISTRY:GENERATED-BEGIN"
END = "INFR-REGISTRY:GENERATED-END"

# Files whose table `--write` fills. The second element says which half of the tier's done
# cells belongs there: a reverse body is its own kernel in the matrix (`<op>_grad`) and it
# lives in a separate translation unit so an inference-only consumer can trim it away
# (`trim_gate.py`).
GENERATED = {
    "src/kernel/scalar/register.c": ("scalar", "forward"),
    "src/kernel/scalar/register_grad.c": ("scalar", "reverse"),
    "src/kernel/x86/register.c": ("x86", "forward"),
    "src/kernel/arm_neon/register.c": ("arm_neon", "forward"),
    "src/kernel/rvv/register.c": ("rvv", "forward"),
}

# Registry files that stay hand-written, with the reason. This is not a to-do list: their
# tables are not a partition of the tier's cells. `arm_m` splits one tier in two because
# one half needs a different feature flag, and `vendor`'s table only exists inside the
# library's own guard; expressing either would mean inventing a grouping model. R2/R3
# still hold these rows to the matrix, and `--write` refuses to touch them.
DEFERRED = {
    "src/kernel/arm_m/register.c": "two tables, split by __ARM_FEATURE_SIMD32",
    "src/kernel/vendor/register.c": "one table inside INFR_WITH_CMSIS_NN",
}


def load_yaml(path):
    try:
        import yaml
    except ImportError:
        raise SystemExit("registry_gate: PyYAML is missing (pip install pyyaml)")
    return yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))


def done_cells(matrix):
    """{tier: {(kernel, dtype, quant), ...}} for every `done` claim."""
    out = {}
    for name, entry in matrix["kernels"].items():
        pairs = [tuple(pair) for pair in entry["dtype_quant"]]
        for tier, claim in entry["tiers"].items():
            if isinstance(claim, str):
                resolved = {pair: claim for pair in pairs}
            else:
                resolved = {tuple(key.split("/")): value for key, value in claim.items()}
            for pair, status in resolved.items():
                if status == "done":
                    out.setdefault(tier, set()).add((name, pair[0], pair[1]))
    return out


def parse_rows(text):
    return [
        {
            "name": name,
            "dtype": dtype,
            "quant": quant,
            "tier": tier,
            "fn": fn,
        }
        for name, dtype, quant, tier, fn in ROW_RE.findall(text)
    ]


def check(matrix, registry_texts):
    """R1-R5 over a matrix and {tier: register.c text}. Returns a problem list."""
    problems = []
    if not isinstance(matrix, dict) or matrix.get("schema") != 1:
        return ["registry: matrix.yml must declare `schema: 1`"]
    if not isinstance(matrix.get("kernels"), dict) or not matrix["kernels"]:
        return ["registry: matrix.yml has no `kernels` map"]

    claims = done_cells(matrix)

    for tier in sorted(claims):
        if tier not in TIER_DIRS:
            problems.append(f"registry: tier '{tier}' claims done cells but has no registry directory")
        elif tier not in registry_texts:
            problems.append(f"registry: tier '{tier}' claims done cells but has no register.c")

    # R4/R5 first, so a broken row is reported before the set comparisons use it.
    for tier, text in sorted(registry_texts.items()):
        rows = parse_rows(text)
        seen = {}
        for row in rows:
            if row["tier"] != TIER_ENUM.get(tier):
                problems.append(
                    f"registry: {tier}/register.c has a row for '{row['name']}' whose tier is "
                    f"{row['tier']} (expected {TIER_ENUM.get(tier)})"
                )
            want = f"infr_{tier}_{row['name']}_"
            if not row["fn"].startswith(want):
                problems.append(
                    f"registry: {tier}/register.c wires '{row['name']}' to {row['fn']}, which does "
                    f"not follow the infr_{tier}_{row['name']}_<dtype> convention"
                )
            if row["fn"] in seen:
                problems.append(
                    f"registry: {tier}/register.c uses {row['fn']} twice "
                    f"('{seen[row['fn']]}' and '{row['name']}')"
                )
            seen[row["fn"]] = row["name"]

    # R2: every claim is registered.
    for tier, cells in sorted(claims.items()):
        if tier not in registry_texts:
            continue
        rows = parse_rows(registry_texts[tier])
        have = {(r["name"], r["dtype"], r["quant"]) for r in rows if r["tier"] == TIER_ENUM.get(tier)}
        for name, dtype, quant in sorted(cells):
            key = (name, DTYPE_ENUM.get(dtype, dtype), QUANT_ENUM.get(quant, quant))
            if key not in have:
                problems.append(
                    f"registry: {tier}/register.c is missing a row for the done cell "
                    f"'{name}/{dtype}/{quant}' -- a parity test would silently skip it"
                )

    # R3: every row is claimed.
    for tier, text in sorted(registry_texts.items()):
        tier_cells = claims.get(tier, set())
        for row in parse_rows(text):
            if row["tier"] != TIER_ENUM.get(tier):
                continue
            match = [
                (name, dtype, quant)
                for name, dtype, quant in tier_cells
                if name == row["name"]
                and DTYPE_ENUM.get(dtype, dtype) == row["dtype"]
                and QUANT_ENUM.get(quant, quant) == row["quant"]
            ]
            if not match:
                problems.append(
                    f"registry: {tier}/register.c registers '{row['name']}' for {row['dtype']}/"
                    f"{row['quant']} but matrix.yml does not claim that cell as done"
                )
    return problems


def read_registries(root):
    """Every registry source a tier contributes, concatenated per tier.

    The scalar tier has two on purpose: plain forward rows live in `register.c` (linked into every
    binary) and reverse rows in `register_grad.c` (linked only when a consumer trains -- see
    `trim_gate.py`). Both are rows of the same registry and both must be tied to the matrix, so the
    comparison is over the concatenation; R4's duplicate check then still catches a body registered
    twice, which is the failure the split could otherwise hide.
    """
    texts = {}
    for tier, relative in TIER_DIRS.items():
        parts = []
        for name in REGISTRY_FILES:
            path = pathlib.Path(root) / relative / name
            if path.is_file():
                parts.append(path.read_text(encoding="utf-8"))
        if parts:
            texts[tier] = "\n".join(parts)
    return texts


def render_rows(matrix, tier, half):
    """The rows the matrix implies for one table, in the order they are written.

    One row per line block, sorted by (kernel, dtype, quant): the order is a property of
    the matrix, not of whoever last typed the table, so regenerating a file that nobody
    touched cannot produce a diff.

    A row whose single-line form fits the 120-column limit is written on one line, which is
    what clang-format would do with it -- so `--write` alone leaves the format gate green and
    does not need a formatter on PATH to be reproducible.
    """
    want_reverse = half == "reverse"
    out = []
    for name, dtype, quant in sorted(done_cells(matrix).get(tier, set())):
        if name.endswith("_grad") != want_reverse:
            continue
        fields = (
            ('name', f'"{name}"'),
            ("dtype", DTYPE_ENUM[dtype]),
            ("quant", QUANT_ENUM[quant]),
            ("tier", TIER_ENUM[tier]),
            ("fn", f"infr_{tier}_{name}_{DTYPE_SUFFIX[dtype]}"),
        )
        packed = "        {" + ", ".join(f".{key} = {value}" for key, value in fields) + "},\n"
        if len(packed) <= 121:
            out.append(packed)
            continue
        out.append(
            "        {.name = %s,\n"
            "         .dtype = %s,\n"
            "         .quant = %s,\n"
            "         .tier = %s,\n"
            "         .fn = %s},\n"
            % tuple(value for _key, value in fields)
        )
    return "".join(out)


def emit(matrix, tier):
    """The rows the matrix implies for one tier, ready to paste into register.c."""
    if tier not in TIER_DIRS:
        raise SystemExit(f"registry_gate: unknown tier '{tier}'")
    print(render_rows(matrix, tier, "forward") + render_rows(matrix, tier, "reverse"), end="")


def split_region(text):
    """(before, body, after) around the marker pair, markers included in the outer parts."""
    lines = text.splitlines(keepends=True)
    begin = end = None
    for index, line in enumerate(lines):
        if BEGIN in line:
            if begin is not None:
                return None
            begin = index
        elif END in line:
            if begin is None:
                return None
            end = index
            break
    if begin is None or end is None:
        return None
    return ("".join(lines[: begin + 1]), "".join(lines[begin + 1 : end]), "".join(lines[end:]))


def write(matrix, root):
    """Fill every generated table from the matrix. Returns the files that changed."""
    root = pathlib.Path(root)
    changed = []
    for relative, (tier, half) in sorted(GENERATED.items()):
        path = root / relative
        if not path.is_file():
            raise SystemExit(f"registry_gate: {relative} is in GENERATED but missing")
        text = path.read_text(encoding="utf-8")
        region = split_region(text)
        if region is None:
            raise SystemExit(f"registry_gate: {relative} has no '{BEGIN}' / '{END}' pair to fill")
        before, _body, after = region
        filled = before + render_rows(matrix, tier, half) + after
        if filled != text:
            path.write_text(filled, encoding="utf-8")
            changed.append(relative)
    return changed


def check_generated(matrix, root):
    """R6 over {relative path: text} read from `root`."""
    problems = []
    root = pathlib.Path(root)
    known = set(GENERATED) | set(DEFERRED)
    for relative, (tier, half) in sorted(GENERATED.items()):
        path = root / relative
        if not path.is_file():
            # A missing registry file is R2's problem (`tier ... has no register.c`), not
            # a drift between a table and the matrix.
            continue
        text = path.read_text(encoding="utf-8")
        region = split_region(text)
        if region is None:
            problems.append(
                f"registry: {relative} has no (or more than one) '{BEGIN}' / '{END}' pair, "
                f"so its table cannot be held to the matrix"
            )
            continue
        before, body, after = region
        want = parse_rows(render_rows(matrix, tier, half))
        have = parse_rows(body)
        if have != want:
            missing = [row for row in want if row not in have]
            extra = [row for row in have if row not in want]
            problems.append(
                f"registry: {relative} between the markers is not what the matrix implies "
                f"({len(missing)} missing, {len(extra)} unexpected, {len(have)} vs {len(want)} rows); "
                f"run .github/project/registry_gate.py --write"
            )
        outside = parse_rows(before) + parse_rows(after)
        if outside:
            problems.append(
                f"registry: {relative} has '{outside[0]['name']}' typed outside the generated "
                f"region -- a row in a derived file must come from the matrix"
            )
    for path in sorted((root / "src/kernel").glob("*/register*.c")):
        relative = path.relative_to(root).as_posix()
        if relative not in known:
            problems.append(
                f"registry: {relative} is neither generated (GENERATED) nor a declared "
                f"exception (DEFERRED) -- triage it, or its table becomes the fourth "
                f"hand-written list"
            )
    return problems


def _matrix(fixtures):
    return {"schema": 1, "kernels": fixtures}


def selftest():
    failures = 0

    good_matrix = _matrix(
        {
            "relu": {
                "dtype_quant": [["fp32", "none"]],
                "tiers": {"scalar": "done"},
            }
        }
    )
    good_text = (
        "static const infr_kernel_desc builtins[] = {\n"
        '    {.name = "relu",\n     .dtype = INFR_DTYPE_F32,\n     .quant = INFR_QUANT_NONE,\n'
        "     .tier = INFR_TIER_SCALAR,\n     .fn = infr_scalar_relu_f32},\n};\n"
    )

    if check(good_matrix, {"scalar": good_text}):
        failures += 1
        print(f"[registry:selftest] FAIL a matching registry must be green, got {check(good_matrix, {'scalar': good_text})}")
    else:
        print("[registry:selftest] PASS a matching registry is green")

    cases = [
        (
            "R2 a done cell with no row is red (the silent skip)",
            good_matrix,
            {"scalar": "static const infr_kernel_desc builtins[] = {\n};\n"},
            "silently skip it",
        ),
        (
            "R3 a row nobody claims is red",
            _matrix({"relu": {"dtype_quant": [["fp32", "none"]], "tiers": {"scalar": "todo"}}}),
            {"scalar": good_text},
            "does not claim that cell as done",
        ),
        (
            "R4 a row wired to another kernel's body is red",
            good_matrix,
            {"scalar": good_text.replace("infr_scalar_relu_f32", "infr_scalar_fc_f32")},
            "does not follow the infr_scalar_relu_<dtype> convention",
        ),
        (
            "R5 the same body registered twice is red",
            good_matrix,
            {
                "scalar": good_text.replace(
                    "};\n",
                    '    {.name = "relu",\n     .dtype = INFR_DTYPE_I8,\n     .quant = INFR_QUANT_NONE,\n'
                    "     .tier = INFR_TIER_SCALAR,\n     .fn = infr_scalar_relu_f32},\n};\n",
                )
            },
            "uses infr_scalar_relu_f32 twice",
        ),
        (
            "R4 a row whose tier enum disagrees with its file is red",
            good_matrix,
            {"scalar": good_text.replace("INFR_TIER_SCALAR", "INFR_TIER_X86")},
            "(expected INFR_TIER_SCALAR)",
        ),
        (
            "R1 a matrix without kernels is red",
            {"schema": 1},
            {},
            "has no `kernels` map",
        ),
    ]

    for label, matrix, texts, phrase in cases:
        problems = check(matrix, texts)
        hit = [p for p in problems if phrase in p]
        if hit:
            print(f"[registry:selftest] PASS {label} -> {hit[0]}")
        else:
            failures += 1
            print(f"[registry:selftest] FAIL {label}: expected '{phrase}', got {problems}")

    # R6 reads files, so each fixture gets a throwaway tree.
    scalar_c = "src/kernel/scalar/register.c"
    good_region = (
        "static const infr_kernel_desc builtins[] = {\n"
        f"    /* {BEGIN} (generated from src/kernel/matrix.yml; do not edit) */\n"
        + render_rows(good_matrix, "scalar", "forward")
        + f"    /* {END} */\n}};\n"
    )
    stray_row = (
        '    {.name = "max", .dtype = INFR_DTYPE_F32, .quant = INFR_QUANT_NONE, '
        ".tier = INFR_TIER_SCALAR, .fn = infr_scalar_max_f32},\n"
    )
    generated_cases = [
        ("R6 a table that matches the matrix is green", {scalar_c: good_region}, None),
        (
            "R6 a hand-edited row inside the markers is red",
            {scalar_c: good_region.replace("INFR_DTYPE_F32", "INFR_DTYPE_I8")},
            "is not what the matrix implies",
        ),
        (
            "R6 a row typed outside the markers is red",
            {scalar_c: good_region + stray_row},
            "typed outside the generated region",
        ),
        ("R6 a file without markers is red", {scalar_c: "int x;\n"}, "no (or more than one)"),
        (
            "R6 an untriaged registry file is red",
            {scalar_c: good_region, "src/kernel/zzz/register.c": "int y;\n"},
            "neither generated (GENERATED) nor a declared exception",
        ),
    ]
    import tempfile

    for label, files, phrase in generated_cases:
        with tempfile.TemporaryDirectory() as tmp:
            for relative, text in files.items():
                path = pathlib.Path(tmp) / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            problems = check_generated(good_matrix, tmp)
        if phrase is None:
            if not problems:
                print(f"[registry:selftest] PASS {label}")
            else:
                failures += 1
                print(f"[registry:selftest] FAIL {label}: expected no problem, got {problems}")
            continue
        hit = [p for p in problems if phrase in p]
        if hit:
            print(f"[registry:selftest] PASS {label} -> {hit[0]}")
        else:
            failures += 1
            print(f"[registry:selftest] FAIL {label}: expected '{phrase}', got {problems}")

    if failures:
        print(f"[registry:selftest] FAIL ({failures} fixture(s))", file=sys.stderr)
        return 1
    print("[registry:selftest] OK")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", default=str(MATRIX), help="matrix.yml to read")
    parser.add_argument("--root", default=str(ROOT), help="tree that holds src/kernel/*/register.c")
    parser.add_argument("--emit", metavar="TIER", help="print the rows the matrix implies for one tier")
    parser.add_argument("--write", action="store_true", help="fill every generated table from the matrix, then check")
    parser.add_argument("--selftest", action="store_true", help="prove every rule can fail")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    matrix = load_yaml(args.matrix)
    if args.emit:
        emit(matrix, args.emit)
        return 0
    if args.write:
        changed = write(matrix, args.root)
        print(f"[registry] wrote {len(changed)} table(s)" + ((": " + ", ".join(changed)) if changed else ""))

    problems = check(matrix, read_registries(args.root)) + check_generated(matrix, args.root)
    if problems:
        for problem in problems:
            print(f"[registry] {problem}", file=sys.stderr)
        print(f"[registry] FAIL ({len(problems)} problem(s))", file=sys.stderr)
        return 1
    total = sum(len(cells) for cells in done_cells(matrix).values())
    print(f"[registry] OK ({total} done cell(s) all registered, no orphan row)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
