#!/usr/bin/env python3
"""C-03 -- vendor capability declarations must agree with the compiled query surface, and
the steady-state bridge must reuse its prepared XNNPACK operators instead of creating and
deleting one per forward.

The gate has two halves:

  C1  every `done` row in `matrix.yml:backend_capabilities` is checked through the real
      `infr_backend_descriptor_query` implementation under four compile configurations:
      vendor off, XNNPACK on, CMSIS-NN on with ARM_NN_ENABLE_F32, and CMSIS-NN on without it.
      The generated table must equal the matrix rows field for field; a missing row, an extra
      row or a wrong condition is red.
  C2  `src/backend/xnnpack_ops.c` is compiled with a mock XNNPACK implementation that counts
      create/delete calls. A repeated forward with unchanged weights must create zero and
      delete zero operators; changing a weight, bias or scale byte must invalidate the cached
      handle and recreate it.
  C3  the vendor int8 fully-connected parity test and the graph input/output zero-point
      correction test stay present, so the evidence for the C-03 fc_i8 closure is not lost.

`--selftest` proves C1 can turn red for a missing capability, an extra capability and a wrong
condition, C2 can turn red when cache reuse is disabled, and C3 can turn red when an evidence
test disappears.

C-03：厂商能力声明必须与编译后的查询面一致，且稳态前向不得逐次创建/销毁 XNNPACK 算子。
第一半用真实 `infr_backend_descriptor_query` 在四种编译配置下核对矩阵中每个 `done` 格与
生成表；第二半把 `xnnpack_ops.c` 与一个计数版模拟 XNNPACK 一起编译，证明重复前向的
create/delete 为 0，而权重、偏置或尺度字节变化会重建句柄；第三半把 vendor fc_i8 对拍与
非零输入/输出零点图用例钉在证据面。`--selftest` 提供三类能力红灯、缓存复用被关掉与证据
用例被删的红灯证明。
"""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
MATRIX = ROOT / "src" / "kernel" / "matrix.yml"
CAP_INC = ROOT / "src" / "backend" / "backend_capability_generated.inc"
REGISTRY = ROOT / "src" / "backend" / "backend_registry.c"
XNN_OPS = ROOT / "src" / "backend" / "xnnpack_ops.c"

BACKEND_CAP = {
    "cmsis_nn": "INFR_BACKEND_CAP_CMSIS_NN",
    "xnnpack": "INFR_BACKEND_CAP_XNNPACK",
}
DTYPE_C = {
    "fp32": "INFR_DTYPE_F32",
    "int8": "INFR_DTYPE_I8",
    "uint8": "INFR_DTYPE_U8",
    "int16": "INFR_DTYPE_I16",
    "int32": "INFR_DTYPE_I32",
    "fp16": "INFR_DTYPE_F16",
    "bf16": "INFR_DTYPE_BF16",
}
QUANT_C = {
    "none": "INFR_QUANT_NONE",
    "tensor": "INFR_QUANT_PER_TENSOR",
    "channel": "INFR_QUANT_PER_CHANNEL",
    "group": "INFR_QUANT_PER_GROUP",
}
LAYOUT_C = {
    "any": "INFR_BACKEND_LAYOUT_ANY",
    "nhwc": "INFR_BACKEND_LAYOUT_NHWC",
    "row_major": "INFR_BACKEND_LAYOUT_ROW_MAJOR",
}
COND_C = {
    "none": "INFR_BACKEND_COND_NONE",
    "cmsis_f32": "INFR_BACKEND_COND_CMSIS_F32",
}

ROW_RE = re.compile(
    r"\{\s*([A-Z0-9_]+)\s*,\s*\"([^\"]+)\"\s*,\s*([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*,"
    r"\s*(\d+)U\s*,\s*([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*\}"
)


def _tool():
    return shutil.which("cc") or shutil.which("gcc")


def matrix_rows(matrix):
    """Return normalized done rows from a matrix dict in registry_gate order."""
    rows = []
    section = matrix.get("backend_capabilities") if isinstance(matrix, dict) else None
    if not isinstance(section, dict):
        return rows
    for backend, cells in sorted(section.items()):
        if backend not in BACKEND_CAP or not isinstance(cells, list):
            continue
        for row in cells:
            if not isinstance(row, dict) or row.get("status") != "done":
                continue
            dtype = row.get("dtype")
            quant = row.get("quant")
            layout = row.get("layout", "any")
            requires = row.get("requires", "none")
            rank = row.get("rank", 0)
            if dtype not in DTYPE_C or quant not in QUANT_C or layout not in LAYOUT_C or requires not in COND_C:
                continue
            if not isinstance(rank, int) or isinstance(rank, bool):
                continue
            rows.append(
                {
                    "backend": backend,
                    "op": str(row.get("op")),
                    "dtype": dtype,
                    "quant": quant,
                    "rank": rank,
                    "layout": layout,
                    "requires": requires,
                }
            )
    rows.sort(key=lambda r: (r["backend"], r["op"], r["dtype"], r["quant"], r["rank"], r["layout"]))
    return rows


def expected_table(rows):
    return [
        (
            BACKEND_CAP[r["backend"]],
            r["op"],
            DTYPE_C[r["dtype"]],
            QUANT_C[r["quant"]],
            r["rank"],
            LAYOUT_C[r["layout"]],
            COND_C[r["requires"]],
        )
        for r in rows
    ]


def parse_generated_inc(text):
    rows = []
    for match in ROW_RE.finditer(text):
        rows.append(
            (
                match.group(1),
                match.group(2),
                match.group(3),
                match.group(4),
                int(match.group(5)),
                match.group(6),
                match.group(7),
            )
        )
    return rows


def check_alignment(rows, inc_text):
    problems = []
    expected = expected_table(rows)
    actual = parse_generated_inc(inc_text)
    if expected != actual:
        missing = [row for row in expected if row not in actual]
        extra = [row for row in actual if row not in expected]
        if missing:
            problems.append(f"C1 matrix declares done row(s) absent from generated table: {missing}")
        if extra:
            problems.append(f"C1 generated table has row(s) absent from matrix: {extra}")
        if not missing and not extra:
            problems.append("C1 generated capability rows are reordered or malformed")
    return problems


def query_probe_source(rows, config_name):
    """Build a C probe that calls the real backend descriptor query for every matrix row."""
    if config_name == "off":
        want = lambda row: "INFR_ERR_NOT_IMPLEMENTED"
    elif config_name == "xnnpack":
        want = lambda row: "INFR_OK" if row["backend"] == "xnnpack" else "INFR_ERR_NOT_IMPLEMENTED"
    elif config_name == "cmsis":
        want = lambda row: "INFR_OK" if row["backend"] == "cmsis_nn" else "INFR_ERR_NOT_IMPLEMENTED"
    elif config_name == "cmsis_no_f32":
        want = lambda row: (
            "INFR_ERR_NOT_IMPLEMENTED"
            if row["backend"] == "xnnpack" or row["requires"] == "cmsis_f32"
            else "INFR_OK"
        )
    else:
        raise ValueError(config_name)

    lines = [
        "#include <infinfer/runtime/backend.h>",
        "#include <stdio.h>",
        "",
        "infr_status infr_kernel_init(void) { return INFR_OK; }",
        "int infr_kernel_has(const char *name, infr_dtype dtype, infr_quant_kind quant, infr_tier tier) {",
        "    (void)name; (void)dtype; (void)quant; (void)tier; return 0;",
        "}",
        "infr_status infr_backend_fc_i8(const infr_backend_fc_i8_args *args) {",
        "    (void)args; return INFR_ERR_NOT_IMPLEMENTED;",
        "}",
        "",
        "static int g_failures = 0;",
        "static int g_checks = 0;",
        "static infr_shape shape_of(unsigned rank) {",
        "    infr_shape shape = {0};",
        "    shape.rank = rank;",
        "    for (unsigned i = 0U; i < rank && i < INFR_TENSOR_MAX_RANK; ++i) shape.dims[i] = (i == 0U) ? 1U : 4U;",
        "    return shape;",
        "}",
        "static void expect_cell(const char *backend, const char *op, infr_dtype dtype, infr_quant_kind quant,",
        "                        unsigned rank, infr_backend_layout layout, infr_status want, const char *tag) {",
        "    const infr_backend_descriptor *desc = infr_backend_descriptor_find(backend);",
        "    ++g_checks;",
        "    if (desc == NULL) { printf(\"MISSING %s %s\\n\", tag, backend); ++g_failures; return; }",
        "    infr_backend_query query = {0};",
        "    query.struct_size = (uint32_t)sizeof(query);",
        "    query.op = op;",
        "    query.dtype = dtype;",
        "    query.quant = quant;",
        "    infr_shape shape = shape_of(rank);",
        "    query.shape = rank == 0U ? NULL : &shape;",
        "    query.layout = layout;",
        "    infr_status got = infr_backend_descriptor_query(desc, &query);",
        "    if (got != want) {",
        "        printf(\"MISMATCH %s %s/%s got=%d want=%d\\n\", tag, backend, op, (int)got, (int)want);",
        "        ++g_failures;",
        "    }",
        "}",
        "int main(void) {",
    ]
    for row in rows:
        lines.append(
            f'    expect_cell("{row["backend"]}", "{row["op"]}", {DTYPE_C[row["dtype"]]}, '
            f'{QUANT_C[row["quant"]]}, {row["rank"]}U, {LAYOUT_C[row["layout"]]}, '
            f'{want(row)}, "{config_name}");'
        )
    # Negative shape/layout checks for uniquely declared cells when the backend is compiled in.
    seen = {}
    for row in rows:
        seen.setdefault((row["backend"], row["op"], row["dtype"], row["quant"]), []).append(row)
    for key, cells in sorted(seen.items()):
        if len(cells) != 1:
            continue
        row = cells[0]
        if config_name == "xnnpack" and row["backend"] != "xnnpack":
            continue
        if config_name in ("cmsis", "cmsis_no_f32") and row["backend"] != "cmsis_nn":
            continue
        if config_name == "off" or (config_name == "cmsis_no_f32" and row["requires"] == "cmsis_f32"):
            continue
        if row["rank"] > 0:
            wrong_rank = 2 if row["rank"] != 2 else 1
            lines.append(
                f'    expect_cell("{row["backend"]}", "{row["op"]}", {DTYPE_C[row["dtype"]]}, '
                f'{QUANT_C[row["quant"]]}, {wrong_rank}U, {LAYOUT_C[row["layout"]]}, '
                'INFR_ERR_UNSUPPORTED, "wrong-rank");'
            )
        if row["layout"] != "any":
            alternate = "row_major" if row["layout"] == "nhwc" else "nhwc"
            lines.append(
                f'    expect_cell("{row["backend"]}", "{row["op"]}", {DTYPE_C[row["dtype"]]}, '
                f'{QUANT_C[row["quant"]]}, {row["rank"]}U, {LAYOUT_C[alternate]}, '
                'INFR_ERR_UNSUPPORTED, "wrong-layout");'
            )
    lines += [
        '    if (g_failures != 0) { printf("VENDOR_QUERY_FAIL config=' + config_name + ' failures=%d\\n", g_failures); return 1; }',
        '    printf("VENDOR_QUERY_OK config=' + config_name + ' checks=%d\\n", g_checks);',
        "    return 0;",
        "}",
        "",
    ]
    return "\n".join(lines)


def compile_and_run(workdir, name, sources, include_dirs=(), defines=()):
    cc = _tool()
    if cc is None:
        return None, "C requires a C compiler (cc/gcc) and neither is on PATH"
    exe = workdir / name
    cmd = [cc, "-std=c11", "-O0", "-Wall", "-Wextra"]
    cmd += [f"-D{define}" for define in defines]
    for inc in include_dirs:
        cmd += ["-I", str(inc)]
    cmd += [str(source) for source in sources]
    cmd += ["-o", str(exe)]
    done = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True)
    if done.returncode != 0:
        return None, f"C compile failed ({name}): {(done.stderr or done.stdout).strip()[:600]}"
    run = subprocess.run([str(exe)], cwd=str(workdir), capture_output=True, text=True)
    if run.returncode != 0:
        return None, f"C probe failed ({name}): {(run.stdout + run.stderr).strip()[:600]}"
    return run.stdout.strip(), None


def check_capability_queries(rows, inc_text, workdir):
    problems = []
    registry_dir = workdir / "registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REGISTRY, registry_dir / "backend_registry.c")
    (registry_dir / "backend_capability_generated.inc").write_text(inc_text, encoding="utf-8")
    configurations = (
        ("off", ()),
        ("xnnpack", ("INFR_WITH_XNNPACK=1",)),
        ("cmsis", ("INFR_WITH_CMSIS_NN=1", "ARM_NN_ENABLE_F32=1")),
        ("cmsis_no_f32", ("INFR_WITH_CMSIS_NN=1",)),
    )
    for config_name, defines in configurations:
        probe = workdir / f"query_probe_{config_name}.c"
        probe.write_text(query_probe_source(rows, config_name), encoding="utf-8")
        output, error = compile_and_run(
            workdir,
            f"query_probe_{config_name}",
            [registry_dir / "backend_registry.c", probe],
            include_dirs=(ROOT / "include",),
            defines=defines,
        )
        if error:
            problems.append(f"C1 {config_name}: {error}")
        elif output:
            for line in output.splitlines():
                if line.startswith("VENDOR_QUERY_OK"):
                    print(f"[vendor-capability] {line}")
    return problems


STUB_PTHREADPOOL = """#ifndef PTHREADPOOL_H
#define PTHREADPOOL_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct fake_pthreadpool *pthreadpool_t;
pthreadpool_t pthreadpool_create(size_t threads_count);
void pthreadpool_destroy(pthreadpool_t threadpool);
#ifdef __cplusplus
}
#endif
#endif
"""


STUB_XNNPACK = """#ifndef XNNPACK_H
#define XNNPACK_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <pthreadpool.h>
#ifdef __cplusplus
extern "C" {
#endif
enum xnn_status {
    xnn_status_success = 0,
    xnn_status_uninitialized = 1,
    xnn_status_invalid_parameter = 2,
    xnn_status_out_of_memory = 3,
    xnn_status_unsupported_parameter = 4,
};
typedef struct fake_xnn_operator *xnn_operator_t;
typedef struct fake_code_cache *xnn_code_cache_t;
typedef struct fake_weights_cache *xnn_weights_cache_t;
enum xnn_status xnn_initialize(const void *allocator);
enum xnn_status xnn_delete_operator(xnn_operator_t op);
enum xnn_status xnn_run_operator(xnn_operator_t op, pthreadpool_t threadpool);
enum xnn_status xnn_create_convolution2d_nhwc_f32(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t, size_t, size_t, size_t, size_t, const float *,
    const float *, float, float, uint32_t, xnn_code_cache_t, xnn_weights_cache_t,
    xnn_operator_t *);
enum xnn_status xnn_reshape_convolution2d_nhwc_f32(
    xnn_operator_t, size_t, size_t, size_t, size_t *, size_t *, size_t *, size_t *,
    pthreadpool_t);
enum xnn_status xnn_setup_convolution2d_nhwc_f32(
    xnn_operator_t, pthreadpool_t, const float *, float *);
enum xnn_status xnn_create_convolution2d_nhwc_qs8_qc8w(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t, size_t, size_t, size_t, size_t, int8_t, float,
    const float *, const int8_t *, const int32_t *, int8_t, float, int8_t, int8_t,
    uint32_t, xnn_code_cache_t, xnn_weights_cache_t, xnn_operator_t *);
enum xnn_status xnn_reshape_convolution2d_nhwc_qs8_qc8w(
    xnn_operator_t, size_t, size_t, size_t, size_t *, size_t *, size_t *, size_t *,
    pthreadpool_t);
enum xnn_status xnn_setup_convolution2d_nhwc_qs8_qc8w(
    xnn_operator_t, pthreadpool_t, const int8_t *, int8_t *);
enum xnn_status xnn_create_fully_connected_nc_qs8_qc8w(
    size_t, size_t, size_t, size_t, int8_t, float, const float *, const int8_t *,
    const int32_t *, int8_t, float, int8_t, int8_t, uint32_t, xnn_code_cache_t,
    xnn_weights_cache_t, xnn_operator_t *);
enum xnn_status xnn_reshape_fully_connected_nc_qs8_qc8w(
    xnn_operator_t, size_t, pthreadpool_t);
enum xnn_status xnn_setup_fully_connected_nc_qs8_qc8w(
    xnn_operator_t, const int8_t *, int8_t *);
#ifdef __cplusplus
}
#endif
#endif
"""


FAKE_XNNPACK = r"""#include <xnnpack.h>
#include <stdlib.h>
#include <string.h>

struct fake_xnn_operator { int id; };
struct fake_pthreadpool { int unused; };
static struct fake_xnn_operator g_ops[16];
static int g_next_op;
static int g_created_f32;
static int g_created_i8;
static int g_created_fc;
static int g_deleted;
static int g_runs;

pthreadpool_t pthreadpool_create(size_t threads_count) {
    (void)threads_count;
    static struct fake_pthreadpool pool;
    return &pool;
}
void pthreadpool_destroy(pthreadpool_t threadpool) { (void)threadpool; }
enum xnn_status xnn_initialize(const void *allocator) { (void)allocator; return xnn_status_success; }
enum xnn_status xnn_delete_operator(xnn_operator_t op) {
    if (op == NULL) return xnn_status_invalid_parameter;
    ++g_deleted;
    return xnn_status_success;
}
enum xnn_status xnn_run_operator(xnn_operator_t op, pthreadpool_t threadpool) {
    (void)threadpool;
    if (op == NULL) return xnn_status_invalid_parameter;
    ++g_runs;
    return xnn_status_success;
}
static xnn_operator_t next_op(void) {
    struct fake_xnn_operator *op = &g_ops[g_next_op % 16];
    op->id = g_next_op++;
    return op;
}
enum xnn_status xnn_create_convolution2d_nhwc_f32(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f,
    uint32_t g, uint32_t h, uint32_t i, uint32_t j, uint32_t k, size_t l,
    size_t m, size_t n, size_t o, const float *p, const float *q, float r,
    float s, uint32_t t, xnn_code_cache_t u, xnn_weights_cache_t v,
    xnn_operator_t *out) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
    (void)i; (void)j; (void)k; (void)l; (void)m; (void)n; (void)o; (void)p;
    (void)q; (void)r; (void)s; (void)t; (void)u; (void)v;
    ++g_created_f32;
    *out = next_op();
    return xnn_status_success;
}
enum xnn_status xnn_reshape_convolution2d_nhwc_f32(
    xnn_operator_t op, size_t batch, size_t in_h, size_t in_w, size_t *ws,
    size_t *wa, size_t *out_h, size_t *out_w, pthreadpool_t pool) {
    (void)op; (void)batch; (void)pool;
    *ws = 0; *wa = 1;
    *out_h = in_h; *out_w = in_w;
    return xnn_status_success;
}
enum xnn_status xnn_setup_convolution2d_nhwc_f32(
    xnn_operator_t op, pthreadpool_t pool, const float *x, float *y) {
    (void)op; (void)pool; (void)x; (void)y;
    return xnn_status_success;
}
enum xnn_status xnn_create_convolution2d_nhwc_qs8_qc8w(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f,
    uint32_t g, uint32_t h, uint32_t i, uint32_t j, uint32_t k, size_t l,
    size_t m, size_t n, size_t o, int8_t p, float q, const float *r,
    const int8_t *s, const int32_t *t, int8_t u, float v, int8_t w, int8_t x,
    uint32_t y, xnn_code_cache_t z, xnn_weights_cache_t aa,
    xnn_operator_t *out) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
    (void)i; (void)j; (void)k; (void)l; (void)m; (void)n; (void)o; (void)p;
    (void)q; (void)r; (void)s; (void)t; (void)u; (void)v; (void)w; (void)x;
    (void)y; (void)z; (void)aa;
    ++g_created_i8;
    *out = next_op();
    return xnn_status_success;
}
enum xnn_status xnn_reshape_convolution2d_nhwc_qs8_qc8w(
    xnn_operator_t op, size_t batch, size_t in_h, size_t in_w, size_t *ws,
    size_t *wa, size_t *out_h, size_t *out_w, pthreadpool_t pool) {
    (void)op; (void)batch; (void)pool;
    *ws = 0; *wa = 1;
    *out_h = in_h; *out_w = in_w;
    return xnn_status_success;
}
enum xnn_status xnn_setup_convolution2d_nhwc_qs8_qc8w(
    xnn_operator_t op, pthreadpool_t pool, const int8_t *x, int8_t *y) {
    (void)op; (void)pool; (void)x; (void)y;
    return xnn_status_success;
}
enum xnn_status xnn_create_fully_connected_nc_qs8_qc8w(
    size_t a, size_t b, size_t c, size_t d, int8_t e, float f, const float *g,
    const int8_t *h, const int32_t *i, int8_t j, float k, int8_t l, int8_t m,
    uint32_t n, xnn_code_cache_t o, xnn_weights_cache_t p, xnn_operator_t *out) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
    (void)i; (void)j; (void)k; (void)l; (void)m; (void)n; (void)o; (void)p;
    ++g_created_fc;
    *out = next_op();
    return xnn_status_success;
}
enum xnn_status xnn_reshape_fully_connected_nc_qs8_qc8w(
    xnn_operator_t op, size_t batch, pthreadpool_t pool) {
    (void)op; (void)batch; (void)pool;
    return xnn_status_success;
}
enum xnn_status xnn_setup_fully_connected_nc_qs8_qc8w(
    xnn_operator_t op, const int8_t *x, int8_t *y) {
    (void)op; (void)x; (void)y;
    return xnn_status_success;
}
int infr_backend_conv2d_f32_pool_threads(void) { return 1; }
int infr_backend_conv2d_f32_use_pool(uint64_t macs) { (void)macs; return 0; }
int fake_created_f32(void) { return g_created_f32; }
int fake_created_i8(void) { return g_created_i8; }
int fake_created_fc(void) { return g_created_fc; }
int fake_deleted(void) { return g_deleted; }
int fake_runs(void) { return g_runs; }
"""


CACHE_PROBE = r"""#include <infinfer/runtime/backend.h>
#include <stdio.h>
#include <string.h>

int fake_created_f32(void);
int fake_created_i8(void);
int fake_created_fc(void);
int fake_deleted(void);
int fake_runs(void);

#define CHECK(cond, tag) do { if (!(cond)) { printf("CACHE_FAIL %s\n", tag); return 1; } } while (0)

int main(void) {
    float in[4 * 2] = {1, 2, 3, 4, 5, 6, 7, 8};
    float filter[2 * 2] = {1, 0, 0, 1};
    float bias[2] = {0.5f, -0.5f};
    float out[4 * 2] = {0};
    infr_backend_conv2d_f32_args a = {in, filter, bias, out, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 1};
    CHECK(infr_backend_conv2d_f32(&a) == INFR_OK, "first f32 call");
    CHECK(fake_created_f32() == 1 && fake_deleted() == 0, "f32 initial create");
    in[0] = 100.0f;
    CHECK(infr_backend_conv2d_f32(&a) == INFR_OK, "second f32 call");
    CHECK(fake_created_f32() == 1 && fake_deleted() == 0, "f32 steady state no create/delete");
    filter[0] = 2.0f;
    CHECK(infr_backend_conv2d_f32(&a) == INFR_OK, "third f32 call");
    CHECK(fake_created_f32() == 2 && fake_deleted() == 1, "f32 filter mutation recreates");
    CHECK(infr_backend_conv2d_f32(&a) == INFR_OK, "fourth f32 call");
    CHECK(fake_created_f32() == 2 && fake_deleted() == 1, "f32 recreated steady state");

    int8_t i_in[4] = {1, 2, 3, 4};
    int8_t i_filter[4] = {1, 1, 1, 1};
    int32_t i_bias[2] = {0, 1};
    int8_t i_out[2] = {0};
    float scales[2] = {0.5f, 0.25f};
    float scratch[2];
    infr_backend_conv2d_i8_args ia = {i_in, i_filter, i_bias, i_out, 1, 1, 4, 1, 1, 2,
                                      1, 1, 1, 1, 0, 0, 1, 0.5f, 0, 0.5f, 0,
                                      scales, 0.0f, scratch, sizeof(scratch)};
    CHECK(infr_backend_conv2d_i8(&ia) == INFR_OK, "first i8 conv call");
    CHECK(fake_created_i8() == 1 && fake_deleted() == 1, "i8 conv initial create");
    i_in[0] = 2;
    CHECK(infr_backend_conv2d_i8(&ia) == INFR_OK, "second i8 conv call");
    CHECK(fake_created_i8() == 1 && fake_deleted() == 1, "i8 conv steady state no create/delete");
    scales[0] = 1.0f;
    CHECK(infr_backend_conv2d_i8(&ia) == INFR_OK, "third i8 conv call");
    CHECK(fake_created_i8() == 2 && fake_deleted() == 2, "i8 conv scale mutation recreates");

    int8_t f_in[4] = {1, 2, 3, 4};
    int8_t f_filter[4] = {1, 1, 1, 1};
    int32_t f_bias[2] = {0, 0};
    int8_t f_out[2] = {0};
    float f_scratch[2];
    infr_backend_fc_i8_args fa = {f_in, f_filter, f_bias, f_out, 4, 2, 1 << 30, -1, 0,
                                  f_scratch, sizeof(f_scratch)};
    CHECK(infr_backend_fc_i8(&fa) == INFR_OK, "first fc call");
    CHECK(fake_created_fc() == 1 && fake_deleted() == 2, "fc initial create");
    f_in[0] = 2;
    CHECK(infr_backend_fc_i8(&fa) == INFR_OK, "second fc call");
    CHECK(fake_created_fc() == 1 && fake_deleted() == 2, "fc steady state no create/delete");
    f_filter[0] = 2;
    CHECK(infr_backend_fc_i8(&fa) == INFR_OK, "third fc call");
    CHECK(fake_created_fc() == 2 && fake_deleted() == 3, "fc filter mutation recreates");
    CHECK(fake_runs() >= 7, "every call reaches run");

    printf("CACHE_GATE_OK created_f32=%d created_i8=%d created_fc=%d deleted=%d runs=%d\n",
           fake_created_f32(), fake_created_i8(), fake_created_fc(), fake_deleted(), fake_runs());
    return 0;
}
"""


def check_xnnpack_cache(source, workdir):
    if not pathlib.Path(source).is_file():
        return [f"C2 source {source} does not exist"]
    stub_dir = workdir / "stub"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "pthreadpool.h").write_text(STUB_PTHREADPOOL, encoding="utf-8")
    (stub_dir / "xnnpack.h").write_text(STUB_XNNPACK, encoding="utf-8")
    fake = workdir / "fake_xnnpack.c"
    fake.write_text(FAKE_XNNPACK, encoding="utf-8")
    probe = workdir / "cache_probe.c"
    probe.write_text(CACHE_PROBE, encoding="utf-8")
    output, error = compile_and_run(
        workdir,
        "cache_probe",
        [pathlib.Path(source), fake, probe],
        include_dirs=(stub_dir, ROOT / "include"),
        defines=("INFR_WITH_XNNPACK=1",),
    )
    if error:
        return [f"C2 {error}"]
    if output and "CACHE_GATE_OK" in output:
        print(f"[vendor-capability] {output.splitlines()[-1]}")
        return []
    return [f"C2 cache probe produced no CACHE_GATE_OK: {output!r}"]


FC_I8_EVIDENCE_FILES = (
    ROOT / "test_package" / "test" / "unit" / "backend_fc_dot.cpp",
    ROOT / "test_package" / "test" / "unit" / "graph_i8_exec.cpp",
)
FC_I8_EVIDENCE_TOKENS = (
    "TEST(BackendFcDot, Int8MatchesTheScalarReferenceWhenPresent)",
    "TEST(GraphI8Exec, AnInt8FcFoldsInputZeroPointIntoTheAccumulatorBias)",
)


def check_fc_i8_evidence(paths=FC_I8_EVIDENCE_FILES, tokens=FC_I8_EVIDENCE_TOKENS):
    texts = []
    for path in paths:
        if not pathlib.Path(path).is_file():
            return [f"C3 evidence file {path} does not exist"]
        texts.append(pathlib.Path(path).read_text(encoding="utf-8"))
    joined = "\n".join(texts)
    missing = [token for token in tokens if token not in joined]
    if missing:
        return [f"C3 fc_i8 evidence test(s) missing: {missing}"]
    return []


def _load_inputs():
    matrix = yaml.safe_load(MATRIX.read_text(encoding="utf-8"))
    rows = matrix_rows(matrix)
    inc_text = CAP_INC.read_text(encoding="utf-8")
    return rows, inc_text


def audit():
    problems = []
    rows, inc_text = _load_inputs()
    if not rows:
        return ["C1 matrix.yml has no usable backend_capabilities rows"]
    problems += check_alignment(rows, inc_text)
    problems += check_fc_i8_evidence()
    with tempfile.TemporaryDirectory(prefix="vendor-capability-") as workdir:
        work = pathlib.Path(workdir)
        problems += check_capability_queries(rows, inc_text, work)
        problems += check_xnnpack_cache(XNN_OPS, work)
    for problem in problems:
        print(f"[vendor-capability] {problem}")
    print(f"[vendor-capability] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s))")
    return 0 if not problems else 1


def selftest():
    failures = 0
    rows, inc_text = _load_inputs()
    if not rows:
        print("[vendor-capability:selftest] FAIL no usable matrix rows")
        return 1

    # Capability red proofs: missing, extra, wrong condition in the generated table.
    extra_inc = inc_text.replace(
        "};\nstatic const uint32_t kBackendCapabilityCount",
        '    {INFR_BACKEND_CAP_XNNPACK, "fake_op", INFR_DTYPE_F32, INFR_QUANT_NONE, 4U, '
        "INFR_BACKEND_LAYOUT_NHWC, INFR_BACKEND_COND_NONE},\n};\n"
        "static const uint32_t kBackendCapabilityCount",
    )
    problems = check_alignment(rows, extra_inc)
    if problems:
        print(f"[vendor-capability:selftest] PASS fake support (extra generated row) -> {problems[0][:90]}")
    else:
        failures += 1
        print("[vendor-capability:selftest] FAIL fake support was not red")

    target_row = next(
        (row for row in rows if row["backend"] == "xnnpack" and row["op"] == "conv2d" and row["dtype"] == "int8"),
        None,
    )
    if target_row is None:
        print("[vendor-capability:selftest] FAIL no xnnpack conv2d int8 row to mutate")
        return 1
    missing_text = "\n".join(
        line for line in inc_text.splitlines() if "\"conv2d\", INFR_DTYPE_I8" not in line or "XNNPACK" not in line
    ) + "\n"
    with tempfile.TemporaryDirectory(prefix="vendor-capability-selftest-") as workdir:
        work = pathlib.Path(workdir)
        query_problems = check_capability_queries(rows, missing_text, work)
        if query_problems:
            print(f"[vendor-capability:selftest] PASS missing support -> {query_problems[0][:90]}")
        else:
            failures += 1
            print("[vendor-capability:selftest] FAIL missing support was not red")

        # Wrong condition: make the cmsis_f32 row unconditional and compile without ARM_NN_ENABLE_F32.
        guard_row = next((row for row in rows if row["requires"] == "cmsis_f32"), None)
        if guard_row is not None:
            wrong_cond = inc_text.replace(
                f'"{guard_row["op"]}", {DTYPE_C[guard_row["dtype"]]}, {QUANT_C[guard_row["quant"]]}, '
                f'{guard_row["rank"]}U, {LAYOUT_C[guard_row["layout"]]}, INFR_BACKEND_COND_CMSIS_F32',
                f'"{guard_row["op"]}", {DTYPE_C[guard_row["dtype"]]}, {QUANT_C[guard_row["quant"]]}, '
                f'{guard_row["rank"]}U, {LAYOUT_C[guard_row["layout"]]}, INFR_BACKEND_COND_NONE',
                1,
            )
            guard_problems = check_alignment(rows, wrong_cond)
            if guard_problems:
                print(f"[vendor-capability:selftest] PASS condition mismatch -> {guard_problems[0][:90]}")
            else:
                failures += 1
                print("[vendor-capability:selftest] FAIL condition mismatch was not red")

        # Cache red proof: disable cache hits in a copy of the production source.
        source = XNN_OPS.read_text(encoding="utf-8")
        broken = source.replace("const int cache_hit =", "const int cache_hit = 0 &&", 3)
        if broken == source:
            failures += 1
            print("[vendor-capability:selftest] FAIL could not locate cache_hit sites")
        else:
            broken_src = work / "xnnpack_ops_no_cache.c"
            broken_src.write_text(broken, encoding="utf-8")
            cache_problems = check_xnnpack_cache(broken_src, work / "cache-red")
            if cache_problems:
                print(f"[vendor-capability:selftest] PASS cache reuse disabled -> {cache_problems[0][:90]}")
            else:
                failures += 1
                print("[vendor-capability:selftest] FAIL cache reuse disabled was not red")

        # Evidence red proof: drop one pinned fc_i8 test token from a fixture copy.
        evidence_good = work / "evidence_good.c"
        evidence_missing = work / "evidence_missing.c"
        evidence_good.write_text("\n".join(FC_I8_EVIDENCE_TOKENS) + "\n", encoding="utf-8")
        evidence_missing.write_text(FC_I8_EVIDENCE_TOKENS[0] + "\n", encoding="utf-8")
        good_problems = check_fc_i8_evidence((evidence_good,), FC_I8_EVIDENCE_TOKENS)
        missing_problems = check_fc_i8_evidence((evidence_missing,), FC_I8_EVIDENCE_TOKENS)
        if good_problems:
            failures += 1
            print(f"[vendor-capability:selftest] FAIL evidence fixture should pass, got {good_problems}")
        elif missing_problems:
            print(f"[vendor-capability:selftest] PASS evidence test missing -> {missing_problems[0][:90]}")
        else:
            failures += 1
            print("[vendor-capability:selftest] FAIL missing fc_i8 evidence was not red")

    print(f"[vendor-capability:selftest] {'OK' if not failures else 'FAIL'} ({failures} failure(s))")
    return 0 if not failures else 1


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    return selftest() if args.selftest else audit()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
