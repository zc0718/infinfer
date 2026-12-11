/* M0-e measurement harness: instructions per element for the non-convolution rows.
 *
 * Why this file exists: `measure_instr_ab.c` closes the convolution and dense rows and says so in
 * its own header ("Still not covered: the elementwise/pooling operators (M0-e)"). Those rows are
 * the ones the G7a coverage table lists as blank -- `exp`, `tanh`, `rsqrt`, `shift`, `maximum`,
 * `minimum`, `div`, `leaky_relu`, `copy`, `sub`, `softmax_row`, `dwconv3x3` -- and a blank cell
 * cannot be priced, ranked or optimised. This harness gives each of them the same treatment the
 * convolution rows already have: an absolute count on a target ISA, taken as a difference between
 * a build that calls the body `reps` times and one that calls it zero times, so startup and
 * fill loops cancel instead of being attributed to the body.
 *
 * 为什么要有它：`measure_instr_ab.c` 只覆盖卷积与稠密行，它自己的文件头就写着"尚未覆盖逐元素/
 * 池化算子（M0-e）"。而 G7a 覆盖表里空白的那批格正是这些行——没有读数就没法定价、排序、优化。
 * 本骨架给每一行与卷积行同一套待遇：目标 ISA 上的绝对指令数，用"调用 reps 次 vs 调用 0 次"的
 * 差值取得，启动与填充循环因此被减掉，而不是悄悄算进内核成本。
 *
 * Why instructions and not time: ADR-008. There is no silicon; a qemu time ratio is not a property
 * of the board, while an instruction count is a property of the code the compiler emitted for that
 * ISA. Determinism is the acceptance criterion: the same arguments must produce the identical
 * count twice, or the number is not reported.
 *
 * 为什么数指令而不是计时：ADR-008。没有硅片；qemu 的时间比值不是板子的性质，而指令数是编译器为
 * 该 ISA 生成的代码的性质。判据是确定性：同样的参数连跑两次必须逐条相同，否则这个数不报。
 *
 * How to run (aarch64 shown; swap the compiler and `-march` for armv7hf / rv64):
 *
 *   .github/project/qa/measure/run_elem_ab.sh aarch64 <cpu> [rows...]
 *
 * which builds a clean object tree, cross-compiles this file, and prints `instr/elem` per row with
 * the row's tier named. `rows` defaults to every row the build registers.
 *
 * The trace file must be unique per run: `-d exec` writes to stderr, so a fixed path lets two
 * concurrent runs append into one file (measured on 2026-12-08, see `measure_instr_ab.c`). The
 * driver script uses `mktemp` per run.
 *
 * `element_count` is the kernel's own: elementwise rows take the last argument directly; `sum` and
 * `max` are per-row reductions and are measured with the same width so the two are comparable;
 * `dwconv3x3` reads nine floats and nine weights per output element; `softmax_row` is an int8 row
 * and is measured at the width its table supports.
 *
 * 逐元素行直接用最后一个参数作为 `element_count`；`sum`/`max` 是逐行归约，用同一宽度以便可比；
 * `dwconv3x3` 每个输出元素读九个浮点与九个权重；`softmax_row` 是 int8 行，按它表支持的宽度测。
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <infinfer/infinfer.h>

#define N_MAX 65536U
#define DWIN (N_MAX * 9U)

static float xf[N_MAX];
static float yf[N_MAX];
static float zf[N_MAX];
static float dw_in[DWIN];
static float dw_w[DWIN];
static int8_t x8[N_MAX];
static int8_t y8[N_MAX];
static int8_t z8[N_MAX];
static volatile uint32_t sink;

typedef struct row {
    const char *name;
    infr_dtype dtype;
    infr_quant_kind quant;
    int inputs; /* 2 for binary rows, 1 for unary ones */
    int is_i8;
    int is_dwconv;
} row;

#define ROW(nm, dt, qt, ni, i8, dw) {nm, dt, qt, ni, i8, dw}

/* One entry per G7a blank (or reference) row; the harness refuses a name it does not know, so a
 * typo cannot be measured as a different kernel. */
static const row ROWS[] = {
    ROW("add", INFR_DTYPE_F32, INFR_QUANT_NONE, 2, 0, 0),
    ROW("sub", INFR_DTYPE_F32, INFR_QUANT_NONE, 2, 0, 0),
    ROW("mul", INFR_DTYPE_F32, INFR_QUANT_NONE, 2, 0, 0),
    ROW("div", INFR_DTYPE_F32, INFR_QUANT_NONE, 2, 0, 0),
    ROW("maximum", INFR_DTYPE_F32, INFR_QUANT_NONE, 2, 0, 0),
    ROW("minimum", INFR_DTYPE_F32, INFR_QUANT_NONE, 2, 0, 0),
    ROW("leaky_relu", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("scale", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("shift", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("exp", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("tanh", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("sigmoid", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("rsqrt", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("sum", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("max", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("copy", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 0),
    ROW("dwconv3x3", INFR_DTYPE_F32, INFR_QUANT_NONE, 2, 0, 1),
    ROW("add", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, 2, 1, 0),
    ROW("sub", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, 2, 1, 0),
    ROW("relu", INFR_DTYPE_I8, INFR_QUANT_NONE, 1, 1, 0),
    ROW("max", INFR_DTYPE_I8, INFR_QUANT_NONE, 1, 1, 0),
    ROW("copy", INFR_DTYPE_I8, INFR_QUANT_NONE, 1, 1, 0),
    ROW("softmax_row", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, 1, 1, 0),
};

#define N_ROWS ((int)(sizeof(ROWS) / sizeof(ROWS[0])))

static void fill(uint32_t n, int is_dwconv, int is_i8) {
    uint32_t i;
    /* Only the region the row reads: filling the whole static arena made every run pay ~1.3M
     * stores before `main`, which is a startup term larger than the body under test. Measured
     * 2026-12-11: the first sweep spent >10 s per qemu run, all of it in this loop. */
    const uint32_t nf = is_dwconv ? n * 9U : n;
    for (i = 0U; i < nf; ++i) {
        xf[i] = (float)((int)(i % 97U) - 48) * 0.0625F;
        yf[i] = (float)((int)(i % 89U) - 44) * 0.03125F;
        zf[i] = 0.0F;
    }
    for (i = 0U; is_dwconv && i < nf; ++i) {
        dw_in[i] = (float)((int)(i % 41U) - 20) * 0.015625F;
        dw_w[i] = (float)((int)(i % 37U) - 18) * 0.015625F;
    }
    for (i = 0U; is_i8 && i < n; ++i) {
        x8[i] = (int8_t)((int)(i % 61U) - 30);
        y8[i] = (int8_t)((int)(i % 53U) - 26);
        z8[i] = 0;
    }
}

int main(int argc, char **argv) {
    const row *r = NULL;
    const infr_kernel_desc *k;
    infr_quant q;
    int tier;
    long reps;
    long n;
    long rep;
    infr_status status;
    int i;

    if (argc < 5) {
        fprintf(stderr, "usage: %s <name> <tier> <reps> <element_count> [f32|i8]\n", argv[0]);
        return 2;
    }
    {
        const int want_i8 = (argc > 5 && strcmp(argv[5], "i8") == 0);
        for (i = 0; i < N_ROWS; ++i) {
            if (strcmp(argv[1], ROWS[i].name) == 0 &&
                ROWS[i].dtype == (want_i8 ? INFR_DTYPE_I8 : INFR_DTYPE_F32)) {
                r = &ROWS[i];
                break;
            }
        }
    }
    if (r == NULL) {
        fprintf(stderr, "unknown row '%s'\n", argv[1]);
        return 2;
    }
    tier = atoi(argv[2]);
    reps = atol(argv[3]);
    n = atol(argv[4]);
    if (n < 1 || n > (long)N_MAX) {
        fprintf(stderr, "element_count out of range\n");
        return 2;
    }
    if (infr_kernel_init() != INFR_OK) {
        fprintf(stderr, "kernel init failed\n");
        return 3;
    }
    k = infr_kernel_find(r->name, r->dtype, r->quant, (infr_tier)tier);
    if (k == NULL) {
        printf("missing %s dtype=%d quant=%d tier=%d\n", r->name, (int)r->dtype, (int)r->quant, tier);
        return 4;
    }
    memset(&q, 0, sizeof q);
    q.kind = r->quant;
    q.scale = 0.0078125F;
    if (r->quant != INFR_QUANT_NONE) {
        q.zero_point = 0;
    }
    fill((uint32_t)n, r->is_dwconv, r->is_i8);

    if (r->is_dwconv) {
        const void *in[2] = {dw_in, dw_w};
        void *out[1] = {yf};
        for (rep = 0; rep < reps; ++rep) {
            status = k->fn(in, out, (uint32_t)n, &q);
            if (status != INFR_OK) {
                printf("status %d\n", (int)status);
                return 5;
            }
        }
    } else if (r->is_i8) {
        const void *in[2] = {x8, y8};
        void *out[1] = {z8};
        for (rep = 0; rep < reps; ++rep) {
            status = k->fn(in, out, (uint32_t)n, &q);
            if (status != INFR_OK) {
                printf("status %d\n", (int)status);
                return 5;
            }
        }
        sink = (uint32_t)(uint8_t)z8[0];
    } else {
        const void *in[2] = {xf, yf};
        void *out[1] = {zf};
        for (rep = 0; rep < reps; ++rep) {
            status = k->fn(in, out, (uint32_t)n, &q);
            if (status != INFR_OK) {
                printf("status %d\n", (int)status);
                return 5;
            }
        }
        sink = (uint32_t)zf[0];
    }
    printf("ok %s tier=%d reps=%ld n=%ld sink=%u\n", r->name, tier, reps, n, sink);
    return 0;
}
