/* measure_graph_fc_i8.c -- does a **graph** containing one int8 `fc` node produce the reference
 * numbers, on both build configurations?
 *
 * G-392's open item, and the reason it exists: the capability (`infr_backend_fc_i8`) was measured
 * against the reference, but the *graph seam* that calls it was only wired, never exercised. "The
 * capability is right" and "the graph uses it correctly" are two claims, and the second one is the
 * one a shipped build depends on.
 *
 * The image is self-contained: it computes the same layer twice **in the same run** --
 *   * once by the reference loop (`infr_scalar_fc_i8` per row and column, which is exactly what
 *     `graph_exec.cpp` falls back to), and
 *   * once by `infr_graph_forward` over a one-node graph --
 * and compares all `rows * cols` outputs. So the plain build proves "the graph equals the reference
 * loop", and the `--bridge` build proves the same thing with the vendor engaged and counted.
 *
 * Exit codes:
 *     0            identical on every output element
 *     1..127       differs; the code is the largest absolute difference, in int8 code points
 *     2xx          setup failure (the stage that failed is encoded in the value)
 *     240          `--bridge` only: the vendor was never reached, so "identical" proves nothing
 *     250          architectural fault
 *
 * Build and run: python3 .github/project/qa/prep/measure_graph_fc_i8.py
 */
#include <stdint.h>
#include <string.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/graph_exec.h>

#include "scalar_internal.h"

#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
/* Only the bridge build names the vendor types, because only it wraps a vendor call. Including the
 * header unconditionally would make the plain build depend on a package it does not use.
 *
 * 只有 bridge 构建会提到厂商类型，因为只有它包一个厂商调用。无条件包含该头文件会让 plain 构建依赖
 * 一个它并不使用的包。 */
#include <arm_nnfunctions.h>
#endif

/* Two rows on purpose. A single row would pass even if the graph called the vendor once and reused
 * the answer for every row; with two, the row loop is exercised and a wrong `input` offset shows.
 *
 * 故意两行。单行时"只调一次厂商、把答案复用给所有行"也能通过；两行才把行循环跑到，错的行内偏移才会
 * 露出来。 */
#define ROWS 2U
#define TERMS 64U
#define OUT 8U

#define IN_COUNT (ROWS * TERMS)
#define W_COUNT (OUT * TERMS)
#define OUT_COUNT (ROWS * OUT)

extern unsigned _estack;
extern unsigned _sidata, _sdata, _edata;

static int8_t g_x[IN_COUNT];
static int8_t g_w[W_COUNT];
static int8_t g_out_ref[OUT_COUNT];
static unsigned char g_arena[16384];

/* `--bridge` counts calls that did not come from the image's own reference loop, i.e. calls made by
 * the graph's seam. A zero count is a hard failure: "the graph and the reference agree" would then be
 * a statement about a seam that was never reached.
 *
 * `--bridge` 统计的不是镜像自己参考循环发出的调用，也就是图层接缝发出的那些。计数为 0 是硬失败：
 * 否则"图与参考一致"讲的是一条根本没被碰到的接缝。 */
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
static volatile unsigned g_seam_calls;

arm_cmsis_nn_status __real_arm_fully_connected_s8(
    const cmsis_nn_context *ctx, const cmsis_nn_fc_params *fc_params,
    const cmsis_nn_per_tensor_quant_params *quant_params, const cmsis_nn_dims *input_dims,
    const int8_t *input_data, const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims, const int32_t *bias_data, const cmsis_nn_dims *output_dims,
    int8_t *output_data);

arm_cmsis_nn_status __wrap_arm_fully_connected_s8(
    const cmsis_nn_context *ctx, const cmsis_nn_fc_params *fc_params,
    const cmsis_nn_per_tensor_quant_params *quant_params, const cmsis_nn_dims *input_dims,
    const int8_t *input_data, const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims, const int32_t *bias_data, const cmsis_nn_dims *output_dims,
    int8_t *output_data) {
    /* The image never calls the vendor itself -- every call here is the graph's. Keeping the counter
     * unconditional is what makes that true without a flag threaded through the seam.
     *
     * 镜像自己从不调厂商——这里的每次调用都来自图层。计数器无条件递增，才能不必往接缝里穿一个标志
     * 就做到这一点。 */
    ++g_seam_calls;
    return __real_arm_fully_connected_s8(ctx, fc_params, quant_params, input_dims, input_data, filter_dims,
                                         filter_data, bias_dims, bias_data, output_dims, output_data);
}
#endif

static int8_t pattern(unsigned *state) {
    *state = (*state * 1103515245U) + 12345U;
    return (int8_t)(((*state >> 16) & 0xFFu) - 128);
}

static void semihost_exit(unsigned code) {
    unsigned block[2];
    block[0] = 0x20026u; /* ADP_Stopped_ApplicationExit */
    block[1] = code;
    {
        register unsigned r0 __asm__("r0") = 0x20u; /* SYS_EXIT_EXTENDED */
        register unsigned r1 __asm__("r1") = (unsigned)(uintptr_t)block;
        __asm__ volatile("bkpt 0xAB" : : "r"(r0), "r"(r1) : "memory");
    }
    for (;;) {
    }
}

static void fill_fixture(void) {
    unsigned state = 0x5EEDu;
    for (unsigned i = 0; i < IN_COUNT; ++i) {
        g_x[i] = pattern(&state);
    }
    for (unsigned i = 0; i < W_COUNT; ++i) {
        g_w[i] = (int8_t)(pattern(&state) / 2);
    }
}

static const float k_input_scale = 0.0078125F; /* 2^-7 */
static const float k_filter_scale = 0.00913F;
static const float k_output_scale = 0.0235F;
static const int32_t k_output_zero_point = 7;

static infr_status make_quant(infr_quant *quant) {
    memset(quant, 0, sizeof(*quant));
    quant->kind = INFR_QUANT_PER_TENSOR;
    quant->scale = k_output_scale;
    quant->zero_point = k_output_zero_point;
    infr_quant_set_requant(quant, ((double)k_input_scale * (double)k_filter_scale) / (double)k_output_scale);
    return quant->requant_multiplier_q31 == 0 ? INFR_ERR_INVALID_ARGUMENT : INFR_OK;
}

/* The loop `graph_exec.cpp` falls back to, spelled here so the comparison is against the definition
 * and not against the graph's own code path.
 *
 * `graph_exec.cpp` 回落时用的那个循环，在这里独立写一遍，于是比对是拿"定义"比，而不是拿图层自己的
 * 代码路径比它自己。 */
static infr_status run_reference(const infr_quant *quant) {
    for (unsigned r = 0; r < ROWS; ++r) {
        for (unsigned c = 0; c < OUT; ++c) {
            const void *inputs[2] = {g_x + (r * TERMS), g_w + (c * TERMS)};
            void *outputs[1] = {g_out_ref + (r * OUT) + c};
            const infr_status status = infr_scalar_fc_i8(inputs, outputs, TERMS, quant);
            if (status != INFR_OK) {
                return status;
            }
        }
    }
    return INFR_OK;
}

static infr_status run_graph(const infr_quant *quant, int8_t *out) {
    infr_graph_slot slots[3];
    memset(slots, 0, sizeof(slots));
    slots[0].elem_count = IN_COUNT;
    slots[0].rows = ROWS;
    slots[0].cols = TERMS;
    slots[0].dtype = INFR_DTYPE_I8;
    slots[0].quant.kind = INFR_QUANT_PER_TENSOR;
    slots[1].elem_count = W_COUNT;
    slots[1].rows = OUT;
    slots[1].cols = TERMS;
    slots[1].dtype = INFR_DTYPE_I8;
    slots[1].quant.kind = INFR_QUANT_PER_TENSOR;
    slots[2].elem_count = OUT_COUNT;
    slots[2].rows = ROWS;
    slots[2].cols = OUT;
    slots[2].dtype = INFR_DTYPE_I8;
    /* The quantisation record the `fc` dispatch reads lives on the **output** slot: `graph_exec`
     * takes `quant` from there, not from the input. Putting it anywhere else would leave the graph
     * calling the kernel with a null record.
     *
     * `fc` 派发读的量化记录在**输出**槽上：`graph_exec` 是从那里取 `quant` 的，不是从输入。放到别处
     * 会让图层拿空记录去调内核。 */
    slots[2].quant = *quant;
#ifdef MEASURE_WRONG_ZERO_POINT
    /* `--selftest` moves one constant on the **graph** side only. The reference loop keeps the honest
     * record, so a difference proves the comparison reads two buffers.
     *
     * `--selftest` 只在**图**那一侧改一个常量。参考循环保持原记录，于是出现差异就证明比对读的是
     * 两块缓冲。 */
    slots[2].quant.zero_point += (MEASURE_WRONG_ZERO_POINT);
#endif

    const uint32_t node_inputs[2] = {0U, 1U};
    const uint32_t node_outputs[1] = {2U};
    infr_graph_node nodes[1];
    memset(nodes, 0, sizeof(nodes));
    nodes[0].op = "fc";
    nodes[0].inputs = node_inputs;
    nodes[0].input_count = 2U;
    nodes[0].outputs = node_outputs;
    nodes[0].output_count = 1U;

    infr_workspace ws;
    infr_status status = infr_workspace_init(&ws, g_arena, sizeof(g_arena));
    if (status != INFR_OK) {
        return status;
    }
    infr_graph graph;
    status = infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, nodes, 1U, &ws, NULL, NULL);
    if (status != INFR_OK) {
        return status;
    }
    int8_t *x = (int8_t *)infr_graph_slot_data(&graph, 0U);
    int8_t *w = (int8_t *)infr_graph_slot_data(&graph, 1U);
    if (x == NULL || w == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    memcpy(x, g_x, IN_COUNT);
    memcpy(w, g_w, W_COUNT);

    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return status;
    }
    const int8_t *y = (const int8_t *)infr_graph_slot_data(&graph, 2U);
    if (y == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    memcpy(out, y, OUT_COUNT);
    return INFR_OK;
}

void kat_fault_handler(void) {
    semihost_exit(250u);
}

void reset_handler(void) __attribute__((section(".text.reset_handler")));

void reset_handler(void) {
    {
        volatile unsigned char *src = (volatile unsigned char *)&_sidata;
        volatile unsigned char *dst = (volatile unsigned char *)&_sdata;
        while (dst < (volatile unsigned char *)&_edata) {
            *dst++ = *src++;
        }
    }
    *(volatile unsigned *)0xE000ED08u = (unsigned)(uintptr_t)&_estack;

    fill_fixture();

    infr_quant quant;
    if (make_quant(&quant) != INFR_OK) {
        semihost_exit(200u);
    }
    const infr_status ref_status = run_reference(&quant);
    if (ref_status != INFR_OK) {
        semihost_exit(200u + (unsigned)ref_status);
    }
    /* `infr_graph_init` does not initialise the kernel registry, so a graph forward against an
     * un-initialised registry finds no body and reports UNSUPPORTED -- measured: the first build of
     * this harness exited 212 (210 + `INFR_ERR_UNSUPPORTED`) for exactly that reason.
     *
     * `infr_graph_init` 不会初始化内核注册表，所以对着未初始化的注册表前向会找不到体、报
     * UNSUPPORTED——实测：本量具第一次构建就因为这件事退出 212（210 + `INFR_ERR_UNSUPPORTED`）。 */
    const infr_status init_status = infr_kernel_init();
    if (init_status != INFR_OK) {
        semihost_exit(205u + (unsigned)init_status);
    }
    int8_t graph_out[OUT_COUNT];
    const infr_status graph_status = run_graph(&quant, graph_out);
    if (graph_status != INFR_OK) {
        semihost_exit(210u + (unsigned)graph_status);
    }

#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    if (g_seam_calls == 0U) {
        semihost_exit(240u);
    }
#endif

    unsigned mismatched = 0U;
    unsigned worst = 0U;
    for (unsigned i = 0; i < OUT_COUNT; ++i) {
        const int a = (int)g_out_ref[i];
        const int b = (int)graph_out[i];
        const unsigned diff = (unsigned)(a > b ? a - b : b - a);
        if (diff != 0U) {
            ++mismatched;
            if (diff > worst) {
                worst = diff;
            }
        }
    }
    semihost_exit(mismatched == 0U ? 0U : (worst > 127U ? 127U : worst));
}
