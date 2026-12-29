/* measure_cmsis_dwconv_i8.c -- does CMSIS-NN's depthwise convolution reproduce `infr_conv2d_i8`?
 *
 * S2.2's gate, and like S2.1 and S2.3 it is a measurement before it is a bridge. The matrix has a
 * `dwconv2d` entry but the runtime computes a depthwise convolution as `infr_conv2d_i8` with
 * `groups == in_c` (conv2d.cpp says so outright: "a dense convolution and a depthwise one differ only
 * in which input channel each output channel reads"), so the reference side here is that call, not a
 * separate body.
 *
 * **Two cases, because the wrapper picks between two implementations.** `arm_depthwise_conv_wrapper_s8`
 * dispatches on `ch_mult == 1 && n == 1 && dilation.w == 1 && filter 3x3 && padding <= 1` to
 * `arm_depthwise_conv_3x3_s8` and otherwise to `arm_depthwise_conv_s8`. A 3x3 depthwise layer -- the
 * shape a MobileNet actually contains -- therefore runs through code this probe would not touch if it
 * only measured the general path. So both are measured, and both have to agree. The wrapper itself is
 * **not** linked: it references `arm_depthwise_conv_s8_opt`, whose sizing TU in turn references an
 * MVE-only symbol that does not exist on a non-MVE build (measured: `nm -u` on
 * `arm_depthwise_conv_get_buffer_sizes_s8.c` names
 * `arm_convolve_wrapper_s8_get_buffer_size_mve`). The dispatch rule is the wrapper's; the claim is
 * about the two bodies it can reach.
 *
 * Neither body touches `ctx->buf` (both accumulate in local `out_buff` arrays, measured by reading
 * them), so the context is passed with a NULL buffer on purpose -- that is also the cheapest way to
 * have the image fail loudly if a future vendor version starts needing scratch.
 *
 * The verdict is the exit code:
 *
 *     0            identical on every output element of both cases
 *     1..127       differs; the code is the largest absolute difference, in int8 code points
 *     2xx          setup failure (the case that failed is named in the code)
 *     250          architectural fault
 *
 * Build and run: python3 .github/project/qa/prep/measure_cmsis_dwconv_i8.py
 */
#include <stdint.h>
#include <string.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/graph.h>

#include <arm_nnfunctions.h>

/* `--bridge` compiles the same image with the CMSIS-NN backend switched on, so the "reference" side
 * becomes "whatever `infr_conv2d_i8` decided to do". That weakens the comparison in one specific
 * way: if the backend refused and the scalar composition ran instead, the image would still print
 * "identical" and prove nothing about the bridge. So the link wraps both depthwise bodies and counts
 * who called them; in `--bridge` mode a zero bridge count is a hard failure (exit 240).
 *
 * `--bridge` 用同一张镜像但把 CMSIS-NN 后端打开，于是"参考"一侧变成"`infr_conv2d_i8` 自己决定
 * 做什么"。这会让比对在一个具体的地方变弱：如果后端拒绝了、跑的是标量组合，镜像仍会打印"相同"，
 * 而对桥本身什么也没证明。所以链接期把两个深卷积体都包一层并统计调用者；`--bridge` 下桥计数为 0
 * 是硬失败（退出码 240）。 */
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
static volatile int g_in_harness_call;
static volatile unsigned g_bridge_calls;

#define MEASURE_DW_SIG(name)                                                                                           \
    arm_cmsis_nn_status name(const cmsis_nn_context *ctx, const cmsis_nn_dw_conv_params *dw_conv_params,               \
                             const cmsis_nn_per_channel_quant_params *quant_params, const cmsis_nn_dims *input_dims,   \
                             const int8_t *input_data, const cmsis_nn_dims *filter_dims, const int8_t *filter_data,    \
                             const cmsis_nn_dims *bias_dims, const int32_t *bias_data, const cmsis_nn_dims *output_dims,\
                             int8_t *output_data)

MEASURE_DW_SIG(__real_arm_depthwise_conv_s8);
MEASURE_DW_SIG(__real_arm_depthwise_conv_3x3_s8);
MEASURE_DW_SIG(__wrap_arm_depthwise_conv_s8);
MEASURE_DW_SIG(__wrap_arm_depthwise_conv_3x3_s8);

MEASURE_DW_SIG(__wrap_arm_depthwise_conv_s8) {
    if (g_in_harness_call == 0) {
        ++g_bridge_calls;
    }
    return __real_arm_depthwise_conv_s8(ctx, dw_conv_params, quant_params, input_dims, input_data, filter_dims,
                                        filter_data, bias_dims, bias_data, output_dims, output_data);
}

MEASURE_DW_SIG(__wrap_arm_depthwise_conv_3x3_s8) {
    if (g_in_harness_call == 0) {
        ++g_bridge_calls;
    }
    return __real_arm_depthwise_conv_3x3_s8(ctx, dw_conv_params, quant_params, input_dims, input_data, filter_dims,
                                            filter_data, bias_dims, bias_data, output_dims, output_data);
}
#endif

/* 1x8x8x4 depthwise, stride 1, `ch_mult` 1: four channels, each convolved with its own filter. Small
 * enough that the QEMU window is a formality, large enough that every output pixel touches padding
 * on at least one side under both kernels.
 *
 * 1x8x8x4 深度卷积、步长 1、`ch_mult` 1：四个通道各用自己的滤波器。小到 QEMU 窗口只是形式，大到两种
 * 核下每个输出像素至少有一面碰到填充。 */
#define H 8U
#define W 8U
#define C 4U
#define OUT_H H
#define OUT_W W

#define IN_COUNT (H * W * C)
#define OUT_COUNT (OUT_H * OUT_W * C)

extern unsigned _estack;
extern unsigned _sidata, _sdata, _edata;

static int8_t g_input[IN_COUNT];
/* Two layouts of **one** logical filter. The reference reads `[out_c][kh][kw][1]` (channel-major
 * blocks, kernel.h's conv2d contract checks all four axes), CMSIS-NN reads `[1][kh][kw][C]`
 * (channel-last: for one channel the k*k taps are strided by C). Handing the same bytes to both
 * without restating them is a full-scale difference, which is what the second build of this probe
 * reported (exit 127) before the split.
 *
 * 同一个逻辑滤波的**两种布局**。参考读 `[out_c][kh][kw][1]`（通道在前的块），CMSIS-NN 读
 * `[1][kh][kw][C]`（通道在最后：同一通道的 k*k 个 tap 间隔为 C）。不重排就把同一段字节交给两边，
 * 结果是满量程差异——本量具第二次构建在拆分之前就是这么拿到退出码 127 的。 */
static int8_t g_filter_ref_a[9U * C];
static int8_t g_filter_vendor_a[9U * C];
static int8_t g_filter_ref_b[25U * C];
static int8_t g_filter_vendor_b[25U * C];
static int32_t g_bias[C];
static int8_t g_out_ref_a[OUT_COUNT];
static int8_t g_out_cmsis_a[OUT_COUNT];
static int8_t g_out_ref_b[OUT_COUNT];
static int8_t g_out_cmsis_b[OUT_COUNT];
static unsigned char g_arena[16384];

/* Deterministic and not flat: a constant input would hide an indexing mistake behind symmetry.
 *
 * 确定且不平坦：常数输入会让索引错误藏在对称性后面。 */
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
        g_input[i] = pattern(&state);
    }
    /* One draw per logical tap, written into both layouts. Half the range: a full-range filter
     * pushes the accumulator into saturation on every pixel, which would test the clamp and nothing
     * else.
     *
     * 每个逻辑 tap 抽一次，写进两种布局。半量程：满量程滤波会把累加器在每个像素上都推到饱和，
     * 那样只测到钳位。 */
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned p = 0; p < 9U; ++p) {
            const int8_t tap = (int8_t)(pattern(&state) / 2);
            g_filter_ref_a[(c * 9U) + p] = tap;
            g_filter_vendor_a[(p * C) + c] = tap;
        }
    }
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned p = 0; p < 25U; ++p) {
            const int8_t tap = (int8_t)(pattern(&state) / 2);
            g_filter_ref_b[(c * 25U) + p] = tap;
            g_filter_vendor_b[(p * C) + c] = tap;
        }
    }
    for (unsigned i = 0; i < C; ++i) {
        g_bias[i] = (int32_t)pattern(&state) * 8;
    }
}

/* The scales are deliberately not powers of two: a power-of-two ratio makes the q31 multiplier exact
 * and would let a wrong derivation still agree.
 *
 * 尺度刻意不是 2 的幂：2 的幂使 q31 乘子精确，错误的推导也会一致。 */
static const float k_input_scale = 0.0078125F; /* 2^-7 */
static const float k_filter_scales[C] = {0.0121F, 0.00913F, 0.0177F, 0.00607F};
static const float k_output_scale = 0.0235F;
static const int32_t k_input_zero_point = -3;
static const int32_t k_output_zero_point = 7;

/* One forward call of the reference for one kernel size. The fixture is rebuilt per case because the
 * filter shape is part of the tensor. `groups == C` is what makes this a depthwise convolution.
 *
 * 每个核尺寸一次参考前向。夹具按 case 重建，因为滤波形状是张量的一部分。`groups == C` 正是让它成为
 * 深度卷积的那个参数。 */
static infr_status run_reference(uint32_t k, const int8_t *filter, int8_t *out) {
    const uint32_t filter_count = k * k * C;
    infr_shape in_shape = {{1U, H, W, C}, 4U, IN_COUNT};
    /* `{out_c, kh, kw, in_c / groups}` -- for a depthwise convolution that last axis is **1**, not
     * `in_c`. Getting this wrong is not a warning: `build_plan` checks all four axes and returns
     * `INFR_ERR_INVALID_ARGUMENT`, which is how the first build of this probe reported exit 201.
     *
     * `{out_c, kh, kw, in_c / groups}`——深卷积时最后一个轴是 **1** 而不是 `in_c`。写错不是一个
     * 警告：`build_plan` 逐轴核对后返回 `INFR_ERR_INVALID_ARGUMENT`，本量具第一次构建就是这么
     * 拿到退出码 201 的。 */
    infr_shape flt_shape = {{C, k, k, 1U}, 4U, filter_count};
    infr_shape out_shape = {{1U, OUT_H, OUT_W, C}, 4U, OUT_COUNT};

    infr_tensor input;
    infr_tensor flt;
    infr_tensor output;
    if (infr_tensor_init(&input, g_input, INFR_DTYPE_I8, &in_shape) != INFR_OK ||
        infr_tensor_init(&flt, filter, INFR_DTYPE_I8, &flt_shape) != INFR_OK ||
        infr_tensor_init(&output, out, INFR_DTYPE_I8, &out_shape) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    input.quant.kind = INFR_QUANT_PER_TENSOR;
    input.quant.scale = k_input_scale;
    input.quant.zero_point = k_input_zero_point;
    flt.quant.kind = INFR_QUANT_PER_CHANNEL;
    flt.quant.channel_scales = k_filter_scales;
    flt.quant.channel_count = C;
    output.quant.kind = INFR_QUANT_PER_TENSOR;
    output.quant.scale = k_output_scale;
    output.quant.zero_point = k_output_zero_point;

    infr_conv2d_params params;
    memset(&params, 0, sizeof(params));
    params.kernel_h = k;
    params.kernel_w = k;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = k / 2U;
    params.pad_w = k / 2U;
    params.in_channels = C;
    params.out_channels = C;
    params.groups = C;

    infr_workspace ws;
    if (infr_workspace_init(&ws, g_arena, sizeof(g_arena)) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_conv2d_i8(&input, &flt, g_bias, &params, &output, &ws);
}

/* The vendor side. The requantisation pairs come out of the library's own `infr_quant_set_requant`
 * against the **same** scales the reference was given, so a difference here is a difference in the
 * convolution, never in the arithmetic underneath it.
 *
 * 厂商一侧。定点对由库自己的 `infr_quant_set_requant` 用**同一组**尺度算出，所以这里若出现差异，那是
 * 卷积的差异，不是底下算术的差异。 */
static int32_t run_cmsis(uint32_t k, const int8_t *filter, int8_t *out) {
    int32_t multipliers[C];
    int32_t shifts[C];
    for (unsigned c = 0; c < C; ++c) {
        infr_quant q;
        memset(&q, 0, sizeof(q));
        infr_quant_set_requant(&q, ((double)k_input_scale * (double)k_filter_scales[c]) / (double)k_output_scale);
        if (q.requant_multiplier_q31 == 0) {
            return -1;
        }
        multipliers[c] = q.requant_multiplier_q31;
        shifts[c] = q.requant_shift;
    }
    cmsis_nn_per_channel_quant_params quant;
    quant.multiplier = multipliers;
    quant.shift = shifts;

    cmsis_nn_dw_conv_params dw;
    memset(&dw, 0, sizeof(dw));
    dw.input_offset = -k_input_zero_point;
#ifdef MEASURE_WRONG_ZERO_POINT
    /* `--selftest` moves one constant on **one** side, so "identical" cannot come from reading the
     * same buffer twice.
     *
     * `--selftest` 只在**一侧**改一个常量，于是"相同"不可能来自读了同一块缓冲。 */
    dw.output_offset = k_output_zero_point + (MEASURE_WRONG_ZERO_POINT);
#else
    dw.output_offset = k_output_zero_point;
#endif
    dw.ch_mult = 1;
    dw.stride.h = 1;
    dw.stride.w = 1;
    dw.padding.h = (int32_t)(k / 2U);
    dw.padding.w = (int32_t)(k / 2U);
    dw.dilation.h = 1;
    dw.dilation.w = 1;
    dw.activation.min = -128;
    dw.activation.max = 127;

    const cmsis_nn_dims input_dims = {1, (int32_t)H, (int32_t)W, (int32_t)C};
    const cmsis_nn_dims filter_dims = {1, (int32_t)k, (int32_t)k, (int32_t)C};
    const cmsis_nn_dims bias_dims = {1, 1, 1, (int32_t)C};
    const cmsis_nn_dims output_dims = {1, (int32_t)OUT_H, (int32_t)OUT_W, (int32_t)C};

    cmsis_nn_context ctx;
    ctx.buf = NULL; /* neither body reads it; see the header comment */
    ctx.size = 0;

#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    g_in_harness_call = 1;
#endif
    const arm_cmsis_nn_status status =
        k == 3U ? arm_depthwise_conv_3x3_s8(&ctx, &dw, &quant, &input_dims, g_input, &filter_dims, filter, &bias_dims,
                                            g_bias, &output_dims, out)
                : arm_depthwise_conv_s8(&ctx, &dw, &quant, &input_dims, g_input, &filter_dims, filter, &bias_dims,
                                        g_bias, &output_dims, out);
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    g_in_harness_call = 0;
#endif
    return status == ARM_CMSIS_NN_SUCCESS ? 0 : -2;
}

/* The vector table the repository's linker script emits names this handler for every architectural
 * fault, so the image has to define it. A fault is not a verdict about the convolution.
 *
 * 仓库的链接脚本给出的向量表把每个架构异常都指到这个处理函数，所以镜像必须定义它。异常不是关于卷积
 * 的判定。 */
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

    /* The status is a positive enum value, so it is added directly rather than negated into the low
     * byte (a negated enum packed a wrap-around value into the exit code once already).
     *
     * 状态码是正的枚举值，直接相加，而不是取负塞进低字节（已经因为取负撞过一次回绕值）。 */
    const infr_status ref_a = run_reference(3U, g_filter_ref_a, g_out_ref_a);
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    /* The backend is the only thing that must have called the vendor here; if it did not, "the two
     * buffers agree" is a statement about the scalar path and says nothing about the bridge.
     *
     * 这里必须只有后端去调厂商函数；它没调的话，"两块缓冲一致"讲的只是标量路径，与桥无关。 */
    if (g_bridge_calls == 0U) {
        semihost_exit(240u);
    }
#endif
    if (ref_a != INFR_OK) {
        semihost_exit(200u + (unsigned)ref_a);
    }
    const int32_t cmsis_a = run_cmsis(3U, g_filter_vendor_a, g_out_cmsis_a);
    if (cmsis_a != 0) {
        semihost_exit(210u + (unsigned)(-cmsis_a));
    }
    const infr_status ref_b = run_reference(5U, g_filter_ref_b, g_out_ref_b);
    if (ref_b != INFR_OK) {
        semihost_exit(220u + (unsigned)ref_b);
    }
    const int32_t cmsis_b = run_cmsis(5U, g_filter_vendor_b, g_out_cmsis_b);
    if (cmsis_b != 0) {
        semihost_exit(230u + (unsigned)(-cmsis_b));
    }

    unsigned mismatched = 0U;
    unsigned worst = 0U;
    for (unsigned i = 0; i < OUT_COUNT; ++i) {
        const int r = (int)g_out_ref_a[i];
        const int v = (int)g_out_cmsis_a[i];
        const unsigned diff = (unsigned)(r > v ? r - v : v - r);
        if (diff != 0U) {
            ++mismatched;
            if (diff > worst) {
                worst = diff;
            }
        }
    }
    for (unsigned i = 0; i < OUT_COUNT; ++i) {
        const int r = (int)g_out_ref_b[i];
        const int v = (int)g_out_cmsis_b[i];
        const unsigned diff = (unsigned)(r > v ? r - v : v - r);
        if (diff != 0U) {
            ++mismatched;
            if (diff > worst) {
                worst = diff;
            }
        }
    }
    semihost_exit(mismatched == 0U ? 0U : (worst > 127U ? 127U : worst));
}
