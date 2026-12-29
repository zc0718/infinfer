/* measure_cmsis_conv_i8.c -- does `arm_convolve_s8` reproduce `infr_conv2d_i8` bit for bit?
 *
 * S2.1's remaining half. The two suspects were measured separately first: integer accumulation
 * cannot differ (exact and associative), and the requantisation is the same function on both
 * sides when handed the same q31 pair (G-384). What is left is the plumbing -- window order,
 * padding, bias and the per-channel scale the reference derives -- and only a real image can
 * answer it.
 *
 * Both sides are fed from **one** description of the same tensor: the fixture declares the
 * scales, and every requantisation pair comes out of the library's own `infr_quant_set_requant`,
 * so the CMSIS-NN call is not given a second, independently derived multiplier. If this image
 * reports a difference, the difference is in the convolution, not in the arithmetic underneath it.
 *
 * The verdict is the exit code, because a bare-metal Cortex-M image here has no console (the KAT
 * driver's `SYS_WRITE0` path is discarded by QEMU without a chardev, measured):
 *
 *     0            identical on every output element
 *     1..127       differs; the code is the largest absolute difference, in int8 code points
 *
 * Build and run: python3 .github/project/qa/prep/measure_cmsis_conv_i8.py
 */
#include <stdint.h>
#include <string.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/graph.h>

#include <arm_nnfunctions.h>

/* `--bridge` compiles the same image with the CMSIS-NN backend switched on, so the reference side
 * becomes "whatever `infr_conv2d_i8` decided to do". That would make the comparison weaker in one
 * specific way: if the backend refused and the scalar composition ran instead, the image would
 * still print "identical" and prove nothing about the bridge -- the declared-versus-measured trap
 * this repository keeps falling into.
 *
 * So the link wraps `arm_convolve_s8` and counts who called it. A call made while the harness's own
 * direct invocation is in flight is the harness; anything else came from the backend. In `--bridge`
 * mode a zero bridge count is a hard failure (exit 240), not a pass.
 *
 * `--bridge` 用同一张镜像但把 CMSIS-NN 后端打开，于是参考一侧变成"`infr_conv2d_i8` 自己决定做什么"。
 * 这会让比对在一个具体的地方变弱：如果后端拒绝了、跑的是标量组合，镜像仍会打印"相同"，而对桥
 * 本身什么也没证明——本仓库反复踩的"声明 ≠ 实测"。
 *
 * 所以链接期把 `arm_convolve_s8` 包一层并统计调用者。量具自己直调期间收到的调用记在量具名下，其余
 * 都来自后端。`--bridge` 下桥计数为 0 是硬失败（退出码 240），不是通过。 */
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
static volatile int g_in_harness_call;
static volatile unsigned g_bridge_calls;
static volatile unsigned g_harness_calls;

arm_cmsis_nn_status __wrap_arm_convolve_s8(const cmsis_nn_context *ctx, const cmsis_nn_conv_params *conv_params,
                                           const cmsis_nn_per_channel_quant_params *quant_params,
                                           const cmsis_nn_dims *input_dims, const int8_t *input_data,
                                           const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
                                           const cmsis_nn_dims *bias_dims, const int32_t *bias_data,
                                           const cmsis_nn_dims *upscale_dims, const cmsis_nn_dims *output_dims,
                                           int8_t *output_data);

arm_cmsis_nn_status __real_arm_convolve_s8(const cmsis_nn_context *ctx, const cmsis_nn_conv_params *conv_params,
                                           const cmsis_nn_per_channel_quant_params *quant_params,
                                           const cmsis_nn_dims *input_dims, const int8_t *input_data,
                                           const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
                                           const cmsis_nn_dims *bias_dims, const int32_t *bias_data,
                                           const cmsis_nn_dims *upscale_dims, const cmsis_nn_dims *output_dims,
                                           int8_t *output_data);

arm_cmsis_nn_status __wrap_arm_convolve_s8(const cmsis_nn_context *ctx, const cmsis_nn_conv_params *conv_params,
                                           const cmsis_nn_per_channel_quant_params *quant_params,
                                           const cmsis_nn_dims *input_dims, const int8_t *input_data,
                                           const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
                                           const cmsis_nn_dims *bias_dims, const int32_t *bias_data,
                                           const cmsis_nn_dims *upscale_dims, const cmsis_nn_dims *output_dims,
                                           int8_t *output_data) {
    if (g_in_harness_call != 0) {
        ++g_harness_calls;
    } else {
        ++g_bridge_calls;
    }
    return __real_arm_convolve_s8(ctx, conv_params, quant_params, input_dims, input_data, filter_dims, filter_data,
                                  bias_dims, bias_data, upscale_dims, output_dims, output_data);
}
#endif

/* 1x8x8x4 -> 1x8x8x4, 3x3, stride 1, pad 1, one group. Small enough that the QEMU window is a
 * formality, large enough that every output pixel touches padding on at least one side.
 *
 * 1x8x8x4 -> 1x8x8x4，3x3、步长 1、填充 1、单组。小到 QEMU 窗口只是形式，大到每个输出像素
 * 至少有一面碰到填充。 */
#define H 8U
#define W 8U
#define CIN 4U
#define COUT 4U
#define KH 3U
#define KW 3U
#define OUT_H H
#define OUT_W W

#define IN_COUNT (H * W * CIN)
#define FILTER_COUNT (COUT * KH * KW * CIN)
#define OUT_COUNT (OUT_H * OUT_W * COUT)

extern unsigned _estack;
extern unsigned _sidata, _sdata, _edata;

static int8_t g_input[IN_COUNT];
static int8_t g_filter[FILTER_COUNT];
static int32_t g_bias[COUT];
static int8_t g_out_ref[OUT_COUNT];
static int8_t g_out_cmsis[OUT_COUNT];
static int8_t g_scratch[4096];
static unsigned char g_arena[16384];

/* Deterministic and not flat: a constant input would hide an indexing mistake behind symmetry.
 * The generator is a plain LCG so the same bytes appear on every board and every rerun.
 *
 * 确定且不平坦：常数输入会让索引错误藏在对称性后面。生成器是普通 LCG，于是每次、每块板上的
 * 字节都一样。 */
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

#if defined(MEASURE_TIME) && MEASURE_TIME
/* R4 needs `B = T(F1 through the bridge) / T(R direct)`, and both paths are already in this
 * image -- so the missing piece was never the harness, it was a clock. This is the same
 * SysTick bracket the face-level A/B uses (`kat_driver.c`, `-DKAT_TIME`): DWT is not modelled
 * on the Renode M4 (measured 2026-12-04), SysTick is, and it moves with the work.
 *
 * Two words per path, plus a wrap count, because a run of `MEASURE_REPS` convolutions is
 * longer than the 24-bit period. The whole array is `volatile` and externally linked so the
 * driver can read it out of RAM by address.
 *
 * R4 要的 `B = T(经桥的 F1) / T(直调的 R)`，而两条路径本来就在这张镜像里——缺的从来不是
 * 量具，而是**一只钟**。这里用的是 face-level A/B 同一只 SysTick 表（`kat_driver.c` 的
 * `-DKAT_TIME`）：DWT 在本仓的 Renode M4 上没实现（2026-12-04 实测），SysTick 会动，
 * 而且随工作量动。
 *
 * 每条路径两个词加一个圈数，因为 `MEASURE_REPS` 次卷积比 24 位周期长。整个数组
 * `volatile` 且外部链接，好让驱动按地址从 RAM 里读出来。 */
volatile unsigned kat_time_words[8]; /* [0..2] bridge, [3..5] direct, [6] reps, [7] marker */

#define KAT_SYST_CSR (*(volatile unsigned *)0xE000E010u)
#define KAT_SYST_RVR (*(volatile unsigned *)0xE000E014u)
#define KAT_SYST_CVR (*(volatile unsigned *)0xE000E018u)
#define KAT_ICSR (*(volatile unsigned *)0xE000ED04u)

static void time_open(unsigned slot) {
    kat_time_words[slot + 2] = 0u;
    KAT_SYST_RVR = 0x00FFFFFFu;
    KAT_SYST_CVR = 0u;
    KAT_SYST_CSR = 7u; /* ENABLE | TICKINT | CLKSOURCE = cpu */
    kat_time_words[slot] = KAT_SYST_CVR & 0x00FFFFFFu;
}

static void time_close(unsigned slot) {
    kat_time_words[slot + 1] = KAT_SYST_CVR & 0x00FFFFFFu;
    KAT_SYST_CSR = 0u;
}
#endif

static void fill_fixture(void) {
    unsigned state = 0x5EEDu;
    for (unsigned i = 0; i < IN_COUNT; ++i) {
        g_input[i] = pattern(&state);
    }
    for (unsigned i = 0; i < FILTER_COUNT; ++i) {
        /* Half the range: a full-range filter pushes the accumulator into saturation on every
         * pixel, which would test the clamp and nothing else.
         *
         * 半量程：满量程的滤波会把累加器在每个像素上都推到饱和，那样只测到钳位。 */
        g_filter[i] = (int8_t)(pattern(&state) / 2);
    }
    for (unsigned i = 0; i < COUT; ++i) {
        g_bias[i] = (int32_t)pattern(&state) * 16;
    }
}

/* The scales are deliberately not powers of two: a power-of-two ratio makes the q31 multiplier
 * exact and would let a wrong derivation still agree.
 *
 * 尺度刻意不是 2 的幂：2 的幂使 q31 乘子精确，错误的推导也会一致。 */
static const float k_input_scale = 0.0078125F; /* 2^-7, the input quantisation */
static const float k_filter_scales[COUT] = {0.0121F, 0.00913F, 0.0177F, 0.00607F};
static const float k_output_scale = 0.0235F;
static const int32_t k_input_zero_point = -3;
static const int32_t k_output_zero_point = 7;

static int32_t run_reference(void) {
    /* Rank 4, not 3: `infr_conv2d_i8` refuses anything else, and a rank-3 NHWC view is the
     * obvious wrong guess -- it is what the first build of this harness did, and the image came
     * back with the reference's INFR_ERR_UNSUPPORTED.
     *
     * 是 4 阶而不是 3 阶：`infr_conv2d_i8` 只收 4 阶，而 rank-3 的 NHWC 视图正是最容易猜错的那个
     * —— 本量具第一次构建就是这么写的，镜像带着参考的 INFR_ERR_UNSUPPORTED 回来了。 */
    infr_shape in_shape = {{1U, H, W, CIN}, 4U, IN_COUNT};
    infr_shape flt_shape = {{COUT, KH, KW, CIN}, 4U, FILTER_COUNT};
    infr_shape out_shape = {{1U, OUT_H, OUT_W, COUT}, 4U, OUT_COUNT};

    infr_tensor input;
    infr_tensor filter;
    infr_tensor output;
    if (infr_tensor_init(&input, g_input, INFR_DTYPE_I8, &in_shape) != INFR_OK ||
        infr_tensor_init(&filter, g_filter, INFR_DTYPE_I8, &flt_shape) != INFR_OK ||
        infr_tensor_init(&output, g_out_ref, INFR_DTYPE_I8, &out_shape) != INFR_OK) {
        return -1;
    }
    input.quant.kind = INFR_QUANT_PER_TENSOR;
    input.quant.scale = k_input_scale;
    input.quant.zero_point = k_input_zero_point;
    filter.quant.kind = INFR_QUANT_PER_CHANNEL;
    filter.quant.channel_scales = k_filter_scales;
    filter.quant.channel_count = COUT;
    output.quant.kind = INFR_QUANT_PER_TENSOR;
    output.quant.scale = k_output_scale;
    output.quant.zero_point = k_output_zero_point;

    infr_conv2d_params params;
    memset(&params, 0, sizeof(params));
    params.kernel_h = KH;
    params.kernel_w = KW;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = 1U;
    params.pad_w = 1U;
    params.in_channels = CIN;
    params.out_channels = COUT;
    params.groups = 1U;

    infr_workspace ws;
    if (infr_workspace_init(&ws, g_arena, sizeof(g_arena)) != INFR_OK) {
        return -2;
    }
    return (int32_t)infr_conv2d_i8(&input, &filter, g_bias, &params, &output, &ws);
}

static int32_t run_cmsis(void) {
    cmsis_nn_conv_params conv;
    memset(&conv, 0, sizeof(conv));
    conv.padding.h = 1;
    conv.padding.w = 1;
    conv.stride.h = 1;
    conv.stride.w = 1;
    conv.dilation.h = 1;
    conv.dilation.w = 1;
    conv.input_offset = -k_input_zero_point;
#ifdef MEASURE_WRONG_ZERO_POINT
    /* `--selftest` moves one constant on **one** side. If the image still reported "identical",
     * the comparison would be reading the same buffer twice and the clean result would mean
     * nothing.
     *
     * `--selftest` 只在**一侧**改一个常量。如果镜像仍报"相同"，那就说明比对读的是同一块缓冲，
     * 干净的结论什么也不证明。 */
    conv.output_offset = k_output_zero_point + (MEASURE_WRONG_ZERO_POINT);
#else
    conv.output_offset = k_output_zero_point;
#endif
    conv.activation.min = -128;
    conv.activation.max = 127;

    int32_t multipliers[COUT];
    int32_t shifts[COUT];
    for (unsigned c = 0; c < COUT; ++c) {
        /* One derivation for both sides: the library turns the double ratio into the fixed-point
         * pair, and CMSIS-NN is handed that pair rather than a second opinion about it.
         *
         * 两边共用一次推导：库把 double 比值变成定点对，CMSIS-NN 收到的就是那一对，而不是
         * 关于它的第二个意见。 */
        infr_quant q;
        memset(&q, 0, sizeof(q));
        infr_quant_set_requant(&q, ((double)k_input_scale * (double)k_filter_scales[c]) / (double)k_output_scale);
        if (q.requant_multiplier_q31 == 0) {
            return -3;
        }
        multipliers[c] = q.requant_multiplier_q31;
        shifts[c] = q.requant_shift;
    }
    cmsis_nn_per_channel_quant_params quant;
    quant.multiplier = multipliers;
    quant.shift = shifts;

    cmsis_nn_dims input_dims = {1, (int32_t)H, (int32_t)W, (int32_t)CIN};
    cmsis_nn_dims filter_dims = {(int32_t)COUT, (int32_t)KH, (int32_t)KW, (int32_t)CIN};
    cmsis_nn_dims bias_dims = {1, 1, 1, (int32_t)COUT};
    cmsis_nn_dims output_dims = {1, (int32_t)OUT_H, (int32_t)OUT_W, (int32_t)COUT};

    const int32_t need = arm_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    if (need < 0 || (size_t)need > sizeof(g_scratch)) {
        return -4;
    }
    cmsis_nn_context ctx;
    ctx.buf = g_scratch;
    ctx.size = (int32_t)sizeof(g_scratch);

#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    g_in_harness_call = 1;
#endif
    /* `upscale_dims` is the 8.0 addition: NULL means "do not upscale", which is what a plain
     * convolution wants (`arm_convolve_s8.c` only reads it when the pointer is non-null).
     *
     * `upscale_dims` 是 8.0 新增的：NULL 表示"不放大"，普通卷积正是如此（实现只在指针非空时读它）。 */
    const arm_cmsis_nn_status status = arm_convolve_s8(&ctx, &conv, &quant, &input_dims, g_input, &filter_dims,
                                                       g_filter, &bias_dims, g_bias, NULL, &output_dims, g_out_cmsis);
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    g_in_harness_call = 0;
#endif
    return status == ARM_CMSIS_NN_SUCCESS ? 0 : -5;
}

/* The vector table the repository's linker script emits names this handler for every architectural
 * fault, so the image has to define it. A fault is not a verdict about the convolution, so it gets
 * a code of its own instead of being folded into the 1..127 range.
 *
 * 仓库的链接脚本给出的向量表把每个架构异常都指到这个处理函数，所以镜像必须定义它。异常不是关于
 * 卷积的判定，所以给它一个自己的码，而不是折进 1..127 的区间。 */
void kat_fault_handler(void) {
    /* Under MEASURE_TIME a SysTick reload arrives here, exactly as it does in the KAT driver:
     * count it and return before anything treats the interrupt frame as a fault.
     *
     * MEASURE_TIME 下 SysTick 重装会到达这里，与 KAT 驱动里一模一样：记一笔，并在有人把
     * 中断帧当成故障之前返回。 */
#if defined(MEASURE_TIME) && MEASURE_TIME
    if ((KAT_ICSR & 0x1FFu) == 15u) {
        ++kat_time_words[2];
        return;
    }
#endif
    semihost_exit(250u);
}

void reset_handler(void) __attribute__((section(".text.reset_handler")));

void reset_handler(void) {
    /* Point VTOR at this image's own table before anything can fault, then copy `.data` the way
     * the KAT driver does -- the linker script decides where the initialisers live.
     *
     * 在可能出异常之前把 VTOR 指到本镜像自己的表，然后按 KAT 驱动的做法搬 `.data`——初始化器
     * 放在哪里由链接脚本决定。 */
    {
        volatile unsigned char *src = (volatile unsigned char *)&_sidata;
        volatile unsigned char *dst = (volatile unsigned char *)&_sdata;
        while (dst < (volatile unsigned char *)&_edata) {
            *dst++ = *src++;
        }
    }
    *(volatile unsigned *)0xE000ED08u = (unsigned)(uintptr_t)&_estack;

    fill_fixture();

#if defined(MEASURE_TIME) && MEASURE_TIME
    /* Both paths, the same number of times, each bracketed on its own. `run_reference` goes
     * through `infr_conv2d_i8` (the bridge: workspace mark, scratch alloc, layout) and
     * `run_cmsis` calls `arm_convolve_s8` directly -- which is exactly the pair R4 asks about.
     *
     * 两条路径、同样次数、各自计时。`run_reference` 经 `infr_conv2d_i8`（桥：工作区标记、
     * scratch 分配、布局），`run_cmsis` 直调 `arm_convolve_s8`——正是 R4 关心的那一对。 */
    for (unsigned i = 0; i < MEASURE_REPS; ++i) {
        run_reference();
    }
    time_open(0);
    for (unsigned i = 0; i < MEASURE_REPS; ++i) {
        run_reference();
    }
    time_close(0);
    for (unsigned i = 0; i < MEASURE_REPS; ++i) {
        run_cmsis();
    }
    time_open(3);
    for (unsigned i = 0; i < MEASURE_REPS; ++i) {
        run_cmsis();
    }
    time_close(3);
    kat_time_words[6] = MEASURE_REPS;
    kat_time_words[7] = 0x5A5A5A5Au;
#endif

    const int32_t ref_status = run_reference();
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    /* The backend is the only thing that must have called the vendor here; if it did not, "the two
     * buffers agree" is a statement about the scalar path and says nothing about the bridge.
     *
     * 这里必须只有后端去调厂商函数；它没调的话，"两块缓冲一致"讲的只是标量路径，与桥无关。 */
    if (g_bridge_calls == 0U) {
        semihost_exit(240u);
    }
#endif
    if (ref_status != 0) {
        /* The status is a positive enum value, so it is added directly -- negating it packed a
         * wrap-around value into the low byte and the runner read 198 instead of "reference
         * refused the fixture".
         *
         * 状态码是正的枚举值，直接相加——对它取负会把回绕值塞进低字节，运行器读到的就是 198 而
         * 不是"参考拒绝了夹具"。 */
        semihost_exit(200u + (unsigned)ref_status);
    }
    const int32_t cmsis_status = run_cmsis();
    if (cmsis_status != 0) {
        semihost_exit(220u + (unsigned)(-cmsis_status));
    }

    unsigned mismatched = 0U;
    unsigned worst = 0U;
    for (unsigned i = 0; i < OUT_COUNT; ++i) {
        const int a = (int)g_out_ref[i];
        const int b = (int)g_out_cmsis[i];
        const unsigned diff = (unsigned)(a > b ? a - b : b - a);
        if (diff != 0U) {
            ++mismatched;
            if (diff > worst) {
                worst = diff;
            }
        }
    }
    /* 0 = identical, 1..127 = the worst difference in code points. Mismatch counts beyond "there
     * were some" cannot be packed into one exit code; the runner prints the verdict this encodes.
     *
     * 0 = 逐位相同，1..127 = 最大码点差。超出"有差异"之外的失配数量塞不进一个退出码；运行器
     * 打印的就是这里编码的判定。 */
    semihost_exit(mismatched == 0U ? 0U : (worst > 127U ? 127U : worst));
}
