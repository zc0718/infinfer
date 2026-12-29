/* measure_cmsis_fc_i8.c -- does `arm_fully_connected_s8` reproduce `infr_scalar_fc_i8` bit for bit?
 *
 * S2.3's gate, and it is a measurement before it is a bridge. The `fc` kernel contract is one dot
 * product with no shape ("a kernel that needs a channel index gets it by being called once per
 * channel slice", kernel.h), so a vendor `fc` *row* cannot express `arm_fully_connected_s8` -- that
 * call computes every output channel at once and therefore has to be told `out_c`. The only shape a
 * vendor fully-connected can take is a capability the graph layer calls, exactly like `conv2d`
 * (G-387). This file answers the question that comes before writing one: do the two agree, and if
 * not, by how much.
 *
 * The reference side is called the way the runtime calls it -- once per output channel, with the
 * per-tensor quantisation the matrix declares for this pair (`fc/int8/tensor`), and with the q31
 * requantisation pair produced by the library's own `infr_quant_set_requant`. The vendor side gets
 * the same pair, so a difference here is a difference in the reduction, never in the arithmetic
 * underneath it (G-384 already settled the requantiser).
 *
 * Both sides run with **no bias**: `fc` stops at "dot then requantise", and the bias of a composed
 * fully-connected comes from the graph layer's separate `add`.
 *
 * The verdict is the exit code, because a bare-metal Cortex-M image here has no console:
 *
 *     0            identical on every output element
 *     1..127       differs; the code is the largest absolute difference, in int8 code points
 *     200..        setup failure (200 + status, or 21x for the vendor call)
 *     250          architectural fault
 *
 * Build and run: python3 .github/project/qa/prep/measure_cmsis_fc_i8.py
 */
#include <stdint.h>
#include <string.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/backend.h>

#include <arm_nnfunctions.h>

#include "scalar_internal.h"

/* `--bridge` adds a third buffer: the graph layer's capability (`infr_backend_fc_i8`) computes the
 * whole row in one call, so this compares its argument mapping against the reference. The link wraps
 * `arm_fully_connected_s8` and counts who called it; a call made while the harness's own direct
 * invocation is in flight is the harness, anything else came from the capability. In `--bridge` mode
 * a zero count is a hard failure (exit 240), because "the two buffers agree" would otherwise be a
 * statement about a capability that was never reached.
 *
 * `--bridge` 加第三块缓冲：图层的**能力**（`infr_backend_fc_i8`）一次算完整行，所以这块比对的
 * 是它的实参映射是否等同于参考。链接期把 `arm_fully_connected_s8` 包一层并统计调用者；量具自己
 * 直调期间的调用记在量具名下，其余都来自能力。`--bridge` 下计数为 0 是硬失败（退出 240），否则
 * "两块缓冲一致"讲的是一个根本没被碰到的能力。 */
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
static volatile int g_in_harness_call;
static volatile unsigned g_bridge_calls;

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
    if (g_in_harness_call == 0) {
        ++g_bridge_calls;
    }
    return __real_arm_fully_connected_s8(ctx, fc_params, quant_params, input_dims, input_data, filter_dims,
                                         filter_data, bias_dims, bias_data, output_dims, output_data);
}
#endif

/* 64 inputs, 8 output channels. The reduction is long enough that an ordering difference in the
 * accumulator would show, and the channel count is above one so "wrote every channel" is a claim
 * the image can check.
 *
 * 64 个输入、8 个输出通道。归约足够长，累加顺序的差异会露出来；通道数大于 1，于是"每个通道都写了"
 * 是镜像能检查的主张。 */
#define K 64U
#define OUT 8U

extern unsigned _estack;
extern unsigned _sidata, _sdata, _edata;

static int8_t g_x[K];
static int8_t g_w[OUT * K];
static int8_t g_out_ref[OUT];
static int8_t g_out_cmsis[OUT];
static int8_t g_out_bridge[OUT];
static int8_t g_scratch[2048];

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
    for (unsigned i = 0; i < K; ++i) {
        g_x[i] = pattern(&state);
    }
    for (unsigned i = 0; i < (OUT * K); ++i) {
        /* Half the range: a full-range filter pushes the accumulator toward the clamp on every
         * channel, which would test saturation and nothing else. K is 64, so the worst accumulator
         * here is 64 x 128 x 64 = 524,288 -- far inside int32, which is the point: this comparison
         * must not be able to differ because of overflow.
         *
         * 半量程：满量程滤波会把累加器在每个通道上都推向钳位，那样只测到饱和。K 是 64，此处最坏
         * 累加是 64 × 128 × 64 = 524,288——远在 int32 之内，这正是要点：这次比对不该因为溢出而
         * 出现差异。 */
        g_w[i] = (int8_t)(pattern(&state) / 2);
    }
}

/* The scales are deliberately not powers of two: a power-of-two ratio makes the q31 multiplier
 * exact and would let a wrong derivation still agree.
 *
 * Note that changing these numbers is **not** a red proof: both sides take their requantisation pair
 * from the same `infr_quant_set_requant` call, so a scale change moves both outputs together and the
 * comparison stays green (measured: k_filter_scale +1% -> still bit-identical). The red proof has to
 * perturb one side, which is what `--selftest` does.
 *
 * 尺度刻意不是 2 的幂：2 的幂使 q31 乘子精确，错误的推导也会一致。
 *
 * 注意改这些数**不是**红证：两边都从同一次 `infr_quant_set_requant` 取定点对，所以改尺度会让两个
 * 输出一起动、比对仍是绿的（实测：k_filter_scale 加 1% → 仍逐位相同）。红证必须只扰动一侧，
 * 那正是 `--selftest` 做的事。 */
static const float k_input_scale = 0.0078125F; /* 2^-7 */
static const float k_filter_scale = 0.00913F;
static const float k_output_scale = 0.0235F;
static const int32_t k_input_zero_point = -3;
static const int32_t k_output_zero_point = 7;

static infr_status make_quant(infr_quant *quant) {
    memset(quant, 0, sizeof(*quant));
    quant->kind = INFR_QUANT_PER_TENSOR;
    quant->scale = k_output_scale;
    quant->zero_point = k_output_zero_point;
    infr_quant_set_requant(quant, ((double)k_input_scale * (double)k_filter_scale) / (double)k_output_scale);
    return quant->requant_multiplier_q31 == 0 ? INFR_ERR_INVALID_ARGUMENT : INFR_OK;
}

static int32_t run_reference(void) {
    infr_quant quant;
    if (make_quant(&quant) != INFR_OK) {
        return -1;
    }
    /* One call per output channel, which is what the graph layer does: the kernel contract carries
     * no channel index and no `out_c`, so `fc` is a single dot product by construction.
     *
     * 每个输出通道一次调用，正是图层所做的：kernel 契约没有通道下标、也没有 `out_c`，所以 `fc`
     * 在构造上就是单次点积。 */
    for (unsigned c = 0; c < OUT; ++c) {
        const void *inputs[2] = {g_x, g_w + (c * K)};
        void *outputs[1] = {g_out_ref + c};
        const infr_status status = infr_scalar_fc_i8(inputs, outputs, K, &quant);
        if (status != INFR_OK) {
            return -(int32_t)status;
        }
    }
    return 0;
}

static int32_t run_cmsis(void) {
    infr_quant quant;
    if (make_quant(&quant) != INFR_OK) {
        return -1;
    }

    cmsis_nn_fc_params params;
    memset(&params, 0, sizeof(params));
    /* **Zero, and that is the finding.** `infr_scalar_fc_i8` accumulates `x[i] * w[i]` with no
     * zero-point correction at all -- centring the input is the graph layer's job (the convolution
     * path folds `-zp * sum(w)` into the bias, see `zero_fix` in conv2d.cpp). CMSIS-NN instead
     * applies `input_offset` inside the call. Handing it the zero point here made every channel
     * differ by the full scale (exit 127) -- not a rounding difference, a different summand.
     *
     * 这里必须是 **0，而这正是发现**：`infr_scalar_fc_i8` 累加 `x[i] * w[i]` 时不做任何零点
     * 修正——给输入定心是图层的活（卷积路径把 `-zp * sum(w)` 折进偏置，见 conv2d.cpp 的
     * `zero_fix`）。CMSIS-NN 相反，在调用内部应用 `input_offset`。这里把零点交给它，结果每个通道
     * 都差满量程（退出码 127）——不是舍入差，是求和项不同。 */
    params.input_offset = 0;
#ifdef MEASURE_WRONG_ZERO_POINT
    /* `--selftest` moves one constant on **one** side. If the image still reported "identical",
     * the comparison would be reading the same buffer twice.
     *
     * `--selftest` 只在**一侧**改一个常量。如果镜像仍报"相同"，比对读的就是同一块缓冲。
     */
    params.output_offset = k_output_zero_point + (MEASURE_WRONG_ZERO_POINT);
#else
    params.output_offset = k_output_zero_point;
#endif
    params.activation.min = -128;
    params.activation.max = 127;
    /* `cmsis_nn_fc_params` in 8.0 carries offsets and the clamp, nothing else: there is no filter
     * or bias *format* field, so the row-major path is the only one this call has. The filter
     * offset stays zero because neither side shifts the weights.
     *
     * 8.0 的 `cmsis_nn_fc_params` 只有偏移与钳位，没有滤波/偏置**格式**字段，所以这次调用只有
     * 行主序一条路。滤波偏移保持 0，因为两边都不平移权重。 */
    params.filter_offset = 0;

    cmsis_nn_per_tensor_quant_params quant_params;
    quant_params.multiplier = quant.requant_multiplier_q31;
    quant_params.shift = quant.requant_shift;

    const cmsis_nn_dims input_dims = {1, 1, 1, (int32_t)K};
    /* `filter_dims->n` is the **reduction depth** here, not the output count: `arm_fully_connected_s8`
     * passes `filter_dims->n` as `accum_depth` and takes the output depth from `output_dims->c`
     * (measured: describing the filter the way `arm_convolve_s8` wants it -- `{out_c, 1, 1, K}` --
     * makes every channel differ by full scale, exit 127, because the dot product then walks 8 of the
     * 64 weights). Same field name, opposite meaning between the two vendor entry points.
     *
     * 这里的 `filter_dims->n` 是**归约深度**而不是输出个数：`arm_fully_connected_s8` 把
     * `filter_dims->n` 当 `accum_depth`，输出深度取自 `output_dims->c`（实测：按 `arm_convolve_s8`
     * 的写法把滤波器描述成 `{out_c, 1, 1, K}`，每个通道都差满量程、退出码 127，因为点积只走了
     * 64 个权重里的 8 个）。两个厂商入口里同名字段意思相反。 */
    const cmsis_nn_dims filter_dims = {(int32_t)K, 1, 1, (int32_t)OUT};
    const cmsis_nn_dims bias_dims = {1, 1, 1, (int32_t)OUT};
    const cmsis_nn_dims output_dims = {1, 1, 1, (int32_t)OUT};

    /* The 8.0 sizing function takes only the filter dims: the scratch it asks for is the packed
     * filter copy, so the shape that matters is the weight matrix.
     *
     * 8.0 的定尺寸函数只收滤波器维度：它要的缓冲是打包后的权重副本，所以相关的形状是权重矩阵。 */
    const int32_t need = arm_fully_connected_s8_get_buffer_size(&filter_dims);
    if (need < 0 || (size_t)need > sizeof(g_scratch)) {
        return -2;
    }
    cmsis_nn_context ctx;
    ctx.buf = g_scratch;
    ctx.size = (int32_t)sizeof(g_scratch);

#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    g_in_harness_call = 1;
#endif    /* No bias on either side: `fc` is "dot then requantise", and a composed fully-connected adds
     * its bias in a separate `add`. Passing NULL with `bias_dims` sized to `out_c` is the
     * documented "no bias" form.
     *
     * 两边都不带偏置：`fc` 是"点积后再量化"，组合全连接在单独的 `add` 里加偏置。给 NULL、`bias_dims`
     * 按 `out_c` 填，是文档里的"无偏置"写法。 */
    const arm_cmsis_nn_status status =
        arm_fully_connected_s8(&ctx, &params, &quant_params, &input_dims, g_x, &filter_dims, g_w, &bias_dims, NULL,
                               &output_dims, g_out_cmsis);
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    g_in_harness_call = 0;
#endif
    return status == ARM_CMSIS_NN_SUCCESS ? 0 : -3;
}

/* The capability path: one call for the whole row, with the q31 pair taken from the **same** record
 * the reference was given. Returns 1 when no backend is compiled in, which is a legitimate outcome
 * rather than a failure -- the plain build has no capability to exercise.
 *
 * 能力路径：一次调用算完整行，定点对取自**同一个**记录（参考也是从它取的）。没有编入后端时返回
 * 1，那是合法结果而不是失败——plain 构建本来就没有能力可跑。 */
static int32_t run_bridge(void) {
    infr_quant quant;
    if (make_quant(&quant) != INFR_OK) {
        return -1;
    }
    const uint32_t need = infr_backend_fc_i8_scratch_bytes(K, OUT);
    if (need > sizeof(g_scratch)) {
        return -2;
    }
    infr_backend_fc_i8_args args;
    memset(&args, 0, sizeof(args));
    args.input = g_x;
    args.filter = g_w;
    args.bias = NULL;
    args.output = g_out_bridge;
    args.terms = K;
    args.out_c = OUT;
    args.multiplier_q31 = quant.requant_multiplier_q31;
    args.shift = quant.requant_shift;
    args.output_zero_point = quant.zero_point;
    args.scratch = need == 0U ? NULL : g_scratch;
    args.scratch_bytes = need;
    const infr_status status = infr_backend_fc_i8(&args);
    if (status == INFR_ERR_NOT_IMPLEMENTED) {
        return 1;
    }
    return status == INFR_OK ? 0 : -3;
}

/* The vector table the repository's linker script emits names this handler for every architectural
 * fault, so the image has to define it. A fault is not a verdict about the arithmetic, so it gets a
 * code of its own instead of being folded into the 1..127 range.
 *
 * 仓库的链接脚本给出的向量表把每个架构异常都指到这个处理函数，所以镜像必须定义它。异常不是关于算术
 * 的判定，所以给它一个自己的码，而不是折进 1..127 的区间。 */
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

    const int32_t ref_status = run_reference();
    if (ref_status != 0) {
        /* The status is a positive enum value, so it is added directly rather than negated into
         * the low byte (a negated enum packed a wrap-around value into the exit code once already,
         * in the convolution probe).
         *
         * 状态码是正的枚举值，直接相加，而不是取负塞进低字节（卷积量具里已经因为取负撞过一次回绕值）。
         */
        semihost_exit(200u + (unsigned)ref_status);
    }
    const int32_t cmsis_status = run_cmsis();
    if (cmsis_status != 0) {
        semihost_exit(210u + (unsigned)(-cmsis_status));
    }
    const int32_t bridge_status = run_bridge();
    if (bridge_status < 0) {
        semihost_exit(220u + (unsigned)(-bridge_status));
    }
#if defined(MEASURE_BRIDGE) && MEASURE_BRIDGE
    /* The capability is the only thing that must have called the vendor here; if it did not, "the two
     * buffers agree" is a statement about the direct call and says nothing about the capability.
     *
     * 这里必须只有能力去调厂商函数；它没调的话，"两块缓冲一致"讲的是直调，与能力无关。 */
    if (g_bridge_calls == 0U) {
        semihost_exit(240u);
    }
#endif

    unsigned mismatched = 0U;
    unsigned worst = 0U;
    for (unsigned i = 0; i < OUT; ++i) {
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
    if (bridge_status == 0) {
        for (unsigned i = 0; i < OUT; ++i) {
            const int a = (int)g_out_ref[i];
            const int b = (int)g_out_bridge[i];
            const unsigned diff = (unsigned)(a > b ? a - b : b - a);
            if (diff != 0U) {
                ++mismatched;
                if (diff > worst) {
                    worst = diff;
                }
            }
        }
    }
    semihost_exit(mismatched == 0U ? 0U : (worst > 127U ? 127U : worst));
}
