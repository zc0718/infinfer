/*!
 * @ingroup qa_measure
 * @file
 * @brief [en] Bare-metal instruction bench: one scalar kernel inside a real Cortex-M image.
 * @brief [zh] 裸机指令基准：把标量内核放进一个真正的 Cortex-M 镜像里计数。
 *
 * @note [en] Why this file exists. Every performance number in the project was measured either on
 *       a host or under `qemu-arm` user-mode emulation, and neither says anything about a
 *       Cortex-M. `qemu-system-arm -M mps2-an386` does, once the image is a real one: a vector
 *       table, a reset handler, and a semihosting exit so the run is bounded. Those three are the
 *       whole bring-up cost, and they belong in the repository next to the other harnesses
 *       instead of in someone's `/tmp`.
 *
 *       The build turns one knob to pick what runs: `-DNO_KERNEL` measures the fills and the exit
 *       alone, `-DONLY_DOT` / `-DONLY_FC` keep one kernel, and no flag keeps both. Subtracting the
 *       `NO_KERNEL` run from a kernel run is the kernel's cost -- and the sum of the two single
 *       runs matching the combined run is the check that the subtraction is legitimate.
 *
 *       `BENCH_SET` picks a whole measurement instead of a kernel, and the list is the map of
 *       what the ledger's numbers were taken on. Every set below is subtracted from `NO_KERNEL`
 *       unless it says otherwise:
 *         0/1/2/4  the fp32 and int8 kernels, both and separately (the original sets)
 *         3        `fc` alone -- dot and requantisation in one call
 *         6        the pre-merge shape: dot, then a second call to requantise (prices merging)
 *         7        a whole int8 convolution, ours        } the whole-operator pair;
 *         8        the same convolution through CMSIS-NN } same shape, same image
 *         10       the same convolution in fp32 (no opponent column: CMSIS-NN's `_f32` does not
 *                  build under this package's options)
 *         11       pre-packed weights, with the shipped row's sum checked first
 *         12       only the packing of those weights } 11 minus 12 is the packed call,
 *         13       packing plus the packed call    } compared with 1 for the shipped row
 *         14       a `relu` node over the same tensor (prices fusing it into a conv epilogue)
 *
 * @note [zh] 这个文件为什么存在。项目里此前的每个性能数字要么在宿主上、要么在 `qemu-arm` 用户态
 *       模拟下取得，两者对 Cortex-M 都说明不了什么。`qemu-system-arm -M mps2-an386` 可以——前提
 *       是镜像是个**真镜像**：向量表、复位处理，以及一个 semihosting 退出，好让运行有界。这三件
 *       就是 bring-up 的全部成本，它们该和别的 harness 一起住在仓库里，而不是住在某个人的 `/tmp`。
 *
 *       编译期一个开关决定跑什么：`-DNO_KERNEL` 只量填充与退出，`-DONLY_DOT`/`-DONLY_FC` 只留一个
 *       内核，都不给就两个都跑。用 `NO_KERNEL` 那次去减，就是内核的成本——而"两次单跑之和等于合并
 *       那次"正是这次相减合法的检查。
 *
 *       `BENCH_SET` 选的是**整项测量**而不是某个内核，这张清单就是台账里那些数字各自的口径。除
 *       特别说明外，每一组都减 `NO_KERNEL`：
 *         0/1/2/4  fp32 与 int8 内核，合并与分开（最早的四组）
 *         3        只跑 `fc`——点积与再量化一次调用做完
 *         6        合并之前的形状：点积，然后第二次调用做再量化（给"合并"定价）
 *         7        整条 int8 卷积，我们  } 整算子对；同形状、同镜像
 *         8        同一条卷积过 CMSIS-NN }
 *         10       同一条卷积的 fp32 版（没有对手列：CMSIS-NN 的 `_f32` 在本包选项下编不过）
 *         11       预打包权重，计量前先核对出货行的和
 *         12       只做打包          } 11 减 12 就是打包后的调用，与 1 对照
 *         13       打包 + 打包后的调用 }
 *         14       同一张量上的一个 `relu` 节点（给"并进卷积尾接"定价）
 * @since 0.1.0
 */

#include <stdint.h>

#if defined(__ARM_FEATURE_DSP)
#include <arm_acle.h>
#endif

#include <infinfer/runtime/graph.h>

#include "scalar_internal.h"

/* The whole point of the numbers below is the instruction count, so the work must not be
 * optimisable away and the exit must be a single trap.
 *
 * 下面这些数字的意义全在指令数上，所以工作量不许被优化掉，而退出必须是一条陷入。 */
extern void reset_handler(void);

__attribute__((section(".vectors"))) void (*const g_vectors[2])(void) = {
    /* Initial SP: top of the 4 MB RAM window of `mps2-an386`. M-profile reads two words: SP then
     * the reset vector. There is no code before this, which is exactly why a hosted probe could
     * never have worked.
     *
     * 初始 SP：`mps2-an386` 的 4 MB RAM 窗口顶端。M-profile 读两个字：先 SP、后复位向量。这之前
     * 没有任何代码——这正是宿主探针永远不可能跑通的原因。 */
    (void (*)(void))0x20040000, reset_handler};

/* Cortex-M4F refuses to execute FP instructions until CP10/CP11 are enabled here; without it a
 * hard-float build faults within a few dozen instructions, which is what the first hard-float
 * attempt measured (28-50 traces, then a stop).
 *
 * 在使能 CP10/CP11 之前，Cortex-M4F 拒绝执行浮点指令；不开它，硬浮点构建会在几十条指令内取
 * 故障——第一次硬浮点尝试测到的正是这个（28–50 条 trace 后停住）。 */
#define SCB_CPACR (*(volatile uint32_t *)0xE000ED88U)

static void enable_fpu(void) {
    SCB_CPACR |= (uint32_t)(0xFU << 20); /* CP10 and CP11: full access */
    __asm__ volatile("dsb" : : : "memory");
    __asm__ volatile("isb" : : : "memory");
}

static void finish(int code) {
    /* SYS_EXIT_EXTENDED (0x20): a two-word block carrying the reason and a subcode, which QEMU
     * returns as the process **exit status**.
     *
     * Why not plain SYS_EXIT (0x18): its only argument is the reason word, so there is nowhere to
     * put a failing code -- `finish(3)` under that form would still leave the status at 0 and every
     * in-image check would be unfalsifiable. SYS_EXIT_EXTENDED is the same call the KAT driver
     * makes (`kat_driver.c:kat_exit`), so the two harnesses report failure the same way.
     *
     * SYS_EXIT_EXTENDED（0x20）：两字块携带 reason 与 subcode，QEMU 把 subcode 作为进程**退出码**。
     *
     * 为什么不用朴素 SYS_EXIT（0x18）：它唯一的参数是 reason 字，没地方放失败码——那种形式下
     * `finish(3)` 的进程状态仍是 0，镜像里的每条自检都会变成不可能失败的检查。SYS_EXIT_EXTENDED
     * 就是 KAT 驱动用的同一个调用（`kat_driver.c:kat_exit`），两个 harness 用同一种方式报失败。 */
    unsigned block[2];
    register unsigned r0 __asm__("r0") = 0x20u;
    register unsigned r1 __asm__("r1");
    block[0] = 0x20026u;
    block[1] = (unsigned)code;
    r1 = (unsigned)(uintptr_t)block;
    __asm__ volatile("bkpt 0xab" : : "r"(r0), "r"(r1) : "memory");
    for (;;) {
    }
}

/* A kernel that reports failure must stop the run, not quietly contribute three instructions.
 * 内核报失败必须终止运行，而不是安静地贡献三条指令。 */
static void require_ok(infr_status status) {
    if (status != INFR_OK) {
        finish(3);
    }
}

/* Which kernels this image calls. The older `ONLY_DOT` / `ONLY_FC` flags keep their meaning so
 * every number recorded before this knob existed can be rebuilt exactly.
 *
 * 这张镜像调用哪些内核。更早的 `ONLY_DOT` / `ONLY_FC` 标志含义不变，因此这个开关出现之前记录的
 * 每个数字都能原样重建。
 *
 *   0 = dot + fp32 fc   1 = dot   2 = fp32 fc   3 = int8 fc   4 = dot + int8 fc   5 = registry init
 *   6 = int8 dot + a separate requant call (the pre-merge shape) */
#if !defined(BENCH_SET)
#if defined(ONLY_DOT)
#define BENCH_SET 1
#elif defined(ONLY_FC)
#define BENCH_SET 2
#else
#define BENCH_SET 0
#endif
#endif

/* The tier is a build knob, not a branch: both tiers are measured by the same harness, on the same
 * board, from the same source tree, so the only difference between two tables is the kernel body.
 *
 * 档位是构建开关而不是分支：两个档位由同一个 harness、同一块板、同一棵树测量，于是两张表之间唯一
 * 的差别就是内核体本身。 */
#if defined(BENCH_ARM_M)
infr_status infr_arm_m_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);
infr_status infr_arm_m_fc_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
#define K_DOT infr_arm_m_dot_i8
#define K_FC8 infr_arm_m_fc_i8
#elif defined(BENCH_CMSIS_NN)
/* The opponent column: CMSIS-NN's `arm_fully_connected_s8`, which is one int8 dot product of
 * `filter_dims.n` terms plus bias, requantisation and clamp -- the same unit of work as our
 * `fc_i8`, so the two instruction counts answer the same question.
 *
 * CMSIS-NN 8.0.0 publishes **no** int8 dot product (it was removed), so a pure dot has no opponent
 * on that side. The `#error` says so at compile time instead of silently measuring something else.
 *
 * 对手列：CMSIS-NN 的 `arm_fully_connected_s8`，即长度为 `filter_dims.n` 的 int8 点积加偏置、再
 * 量化与夹取——与我们的 `fc_i8` 同一个工作单位，两个指令数回答同一个问题。
 *
 * CMSIS-NN 8.0.0 **没有**公开的 int8 点积（已被移除），所以纯点积在那一侧没有对手。`#error` 在编译
 * 期就说明这件事，而不是安静地去量别的东西。 */
#if BENCH_SET == 1 || BENCH_SET == 4
#error "CMSIS-NN 8.0.0 has no int8 dot product; measure BENCH_SET=3 (fc8) for this tier"
#endif

#include "arm_nnfunctions.h"

static int32_t g_cmsis_bias[1] = {0};

static infr_status cmsis_fc8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant) {
    cmsis_nn_context ctx;
    cmsis_nn_fc_params fc;
    cmsis_nn_per_tensor_quant_params q;
    cmsis_nn_dims in_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims out_dims;

    /* `ctx.buf` stays NULL: on a DSP target `arm_fully_connected_s8_get_buffer_size()` is 0, and
     * only the MVE path requires a kernel-sum buffer. The source says exactly that
     * (`arm_fully_connected_s8.c`: the NULL check is inside `#if defined(ARM_MATH_MVEI)`).
     *
     * `ctx.buf` 保持 NULL：在 DSP 目标上 `arm_fully_connected_s8_get_buffer_size()` 为 0，且只有
     * MVE 路径需要 kernel-sum 缓冲。源码写得很清楚（`arm_fully_connected_s8.c`：空指针检查在
     * `#if defined(ARM_MATH_MVEI)` 之内）。 */
    ctx.buf = NULL;
    ctx.size = 0;
    fc.input_offset = 0;
    fc.filter_offset = 0;
    fc.output_offset = 0;
    fc.activation.min = -128;
    fc.activation.max = 127;
    /* The same fixed-point pair the in-house kernels get, so the requantiser is not the difference.
     * 与自研内核拿到同一对定点数，于是再量化器不是差异来源。 */
    q.multiplier = quant->requant_multiplier_q31;
    q.shift = quant->requant_shift;
    in_dims.n = 1;
    in_dims.h = 1;
    in_dims.w = 1;
    in_dims.c = (int32_t)element_count;
    filter_dims.n = (int32_t)element_count;
    filter_dims.h = 1;
    filter_dims.w = 1;
    filter_dims.c = 1;
    bias_dims.n = 1;
    bias_dims.h = 1;
    bias_dims.w = 1;
    bias_dims.c = 1;
    out_dims.n = 1;
    out_dims.h = 1;
    out_dims.w = 1;
    out_dims.c = 1;
    if (arm_fully_connected_s8(&ctx, &fc, &q, &in_dims, (const int8_t *)inputs[0], &filter_dims,
                               (const int8_t *)inputs[1], &bias_dims, g_cmsis_bias, &out_dims,
                               (int8_t *)outputs[0]) != ARM_CMSIS_NN_SUCCESS) {
        return INFR_ERR_UNSUPPORTED;
    }
    return INFR_OK;
}

#define K_DOT cmsis_fc8 /* never reached: BENCH_SET 1 and 4 are refused above */
#define K_FC8 cmsis_fc8
#else
#define K_DOT infr_scalar_dot_i8
#define K_FC8 infr_scalar_fc_i8
#endif

#if BENCH_SET == 7 || BENCH_SET == 8 || BENCH_SET == 10
/* One whole int8 convolution, the same shape on both sides: NHWC 1x8x8x4 in, 8x8x8 out, 3x3, pad 1,
 * stride 1. Whole operator against whole operator, because that is the unit a caller buys.
 *
 * 一整次 int8 卷积，两侧同一个形状：NHWC 1×8×8×4 进、8×8×8 出、3×3、pad 1、stride 1。
 * 算子对算子，因为那才是调用方真正买到的单位。 */
/* Overridable from the command line so one image can price the shape terms: `-DCONV_K=1` takes the
 * window from 36 elements to 4 and leaves the pixel count alone, which separates "per MAC" from
 * "per pixel" without a switch inside the operator (gaps G-566).
 *
 * 可从命令行覆盖，于是同一张镜像能给形状项定价：`-DCONV_K=1` 把窗口从 36 个元素降到 4 个而
 * 像素数不变，从而把"每 MAC"与"每像素"分开，而且**不在算子里加开关**（gaps G-566）。 */
#ifndef CONV_HW
#define CONV_HW 8U
#endif
#ifndef CONV_CIN
#define CONV_CIN 4U
#endif
#ifndef CONV_COUT
#define CONV_COUT 8U
#endif
#ifndef CONV_K
#define CONV_K 3U
#endif
#ifndef CONV_PAD
#define CONV_PAD 1U
#endif

static int8_t g_conv_in[CONV_HW * CONV_HW * CONV_CIN];
static int8_t g_conv_w[CONV_COUT * CONV_K * CONV_K * CONV_CIN];
/* The fp32 twin. It exists because the 2x2 board (capability table §0.1) had exactly one empty cell:
 * the MCU's fp32 **operator**. The kernel is measured (4.50 instructions per MAC on the hard-float
 * ABI) but nobody had ever run the whole convolution, so "how much of fp32 is the operator" had no
 * answer at all (gaps G-571).
 *
 * fp32 的孪生夹具。它存在的理由：2×2 看板（能力表 §0.1）里**只有一格是空的**——MCU 的 fp32
 * **整算子**。内核是量过的（hard ABI 下 4.50 条/MAC），但整条卷积从来没有人跑过，于是"fp32 里
 * 算子层占多少"完全没有答案（gaps G-571）。 */
static float g_conv_in_f[CONV_HW * CONV_HW * CONV_CIN];
static float g_conv_w_f[CONV_COUT * CONV_K * CONV_K * CONV_CIN];
static float g_conv_bias_f[CONV_COUT];
static float g_conv_out_f[CONV_HW * CONV_HW * CONV_COUT];
static int32_t g_conv_bias[CONV_COUT];
static int8_t g_conv_out[CONV_HW * CONV_HW * CONV_COUT];
static float g_conv_scale[CONV_COUT];
static int32_t g_conv_mult[CONV_COUT];
static int32_t g_conv_shift[CONV_COUT];
static uint8_t g_conv_ws[16384];
static uint8_t g_conv_scratch[16384];

static void conv_fill(void) {
    uint32_t i;
    for (i = 0U; i < sizeof g_conv_in; ++i) {
        g_conv_in[i] = (int8_t)((i % 11U) - 5);
    }
    for (i = 0U; i < sizeof g_conv_w; ++i) {
        g_conv_w[i] = (int8_t)((i % 7U) - 3);
    }
    for (i = 0U; i < sizeof g_conv_in_f / sizeof g_conv_in_f[0]; ++i) {
        g_conv_in_f[i] = (float)((int32_t)(i % 11U) - 5) * 0.25F;
    }
    for (i = 0U; i < sizeof g_conv_w_f / sizeof g_conv_w_f[0]; ++i) {
        g_conv_w_f[i] = (float)((int32_t)(i % 7U) - 3) * 0.125F;
    }
    for (i = 0U; i < CONV_COUT; ++i) {
        g_conv_bias_f[i] = (float)(int32_t)i * 0.5F;
    }
    for (i = 0U; i < CONV_COUT; ++i) {
        g_conv_bias[i] = (int32_t)i;
        g_conv_scale[i] = 0.01F + 0.001F * (float)i;
        g_conv_mult[i] = 1073741824; /* 2^30 */
        g_conv_shift[i] = -10;
    }
}
#endif

#if BENCH_SET == 7
static infr_status conv_ours(void) {
    infr_shape in_shape;
    infr_shape w_shape;
    infr_shape out_shape;
    infr_tensor in_t;
    infr_tensor w_t;
    infr_tensor out_t;
    infr_conv2d_params params;
    infr_workspace workspace;
    uint32_t in_dims[4] = {1U, CONV_HW, CONV_HW, CONV_CIN};
    uint32_t w_dims[4] = {CONV_COUT, CONV_K, CONV_K, CONV_CIN};
    uint32_t out_dims[4] = {1U, CONV_HW, CONV_HW, CONV_COUT};

    if (infr_shape_init(&in_shape, 4U, in_dims) != INFR_OK || infr_shape_init(&w_shape, 4U, w_dims) != INFR_OK ||
        infr_shape_init(&out_shape, 4U, out_dims) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (infr_tensor_init(&in_t, g_conv_in, INFR_DTYPE_I8, &in_shape) != INFR_OK ||
        infr_tensor_init(&w_t, g_conv_w, INFR_DTYPE_I8, &w_shape) != INFR_OK ||
        infr_tensor_init(&out_t, g_conv_out, INFR_DTYPE_I8, &out_shape) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in_t.quant.kind = INFR_QUANT_PER_TENSOR;
    in_t.quant.scale = 0.02F;
    in_t.quant.zero_point = 0;
#if defined(CONV_PERTENSOR)
    /* Per-tensor weights take the operator's **batched** requantisation branch: one call per pixel
     * over all output channels instead of one call per channel. Flipping only this field is what
     * prices that batching without writing any code (gaps G-562).
     *
     * 逐张量权重会让算子走**批处理**再量化分支：每像素一次调用覆盖全部输出通道，而不是每通道一次。
     * 只翻这一个字段，就能在**不写任何代码**的情况下给那条批处理定价（gaps G-562）。 */
    w_t.quant.kind = INFR_QUANT_PER_TENSOR;
    w_t.quant.scale = 0.01F;
    w_t.quant.zero_point = 0;
#else
    w_t.quant.kind = INFR_QUANT_PER_CHANNEL;
    w_t.quant.scale = 0.01F;
    w_t.quant.zero_point = 0;
    w_t.quant.channel_scales = g_conv_scale;
    w_t.quant.channel_count = CONV_COUT;
    w_t.quant.axis = 0U;
#endif
    out_t.quant.kind = INFR_QUANT_PER_TENSOR;
    out_t.quant.scale = 0.03F;
    out_t.quant.zero_point = 0;
    params.kernel_h = CONV_K;
    params.kernel_w = CONV_K;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = CONV_PAD;
    params.pad_w = CONV_PAD;
    params.in_channels = CONV_CIN;
    params.out_channels = CONV_COUT;
    params.groups = 1U;
    params.pad_bottom = CONV_PAD;
    params.pad_right = CONV_PAD;
    if (infr_workspace_init(&workspace, g_conv_ws, sizeof g_conv_ws) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_conv2d_i8(&in_t, &w_t, g_conv_bias, &params, &out_t, &workspace);
}
#endif

#if BENCH_SET == 10
static infr_status conv_ours_f32(void) {
    infr_shape in_shape;
    infr_shape w_shape;
    infr_shape out_shape;
    infr_tensor in_t;
    infr_tensor w_t;
    infr_tensor out_t;
    infr_conv2d_params params;
    infr_workspace workspace;
    uint32_t in_dims[4] = {1U, CONV_HW, CONV_HW, CONV_CIN};
    uint32_t w_dims[4] = {CONV_COUT, CONV_K, CONV_K, CONV_CIN};
    uint32_t out_dims[4] = {1U, CONV_HW, CONV_HW, CONV_COUT};

    if (infr_shape_init(&in_shape, 4U, in_dims) != INFR_OK ||
        infr_shape_init(&w_shape, 4U, w_dims) != INFR_OK ||
        infr_shape_init(&out_shape, 4U, out_dims) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (infr_tensor_init(&in_t, g_conv_in_f, INFR_DTYPE_F32, &in_shape) != INFR_OK ||
        infr_tensor_init(&w_t, g_conv_w_f, INFR_DTYPE_F32, &w_shape) != INFR_OK ||
        infr_tensor_init(&out_t, g_conv_out_f, INFR_DTYPE_F32, &out_shape) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    params.kernel_h = CONV_K;
    params.kernel_w = CONV_K;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = CONV_PAD;
    params.pad_w = CONV_PAD;
    params.in_channels = CONV_CIN;
    params.out_channels = CONV_COUT;
    params.groups = 1U;
    params.pad_bottom = CONV_PAD;
    params.pad_right = CONV_PAD;
    if (infr_workspace_init(&workspace, g_conv_ws, sizeof g_conv_ws) != INFR_OK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_conv2d_f32(&in_t, &w_t, g_conv_bias_f, &params, &out_t, &workspace);
}
#endif

#if BENCH_SET == 8
static infr_status conv_cmsis(void) {
    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims in_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims out_dims;

    /* `arm_convolve_s8` needs the im2col scratch the library asks for; a NULL buffer makes it
     * return an argument error, and the image then exits 3 through `require_ok` instead of
     * computing anything. Measured the hard way: the first version of this row reported 13,787
     * instructions, which was the failure path, not a convolution.
     *
     * `arm_convolve_s8` 需要库自己声明的 im2col 暂存区；传 NULL 会让它返回参数错误，于是镜像经
     * `require_ok` 以 3 退出、什么都没算。这一点是踩出来的：这一行的第一版报了 13,787 条，那是
     * 失败路径，不是一次卷积。 */
    ctx.buf = g_conv_scratch;
    ctx.size = sizeof g_conv_scratch;
    conv_params.input_offset = 0;
    conv_params.output_offset = 0;
    conv_params.stride.h = 1;
    conv_params.stride.w = 1;
    conv_params.padding.h = 1;
    conv_params.padding.w = 1;
    conv_params.dilation.h = 1;
    conv_params.dilation.w = 1;
    conv_params.activation.min = -128;
    conv_params.activation.max = 127;
    quant_params.multiplier = g_conv_mult;
    quant_params.shift = g_conv_shift;
    in_dims.n = 1;
    in_dims.h = (int32_t)CONV_HW;
    in_dims.w = (int32_t)CONV_HW;
    in_dims.c = (int32_t)CONV_CIN;
    filter_dims.n = (int32_t)CONV_COUT;
    filter_dims.h = (int32_t)CONV_K;
    filter_dims.w = (int32_t)CONV_K;
    filter_dims.c = (int32_t)CONV_CIN;
    bias_dims.n = 1;
    bias_dims.h = 1;
    bias_dims.w = 1;
    bias_dims.c = (int32_t)CONV_COUT;
    out_dims.n = 1;
    out_dims.h = (int32_t)CONV_HW;
    out_dims.w = (int32_t)CONV_HW;
    out_dims.c = (int32_t)CONV_COUT;
    {
        const int32_t need = arm_convolve_s8_get_buffer_size(&in_dims, &filter_dims);
        if (need > 0 && (size_t)need > sizeof g_conv_scratch) {
            return INFR_ERR_BUFFER_TOO_SMALL;
        }
    }
    if (arm_convolve_s8(&ctx, &conv_params, &quant_params, &in_dims, g_conv_in, &filter_dims, g_conv_w, &bias_dims,
                        g_conv_bias, NULL, &out_dims, g_conv_out) != ARM_CMSIS_NN_SUCCESS) {
        return INFR_ERR_UNSUPPORTED;
    }
    return INFR_OK;
}
#endif

#ifndef N_MACS
#define N_MACS 576U /* one MobileNet pointwise window: 3x3 taps x 64 channels */
#endif

static float g_left[N_MACS];
static float g_right[N_MACS];
static float g_out_f[1];
static int8_t g_left_i[N_MACS];
static int8_t g_right_i[N_MACS];
static int32_t g_out_i[1];
static int8_t g_out_q8[1];

/* The int8 kernels refuse a null quant, so an image that passed `NULL` to measure them would be
 * measuring the three-instruction early return.
 *
 * Two encodings, because the two are **different amounts of work** and confusing them would report
 * the wrong one as the cost:
 *
 *   `k_q8_fixed`    the pair `requant_multiplier_q31`/`requant_shift` is filled, which is the form
 *                   `infr_quant_set_requant()` writes and the form the reference kernels execute.
 *                   Picked by `multiply_by_q31` + clamp.
 *   `k_q8_portable` only the float is filled. That is legal -- the struct documents it as "portable
 *                   form only" -- and it takes the double path (`__aeabi_dmul`/`dadd`/`d2iz`).
 *
 * The fixed pair is hand-filled here rather than produced by `infr_quant_set_requant()` so that a
 * soft-float `frexp`/`ldexp` call cannot land inside the measured region. Derivation, checkable by
 * hand: ratio = 2^-11, `frexp` gives mantissa 0.5 and exponent -10, so the multiplier is
 * 0.5 * 2^31 = 2^30 and the shift is -10; the float is 2^30 * 2^-10 / 2^31 = 2^-11, which is what
 * is written below.
 *
 * int8 内核拒绝空 quant，所以给它们传 `NULL` 去测量的镜像，量到的是那条三条指令的提前返回。
 *
 * 两种写法，因为两者的**工作量不同**，混为一谈就会把错的那个当成成本报出去：
 *
 *   `k_q8_fixed`    填了 `requant_multiplier_q31`/`requant_shift` 对，即
 *                   `infr_quant_set_requant()` 写入、参考内核执行的形式。走 `multiply_by_q31`
 *                   + 夹取。
 *   `k_q8_portable` 只填 float。它是合法的（结构体把它写作“只有可移植形式”），走 double 路径
 *                   （`__aeabi_dmul`/`dadd`/`d2iz`）。
 *
 * 定点对在这里手填而不是调 `infr_quant_set_requant()`，是为了不让软浮点的 `frexp`/`ldexp` 落进
 * 被测量区间。推导（可手算核对）：比率 2^-11，`frexp` 得尾数 0.5、指数 -10，于是乘子为
 * 0.5 * 2^31 = 2^30、移位 -10；float 为 2^30 * 2^-10 / 2^31 = 2^-11，即下面所写。 */
static const infr_quant k_q8_fixed = {
    .kind = INFR_QUANT_PER_TENSOR,
    .scale = 1.0F / 128.0F,
    .zero_point = 0,
    .requant_multiplier = 1.0F / 2048.0F,
    .requant_multiplier_q31 = 1073741824, /* 2^30 */
    .requant_shift = -10,
    .channel_scales = NULL,
    .channel_zero_points = NULL,
    .channel_count = 1U,
    .axis = 0U,
};

static const infr_quant k_q8_portable = {
    .kind = INFR_QUANT_PER_TENSOR,
    .scale = 1.0F / 128.0F,
    .zero_point = 0,
    .requant_multiplier = 1.0F / 1024.0F,
    .requant_multiplier_q31 = 0,
    .requant_shift = 0,
    .channel_scales = NULL,
    .channel_zero_points = NULL,
    .channel_count = 1U,
    .axis = 0U,
};

#if defined(Q8_PORTABLE)
#define K_Q8 (&k_q8_portable)
#else
#define K_Q8 (&k_q8_fixed)
#endif

#if BENCH_SET == 11 || BENCH_SET == 12 || BENCH_SET == 13
#include "arm_m_internal.h"

/* Would baking the weight packing into the buffer pay?
 *
 * The shipped DSP row spends two of its eight instructions per four MACs turning weight bytes into
 * the 16-bit lanes `SMLAD` wants (`sxtb16`, then `sxtb16 ... ror #8`). Pack those lanes once and
 * those two instructions disappear; what replaces them is one more load, because four packed
 * weights are eight bytes instead of four. Eight instructions per four MACs becomes seven -- if
 * that is what the counter says, and not before.
 *
 * This body exists only in the harness, is called through a function pointer so the call boundary
 * survives, and is checked against the shipped row before anything is counted: a prototype that
 * measures a wrong sum is a prototype that prices a bug.
 *
 * 把权重打包烘进缓冲区值不值？
 *
 * 出货的 DSP 行每 4 个 MAC 有两条指令在把权重字节变成 `SMLAD` 要的 16 位车道（`sxtb16`，再
 * `sxtb16 ... ror #8`）。打包一次、那两条就消失；换来的是多一次加载——四个打包权重是八字节而
 * 不是四字节。每 4 个 MAC 从八条变七条——**前提是计数器这么说，在那之前不算数**。
 *
 * 这个体只存在于 harness，通过函数指针调用以保住调用边界，并且在计任何数之前先与出货行比对：
 * 量错了和的样机，是在给一个 bug 定价。
 */
static int32_t g_right_packed[N_MACS];

static void packed_fill(void) {
    uint32_t i;
    uint32_t slot = 0U;

    /* (b0, b2) in the low word, (b1, b3) in the high one: the lanes `SMLAD` consumes, in the order
     * the shipped body builds them at run time.
     *
     * 低字放 (b0, b2)、高字放 (b1, b3)：`SMLAD` 消费的车道，顺序与出货体在运行期构造的一致。 */
    for (i = 0U; i + 4U <= N_MACS; i += 4U) {
        const int32_t b0 = (int32_t)g_right_i[i + 0U];
        const int32_t b1 = (int32_t)g_right_i[i + 1U];
        const int32_t b2 = (int32_t)g_right_i[i + 2U];
        const int32_t b3 = (int32_t)g_right_i[i + 3U];
        g_right_packed[slot++] = (b0 & 0xFF) | ((b2 & 0xFF) << 16);
        g_right_packed[slot++] = (b1 & 0xFF) | ((b3 & 0xFF) << 16);
    }
}

static __attribute__((noinline)) int32_t packed_dot(const int8_t *x, const int32_t *packed,
                                                    uint32_t n) {
    int32_t acc = 0;
    uint32_t i = 0U;
    uint32_t slot = 0U;

    /* Written out four groups at a time, exactly the shape of the shipped row: an inner `for` here
     * would have priced this prototype's loop bookkeeping instead of the layout. The first version
     * did exactly that and read 10.5 instructions per MAC against the shipped 2.5 -- a wrong
     * measurement of a wrong prototype, which is the same trap the ledger already records twice.
     *
     * 按出货行的形状一次写开四组：这里若留一个内层 `for`，量到的就是本样机的循环记账而不是布局。
     * 第一版正是那样，读出 10.5 条/MAC 对出货的 2.5——把"样机写坏了"量成了"布局没用"，台账里
     * 同类陷阱已记过两次。
     */
    for (; i + 16U <= n; i += 16U) {
        int8x4_t v;

        __builtin_memcpy(&v, x + i, 4);
        acc = __smlad(__sxtb16(v), packed[slot], acc);
        acc = __smlad(infr_arm_m_lanes_hi(v), packed[slot + 1U], acc);
        __builtin_memcpy(&v, x + i + 4U, 4);
        acc = __smlad(__sxtb16(v), packed[slot + 2U], acc);
        acc = __smlad(infr_arm_m_lanes_hi(v), packed[slot + 3U], acc);
        __builtin_memcpy(&v, x + i + 8U, 4);
        acc = __smlad(__sxtb16(v), packed[slot + 4U], acc);
        acc = __smlad(infr_arm_m_lanes_hi(v), packed[slot + 5U], acc);
        __builtin_memcpy(&v, x + i + 12U, 4);
        acc = __smlad(__sxtb16(v), packed[slot + 6U], acc);
        acc = __smlad(infr_arm_m_lanes_hi(v), packed[slot + 7U], acc);
        slot += 8U;
    }
    for (; i + 4U <= n; i += 4U) {
        int8x4_t v;

        __builtin_memcpy(&v, x + i, 4);
        acc = __smlad(__sxtb16(v), packed[slot], acc);
        acc = __smlad(infr_arm_m_lanes_hi(v), packed[slot + 1U], acc);
        slot += 2U;
    }
    return acc;
}

#endif

void reset_handler(void) {
    const void *in_f[2] = {g_left, g_right};
    void *out_f[1] = {g_out_f};
    const void *in_i[2] = {g_left_i, g_right_i};
    void *out_i[1] = {g_out_i};
    void *out_q8[1] = {g_out_q8};
    uint32_t i;

    enable_fpu();

    for (i = 0U; i < N_MACS; ++i) {
        g_left[i] = (float)(i % 7U) * 0.25F;
        g_right[i] = (float)(i % 5U) * 0.5F;
        g_left_i[i] = (int8_t)(i % 11U);
        g_right_i[i] = (int8_t)(i % 3U);
    }

    /* Keep the fills alive: without a use, the compiler is free to delete the loops and the
     * `NO_KERNEL` baseline would measure nothing but the exit path (measured: 3 traces).
     *
     * 让填充活下来：没有使用者时编译器可以删掉这些循环，于是 `NO_KERNEL` 基线只剩退出路径
     * （实测：3 条 trace）。 */
    {
        volatile float sink = g_left[0] + g_right[N_MACS - 1U] + (float)g_left_i[0] + (float)g_right_i[N_MACS - 1U];
        (void)sink;
    }

#if !defined(NO_KERNEL)
#if BENCH_SET == 0 || BENCH_SET == 1 || BENCH_SET == 4
    require_ok(K_DOT(in_i, out_i, N_MACS, K_Q8));
#endif
#if BENCH_SET == 0 || BENCH_SET == 2
    require_ok(infr_scalar_fc_f32(in_f, out_f, N_MACS, NULL));
#endif
#if BENCH_SET == 3 || BENCH_SET == 4
    require_ok(K_FC8(in_i, out_q8, N_MACS, K_Q8));
#endif
#if BENCH_SET == 6
    /* The **pre-merge** shape: the accumulator lands in memory and a second call requantises it.
     * Compare with `BENCH_SET == 3`, which is the same arithmetic behind one call, and the delta is
     * exactly what fusing `dot` + `requant` would save per output element -- measured before any
     * kernel row is written, because a new row costs a matrix entry, two tier bodies, a census cell
     * and a KAT case, and that is not worth buying blind.
     *
     * **合并之前**的形状：累加器落到内存上，再由第二次调用做再量化。与 `BENCH_SET == 3`（同样的
     * 算术、一次调用）相比，差值正是把 `dot` + `requant` 合成一次所能省下的每条输出元素——在写
     * 任何内核行之前就量到，因为一行新内核要付矩阵条目、两个档位体、一个 census 格和一份 KAT 用例，
     * 盲买不值。 */
    require_ok(K_DOT(in_i, out_i, N_MACS, K_Q8));
    g_out_q8[0] = infr_scalar_requantize_i32(g_out_i[0], K_Q8);
#endif
#if BENCH_SET == 13
    /* The call alone: fill, then the prototype, with no verification call in the same window.
     * Subtract BENCH_SET 12 (the fill) and what remains is `packed_dot`.
     *
     * 只量那次调用：先填充、再跑样机，窗口里没有校验调用。减掉 `BENCH_SET` 12（只填充）剩下的
     * 就是 `packed_dot`。 */
    packed_fill();
    {
        const int32_t (*fn)(const int8_t *, const int32_t *, uint32_t) = packed_dot;
        g_out_i[0] = fn(g_left_i, g_right_packed, N_MACS);
    }
#endif
#if BENCH_SET == 12
    /* Only the packing, so its cost can be subtracted: in production the weights are packed once at
     * load time, which is not part of the call being priced.
     *
     * 只做打包，好把它的成本减掉：生产上权重在加载时打包一次，不属于被定价的那次调用。
     *
     * The result must be *used*, or the compiler deletes the fill and this control reads exactly
     * the base -- which is what the first version did (70,819 = base to the instruction).
     *
     * 结果必须**被用到**，否则编译器会删掉填充、这个对照读出来正好等于 base——第一版就是这样
     * （70,819，与 base 逐条相同）。 */
    packed_fill();
    g_out_i[0] = g_right_packed[N_MACS - 1U];
#endif
#if BENCH_SET == 11
    packed_fill();
    {
        const int32_t (*fn)(const int8_t *, const int32_t *, uint32_t) = packed_dot;
        const int32_t packed_sum = fn(g_left_i, g_right_packed, N_MACS);

        /* The shipped row answers the same question, so a mismatch is a bug in this prototype and
         * the image must stop before the counter turns that bug into a number.
         *
         * 出货行回答的是同一个问题，所以不一致就是本样机的 bug——镜像必须在计数器把这个 bug
         * 变成数字之前停下。 */
        require_ok(K_DOT(in_i, out_i, N_MACS, K_Q8));
        if (packed_sum != g_out_i[0]) {
            finish(4);
        }
        g_out_i[0] = packed_sum;
    }
#endif
#if BENCH_SET == 14
    /* What a separate `relu` node costs, so "fuse it into the convolution's epilogue" can be priced
     * before anything is fused. A graph with conv -> relu runs two nodes over the same tensor: this
     * is the second node's own loop, which fusion would remove.
     *
     * 一个独立 `relu` 节点的成本，好在动手融合之前先给"并进卷积尾接"定价。conv -> relu 的图在
     * 同一个张量上跑两个节点：这里量的是第二个节点自己的循环，也就是融合能省掉的那部分。 */
    require_ok(infr_scalar_relu_i8(in_i, out_q8, N_MACS, &k_q8_fixed));
#endif
#if BENCH_SET == 7
    conv_fill();
    require_ok(conv_ours());
#endif
#if BENCH_SET == 10
    conv_fill();
    require_ok(conv_ours_f32());
#endif
#if BENCH_SET == 8
    conv_fill();
    require_ok(conv_cmsis());
#endif
#if BENCH_SET == 5
    /* The cost every image pays before it computes anything. `infr_kernel_init` registers all six
     * tiers' rows, and nothing in this project runs without it -- so this row is the subtracted
     * baseline that makes a KAT chain count readable at all: a chain of a few hundred MACs cannot
     * be separated from a fixed cost of this size by any amount of arithmetic.
     *
     * 每张镜像在计算任何东西之前先付的那笔钱。`infr_kernel_init` 登记六个档位的全部行，本项目
     * 里没有任何东西能在没调它的情况下跑——所以这一行是让 KAT 链读数变得可解释的那条减法基线：
     * 几百个 MAC 的链，被这么大一笔固定开销一盖，再从算术上怎么分也分不出来。 */
    require_ok(infr_kernel_init());
#endif
#else
    (void)in_f;
    (void)out_f;
    (void)in_i;
    (void)out_i;
    (void)out_q8;
    (void)K_Q8;
#endif

    finish(0);
}
