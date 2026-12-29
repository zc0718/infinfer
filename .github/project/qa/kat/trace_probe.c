/*
 * Trace probe: run one scalar kernel over one adversarially-chosen input set, many times,
 * then report the verdict through semihosting. Self-contained on purpose -- it links the
 * scalar tier's sources plus this file, so it does not drag in a KAT chain image header.
 *
 * The question it answers is narrow: **does the executed control flow depend on the data?**
 * It is not a timing probe and cannot become one -- the answer is a fingerprint of executed
 * translation blocks under QEMU `-d exec`, which is deterministic, free of host noise, and
 * identical across runs by construction. A kernel whose trace changes when the inputs change
 * has a data-dependent branch; whether that matters for a latency claim is a separate
 * question, but it can no longer be hand-waved.
 *
 * ---------------------------------------------------------------------------------------
 * 轨迹探针：对一个标量内核、一组刻意构造的输入跑很多次，然后通过半主机报告判定。它刻意
 * 自成一体——只链接标量档的源码与本文件，因此不会把某条 KAT 链的镜像头拖进来。
 *
 * 它回答的问题很窄：**被执行的控制流是否依赖数据**。它不是计时探针，也不可能变成计时
 * 探针——答案是 QEMU `-d exec` 下被执行翻译块的指纹，确定性、无宿主噪声、同一输入必然
 * 相同。输入一变轨迹就变的内核说明它有一条依赖数据的分支；这条分支对时延承诺是否重要是
 * 另一个问题，但它不能再被含糊带过。
 */

#include <math.h>
#include <stdint.h>

#include "infinfer/infinfer.h"

#ifndef TRACE_SET
#define TRACE_SET 0
#endif
#ifndef TRACE_OP
#define TRACE_OP "relu"
#endif
#ifndef TRACE_OP_BINARY
#define TRACE_OP_BINARY 0
#endif
#ifndef TRACE_OP_SCALAR2
#define TRACE_OP_SCALAR2 0
#endif

#define TRACE_N 64
#define TRACE_REPEAT 64

static float trace_a[TRACE_N];
static float trace_b[TRACE_N];
static float trace_out[TRACE_N];

/* Seven shapes of input, each reaching a branch the others do not. The list is a
 * cross-product of value ranges, because a kernel can branch on sign, on magnitude, on
 * exact zero or on NaN-ness, and no single column covers all four.
 *
 * 七种输入形态，各自够到别的形态够不到的分支。这份清单是取值范围的叉乘，因为一个内核
 * 可能按符号、按量级、按精确零或按 NaN 分叉，单独一列覆盖不了四者。
 */
static float trace_value(int index, int column)
{
    switch (TRACE_SET) {
    case 0: /* ordinary positives: the fast path of every polynomial */
        return (float)(index + 1) * 0.125f;
    case 1: /* ordinary negatives and exact zero: the sign branch */
        return (index % 3 == 0) ? 0.0f : -(float)(index + 1) * 0.125f;
    case 2: /* saturated: where libm switches to its extreme-range path */
        return (column == 0) ? 1024.0f : -1024.0f;
    case 3: /* subnormal and signed zero: flush / slow paths */
        return (column == 0) ? 1e-40f : -0.0f;
    case 4: /* NaN and +-inf: the special-value branches */
        return (column == 0) ? NAN : ((index & 1) ? INFINITY : -INFINITY);
    case 5: /* the +-88 boundary of the nonlinearities */
        return (column == 0) ? 88.0f : -88.0f;
    default: /* a dense sweep of one octave: the boring control */
        return (float)index / (float)TRACE_N - 0.5f;
    }
}

static void trace_fill(void)
{
    for (int i = 0; i < TRACE_N; ++i) {
        trace_a[i] = trace_value(i, 0);
        trace_b[i] = trace_value(i, 1);
        trace_out[i] = 0.0f;
    }
}

static int trace_once(void)
{
    /* The body comes from the registry, so the probe cannot drift from the shipped
     * implementation by re-implementing the formula.
     *
     * 实现体来自注册表，所以探针不会因为重写一遍公式而与出货实现漂移。 */
    const infr_kernel_desc *row = infr_kernel_find(TRACE_OP, INFR_DTYPE_F32, INFR_QUANT_NONE,
                                                  INFR_TIER_SCALAR);
    if (row == 0) {
        return 2;
    }
    void *outputs[1] = {trace_out};
    if (TRACE_OP_BINARY) {
        const void *inputs[2] = {trace_a, trace_b};
        for (int k = 0; k < TRACE_REPEAT; ++k) {
            row->fn(inputs, outputs, TRACE_N, 0);
        }
    } else if (TRACE_OP_SCALAR2) {
        /* `scale`/`shift` carry their scalar through `inputs[1][0]`: a kernel has no
         * scalar slot in its signature, so the shipped convention is exercised as is.
         *
         * `scale`/`shift` 的标量走 `inputs[1][0]`：内核签名里没有标量槽位，这里按出货约定
         * 调用。 */
        static float factor[1];
        factor[0] = (TRACE_SET == 2) ? 7.5f : 0.25f;
        const void *inputs[2] = {trace_a, factor};
        for (int k = 0; k < TRACE_REPEAT; ++k) {
            row->fn(inputs, outputs, TRACE_N, 0);
        }
    } else {
        const void *inputs[1] = {trace_a};
        for (int k = 0; k < TRACE_REPEAT; ++k) {
            row->fn(inputs, outputs, TRACE_N, 0);
        }
    }
    return 0;
}

#if defined(__ARM_ARCH_PROFILE) && __ARM_ARCH_PROFILE == 'M'

static void trace_exit(int code)
{
    /* SYS_EXIT_EXTENDED, the same protocol the KAT driver uses: a two-word block whose
     * reason is ADP_Stopped_ApplicationExit and whose subcode is the verdict. Measured on
     * this toolchain: plain SYS_EXIT cannot express a failing code.
     *
     * SYS_EXIT_EXTENDED，与 KAT 驱动同一协议：两字块，reason 是
     * ADP_Stopped_ApplicationExit、subcode 是判定。本工具链实测：朴素 SYS_EXIT 无法表达
     * 失败码。 */
    unsigned block[2];
    block[0] = 0x20026u;
    block[1] = (unsigned)code;
    register unsigned r0 __asm__("r0") = 0x20u;
    register unsigned r1 __asm__("r1") = (unsigned)(uintptr_t)block;
    __asm__ volatile("bkpt 0xAB" : : "r"(r0), "r"(r1) : "memory");
    for (;;) {
    }
}

void reset_handler(void)
{
    infr_status status = infr_kernel_init();
    if (status != INFR_OK) {
        trace_exit(1);
    }
    trace_fill();
    trace_exit(trace_once());
}

void kat_fault_handler(void)
{
    trace_exit(13);
}

#endif
