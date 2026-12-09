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
 * @note [zh] 这个文件为什么存在。项目里此前的每个性能数字要么在宿主上、要么在 `qemu-arm` 用户态
 *       模拟下取得，两者对 Cortex-M 都说明不了什么。`qemu-system-arm -M mps2-an386` 可以——前提
 *       是镜像是个**真镜像**：向量表、复位处理，以及一个 semihosting 退出，好让运行有界。这三件
 *       就是 bring-up 的全部成本，它们该和别的 harness 一起住在仓库里，而不是住在某个人的 `/tmp`。
 *
 *       编译期一个开关决定跑什么：`-DNO_KERNEL` 只量填充与退出，`-DONLY_DOT`/`-DONLY_FC` 只留一个
 *       内核，都不给就两个都跑。用 `NO_KERNEL` 那次去减，就是内核的成本——而"两次单跑之和等于合并
 *       那次"正是这次相减合法的检查。
 * @since 0.1.0
 */

#include <stdint.h>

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
    (void (*)(void))0x20040000,
    reset_handler};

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
    /* Semihosting `SYS_EXIT` with `ADP_Stopped_ApplicationExit`; without it the image would spin
     * and the instruction count would never stop growing.
     *
     * semihosting 的 `SYS_EXIT` 配 `ADP_Stopped_ApplicationExit`；没有它镜像会一直转，指令数就永远
     * 停不下来。 */
    register int r0 __asm__("r0") = 0x18;
    register int r1 __asm__("r1") = 0x20026 + (code & 0xff);
    __asm__ volatile("bkpt 0xab" : : "r"(r0), "r"(r1) : "memory");
    for (;;) {
    }
}

#ifndef N_MACS
#define N_MACS 576U /* one MobileNet pointwise window: 3x3 taps x 64 channels */
#endif

static float g_left[N_MACS];
static float g_right[N_MACS];
static float g_out_f[1];
static int8_t g_left_i[N_MACS];
static int8_t g_right_i[N_MACS];
static int32_t g_out_i[1];

void reset_handler(void) {
    const void *in_f[2] = {g_left, g_right};
    void *out_f[1] = {g_out_f};
    const void *in_i[2] = {g_left_i, g_right_i};
    void *out_i[1] = {g_out_i};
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
#if !defined(ONLY_DOT)
    (void)infr_scalar_fc_f32(in_f, out_f, N_MACS, 0);
#endif
#if !defined(ONLY_FC)
    (void)infr_scalar_dot_i8(in_i, out_i, N_MACS, 0);
#endif
#else
    (void)in_f;
    (void)out_f;
    (void)in_i;
    (void)out_i;
#endif

    finish(0);
}
