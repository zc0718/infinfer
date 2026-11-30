// Conan::ImportStart
/* `-std=c11` hides POSIX by default, and `clock_gettime` is POSIX: asking for it explicitly is the
 * portable spelling, and it keeps the file compiling under a strict `-std=c11` without `-pedantic`
 * complaining about the feature macro.
 *
 * `-std=c11` 默认隐藏 POSIX，而 `clock_gettime` 是 POSIX：显式声明它才是可移植的写法，也让本文件在
 * 严格的 `-std=c11` 下编得过。
 */
#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @brief [en] Time each kernel at each tier the build registers, and print the result as JSON.
 * @brief [zh] 把每个内核在每种已注册档位上的耗时量出来，以 JSON 打印。
 * @note [en] This is the *comparative* half of the performance claim: a tier exists to be faster
 *            than the scalar row, so the number that matters is the ratio, measured in one process
 *            on one machine with the same data. Absolute ns are reported too, because a ratio with
 *            no absolute behind it cannot be checked against anything.
 * @note [zh] 这是性能主张里**可比**的那一半：一个档位存在的意义就是比 scalar 行快，所以真正重要的
 *            数字是在同一进程、同一台机器、同一份数据上量出来的比值。绝对 ns 也一并报出，因为没有
 *            绝对值的比值无法与任何东西核对。
 * @note [en] What this cannot answer is the plan's vendor criterion (≥70% of CMSIS-NN / XNNPACK on
 *            their own hardware). That needs the vendor library on the same silicon, and this
 *            harness says so instead of pretending a ratio to itself is a ratio to them.
 * @note [zh] 它回答不了计划里的厂商判据（在对方硬件上达到其 70%）：那需要同一块硅上的厂商库。本
 *            工具对此只如实说明，不拿"与自己的比值"冒充"与他们的比值"。
 * @since 0.2.0
 */

#define MAX_TIERS 8

typedef struct tier_name {
    const char *name;
    infr_tier tier;
} tier_name;

static const tier_name TIERS[] = {
    {"scalar", INFR_TIER_SCALAR}, {"autovec", INFR_TIER_AUTOVEC}, {"x86", INFR_TIER_X86},
    {"arm_neon", INFR_TIER_ARM_NEON}, {"arm_m", INFR_TIER_ARM_M}, {"rvv", INFR_TIER_RVV},
    {"vendor", INFR_TIER_VENDOR},
};

typedef struct bench_case {
    const char *kernel;
    uint32_t count;  /* elements the kernel processes in one call */
    uint32_t rows;   /* `fc` only: output rows; 0 for the element-wise cases */
    uint32_t inner;  /* `fc`/`dot` only: reduction length */
} bench_case;

/* Sizes chosen to be realistic for the MCU claim rather than flattering: a 256→64 `fc` is one layer
 * of a tiny MLP, and 4096 elements is a 64×64 map. A 4-element kernel would measure call overhead.
 *
 * 尺寸按 MCU 主张的实际情况取，而不是取好看的：256→64 的 `fc` 是一个小 MLP 的一层，4096 个元素
 * 是 64×64 的特征图。四个元素的规模量到的会是调用开销。
 */
/* `dot` is deliberately absent: the matrix declares it only as int8/per-tensor, so asking for an
 * fp32 row would print nothing at any tier and the reader would conclude the tier is missing rather
 * than the row. An fp32 `dot` is `fc` with one output row, which `fc` already measures.
 *
 * 刻意没有 `dot`：矩阵里它只有 int8/逐张量一行，问 fp32 会在每一档都印不出东西，而读者会以为是
 * 档位缺了而不是这一行缺了。fp32 的 `dot` 就是只有一行输出的 `fc`，而 `fc` 已经量了。
 */
static const bench_case CASES[] = {
    {"fc", 256U * 64U, 64U, 256U}, {"add", 4096U, 0U, 0U},
    {"mul", 4096U, 0U, 0U},        {"relu", 4096U, 0U, 0U},
    {"scale", 4096U, 0U, 0U},      {"max", 4096U, 0U, 0U},
    {"sum", 4096U, 0U, 0U},
};

#define MAX_ELEMS 16384U

static float g_a[MAX_ELEMS];
static float g_b[MAX_ELEMS];
static float g_out[MAX_ELEMS];

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0U;
    }
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

/* Best of `runs`, each of `iters` calls: the minimum is the least noisy estimator available without
 * pinning the CPU, and it answers "how fast can this go" rather than "how often did the scheduler
 * interrupt".
 *
 * 取 `runs` 轮、每轮 `iters` 次里的最小值：在不绑定 CPU 的前提下，最小值是噪声最小的估计，而且
 * 回答的是"这个能多快"，而不是"调度器打断了几次"。
 */
static double time_kernel(const infr_kernel_desc *desc, const bench_case *item, uint32_t iters, uint32_t runs) {
    const void *inputs[2] = {g_a, g_b};
    void *outputs[1] = {g_out};
    uint64_t best = UINT64_MAX;
    uint32_t run = 0U;
    uint32_t i = 0U;
    for (run = 0U; run < runs; ++run) {
        const uint64_t start = now_ns();
        for (i = 0U; i < iters; ++i) {
            (void)desc->fn(inputs, outputs, item->count, NULL);
        }
        const uint64_t spent = now_ns() - start;
        if (spent != 0U && spent < best) {
            best = spent;
        }
    }
    return best == UINT64_MAX ? 0.0 : (double)best / (double)iters;
}

/* One row of the JSON: `{"kernel":..., "tier":..., "ns":..., "ns_per_elem":...}`.
 *
 * JSON 的一行：`{"kernel":..., "tier":..., "ns":..., "ns_per_elem":...}`。
 */
static void emit_row(const char *kernel, const char *tier, double ns, uint32_t count) {
    printf("{\"kernel\": \"%s\", \"tier\": \"%s\", \"ns\": %.2f, \"ns_per_elem\": %.4f}",
           kernel, tier, ns, count == 0U ? 0.0 : ns / (double)count);
}

int main(void) {
    uint32_t index = 0U;
    int printed = 0;

    for (index = 0U; index < MAX_ELEMS; ++index) {
        g_a[index] = (float)((index % 17U) - 8U) * 0.125F;
        g_b[index] = (float)((index % 13U) - 6U) * 0.0625F;
        g_out[index] = 0.0F;
    }
    if (infr_kernel_init() != INFR_OK) {
        return 2;
    }
    /* Every tier the build carries, registered once, so `find_best` can be asked what it would give
     * under a policy instead of this harness guessing at names.
     *
     * 构建带的每一档都注册一次，好让 `find_best` 按策略回答它会给什么，而不是让本工具去猜名字。 */
    (void)infr_kernel_register_scalar();
    (void)infr_kernel_register_x86();
    (void)infr_kernel_register_arm_neon();
    (void)infr_kernel_register_arm_m();
    (void)infr_kernel_register_rvv();
    (void)infr_kernel_register_vendor();

    printf("{\"cases\": [\n");
    for (index = 0U; index < (uint32_t)(sizeof CASES / sizeof CASES[0]); ++index) {
        const bench_case *item = &CASES[index];
        uint32_t t = 0U;
        int scalar_printed = 0;
        for (t = 0U; t < (uint32_t)(sizeof TIERS / sizeof TIERS[0]); ++t) {
            const infr_kernel_desc *desc;
            double ns;
            uint32_t iters;
            if (infr_kernel_set_tier(TIERS[t].tier) != INFR_OK) {
                continue;
            }
            desc = infr_kernel_find_best(item->kernel, INFR_DTYPE_F32, INFR_QUANT_NONE);
            /* `find_best` falls back to scalar when the tier has no row for this kernel, so the
             * *reported* tier is the row's own, not the one that was asked for -- otherwise every
             * missing row would look like a slow implementation of the tier.
             *
             * 某档没有这一格时 `find_best` 会退到 scalar，所以报出来的档位取**行自己**的，而不是
             * 刚才请求的那个；否则每个缺失的格都会看起来像"该档实现很慢"。 */
            if (desc == NULL || desc->tier != TIERS[t].tier) {
                continue;
            }
            iters = item->count >= 4096U ? 64U : 256U;
            ns = time_kernel(desc, item, iters, 7U);
            if (ns <= 0.0) {
                continue;
            }
            if (printed != 0) {
                printf(",\n");
            }
            emit_row(item->kernel, TIERS[t].name, ns, item->count);
            printed = 1;
            scalar_printed |= (TIERS[t].tier == INFR_TIER_SCALAR) ? 1 : 0;
        }
        (void)scalar_printed;
    }
    printf("\n]}\n");
    (void)infr_kernel_set_tier(INFR_TIER_SCALAR);
    return 0;
}
