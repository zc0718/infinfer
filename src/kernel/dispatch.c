// Conan::ImportStart
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_contract
 * @file
 * @brief [en] Tier selection: one place decides which tier the operators ask for.
 * @brief [zh] 档位选择：由这一处决定组合算子向注册表要哪一档。
 * @note [en] The composed operators used to name `INFR_TIER_SCALAR` at every call
 *            site, which made every hand-written vector body unreachable from the
 *            shipping path (gaps G-122). The tier is a property of the platform,
 *            so it belongs in one place.
 * @note [zh] 组合算子此前在每个调用点都写死 `INFR_TIER_SCALAR`，于是所有手写向量体
 *            在出货路径上都不可达（gaps G-122）。档位是平台的属性，只该有一处决定。
 * @since 0.1.0
 */

/*
 * The default tier is chosen by the same guard its bodies use, not by a CPU
 * probe. Every tier is covered by the baseline that compiles it: SSE2 is the
 * x86-64 baseline, NEON is the ARMv8-A baseline, `-mcpu=cortex-m4` implies DSP,
 * and RISC-V defines `__riscv_vector` only when V is asked for. So "the guard is
 * on" and "the bodies are in" are the same fact, and a build that turns the ISA
 * off registers no row and falls back per cell.
 *
 * 默认档用的是它自己那套守卫，而不是 CPU 探测。每一档都被编译它的基线覆盖：
 * SSE2 是 x86-64 基线、NEON 是 ARMv8-A 基线、`-mcpu=cortex-m4` 蕴含 DSP、
 * RISC-V 只有显式要求 V 才定义 `__riscv_vector`。所以「守卫开着」与「体在库里」
 * 是同一件事，关掉该 ISA 的构建登记不到行，就按格回退。
 */
static infr_tier platform_tier(void) {
#if defined(__SSE2__)
    return INFR_TIER_X86;
#elif defined(__ARM_NEON)
    return INFR_TIER_ARM_NEON;
#elif defined(__ARM_FEATURE_DSP)
    return INFR_TIER_ARM_M;
#elif defined(__riscv_vector)
    return INFR_TIER_RVV;
#else
    return INFR_TIER_SCALAR;
#endif
}

/*
 * The policy starts at the reference tier, not at the platform tier: a consumer
 * that registers only the scalar rows must keep getting the reference, and the
 * KAT images depend on that for their bit-exact goldens.
 *
 * 策略初值是参考档，不是平台档：只注册 scalar 行的消费者必须继续拿到参考实现，
 * KAT 镜像的逐位 golden 依赖这一点。
 */
static infr_tier g_tier_policy = INFR_TIER_SCALAR;

/*
 * Set by the first `infr_kernel_set_tier`; from then on `infr_kernel_init` stops
 * applying the platform default. Without this an operator calling `init` on
 * every entry would undo a consumer's decision, and the KAT images, which pin
 * the reference tier, would change tier on their first operator call.
 *
 * 第一次 `infr_kernel_set_tier` 之后置位；此后 `infr_kernel_init` 不再套用平台
 * 默认。否则每个入口都调 `init` 的算子会撤销消费者的决定，而钉住参考档的 KAT
 * 镜像会在第一次调算子时换档。
 */
static int g_tier_explicit = 0;

/**
 * @brief [en] Register every tier this build has, then prefer the best of them.
 * @brief [zh] 注册本构建拥有的全部档位，然后优先使用其中最好的。
 * @since 0.1.0
 */
infr_status infr_kernel_init(void) {
    /* Every register_* is a no-op returning INFR_OK when its ISA guard is off,
     * so the six calls are unconditional and the registry stays the only thing
     * that knows which rows exist.
     *
     * 每个 register_* 在自身 ISA 守卫关闭时都是返回 INFR_OK 的空操作，所以五次
     * 调用无条件写出，而「哪些行存在」仍然只有注册表知道。 */
    const infr_status statuses[] = {
        infr_kernel_register_scalar(), infr_kernel_register_x86(), infr_kernel_register_arm_neon(),
        infr_kernel_register_arm_m(),  infr_kernel_register_rvv(), infr_kernel_register_vendor(),
    };
    const uint32_t count = (uint32_t)(sizeof(statuses) / sizeof(statuses[0]));
    for (uint32_t index = 0U; index < count; ++index) {
        if (statuses[index] != INFR_OK) {
            return statuses[index];
        }
    }
    if (g_tier_explicit == 0) {
        g_tier_policy = platform_tier();
    }
    return INFR_OK;
}

/**
 * @brief [en] Set the tier policy.
 * @brief [zh] 设置档位策略。
 * @since 0.1.0
 */
infr_status infr_kernel_set_tier(infr_tier tier) {
    /* The enum is the range: `INFR_TIER_VENDOR` is the last member today, so a
     * value past it is a caller bug, not a tier this build lacks.
     *
     * 枚举本身就是范围：今天是 `INFR_TIER_VENDOR` 收尾，越过它的值属于调用方
     * 的错误，而不是本构建缺少的档位。 */
    if ((uint32_t)tier > (uint32_t)INFR_TIER_VENDOR) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    g_tier_policy = tier;
    g_tier_explicit = 1;
    return INFR_OK;
}

/**
 * @brief [en] Report the tier policy in force.
 * @brief [zh] 报告当前生效的档位策略。
 * @since 0.1.0
 */
infr_tier infr_kernel_tier(void) { return g_tier_policy; }

/**
 * @brief [en] Ask the registry for the vendor row, else the policy's, else the scalar one.
 * @brief [zh] 先要厂商行，再要策略档的行，取不到再要 scalar 的。
 * @since 0.1.0
 */
const infr_kernel_desc *infr_kernel_find_best(const char *name, infr_dtype dtype, infr_quant_kind quant) {
    if (name == NULL) {
        return NULL;
    }
    /* An **explicit** reference pin is the whole chain: KAT images and parity harnesses
     * call `set_tier(INFR_TIER_SCALAR)` precisely to keep the goldens bit-exact, and a
     * vendor body appearing underneath would change the numbers they pinned. The pin is
     * the explicit call, not the value -- a platform whose default *is* scalar (Cortex-M3
     * has no DSP extension, so `platform_tier()` answers SCALAR) must still reach the
     * vendor rows, otherwise the shipping path on those parts would be the reference.
     *
     * **显式**钉住参考实现就是整条链：KAT 镜像与 parity 骨架调
     * `set_tier(INFR_TIER_SCALAR)` 正是为了让 golden 逐位不变，底下突然冒出一个厂商体会
     * 改掉它们钉住的数。看的是「显式调用」而不是「值是 scalar」——默认档就是 scalar 的平
     * 台（Cortex-M3 没有 DSP 扩展，`platform_tier()` 回答 SCALAR）必须照样能走到厂商行，
     * 否则这些片子上的出货路径就是参考实现。 */
    if (g_tier_policy == INFR_TIER_SCALAR && g_tier_explicit != 0) {
        return infr_kernel_find(name, dtype, quant, INFR_TIER_SCALAR);
    }
    /* Vendor first because it is the only tier whose rows can be absent while the
     * build is otherwise complete: `platform_tier()` never returns VENDOR, so
     * without this step a registered vendor row is dead code on the shipping path
     * (the same shape as G-122). The cost is one extra lookup per node, not per
     * element.
     *
     * 厂商档排在最前，因为它是唯一「构建完整但行可以缺席」的档：
     * `platform_tier()` 从不返回 VENDOR，没有这一步，登记好的厂商行在出货路径上
     * 就是死代码（与 G-122 同形）。代价是每节点多一次查找，不是每元素。 */
    const infr_kernel_desc *vendor = infr_kernel_find(name, dtype, quant, INFR_TIER_VENDOR);
    if (vendor != NULL) {
        return vendor;
    }
    if (g_tier_policy != INFR_TIER_VENDOR) {
        const infr_kernel_desc *preferred = infr_kernel_find(name, dtype, quant, g_tier_policy);
        if (preferred != NULL) {
            return preferred;
        }
    }
    return infr_kernel_find(name, dtype, quant, INFR_TIER_SCALAR);
}

/**
 * @brief [en] Ask whether this build carries one cell at one tier.
 * @brief [zh] 查询本构建在某一档上是否承载某一格。
 * @since 0.1.0
 */
int infr_kernel_has(const char *name, infr_dtype dtype, infr_quant_kind quant, infr_tier tier) {
    /* Four answers -- present, absent, NULL name, unknown name -- and the caller's
     * next step is the same for the last three, so they are one value. Nothing is
     * registered with a NULL body, so "a row was found" already means "callable".
     *
     * 四种答复——有、没有、名字为 NULL、名字未知——后三种调用方的下一步相同，
     * 所以合成一个值。NULL 实现永不入库，所以「查到了行」本身就等于「可以调」。 */
    return infr_kernel_find(name, dtype, quant, tier) != NULL ? 1 : 0;
}

/**
 * @brief [en] Whether a dot call should cover a pair of windows on this build.
 * @brief [zh] 本构建里，一次点积调用是否应当覆盖一对窗口。
 * @since 0.1.0
 */
int infr_kernel_pairs_windows(void) {
    /* One rule, one reason: the pair doubles the window and accumulator buffers, and AArch32 NEON
     * has sixteen vector registers against AArch64's thirty-two. Measured on 2026-12-09: -18.2%
     * (a55) and -32.7% (a53) when pairing, +4.4% on a7 where the doubles spill.
     *
     * 一条规则、一个理由：成对会把窗口与累加器缓冲加倍，而 AArch32 NEON 只有十六个向量寄存器、
     * AArch64 有三十两个。2026-12-09 实测：成对在 a55 值 −18.2%、a53 值 −32.7%，而 a7 上加倍后
     * 溢出、倒赔 +4.4%。 */
#if defined(__aarch64__)
    return 1;
#else
    return 0;
#endif
}
