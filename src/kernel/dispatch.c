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
 *            shipping path. The tier is a property of the platform,
 *            so it belongs in one place.
 * @note [zh] 组合算子此前在每个调用点都写死 `INFR_TIER_SCALAR`，于是所有手写向量体
 *            在出货路径上都不可达。档位是平台的属性，只该有一处决定。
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

/* Registration is idempotent -- `infr_kernel_register` answers `INFR_OK` for a row it already
 * holds -- but it is not free: the walk compares every candidate against 83 rows, and the
 * composed operators call `init` on **every entry**. Measured on the 3x3 int8 convolution that
 * is 16,242 instructions per call, 1.1% of the operator, and in a graph it is paid once per
 * layer. Nothing unregisters a row and no row changes body, so the first successful call is the
 * only one that has work to do.
 *
 * Not atomic, and it does not need to be: the registry has never had a lock, and every caller of
 * this function was already required to run on one thread.
 *
 * 注册是幂等的——`infr_kernel_register` 对已有的行直接答 `INFR_OK`——但它不便宜：每一行都要与
 * 83 行逐一比较，而组合算子**每次进函数**都调 `init`。在 3x3 int8 卷积上实测每次调用 16,242
 * 条指令、占算子的 1.1%，而在图里这是**每层一次**。没有任何东西会注销某行、也没有行的体
 * 会变，所以只有第一次成功的调用有活干。
 *
 * 不做原子保护，也不需要：注册表从来没有锁，这个函数的调用方本来就要求单线程。 */
static int g_registry_ready = 0;

/**
 * @brief [en] Register every tier this build has, then prefer the best of them.
 * @brief [zh] 注册本构建拥有的全部档位，然后优先使用其中最好的。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_init(void) {
    if (g_registry_ready != 0) {
        return INFR_OK;
    }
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
    g_registry_ready = 1;
    return INFR_OK;
}

/**
 * @brief [en] Set the tier policy.
 * @brief [zh] 设置档位策略。
 * @since 0.1.0
 * @attacher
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
 * @attacher
 */
infr_tier infr_kernel_tier(void) { return g_tier_policy; }

/**
 * @brief [en] Ask the registry for the vendor row, else the policy's, else the scalar one.
 * @brief [zh] 先要厂商行，再要策略档的行，取不到再要 scalar 的。
 * @since 0.1.0
 * @attacher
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
     * (the same shape as the dead-tier case above). The cost is one extra lookup per node, not per
     * element.
     *
     * 厂商档排在最前，因为它是唯一「构建完整但行可以缺席」的档：
     * `platform_tier()` 从不返回 VENDOR，没有这一步，登记好的厂商行在出货路径上
     * 就是死代码（与上面那一档同形）。代价是每节点多一次查找，不是每元素。 */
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
 * @attacher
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
 * @attacher
 */
int infr_kernel_pairs_windows(void) {
    /* The pair is one call covering two windows through a body that shares its weight loads, so it
     * can only pay where `sdot` exists. Measured on 2026-12-10 by swapping one object at a time
     * (operator, 3x3, C=64): pairing is worth -4.5% on `cortex-a55` (0.3902 -> 0.3726 instructions
     * per MAC) and costs +3.9% on `cortex-a53` (0.7143 -> 0.7425), whose cores have no dot product
     * extension -- there the pair degenerates into two serial windows plus bookkeeping.
     *
     * The earlier -18.2% / -32.7% figures are retracted: they came from a dot object
     * that ignored `pixel_count` and therefore computed one window of each pair, so the number
     * described half the convolution.
     *
     * The rule still answers the **build**, not the core: answering the core would make `can_pair`
     * a run-time value, and a run-time false keeps the general loop shape in the binary -- measured
     * on `cortex-a53`, where gating the pair at run time came out 0.7440 against 0.7425 for pairing
     * on `cortex-a53`. The 3.9% that `cortex-a53` pays is real and is left open: it needs the inner
     * loop specialised on a compile-time window count, not a cheaper decision at the top.
     *
     * 成对是「一次调用覆盖两个窗口、共用权重装载」，所以只在有 `sdot` 的地方可能划算。2026-12-10 逐
     * 对象替换实测（操作符，3×3，C=64）：成对在 `cortex-a55` 上值 **−4.5%**（0.3902 → 0.3726 指令/
     * MAC），在 `cortex-a53` 上倒赔 **+3.9%**（0.7143 → 0.7425）——那颗核没有点积扩展，成对退化成
     * 两个串行窗口再加簿记。
     *
     * 早先的 −18.2% / −32.7% 已作废：它们来自一个不认 `pixel_count` 的旧点积对象，
     * 每次只算一对里的一个窗口，量到的是一半的卷积。
     *
     * 规则仍然只回答**构建**、不回答核：回答核会把 `can_pair` 变成运行期值，而运行期的 false 会把
     * 通用循环形状留在二进制里——在 `cortex-a53` 上实测：运行期门控成对得 **0.7440**，而成对是
     * 0.7425。`cortex-a53` 付的这 3.9% 是真实存在的，暂时**留在台账上**：它需要把内层
     * 循环按**编译期**窗口数特化，而不是在顶端做一个更便宜的判断。 */
#if defined(__aarch64__)
    return 1;
#else
    return 0;
#endif
}
