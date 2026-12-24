// Conan::ImportStart
#pragma once
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/* The fp32 order is part of the contract, so it is pinned in the source rather than in the build:
 * every kernel and every composition accumulates in the order written, never as a fused
 * multiply-add. Clang honours the standard pragma, GCC needs its own spelling, and MSVC does not
 * contract unless asked. Without the pin, Apple clang on arm64 fuses the tail of a dot product and
 * the bitwise comparison against the training reference fails by one ulp; the build
 * files are the template's surface, which is why this cannot be a compile flag here.
 *
 * fp32 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC 不主动融合。没有这个钉子，
 * Apple clang 在 arm64 上会把点积尾部融成 FMA，与训练参考的逐位比较就差一个 ulp；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] Internal contract of the AArch32/AArch64 NEON tier: not public API.
 * @brief [zh] AArch32/AArch64 NEON 档位的内部契约，不是公开 API。
 * @since 0.1.0
 */

/**
 * @brief [en] fp32 dot product using four float lanes and a horizontal tail.
 * @brief [zh] 用四个 float 车道加速的 fp32 点积，末端做一次水平求和。
 * @note [en] Only declared when this translation unit is compiled with `__ARM_NEON`;
 *            `infr_kernel_register_arm_neon()` decides whether the registry sees it.
 * @note [zh] 仅在本编译单元带 `__ARM_NEON` 时存在；是否进入注册表由
 *            `infr_kernel_register_arm_neon()` 决定。
 * @since 0.1.0
 */
infr_status infr_arm_neon_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

/**
 * @brief [en] fp32 relu over four lanes: `x > 0 ? x : 0`, bitwise identical to the reference.
 * @brief [zh] 四车道 fp32 relu：`x > 0 ? x : 0`，与参考实现逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant);

/**
 * @brief [en] fp32 logistic sigmoid over four lanes, from a polynomial `exp`: the tier's one
 *            approximating row, judged at 1e-7 absolute.
 * @brief [zh] 四车道 fp32 logistic sigmoid，`exp` 由多项式给出：本档唯一一条**近似**的行，
 *            按绝对 1e-7 判定。
 * @since 0.1.0
 */
infr_status infr_arm_neon_sigmoid_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

#if defined(__ARM_NEON)
#include <arm_neon.h>

/* ARMv7-A baselines such as armv7hf without `-mfpu=neon-vfpv4` define
 * __ARM_NEON but not __ARM_FEATURE_FMA: their NEON unit has no `vfmaq_f32`.
 * Keep the vector bodies available there by spelling the operation as the
 * legacy `vmla`/`vmlaq` form on those targets; FMA-capable targets still use
 * the single-rounding `vfma` intrinsic.
 *
 * ARMv7-A 基线（例如不带 `-mfpu=neon-vfpv4` 的 armv7hf）会定义 __ARM_NEON
 * 但没有 __ARM_FEATURE_FMA：其 NEON 单元没有 `vfmaq_f32`。在这些目标上改用
 * legacy `vmla`/`vmlaq` 形式以保留向量体；支持 FMA 的目标仍使用单次舍入的
 * `vfma` 内建。 */
#if !defined(__ARM_FEATURE_FMA)
static inline float32x4_t infr_arm_neon_fma_fallback(float32x4_t a, float32x4_t b, float32x4_t c) {
    return vmlaq_f32(a, b, c);
}
#define vfmaq_f32(a, b, c) infr_arm_neon_fma_fallback((a), (b), (c))
#define INFR_ARM_NEON_FMA_INSN(qd, qn, qm) "vmla.f32 " qd ", " qn ", " qm "\n\t"
#else
#define INFR_ARM_NEON_FMA_INSN(qd, qn, qm) "vfma.f32 " qd ", " qn ", " qm "\n\t"
#endif

/**
 * @brief [en] `2^x` on four lanes, the shared core of `exp`, `tanh` and `sigmoid`.
 * @brief [zh] 四车道的 `2^x`，`exp`、`tanh`、`sigmoid` 共用的核。
 * @note [en] Split out because three rows need the same polynomial and a second copy is a second
 *            place for the coefficients to drift. It is `static inline` on purpose: as an external
 *            function it was a real call per four lanes, which measured 12.76 instructions per
 *            element for `exp` against the 7 this file is worth (a55, 2026-12-11). The caller owns
 *            the range: `x` must already be clamped so that `round(x)` lands in [-126, 127], which
 *            is what keeps the exponent field in the normal range.
 * @note [zh] 单独抽出来是因为三行需要同一个多项式，而第二份拷贝就是第二处系数漂移的地方。
 *            这里刻意用 `static inline`：它做成外部函数时每四个车道就是一次真实调用，`exp`
 *            因此实测 12.76 条/元素，而这个文件值 7 条（a55，2026-12-11）。区间由调用者负责：
 *            传进来之前 `x` 必须已被夹到 `round(x)` 落在 [-126, 127]，这正是指数域留在规格化
 *            区的原因。
 * @since 0.1.0
 */
static inline float32x4_t infr_arm_neon_exp2_core(float32x4_t x, float32x4_t k_hi, float32x4_t k_lo) {
    const float32x4_t one = vdupq_n_f32(1.0F);
    /* 2^r on r in [-0.5, 0.5] by its Maclaurin series in (ln2)^k/k!. **Degree nine, not the six the
     * sigmoid row stops at**: six terms leave a truncation error of (ln2)^7/7! * 0.5^7 = 1.2e-7
     * absolute, i.e. **1.98e-7 relative** at r = -0.5 (measured on the host, 2026-12-11) -- and
     * `exp` has no reciprocal to attenuate it the way `sigmoid` does, so six terms put this row
     * at 1.2e-6 relative end to end. Three more terms cost 0.75 instruction per element and take
     * the truncation to (ln2)^10/10! * 0.5^10 = 1.2e-10.
     * 在 r ∈ [-0.5, 0.5] 上用 (ln2)^k/k! 的 Maclaurin 级数算 2^r。**九次而不是 sigmoid 行停在
     * 的六次**：六项的截断误差是 (ln2)^7/7! * 0.5^7 = 1.2e-7 绝对，即 r = -0.5 处
     * **1.98e-7 相对**（2026-12-11 在宿主机上实测）——而 `exp` 没有 `sigmoid` 那样衰减误差的
     * 倒数，所以六项把这一行整体拖到 1.2e-6 相对。再多三项每元素多 0.75 条指令，截断误差降到
     * (ln2)^10/10! * 0.5^10 = 1.2e-10。 */
    const float32x4_t c9 = vdupq_n_f32(9.106921646765584e-07F);
    const float32x4_t c8 = vdupq_n_f32(1.3215486790144309e-06F);
    const float32x4_t c7 = vdupq_n_f32(1.5252733804059841e-05F);
    const float32x4_t c6 = vdupq_n_f32(0.00015403530393381606F);
    const float32x4_t c5 = vdupq_n_f32(0.0013333558146428443F);
    const float32x4_t c4 = vdupq_n_f32(0.009618129107628477F);
    const float32x4_t c3 = vdupq_n_f32(0.05550410866482158F);
    const float32x4_t c2 = vdupq_n_f32(0.2402265069591007F);
    const float32x4_t c1 = vdupq_n_f32(0.6931471805599453F);
    /* Round to nearest even without a rounding instruction: adding 1.5*2^23 rounds the sum to an
     * integer in the low mantissa bits and subtracting the constant back leaves that integer. It
     * is the spelling aarch64 and 32-bit NEON share (32-bit NEON's float-to-int truncates, and
     * `vrndnq_f32` is ARMv8-only). Exact for |y| < 2^22; the callers clamp far below that.
     *
     * 不用取整指令做就近取偶：加 1.5*2^23 让 FPU 把和舍入成低位尾数上的整数，再减回同一常数
     * 就剩那个整数。这是 aarch64 与 32 位 NEON 共有的拼写（后者浮点转整数是截断，而
     * `vrndnq_f32` 只有 ARMv8 有）。|y| < 2^22 时精确，调用者夹得远低于此。 */
    const float32x4_t magic = vdupq_n_f32(12582912.0F);

    /* `y = x * k` rounds twice: once in the product, once in `round`. At |y| ~ 114 (the top of
     * `exp`'s range) one ulp of `y` is 7.6e-6, and that error lands directly in `r`, i.e. as
     * **2.6e-6 relative** in the result -- measured 2026-12-11, thirty times the polynomial's own
     * error. `err` recovers what the product rounded away, and `r` becomes the exact reduced
     * argument to within 1e-9.
     *
     * `y = x * k` 舍入两次：乘积一次、`round` 一次。在 |y| ~ 114（`exp` 范围顶端）一个 ulp
     * 就是 7.6e-6，这个误差直接落进 `r`，也就是结果上的 **2.6e-6 相对误差**——2026-12-11 实测，
     * 是多项式自身误差的三十倍。`err` 把乘积舍掉的那部分找回来，`r` 因此精确到 1e-9。
     */
    const float32x4_t y = vmulq_f32(x, k_hi);
    /* Two corrections, not one. `fma(x, k_hi, -y)` recovers what the **product** rounded away;
     * `x * k_lo` restores the part of the constant that the float `k_hi` dropped. The second one
     * is the bigger of the two and was missing from the first spelling: at x = 88.4 it is
     * `127.5 * 2e-8 * ln2` = **1.7e-6 relative**, which is exactly the error that spelling
     * measured (2026-12-11). A single `log2(e)` constant cannot be more accurate than its own
     * rounding, so the pair is the only way to use it at this range.
     *
     * 两次修正而不是一次。`fma(x, k_hi, -y)` 找回**乘积**舍掉的部分；`x * k_lo` 找回 float
     * `k_hi` 丢掉的那截常数。后者更大，而最初的写法没有它：x = 88.4 处它是
     * `127.5 * 2e-8 * ln2` = **1.7e-6 相对**，正是那种写法实测到的误差（2026-12-11）。
     * 单个 `log2(e)` 常数不可能比它自己的舍入更准，所以在这个范围上只有成对使用才行。 */
    const float32x4_t err = vfmaq_f32(vfmaq_f32(vnegq_f32(y), x, k_hi), x, k_lo);
    const float32x4_t n = vsubq_f32(vaddq_f32(y, magic), magic);
    /* The exponent field tops out at 127, but `exp` is still finite up to `y = 128`. Fold the top
     * half-step into the mantissa instead of saturating: for `y` in (127.5, 128] the reduction
     * keeps `n = 127`, `r` lands in (0.5, 1], and the mantissa is doubled once. Without the fold
     * the clamp had to stop at 88.0 and the row answered `exp(88.0)` for every input up to 88.72 --
     * a factor of two low at the top of the float range.
     *
     * 指数域最大到 127，而 `exp` 在 `y = 128` 处仍然有穷。把顶部那半步折进尾数而不是饱和：
     * `y ∈ (127.5, 128]` 时归约取 `n = 127`、`r` 落到 (0.5, 1]，再把尾数加倍一次。没有这个
     * 折叠，夹取只能停在 88.0，于是 88.0 到 88.72 之间的输入都返回 `exp(88.0)`——在 float 范围
     * 顶端低了一倍。 */
    const float32x4_t n_hi = vminq_f32(n, vdupq_n_f32(127.0F));
    const float32x4_t r_raw = vaddq_f32(vsubq_f32(y, n_hi), err);
    const uint32x4_t fold = vcgtq_f32(r_raw, vdupq_n_f32(0.5F));
    const float32x4_t r = vbslq_f32(fold, vsubq_f32(r_raw, one), r_raw);
    float32x4_t p = c9;
    p = vmlaq_f32(c8, p, r);
    p = vmlaq_f32(c7, p, r);
    p = vmlaq_f32(c6, p, r);
    p = vmlaq_f32(c5, p, r);
    p = vmlaq_f32(c4, p, r);
    p = vmlaq_f32(c3, p, r);
    p = vmlaq_f32(c2, p, r);
    p = vmlaq_f32(c1, p, r);
    p = vmlaq_f32(one, p, r);
    /* 2^n by writing the exponent field: with n in [-126, 127] the biased exponent stays in the
     * normal range and this multiply is exact.
     * 2^n 直接写指数域：n 在 [-126, 127] 内时偏置指数仍规格化，这次乘法是精确的。 */
    /* The folded factor of two is applied in the mantissa, not in the exponent field: `127 + 127`
     * would make the biased exponent 255, which is `+inf`, and the whole top of the float range
     * would answer `inf` (that is exactly what the first spelling of this fold did, measured at
     * x = 88.67). Doubling `p` keeps the field at 254 and lets IEEE rounding decide the one value
     * at the very boundary.
     *
     * 折出来的那个二倍乘在尾数上而不是指数域里：`127 + 127` 会让偏置指数变成 255，那正是
     * `+inf`，整个 float 顶端都答 `inf`（第一次那样写时实测就发生在 x = 88.67）。把 `p` 加倍
     * 则指数域停在 254，边界上唯一那个值交给 IEEE 舍入去决定。 */
    p = vbslq_f32(fold, vaddq_f32(p, p), p);
    const int32x4_t biased = vaddq_s32(vcvtq_s32_f32(n_hi), vdupq_n_s32(127));
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(biased, 23)));
}
#endif /* __ARM_NEON */

infr_status infr_arm_neon_exp_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

infr_status infr_arm_neon_tanh_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant);

infr_status infr_arm_neon_rsqrt_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);

infr_status infr_arm_neon_maximum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

infr_status infr_arm_neon_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

infr_status infr_arm_neon_div_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

infr_status infr_arm_neon_sub_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

infr_status infr_arm_neon_shift_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);

infr_status infr_arm_neon_leaky_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                         const infr_quant *quant);

/**
 * @brief [en] fp32 maximum over four lanes: first occurrence wins, NaN declined, empty refused.
 * @brief [zh] 四车道 fp32 最大值：首次出现者胜、NaN 不被选中、空集拒绝。
 * @since 0.1.0
 */
infr_status infr_arm_neon_max_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

infr_status infr_arm_neon_max_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

/**
 * @brief [en] fp32 elementwise add over four lanes: `y[i] = a[i] + b[i]`, bitwise identical.
 * @brief [zh] 四车道 fp32 逐元素加法：`y[i] = a[i] + b[i]`，逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

/**
 * @brief [en] int8 elementwise add against the row's shared zero point, saturating.
 * @brief [zh] int8 逐元素加法，对着该行共用的零点，两端饱和。
 * @note [en] `vaddl_s8` widens, so only the final narrowing saturates.
 * @note [zh] `vaddl_s8` 加宽，所以只有最后的窄化才饱和。
 * @since 0.1.0
 */
infr_status infr_arm_neon_add_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

/**
 * @brief [en] fp32 elementwise multiply over four lanes: `y[i] = a[i] * b[i]`, bitwise identical.
 * @brief [zh] 四车道 fp32 逐元素乘法：`y[i] = a[i] * b[i]`，逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

/**
 * @brief [en] fp32 broadcast multiply by `inputs[1][0]`, bitwise identical.
 * @brief [zh] 按 `inputs[1][0]` 的 fp32 广播乘法，逐位相同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_scale_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);

/**
 * @brief [en] fp32 sum into one value: four running lanes, then a two-step fold, then a tail.
 * @brief [zh] fp32 求和到单值：四条流水车道、两级折叠、再加标量尾。
 * @note [en] Not bitwise: the reference accumulates in one float, so the grouping differs.
 * @note [zh] 非逐位：参考实现用一个 float 累加，分组不同。
 * @since 0.1.0
 */
infr_status infr_arm_neon_sum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

/**
 * @brief [en] int8 relu: `v > 0 ? v : 0` over one vector block, bitwise identical.
 * @brief [zh] int8 relu：一个向量块上的 `v > 0 ? v : 0`，逐位相同。
 * @note [en] Integer maximum, unlike the fp32 row in this tier (see `relu.c`).
 * @note [zh] 整数取大，与本档位的 fp32 行不同（见 `relu.c`）。
 * @since 0.1.0
 */
infr_status infr_arm_neon_relu_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

/**
 * @brief [en] int8 to fp32 dequantize: integer subtraction then one IEEE multiply, bitwise equal.
 * @brief [zh] int8 到 fp32 反量化：整数减法后一次 IEEE 乘法，逐位相等。
 * @note [en] The quantize direction is deliberately absent: the reference divides and
 *            AArch32 NEON has no IEEE divide, so a reciprocal body would be a different function.
 * @note [zh] 量化方向**故意缺席**：参考实现做除法，而 AArch32 NEON 没有 IEEE 除法，
 *            用倒数写成的体会是另一个函数。
 * @since 0.1.0
 */
infr_status infr_arm_neon_dequantize_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                        const infr_quant *quant);

/**
 * @brief [en] int8 requantisation, bitwise identical to the reference.
 * @brief [zh] int8 再量化，与参考实现逐位相同。
 * @note [en] The cell was `na` while the row was called once per pixel, on the reasoning that a
 *            vector body would have to restate the double-domain rounding. It does not have to --
 *            each primitive has exactly one NEON counterpart -- and the scalar version costs 22.1%
 *            of the convolution's instructions.
 * @note [zh] 这一格曾长期记 `na`，理由是本行改为每像素一次调用后“剩下的只有访存”。但向量体并不需要
 *            重写舍入定义（每个原语恰好有一个 NEON 对应物），而标量体占了卷积 **22.1%** 的指令。
 * @since 0.1.0
 */
infr_status infr_arm_neon_requant_i32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

/**
 * @brief [en] int16 dot product with an int64 accumulator, bitwise identical to the reference.
 * @brief [zh] int64 累加的 int16 点积，与参考实现逐位相同。
 * @note [en] `vmlal_s16` accumulates in int32 and would wrap where the reference does not, so every
 *            product is widened to int64 before the add.
 * @note [zh] `vmlal_s16` 累加进 int32，会在参考实现不回绕的输入上回绕，所以每个乘积在相加前扩到
 *            int64。
 * @since 0.1.0
 */
infr_status infr_arm_neon_fc_i16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

/**
 * @brief [en] int8 dot product with an int32 accumulator, bitwise identical to the reference.
 * @brief [zh] int32 累加的 int8 点积，与参考实现逐位相同。
 * @note [en] No dot-product instruction is needed: `vmull_s8` + `vpadalq_s16` reach the same exact
 *            integer sum on both AArch32 and AArch64, so unlike `quantize` this cell can be claimed
 *            for the whole tier.
 * @note [zh] 不需要点积指令：`vmull_s8` + `vpadalq_s16` 在 AArch32 与 AArch64 上都能得到同一个
 *            精确整数和，所以与 `quantize` 不同，这一格可以按整个档位声称。
 * @since 0.1.0
 */
infr_status infr_arm_neon_fc_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] int8 dot product into an int32 accumulator; `quant` is ignored (NULL is legal).
 * @brief [zh] int8 点积写进 int32 累加器；`quant` 被忽略（NULL 合法）。
 * @since 0.1.0
 */
infr_status infr_arm_neon_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

infr_status infr_arm_neon_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant);
infr_status infr_arm_neon_add_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);
infr_status infr_arm_neon_mul_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);
infr_status infr_arm_neon_scale_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);
infr_status infr_arm_neon_max_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);
infr_status infr_arm_neon_sum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);
infr_status infr_arm_neon_fc_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_arm_neon_sub_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
