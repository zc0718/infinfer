// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar fully-connected body: one dot product per call, the reference for the `fc` cell.
 * @brief [zh] 标量全连接体：一次调用一次点积，`fc` 格的正确性定义。
 * @since 0.1.0
 */

/* What this body may see is fixed: two buffers, an element count and a quantization record, never a
 * shape. The record's `channel_count` is the one exception, and it is a **count of rows**, not a
 * shape: one call answers as many output channels as the caller names, with the weights being that
 * many contiguous rows. `0` and `1` mean one row, which is what every caller used before the
 * batching landed, so the reading widens without changing any existing behaviour.
 *
 * Bias and activation are not folded in: they are separate cells the graph layer
 * sequences (relu already exists; add arrives with the first model that needs
 * it). A fused variant would have to duplicate both definitions.
 *
 * 本体只能看到两个缓冲、一个元素个数与一份量化记录、绝无 shape。记录里的 `channel_count` 是唯一的
 * 例外，而它是**行数**、不是 shape：一次调用答多少输出通道由调用者指定，权重就是同样多的连续行。
 * `0` 与 `1` 都表示一行，也就是批处理落地之前所有调用者的用法，所以这个读法是**放宽**而不是改义。
 *
 * 偏置与激活不融合：它们是图层负责排序的独立格子（relu 已有；add 随第一个需要
 * 它的模型一起落地）。融合版本等于把两个定义各复制一份。 */

/* One dot product, and the order it is accumulated in. Split out of the entry point so that the
 * entry can answer several rows from one call (`channel_count > 1`) without a second copy of this
 * body -- the statements below are the ones the reference is defined by, unchanged.
 *
 * 一次点积及其累加次序。从入口里拆出来，好让入口用一次调用答多行（`channel_count > 1`），而不必
 * 把这套语句复制一份——下面这些语句就是参考定义本身，一字未改。
 */
/* Explicit fusion, on the one class of targets where it is both available and
 * wanted: an M-profile core whose FPU has a fused multiply-accumulate.
 *
 * Why explicit and not `-ffp-contract=fast`: the flag would let the compiler
 * fuse *any* expression it likes, on every target, silently -- and then
 * "cross-target bitwise equality" becomes a property of the compiler's default
 * rather than of these kernels (that is the same argument `qa/kat/run_kat.py`
 * writes down when it pins `-ffp-contract=off` for every compiler). Writing
 * `fmaf` here fuses **this** accumulation, in **this** body, and leaves every
 * other tier and every other expression on the two-rounding definition.
 *
 * The cost is real and is recorded as a gap (G-649): on an FPU M-profile target
 * the last bits of an fp32 dot product are no longer the two-rounding answer.
 * The measured benefit is the reason it was taken: 4.60 -> 3.60 instructions
 * per MAC on cortex-m4f (8 `vmul` + 8 `vadd` become 8 `vfma` per eight MACs).
 *
 * It is **opt-in** (`-DINFR_FMA`), and the default is the two-rounding body.
 * That is a correction to G-649, made after the first version of this change
 * turned the hard-float leg of the whole-MobileNetV3 chain red: `k2m` bakes its
 * expectation on the host, so the fused target answered exit 11 (expectation
 * mismatch) on `m4-an386:fpv4` while passing on the soft-float variant. The
 * price of the fusion was mispriced -- it is not "the last bits differ", it is
 * "every whole-model chain that compares bit for bit stops being able to". A
 * build that wants the 3.60 buys exactly that, knowingly (gaps G-650).
 *
 * Targets without a fused MAC -- the soft-float M0/M3 builds, x86-64 SSE2, and
 * every non-M platform -- keep `acc += x * w` unchanged, bit for bit, fused or
 * not.
 *
 * 显式融合，只在一类目标上开：FPU 带融合乘加的 M 档核。
 *
 * 它是**可选**的（`-DINFR_FMA`），默认仍是两次舍入的体。这是对 G-649 的更正：
 * 那一版让整张 MobileNetV3 的硬浮点腿当场变红——`k2m` 的期望在宿主烘焙，融合后
 * 目标端回答 exit 11（期望不符），而 soft 变体照过。所以融合的价钱被估漏了：
 * 不是"末几位不同"，而是"所有逐位对拍的整网链都失去资格"。想要 3.60 的构建，
 * 就要**知情地**买下这一条（gaps G-650）。
 *
 * 为什么用显式 `fmaf` 而不是 `-ffp-contract=fast`：那个开关会让编译器在**每个**
 * 目标上**静默地**熔掉它愿意熔的任何表达式，于是"跨目标逐位相等"就变成编译器
 * 默认值的性质、而不是这些内核的性质（`qa/kat/run_kat.py` 给每个编译器钉
 * `-ffp-contract=off` 时写的正是这条理由）。在这里写 `fmaf` 只熔**这一处**累加、
 * 只在这个体里，其它档位与其它表达式仍留在两次舍入的定义上。
 *
 * 代价是真的，并已记账（G-649）：在带 FPU 的 M 档目标上，fp32 点积的末几位不再
 * 是两次舍入的答案。换来的是实测 4.60 -> 3.60 条/MAC（八次乘加里 8 `vmul` +
 * 8 `vadd` 变成 8 `vfma`）。
 *
 * 没有融合乘加的目标——soft 的 M0/M3、x86-64 SSE2、以及所有非 M 平台——继续用
 * `acc += x * w`，逐位不变。 */
#if defined(INFR_FMA) && defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M') && defined(__ARM_FEATURE_FMA)
#define INFR_SCALAR_F32_ACC(acc, xv, wv) ((acc) = __builtin_fmaf((xv), (wv), (acc)))
#else
#define INFR_SCALAR_F32_ACC(acc, xv, wv) ((acc) += (xv) * (wv))
#endif

static float infr_scalar_dot_f32(const float *x, const float *w, uint32_t element_count) {
    float acc = 0.0F;
    uint32_t i = 0U;

    /* Fixed accumulation order (i ascending): the reference is defined by this
     * order, and every other tier has to reproduce it.
     *
     * The body is unrolled eight wide **without regrouping the sum**: the eight statements are
     * still performed in ascending order into the same accumulator, so every partial sum is the
     * one the one-at-a-time loop produced and the result is bit-identical. What the unrolling buys
     * is the loop test, which is two of the six instructions one MAC costs on a Cortex-M with the
     * FPU on (measured 6.00 instructions per MAC unrolled-by-one, 4.25 eight wide). It cannot buy
     * an `VMLA`: `FP_CONTRACT` is pinned off at the top of this file and fusing the multiply into
     * the accumulate would change the rounding the reference is defined by (gaps G-231).
     *
     * 循环体按八宽展开，**但不重组求和**：八条语句仍按升序累加进同一个累加器，于是每个部分和都是
     * 逐条循环会产生的那一个，结果逐位相同。展开买到的是循环判断——在开了 FPU 的 Cortex-M 上，一个
     * MAC 六条指令里有两条是它（实测逐条 6.00 条/MAC，八宽 **4.25**）。它买不到 `VMLA`：本文件顶部
     * 把 `FP_CONTRACT` 钉成 off，把乘法融进累加会改掉参考定义的那个舍入（gaps G-231）。 */
    for (; i + 8U <= element_count; i += 8U) {
        INFR_SCALAR_F32_ACC(acc, x[i], w[i]);
        INFR_SCALAR_F32_ACC(acc, x[i + 1U], w[i + 1U]);
        INFR_SCALAR_F32_ACC(acc, x[i + 2U], w[i + 2U]);
        INFR_SCALAR_F32_ACC(acc, x[i + 3U], w[i + 3U]);
        INFR_SCALAR_F32_ACC(acc, x[i + 4U], w[i + 4U]);
        INFR_SCALAR_F32_ACC(acc, x[i + 5U], w[i + 5U]);
        INFR_SCALAR_F32_ACC(acc, x[i + 6U], w[i + 6U]);
        INFR_SCALAR_F32_ACC(acc, x[i + 7U], w[i + 7U]);
    }
    for (; i < element_count; ++i) {
        INFR_SCALAR_F32_ACC(acc, x[i], w[i]);
    }
    return acc;
}

/**
 * @brief [en] Dot product of `inputs[0]` and `inputs[1]`; writes exactly one float to `outputs[0]`.
 * @brief [zh] 计算 `inputs[0]` 与 `inputs[1]` 的点积，向 `outputs[0]` 写恰好一个 float。
 * @since 0.1.0
 */
infr_status infr_scalar_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const float *x;
    const float *w;
    float *out;
    uint32_t rows;
    uint32_t r;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Row count travels as `channel_count`, exactly as the int8 body reads it: one call answers as
     * many output channels as the caller asks for, and the weights are that many contiguous rows.
     * `0` and `1` mean the same thing they always did -- one row -- so every existing caller keeps
     * its behaviour, and only a caller that asks for more than one gets a loop.
     *
     * 行数走 `channel_count`，与 int8 体的读法一致：一次调用答多少输出通道由调用者指定，权重就是
     * 同样多的连续行。`0` 与 `1` 的含义与以前完全一样——一行——所以所有现存调用者的行为不变，只有
     * 明确要多于一行时才会循环。*/
    rows = (quant != NULL && quant->channel_count > 1U) ? quant->channel_count : 1U;
    out = (float *)outputs[0];
    x = (const float *)inputs[0];
    w = (const float *)inputs[1];
    if (element_count == 0U) {
        /* An empty inner dimension is a legal zero-length reduction, not an
         * error: the graph layer may hand us a zero-width row while probing. */
        for (r = 0U; r < rows; ++r) {
            out[r] = 0.0F;
        }
        return INFR_OK;
    }
    for (r = 0U; r < rows; ++r) {
        out[r] = infr_scalar_dot_f32(x, w, element_count);
        w += element_count;
    }
    return INFR_OK;
}

/**
 * @brief [en] int8 dot product: `inputs[0] · inputs[1]` in int32, requantized to one int8.
 * @brief [zh] int8 点积：`inputs[0] · inputs[1]` 以 int32 累加，再再量化为一个 int8。
 * @note [en] The reference computes the requantization in double so that the definition is exact
 *            and a faster tier has something unambiguous to match; the accumulator itself stays
 *            int32 because that is the type the graph layer's contract promises.
 * @note [zh] 参考实现用 double 做再量化，使定义精确、更快的档位有明确的对齐目标；累加器本身仍是
 *            int32，因为那是图层契约承诺的类型。
 * @since 0.1.0
 */
infr_status infr_scalar_fc_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant) {
    const int8_t *x;
    const int8_t *w;
    int8_t *out;
    int32_t acc = 0;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind == INFR_QUANT_NONE || !(quant->requant_multiplier > 0.0F)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out = (int8_t *)outputs[0];
    x = (const int8_t *)inputs[0];
    w = (const int8_t *)inputs[1];
    /* Fixed accumulation order (i ascending), same rule as the fp32 body. */
    for (i = 0; i < element_count; ++i) {
        acc += (int32_t)x[i] * (int32_t)w[i];
    }
    /* The tail is the reference's own requantizer, so rounding and saturation have one definition. */
    out[0] = infr_scalar_requantize_i32(acc, quant);
    return INFR_OK;
}

/**
 * @brief [en] int16 dot product: `inputs[0] . inputs[1]` in int64, requantized and saturated to one int16.
 * @brief [zh] int16 点积：`inputs[0] . inputs[1]` 以 int64 累加，再量化并饱和为一个 int16。
 * @note [en] The accumulation type is the whole point of this cell, so it is stated rather than left to
 *            the reader: `32767 * 32767` is about 2^30, so int32 holds one worst-case term, loses
 *            precision on the second and overflows on the **third** (a 512-wide row is ~256x past the
 *            limit). int64 gives 8.6e9 terms of headroom with no saturation logic in the loop, which
 *            is also what lets the DSP tier be exact (`SMLALD` accumulates in 64 bits).
 * @note [zh] 累加类型就是这一格的意义所在，因此写明而不留给读者推断：`32767 * 32767` 约为 2^30，
 *            因此 int32 只能稳稳装下**一项**最坏情况，第二项已丢精度、**第三项就溢出**
 *            （512 宽的行超出上限约 256 倍）。int64 有 8.6e9 项余量、循环里不需要任何饱和逻辑——
 *            这也正是 DSP 档位能做精确的前提（`SMLALD` 以 64 位累加）。
 * @note [en] Requantization is not re-implemented here: `infr_scalar_requantize_i16()` is shared with
 *            the DSP body, so "the tiers agree bit-for-bit" holds by construction, including at the
 *            values where rounding and saturation decide the result.
 * @note [zh] 再量化不在这里重写：`infr_scalar_requantize_i16()` 与 DSP 体共用，因此“两个档位逐位
 *            相同”是构造性的，包括舍入与饱和真正决定结果的那些值。
 * @since 0.1.0
 */
infr_status infr_scalar_fc_i16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const int16_t *x;
    const int16_t *w;
    int16_t *out;
    int64_t acc = 0;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind == INFR_QUANT_NONE || !(quant->requant_multiplier > 0.0F)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out = (int16_t *)outputs[0];
    x = (const int16_t *)inputs[0];
    w = (const int16_t *)inputs[1];
    /* Fixed accumulation order (i ascending), same rule as the fp32 and int8 bodies. */
    for (i = 0; i < element_count; ++i) {
        acc += (int64_t)x[i] * (int64_t)w[i];
    }
    out[0] = infr_scalar_requantize_i16(acc, quant);
    return INFR_OK;
}
