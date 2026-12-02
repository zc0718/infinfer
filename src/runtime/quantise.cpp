// Conan::ImportStart
#include <cmath>
#include <cstdint>

#include <infinfer/runtime/graph.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The requantisation multiplier, resolved the way the reference int8 kernels resolve it.
 * @brief [zh] 再量化乘子，按参考 int8 内核的方式解出来。
 * @since 0.1.0
 */

/* Why this is a transcription rather than "the obvious double formula".
 *
 * A requantisation multiplier is a real number, and two implementations that both "multiply by the
 * ratio and round" are not the same function: one keeps the ratio as a `double` and multiplies the
 * accumulator by it, the other splits it into a Q0.31 integer and a shift and then saturates. On
 * the values a real model produces the two agree almost everywhere and differ by one LSB at the
 * edges -- which is the worst possible outcome for this library, because "almost everywhere" makes
 * a comparison against the reference fail rarely, unreproducibly, and only on the models a user
 * cares about.
 *
 * So the split is written out here exactly as the reference writes it: `frexp` to pull the
 * exponent out, round the mantissa scaled to 2^31, and the two clamps at the ends. The clamps are
 * not defensive padding -- they are part of the function: a ratio small enough that the shift would
 * fall below -31 has to produce `(0, 0)` (every bit shifted out), and one large enough to exceed
 * +30 has to saturate, or the multiply would overflow the int32 the kernels carry.
 *
 * 为什么这是**转写**而不是"显然的那个 double 公式"。
 *
 * 再量化乘子是一个实数，而两个都"乘比率再取整"的实现并不是同一个函数：一个把比率留作 `double`
 * 直接乘累加器，另一个把它拆成 Q0.31 整数与移位、再做饱和。在真实模型产生的数值上两者几乎处处
 * 一致，只在两端差一个 LSB——而这恰恰是本库最不想要的结果："几乎处处"意味与参考的比较**很少**失败、
 * 不可复现，而且只发生在用户真正在意的那几个模型上。
 *
 * 所以这里把拆分原样写出来：`frexp` 取出指数，把尾数按 2^31 取整，两端各一处夹取。夹取不是防御性
 * 的补丁，而是函数的一部分：比率小到移位数低于 -31 时必须产出 `(0, 0)`（所有位都被移出），大到
 * 超过 +30 时必须饱和，否则乘法会溢出内核携带的 int32。
 */

/**
 * @brief [en] Split a requantisation ratio into a Q0.31 multiplier and a right shift.
 * @brief [zh] 把再量化比率拆成 Q0.31 乘子与右移量。
 * @param ratio [en] `(input.scale * filter.scale) / output.scale` in `double`; see the header.
 * @param ratio [zh] `double` 里的 `(input.scale * filter.scale) / output.scale`；见头文件。
 * @param multiplier [en] Receives the Q0.31 multiplier; must not be NULL.
 * @param multiplier [zh] 接收 Q0.31 乘子；不得为 NULL。
 * @param shift [en] Receives the right shift; must not be NULL.
 * @param shift [zh] 接收右移量；不得为 NULL。
 * @since 0.1.0
 */
void infr_quantize_multiplier(double ratio, int32_t* multiplier, int32_t* shift) {
    if (multiplier == nullptr || shift == nullptr) {
        return;
    }
    if (!(ratio > 0.0)) { /* also catches NaN: neither a zero multiplier nor a shift would help */
        *multiplier = 0;
        *shift = 0;
        return;
    }
    int exponent = 0;
    const double mantissa = std::frexp(ratio, &exponent);
    // `std::round` is round-half-away-from-zero, which is what the reference's `TfLiteRound` is.
    // `std::round` 是"半数远离零"，与参考的 `TfLiteRound` 相同。
    int64_t fixed = static_cast<int64_t>(std::round(mantissa * 2147483648.0)); /* 2^31 */
    if (fixed == 2147483648LL) {
        // 2^31 is not representable; halving the mantissa and bumping the exponent keeps the value.
        // 2^31 装不下；把尾数减半、指数加一，值不变。
        fixed /= 2;
        ++exponent;
    }
    if (exponent < -31) {
        exponent = 0;
        fixed = 0;
    }
    if (exponent > 30) {
        exponent = 30;
        fixed = 2147483647LL;
    }
    *multiplier = static_cast<int32_t>(fixed);
    *shift = exponent;
}
