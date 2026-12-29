// Conan::ImportStart
#include "scalar_internal.h"

#include <math.h>

/* The fp32 order is part of the contract, so it is pinned in the source rather than in the build:
 * every kernel and every composition accumulates in the order written, never as a fused
 * multiply-add. Clang honours the standard pragma, GCC needs its own spelling, and MSVC does not
 * contract unless asked. Without the pin, Apple clang on arm64 fuses the tail of a dot product and
 * the bitwise comparison against the training reference fails by one ulp (gaps G-231); the build
 * files are the template's surface, which is why this cannot be a compile flag here.
 *
 * fp32 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC 不主动融合。没有这个钉子，
 * Apple clang 在 arm64 上会把点积尾部融成 FMA，与训练参考的逐位比较就差一个 ulp（gaps G-231）；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar quantize/dequantize: the reference definition of
 * correctness.
 * @brief [zh] 标量量化/反量化：正确性的参考定义。
 * @since 0.1.0
 */

/* Semantics pinned by the contract:
 *   quantize:   q = round(x / scale) + zero_point, clamped to the int8 range
 *   dequantize: x = (q - zero_point) * scale
 * Rounding is half away from zero; a request with INFR_QUANT_NONE or a
 * non-positive scale is rejected instead of writing garbage.
 *
 * For per-channel tensors the graph layer resolves the channel's parameters
 * into `scale`/`zero_point` and calls these once per slice.
 *
 * 语义由契约钉死：量化 `q = round(x/scale) + zero_point` 并截断到 int8 范围；
 * 反量化 `x = (q - zero_point) * scale`。舍入为“半远离零”；声明 INFR_QUANT_NONE
 * 或 scale 非正时直接拒绝，而不是写入垃圾值。逐通道张量由图层把该通道的参数
 * 解析到 `scale`/`zero_point` 后逐片调用。 */

static int quant_args_ok(const infr_quant *quant) {
    if (quant == NULL) {
        return 0;
    }
    if (quant->kind == INFR_QUANT_NONE) {
        return 0;
    }
    /* A NaN scale fails this comparison too, which is the intent. */
    if (!(quant->scale > 0.0F)) {
        return 0;
    }
    return 1;
}

/**
 * @brief [en] Clamp an int32 to the int8 range, saturating at both ends.
 * @brief [zh] 把 int32 截断到 int8 范围，两端饱和。
 * @since 0.1.0
 */
int8_t infr_scalar_clamp_i8(int32_t value) {
    if (value < -128) {
        return (int8_t)-128;
    }
    if (value > 127) {
        return (int8_t)127;
    }
    return (int8_t)value;
}

/**
 * @brief [en] Turn an int64 dot-product accumulator into one int16: multiply by
 * the resolved multiplier, add the zero point, round half away from zero,
 * saturate.
 * @brief [zh] 把 int64 点积累加器变成一个 int16：乘已解析乘子、加 zero
 * point、半远离零舍入、饱和。
 * @note [en] One definition for both int16 tiers on purpose: the DSP body calls
 * this too, so the two cannot drift into "bit-identical except on the value
 * that rounds at a boundary".
 * @note [zh] 两个 int16 档位共用这一处定义是刻意的：DSP
 * 体也调它，两者就不可能漂移成 “除了边界舍入那个值之外逐位相同”。
 * @note [en] Saturation happens in the double domain *before* the conversion,
 * unlike the int8 tail: an int64 accumulator times any multiplier can exceed
 * every integer type, and a float-to-int conversion of an out-of-range value is
 * undefined behaviour, not a clamp.
 * @note [zh] 与 int8 尾部不同，饱和在 double 域内、**转换之前**完成：int64
 * 累加器乘任何乘子都
 *            可能超出所有整数类型，而越界的浮点→整数转换是未定义行为，不会自己截断。
 * @since 0.1.0
 */
int16_t infr_scalar_requantize_i16(int64_t acc, const infr_quant *quant) {
    double scaled = ((double)acc * (double)quant->requant_multiplier) + (double)quant->zero_point;
    if (scaled <= (double)INT16_MIN) {
        return (int16_t)INT16_MIN;
    }
    if (scaled >= (double)INT16_MAX) {
        return (int16_t)INT16_MAX;
    }
    return (int16_t)(scaled >= 0.0 ? scaled + 0.5 : scaled - 0.5);
}

/**
 * @brief [en] Quantize `n` floats to int8 with the given per-tensor parameters.
 * @brief [zh] 用给定逐张量参数把 `n` 个 float 量化为 int8。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_quantize_i8(const float *in, int8_t *out, uint32_t n, const infr_quant *quant) {
    uint32_t i;
    if (in == NULL || out == NULL || !quant_args_ok(quant)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        float scaled = in[i] / quant->scale + (float)quant->zero_point;
        int32_t rounded = (int32_t)(scaled >= 0.0F ? scaled + 0.5F : scaled - 0.5F);
        out[i] = infr_scalar_clamp_i8(rounded);
    }
    return INFR_OK;
}

/**
 * @brief [en] Dequantize `n` int8 values back to float with the given
 * per-tensor parameters.
 * @brief [zh] 用给定逐张量参数把 `n` 个 int8 反量化回 float。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_dequantize_i8(const int8_t *in, float *out, uint32_t n, const infr_quant *quant) {
    uint32_t i;
    if (in == NULL || out == NULL || !quant_args_ok(quant)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        out[i] = (float)((int32_t)in[i] - quant->zero_point) * quant->scale;
    }
    return INFR_OK;
}

/* Registry-shaped adapters. The public pair above takes typed pointers because
 * that is what a caller wants; the registry ABI is pointer arrays because that
 * is what every other body speaks. Keeping both means neither side has to lie
 * about its shape, and the arithmetic still lives in exactly one place.
 *
 * 注册表形状的适配层。上面的公开函数用类型化指针（调用者想要的就是这个），而注册表
 * ABI
 * 用指针数组（其它所有体都是这个形状）。两者并存让两侧都不必伪装自己的形状，
 * 而算术仍然只有一处。
 */

/**
 * @brief [en] Registry-shaped quantize: reads `inputs[0]` as floats, writes
 * `outputs[0]` as int8.
 * @brief [zh] 注册表形状的量化：`inputs[0]` 按 float 读，`outputs[0]` 按 int8
 * 写。
 * @since 0.1.0
 */
infr_status infr_scalar_quantize_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                     const infr_quant *quant) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_quantize_i8((const float *)inputs[0], (int8_t *)outputs[0], element_count, quant);
}

infr_status infr_scalar_dequantize_i4_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                         const infr_quant *quant) {
    /* The operand is an **int8 slot**, so it is read as int8 first -- that is what the suffix promises
     * and what the gate that watches these bodies checks. The bytes inside it are packing, not
     * arithmetic: two unsigned nibbles per byte, which is why the kernel takes them as `uint8_t`.
     * Reading the slot as `float` would be the copy-and-rename mistake this rule exists to catch; a
     * payload of bytes is not one.
     *
     * 操作数是**int8 槽**，所以先按 int8 读——这是后缀承诺的事，也是守着这些体的门禁所查的。它内部的
     * 字节是打包而不是算术：一个字节两个无符号半字节，这正是内核按 `uint8_t` 收取的原因。把这个槽
     * 按 `float` 读才是这条规则要抓的"抄一份改后缀"；一串打包字节不是。
     */
    const int8_t *packed;
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    packed = (const int8_t *)inputs[0];
    return infr_dequantize_i4((const uint8_t *)(const void *)packed, (float *)outputs[0], element_count, quant);
}

infr_status scalar_dequantize_i4_v2(const infr_kernel_params *params, const void *const *inputs, void *const *outputs,
                                    uint32_t element_count, const infr_quant *quant) {
    if (params == NULL || params->bytes == NULL || params->size < sizeof(infr_group_size_params) ||
        params->abi_version != INFR_KERNEL_PARAMS_ABI_VERSION || inputs == NULL || outputs == NULL ||
        inputs[0] == NULL || outputs[0] == NULL || quant == NULL || quant->kind != INFR_QUANT_PER_GROUP ||
        quant->channel_scales == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_group_size_params *group = (const infr_group_size_params *)params->bytes;
    return scalar_dequantize_i4_group((const uint8_t *)inputs[0], (float *)outputs[0], element_count,
                                      quant->channel_scales, group->group_size);
}

/**
 * @brief [en] Registry-shaped dequantize: reads `inputs[0]` as int8, writes
 * `outputs[0]` as floats.
 * @brief [zh] 注册表形状的反量化：`inputs[0]` 按 int8 读，`outputs[0]` 按 float
 * 写。
 * @since 0.1.0
 */
infr_status infr_scalar_dequantize_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_dequantize_i8((const int8_t *)inputs[0], (float *)outputs[0], element_count, quant);
}

/* The fixed-point tail of the reference kernels, transcribed rather than re-derived.
 *
 * Two primitives, because the reference splits it that way and the split is what makes the
 * rounding auditable: a high multiply that returns `round(a * b / 2^31)` from a 64-bit product,
 * and a right shift that rounds the same way. The nudge in the first is asymmetric on purpose
 * (`+2^30` for a non-negative product, `1 - 2^30` for a negative one) -- that asymmetry is exactly
 * "round half away from zero" once the division truncates towards zero, which is why it cannot be
 * replaced by an arithmetic shift plus one constant.
 *
 * 参考内核的定点尾部，转写而不是重新推导。两个原语，因为参考就是这么切的，而这么切才能让
 * 舍入可审计：一个高位乘把 64 位乘积变回 `round(a * b / 2^31)`，一个右移用同样的规则舍入。
 * 第一个里的偏移量刻意不对称（非负乘积 `+2^30`，负乘积 `1 - 2^30`）——除法向零截断时，正是
 * 这个不对称等于“半远离零”，所以它不能被换成“算术右移加一个常数”。 */

static int32_t high_mul_q31(int32_t a, int32_t b) {
    const int64_t product = (int64_t)a * (int64_t)b;
    const int64_t nudge = product >= 0 ? (int64_t)(1 << 30) : (int64_t)(1 - (1 << 30));
    const int64_t shifted = (product + nudge) / (int64_t)((int64_t)1 << 31);
    if (shifted > (int64_t)INT32_MAX) {
        return INT32_MAX;
    }
    if (shifted < (int64_t)INT32_MIN) {
        return INT32_MIN;
    }
    return (int32_t)shifted;
}

/* Shifts right by `exponent` (0..31) with the same half-away-from-zero rounding. The threshold is
 * raised by one for negative `x` because `x >> exponent` floors rather than truncates. */
static int32_t round_shift_right(int32_t x, int exponent) {
    int32_t mask;
    int32_t remainder;
    int32_t threshold;
    if (exponent <= 0) {
        return x;
    }
    mask = (int32_t)(((int64_t)1 << exponent) - 1);
    remainder = x & mask;
    threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

/* `MultiplyByQuantizedMultiplier`: the positive-shift case multiplies *before* the high multiply,
 * so a ratio above one keeps its precision instead of being shifted after the rounding. The
 * left-shifted operand is computed in int64 and saturated: the reference relies on int32 wrap
 * there, which only a ratio above 2^30 could reach. */
static int32_t multiply_by_q31(int32_t x, int32_t multiplier, int shift) {
    const int left = shift > 0 ? shift : 0;
    const int right = shift > 0 ? 0 : -shift;
    int32_t pre_shifted = x;
    if (left > 0) {
        const int64_t wide = (int64_t)x * ((int64_t)1 << left);
        if (wide > (int64_t)INT32_MAX) {
            pre_shifted = INT32_MAX;
        } else if (wide < (int64_t)INT32_MIN) {
            pre_shifted = INT32_MIN;
        } else {
            pre_shifted = (int32_t)wide;
        }
    }
    return round_shift_right(high_mul_q31(pre_shifted, multiplier), right);
}

/**
 * @brief [en] Split a requantisation ratio into a Q0.31 multiplier and a shift.
 * @brief [zh] 把一个再量化比率拆成 Q0.31 乘子与移位。
 * @note [en] A transcription of the reference `QuantizeMultiplier`, clamps
 * included. The two clamps are the part a "just multiply by the ratio"
 * implementation does not have: a shift below -31 means the ratio is below
 * 2^-31 and cannot be represented at all, and a shift above 30 would overflow
 * the Q0.31 multiplier on use.
 * @note [zh] 参考实现 `QuantizeMultiplier` 的转写，连夹取一起。这两处夹取正是
 * “直接乘比率”那种写法没有的部分：指数低于 -31 意味着比率小于 2^-31、根本无法
 *            表示；高于 30 则在用的时候会溢出 Q0.31 乘子。
 * @note [en] A non-positive ratio and a NaN both resolve to `(0, 0)`: the pair
 * has no representation for "requantise to nothing", and a multiplier that
 *             silently zeroes an output is worse than a loud refusal downstream.
 * @note [zh] 非正比率与 NaN 都解成 `(0, 0)`：这对数无法表示“什么都不再量化”，\n *            而一个静默把输出清零的乘子，比下游一次响亮的拒绝更糟。
 * @since 0.1.0
 * @attacher
 */
void infr_quantize_multiplier(double ratio, int32_t *multiplier, int32_t *shift) {
    int exponent = 0;
    double mantissa;
    int64_t quantized;

    if (multiplier == NULL || shift == NULL) {
        return;
    }
    *multiplier = 0;
    *shift = 0;
    /* NaN fails the `>` comparison too, which is the intent. */
    if (!(ratio > 0.0)) {
        return;
    }
    mantissa = frexp(ratio, &exponent);
    /* `mantissa` lands in [0.5, 1), so the product is in [2^30, 2^31) before
     * rounding and only reaches 2^31 by rounding up -- which is why the
     * accumulator is int64 and the halving below exists. */
    quantized = (int64_t)((mantissa * 2147483648.0) + 0.5);
    if (quantized == (int64_t)2147483648) {
        quantized /= 2;
        exponent += 1;
    }
    if (exponent < -31) {
        return;
    }
    if (exponent > 30) {
        *multiplier = INT32_MAX;
        *shift = 30;
        return;
    }
    *multiplier = (int32_t)quantized;
    *shift = exponent;
}

/**
 * @brief [en] Write a ratio into both encodings of `infr_quant`.
 * @brief [zh] 把一个比率写进 `infr_quant` 的两种写法。
 * @note [en] The float is derived *from* the pair on purpose. Writing
 * `(float)ratio` instead would leave two numbers computed two ways, and a
 * reader could not tell which one a kernel used; deriving it makes the float a
 * projection of the only truth.
 * @note [zh] float 是**从**定点对算出来的，这是刻意的。若改写成 `(float)ratio`，
 * 就变成两个数各算一遍，读代码的人无法判断内核用的是哪一个；从定点对投影出来，
 *            float 就只是唯一真值的投影。
 * @since 0.1.0
 * @attacher
 */
void infr_quant_set_requant(infr_quant *quant, double ratio) {
    if (quant == NULL) {
        return;
    }
    infr_quantize_multiplier(ratio, &quant->requant_multiplier_q31, &quant->requant_shift);
    if (quant->requant_multiplier_q31 == 0) {
        /* Below 2^-31 or non-positive: "does not requantise" is the only
         * honest portable encoding of a ratio the pair cannot hold. */
        quant->requant_multiplier = 0.0F;
        return;
    }
    quant->requant_multiplier =
        (float)((double)quant->requant_multiplier_q31 * ldexp(1.0, quant->requant_shift) / 2147483648.0);
}

/**
 * @brief [en] Turn an int32 accumulator into one int8: multiply by the resolved
 * multiplier, add the zero point, round half away from zero, saturate.
 * @brief [zh] 把 int32 累加器变成一个 int8：乘已解析乘子、加 zero
 * point、半远离零舍入、饱和。
 * @note [en] Shared by the scalar body and by any tier that fuses the tail, for
 * the same reason as `infr_scalar_requantize_i16()`: a second copy of "round
 * and clamp" is a second definition, and the tiers would drift exactly on the
 * boundary values.
 * @note [zh] scalar 体与任何融合尾部的档位共用，理由与
 * `infr_scalar_requantize_i16()` 相同：
 *            "舍入加截断"的第二份拷贝就是第二个定义，档位会恰好在边界值上漂移。
 * @note [en] Saturation happens in the double domain before the integer
 * conversion, because an int32 accumulator times any multiplier can leave every
 * 8-bit range and an out-of-range float-to-integer conversion is undefined
 * behaviour, not a clamp.
 * @note [zh] 饱和在 double 域内、整数转换之前完成：int32
 * 累加器乘任何乘子都可能离开 8 位范围，
 *            而越界的浮点→整数转换是未定义行为，不会自己截断。
 * @note [en] When `requant_multiplier_q31` is set, the fixed-point pair wins:
 * it is the form the reference kernels execute, so a model that matches the
 * reference in the pair would otherwise be re-rounded by this function's
 * double arithmetic and drift by an LSB. The double path stays for callers
 * that only filled the float (the parity tests do), which is the portable
 * encoding described on the struct.
 * @note [zh] 只要 `requant_multiplier_q31` 被填过，定点对就优先：那才是参考内核
 * 执行的形式，否则“在定点对上与参考一致”的模型会被这里的 double 算术重新舍入一
 * 次、漂掉一个 LSB。double 路径留给只填了 float 的调用方（对拍测试就是如此），
 *            也就是结构体上描述的“可移植写法”。
 * @since 0.1.0
 */
int8_t infr_scalar_requantize_i32(int32_t acc, const infr_quant *quant) {
    if (quant->requant_multiplier_q31 != 0) {
        const int32_t scaled = multiply_by_q31(acc, quant->requant_multiplier_q31, quant->requant_shift);
        return infr_scalar_clamp_i8(scaled + quant->zero_point);
    }
    {
        const double scaled = ((double)acc * (double)quant->requant_multiplier) + (double)quant->zero_point;
        if (scaled <= (double)INT8_MIN) {
            return (int8_t)INT8_MIN;
        }
        if (scaled >= (double)INT8_MAX) {
            return (int8_t)INT8_MAX;
        }
        return (int8_t)(scaled >= 0.0 ? scaled + 0.5 : scaled - 0.5);
    }
}

/**
 * @brief [en] One int32 term times a resolved ratio, rounded: no zero point, no int8 saturation.
 * @brief [zh] 一个 int32 项乘已解析比率后舍入：不加零点、不做 int8 饱和。
 * @note [en] `infr_scalar_requantize_i32` minus its two tails, for the sums (`add`/`sub`) that
 *            must scale each operand separately and clamp **once**, at the end.
 * @note [zh] `infr_scalar_requantize_i32` 去掉两条尾部的版本，给必须分别缩放下每个操作数、并且
 *            只在最后截断**一次**的求和（`add`/`sub`）用。
 * @since 0.1.0
 */
int32_t infr_scalar_scale_i32(int32_t value, const infr_quant *quant) {
    /* The fixed-point pair only. Every caller resolves it with `infr_quant_set_requant()` and
     * refuses when it does not resolve, so a float fallback here would be a second rounding rule
     * that nothing runs -- and an unreachable branch in a rounding function is exactly the kind of
     * thing that later becomes "the path the other tier uses".
     *
     * 只用定点对。每个调用方都用 `infr_quant_set_requant()` 解它、解不出来就拒绝，所以这里的 float
     * 回退会是第二条没人跑的舍入规则——而舍入函数里的不可达分支，正是后来最容易变成「另一个档位
     * 走的那条路」的东西。 */
    return multiply_by_q31(value, quant->requant_multiplier_q31, quant->requant_shift);
}

/**
 * @brief [en] Registry-shaped bias add plus requantization: `n` int32
 * accumulators to `n` int8.
 * @brief [zh] 注册表形状的偏置相加加再量化：`n` 个 int32 累加器变成 `n` 个
 * int8。
 * @note [en] `inputs[1]` is an optional int32 bias. It is folded into this cell
 * rather than given a row of its own because the accumulator's only producer is
 * a dot product: a separate int32 add row would exist purely to be called
 * between two other cells, and it would have to be re-summed with the
 * requantization anyway.
 * @note [zh] `inputs[1]` 是可选的 int32
 * 偏置。它被折进本格、而不是单独成行，因为累加器唯一的 来源就是点积：单独一个
 * int32 加法行存在的唯一用途就是被夹在另外两格之间调用，
 *            而且最终还得与再量化合并成一次运算。
 * @since 0.1.0
 */
infr_status infr_scalar_requant_i32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant) {
    const int32_t *src;
    const int32_t *bias;
    int8_t *dst;
    uint32_t i;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind == INFR_QUANT_NONE || !(quant->requant_multiplier > 0.0F)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    src = (const int32_t *)inputs[0];
    bias = (const int32_t *)inputs[1];
    dst = (int8_t *)outputs[0];
    if (quant->requant_pairs == NULL) {
        for (i = 0; i < element_count; ++i) {
            const int32_t acc = src[i] + (bias != NULL ? bias[i] : 0);
            dst[i] = infr_scalar_requantize_i32(acc, quant);
        }
        return INFR_OK;
    }
    /* One local copy of the record, then two field writes per element. That is what makes a
     * per-channel convolution cost one call per pixel instead of one call per output channel: the
     * caller resolved the pairs once, so the per-element work is two loads and two stores around the
     * same rounding the scalar pair would have gone through. Measured on the same convolution,
     * batching the requantisation is worth 27% of the whole operator (216,246 -> 157,727
     * instructions at 8x8x4 -> 8 channels, gaps G-562).
     *
     * 一条记录的**本地副本**，然后每元素两次字段写。逐通道卷积之所以能做到"每像素一次调用"
     * 而不是"每输出通道一次调用"，靠的就是这一点：调用方已经把乘子对解析好了，于是每元素只剩
     * 两次加载、两次存储，舍入仍走那对统量乘子原本走的同一条路。同一次卷积上的实测：把再量化
     * 批处理化值整个算子的 27%（8x8x4 → 8 通道，216,246 → 157,727 条指令，gaps G-562）。 */
    {
        /* The two numbers are read straight from the array into the multiply instead of being
         * written into a local record and passed by pointer. The first version did the latter and
         * left 13,976 instructions on the table (171,703 against the 157,727 the same batching
         * costs when a single multiplier serves the whole tensor, gaps G-562): the compiler had to
         * assume the pointee could change under the call, so it reloaded the record per element.
         *
         * 两个数直接从数组读进乘法，而不是先写进一条本地记录再按指针传过去。第一版是后者，因此
         * 白白留下 13,976 条指令（171,703，而同一个批处理在整张量共用一个乘子时只要 157,727，
         * gaps G-562）：编译器必须假设指针指向的内容可能在调用中改变，于是每元素都重新加载记录。 */
        const int32_t zero_point = quant->zero_point;
        const int32_t *pair = quant->requant_pairs;
        for (i = 0; i < element_count; ++i) {
            const int32_t acc = src[i] + (bias != NULL ? bias[i] : 0);
            const int32_t scaled = multiply_by_q31(acc, pair[0], pair[1]);
            dst[i] = infr_scalar_clamp_i8(scaled + zero_point);
            pair += 2;
        }
    }
    return INFR_OK;
}
