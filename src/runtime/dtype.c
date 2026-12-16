// Conan::ImportStart
#include "dtype_internal.h"
// Conan::ImportEnd

#include <string.h>

/*!
 * @ingroup group_runtime
 * @file dtype.c
 *
 * @brief [en] The single dtype facts table and the binary16/bfloat16
 * conversions.
 * @brief [zh] 唯一的 dtype 事实表与 binary16/bfloat16 转换。
 * @since 0.1.0
 */

/* One row per addressable scalar dtype. Adding a dtype without a row here is a
 * visible omission: `infr_dtype_size` and every runtime byte calculation read
 * this table and answer 0 for an unknown value. Packed 4-bit formats are
 * payload encodings, not scalar dtypes, so they do not belong here.
 *
 * 每个可寻址标量 dtype 一行。加了 dtype 却没有这里的行是一个显眼的遗漏：
 * `infr_dtype_size` 与所有运行时字节计算都读这张表，未知值答 0。四比特打包
 * 格式是载荷编码而不是标量 dtype，因此不在这张表里。 */
static const infr_dtype_info kDtypeFacts[] = {
    {INFR_DTYPE_F32, 4U, 1, "f32"},   {INFR_DTYPE_I8, 1U, 0, "i8"},   {INFR_DTYPE_U8, 1U, 0, "u8"},
    {INFR_DTYPE_I16, 2U, 0, "i16"},   {INFR_DTYPE_I32, 4U, 0, "i32"}, {INFR_DTYPE_F16, 2U, 1, "f16"},
    {INFR_DTYPE_BF16, 2U, 1, "bf16"},
};

const infr_dtype_info *infr_detail_dtype_info(infr_dtype dtype) {
    size_t i;
    for (i = 0U; i < (sizeof(kDtypeFacts) / sizeof(kDtypeFacts[0])); ++i) {
        if (kDtypeFacts[i].dtype == dtype) {
            return &kDtypeFacts[i];
        }
    }
    return NULL;
}

size_t infr_detail_dtype_size(infr_dtype dtype) {
    const infr_dtype_info *info = infr_detail_dtype_info(dtype);
    return (info == NULL) ? 0U : (size_t)info->size;
}

int infr_detail_dtype_is_float(infr_dtype dtype) {
    const infr_dtype_info *info = infr_detail_dtype_info(dtype);
    return (info == NULL) ? 0 : info->is_float;
}

/* Shift `value` right by `shift` with round-to-nearest-even. Used only for
 * narrowing an integer significand of at most 24 bits, so shift is 1..24.
 *
 * 把 `value` 按就近偶数右移 `shift`。只用于把至多 24 位的有效数收窄，因此
 * shift 在 1..24。 */
static uint32_t round_shift_right(uint32_t value, uint32_t shift) {
    uint32_t result;
    uint32_t remainder;
    uint32_t half;
    uint32_t mask;

    if (shift == 0U) {
        return value;
    }
    if (shift >= 32U) {
        return 0U;
    }
    mask = (1U << shift) - 1U;
    half = 1U << (shift - 1U);
    result = value >> shift;
    remainder = value & mask;
    if ((remainder > half) || ((remainder == half) && ((result & 1U) != 0U))) {
        ++result;
    }
    return result;
}

static uint16_t f16_from_f32(float value, int flush_subnormals) {
    uint32_t bits;
    uint32_t sign;
    uint32_t exponent;
    uint32_t mantissa;
    int32_t unbiased;
    uint32_t significand;

    /* Fixed-size bit copy (type punning), not a buffer move. */
    (void)memcpy(&bits, &value, sizeof bits); /* DevSkim: ignore DS121708 */
    sign = (bits >> 16) & 0x8000U;
    exponent = (bits >> 23) & 0xFFU;
    mantissa = bits & 0x7FFFFFU;

    if (exponent == 0xFFU) {
        if (mantissa != 0U) {
            return (uint16_t)(sign | 0x7E00U); /* quiet NaN stays a NaN */
        }
        return (uint16_t)(sign | 0x7C00U); /* infinity */
    }
    if (exponent == 0U) {
        return (uint16_t)sign; /* f32 zero or subnormal: below binary16 range */
    }
    unbiased = (int32_t)exponent - 127;
    if (unbiased > 15) {
        return (uint16_t)(sign | 0x7C00U);
    }
    if (unbiased < -25) {
        return (uint16_t)sign;
    }
    significand = mantissa | 0x800000U;

    if (unbiased < -14) {
        uint32_t rounded;
        if (flush_subnormals != 0) {
            return (uint16_t)sign;
        }
        /* subnormal m = significand * 2^(unbiased + 1) */
        rounded = round_shift_right(significand, (uint32_t)(-unbiased - 1));
        if (rounded >= 0x400U) {
            return (uint16_t)(sign | 0x0400U); /* rounded up to min normal */
        }
        return (uint16_t)(sign | rounded);
    }

    {
        uint32_t rounded = round_shift_right(significand, 13U);
        uint32_t half_exponent = (uint32_t)(unbiased + 15);
        if (rounded >= 0x800U) {
            rounded = 0x400U;
            ++half_exponent;
        }
        if (half_exponent >= 0x1FU) {
            return (uint16_t)(sign | 0x7C00U);
        }
        return (uint16_t)(sign | (half_exponent << 10) | (rounded & 0x3FFU));
    }
}

/**
 * @brief [en] IEEE-754 binary32 to binary16, round-to-nearest-even, subnormals
 * preserved.
 * @brief [zh] IEEE-754 binary32 到 binary16，就近偶数舍入，保留次正规数。
 * @since 0.1.0
 */
uint16_t infr_f16_from_f32(float value) { return f16_from_f32(value, 0); }

/**
 * @brief [en] Binary16 bit pattern to IEEE-754 binary32 (exact).
 * @brief [zh] binary16 位模式到 IEEE-754 binary32（精确）。
 * @since 0.1.0
 */
float infr_f16_to_f32(uint16_t bits) {
    uint32_t sign = ((uint32_t)bits & 0x8000U) << 16;
    uint32_t exponent = ((uint32_t)bits >> 10) & 0x1FU;
    uint32_t mantissa = (uint32_t)bits & 0x3FFU;
    uint32_t result_bits;
    float result;

    if (exponent == 0U) {
        if (mantissa == 0U) {
            result_bits = sign;
        } else {
            /* A binary16 subnormal is a binary32 normal: shift its mantissa
             * up until the implicit bit appears; each shift lowers the
             * exponent by one from the smallest normal (-14). */
            uint32_t shift = 0U;
            uint32_t normalized = mantissa;
            while ((normalized & 0x400U) == 0U) {
                normalized <<= 1;
                ++shift;
            }
            result_bits = sign | ((127U - 14U - shift) << 23) | ((normalized & 0x3FFU) << 13);
        }
    } else if (exponent == 0x1FU) {
        result_bits = sign | 0x7F800000U | (mantissa << 13);
    } else {
        result_bits = sign | ((exponent - 15U + 127U) << 23) | (mantissa << 13);
    }
    (void)memcpy(&result, &result_bits, sizeof result); /* DevSkim: ignore DS121708 */
    return result;
}

/**
 * @brief [en] IEEE-754 binary32 to bfloat16 (round-to-nearest-even).
 * @brief [zh] IEEE-754 binary32 到 bfloat16（就近偶数舍入）。
 * @since 0.1.0
 */
uint16_t infr_bf16_from_f32(float value) {
    uint32_t bits;
    uint32_t lsb;
    uint32_t rounded;

    (void)memcpy(&bits, &value, sizeof bits); /* DevSkim: ignore DS121708 */
    if (((bits & 0x7F800000U) == 0x7F800000U) && ((bits & 0x007FFFFFU) != 0U)) {
        /* A NaN must stay a NaN even when its low payload bits would round
         * the exponent to infinity; set the quiet bit instead. */
        return (uint16_t)((bits >> 16) | 0x0040U);
    }
    lsb = (bits >> 16) & 1U;
    rounded = bits + 0x7FFFU + lsb;
    return (uint16_t)(rounded >> 16);
}

/**
 * @brief [en] bfloat16 bit pattern to IEEE-754 binary32 (exact).
 * @brief [zh] bfloat16 位模式到 IEEE-754 binary32（精确）。
 * @since 0.1.0
 */
float infr_bf16_to_f32(uint16_t bits) {
    uint32_t result_bits = (uint32_t)bits << 16;
    float result;

    (void)memcpy(&result, &result_bits, sizeof result); /* DevSkim: ignore DS121708 */
    return result;
}

uint16_t infr_detail_f16_from_f32_flush(float value) { return f16_from_f32(value, 1); }
