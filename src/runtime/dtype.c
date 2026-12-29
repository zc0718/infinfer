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

/* One row per addressable scalar dtype, generated from `src/spec/vocab.yml`.
 * Adding a dtype without a manifest row is caught by `vocab_gen.py`; the
 * generated table carries the same facts the public query and the runtime byte
 * arithmetic read. Packed 4-bit formats are payload encodings, not scalar
 * dtypes, so they do not belong here.
 *
 * 每个可寻址标量 dtype 一行，由 `src/spec/vocab.yml` 生成。加了 dtype 却没有
 * manifest 行会被 `vocab_gen.py` 抓住；生成表携带公开查询与运行时字节算术共同
 * 读取的事实。四比特打包格式是载荷编码而不是标量 dtype，因此不在这张表里。 */
#include "dtype_generated.inc"

/**
 * @brief [en] Implements the public `infr_dtype_get_info` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_dtype_get_info` API。
 * @since 0.1.0
 * @attacher
 */
const infr_dtype_info *infr_dtype_get_info(infr_dtype dtype) {
    size_t i;
    for (i = 0U; i < (sizeof(kDtypeFacts) / sizeof(kDtypeFacts[0])); ++i) {
        if (kDtypeFacts[i].dtype == dtype) {
            return &kDtypeFacts[i];
        }
    }
    return NULL;
}

/**
 * @brief [en] Implements the public `infr_quant_kind_get_info` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_quant_kind_get_info` API。
 * @since 0.1.0
 * @attacher
 */
const infr_quant_kind_info *infr_quant_kind_get_info(infr_quant_kind kind) {
    size_t i;
    for (i = 0U; i < (sizeof(kQuantKindFacts) / sizeof(kQuantKindFacts[0])); ++i) {
        if (kQuantKindFacts[i].kind == kind) {
            return &kQuantKindFacts[i];
        }
    }
    return NULL;
}

static int extension_text_terminated(const char *text, size_t capacity) {
    size_t i;
    for (i = 0U; i < capacity; ++i) {
        if (text[i] == '\0') {
            return 1;
        }
    }
    return 0;
}

static int extension_descriptor_ok(const infr_extension_descriptor *descriptor, const char **why) {
    uint32_t flags;
    if (descriptor == NULL) {
        *why = "extension descriptor is null";
        return 0;
    }
    if (!extension_text_terminated(descriptor->name, sizeof(descriptor->name)) ||
        !extension_text_terminated(descriptor->capability, sizeof(descriptor->capability))) {
        *why = "extension descriptor text is not NUL-terminated";
        return 0;
    }
    if (descriptor->name[0] == '\0' || descriptor->capability[0] == '\0') {
        *why = "extension descriptor needs a name and a capability";
        return 0;
    }
    if ((descriptor->kind != INFR_EXTENSION_DTYPE) && (descriptor->kind != INFR_EXTENSION_WEIGHT_FORMAT)) {
        *why = "extension descriptor kind is unknown";
        return 0;
    }
    if ((descriptor->element_bits == 0U) || (descriptor->element_bits > 64U)) {
        *why = "extension descriptor element_bits is outside 1..64";
        return 0;
    }
    flags = descriptor->flags;
    if (descriptor->kind == INFR_EXTENSION_DTYPE) {
        if (((flags & INFR_EXTENSION_FLAG_PACKED) != 0U) ||
            ((descriptor->pack_bits != 0U) && (descriptor->pack_bits != descriptor->element_bits))) {
            *why = "packed format must not masquerade as scalar dtype";
            return 0;
        }
        if ((descriptor->element_bits != 8U) && (descriptor->element_bits != 16U) &&
            (descriptor->element_bits != 32U) && (descriptor->element_bits != 64U)) {
            *why = "scalar dtype element_bits must be 8, 16, 32 or 64";
            return 0;
        }
        if ((descriptor->group_size != 0U) || ((flags & INFR_EXTENSION_FLAG_GROUP) != 0U)) {
            *why = "grouped packing must be declared as a packed weight format";
            return 0;
        }
    } else {
        if ((descriptor->pack_bits != 0U) && (descriptor->pack_bits < descriptor->element_bits)) {
            *why = "packing word is narrower than one element";
            return 0;
        }
        if (((descriptor->group_size != 0U) ? 1U : 0U) != (((flags & INFR_EXTENSION_FLAG_GROUP) != 0U) ? 1U : 0U)) {
            *why = "grouped scale semantics need group_size and the GROUP flag together";
            return 0;
        }
        if (((flags & INFR_EXTENSION_FLAG_PACKED) != 0U) && (descriptor->pack_bits == 0U)) {
            *why = "packed weight format must declare pack_bits";
            return 0;
        }
    }
    return 1;
}

/**
 * @brief [en] Implements the public `infr_extension_query` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_extension_query` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_extension_query(const infr_extension_descriptor *needed,
                                 const infr_extension_descriptor *const *capabilities, uint32_t capability_count,
                                 infr_extension_decision *out) {
    uint32_t i;
    const char *why = NULL;
    if ((needed == NULL) || (out == NULL)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (needed->struct_size != sizeof(infr_extension_descriptor)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((out->struct_size != 0U) && (out->struct_size != sizeof(infr_extension_decision))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->required_version = needed->version;
    if (!extension_descriptor_ok(needed, &why)) {
        out->reason = why;
        return INFR_ERR_UNSUPPORTED;
    }
    for (i = 0U; (capabilities != NULL) && (i < capability_count); ++i) {
        const infr_extension_descriptor *candidate = capabilities[i];
        const char *cap_why = NULL;
        if (!extension_descriptor_ok(candidate, &cap_why)) {
            continue;
        }
        if (candidate->kind != needed->kind || strcmp(candidate->name, needed->name) != 0 ||
            strcmp(candidate->capability, needed->capability) != 0) {
            continue;
        }
        if ((candidate->element_bits != needed->element_bits) || (candidate->pack_bits != needed->pack_bits) ||
            (candidate->group_size != needed->group_size) || (candidate->flags != needed->flags)) {
            out->reason = "extension capability shape does not match";
            continue;
        }
        out->supported_version = candidate->version;
        if (candidate->version < needed->version) {
            out->reason = "extension capability version is too low";
            continue;
        }
        out->supported = 1U;
        out->reason = NULL;
        return INFR_OK;
    }
    if (out->reason == NULL) {
        out->reason = "no extension capability matches the requested descriptor";
    }
    return INFR_ERR_UNSUPPORTED;
}

const infr_dtype_info *infr_detail_dtype_info(infr_dtype dtype) { return infr_dtype_get_info(dtype); }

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
 * @attacher
 */
uint16_t infr_f16_from_f32(float value) { return f16_from_f32(value, 0); }

/**
 * @brief [en] Binary16 bit pattern to IEEE-754 binary32 (exact).
 * @brief [zh] binary16 位模式到 IEEE-754 binary32（精确）。
 * @since 0.1.0
 * @attacher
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
 * @attacher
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
 * @attacher
 */
float infr_bf16_to_f32(uint16_t bits) {
    uint32_t result_bits = (uint32_t)bits << 16;
    float result;

    (void)memcpy(&result, &result_bits, sizeof result); /* DevSkim: ignore DS121708 */
    return result;
}

uint16_t infr_detail_f16_from_f32_flush(float value) { return f16_from_f32(value, 1); }
