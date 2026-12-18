// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*
 * The dtype vocabulary is ABI: values are append-only, and the two narrow float
 * conversions must agree with IEEE encodings before any kernel can claim them.
 * The exhaustive loops below are deliberately bit-level: an implementation that
 * agrees with itself would still be wrong against the canonical encodings.
 *
 * dtype 词汇表是 ABI：编号只能追加，而两个窄浮点转换必须在任何内核声明它们
 * 之前对得上 IEEE 编码。下面的穷举循环刻意按位比较：一个"与自己一致"的实现
 * 对着规范编码仍然可能是错的。
 */

namespace {

float from_bits(std::uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

std::uint32_t bits_of(float value) {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

} // namespace

TEST(ContractDtypeConversion, NumericValuesAreAppendOnly) {
    EXPECT_EQ(1, static_cast<int>(INFR_DTYPE_F32));
    EXPECT_EQ(2, static_cast<int>(INFR_DTYPE_I8));
    EXPECT_EQ(3, static_cast<int>(INFR_DTYPE_U8));
    EXPECT_EQ(4, static_cast<int>(INFR_DTYPE_I16));
    EXPECT_EQ(5, static_cast<int>(INFR_DTYPE_I32));
    EXPECT_EQ(6, static_cast<int>(INFR_DTYPE_F16));
    EXPECT_EQ(7, static_cast<int>(INFR_DTYPE_BF16));
}

TEST(ContractDtypeConversion, SizesIncludeBothNarrowFloats) {
    EXPECT_EQ(sizeof(float), infr_dtype_size(INFR_DTYPE_F32));
    EXPECT_EQ(1U, infr_dtype_size(INFR_DTYPE_I8));
    EXPECT_EQ(1U, infr_dtype_size(INFR_DTYPE_U8));
    EXPECT_EQ(2U, infr_dtype_size(INFR_DTYPE_I16));
    EXPECT_EQ(4U, infr_dtype_size(INFR_DTYPE_I32));
    EXPECT_EQ(2U, infr_dtype_size(INFR_DTYPE_F16));
    EXPECT_EQ(2U, infr_dtype_size(INFR_DTYPE_BF16));
    EXPECT_EQ(0U, infr_dtype_size(static_cast<infr_dtype>(0)));
    EXPECT_EQ(0U, infr_dtype_size(static_cast<infr_dtype>(99)));
}

TEST(ContractDtypeConversion, FactQueryMatchesTheGeneratedBuiltinTable) {
    struct Expected {
        infr_dtype dtype;
        std::uint32_t size;
        std::uint32_t wire_code;
        std::uint8_t is_float;
        std::uint8_t is_signed;
        std::uint8_t stored;
        const char* name;
        const char* numpy;
    };
    const Expected rows[] = {
        {INFR_DTYPE_F32, 4U, 1U, 1U, 1U, 1U, "f32", "float32"},
        {INFR_DTYPE_I8, 1U, 2U, 0U, 1U, 1U, "i8", "int8"},
        {INFR_DTYPE_U8, 1U, 0U, 0U, 0U, 0U, "u8", "uint8"},
        {INFR_DTYPE_I16, 2U, 0U, 0U, 1U, 0U, "i16", "int16"},
        {INFR_DTYPE_I32, 4U, 3U, 0U, 1U, 1U, "i32", "int32"},
        {INFR_DTYPE_F16, 2U, 4U, 1U, 1U, 1U, "f16", "float16"},
        {INFR_DTYPE_BF16, 2U, 5U, 1U, 1U, 1U, "bf16", "uint16"},
    };
    for (const Expected& row : rows) {
        const infr_dtype_info* info = infr_dtype_get_info(row.dtype);
        ASSERT_NE(nullptr, info) << row.name;
        EXPECT_EQ(row.dtype, info->dtype);
        EXPECT_EQ(row.size, info->size);
        EXPECT_EQ(row.wire_code, info->wire_code);
        EXPECT_EQ(row.is_float, info->is_float);
        EXPECT_EQ(row.is_signed, info->is_signed);
        EXPECT_EQ(row.stored, info->stored);
        EXPECT_STREQ(row.name, info->name);
        EXPECT_STREQ(row.numpy, info->numpy);
        EXPECT_NE(nullptr, info->onnx);
        EXPECT_NE('\0', info->onnx[0]);
        EXPECT_NE(nullptr, info->tflite);
        EXPECT_NE('\0', info->tflite[0]);
    }
    EXPECT_EQ(nullptr, infr_dtype_get_info(static_cast<infr_dtype>(0)));
    EXPECT_EQ(nullptr, infr_dtype_get_info(static_cast<infr_dtype>(99)));
}

TEST(ContractDtypeConversion, QuantKindsAndDtypeMasksAreGenerated) {
    const infr_quant_kind_info* none = infr_quant_kind_get_info(INFR_QUANT_NONE);
    const infr_quant_kind_info* tensor = infr_quant_kind_get_info(INFR_QUANT_PER_TENSOR);
    const infr_quant_kind_info* channel = infr_quant_kind_get_info(INFR_QUANT_PER_CHANNEL);
    const infr_quant_kind_info* group = infr_quant_kind_get_info(INFR_QUANT_PER_GROUP);
    ASSERT_NE(nullptr, none);
    ASSERT_NE(nullptr, tensor);
    ASSERT_NE(nullptr, channel);
    ASSERT_NE(nullptr, group);
    EXPECT_STREQ("none", none->name);
    EXPECT_EQ(0U, none->uses_scale);
    EXPECT_EQ(0U, none->uses_zero_point);
    EXPECT_EQ(1U, tensor->uses_scale);
    EXPECT_EQ(1U, tensor->uses_zero_point);
    EXPECT_EQ(0U, tensor->per_channel);
    EXPECT_EQ(1U, channel->per_channel);
    EXPECT_EQ(0U, channel->per_group);
    EXPECT_EQ(1U, group->per_group);
    EXPECT_EQ(0U, group->uses_zero_point);
    EXPECT_EQ(nullptr, infr_quant_kind_get_info(static_cast<infr_quant_kind>(99)));

    const infr_dtype_info* f32 = infr_dtype_get_info(INFR_DTYPE_F32);
    const infr_dtype_info* i8 = infr_dtype_get_info(INFR_DTYPE_I8);
    const infr_dtype_info* i16 = infr_dtype_get_info(INFR_DTYPE_I16);
    const infr_dtype_info* bf16 = infr_dtype_get_info(INFR_DTYPE_BF16);
    ASSERT_NE(nullptr, f32);
    ASSERT_NE(nullptr, i8);
    ASSERT_NE(nullptr, i16);
    ASSERT_NE(nullptr, bf16);
    EXPECT_EQ((1U << INFR_QUANT_NONE) | (1U << INFR_QUANT_PER_TENSOR), f32->quant_mask);
    EXPECT_EQ((1U << INFR_QUANT_NONE) | (1U << INFR_QUANT_PER_TENSOR) |
                  (1U << INFR_QUANT_PER_CHANNEL) | (1U << INFR_QUANT_PER_GROUP),
              i8->quant_mask);
    EXPECT_EQ(1U << INFR_QUANT_PER_TENSOR, i16->quant_mask);
    EXPECT_EQ(1U << INFR_QUANT_NONE, bf16->quant_mask);
    EXPECT_EQ(2U, f32->since_version);
    EXPECT_EQ(7U, bf16->since_version);
    EXPECT_EQ(0U, i16->since_version);
    EXPECT_EQ(1U, f32->onnx_code);
    EXPECT_EQ(0U, f32->tflite_code);
    EXPECT_EQ(3U, i8->onnx_code);
    EXPECT_EQ(9U, i8->tflite_code);
}

TEST(ContractDtypeConversion, Binary16KnownEncodingsAndRounding) {
    EXPECT_EQ(0x3C00U, infr_f16_from_f32(1.0F));
    EXPECT_EQ(0xC000U, infr_f16_from_f32(-2.0F));
    EXPECT_EQ(0x3800U, infr_f16_from_f32(0.5F));
    EXPECT_EQ(0x4280U, infr_f16_from_f32(3.25F));
    EXPECT_EQ(0x0000U, infr_f16_from_f32(0.0F));
    EXPECT_EQ(0x8000U, infr_f16_from_f32(-0.0F));
    EXPECT_EQ(0x7BFFU, infr_f16_from_f32(65504.0F));
    EXPECT_EQ(0xFBFFU, infr_f16_from_f32(-65504.0F));
    EXPECT_EQ(0x7C00U, infr_f16_from_f32(std::numeric_limits<float>::infinity()));
    EXPECT_EQ(0xFC00U, infr_f16_from_f32(-std::numeric_limits<float>::infinity()));

    /* A tie at 1 + 2^-11 rounds to the even mantissa; the next tie rounds up to
     * the even 0x3C02. */
    EXPECT_EQ(0x3C00U, infr_f16_from_f32(1.0F + std::ldexp(1.0F, -11)));
    EXPECT_EQ(0x3C02U, infr_f16_from_f32(1.0F + std::ldexp(1.0F, -10) + std::ldexp(1.0F, -11)));

    /* Overflow tie and just-below-boundary. */
    EXPECT_EQ(0x7C00U, infr_f16_from_f32(65520.0F));
    EXPECT_EQ(0x7BFFU, infr_f16_from_f32(65519.0F));

    /* Subnormal boundary and underflow: 2^-24 is the smallest subnormal,
     * 2^-25 is exactly half of it and ties to even zero, 2^-14 is min normal. */
    EXPECT_EQ(0x0001U, infr_f16_from_f32(std::ldexp(1.0F, -24)));
    EXPECT_EQ(0x0000U, infr_f16_from_f32(std::ldexp(1.0F, -25)));
    EXPECT_EQ(0x0400U, infr_f16_from_f32(std::ldexp(1.0F, -14)));
    EXPECT_EQ(0x03FFU, infr_f16_from_f32(1023.0F * std::ldexp(1.0F, -24)));
    EXPECT_EQ(0x0400U,
              infr_f16_from_f32(1023.5F * std::ldexp(1.0F, -24)));

    const std::uint16_t nan_bits = infr_f16_from_f32(std::numeric_limits<float>::quiet_NaN());
    EXPECT_EQ(0x7C00U, nan_bits & 0x7C00U);
    EXPECT_NE(0U, nan_bits & 0x03FFU);
    EXPECT_TRUE(std::isnan(infr_f16_to_f32(nan_bits)));
}

TEST(ContractDtypeConversion, Binary16ExactDecodeAndExhaustiveRoundTrip) {
    EXPECT_FLOAT_EQ(65504.0F, infr_f16_to_f32(0x7BFFU));
    EXPECT_FLOAT_EQ(std::ldexp(1.0F, -24), infr_f16_to_f32(0x0001U));
    EXPECT_FLOAT_EQ(1023.0F * std::ldexp(1.0F, -24), infr_f16_to_f32(0x03FFU));
    EXPECT_FLOAT_EQ(std::ldexp(1.0F, -14), infr_f16_to_f32(0x0400U));
    EXPECT_TRUE(std::isinf(infr_f16_to_f32(0x7C00U)));
    EXPECT_TRUE(std::isnan(infr_f16_to_f32(0x7E00U)));

    for (std::uint32_t h = 0U; h <= 0xFFFFU; ++h) {
        const std::uint16_t bits = static_cast<std::uint16_t>(h);
        const float value = infr_f16_to_f32(bits);
        const std::uint16_t back = infr_f16_from_f32(value);
        if (std::isnan(value)) {
            EXPECT_TRUE(std::isnan(infr_f16_to_f32(back))) << "pattern 0x" << std::hex << h;
            EXPECT_NE(0U, back & 0x03FFU) << "pattern 0x" << std::hex << h;
        } else {
            EXPECT_EQ(bits, back) << "pattern 0x" << std::hex << h;
        }
    }
}

TEST(ContractDtypeConversion, BFloat16KnownEncodingsAndRounding) {
    EXPECT_EQ(0x3F80U, infr_bf16_from_f32(1.0F));
    EXPECT_EQ(0xC000U, infr_bf16_from_f32(-2.0F));
    EXPECT_EQ(0x0000U, infr_bf16_from_f32(0.0F));
    EXPECT_EQ(0x8000U, infr_bf16_from_f32(-0.0F));
    EXPECT_EQ(0x7F80U, infr_bf16_from_f32(std::numeric_limits<float>::infinity()));
    EXPECT_EQ(0xFF80U, infr_bf16_from_f32(-std::numeric_limits<float>::infinity()));

    /* 0x3F808000 is exactly halfway between bf16 0x3F80 and 0x3F81; the even
     * mantissa wins. 0x3F818000 is halfway between 0x3F81 and 0x3F82; the even
     * mantissa is 0x3F82. */
    EXPECT_EQ(0x3F80U, infr_bf16_from_f32(from_bits(0x3F808000U)));
    EXPECT_EQ(0x3F82U, infr_bf16_from_f32(from_bits(0x3F818000U)));
    EXPECT_EQ(0x7F7FU, infr_bf16_from_f32(from_bits(0x7F7F0000U)));
    EXPECT_EQ(0x7F80U, infr_bf16_from_f32(from_bits(0x7F7F8000U)));

    const std::uint16_t nan_bits = infr_bf16_from_f32(from_bits(0x7F800001U));
    EXPECT_EQ(0x7F80U, nan_bits & 0x7F80U);
    EXPECT_NE(0U, nan_bits & 0x007FU);
    EXPECT_TRUE(std::isnan(infr_bf16_to_f32(nan_bits)));
    EXPECT_EQ(0x00000000U, bits_of(infr_bf16_to_f32(0x0000U)));
    EXPECT_EQ(0x3F800000U, bits_of(infr_bf16_to_f32(0x3F80U)));
}

TEST(ContractDtypeConversion, BFloat16ExhaustiveRoundTrip) {
    for (std::uint32_t h = 0U; h <= 0xFFFFU; ++h) {
        const std::uint16_t bits = static_cast<std::uint16_t>(h);
        const float value = infr_bf16_to_f32(bits);
        const std::uint16_t back = infr_bf16_from_f32(value);
        if (std::isnan(value)) {
            EXPECT_TRUE(std::isnan(infr_bf16_to_f32(back))) << "pattern 0x" << std::hex << h;
            EXPECT_NE(0U, back & 0x007FU) << "pattern 0x" << std::hex << h;
        } else {
            EXPECT_EQ(bits, back) << "pattern 0x" << std::hex << h;
        }
    }
}

TEST(ContractDtypeConversion, TensorBytesUseTheSameFactsTable) {
    infr_shape shape{};
    const std::uint32_t dims[1] = {3U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&shape, 1U, dims));

    const infr_dtype dtypes[] = {INFR_DTYPE_F32, INFR_DTYPE_F16, INFR_DTYPE_BF16, INFR_DTYPE_I8,
                                 INFR_DTYPE_U8,  INFR_DTYPE_I16, INFR_DTYPE_I32};
    const std::size_t expected[] = {12U, 6U, 6U, 3U, 3U, 6U, 12U};
    unsigned char storage[16] = {};
    for (std::size_t i = 0U; i < (sizeof(dtypes) / sizeof(dtypes[0])); ++i) {
        infr_tensor tensor{};
        ASSERT_EQ(INFR_OK, infr_tensor_init(&tensor, storage, dtypes[i], &shape));
        EXPECT_EQ(expected[i], infr_tensor_bytes(&tensor)) << "dtype index " << i;
    }

    infr_tensor invalid{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_tensor_init(&invalid, storage, static_cast<infr_dtype>(99), &shape));
}
