// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file
 * @brief [en] Parity tests for the M2 acceleration cells: x86 sub/maximum/minimum/div/leaky/max_i8
 *            and the NEON/RVV int8 add/sub rows.
 * @brief [zh] M2 加速格的对拍测试：x86 的 sub/maximum/minimum/div/leaky/max_i8 以及
 *            NEON/RVV 的 int8 add/sub 行。
 * @since 0.1.0
 */

namespace {

uint16_t f16(float value) { return infr_f16_from_f32(value); }
float to_f32(uint16_t bits) { return infr_f16_to_f32(bits); }
uint32_t f32_bits(float value) {
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

const infr_kernel_desc *cell(const char *name, infr_dtype dtype, infr_quant_kind quant,
                             infr_tier tier) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    return infr_kernel_find(name, dtype, quant, tier);
}

void check_f32_binary(const char *name, infr_tier tier) {
    const infr_kernel_desc *scalar = cell(name, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell(name, INFR_DTYPE_F32, INFR_QUANT_NONE, tier);
    ASSERT_NE(nullptr, scalar) << name;
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    std::vector<float> a = {1.0F, -2.5F, 0.0F, -0.0F, 8.0F, 0.25F};
    std::vector<float> b = {2.0F, 3.0F, 0.0F, 0.0F, -2.0F, 0.125F};
    for (uint32_t i = 0U; i < 64U; ++i) {
        a.push_back((static_cast<int>(i % 17U) - 8) * 0.25F);
        b.push_back((static_cast<int>((i * 3U) % 13U) - 6) * 0.5F);
    }
    a[1] = std::numeric_limits<float>::quiet_NaN();
    b[2] = std::numeric_limits<float>::infinity();
    for (uint32_t length : {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U}) {
        std::vector<float> want(length == 0U ? 1U : length, 0.0F);
        std::vector<float> got(length == 0U ? 1U : length, 0.0F);
        const void *inputs[2] = {a.data(), b.data()};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        for (uint32_t i = 0U; i < length; ++i) {
            EXPECT_EQ(f32_bits(want[i]), f32_bits(got[i])) << name << " element " << i;
        }
    }
}

void check_f16_binary(const char *name, infr_tier tier) {
    const infr_kernel_desc *scalar = cell(name, INFR_DTYPE_F16, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell(name, INFR_DTYPE_F16, INFR_QUANT_NONE, tier);
    ASSERT_NE(nullptr, scalar) << name;
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    const uint16_t raws[] = {0x3C00U, 0xC000U, 0x0000U, 0x8000U, 0x7C00U, 0xFC00U, 0x7E01U, 0xFE01U};
    std::vector<uint16_t> a;
    std::vector<uint16_t> b;
    for (uint32_t i = 0U; i < 64U; ++i) {
        a.push_back(f16((static_cast<int>(i % 15U) - 7) * 0.25F));
        b.push_back(f16((static_cast<int>((i * 5U) % 11U) - 5) * 0.5F));
    }
    for (uint32_t k = 0U; k < sizeof(raws) / sizeof(raws[0]); ++k) {
        a[k] = raws[k];
        b[k] = raws[(k + 3U) % (sizeof(raws) / sizeof(raws[0]))];
    }
    for (uint32_t length : {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U}) {
        std::vector<uint16_t> want(length == 0U ? 1U : length, 0U);
        std::vector<uint16_t> got(length == 0U ? 1U : length, 0U);
        const void *inputs[2] = {a.data(), b.data()};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        for (uint32_t i = 0U; i < length; ++i) {
            EXPECT_EQ(want[i], got[i]) << name << " element " << i;
        }
    }
}

void check_int8_addsub(const char *name, infr_tier tier) {
    const infr_kernel_desc *scalar = cell(name, INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell(name, INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, tier);
    ASSERT_NE(nullptr, scalar) << name;
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    std::vector<int8_t> a;
    std::vector<int8_t> b;
    for (int i = 0; i < 64; ++i) {
        a.push_back(static_cast<int8_t>((i * 37) % 256 - 128));
        b.push_back(static_cast<int8_t>((i * 53) % 256 - 128));
    }
    a[0] = 127;
    b[0] = 127;
    a[1] = -128;
    b[1] = 100;
    a[2] = 100;
    b[2] = -100;
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 0.5F;
    quant.zero_point = -7;
    for (uint32_t length : {0U, 1U, 3U, 8U, 16U, 17U, 64U}) {
        std::vector<int8_t> want(length == 0U ? 1U : length, 0);
        std::vector<int8_t> got(length == 0U ? 1U : length, 0);
        const void *inputs[2] = {a.data(), b.data()};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, &quant));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, &quant));
        for (uint32_t i = 0U; i < length; ++i) {
            EXPECT_EQ(want[i], got[i]) << name << " element " << i;
        }
    }
}

void check_int8_min(const char *name, infr_tier tier) {
    const infr_kernel_desc *scalar = cell(name, INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell(name, INFR_DTYPE_I8, INFR_QUANT_NONE, tier);
    ASSERT_NE(nullptr, scalar) << name;
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    std::vector<int8_t> a;
    std::vector<int8_t> b;
    for (int i = 0; i < 64; ++i) {
        a.push_back(static_cast<int8_t>((i * 29) % 256 - 128));
        b.push_back(static_cast<int8_t>((i * 71) % 256 - 128));
    }
    a[0] = -128;
    b[0] = 127;
    for (uint32_t length : {0U, 1U, 3U, 16U, 17U, 64U}) {
        std::vector<int8_t> want(length == 0U ? 1U : length, 0);
        std::vector<int8_t> got(length == 0U ? 1U : length, 0);
        const void *inputs[2] = {a.data(), b.data()};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        for (uint32_t i = 0U; i < length; ++i) {
            EXPECT_EQ(want[i], got[i]) << name << " element " << i;
        }
    }
}

void check_int8_max(const char *name, infr_tier tier) {
    const infr_kernel_desc *scalar = cell(name, INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell(name, INFR_DTYPE_I8, INFR_QUANT_NONE, tier);
    ASSERT_NE(nullptr, scalar) << name;
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    std::vector<int8_t> input;
    for (int i = 0; i < 64; ++i) {
        input.push_back(static_cast<int8_t>((i * 43) % 256 - 128));
    }
    input[5] = 127;
    for (uint32_t length : {1U, 3U, 16U, 17U, 64U}) {
        int8_t want = 0;
        int8_t got = 0;
        const void *inputs[1] = {input.data()};
        void *want_out[1] = {&want};
        void *got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        EXPECT_EQ(want, got) << name << " length " << length;
    }
}

void check_leaky(const char *name, infr_dtype dtype, infr_tier tier) {
    const infr_kernel_desc *scalar = cell(name, dtype, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell(name, dtype, INFR_QUANT_NONE, tier);
    ASSERT_NE(nullptr, scalar) << name;
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    const uint32_t length = 64U;
    if (dtype == INFR_DTYPE_F32) {
        std::vector<float> input;
        for (uint32_t i = 0U; i < length; ++i) {
            input.push_back((static_cast<int>(i % 17U) - 8) * 0.25F);
        }
        input[0] = std::numeric_limits<float>::quiet_NaN();
        const float alpha = 0.125F;
        for (uint32_t n : {0U, 1U, 3U, 4U, 5U, 17U, 64U}) {
            std::vector<float> want(n == 0U ? 1U : n, 0.0F);
            std::vector<float> got(n == 0U ? 1U : n, 0.0F);
            const void *inputs[2] = {input.data(), &alpha};
            void *want_out[1] = {want.data()};
            void *got_out[1] = {got.data()};
            ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, nullptr));
            ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, n, nullptr));
            for (uint32_t i = 0U; i < n; ++i) {
                EXPECT_EQ(f32_bits(want[i]), f32_bits(got[i])) << "leaky f32 element " << i;
            }
        }
    } else {
        std::vector<uint16_t> input;
        for (uint32_t i = 0U; i < length; ++i) {
            input.push_back(f16((static_cast<int>(i % 15U) - 7) * 0.25F));
        }
        input[0] = 0x8000U;
        input[1] = 0x7E01U;
        const uint16_t alpha = f16(0.125F);
        for (uint32_t n : {0U, 1U, 3U, 4U, 5U, 17U, 64U}) {
            std::vector<uint16_t> want(n == 0U ? 1U : n, 0U);
            std::vector<uint16_t> got(n == 0U ? 1U : n, 0U);
            const void *inputs[2] = {input.data(), &alpha};
            void *want_out[1] = {want.data()};
            void *got_out[1] = {got.data()};
            ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, nullptr));
            ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, n, nullptr));
            for (uint32_t i = 0U; i < n; ++i) {
                EXPECT_EQ(want[i], got[i]) << "leaky f16 element " << i;
            }
        }
    }
}

void check_invalid_arguments(const char *name, infr_dtype dtype, infr_quant_kind quant,
                             infr_tier tier) {
    const infr_kernel_desc *other = cell(name, dtype, quant, tier);
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, other->fn(nullptr, nullptr, 0U, nullptr)) << name;
}

} // namespace

TEST(KernelParityM2X86, SubMatchesScalarBitwise) {
    check_f32_binary("sub", INFR_TIER_X86);
    check_int8_addsub("sub", INFR_TIER_X86);
}
TEST(KernelParityM2X86, MaximumAndMinimumF32MatchScalarBitwise) {
    check_f32_binary("maximum", INFR_TIER_X86);
    check_f32_binary("minimum", INFR_TIER_X86);
}
TEST(KernelParityM2X86, MaximumAndMinimumF16MatchScalarBitwise) {
    check_f16_binary("maximum", INFR_TIER_X86);
    check_f16_binary("minimum", INFR_TIER_X86);
}
TEST(KernelParityM2X86, MinimumInt8MatchesScalarBitwise) { check_int8_min("minimum", INFR_TIER_X86); }
TEST(KernelParityM2X86, DivMatchesScalarBitwise) {
    check_f32_binary("div", INFR_TIER_X86);
    check_f16_binary("div", INFR_TIER_X86);
}
TEST(KernelParityM2X86, LeakyReluMatchesScalarBitwise) {
    check_leaky("leaky_relu", INFR_DTYPE_F32, INFR_TIER_X86);
    check_leaky("leaky_relu", INFR_DTYPE_F16, INFR_TIER_X86);
}
TEST(KernelParityM2X86, MaxInt8MatchesScalarBitwise) { check_int8_max("max", INFR_TIER_X86); }
TEST(KernelParityM2X86, InvalidArgumentsAreRefused) {
    const infr_kernel_desc *sub_i8 = cell("sub", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_X86);
    if (sub_i8 == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    ASSERT_NE(nullptr, sub_i8);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, sub_i8->fn(nullptr, nullptr, 0U, nullptr));
    int8_t a = 0;
    int8_t b = 0;
    int8_t y = 0;
    const void *i8_inputs[2] = {&a, &b};
    void *i8_outputs[1] = {&y};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, sub_i8->fn(i8_inputs, i8_outputs, 1U, nullptr));
    check_invalid_arguments("sub", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("maximum", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("maximum", INFR_DTYPE_F16, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("minimum", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("minimum", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("minimum", INFR_DTYPE_F16, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("div", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("div", INFR_DTYPE_F16, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("leaky_relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_X86);
    check_invalid_arguments("leaky_relu", INFR_DTYPE_F16, INFR_QUANT_NONE, INFR_TIER_X86);
    const infr_kernel_desc *max_i8 = cell("max", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_X86);
    ASSERT_NE(nullptr, max_i8);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, max_i8->fn(nullptr, nullptr, 0U, nullptr));
    const void *i8_one[1] = {&a};
    void *i8_out[1] = {&y};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, max_i8->fn(i8_one, i8_out, 0U, nullptr));
}

TEST(KernelParityM2Neon, SubInt8MatchesScalarBitwise) { check_int8_addsub("sub", INFR_TIER_ARM_NEON); }
TEST(KernelParityM2Rvv, AddInt8MatchesScalarBitwise) { check_int8_addsub("add", INFR_TIER_RVV); }
TEST(KernelParityM2Rvv, SubInt8MatchesScalarBitwise) { check_int8_addsub("sub", INFR_TIER_RVV); }
