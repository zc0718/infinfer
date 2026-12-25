// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file
 * @brief [en] Parity of the x86, NEON and RVV binary16 cells against their scalar reference.
 * @brief [zh] x86、NEON 与 RVV binary16 格对拍标量参考。
 * @note [en] add, mul, relu, scale and max are elementwise or order-preserving; their parity is
 *            asserted bit for bit. fc accumulates each output row in ascending order on x86/NEON
 *            and uses lane partial sums on RVV, so the RVV row uses the float window.
 * @note [zh] add、mul、relu、scale 与 max 是逐元素或保序的，判据是逐位相同。fc 在 x86/NEON 上按
 *            升序累加每行，在 RVV 上使用车道部分和，因此 RVV 行用浮点窗口判定。
 * @since 0.1.0
 */

namespace {

uint16_t to_f16(float value) { return infr_f16_from_f32(value); }
float to_f32(uint16_t bits) { return infr_f16_to_f32(bits); }

const infr_kernel_desc *cell(const char *name, infr_tier tier) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    return infr_kernel_find(name, INFR_DTYPE_F16, INFR_QUANT_NONE, tier);
}

void check_relu(infr_tier tier) {
    const infr_kernel_desc *scalar = cell("relu", INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell("relu", tier);
    ASSERT_NE(nullptr, scalar);
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    const uint16_t raw[] = {0x0000U, 0x8000U, 0x0001U, 0x8001U, 0x3C00U, 0xBC00U,
                            0x7C00U, 0xFC00U, 0x7E01U, 0xFE01U, 0x3800U, 0xB800U};
    std::vector<uint16_t> input(raw, raw + sizeof(raw) / sizeof(raw[0]));
    for (uint32_t i = 0U; i < 64U; ++i) {
        input.push_back(to_f16((static_cast<int>(i % 17U) - 8) * 0.25F));
    }
    for (uint32_t length : {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U}) {
        std::vector<uint16_t> want(length == 0U ? 1U : length, 0U);
        std::vector<uint16_t> got(length == 0U ? 1U : length, 0U);
        const void *inputs[1] = {input.data()};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        for (uint32_t i = 0U; i < length; ++i) {
            EXPECT_EQ(want[i], got[i]) << "relu element " << i << " length " << length;
        }
    }
}

void check_binary(const char *name, infr_tier tier) {
    const infr_kernel_desc *scalar = cell(name, INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell(name, tier);
    ASSERT_NE(nullptr, scalar) << name;
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    std::vector<uint16_t> a;
    std::vector<uint16_t> b;
    for (uint32_t i = 0U; i < 64U; ++i) {
        a.push_back(to_f16((static_cast<int>(i % 13U) - 6) * 0.25F));
        b.push_back(to_f16((static_cast<int>((i * 3U) % 11U) - 5) * 0.5F));
    }
    a[0] = 0x7C00U; /* +inf */
    b[0] = to_f16(-1.0F);
    a[1] = 0x8000U; /* -0 */
    b[1] = 0x0000U; /* +0 */
    for (uint32_t length : {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U}) {
        std::vector<uint16_t> want(length == 0U ? 1U : length, 0U);
        std::vector<uint16_t> got(length == 0U ? 1U : length, 0U);
        const void *inputs[2] = {a.data(), b.data()};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        for (uint32_t i = 0U; i < length; ++i) {
            EXPECT_EQ(want[i], got[i]) << name << " element " << i << " length " << length;
        }
    }
}

void check_scale(infr_tier tier) {
    const infr_kernel_desc *scalar = cell("scale", INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell("scale", tier);
    ASSERT_NE(nullptr, scalar);
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    std::vector<uint16_t> input;
    for (uint32_t i = 0U; i < 64U; ++i) {
        input.push_back(to_f16((static_cast<int>(i % 15U) - 7) * 0.25F));
    }
    const uint16_t factor = to_f16(0.125F);
    for (uint32_t length : {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U}) {
        std::vector<uint16_t> want(length == 0U ? 1U : length, 0U);
        std::vector<uint16_t> got(length == 0U ? 1U : length, 0U);
        const void *inputs[2] = {input.data(), &factor};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        for (uint32_t i = 0U; i < length; ++i) {
            EXPECT_EQ(want[i], got[i]) << "scale element " << i << " length " << length;
        }
    }
}

void check_max(infr_tier tier) {
    const infr_kernel_desc *scalar = cell("max", INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell("max", tier);
    ASSERT_NE(nullptr, scalar);
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    std::vector<uint16_t> input;
    for (uint32_t i = 0U; i < 64U; ++i) {
        input.push_back(to_f16((static_cast<int>((i * 5U) % 23U) - 11) * 0.25F));
    }
    input[3] = to_f16(8.0F);
    for (uint32_t length : {1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U}) {
        std::vector<uint16_t> want(1U, 0U);
        std::vector<uint16_t> got(1U, 0U);
        const void *inputs[1] = {input.data()};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        EXPECT_EQ(want[0], got[0]) << "max length " << length;
    }
}

void check_sum(infr_tier tier) {
    const infr_kernel_desc *scalar = cell("sum", INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell("sum", tier);
    ASSERT_NE(nullptr, scalar);
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    std::vector<uint16_t> input;
    for (uint32_t i = 0U; i < 64U; ++i) {
        input.push_back(to_f16(static_cast<float>(static_cast<int>(i % 19U) - 9)));
    }
    for (uint32_t length : {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U}) {
        std::vector<uint16_t> want(1U, 0U);
        std::vector<uint16_t> got(1U, 0U);
        const void *inputs[1] = {input.data()};
        void *want_out[1] = {want.data()};
        void *got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, nullptr));
        EXPECT_EQ(want[0], got[0]) << "sum length " << length;
    }
}

void check_invalid_arguments(const char *name, infr_tier tier) {
    const infr_kernel_desc *scalar = cell(name, INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell(name, tier);
    ASSERT_NE(nullptr, scalar) << name;
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(nullptr, nullptr, 0U, nullptr)) << name;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, other->fn(nullptr, nullptr, 0U, nullptr)) << name;
}

void check_fc(infr_tier tier, bool exact) {
    const infr_kernel_desc *scalar = cell("fc", INFR_TIER_SCALAR);
    const infr_kernel_desc *other = cell("fc", tier);
    ASSERT_NE(nullptr, scalar);
    if (other == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    for (uint32_t rows : {1U, 2U, 3U, 4U, 5U, 8U}) {
        for (uint32_t length : {0U, 1U, 3U, 4U, 5U, 17U}) {
            std::vector<uint16_t> x(64U, 0U);
            std::vector<uint16_t> w(64U * 8U, 0U);
            for (uint32_t i = 0U; i < length; ++i) {
                x[i] = to_f16((static_cast<int>(i % 9U) - 4) * 0.25F);
                for (uint32_t r = 0U; r < rows; ++r) {
                    w[r * length + i] = to_f16((static_cast<int>((i + r) % 7U) - 3) * 0.125F);
                }
            }
            std::vector<uint16_t> want(rows, 0U);
            std::vector<uint16_t> got(rows, 0U);
            infr_quant quant{};
            quant.kind = INFR_QUANT_NONE;
            quant.channel_count = rows;
            const void *inputs[2] = {x.data(), w.data()};
            void *want_out[1] = {want.data()};
            void *got_out[1] = {got.data()};
            ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, &quant));
            ASSERT_EQ(INFR_OK, other->fn(inputs, got_out, length, &quant));
            for (uint32_t r = 0U; r < rows; ++r) {
                if (exact) {
                    EXPECT_EQ(want[r], got[r]) << "fc row " << r << " length " << length;
                } else {
                    EXPECT_NEAR(to_f32(got[r]), to_f32(want[r]), 0.02F)
                        << "fc row " << r << " length " << length;
                }
            }
        }
    }
}

} // namespace

TEST(KernelParityFp16X86, ReluF16MatchesScalarBitwise) { check_relu(INFR_TIER_X86); }
TEST(KernelParityFp16X86, AddF16MatchesScalarBitwise) { check_binary("add", INFR_TIER_X86); }
TEST(KernelParityFp16X86, MulF16MatchesScalarBitwise) { check_binary("mul", INFR_TIER_X86); }
TEST(KernelParityFp16X86, ScaleF16MatchesScalarBitwise) { check_scale(INFR_TIER_X86); }
TEST(KernelParityFp16X86, MaxF16MatchesScalarBitwise) { check_max(INFR_TIER_X86); }
TEST(KernelParityFp16X86, SumF16MatchesScalarOnExactIntegers) { check_sum(INFR_TIER_X86); }
TEST(KernelParityFp16X86, FcF16MatchesScalarBitwise) { check_fc(INFR_TIER_X86, true); }
TEST(KernelParityFp16X86, InvalidArgumentsAreRefused) {
    const infr_kernel_desc *x86_max = cell("max", INFR_TIER_X86);
    if (x86_max == nullptr) {
        GTEST_SKIP() << "requested tier is absent in this build";
    }
    for (const char *name : {"relu", "add", "mul", "scale", "max", "sum", "fc"}) {
        check_invalid_arguments(name, INFR_TIER_X86);
    }
    const infr_kernel_desc *scalar_max = cell("max", INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, scalar_max);
    ASSERT_NE(nullptr, x86_max);
    uint16_t value = 0U;
    const void *inputs[1] = {&value};
    void *outputs[1] = {&value};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar_max->fn(inputs, outputs, 0U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, x86_max->fn(inputs, outputs, 0U, nullptr));
    const infr_kernel_desc *copy = cell("copy", INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, copy);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, copy->fn(nullptr, nullptr, 0U, nullptr));
    EXPECT_EQ(INFR_OK, copy->fn(inputs, outputs, 0U, nullptr));
}

TEST(KernelParityFp16Neon, ReluF16MatchesScalarBitwise) { check_relu(INFR_TIER_ARM_NEON); }
TEST(KernelParityFp16Neon, AddF16MatchesScalarBitwise) { check_binary("add", INFR_TIER_ARM_NEON); }
TEST(KernelParityFp16Neon, MulF16MatchesScalarBitwise) { check_binary("mul", INFR_TIER_ARM_NEON); }
TEST(KernelParityFp16Neon, ScaleF16MatchesScalarBitwise) { check_scale(INFR_TIER_ARM_NEON); }
TEST(KernelParityFp16Neon, MaxF16MatchesScalarBitwise) { check_max(INFR_TIER_ARM_NEON); }
TEST(KernelParityFp16Neon, SumF16MatchesScalarOnExactIntegers) { check_sum(INFR_TIER_ARM_NEON); }
TEST(KernelParityFp16Neon, FcF16MatchesScalarBitwise) { check_fc(INFR_TIER_ARM_NEON, true); }

TEST(KernelParityFp16Rvv, ReluF16MatchesScalarBitwise) { check_relu(INFR_TIER_RVV); }
TEST(KernelParityFp16Rvv, AddF16MatchesScalarBitwise) { check_binary("add", INFR_TIER_RVV); }
TEST(KernelParityFp16Rvv, MulF16MatchesScalarBitwise) { check_binary("mul", INFR_TIER_RVV); }
TEST(KernelParityFp16Rvv, ScaleF16MatchesScalarBitwise) { check_scale(INFR_TIER_RVV); }
TEST(KernelParityFp16Rvv, MaxF16MatchesScalarBitwise) { check_max(INFR_TIER_RVV); }
TEST(KernelParityFp16Rvv, SumF16MatchesScalarOnExactIntegers) { check_sum(INFR_TIER_RVV); }
TEST(KernelParityFp16Rvv, FcF16MatchesScalarWithinWindow) { check_fc(INFR_TIER_RVV, false); }
