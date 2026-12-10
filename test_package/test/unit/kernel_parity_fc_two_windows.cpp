// The two-window `fc` body, pinned against two single-window calls of the same row.
//
// `pixel_count` lets one call answer two activation windows that share their weight rows. The
// saving is the weight loads -- the single-window body spends 47% of a pass on them -- and the risk
// is that the second window's accumulation differs in some way nobody looks at. It must not: each
// of the sixteen accumulators takes its four products in ascending order inside a pass, exactly as
// the single-window body does, so the paired answer has to be **bit-identical** to the unpaired one.
// That is what this pins, and it is why the verdict is bit equality rather than the relative window
// the fp32 `fc` cell uses elsewhere: the two arms run the same arithmetic in the same order.
//
// Off ARM the row is absent and the case skips -- asking for the row comes first, so a build
// without the tier has nothing to compare rather than a failure to explain.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

const infr_kernel_desc* fc_row(infr_tier tier) {
    return infr_kernel_find("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, tier);
}

bool same_bits(float a, float b) {
    std::uint32_t x = 0U;
    std::uint32_t y = 0U;
    std::memcpy(&x, &a, sizeof x);
    std::memcpy(&y, &b, sizeof y);
    return x == y;
}

TEST(KernelParityFcTwoWindows, PairedCallMatchesTwoSingleCalls) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    const infr_kernel_desc* ref = fc_row(INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, ref) << "the scalar row is the oracle and is always registered";
    EXPECT_EQ(INFR_OK, infr_kernel_register_arm_neon());
    const infr_kernel_desc* row = fc_row(INFR_TIER_ARM_NEON);
    if (row == nullptr) {
        GTEST_SKIP() << "this build carries no arm_neon fc row";
    }

    /* 16 rows and 64 elements: enough rows for the eight-row blocking, and an element count that is
     * a whole number of sixteen-element passes, which is the shape the paired body requires. */
    const std::uint32_t rows = 16U;
    const std::uint32_t n = 64U;
    std::vector<float> wa(n, 0.0F);
    std::vector<float> wb(n, 0.0F);
    std::vector<float> w(static_cast<std::size_t>(rows) * n, 0.0F);
    for (std::uint32_t i = 0U; i < n; ++i) {
        wa[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) * 0.25F;
        wb[i] = static_cast<float>(static_cast<int>(i % 13U) - 6) * 0.5F;
    }
    for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::uint32_t k = 0U; k < n; ++k) {
            w[(static_cast<std::size_t>(r) * n) + k] =
                static_cast<float>(static_cast<int>((r * 7U + k * 3U) % 19U) - 9) * 0.125F;
        }
    }

    /* One call, two windows: `inputs[0]` holds them back to back, the output is window-major. */
    std::vector<float> windows(2U * n, 0.0F);
    std::memcpy(windows.data(), wa.data(), n * sizeof(float));
    std::memcpy(windows.data() + n, wb.data(), n * sizeof(float));
    std::vector<float> paired(2U * rows, 0.0F);
    infr_quant two{};
    two.kind = INFR_QUANT_NONE;
    two.channel_count = rows;
    two.pixel_count = 2U;
    const void* paired_inputs[2] = {windows.data(), w.data()};
    void* paired_out[1] = {paired.data()};
    ASSERT_EQ(INFR_OK, row->fn(paired_inputs, paired_out, n, &two));

    /* The oracle: one call per window, on the same row. */
    infr_quant one{};
    one.kind = INFR_QUANT_NONE;
    one.channel_count = rows;
    one.pixel_count = 1U;
    std::vector<float> single(2U * rows, 0.0F);
    for (std::uint32_t which = 0U; which < 2U; ++which) {
        const void* single_inputs[2] = {windows.data() + (which * n), w.data()};
        void* single_out[1] = {single.data() + (which * rows)};
        ASSERT_EQ(INFR_OK, row->fn(single_inputs, single_out, n, &one));
    }

    std::size_t compared = 0U;
    for (std::size_t i = 0U; i < paired.size(); ++i) {
        ASSERT_TRUE(same_bits(single[i], paired[i]))
            << "element " << i << " differs: paired " << paired[i] << " single " << single[i];
        ++compared;
    }
    /* A run that compared nothing is not evidence; the driver-level rule, restated here because
     * this case builds its own corpus. */
    EXPECT_EQ(2U * rows, compared);
}

TEST(KernelParityFcTwoWindows, PackedLayoutMatchesRowMajorBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    const infr_kernel_desc* ref = fc_row(INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, ref);
    EXPECT_EQ(INFR_OK, infr_kernel_register_arm_neon());
    const infr_kernel_desc* row = fc_row(INFR_TIER_ARM_NEON);
    if (row == nullptr) {
        GTEST_SKIP() << "this build carries no arm_neon fc row";
    }

    const std::uint32_t rows = 16U;
    const std::uint32_t n = 64U;
    std::vector<float> wa(n, 0.0F);
    std::vector<float> wb(n, 0.0F);
    std::vector<float> w(static_cast<std::size_t>(rows) * n, 0.0F);
    for (std::uint32_t i = 0U; i < n; ++i) {
        wa[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) * 0.25F;
        wb[i] = static_cast<float>(static_cast<int>(i % 13U) - 6) * 0.5F;
    }
    for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::uint32_t k = 0U; k < n; ++k) {
            w[(static_cast<std::size_t>(r) * n) + k] =
                static_cast<float>(static_cast<int>((r * 7U + k * 3U) % 19U) - 9) * 0.125F;
        }
    }

    /* The 4x4 tile order `vld4q_f32` de-interleaves: four rows' vectors in sixteen consecutive
     * floats, the exact address the documented layout names. */
    const std::uint32_t k_tiles = n / 4U;
    std::vector<float> packed(static_cast<std::size_t>(rows) * n, 0.0F);
    for (std::uint32_t rb = 0U; rb < rows / 4U; ++rb) {
        for (std::uint32_t kb = 0U; kb < k_tiles; ++kb) {
            for (std::uint32_t k = 0U; k < 4U; ++k) {
                for (std::uint32_t rr = 0U; rr < 4U; ++rr) {
                    packed[(((static_cast<std::size_t>(rb) * k_tiles) + kb) * 16U) + (k * 4U) + rr] =
                        w[((static_cast<std::size_t>(rb) * 4U) + rr) * n + (kb * 4U) + k];
                }
            }
        }
    }

    std::vector<float> windows(2U * n, 0.0F);
    std::memcpy(windows.data(), wa.data(), n * sizeof(float));
    std::memcpy(windows.data() + n, wb.data(), n * sizeof(float));

    infr_quant two{};
    two.kind = INFR_QUANT_NONE;
    two.channel_count = rows;
    two.pixel_count = 2U;
    std::vector<float> plain(2U * rows, 0.0F);
    const void* plain_inputs[2] = {windows.data(), w.data()};
    void* plain_out[1] = {plain.data()};
    ASSERT_EQ(INFR_OK, row->fn(plain_inputs, plain_out, n, &two));

    infr_quant two_packed = two;
    two_packed.weight_layout = INFR_WEIGHT_K_MAJOR_TILE4;
    std::vector<float> tiled(2U * rows, 0.0F);
    const void* tiled_inputs[2] = {windows.data(), packed.data()};
    void* tiled_out[1] = {tiled.data()};
    ASSERT_EQ(INFR_OK, row->fn(tiled_inputs, tiled_out, n, &two_packed));

    for (std::size_t i = 0U; i < plain.size(); ++i) {
        ASSERT_TRUE(same_bits(plain[i], tiled[i])) << "element " << i << " differs";
    }

    /* A packed call whose shape the body cannot answer exactly is refused rather than guessed at.
     *
     * Which shapes those are is a **property of the build**: the AArch64 body is the two-window
     * one and has no single-window packed pass, while the 32-bit body is a single-window one --
     * there the pair cannot be expressed, so `pixel_count` 1 is exactly what it answers (gaps
     * G-643). Asserting one architecture's refusal on the other would be a test that lies about
     * the contract. */
    infr_quant odd = two_packed;
    odd.pixel_count = 1U;
    std::vector<float> small(rows, 0.0F);
    const void* small_inputs[2] = {windows.data(), packed.data()};
    void* small_out[1] = {small.data()};
#if defined(__aarch64__)
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(small_inputs, small_out, n, &odd));
#else
    /* Single window against packed rows: the same answers as the row-major call, bit for bit. */
    ASSERT_EQ(INFR_OK, row->fn(small_inputs, small_out, n, &odd));
    infr_quant one{};
    one.kind = INFR_QUANT_NONE;
    one.channel_count = rows;
    std::vector<float> plain_one(rows, 0.0F);
    const void* one_inputs[2] = {windows.data(), w.data()};
    void* one_out[1] = {plain_one.data()};
    ASSERT_EQ(INFR_OK, row->fn(one_inputs, one_out, n, &one));
    for (std::size_t i = 0U; i < plain_one.size(); ++i) {
        ASSERT_TRUE(same_bits(plain_one[i], small[i])) << "element " << i << " differs";
    }
#endif
}

} // namespace
