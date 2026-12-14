// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file kernel_fc_i4.cpp
 *
 * @brief [en] The **fused** four-bit dot agrees with decoding the matrix first and multiplying
 * afterwards, and it refuses the arguments that would make the group axis a guess.
 * @brief [zh] **融合**的四比特点积，与"先把矩阵解出来再相乘"给出同一个答案；而那些会让组轴变成猜测
 * 的参数，它一律拒绝。
 * @note [en] The two routes are both shipped, on purpose and for different reasons: the materialised
 * one reuses the f32 `fc` and costs `14/B + 1.52` instructions per MAC, the fused one unpacks inside
 * the loop and costs +24.5% over int8. A case that only ran one of them would say nothing about
 * whether they compute the same function -- which is the one thing a reader of the other route needs
 * to know.
 * @note [zh] 两条路都出货，各有各的理由：物化那条复用 f32 的 `fc`，代价是 `14/B + 1.52` 条/MAC；
 * 融合那条在循环里解包，比 int8 多 24.5%。只跑其中一条的用例，说不出"它们算的是不是同一个函数"——
 * 而那正是另一条路的读者唯一需要知道的事。
 * @since 0.1.0
 */

namespace {

struct packed_row {
    std::vector<std::uint8_t> bytes;
    std::vector<float> scales;
};

/* Two codes per byte, low half first, offset by 8 -- the order `measure_int4_decode.c` priced and the
 * one every other four-bit path in this tree reads.
 *
 * 一个字节两个码，低半字节在前、以 8 为偏移——`measure_int4_decode.c` 定过价、也是本树其它四比特
 * 路径都在读的那个顺序。 */
packed_row pack(const std::vector<int>& codes, std::uint32_t group, const std::vector<float>& scales) {
    packed_row row;
    row.bytes.assign((codes.size() + 1U) / 2U, 0U);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        const std::uint8_t nibble = static_cast<std::uint8_t>((codes[i] + 8) & 0xF);
        row.bytes[i / 2U] = static_cast<std::uint8_t>(row.bytes[i / 2U] | (nibble << ((i % 2U) * 4U)));
    }
    row.scales = scales;
    EXPECT_EQ(codes.size() / group, scales.size());
    return row;
}

std::vector<int> make_codes(std::size_t k) {
    std::vector<int> codes(k);
    for (std::size_t i = 0; i < k; ++i) {
        codes[i] = static_cast<int>(i % 16U) - 8;
    }
    return codes;
}

std::vector<float> make_scales(std::size_t groups) {
    std::vector<float> scales(groups);
    for (std::size_t g = 0; g < groups; ++g) {
        scales[g] = 0.02F + 0.001F * static_cast<float>(g);
    }
    return scales;
}

std::vector<float> make_x(std::size_t k) {
    std::vector<float> x(k);
    for (std::size_t i = 0; i < k; ++i) {
        x[i] = static_cast<float>(static_cast<int>(i % 7U) - 3) * 0.25F;
    }
    return x;
}

} // namespace

TEST(KernelFcI4, TheFusedDotAgreesWithDecodingFirst) {
    const std::uint32_t k = 64U;
    const std::uint32_t group = 32U;
    const std::vector<int> codes = make_codes(k);
    const std::vector<float> scales = make_scales(k / group);
    const packed_row row = pack(codes, group, scales);
    const std::vector<float> x = make_x(k);

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    /* Route A: the fused body, through its public entry. */
    float fused = 0.0F;
    ASSERT_EQ(INFR_OK, infr_fc_i4group_f32(x.data(), row.bytes.data(), row.scales.data(), k, group, &fused));

    /* Route B: decode into a float matrix, then multiply -- the shape a graph builds from
     * `dequantize_i4` followed by `fc`.
     *
     * 路线 B：先解成 float 矩阵再相乘——也就是图里 `dequantize_i4` 接 `fc` 的形状。 */
    std::vector<float> decoded(k, 0.0F);
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_GROUP;
    quant.channel_count = group;
    quant.channel_scales = row.scales.data();
    ASSERT_EQ(INFR_OK, infr_dequantize_i4(row.bytes.data(), decoded.data(), k, &quant));
    float decoded_dot = 0.0F;
    for (std::uint32_t i = 0U; i < k; ++i) {
        decoded_dot += x[i] * decoded[i];
    }

    /* The two agree to well under the smallest step a code can move: one scale is 0.02 here, so a
     * mismatch in a nibble, a group or the offset lands far outside this tolerance.
     *
     * 两者相差远小于一个码能挪动的最小一步：这里一个 scale 是 0.02，所以半字节、组号或偏移上的分歧
     * 都落在这个容差之外。 */
    EXPECT_NEAR(decoded_dot, fused, 1e-5F);
}

TEST(KernelFcI4, TheGroupAxisIsLoadBearing) {
    /* The same packed bytes read with two different group sizes are two different functions, and both
     * answers are *plausible* dot products -- which is exactly why the axis has to be pinned by a
     * case rather than trusted. A body that ignored `group` and used one scale for everything could
     * not produce two values here.
     *
     * 同一批打包字节、用两种组大小去读，是两个不同的函数，而两个答案都是**看起来合理**的点积——这
     * 正是组轴必须由用例钉住而不是被信任的原因。一个忽略 `group`、对所有值只用一个 scale 的体，
     * 在这里给不出两个不同的值。
     *
     * What this case deliberately does **not** do: claim the routine catches a table that is too
     * short. It cannot -- an array carries no length, so "one scale per group" is the caller's
     * promise, and `k % group == 0` is the only part of it the routine can check.
     *
     * 本用例刻意**不**做的事：主张例程能抓住过短的表。它抓不住——数组不带长度，所以"每组一个
     * scale"是调用方的承诺，而 `k % group == 0` 是例程唯一能查的那一部分。
     */
    const std::uint32_t k = 64U;
    const std::vector<int> codes = make_codes(k);
    const packed_row row = pack(codes, 32U, make_scales(2U));
    const std::vector<float> x = make_x(k);

    std::vector<float> half_groups = make_scales(4U);
    half_groups[0] = 0.5F;
    half_groups[1] = 0.25F;

    float with_two_groups = 0.0F;
    float with_four_groups = 0.0F;
    ASSERT_EQ(INFR_OK, infr_fc_i4group_f32(x.data(), row.bytes.data(), row.scales.data(), k, 32U, &with_two_groups));
    ASSERT_EQ(INFR_OK, infr_fc_i4group_f32(x.data(), row.bytes.data(), half_groups.data(), k, 16U, &with_four_groups));
    EXPECT_NE(with_two_groups, with_four_groups) << "the group axis must change the answer";
}

TEST(KernelFcI4, RefusesTheArgumentsItCannotCheck) {
    const std::uint32_t k = 64U;
    const std::vector<int> codes = make_codes(k);
    const packed_row row = pack(codes, 32U, make_scales(2U));
    const std::vector<float> x = make_x(k);
    float y = 0.0F;

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_fc_i4group_f32(nullptr, row.bytes.data(), row.scales.data(), k, 32U, &y));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_fc_i4group_f32(x.data(), nullptr, row.scales.data(), k, 32U, &y));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_fc_i4group_f32(x.data(), row.bytes.data(), nullptr, k, 32U, &y));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_fc_i4group_f32(x.data(), row.bytes.data(), row.scales.data(), k, 32U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_fc_i4group_f32(x.data(), row.bytes.data(), row.scales.data(), 0U, 32U, &y));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_fc_i4group_f32(x.data(), row.bytes.data(), row.scales.data(), k, 0U, &y));
    /* 48 is not a multiple of 32: the last group would be half a group, and a table that described it
     * would have to be invented rather than read.
     *
     * 48 不是 32 的倍数：最后一组会是半个组，而描述它的表只能编造而不能读取。 */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_fc_i4group_f32(x.data(), row.bytes.data(), row.scales.data(), 48U, 32U, &y));
}
