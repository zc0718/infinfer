// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] Rotary position embedding, against the definition written out in `double`.
 * @brief [zh] 旋转位置编码，对着用 `double` 写出的定义比。
 * @note [en] Two properties are pinned, and they catch different mistakes. The elementwise comparison
 *            catches an indexing error; the magnitude check catches a sign error, because a rotation
 *            preserves `|(x_lo, x_hi)|` and nothing else in the formula does.
 * @note [zh] 钉住两条性质，它们抓的错不一样。逐元素比较抓索引错误；长度检查抓符号错误，因为旋转保持
 *            `|(x_lo, x_hi)|`，而公式里别的改动都不保持它。
 * @note [en] The tables follow the convention the operator documents: the two halves of a row hold the
 *            **same** angle, which is what makes the pair a rotation rather than an arbitrary linear
 *            map. A test table with different halves would still compare equal against a reference,
 *            and would be testing a different operator.
 * @note [zh] 角度表遵循算子文档写下的约定：一行的两个半区是**同一个**角，这正是这对元素构成旋转、而
 *            不是任意线性映射的原因。两个半区取不同值的测试表照样能和参考实现比得一样，但那样测的是
 *            另一个算子。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kPositions = 2;
constexpr std::uint32_t kHeads = 2;
constexpr std::uint32_t kDim = 4;
constexpr std::uint32_t kHalf = kDim / 2;
constexpr std::size_t kElements = static_cast<std::size_t>(kPositions) * kHeads * kDim;

/* Position 0 is angle 0 -- an exact identity, so a table that is looked up at the wrong position
 * shows up as "position 0 already rotated". Position 1 is a real rotation with exactly
 * representable `cos^2 + sin^2 = 1`: `0.6^2 + 0.8^2` and `0.8^2 + 0.6^2`.
 *
 * 位置 0 是角 0——精确的恒等，于是"表取错了位置"就表现为"位置 0 已经被转过了"。位置 1 是一次真正的
 * 旋转，且 `cos^2 + sin^2 = 1` 精确成立：`0.6^2 + 0.8^2` 与 `0.8^2 + 0.6^2`。 */
constexpr float kCos[kPositions * kDim] = {1.0F, 1.0F, 1.0F, 1.0F, 0.6F, 0.8F, 0.6F, 0.8F};
constexpr float kSin[kPositions * kDim] = {0.0F, 0.0F, 0.0F, 0.0F, 0.8F, -0.6F, 0.8F, -0.6F};

std::vector<double> rope_reference(const std::vector<double>& input) {
    std::vector<double> out(input.size(), 0.0);
    for (std::uint32_t p = 0; p < kPositions; ++p) {
        for (std::uint32_t h = 0; h < kHeads; ++h) {
            const std::size_t base = (((std::size_t)p * kHeads) + h) * kDim;
            for (std::uint32_t i = 0; i < kHalf; ++i) {
                const double lower_cos = kCos[(p * kDim) + i];
                const double lower_sin = kSin[(p * kDim) + i];
                const double upper_cos = kCos[(p * kDim) + kHalf + i];
                const double upper_sin = kSin[(p * kDim) + kHalf + i];
                const double lower = input[base + i];
                const double upper = input[base + kHalf + i];
                out[base + i] = (lower * lower_cos) - (upper * lower_sin);
                out[base + kHalf + i] = (upper * upper_cos) + (lower * upper_sin);
            }
        }
    }
    return out;
}

} // namespace

TEST(Rope, RotatesEachHeadAgainstItsOwnHalves) {
    /* The element count is asserted against the shape before anything else runs: a short vector
     * would make the operator write past its end, and the symptom of that is a crash somewhere
     * unconnected rather than a failing expectation here.
     *
     * 元素个数在其它一切之前就对着形状断言：向量短了，算子会写出它的末尾，而症状是别处崩掉，而不是
     * 这里一条失败的期望。 */
    std::vector<float> input{1.0F,  2.0F, 3.0F, 4.0F,  -1.0F, 0.5F, 2.5F,  -3.5F,
                             0.25F, 1.5F, 4.0F, -2.0F, 3.0F,  0.5F, -1.0F, 2.0F};
    ASSERT_EQ(kElements, input.size());
    std::vector<float> cos_table(std::begin(kCos), std::end(kCos));
    std::vector<float> sin_table(std::begin(kSin), std::end(kSin));

    const std::uint32_t input_dims[3] = {kPositions, kHeads, kDim};
    const std::uint32_t table_dims[2] = {kPositions, kDim};
    infr_shape input_shape{};
    infr_shape table_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&input_shape, 3U, input_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&table_shape, 2U, table_dims));

    infr_tensor input_tensor{};
    infr_tensor cos_tensor{};
    infr_tensor sin_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&input_tensor, input.data(), INFR_DTYPE_F32, &input_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&cos_tensor, cos_table.data(), INFR_DTYPE_F32, &table_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&sin_tensor, sin_table.data(), INFR_DTYPE_F32, &table_shape));
    std::vector<float> out(kElements, 0.0F);
    infr_tensor out_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out.data(), INFR_DTYPE_F32, &input_shape));

    infr_rope_params params{};
    params.positions = kPositions;
    alignas(8) std::uint8_t workspace_bytes[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_rope_f32(&input_tensor, &cos_tensor, &sin_tensor, &params, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    std::vector<double> exact(input.begin(), input.end());
    const auto reference = rope_reference(exact);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_NEAR(reference[i], static_cast<double>(out[i]), 1e-6) << "element " << i;
    }

    /* Position 0 is angle 0, so it must come back untouched -- the cheapest way to see that the
     * tables are indexed by position at all.
     *
     * 位置 0 是角 0，必须原样返回——这是"表到底有没有按位置索引"最便宜的判据。 */
    for (std::uint32_t h = 0; h < kHeads; ++h) {
        for (std::uint32_t i = 0; i < kDim; ++i) {
            const std::size_t at = ((std::size_t)h * kDim) + i;
            EXPECT_EQ(input[at], out[at]) << "head " << h << " element " << i;
        }
    }

    /* A rotation preserves each pair's length: `|(x_lo, x_hi)| == |(out_lo, out_hi)|`. A sign error
     * in either sine term leaves every number plausible and breaks exactly this.
     *
     * 旋转保持每一对的长度：`|(x_lo, x_hi)| == |(out_lo, out_hi)|`。任何一个正弦项写错符号，数字都
     * 照样合理，而恰好破坏这一条。 */
    for (std::uint32_t p = 0; p < kPositions; ++p) {
        for (std::uint32_t h = 0; h < kHeads; ++h) {
            const std::size_t base = (((std::size_t)p * kHeads) + h) * kDim;
            for (std::uint32_t i = 0; i < kHalf; ++i) {
                const double before = std::hypot((double)input[base + i], (double)input[base + kHalf + i]);
                const double after = std::hypot((double)out[base + i], (double)out[base + kHalf + i]);
                EXPECT_NEAR(before, after, 1e-5) << "pair " << i << " head " << h << " position " << p;
            }
        }
    }

    /* The tables may be longer than the call needs, and `start` says which row to begin at: a decode
     * step passes `positions = 1` with the row of the token it is producing. Two rows are prepended
     * here so that `start = 2` must land on the row that used to be row 0.
     *
     * 表可以比本次调用需要的长，`start` 指定从哪一行开始：解码一步传 `positions = 1`，以及它正在
     * 生成的那个词所在的行。这里在前面塞两行，于是 `start = 2` 必须正好落在原来第 0 行的位置。 */
    std::vector<float> padded_cos{9.0F, 9.0F, 9.0F, 9.0F, 9.0F, 9.0F, 9.0F, 9.0F};
    std::vector<float> padded_sin(padded_cos.size(), 7.0F);
    padded_cos.insert(padded_cos.end(), std::begin(kCos), std::end(kCos));
    padded_sin.insert(padded_sin.end(), std::begin(kSin), std::end(kSin));
    const std::uint32_t padded_dims[2] = {kPositions + 2U, kDim};
    infr_shape padded_shape{};
    infr_tensor padded_cos_tensor{};
    infr_tensor padded_sin_tensor{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&padded_shape, 2U, padded_dims));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&padded_cos_tensor, padded_cos.data(), INFR_DTYPE_F32, &padded_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&padded_sin_tensor, padded_sin.data(), INFR_DTYPE_F32, &padded_shape));
    std::vector<float> shifted(kElements, 0.0F);
    infr_tensor shifted_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&shifted_tensor, shifted.data(), INFR_DTYPE_F32, &input_shape));
    infr_rope_params offset_params = params;
    offset_params.start = 2U;
    ASSERT_EQ(INFR_OK, infr_rope_f32(&input_tensor, &padded_cos_tensor, &padded_sin_tensor, &offset_params,
                                     &shifted_tensor, &workspace));
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_EQ(out[i], shifted[i]) << "element " << i;
    }
    /* A start that would read past the table is refused rather than clamped. */
    /* 会读到表外的 `start` 被拒绝，而不是被夹住。 */
    offset_params.start = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_rope_f32(&input_tensor, &cos_tensor, &sin_tensor, &offset_params, &out_tensor, &workspace));

    /* An odd `dim` has no halves to rotate between, and a table whose position count disagrees is
     * refused rather than read past.
     *
     * 奇数 `dim` 没有可以互相旋转的两个半区；位置数不符的角度表被拒绝，而不是读越界。 */
    const std::uint32_t odd_dims[3] = {kPositions, kHeads, kDim - 1U};
    infr_shape odd_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&odd_shape, 3U, odd_dims));
    std::vector<float> odd(static_cast<std::size_t>(kPositions) * kHeads * (kDim - 1U), 0.0F);
    infr_tensor odd_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&odd_tensor, odd.data(), INFR_DTYPE_F32, &odd_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_rope_f32(&odd_tensor, &cos_tensor, &sin_tensor, &params, &odd_tensor, &workspace));
    infr_rope_params wrong = params;
    wrong.positions = kPositions + 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_rope_f32(&input_tensor, &cos_tensor, &sin_tensor, &wrong, &out_tensor, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    /* A workspace that cannot hold one rotated half is refused **before** anything is written, and
     * the refusal releases what it took: the caller's `used` is untouched either way, which is how
     * the two refusals above and this one can all be checked on the same workspace.
     *
     * 放不下一个旋转半区的临时区在任何写入之前就被拒绝，且拒绝会归还它取走的东西：无论如何调用方的
     * `used` 不变，这正是上面两个拒绝与本条能在同一块临时区上逐一检查的原因。 */
    alignas(8) std::uint8_t tiny_bytes[8] = {};
    infr_workspace tiny{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&tiny, tiny_bytes, sizeof(tiny_bytes)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_rope_f32(&input_tensor, &cos_tensor, &sin_tensor, &params, &out_tensor, &tiny));
    EXPECT_EQ(0U, infr_workspace_used(&tiny));

    /* A NULL argument is refused by name rather than dereferenced, and a non-fp32 tensor is
     * unsupported rather than silently reinterpreted.
     *
     * NULL 参数按名字拒绝而不是解引用；非 fp32 张量报告不支持，而不是被悄悄重新解释。 */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_rope_f32(nullptr, &cos_tensor, &sin_tensor, &params, &out_tensor, &workspace));
    const std::uint32_t half_dims[3] = {kPositions, kHeads, kDim};
    infr_shape half_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&half_shape, 3U, half_dims));
    std::vector<std::int8_t> quantised(kElements, 0);
    infr_tensor half_tensor{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&half_tensor, quantised.data(), INFR_DTYPE_I8, &half_shape));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_rope_f32(&half_tensor, &cos_tensor, &sin_tensor, &params, &out_tensor, &workspace));
}
