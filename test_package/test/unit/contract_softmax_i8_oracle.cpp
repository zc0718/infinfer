// Our int8 softmax against TFLite's own bytes, row by row.
//
// The detector's imported blob differs from TFLite's answer by one step on 294 of 1,024 box bytes,
// and the only curve upstream of a box is the DFL softmax (four nodes, `[1,16,16,4]`, `1/256` out).
// That makes this the biggest single lever left on M7's ④ (G-373), and it makes the question
// narrow: not "is our softmax close", but "does it produce the same integers".
//
// The expectation comes from `emit_softmax_int8_oracle.py`, which builds a one-operator int8 model
// and asks TFLite's interpreter. Nothing here is computed by us: an oracle we wrote would only
// prove that two of our implementations agree.
//
// The assertion is exact now: the transcribed arithmetic answers with TFLite's own bytes on every
// one of the 232, so `kMeasuredDifferingBytes` is 0 and `EXPECT_LE` is an equality in practice. It
// is written as `EXPECT_LE` anyway, because the failure message then names the direction -- the walk
// is only ever supposed to go down.
//
// 我们的 int8 softmax 与 TFLite 自己的字节逐行对拍。导入的 blob 在 1,024 个框字节里有 294 个与
// TFLite 差一步，而框的上游唯一的曲线就是 DFL 的 softmax（4 个节点、`[1,16,16,4]`、输出 `1/256`）。
// 这就是 M7 ④ 上最大的一块（G-373），也把问题缩窄了：不是「我们的 softmax 够不够近」，而是「它给不给同
// 一批整数」。期望值来自 `emit_softmax_int8_oracle.py`——一个单算子 int8 模型 + TFLite 解释器；
// 这里的数没有一个是自己算的。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>

#include <infinfer/infinfer.h>

#include "softmax_i8_oracle.h"

namespace {

constexpr std::size_t kClasses = KAT_SOFTMAX_I8_ORACLE_CLASSES;
constexpr std::size_t kRows = KAT_SOFTMAX_I8_ORACLE_ROWS;

/* The walk: 22 of 232 bytes differed with the table-driven `softmax_row_i8` (each by exactly one
 * step), and 0 with the transcribed reference arithmetic. The number is now the destination rather
 * than the starting point, and it is pinned at zero so no future body can drift back.
 * 走过来的路：用查表式 `softmax_row_i8` 时 232 个字节里有 22 个不同（每个都恰好差一步），换成转写的
 * 参考算术后是 0。现在这个数是**目的地**而不是起点，而且钉在 0 上，后来任何本体都退不回去。 */
constexpr std::size_t kMeasuredDifferingBytes = 0;

} // namespace

TEST(SoftmaxI8Oracle, CountsTheBytesThatDifferFromTflitesOwnSoftmax) {
    std::size_t differing = 0;
    std::size_t worst = 0;
    for (std::size_t row = 0; row < kRows; ++row) {
        const signed char* given = kat_softmax_i8_oracle_pairs + (row * 2U * kClasses);
        const signed char* want = given + kClasses;
        std::int8_t in[kClasses];
        std::int8_t out[kClasses];
        for (std::size_t c = 0; c < kClasses; ++c) {
            in[c] = static_cast<std::int8_t>(given[c]);
        }
        const std::uint32_t dims[2] = {1U, static_cast<std::uint32_t>(kClasses)};
        infr_shape x_shape{};
        infr_shape y_shape{};
        ASSERT_EQ(INFR_OK, infr_shape_init(&x_shape, 2U, dims));
        ASSERT_EQ(INFR_OK, infr_shape_init(&y_shape, 2U, dims));
        infr_tensor x{};
        infr_tensor y{};
        ASSERT_EQ(INFR_OK, infr_tensor_init(&x, in, INFR_DTYPE_I8, &x_shape));
        x.quant.kind = INFR_QUANT_PER_TENSOR;
        x.quant.scale = KAT_SOFTMAX_I8_ORACLE_IN_SCALE;
        x.quant.zero_point = KAT_SOFTMAX_I8_ORACLE_IN_ZERO;
        ASSERT_EQ(INFR_OK, infr_tensor_init(&y, out, INFR_DTYPE_I8, &y_shape));
        y.quant.kind = INFR_QUANT_PER_TENSOR;
        y.quant.scale = KAT_SOFTMAX_I8_ORACLE_OUT_SCALE;
        y.quant.zero_point = KAT_SOFTMAX_I8_ORACLE_OUT_ZERO;

        infr_softmax_params params{};
        params.axis = 1U;
        float scratch[256] = {};
        infr_workspace workspace{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, scratch, sizeof(scratch)));
        const infr_status status = infr_softmax_f32(&x, &params, &y, &workspace);
        ASSERT_EQ(INFR_OK, status) << infr_status_str(status);

        for (std::size_t c = 0; c < kClasses; ++c) {
            const int gap = static_cast<int>(out[c]) - static_cast<int>(want[c]);
            if (gap != 0) {
                ++differing;
                const std::size_t magnitude = static_cast<std::size_t>(std::abs(gap));
                if (magnitude > worst) {
                    worst = magnitude;
                }
            }
        }
    }

    EXPECT_LE(differing, kMeasuredDifferingBytes)
        << "our int8 softmax moved away from TFLite's own bytes; the walk is supposed to go down";
    EXPECT_LE(worst, 1U) << "a two-step gap is a different defect from a rounding difference";
}

/* Every way this arithmetic can decline, each with the argument that makes it decline. The runtime
 * guards most of them before it gets here, which is exactly why they are tested at the kernel: a
 * guard the operator owns cannot be reached through the operator, but it is still the operator's
 * promise, and the wide-row refusal is a range the reference only asserts.
 *
 * 这套算术拒绝的每一条路，都配上让它拒绝的那个参数。运行时在到达这里之前就把大部分挡掉了——这正
 * 是在内核上测它们的理由：算子自己的守卫经由算子反而不可达，但它仍然是算子的承诺，而「太宽的行」
 * 那一条是参考实现只做了断言的范围。
 */
TEST(SoftmaxI8Oracle, RefusesWhatTheReferenceArithmeticCannotExpress) {
    infr_quant good_in{};
    good_in.kind = INFR_QUANT_PER_TENSOR;
    good_in.scale = KAT_SOFTMAX_I8_ORACLE_IN_SCALE;
    good_in.zero_point = KAT_SOFTMAX_I8_ORACLE_IN_ZERO;
    infr_quant good_out{};
    good_out.kind = INFR_QUANT_PER_TENSOR;
    good_out.scale = KAT_SOFTMAX_I8_ORACLE_OUT_SCALE;
    good_out.zero_point = KAT_SOFTMAX_I8_ORACLE_OUT_ZERO;

    std::int8_t row[4] = {0, 1, 2, 3};
    std::int8_t out[4] = {0, 0, 0, 0};

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_i8(nullptr, out, 1U, 4U, &good_in, &good_out));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_i8(row, nullptr, 1U, 4U, &good_in, &good_out));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_i8(row, out, 0U, 4U, &good_in, &good_out));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_i8(row, out, 1U, 0U, &good_in, &good_out));

    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_i8(row, out, 1U, 4U, nullptr, &good_out));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_i8(row, out, 1U, 4U, &good_in, nullptr));

    /* The output convention is the reference's precondition, not a preference: another zero point or
     * another step is a different encoding, and writing it with this arithmetic would be wrong. */
    infr_quant other_zero = good_out;
    other_zero.zero_point = -127;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_i8(row, out, 1U, 4U, &good_in, &other_zero));
    infr_quant other_scale = good_out;
    other_scale.scale = 1.0F / 255.0F;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_i8(row, out, 1U, 4U, &good_in, &other_scale));
    infr_quant per_channel = good_in;
    per_channel.kind = INFR_QUANT_PER_CHANNEL;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_i8(row, out, 1U, 4U, &per_channel, &good_out));
    infr_quant no_scale = good_in;
    no_scale.scale = 0.0F;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_i8(row, out, 1U, 4U, &no_scale, &good_out));

    /* A row of 1024 equal classes accumulates a sum the reference's own final shift cannot express
     * (it asserts `exponent <= 31`); here that is a named refusal rather than an abort. */
    std::int8_t wide[1024];
    std::int8_t wide_out[1024];
    for (std::size_t i = 0; i < 1024U; ++i) {
        wide[i] = 0;
        wide_out[i] = 0;
    }
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_i8(wide, wide_out, 1U, 1024U, &good_in, &good_out));

    /* And the row that fits is still answered. */
    EXPECT_EQ(INFR_OK, infr_softmax_i8(row, out, 1U, 4U, &good_in, &good_out));
}
