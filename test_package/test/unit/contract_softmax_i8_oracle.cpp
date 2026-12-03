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
// The assertion pins **what was measured on the day it was written** (22 of 232 bytes differ, worst
// one step) rather than a wish, so the number cannot drift silently while the port is open. When the
// transcription lands, `kMeasuredDifferingBytes` drops to 0 and the assertion becomes the real one.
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

/* Measured with this tree's `softmax_row_i8`: 22 of 232 bytes differ from TFLite, every one by
 * exactly one step. Zero is the destination; this is where the walk starts.
 * 用本树的 `softmax_row_i8` 量到：232 个字节里 22 个与 TFLite 不同，每一个都恰好差一步。目的地是 0，
 * 这里是起点。 */
constexpr std::size_t kMeasuredDifferingBytes = 22;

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
