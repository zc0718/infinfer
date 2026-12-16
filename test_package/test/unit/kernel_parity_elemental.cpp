// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @brief [en] The four elemental cells B1 adds: `sub`, `maximum`, `minimum`, `div`
 *            (census keys `sub/fp32/none/scalar` and its three siblings).
 * @brief [zh] B1 新增的四个逐元素格：`sub`、`maximum`、`minimum`、`div`
 *            （census 键 `sub/fp32/none/scalar` 及其三个同类）。
 * @note [en] Why one file instead of four: the four bodies differ by one operator, and what each
 *            one needs proven is not "it computes" but the three properties a front end leans on
 *            -- agreement with a double reference, the operand order (`sub` and `div` are not
 *            commutative, and an importer that swaps them gets a model that runs and is wrong),
 *            and the edge behaviour that a clamp or a normalisation actually depends on.
 * @note [zh] 为什么一个文件而不是四个：四个体只差一个运算符，而每一个要证的不是"能算"，而是前端
 *            真正依赖的三条性质——与 double 参考一致、操作数顺序（`sub`/`div` 不可交换，导入器对调
 *            它们会得到一个能跑但处处错的模型）、以及夹取与归一化真正依赖的边界行为。
 * @note [en] The clamp pair is checked against **propagating** NaN semantics on purpose: that is
 *            the difference between our body and `fmaxf`, and a test written the other way round
 *            would pass for a body we deliberately did not write.
 * @note [zh] 夹取对是刻意按 **NaN 传播** 语义检查的：这正是我们的体与 `fmaxf` 的区别，若按另一种
 *            写法测，一个我们故意没写的体会照样通过。
 * @since 0.1.0
 */

namespace {

const infr_kernel_desc* scalar_row(const char* name) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    return infr_kernel_find(name, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
}

/* The five-element sample every case uses: it carries a negative, a zero, a positive, a value
 * smaller than one, and one large enough that `float` cannot represent it exactly, so a body that
 * rounds differently or drops a sign shows up in the comparison rather than in a comment.
 *
 * 每个用例共用的五点样本：一个负数、一个零、一个正数、一个小于 1 的值、一个 float 表示不精确的
 * 大值——于是舍入方式不同或丢了符号的体会在比较里暴露，而不是只在注释里。 */
const float kA[5] = {1.5F, -2.25F, 0.0F, 0.75F, 1e7F};
const float kB[5] = {-0.5F, 0.25F, 0.0F, 4.0F, 3.0F};

} // namespace

TEST(KernelParityElemental, SubMatchesDoubleReference) {
    const infr_kernel_desc* row = scalar_row("sub");
    ASSERT_NE(nullptr, row) << "sub/fp32/none/scalar is not registered";

    float want[5];
    for (int i = 0; i < 5; ++i) {
        want[i] = static_cast<float>(static_cast<double>(kA[i]) - static_cast<double>(kB[i]));
    }
    float got[5] = {};
    const void* inputs[2] = {kA, kB};
    void* outputs[1] = {got};

    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 5, nullptr));
    infr_test::expect_float_buffers_near(want, got, 5, "sub fp32");
}

TEST(KernelParityElemental, SubIsNotCommutative) {
    /* `a - b` and `b - a` differ everywhere the two inputs differ, and a body that subtracted in
     * the wrong order would still agree with a reference written the same wrong way -- so this
     * case states the asymmetry instead of relying on the sample being asymmetric by accident.
     *
     * `a - b` 与 `b - a` 在每个不相等的位置上都不同；而一个减反了的体，若参考也按同样方式写错，
     * 照样会一致——所以这条用例直接把不对称写出来，而不是指望样本碰巧不对称。 */
    const infr_kernel_desc* row = scalar_row("sub");
    ASSERT_NE(nullptr, row);

    float forward[2] = {3.0F, 10.0F};
    float backward[2] = {2.0F, 0.0F};
    const void* forward_inputs[2] = {kA, kB};
    const void* backward_inputs[2] = {kB, kA};
    void* forward_outputs[1] = {forward};
    void* backward_outputs[1] = {backward};

    ASSERT_EQ(INFR_OK, row->fn(forward_inputs, forward_outputs, 1, nullptr));
    ASSERT_EQ(INFR_OK, row->fn(backward_inputs, backward_outputs, 1, nullptr));
    EXPECT_NE(forward[0], backward[0]);
    EXPECT_FLOAT_EQ(2.0F, forward[0]);
    EXPECT_FLOAT_EQ(-2.0F, backward[0]);
}

TEST(KernelParityElemental, MaximumMatchesDoubleReference) {
    const infr_kernel_desc* row = scalar_row("maximum");
    ASSERT_NE(nullptr, row) << "maximum/fp32/none/scalar is not registered";

    float want[5];
    for (int i = 0; i < 5; ++i) {
        want[i] =
            static_cast<float>(static_cast<double>(kA[i]) >= static_cast<double>(kB[i]) ? static_cast<double>(kA[i])
                                                                                        : static_cast<double>(kB[i]));
    }
    float got[5] = {};
    const void* inputs[2] = {kA, kB};
    void* outputs[1] = {got};

    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 5, nullptr));
    infr_test::expect_float_buffers_near(want, got, 5, "maximum fp32");
}

TEST(KernelParityElemental, MaximumPropagatesNaN) {
    /* The clamp that turns a ReLU into a ReLU6 is `minimum(maximum(x, 0), 6)`. If the NaN were
     * swallowed -- which is what `fmaxf` does -- a diverging model would come out with a finite
     * number and nobody would ever see the divergence.
     *
     * 把 ReLU 变成 ReLU6 的夹取是 `minimum(maximum(x, 0), 6)`。若 NaN 被吞掉（`fmaxf` 的行为），
     * 一个发散的模型会输出一个有限数，而发散本身再也看不见。 */
    const infr_kernel_desc* row = scalar_row("maximum");
    ASSERT_NE(nullptr, row);

    const float nan_operand[1] = {std::numeric_limits<float>::quiet_NaN()};
    const float finite[1] = {1.0F};
    float got_nan_first[1] = {};
    float got_nan_second[1] = {};
    const void* nan_first[2] = {nan_operand, finite};
    const void* nan_second[2] = {finite, nan_operand};
    void* out_first[1] = {got_nan_first};
    void* out_second[1] = {got_nan_second};

    ASSERT_EQ(INFR_OK, row->fn(nan_first, out_first, 1, nullptr));
    ASSERT_EQ(INFR_OK, row->fn(nan_second, out_second, 1, nullptr));
    EXPECT_TRUE(std::isnan(got_nan_first[0])) << "NaN first operand was swallowed";
    EXPECT_TRUE(std::isnan(got_nan_second[0])) << "NaN second operand was swallowed";
}

TEST(KernelParityElemental, MinimumMatchesDoubleReference) {
    const infr_kernel_desc* row = scalar_row("minimum");
    ASSERT_NE(nullptr, row) << "minimum/fp32/none/scalar is not registered";

    float want[5];
    for (int i = 0; i < 5; ++i) {
        want[i] =
            static_cast<float>(static_cast<double>(kA[i]) <= static_cast<double>(kB[i]) ? static_cast<double>(kA[i])
                                                                                        : static_cast<double>(kB[i]));
    }
    float got[5] = {};
    const void* inputs[2] = {kA, kB};
    void* outputs[1] = {got};

    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 5, nullptr));
    infr_test::expect_float_buffers_near(want, got, 5, "minimum fp32");
}

TEST(KernelParityElemental, MinimumPropagatesNaN) {
    const infr_kernel_desc* row = scalar_row("minimum");
    ASSERT_NE(nullptr, row);

    const float nan_operand[1] = {std::numeric_limits<float>::quiet_NaN()};
    const float finite[1] = {1.0F};
    float got[2] = {};
    const void* nan_first[2] = {nan_operand, finite};
    const void* nan_second[2] = {finite, nan_operand};
    void* out_first[1] = {&got[0]};
    void* out_second[1] = {&got[1]};

    ASSERT_EQ(INFR_OK, row->fn(nan_first, out_first, 1, nullptr));
    ASSERT_EQ(INFR_OK, row->fn(nan_second, out_second, 1, nullptr));
    EXPECT_TRUE(std::isnan(got[0])) << "NaN first operand was swallowed";
    EXPECT_TRUE(std::isnan(got[1])) << "NaN second operand was swallowed";
}

TEST(KernelParityElemental, MinimumInt8KeepsOrdering) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    const infr_kernel_desc* row =
        infr_kernel_find("minimum", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row) << "minimum/int8/none/scalar is not registered";

    const std::int8_t a[6] = {127, -128, 0, 5, -7, 42};
    const std::int8_t b[6] = {-128, 127, -1, 5, 3, -9};
    std::int8_t got[6] = {};
    const void* inputs[2] = {a, b};
    void* outputs[1] = {got};
    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 6U, nullptr));
    for (int i = 0; i < 6; ++i) {
        const std::int8_t expected = a[i] <= b[i] ? a[i] : b[i];
        EXPECT_EQ(static_cast<int>(expected), static_cast<int>(got[i])) << "element " << i;
    }
    EXPECT_EQ(5, static_cast<int>(got[3])) << "a tie goes to inputs[0]";
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(nullptr, outputs, 6U, nullptr));
    const void* no_b[2] = {a, nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(no_b, outputs, 6U, nullptr));
    void* no_output[1] = {nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, no_output, 6U, nullptr));
}

TEST(KernelParityElemental, DivMatchesDoubleReference) {
    const infr_kernel_desc* row = scalar_row("div");
    ASSERT_NE(nullptr, row) << "div/fp32/none/scalar is not registered";

    float want[5];
    for (int i = 0; i < 5; ++i) {
        want[i] = static_cast<float>(static_cast<double>(kA[i]) / static_cast<double>(kB[i]));
    }
    float got[5] = {};
    const void* inputs[2] = {kA, kB};
    void* outputs[1] = {got};

    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 5, nullptr));
    infr_test::expect_float_buffers_near(want, got, 5, "div fp32");
}

TEST(KernelParityElemental, DivHasIeeeEdges) {
    /* The three edges a normalisation step can actually reach, each asserted rather than assumed:
     * `x/0` is an infinity (not a trap, not a saturation), `0/0` is a NaN, and a negative dividend
     * keeps its sign. A body that guarded the divide "for safety" would fail all three, which is
     * the point -- the guard would silently change the arithmetic of every model that uses it.
     *
     * 归一化那一步真正会碰到的三个边界，逐条断言而不是默认：`x/0` 得无穷（不陷、不饱和）、
     * `0/0` 得 NaN、被除数为负时符号保留。加了"保险"保护的体会让这三条全部失败，而这正是要点
     * ——那个保护会悄悄改变每个用到它的模型的算术。 */
    const infr_kernel_desc* row = scalar_row("div");
    ASSERT_NE(nullptr, row);

    const float numerator[3] = {1.0F, 0.0F, -6.0F};
    const float denominator[3] = {0.0F, 0.0F, 3.0F};
    float got[3] = {};
    const void* inputs[2] = {numerator, denominator};
    void* outputs[1] = {got};

    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 3, nullptr));
    EXPECT_TRUE(std::isinf(got[0])) << "1/0 is not an infinity";
    EXPECT_GT(got[0], 0.0F) << "1/0 lost its sign";
    EXPECT_TRUE(std::isnan(got[1])) << "0/0 is not a NaN";
    EXPECT_FLOAT_EQ(-2.0F, got[2]) << "the sign of the dividend was lost";
}
