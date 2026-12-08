// `leaky_relu` exists twice in this library, and this test is what keeps the two from drifting.
//
// The **front ends** do not emit a node named `leaky_relu`: both lower it into `mul(x, alpha)` then
// `maximum(x, that)`, the ONNX side since it existed and the TFLite side since G-470. The
// **registry** does have a `leaky_relu` body, because the operator belongs to the library's surface
// and a caller that names it should get it.
//
// So there are two paths to the same number, and "they agree" is a claim that has to be measured
// rather than assumed: the composition is written in the front ends' language (two ops over a
// scalar constant) and the body is written in the kernel's (one loop reading `inputs[1][0]`). If
// they ever disagree, a model imported from TFLite and the same arithmetic called directly produce
// different activations -- which reads as a numerical bug somewhere else.
//
// `leaky_relu` 在本库里出现两次，而这条测试就是防止两者漂开的那道闸。
//
// **前端**不发出名为 `leaky_relu` 的节点：两个都把它降级成 `mul(x, alpha)` 再
// `maximum(x, 那个)`（ONNX 侧自存在起、TFLite 侧自 G-470 起）。**注册表**里确实有
// `leaky_relu` 的体，因为该算子属于库的能力面，点名它的调用方应当拿到它。
//
// 于是同一个数有两条路，而"它们一致"是需要**量**的主张、不是可以假定的：组合写在前端的语言里
// （一个标量常量上的两个算子），体写在内核的语言里（一个读 `inputs[1][0]` 的循环）。一旦两者
// 不一致，从 TFLite 导入的模型与直接调用同一份算术就会产出不同的激活——而那读起来像是别处的数值 bug。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kN = 5U;

const infr_kernel_desc *body(const char *name) {
    return infr_kernel_find_best(name, INFR_DTYPE_F32, INFR_QUANT_NONE);
}

/* Positive, negative, zero and a value large enough that `alpha * x` and `x` differ by a lot even
 * at alpha = 0.99 -- so an implementation that returns `x` on the wrong side cannot hide inside a
 * tolerance.
 *
 * 正、负、零，以及一个足够大的值，使得即使在 alpha = 0.99 时 `alpha * x` 与 `x` 也差得很多——于是
 * 在错误一侧返回 `x` 的实现无法躲进容差里。 */
const float kX[kN] = {-2.0F, -0.5F, 0.0F, 0.25F, 3.0F};

} // namespace

class LeakyReluKernel : public ::testing::Test {
protected:
    void SetUp() override { ASSERT_EQ(INFR_OK, infr_kernel_init()); }
};

TEST_F(LeakyReluKernel, MatchesTheTwoNodeLoweringBitForBit) {
    const infr_kernel_desc *lr = body("leaky_relu");
    const infr_kernel_desc *mul = body("mul");
    const infr_kernel_desc *maximum = body("maximum");
    ASSERT_NE(nullptr, lr) << "the registry row says scalar/done, so a body has to be findable";
    ASSERT_NE(nullptr, mul) << "the lowering's first node";
    ASSERT_NE(nullptr, maximum) << "the lowering's second node";

    /* 1.0 (identity), 0.0 (becomes relu), the PyTorch default, a typical detector slope, and a
     * **negative** one -- a negative slope is legal and is the case an implementation written as
     * `min(x, alpha * x)` (rather than `maximum`) gets wrong.
     *
     * 1.0（恒等）、0.0（退化成 relu）、PyTorch 默认值、检测器常用斜率，以及一个**负**斜率——负斜率
     * 是合法的，而把它写成 `min(x, alpha * x)`（而不是 `maximum`）的实现正是在这一格出错。 */
    const float alphas[5] = {1.0F, 0.0F, 0.01F, 0.1F, -0.5F};

    for (const float alpha : alphas) {
        std::vector<float> from_body(kN, 0.0F);
        const void *in_body[2] = {kX, &alpha};
        void *out_body[1] = {from_body.data()};
        ASSERT_EQ(INFR_OK, lr->fn(in_body, out_body, kN, nullptr));

        /* `mul` is a two-**tensor** operator, and the front ends feed it a per-channel constant of
         * one element per channel (`[1,1,1,C]`) -- not a scalar. Passing `&alpha` here reads past the
         * end of one float, which is the mistake this comment exists to keep from being made twice.
         *
         * `mul` 是两**张量**算子，前端喂给它的是一维逐通道常量（`[1,1,1,C]`）——不是标量。在这里传
         * `&alpha` 会读出单个 float 的边界之外，这条注释的存在就是为了别让人犯第二次。 */
        std::vector<float> alpha_vector(kN, alpha);
        std::vector<float> scaled(kN, 0.0F);
        const void *in_mul[2] = {kX, alpha_vector.data()};
        void *out_mul[1] = {scaled.data()};
        ASSERT_EQ(INFR_OK, mul->fn(in_mul, out_mul, kN, nullptr));

        std::vector<float> from_lowering(kN, 0.0F);
        const void *in_max[2] = {kX, scaled.data()};
        void *out_max[1] = {from_lowering.data()};
        ASSERT_EQ(INFR_OK, maximum->fn(in_max, out_max, kN, nullptr));

        EXPECT_EQ(0, std::memcmp(from_body.data(), from_lowering.data(), kN * sizeof(float)))
            << "alpha " << alpha << ": the body and the lowering disagree";
    }
}

TEST_F(LeakyReluKernel, ANegativeSlopeActuallyLeaks) {
    /* The property, not the formula: with a negative slope the negative half comes out **positive**.
     * A body written as `min(x, alpha * x)` passes the bit-for-bit comparison above at alpha = 1 and
     * alpha = 0 and fails here, which is why both tests exist.
     *
     * 性质而不是公式：负斜率下负半轴**输出为正**。写成 `min(x, alpha * x)` 的体会在 alpha = 1 与
     * alpha = 0 时通过上面的逐位比较、却在这里失败——这正是两条测试都要有的原因。 */
    const infr_kernel_desc *lr = body("leaky_relu");
    ASSERT_NE(nullptr, lr);

    const float alpha = -0.5F;
    std::vector<float> y(kN, 0.0F);
    const void *in[2] = {kX, &alpha};
    void *out[1] = {y.data()};
    ASSERT_EQ(INFR_OK, lr->fn(in, out, kN, nullptr));

    /* `kX` is {-2, -0.5, 0, 0.25, 3}: the first two are the negative half, so with a negative slope
     * they come out **positive** while the last two pass through untouched.
     *
     * `kX` 是 {-2, -0.5, 0, 0.25, 3}：前两个属于负半轴，在负斜率下**输出为正**；后两个原样通过。 */
    EXPECT_FLOAT_EQ(alpha * kX[0], y[0]) << "-0.5 * -2 = +1";
    EXPECT_FLOAT_EQ(alpha * kX[1], y[1]) << "-0.5 * -0.5 = +0.25";
    EXPECT_GT(y[0], 0.0F) << "a negative slope makes the negative half positive";
    EXPECT_GT(y[1], 0.0F) << "a negative slope makes the negative half positive";
    EXPECT_FLOAT_EQ(0.0F, y[2]) << "zero is zero either way";
    EXPECT_FLOAT_EQ(kX[3], y[3]) << "the positive half passes through";
    EXPECT_FLOAT_EQ(kX[4], y[4]) << "the positive half passes through";
}

TEST_F(LeakyReluKernel, InPlaceIsSafe) {
    /* Every activation in this library is elementwise, so aliasing in and out has to work: a caller
     * fusing the activation into the producer's buffer is the normal case, and it is the one a body
     * that reads `x[i + 1]` would break.
     *
     * 本库每个激活都是逐元素，所以进出一块缓冲必须成立：把激活融进产出者的缓冲是常规用法，而这正是
     * 一个读 `x[i + 1]` 的体会弄坏的那种。
     */
    const infr_kernel_desc *lr = body("leaky_relu");
    ASSERT_NE(nullptr, lr);

    const float alpha = 0.1F;
    std::vector<float> buffer(kX, kX + kN);
    const void *in[2] = {buffer.data(), &alpha};
    void *out[1] = {buffer.data()};
    ASSERT_EQ(INFR_OK, lr->fn(in, out, kN, nullptr));

    for (uint32_t i = 0U; i < kN; ++i) {
        const float expected = kX[i] >= 0.0F ? kX[i] : alpha * kX[i];
        EXPECT_FLOAT_EQ(expected, buffer[i]) << "element " << i;
    }
}

TEST_F(LeakyReluKernel, ANaNInputStaysNaN) {
    /* `tf.nn.leaky_relu` propagates it, and so does this: a NaN replaced by a number is a model whose
     * failure becomes invisible.
     *
     * `tf.nn.leaky_relu` 传播它，这里也是：把 NaN 换成数字的模型，等于失败不可见。 */
    const infr_kernel_desc *lr = body("leaky_relu");
    ASSERT_NE(nullptr, lr);

    const float alpha = 0.1F;
    const float nan_input[1] = {std::nanf("")};
    float y[1] = {0.0F};
    const void *in[2] = {nan_input, &alpha};
    void *out[1] = {y};
    ASSERT_EQ(INFR_OK, lr->fn(in, out, 1U, nullptr));
    EXPECT_TRUE(std::isnan(y[0]));
}

TEST_F(LeakyReluKernel, AMissingAlphaIsRefused) {
    /* `alpha` is an operand, so a null one is an argument error -- not a silently zeroed slope,
     * which would turn every model into a relu.
     *
     * `alpha` 是一个操作数，所以空指针是参数错误——而不是一个静默为零的斜率，那会把每个模型都变成
     * relu。 */
    const infr_kernel_desc *lr = body("leaky_relu");
    ASSERT_NE(nullptr, lr);

    std::vector<float> y(kN, 0.0F);
    const void *in[2] = {kX, nullptr};
    void *out[1] = {y.data()};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, lr->fn(in, out, kN, nullptr));
}
