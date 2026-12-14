// INV-9, third instance: `leaky_relu`'s reverse body against a central difference of `leaky_relu`.
//
// INV-9 的第三例：`leaky_relu` 的反向体对着 `leaky_relu` 的中心差分。
//
// The claim is the same one every `grad: done` row makes: the reverse registered next to the
// forward is the derivative of **this library's** forward, not of the mathematician's leaky ReLU.
// What makes it worth its own file is the slope: `alpha` travels as the node's second operand, so
// the reverse has a third input and a body that ignored it would return `dy` on the whole line --
// which is right on the positive half and wrong by a factor of `alpha` on the negative one.
//
// 每条 `grad: done` 行主张的是同一件事：与前向注册在一起的反向体，是**本库这份**前向的导数，而不是
// 数学家那份 leaky ReLU 的。它值得单独一份文件的原因是那个斜率：`alpha` 作为节点的第二操作数旅行，
// 所以反向有第三个输入；忽略它的体会在整条线上返回 `dy`——正半轴正确，负半轴差一个 `alpha` 倍。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

// The shared fixture pins the scalar tier and initialises the registry; the suite name is the id
// `census.json` and the matrix quote, so it stays per-operator even though the setup is not.
class GradLeakyRelu : public grad_fd::Fixture {};

TEST_F(GradLeakyRelu, MatchesCentralDifference) {
    /* 1) Both bodies must be reachable by name -- a `grad: done` claim whose reverse body nobody can
   *    ask for is a claim about code that does not exist.
   *
   *    两个体都必须能按名字取到——一个"没人能要到反向体"的 `grad: done`，是对不存在的代码的声称。 */
    const infr_kernel_desc* fwd = infr_kernel_find_best("leaky_relu", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* rev = infr_kernel_find_best("leaky_relu_grad", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, fwd) << "the forward body must be registered under 'leaky_relu'";
    ASSERT_NE(nullptr, rev) << "grad: done requires a reverse body registered as 'leaky_relu_grad'";

    /* 2) The analytic derivative against the central difference of the forward, on **both** sides of
   *    zero and with a slope that is not 1: a body that returned `dy` everywhere would agree on the
   *    positive half and be off by `alpha` on the negative one, and a body that used a hard-coded
   *    0.01 would be off by the ratio of the two.
   *
   *    在零的**两侧**、且斜率不是 1 的前提下，把解析导数对着前向的中心差分：到处返回 `dy` 的体会在
   *    正半轴相符、在负半轴差 `alpha` 倍；而写死 0.01 的体会差两者的比值。 */
    const float z[] = {-2.5F, -1.0F, -0.25F, 0.25F, 0.8F, 3.0F};
    const float dy[] = {0.5F, -1.5F, 2.25F, -3.0F, 0.125F, 7.0F};
    const float alpha_slot[] = {0.2F};
    constexpr uint32_t n = static_cast<uint32_t>(sizeof(z) / sizeof(z[0]));

    std::vector<float> dz(n, 0.0F);
    const void* in[3] = {z, dy, alpha_slot};
    void* out[1] = {dz.data()};
    ASSERT_EQ(INFR_OK, rev->fn(in, out, n, nullptr));

    for (uint32_t i = 0; i < n; ++i) {
        /* The forward is called with its own operand layout: value, then the single-element slope.
     *
     * 前向按它自己的操作数布局调用：先是值，然后那个单元素斜率。 */
        const void* fwd_in[2] = {&z[i], alpha_slot};
        float y = 0.0F;
        void* fwd_out[1] = {&y};
        const float h = grad_fd::step_for(z[i]);
        float up = 0.0F;
        float down = 0.0F;
        const float zp = z[i] + h;
        const float zm = z[i] - h;
        const void* fwd_up[2] = {&zp, alpha_slot};
        const void* fwd_down[2] = {&zm, alpha_slot};
        void* up_out[1] = {&up};
        void* down_out[1] = {&down};
        ASSERT_EQ(INFR_OK, fwd->fn(fwd_in, fwd_out, 1, nullptr));
        ASSERT_EQ(INFR_OK, fwd->fn(fwd_up, up_out, 1, nullptr));
        ASSERT_EQ(INFR_OK, fwd->fn(fwd_down, down_out, 1, nullptr));
        const float reference = dy[i] * ((up - down) / (2.0F * h));
        EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
            << "z[" << i << "] = " << z[i] << ": analytic " << dz[i] << " vs central difference " << reference;
    }

    /* 3) At exactly zero the forward's own predicate (`>= 0`) takes the **first** branch, so the
   *    subgradient this library uses there is 1, not `alpha` and not the 0.5 a central difference
   *    would report. Both numbers are pinned so the exclusion in (2) stays honest: the samples
   *    avoid 0 because the conventions genuinely differ there.
   *
   *    恰在零点，前向自己的判据（`>= 0`）走**第一条**分支，所以本库在该点的次梯度是 1，不是 `alpha`
   *    也不是中心差分报出的 0.5。两个数都钉住，(2) 里"避开 0 取样"才站得住：取样避开 0 是因为约定
   *    在该点确实不同。 */
    const float zero = 0.0F;
    const float one = 1.0F;
    float dz_at_zero = 0.0F;
    const void* in_zero[3] = {&zero, &one, alpha_slot};
    void* out_zero[1] = {&dz_at_zero};
    ASSERT_EQ(INFR_OK, rev->fn(in_zero, out_zero, 1, nullptr));
    EXPECT_FLOAT_EQ(1.0F, dz_at_zero) << "the forward takes its first branch at exactly 0";
    const void* fwd_zero[2] = {&zero, alpha_slot};
    float y_zero = 1.0F;
    void* fwd_zero_out[1] = {&y_zero};
    ASSERT_EQ(INFR_OK, fwd->fn(fwd_zero, fwd_zero_out, 1, nullptr));
    EXPECT_FLOAT_EQ(0.0F, y_zero) << "the forward returns 0 there, which both branches give";
}
