// INV-9, third batch: the operators whose reverse needs no new arithmetic at all.
//
// INV-9 第三批：反向不需要任何新算术的那几个算子。
//
// Three of the remaining rows reverse into kernels that already exist, and that is the whole
// finding worth writing down:
//
//   * `add`'s partial with respect to either operand is `1`, so the reverse body is `copy`;
//   * `shift` differs from `add` only in where the constant comes from, so it is `copy` too;
//   * `scale` multiplies by a constant, so its reverse is `scale` itself.
//
// 剩下的三行反向都落在**已经存在**的内核上，而这正是值得写下来的结论：
//   * `add` 对任一操作数的偏导都是 1，所以反向体就是 `copy`；
//   * `shift` 与 `add` 只差常数从哪来，所以也是 `copy`；
//   * `scale` 乘一个常数，所以它的反向就是 `scale` 自己。
//
// Writing a `*_grad` kernel for any of these would be a new name for an existing body -- and one
// more definition of "multiply by a scalar" that the finite-difference test could then disagree
// with. `sum` and `fc` are deliberately **not** here: their reverses need the reduction's shape and
// the matmul's (M, N, K), and the kernel contract has neither. Those two belong to the graph layer,
// so their rows stay `todo` until it exists rather than pretending a flattening kernel would do.
//
// 给它们各写一个 `*_grad` 内核，等于给已有的体起个新名字，也等于给"乘以一个标量"再添一份定义、
// 而这份定义可能与有限差分对不上。`sum` 与 `fc` **刻意不在这里**：它们的反向需要归约的形状和
// 矩阵乘的 (M, N, K)，而内核契约里两者都没有 —— 那两行属于图层，所以它们在图层出现之前保持
// `todo`，而不是假装一个展平内核能顶替。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

constexpr uint32_t kN = 4;

// Central difference with respect to `inputs[0]`, holding `inputs[1]` fixed at `other`.
//
// 对 `inputs[0]` 做中心差分，`inputs[1]` 固定在 `other`。
float diff_first(const infr_kernel_desc *fwd, float x, float other) {
    float up = 0.0F;
    float um = 0.0F;
    const float hx = grad_fd::step_for(x);
    const float xp = x + hx;
    const float xm = x - hx;
    const void *in_p[2] = {&xp, &other};
    const void *in_m[2] = {&xm, &other};
    void *out_p[1] = {&up};
    void *out_m[1] = {&um};
    EXPECT_EQ(INFR_OK, fwd->fn(in_p, out_p, 1, nullptr));
    EXPECT_EQ(INFR_OK, fwd->fn(in_m, out_m, 1, nullptr));
    return (up - um) / (2.0F * hx);
}

} // namespace

class GradAdd : public grad_fd::Fixture {};
class GradShift : public grad_fd::Fixture {};
class GradScale : public grad_fd::Fixture {};

TEST_F(GradAdd, MatchesCentralDifference) {
    const infr_kernel_desc *fwd = lookup("add");
    const infr_kernel_desc *rev = lookup("copy"); /* the reverse body is the identity */
    ASSERT_NE(nullptr, fwd) << "add: forward body is not registered";
    ASSERT_NE(nullptr, rev) << "add's reverse is `copy`, which must be registered";

    const float u[kN] = {-2.0F, -0.5F, 0.75F, 3.0F};
    const float v[kN] = {0.5F, -1.5F, 2.5F, -0.25F};
    const float dy[kN] = {1.0F, -2.0F, 0.5F, 3.0F};

    std::vector<float> dz(kN, 0.0F);
    const void *in_rev[1] = {dy};
    void *out_dz[1] = {dz.data()};
    ASSERT_EQ(INFR_OK, rev->fn(in_rev, out_dz, kN, nullptr));

    for (uint32_t i = 0; i < kN; ++i) {
        const float reference = dy[i] * diff_first(fwd, u[i], v[i]);
        EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
            << "add at u[" << i << "] = " << u[i] << ": reverse " << dz[i] << " vs " << reference;
    }
}

TEST_F(GradShift, MatchesCentralDifference) {
    const infr_kernel_desc *fwd = lookup("shift");
    const infr_kernel_desc *rev = lookup("copy");
    ASSERT_NE(nullptr, fwd) << "shift: forward body is not registered";
    ASSERT_NE(nullptr, rev) << "shift's reverse is `copy`, which must be registered";

    const float x[kN] = {-2.0F, -0.5F, 0.75F, 3.0F};
    const float offset[kN] = {0.25F, 0.25F, 0.25F, 0.25F}; /* shift reads inputs[1][0] */
    const float dy[kN] = {1.0F, -2.0F, 0.5F, 3.0F};

    std::vector<float> dz(kN, 0.0F);
    const void *in_rev[1] = {dy};
    void *out_dz[1] = {dz.data()};
    ASSERT_EQ(INFR_OK, rev->fn(in_rev, out_dz, kN, nullptr));

    for (uint32_t i = 0; i < kN; ++i) {
        const float reference = dy[i] * diff_first(fwd, x[i], offset[i]);
        EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
            << "shift at x[" << i << "] = " << x[i] << ": reverse " << dz[i] << " vs "
            << reference;
    }
}

TEST_F(GradScale, MatchesCentralDifference) {
    // `scale` is its own reverse: `d/dx (x * s) = s`, and `scale(dy, s)` is exactly that product.
    // The factor is nonzero and distinct per case so a body that drops it cannot pass.
    //
    // `scale` 的反向就是它自己：`d/dx (x * s) = s`，而 `scale(dy, s)` 正是那个乘积。因子非零且
    // 各例不同，丢掉因子的体通不过。
    const infr_kernel_desc *fwd = lookup("scale");
    const infr_kernel_desc *rev = lookup("scale");
    ASSERT_NE(nullptr, fwd) << "scale: forward body is not registered";

    const float x[kN] = {-2.0F, -0.5F, 0.75F, 3.0F};
    const float dy[kN] = {1.0F, -2.0F, 0.5F, 3.0F};
    const float factors[2] = {2.5F, -0.75F};

    for (const float factor : factors) {
        std::vector<float> dz(kN, 0.0F);
        const void *in_rev[2] = {dy, &factor};
        void *out_dz[1] = {dz.data()};
        ASSERT_EQ(INFR_OK, rev->fn(in_rev, out_dz, kN, nullptr));

        for (uint32_t i = 0; i < kN; ++i) {
            const float reference = dy[i] * diff_first(fwd, x[i], factor);
            EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
                << "scale at x[" << i << "] = " << x[i] << ", factor " << factor << ": reverse "
                << dz[i] << " vs " << reference;
        }
    }
}
