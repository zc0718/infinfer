// INV-9, second batch: the elementwise reverse bodies that read the forward's **output**.
//
// INV-9 第二批：读前向**输出**的那几个元素级反向体。
//
// `relu_grad` has to read the pre-activation because relu is not invertible. These four are:
// `exp`, `sigmoid`, `tanh` and `rsqrt` all have a closed-form derivative in `y`, so the reverse
// bodies read `y` and the caller retains one buffer instead of two. `mul` is the odd one out --
// the product rule needs the *other* operand, which the graph holds anyway.
//
// `relu_grad` 必须读激活前的值，因为 relu 不可逆。这四个可逆：`exp`、`sigmoid`、`tanh`、`rsqrt` 的
// 导数都能写成 `y` 的闭式，于是反向体读 `y`，调用方只保留一块缓冲。`mul` 是异类——乘积法则要的
// 是**另一个**乘数，而图本来就握着它。
//
// Each case follows the same shape as the relu one: every reference value comes from calling the
// registered forward, never from a formula written down again here.
//
// 每个用例与 relu 那个同形：所有参考值都由注册表里的前向体算出，绝不在这里再写一次公式。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

// Sample points and incoming gradients, shared by the four unary cases. `dy` alternates sign and
// magnitude so a body that drops it -- or applies it twice -- cannot pass.
//
// 四个一元用例共用的取样点与上游梯度。`dy` 正负、大小交错，丢它或用它两次的体都过不去。
const float kZ[] = {-1.5F, -0.5F, 0.25F, 1.0F};
const float kDy[] = {0.5F, -1.25F, 2.0F, -3.5F};
constexpr uint32_t kN = static_cast<uint32_t>(sizeof(kZ) / sizeof(kZ[0]));

// Runs `forward` over `kZ`, then `reverse` over `(y, dy)`, then compares element by element against
// `dy * central_difference(forward, z)`.
//
// 先用 `forward` 跑一遍 `kZ`，再用 `reverse` 跑 `(y, dy)`，然后逐元素与
// `dy * central_difference(forward, z)` 比较。
void expect_matches_difference(const infr_kernel_desc *forward, const infr_kernel_desc *reverse,
                               const char *label) {
    ASSERT_NE(nullptr, forward) << label << ": forward body is not registered";
    ASSERT_NE(nullptr, reverse) << label << ": grad: done requires a registered reverse body";

    std::vector<float> y(kN, 0.0F);
    const void *in_z[1] = {kZ};
    void *out_y[1] = {y.data()};
    ASSERT_EQ(INFR_OK, forward->fn(in_z, out_y, kN, nullptr));

    std::vector<float> dz(kN, 0.0F);
    const void *in_rev[2] = {y.data(), kDy};
    void *out_dz[1] = {dz.data()};
    ASSERT_EQ(INFR_OK, reverse->fn(in_rev, out_dz, kN, nullptr));

    for (uint32_t i = 0; i < kN; ++i) {
        const float reference = kDy[i] * grad_fd::central_difference(forward->fn, kZ[i], grad_fd::step_for(kZ[i]));
        EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
            << label << " at z[" << i << "] = " << kZ[i] << ": analytic " << dz[i]
            << " vs central difference " << reference;
    }
}

} // namespace

class GradExp : public grad_fd::Fixture {};
class GradSigmoid : public grad_fd::Fixture {};
class GradTanh : public grad_fd::Fixture {};
class GradRsqrt : public grad_fd::Fixture {};
class GradMul : public grad_fd::Fixture {};

TEST_F(GradExp, MatchesCentralDifference) {
    expect_matches_difference(lookup("exp"), lookup("exp_grad"), "exp");
}

TEST_F(GradSigmoid, MatchesCentralDifference) {
    expect_matches_difference(lookup("sigmoid"), lookup("sigmoid_grad"), "sigmoid");
}

TEST_F(GradTanh, MatchesCentralDifference) {
    expect_matches_difference(lookup("tanh"), lookup("tanh_grad"), "tanh");
}

TEST_F(GradRsqrt, MatchesCentralDifference) {
    // rsqrt's domain is `x > 0`; the samples below stay inside it, because a difference taken
    // across the singular point would be measuring the forward's inf/nan, not the derivative.
    //
    // rsqrt 的定义域是 `x > 0`；下面取样留在域内——跨过奇点做差分，量到的是前向的 inf/nan，
    // 不是导数。
    const float x[] = {0.25F, 0.5F, 1.0F, 4.0F};
    const float dy[] = {0.5F, -1.25F, 2.0F, -3.5F};
    constexpr uint32_t n = static_cast<uint32_t>(sizeof(x) / sizeof(x[0]));

    const infr_kernel_desc *fwd = lookup("rsqrt");
    const infr_kernel_desc *rev = lookup("rsqrt_grad");
    ASSERT_NE(nullptr, fwd) << "rsqrt: forward body is not registered";
    ASSERT_NE(nullptr, rev) << "grad: done requires a registered reverse body";

    std::vector<float> y(n, 0.0F);
    const void *in_x[1] = {x};
    void *out_y[1] = {y.data()};
    ASSERT_EQ(INFR_OK, fwd->fn(in_x, out_y, n, nullptr));

    std::vector<float> dz(n, 0.0F);
    const void *in_rev[2] = {y.data(), dy};
    void *out_dz[1] = {dz.data()};
    ASSERT_EQ(INFR_OK, rev->fn(in_rev, out_dz, n, nullptr));

    for (uint32_t i = 0; i < n; ++i) {
        const float reference = dy[i] * grad_fd::central_difference(fwd->fn, x[i], grad_fd::step_for(x[i]));
        EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
            << "rsqrt at x[" << i << "] = " << x[i] << ": analytic " << dz[i]
            << " vs central difference " << reference;
    }
}

TEST_F(GradMul, MatchesCentralDifference) {
    // A product has two partials and the kernel contract has one output, so the graph calls
    // `mul_grad` once per side with the operands swapped. This case pins one side; the other is the
    // same arithmetic with the labels exchanged, which is why one kernel row serves both.
    //
    // 乘积有两个偏导而内核契约只有一个输出，所以图层把两个操作数交换后调用 `mul_grad` 两次。本
    // 用例钉住一侧；另一侧是同样的算术、只换了标签——这也是为什么两侧共用一行。
    const float u[] = {-2.0F, -0.5F, 0.75F, 3.0F};
    const float v[] = {0.5F, -1.5F, 2.5F, -0.25F};
    const float dy[] = {1.0F, -2.0F, 0.5F, 3.0F};
    constexpr uint32_t n = static_cast<uint32_t>(sizeof(u) / sizeof(u[0]));

    const infr_kernel_desc *fwd = lookup("mul");
    const infr_kernel_desc *rev = lookup("mul_grad");
    ASSERT_NE(nullptr, fwd) << "mul: forward body is not registered";
    ASSERT_NE(nullptr, rev) << "grad: done requires a registered reverse body";

    std::vector<float> dz(n, 0.0F);
    const void *in_rev[2] = {v, dy}; /* the *other* operand, then the incoming gradient */
    void *out_dz[1] = {dz.data()};
    ASSERT_EQ(INFR_OK, rev->fn(in_rev, out_dz, n, nullptr));

    for (uint32_t i = 0; i < n; ++i) {
        // Central difference with respect to `u`, holding `v` fixed.
        const float hu = grad_fd::step_for(u[i]);
        const float up = u[i] + hu;
        const float um = u[i] - hu;
        float y_up = 0.0F;
        float y_um = 0.0F;
        const void *in_up[2] = {&up, &v[i]};
        const void *in_um[2] = {&um, &v[i]};
        void *out_up[1] = {&y_up};
        void *out_um[1] = {&y_um};
        ASSERT_EQ(INFR_OK, fwd->fn(in_up, out_up, 1, nullptr));
        ASSERT_EQ(INFR_OK, fwd->fn(in_um, out_um, 1, nullptr));
        const float reference = dy[i] * (y_up - y_um) / (2.0F * hu);
        EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
            << "mul at u[" << i << "] = " << u[i] << ", v = " << v[i] << ": analytic " << dz[i]
            << " vs central difference " << reference;
    }
}
