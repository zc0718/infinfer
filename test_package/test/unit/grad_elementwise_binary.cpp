// INV-9, fourth batch: the four elemental binary operators -- `sub`, `maximum`, `minimum`, `div`.
//
// INV-9 第四批：四个逐元素二元算子——`sub`、`maximum`、`minimum`、`div`。
//
// These four reverse in the **training unit**, not in a registered body, so the probe here is a
// graph and not a kernel: build `y = op(a, b)`, run the forward, seed `dy` with **one** non-zero
// element, run the reverse, and compare the partials with a central difference of that same output
// element. That is the honest shape of the claim -- what these rows assert is that a *graph*
// holding the operator can be differentiated, which is one level above "a body exists".
//
// 这四个的反向算在**训练单元**里，不在已注册的体中，所以探针是一张图而不是一个内核：搭出
// `y = op(a, b)`、跑前向、把 `dy` 种成**只有一个非零元**、跑反向，再把偏导与同一个输出元素的中
// 心差分比较。这才是主张的诚实形状——这几行断言的是**抱着该算子的图**可求导，比「存在一个体」高
// 一层。
//
// The seed is one-hot and the difference is taken on one element rather than on `sum(y)`, for a
// reason this test found the hard way: with all-ones and a sum, the quantity being differentiated
// is `-5.708` for the operand pair below, and a `1e-3` step moves it by `5e-4` while an ulp at that
// magnitude is `4.8e-7` -- `GradDiv` came back `0.5` against a difference of `0.500202`, i.e. a
// `2.0e-4` relative error from a body that is exactly right. The elementwise operators have a
// **diagonal** Jacobian, so one seed element and one output element loses nothing and cancels
// nothing; `sum(y)` would also have hidden which side a wrong mask sent the gradient to.
//
// 种子取独热、差分取单个元素而不是 `sum(y)`，理由是这条测试自己撞出来的：用全 1 种子加求和，
// 下面那组操作数被求导的量是 `-5.708`，`1e-3` 的步长只把它推动 `5e-4`，而该量级上一个 ulp 是
// `4.8e-7`——`GradDiv` 因此报出 `0.5` 对差分 `0.500202`，即一个**完全正确**的体被打成 `2.0e-4`
// 相对误差。逐元素算子的 Jacobian 是**对角**的，所以一个种子元素、一个输出元素既不丢信息也不
// 相消；而 `sum(y)` 还会掩盖「错误的掩码把梯度送到了哪一侧」。
//
// What each case is built to catch:
//
//   * `sub`: a reverse that hands `+dy` to both sides agrees with a difference in the total and
//     fails on the second operand -- which is why both partials are checked separately.
//   * `maximum`/`minimum`: the samples mix "the first operand wins" and "the second wins", so a
//     mask that is always-true, always-false, or flipped disagrees on at least one element. The
//     gaps are wide against the difference step, so no perturbation crosses a tie.
//   * `div`: dropping the `1/b^2` factor, or the sign, or the numerator, each changes one of the
//     two partials; the divisor is nonzero everywhere so the difference measures the quotient rule
//     rather than an infinity.
//
// 每个用例针对的错法：
//
//   * `sub`：两侧都给 `+dy` 的反向，在总和上与差分相符、在第二个操作数上失败——这正是两个偏导
//     要分开检查的原因。
//   * `maximum`/`minimum`：取样里既有"第一个赢"也有"第二个赢"，所以恒真、恒假、或翻转的掩码都会
//     至少在一个元素上不符。间隙远大于差分步长，扰动不会越过平局。
//   * `div`：丢掉 `1/b^2` 因子、丢掉符号、丢掉分子，各自改变其中一个偏导；除数处处非零，于是差分
//     量到的是商法则而不是一个无穷。
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

constexpr uint32_t kN = 4U;

/* Three slots of four floats fit with room to spare; the region is a scratch arena, and its size
 * is not what this test is probing.
 *
 * 三个四元素槽绰绰有余；这块区域是临时场，它的大小不是本测试要探的东西。 */
constexpr size_t kRetain = 512U;

struct Grads {
    std::vector<float> a;
    std::vector<float> b;
};

/* Builds a one-node graph `y = op(a, b)` and returns `y[seed_index]`.
 *
 * When `out` is non-null the same build also seeds `dy` with a single one at `seed_index` and runs
 * the reverse pass, filling in both partials. One function for both readings keeps the forward
 * under test identical on both sides of the comparison: the difference below differentiates *this*
 * node, not a re-implementation of it.
 *
 * 搭一张单节点图 `y = op(a, b)` 并返回 `y[seed_index]`。
 *
 * `out` 非空时，同一次搭建还会把 `dy` 在 `seed_index` 处种 1、其余为零，并跑反向，填出两个偏导。
 * 两种读法共一个函数，使比较两侧的前向是同一个：下面的差分对**这个**节点求导，而不是对它的一份
 * 重写。
 */
float evaluate(const char *op, const std::vector<float> &a, const std::vector<float> &b, uint32_t seed_index,
               Grads *out) {
    infr_graph_slot slots[3] = {};
    slots[0].elem_count = kN;
    slots[1].elem_count = kN;
    slots[2].elem_count = kN;

    const uint32_t ins[2] = {0U, 1U};
    const uint32_t outs[1] = {2U};
    const infr_graph_node nodes[1] = {{op, ins, 2U, outs, 1U}};

    std::vector<uint8_t> storage(kRetain, 0U);
    infr_activation_region activation{};
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_activation_init(&activation, storage.data(), storage.size()));
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, slots, 3U, nodes, 1U, nullptr, &activation, nullptr));
    std::copy(a.begin(), a.end(), static_cast<float *>(infr_graph_slot_data(&graph, 0U)));
    std::copy(b.begin(), b.end(), static_cast<float *>(infr_graph_slot_data(&graph, 1U)));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));

    if (out != nullptr) {
        float *seed = static_cast<float *>(infr_graph_grad_data(&graph, 2U));
        std::fill(seed, seed + kN, 0.0F);
        seed[seed_index] = 1.0F;
        EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));
        const auto *ga = static_cast<const float *>(infr_graph_grad_data(&graph, 0U));
        const auto *gb = static_cast<const float *>(infr_graph_grad_data(&graph, 1U));
        out->a.assign(ga, ga + kN);
        out->b.assign(gb, gb + kN);
    }

    return static_cast<const float *>(infr_graph_slot_data(&graph, 2U))[seed_index];
}

/* Both partials against a central difference of one output element, plus the diagonal-Jacobian
 * invariant: an elementwise node may only move the output element it reads, so every off-diagonal
 * partial must be exactly zero. That is the property a `sum(y)` probe cannot see.
 *
 * 两个偏导与单个输出元素的中心差分比较，外加对角 Jacobian 不变量：逐元素节点只能影响它读的那个
 * 输出元素，所以所有非对角偏导必须**恰好**为零。那是 `sum(y)` 探针看不到的性质。
 */
void expect_both_partials(const char *op, const std::vector<float> &a, const std::vector<float> &b) {
    for (uint32_t i = 0U; i < kN; ++i) {
        Grads analytic;
        evaluate(op, a, b, i, &analytic);

        for (uint32_t j = 0U; j < kN; ++j) {
            if (j == i) {
                continue;
            }
            EXPECT_EQ(0.0F, analytic.a[j]) << op << " moved a[" << j << "] from seed element " << i;
            EXPECT_EQ(0.0F, analytic.b[j]) << op << " moved b[" << j << "] from seed element " << i;
        }

        const float ha = grad_fd::step_for(a[i]);
        std::vector<float> ap = a;
        std::vector<float> am = a;
        ap[i] += ha;
        am[i] -= ha;
        const float ref_a = (evaluate(op, ap, b, i, nullptr) - evaluate(op, am, b, i, nullptr)) / (2.0F * ha);
        EXPECT_LT(grad_fd::relative_error(analytic.a[i], ref_a), grad_fd::kTolerance)
            << op << ": d/da[" << i << "] = " << analytic.a[i] << " vs " << ref_a;

        const float hb = grad_fd::step_for(b[i]);
        std::vector<float> bp = b;
        std::vector<float> bm = b;
        bp[i] += hb;
        bm[i] -= hb;
        const float ref_b = (evaluate(op, a, bp, i, nullptr) - evaluate(op, a, bm, i, nullptr)) / (2.0F * hb);
        EXPECT_LT(grad_fd::relative_error(analytic.b[i], ref_b), grad_fd::kTolerance)
            << op << ": d/db[" << i << "] = " << analytic.b[i] << " vs " << ref_b;
    }
}

/* One operand pair shared by all four cases: it mixes which side is larger (both orders appear
 * twice), keeps every divisor away from zero, and separates the two sides by at least 2.0 so a
 * difference step cannot cross a comparison.
 *
 * 四个用例共用一组操作数：它混着哪一侧更大（两种顺序各出现两次）、除数远离零、两侧至少差 2.0，
 * 于是差分步长不可能越过一次比较。
 */
const float kA[kN] = {-2.0F, 0.5F, 3.0F, -0.75F};
const float kB[kN] = {0.25F, -1.5F, 1.0F, 2.0F};

} // namespace

class GradSub : public grad_fd::Fixture {};
class GradMaximum : public grad_fd::Fixture {};
class GradMinimum : public grad_fd::Fixture {};
class GradDiv : public grad_fd::Fixture {};

TEST_F(GradSub, MatchesCentralDifference) {
    const std::vector<float> a(kA, kA + kN);
    const std::vector<float> b(kB, kB + kN);
    expect_both_partials("sub", a, b);
}

TEST_F(GradMaximum, MatchesCentralDifference) {
    const std::vector<float> a(kA, kA + kN);
    const std::vector<float> b(kB, kB + kN);
    expect_both_partials("maximum", a, b);
}

TEST_F(GradMinimum, MatchesCentralDifference) {
    const std::vector<float> a(kA, kA + kN);
    const std::vector<float> b(kB, kB + kN);
    expect_both_partials("minimum", a, b);
}

TEST_F(GradDiv, MatchesCentralDifference) {
    const std::vector<float> a(kA, kA + kN);
    const std::vector<float> b(kB, kB + kN);
    expect_both_partials("div", a, b);
}
