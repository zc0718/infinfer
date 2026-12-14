// INV-9 for `matmul`: the reverse's two partials against a double-precision reference, in **both**
// settings of `transpose_b`.
//
// INV-9 的 `matmul` 例：反向的两个偏导对着双精度参照，且 `transpose_b` 的**两种取值**都覆盖。
//
// Why a double reference and not a central difference: the forward is a sum of products, so its
// derivative is exact in the arithmetic it is written in, and the interesting failure here is not a
// rounding -- it is an index. `B'` means `B` or its transpose depending on one flag, and a reverse
// that folded the two cases into one index expression would be wrong in both without producing a
// single implausible number. A double-precision recomputation of the two products is therefore the
// right independent definition, and the seed below is deliberately not uniform so that the geometry
// -- not just the magnitudes -- has to be right.
//
// 为什么用双精度参照而不是中心差分：前向是乘积之和，它的导数在所用算术里是精确的，这里有意思的失败
// 不是舍入而是**下标**。`B'` 指 `B` 还是它的转置取决于一个标志，而把两种情形折成一个下标表达式的
// 反向，会在两处同时错，却不产生任何一个"看起来不合理"的数字。所以双精度重算这两个乘积才是对的独立
// 定义；下面的种子刻意不均匀，于是必须对的是**几何**，不只是量级。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

constexpr std::uint32_t kM = 2U;
constexpr std::uint32_t kK = 3U;
constexpr std::uint32_t kN = 4U;

struct Grads {
    std::vector<float> a;
    std::vector<float> b;
};

std::vector<float> values(std::uint32_t count, float base, float step) {
    std::vector<float> out(count);
    for (std::uint32_t i = 0U; i < count; ++i) {
        out[i] = base + step * static_cast<float>(i % 7U);
    }
    return out;
}

/* One run: build the node, forward it, seed the output with a **non-uniform** dy, backward, and
 * hand back both partials.
 *
 * 一次运行：搭节点、跑前向、给输出种一个**不均匀**的 `dy`、跑反向，并把两个偏导交回。 */
Grads run_case(std::uint32_t transpose_b, const std::vector<float>& a_in, const std::vector<float>& b_in) {
    const std::uint32_t a_dims[2] = {kM, kK};
    const std::uint32_t b_dims[2] = {transpose_b != 0U ? kN : kK, transpose_b != 0U ? kK : kN};
    const std::uint32_t y_dims[2] = {kM, kN};

    infr_shape a_shape{};
    infr_shape b_shape{};
    infr_shape y_shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&a_shape, 2U, a_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&b_shape, 2U, b_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&y_shape, 2U, y_dims));

    infr_matmul_params params{};
    params.transpose_b = transpose_b;
    params.m = kM;
    params.k = kK;
    params.n = kN;

    infr_graph_slot slots[3]{};
    slots[0].dtype = INFR_DTYPE_F32;
    slots[0].shape = a_shape;
    slots[0].elem_count = kM * kK;
    slots[0].rows = kM;
    slots[0].cols = kK;
    slots[1].dtype = INFR_DTYPE_F32;
    slots[1].shape = b_shape;
    slots[1].elem_count = kK * kN;
    slots[1].rows = b_dims[0];
    slots[1].cols = b_dims[1];
    slots[2].dtype = INFR_DTYPE_F32;
    slots[2].shape = y_shape;
    slots[2].elem_count = kM * kN;
    slots[2].rows = kM;
    slots[2].cols = kN;

    const std::uint32_t inputs[2] = {0U, 1U};
    const std::uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    node.op = "matmul";
    node.params = &params;
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;

    std::vector<std::uint8_t> storage(4096U, 0U);
    infr_activation_region activation{};
    EXPECT_EQ(INFR_OK, infr_activation_init(&activation, storage.data(), storage.size()));
    /* `matmul` reads a row of `a` once per output column while it walks, so the routine asks for a
     * workspace; a graph that hands it none gets `BUFFER_TOO_SMALL` from the forward rather than a
     * silent recomputation strategy.
     *
     * `matmul` 在走过输出列时把 `a` 的一行读多次，所以例程要一块工作区；不给它的图会从前向拿到
     * `BUFFER_TOO_SMALL`，而不是一个悄悄换掉的重算策略。 */
    std::vector<std::uint8_t> workspace_bytes(8192U, 0U);
    infr_workspace workspace{};
    EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, slots, 3U, &node, 1U, &workspace, &activation, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), a_in.data(), a_in.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), b_in.data(), b_in.size() * sizeof(float));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));

    float* seed = static_cast<float*>(infr_graph_grad_data(&graph, 2U));
    if (seed == nullptr) {
        ADD_FAILURE() << "a GRAD graph must own a seed buffer for the output slot";
        return {};
    }
    for (std::uint32_t m = 0U; m < kM; ++m) {
        for (std::uint32_t n = 0U; n < kN; ++n) {
            seed[(m * kN) + n] = 0.5F + 0.25F * static_cast<float>(m) - 0.125F * static_cast<float>(n);
        }
    }
    EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));

    Grads out;
    const auto* ga = static_cast<const float*>(infr_graph_grad_data(&graph, 0U));
    const auto* gb = static_cast<const float*>(infr_graph_grad_data(&graph, 1U));
    EXPECT_NE(nullptr, ga);
    EXPECT_NE(nullptr, gb);
    out.a.assign(ga, ga + (kM * kK));
    out.b.assign(gb, gb + (kK * kN));
    return out;
}

/* The scalar the gradient is a derivative of: `sum(seed * forward)`. Re-running the forward with a
 * perturbed operand is what makes the finite-difference check possible at this level -- `matmul` is a
 * routine rather than a kernel body, so `grad_fd::central_difference` cannot be pointed at it
 * directly, and re-deriving the loss is the same probe one level up.
 *
 * 梯度是它导数的那个标量：`sum(seed * 前向)`。拿被扰动的操作数重跑前向，才让这一层上的差分校验成为
 * 可能——`matmul` 是一个例程而不是内核体，所以 `grad_fd::central_difference` 不能直接指向它；在上一层
 * 重新求这个损失，就是同一根探针。
 */
double loss_with(std::uint32_t transpose_b, const std::vector<float>& a_in, const std::vector<float>& b_in) {
    const std::uint32_t a_dims[2] = {kM, kK};
    const std::uint32_t b_dims[2] = {transpose_b != 0U ? kN : kK, transpose_b != 0U ? kK : kN};
    const std::uint32_t y_dims[2] = {kM, kN};
    infr_shape a_shape{};
    infr_shape b_shape{};
    infr_shape y_shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&a_shape, 2U, a_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&b_shape, 2U, b_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&y_shape, 2U, y_dims));

    infr_matmul_params params{};
    params.transpose_b = transpose_b;
    params.m = kM;
    params.k = kK;
    params.n = kN;

    infr_graph_slot slots[3]{};
    slots[0].dtype = INFR_DTYPE_F32;
    slots[0].shape = a_shape;
    slots[0].elem_count = kM * kK;
    slots[0].rows = kM;
    slots[0].cols = kK;
    slots[1].dtype = INFR_DTYPE_F32;
    slots[1].shape = b_shape;
    slots[1].elem_count = kK * kN;
    slots[1].rows = b_dims[0];
    slots[1].cols = b_dims[1];
    slots[2].dtype = INFR_DTYPE_F32;
    slots[2].shape = y_shape;
    slots[2].elem_count = kM * kN;
    slots[2].rows = kM;
    slots[2].cols = kN;

    const std::uint32_t inputs[2] = {0U, 1U};
    const std::uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    node.op = "matmul";
    node.params = &params;
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;

    std::vector<std::uint8_t> workspace_bytes(8192U, 0U);
    infr_workspace workspace{};
    EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), a_in.data(), a_in.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), b_in.data(), b_in.size() * sizeof(float));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    double acc = 0.0;
    for (std::uint32_t m = 0U; m < kM; ++m) {
        for (std::uint32_t n = 0U; n < kN; ++n) {
            const double seed = 0.5 + 0.25 * static_cast<double>(m) - 0.125 * static_cast<double>(n);
            acc += seed * static_cast<double>(y[(m * kN) + n]);
        }
    }
    return acc;
}

/* The reference, in double, straight from the two products the derivative is defined by.
 *
 * 参照：双精度，直接按导数定义的那两个乘积重算。 */
void expect_matches_reference(std::uint32_t transpose_b) {
    const std::vector<float> a = values(kM * kK, -1.0F, 0.35F);
    const std::vector<float> b = values(kK * kN, 0.5F, -0.2F);
    const Grads analytic = run_case(transpose_b, a, b);

    std::vector<double> seed(kM * kN, 0.0);
    for (std::uint32_t m = 0U; m < kM; ++m) {
        for (std::uint32_t n = 0U; n < kN; ++n) {
            seed[(m * kN) + n] = 0.5 + 0.25 * static_cast<double>(m) - 0.125 * static_cast<double>(n);
        }
    }

    for (std::uint32_t m = 0U; m < kM; ++m) {
        for (std::uint32_t i = 0U; i < kK; ++i) {
            double acc = 0.0;
            for (std::uint32_t nn = 0U; nn < kN; ++nn) {
                const double b_at =
                    transpose_b != 0U ? static_cast<double>(b[(nn * kK) + i]) : static_cast<double>(b[(i * kN) + nn]);
                acc += seed[(m * kN) + nn] * b_at;
            }
            EXPECT_NEAR(acc, static_cast<double>(analytic.a[(m * kK) + i]), 1e-5)
                << "dA[" << m << "][" << i << "] transposed=" << transpose_b;
        }
    }
    for (std::uint32_t i = 0U; i < kK; ++i) {
        for (std::uint32_t nn = 0U; nn < kN; ++nn) {
            double acc = 0.0;
            for (std::uint32_t m = 0U; m < kM; ++m) {
                acc += static_cast<double>(a[(m * kK) + i]) * seed[(m * kN) + nn];
            }
            const std::uint32_t at = transpose_b != 0U ? (nn * kK) + i : (i * kN) + nn;
            EXPECT_NEAR(acc, static_cast<double>(analytic.b[at]), 1e-5)
                << "dB[" << (transpose_b != 0U ? nn : i) << "][" << (transpose_b != 0U ? i : nn)
                << "] transposed=" << transpose_b;
        }
    }
}

} // namespace

TEST(GradMatmul, MatchesTheDoubleReferenceInBothTransposeCases) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
    ASSERT_EQ(INFR_OK, infr_kernel_register_grad());
    expect_matches_reference(1U);
    expect_matches_reference(0U);
}

TEST(GradMatmul, MatchesTheCentralDifferenceOfTheForward) {
    /* The claim every `grad: done` row makes, in the form the gate reads it: the reverse is the
     * derivative of **this library's forward**, checked by perturbing an operand and re-running the
     * forward. The double reference above says the formulas are right; this case says the code that
     * implements them differentiates the code that ships.
     *
     * 每条 `grad: done` 行都主张的那件事，以门禁读得懂的形式：反向是**本库这份前向**的导数——扰动一个
     * 操作数、重跑前向来校验。上面的双精度参照说明公式对；这个用例说明实现公式的代码，是对出货的那份
     * 前向求导。
     */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
    ASSERT_EQ(INFR_OK, infr_kernel_register_grad());

    /* The two settings, in a list rather than in the loop header: the previous version reassigned the
     * counter inside the body so the loop would run its second case, which with `+= 0U` is an
     * infinite loop -- the build sat on this test until it was killed. A list says "two cases" in a
     * way no counter can disagree with.
     *
     * 两种设置写成一张表、而不是写在循环头里：上一版在循环体内改写计数器让它跑第二种情形，配上
     * `+= 0U` 就是死循环——构建停在这条用例上，直到被手动杀掉。列表把"两种情形"说成计数器无法
     * 反驳的样子。 */
    const std::uint32_t settings[2] = {1U, 0U};
    for (const std::uint32_t transpose_b : settings) {
        const std::vector<float> a = values(kM * kK, -1.0F, 0.35F);
        const std::vector<float> b = values(kK * kN, 0.5F, -0.2F);
        const Grads analytic = run_case(transpose_b, a, b);

        for (std::uint32_t j = 0U; j < kM * kK; ++j) {
            const float h = grad_fd::step_for(a[j]);
            std::vector<float> up = a;
            std::vector<float> down = a;
            up[j] += h;
            down[j] -= h;
            const double reference = (loss_with(transpose_b, up, b) - loss_with(transpose_b, down, b)) / (2.0 * h);
            EXPECT_LT(grad_fd::relative_error(analytic.a[j], static_cast<float>(reference)), grad_fd::kTolerance)
                << "dA[" << j << "] transposed=" << transpose_b;
        }
        for (std::uint32_t j = 0U; j < kK * kN; ++j) {
            const float h = grad_fd::step_for(b[j]);
            std::vector<float> up = b;
            std::vector<float> down = b;
            up[j] += h;
            down[j] -= h;
            const double reference = (loss_with(transpose_b, a, up) - loss_with(transpose_b, a, down)) / (2.0 * h);
            EXPECT_LT(grad_fd::relative_error(analytic.b[j], static_cast<float>(reference)), grad_fd::kTolerance)
                << "dB[" << j << "] transposed=" << transpose_b;
        }
    }
}
