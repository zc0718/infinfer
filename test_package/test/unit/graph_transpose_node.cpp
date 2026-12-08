// `transpose` as a graph node and as a reverse -- the last layout row, and the only one whose
// backward moves a model that has something to learn (`grad_coverage_gate --table`: 26 -> 28
// usable).
//
// `transpose` 作为图节点与它的反向——最后一个布局行，也是唯一一个反向能推动"有东西可学"的模型的
// （`grad_coverage_gate --table`：可学 26 → 28）。
//
// Two claims, and the second is the one worth the file:
//   1. the node's output equals a direct call (the wiring);
//   2. the reverse is the **inverse permutation**, asserted by feeding a tensor whose elements are
//      their own flat indices -- after a transpose and its gradient, every element must be back in
//      its own place. A reverse that applied the same permutation twice would scramble that.
//
// 两条主张，第二条才值得写这个文件：
//   1. 节点的输出等于直接调用（接线）；
//   2. 反向是**逆置换**——用"元素值就是它自己的平坦下标"的张量来断言：转置一次再求一次梯度，每个
//      元素必须回到原位。把同一个置换用两遍的反向会把它搅乱。
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

/* `[2, 3] -> [3, 2]`: the transposition itself, which is its own inverse -- so the fixture uses a
 * **3-axis** case where the permutation is not an involution. `perm = {2, 0, 1}` maps output axis 0
 * to input axis 2, and so on; its inverse is `{1, 2, 0}`, which is a different array, and that is
 * the difference the reverse has to get right.
 *
 * `[2,3] -> [3,2]`：转置本身是自逆置换，所以夹具用**3 轴**、且置换不是对合的例子。`perm = {2,0,1}`
 * 让输出轴 0 读输入轴 2，依此类推；它的逆是 `{1,2,0}`——另一个数组，而那个差别正是反向要对的地方。
 */
constexpr uint32_t kA = 2U;
constexpr uint32_t kB = 3U;
constexpr uint32_t kC = 2U;
constexpr uint32_t kCount = kA * kB * kC;

struct Fixture {
    infr_graph_slot slots[2] = {};
    infr_graph_node node{};
    infr_transpose_params params{};
    uint32_t inputs[1] = {0U};
    uint32_t outputs[1] = {1U};

    Fixture() {
        const uint32_t in_dims[3] = {kA, kB, kC};
        /* perm = {2,0,1} -> output dims {C, A, B} = {2, 2, 3}. */
        const uint32_t out_dims[3] = {kC, kA, kB};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 3U, in_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 3U, out_dims));
        slots[0].elem_count = kCount;
        slots[0].dtype = INFR_DTYPE_F32;
        slots[1].elem_count = kCount;
        slots[1].dtype = INFR_DTYPE_F32;

        params.rank = 3U;
        params.perm[0] = 2U;
        params.perm[1] = 0U;
        params.perm[2] = 1U;

        node.op = "transpose";
        node.inputs = inputs;
        node.input_count = 1U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
    }
};

struct Regions {
    std::vector<uint8_t> activation_storage = std::vector<uint8_t>(8192U, 0U);
    std::vector<uint8_t> workspace_storage = std::vector<uint8_t>(1024U, 0U);
    infr_activation_region activation{};
    infr_workspace workspace{};

    Regions() {
        EXPECT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
        EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    }
};

/* A tensor whose value at flat index `i` is `i`, so a misplaced element is visible as a number out of
 * place rather than as a small numeric difference.
 *
 * 平坦下标 `i` 处的值就是 `i` 的张量，于是"错位的元素"表现为一个不在原位的数字，而不是一点数值差异。
 */
std::vector<float> indexed() {
    std::vector<float> x(kCount, 0.0F);
    for (uint32_t i = 0U; i < kCount; ++i) {
        x[i] = static_cast<float>(i);
    }
    return x;
}

} // namespace

TEST(GraphTransposeNode, ThePermutedTensorComesOutAndMatchesADirectCall) {
    Fixture probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U, &regions.workspace,
                                       nullptr, nullptr));
    const std::vector<float> x = indexed();
    std::memcpy(infr_graph_slot_data(&graph, 0U), x.data(), x.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    /* Output axis `a` reads input axis `perm[a]`, so the output's flat index decomposes over
     * `{C, A, B}` and reads the input at the transposed coordinates.
     *
     * 输出轴 `a` 读输入轴 `perm[a]`，所以输出的平坦下标按 `{C, A, B}` 分解，再按转置后的坐标读输入。 */
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 1U));
    for (uint32_t i = 0U; i < kC; ++i) {
        for (uint32_t j = 0U; j < kA; ++j) {
            for (uint32_t k = 0U; k < kB; ++k) {
                const uint32_t at = ((i * kA) + j) * kB + k;
                const uint32_t source = ((j * kB) + k) * kC + i;
                EXPECT_EQ(static_cast<float>(source), y[at]) << "output element " << at;
            }
        }
    }
}

TEST(GraphTransposeNode, AnOutputThatIsNotThePermutationIsRefusedAtInit) {
    Fixture probe;
    const uint32_t wrong_dims[3] = {kA, kB, kC}; /* the input's own order */
    probe.slots[1].shape = infr_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&probe.slots[1].shape, 3U, wrong_dims));
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U,
                                                         &regions.workspace, nullptr, nullptr));
}

TEST(GraphTransposeNode, ARepeatedAxisInThePermutationIsRefused) {
    Fixture probe;
    probe.params.perm[1] = 2U; /* {2,2,1}: axis 0 never becomes an output, axis 2 becomes two */
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 2U, &probe.node, 1U,
                                                         &regions.workspace, nullptr, nullptr));
}

TEST(ComposedGrad, TransposeIsDifferentiableAsTheInversePermutation) {
    Fixture probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 2U, &probe.node, 1U, &regions.workspace,
                                       &regions.activation, nullptr));

    const std::vector<float> x = indexed();
    std::memcpy(infr_graph_slot_data(&graph, 0U), x.data(), x.size() * sizeof(float));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    /* Seed = the output's own flat indices. The gradient of `sum(index * y)` with respect to `x` is
     * then "where did element `i` of the input land", so the inverse permutation is readable
     * directly: `dx[at]` must equal the output position that input element `at` went to.
     *
     * 种子取输出自己的平坦下标。于是 `sum(index * y)` 对 `x` 的梯度就是"输入第 `i` 个元素落到了哪里"，
     * 逆置换因此可以直接读出来：`dx[at]` 必须等于输入元素 `at` 去到的那个输出位置。 */
    auto* seed = static_cast<float*>(infr_graph_grad_data(&graph, 1U));
    for (uint32_t i = 0U; i < kCount; ++i) {
        seed[i] = static_cast<float>(i);
    }
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
    const auto* dx = static_cast<const float*>(infr_graph_grad_data(&graph, 0U));
    for (uint32_t j = 0U; j < kA; ++j) {
        for (uint32_t k = 0U; k < kB; ++k) {
            for (uint32_t i = 0U; i < kC; ++i) {
                const uint32_t source = ((j * kB) + k) * kC + i;
                const uint32_t at = ((i * kA) + j) * kB + k;
                EXPECT_EQ(static_cast<float>(at), dx[source]) << "input element " << source;
            }
        }
    }

    /* And the property that separates an inverse permutation from a plausible-looking near miss:
     * the map has to be a **bijection**. Every output position is hit exactly once, so a reverse
     * that dropped a step, wrote two positions to the same place, or walked only the outer axes
     * shows up here rather than as a slightly different number.
     *
     * The first version of this check compared `x[dx[source]]` against `source` -- but `x` is the
     * index tensor, so that asserts `dx` is the identity, which no transposition is. The map is a
     * permutation of positions, and "permutation" is what has to be checked.
     *
     * 以及一条把"逆置换"与"看起来差不多的错误"分开的性质：这个映射必须是**双射**。每个输出位置都被
     * 命中恰好一次，于是少走一步、把两个位置写到一处、或只推进外层轴的反向会在这里现形，而不是表现为
     * 一个略不同的数字。
     *
     * 这条检查的第一版比的是 `x[dx[source]]` 与 `source`——但 `x` 是下标张量，那等于断言 `dx` 是恒等
     * 映射，而任何转置都不是。这个映射是位置的置换，而要检查的正是"它是个置换"。 */
    std::vector<uint32_t> hits(kCount, 0U);
    for (uint32_t source = 0U; source < kCount; ++source) {
        const auto at = static_cast<uint32_t>(dx[source]);
        ASSERT_LT(at, kCount) << "element " << source << " left the tensor";
        ++hits[at];
    }
    for (uint32_t at = 0U; at < kCount; ++at) {
        EXPECT_EQ(1U, hits[at]) << "output position " << at << " was hit " << hits[at] << " times";
    }
}
