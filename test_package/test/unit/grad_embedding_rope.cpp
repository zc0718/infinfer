// The last two composed operators a graph can differentiate: `embedding` and `rope`.
//
// 图能求导的最后两个组合算子：`embedding` 与 `rope`。
//
// Both reverses live in the **training unit**, not in a kernel body: each needs three things at once
// (the incoming gradient, plus a node input the kernel contract cannot see) and a registered
// reverse body receives two. `fc`, `div` and `sum` are reversed the same way, and the reason is the
// same: a scatter and a rotation's transpose are arithmetic over data the pass can already read.
//
// 两个反向都在**训练单元**里，不在内核体里：每个都需要同时拿到三样东西（上游梯度，加上一样内核
// 契约看不见的节点输入），而已注册的反向体只收到两样。`fc`、`div`、`sum` 也是这么做的，理由也
// 相同：一次 scatter与服务一次旋转的转置，都是对这一趟已经读得到的数据做算术。
//
// What a difference **cannot** see, and is therefore asserted exactly:
//   * embedding: a token listed twice must accumulate twice -- with a single occurrence the claim
//     would be indistinguishable from "overwrite";
//   * embedding: a row nobody named must be exactly zero, not merely small;
//   * rope: the angle tables are constants by contract and receive exactly nothing.
//
// 差分**看不见**、因此被精确断言的东西：
//   * embedding：列了两次的 token 必须累加两次——只出现一次的话，这个主张与"覆盖"无法区分；
//   * embedding：没人点到的行必须**恰好**为零，而不只是很小；
//   * rope：角度表按契约是常量，必须恰好一无所获。
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

constexpr uint32_t kActivationBytes = 8192U;

/* In `INFR_GRAPH_GRAD` a **parameter** slot is allocated from the state leg and everything else --
 * including every gradient buffer -- from the activation leg. An embedding's table and rope's angle
 * tables are parameters, so they need a state region; supplying one keeps the fixtures declaring
 * what the operators actually are instead of demoting weights to activations to fit the harness.
 *
 * 在 `INFR_GRAPH_GRAD` 里，**参数**槽从状态腿分配，别的（包括所有梯度缓冲）从激活腿分配。嵌入表与
 * rope 的角度表都是参数，所以需要一块状态区域；把它提供出来，夹具才是在说算子实际是什么，而不是为了
 * 迁就骨架把权重降级成激活。
 */
struct Regions {
    std::vector<uint8_t> state_storage = std::vector<uint8_t>(512U, 0U);
    std::vector<uint8_t> activation_storage = std::vector<uint8_t>(kActivationBytes, 0U);
    std::vector<uint8_t> workspace_storage = std::vector<uint8_t>(512U, 0U);
    infr_state_region state{};
    infr_activation_region activation{};
    infr_workspace workspace{};

    Regions() {
        EXPECT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
        EXPECT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
        EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    }
};

/* ------------------------------------------------------------------------------------------------
 * embedding: a [3, 2] table, three tokens, one of them repeated.
 *
 * embedding：一张 [3, 2] 的表、三个 token，其中一个重复。
 */
constexpr uint32_t kVocabulary = 3U;
constexpr uint32_t kDim = 2U;
constexpr uint32_t kTokens = 3U;
constexpr uint32_t kTableCount = kVocabulary * kDim;
constexpr uint32_t kOutCount = kTokens * kDim;

const std::vector<float> kTable = {0.5F, -1.5F, 2.0F, 0.25F, -3.0F, 4.0F};
/* `{2, 0, 2}`: row 2 is read twice, row 1 is never read. Both facts are asserted below.
 *
 * `{2, 0, 2}`：第 2 行被读两次，第 1 行一次也没被读。两件事都在下面断言。 */
const std::vector<int32_t> kIndices = {2, 0, 2};

struct EmbeddingGraph {
    infr_graph_slot slots[3] = {};
    infr_graph_node node{};
    infr_embedding_params params{};
    uint32_t inputs[2] = {0U, 1U};
    uint32_t outputs[1] = {2U};

    EmbeddingGraph() {
        const uint32_t table_dims[2] = {kVocabulary, kDim};
        const uint32_t index_dims[1] = {kTokens};
        const uint32_t out_dims[2] = {kTokens, kDim};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 2U, table_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 1U, index_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 2U, out_dims));
        slots[0].elem_count = kTableCount;
        slots[0].dtype = INFR_DTYPE_F32;
        slots[0].is_parameter = 1U; /* the table is the weight this operator trains */
        slots[1].elem_count = kTokens;
        slots[1].dtype = INFR_DTYPE_I32;
        slots[2].elem_count = kOutCount;
        slots[2].dtype = INFR_DTYPE_F32;

        params.tokens = kTokens;
        node.op = "embedding";
        node.inputs = inputs;
        node.input_count = 2U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
    }
};

/* One forward + one seeded reverse, returning the gradient on the table.
 *
 * 一次前向加一次带种子的反向，返回表上的梯度。 */
std::vector<float> embedding_gradient(const std::vector<float> &table, const std::vector<float> &seed) {
    EmbeddingGraph probe;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 3U, &probe.node, 1U, nullptr,
                                       &regions.activation, &regions.state));
    std::memcpy(infr_graph_slot_data(&graph, 0U), table.data(), table.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kIndices.data(), kIndices.size() * sizeof(int32_t));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    auto *seed_slot = static_cast<float *>(infr_graph_grad_data(&graph, 2U));
    for (uint32_t i = 0U; i < kOutCount; ++i) {
        seed_slot[i] = seed[i];
    }
    EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));
    const auto *grad = static_cast<const float *>(infr_graph_grad_data(&graph, 0U));
    return std::vector<float>(grad, grad + kTableCount);
}

/* `sum(seed * output)` after one forward -- the quantity the seeded gradient differentiates.
 *
 * 一次前向之后的 `sum(seed * output)`——被种了梯度的那个量。 */
float embedding_value(const std::vector<float> &table, const std::vector<float> &seed) {
    EmbeddingGraph probe;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 3U, &probe.node, 1U, nullptr,
                                       &regions.activation, &regions.state));
    std::memcpy(infr_graph_slot_data(&graph, 0U), table.data(), table.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kIndices.data(), kIndices.size() * sizeof(int32_t));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto *out = static_cast<const float *>(infr_graph_slot_data(&graph, 2U));
    float total = 0.0F;
    for (uint32_t i = 0U; i < kOutCount; ++i) {
        total += seed[i] * out[i];
    }
    return total;
}

/* ------------------------------------------------------------------------------------------------
 * rope: a [2, 2, 4] input against tables whose two halves hold **different** angles.
 *
 * rope：一个 [2, 2, 4] 输入，表的两半存**不同**的角。
 *
 * Different on purpose: with a proper rotation the two halves' `sin` columns are equal, so a reverse
 * that read the wrong one would agree with a difference anyway. An improper table is still legal
 * here -- nothing validates `cos^2 + sin^2 = 1` -- and it is the fixture in which the column the
 * reverse reads actually matters.
 *
 * 故意不同：正规旋转两半的 `sin` 列相等，于是"反向读错列"会和差分照样对上。非正规的表在这里
 * 仍然合法——没有任何东西校验 `cos^2 + sin^2 = 1`——而它正是"反向读哪一列"真会显现的夹具。
 */
constexpr uint32_t kPositions = 2U;
constexpr uint32_t kHeads = 2U;
constexpr uint32_t kRopeDim = 4U;
constexpr uint32_t kRopeCount = kPositions * kHeads * kRopeDim;
constexpr uint32_t kTableRows = kPositions;
constexpr uint32_t kRopeTableCount = kTableRows * kRopeDim;

const std::vector<float> kRopeInput = {1.0F, -2.0F, 3.0F,  -0.5F, 2.5F, 1.5F,  -1.0F, 0.75F,
                                       -1.5F, 0.5F, 2.0F, 3.0F,  0.25F, -2.5F, 1.0F,  4.0F};
const std::vector<float> kRopeCos = {0.6F, 0.0F, 0.5F, 0.9F, -0.8F, 1.0F, 0.3F, 0.2F};
const std::vector<float> kRopeSin = {0.8F, 1.0F, 0.9F, 0.1F, 0.6F, 0.0F, 0.7F, 0.5F};
/* A seed with distinct values: an all-ones seed makes the two halves of a pair contribute the same
 * thing to `sum(y)`, and a reverse that mixed them up would cancel out of the difference.
 *
 * 一份取值互不相同的种子：全 1 种子让一对里的两个半区对 `sum(y)` 贡献相同，而"把两者搞混"的反向
 * 会在差分里相互抵消。
 */
const std::vector<float> kRopeSeed = {1.0F, -0.5F, 2.0F, 0.25F, -1.5F, 0.75F, 1.0F, -2.0F,
                                     0.5F, 1.5F, -0.25F, 1.0F, 2.5F, -1.0F, 0.5F, 3.0F};

struct RopeGraph {
    infr_graph_slot slots[4] = {};
    infr_graph_node node{};
    infr_rope_params params{};
    uint32_t inputs[3] = {0U, 1U, 2U};
    uint32_t outputs[1] = {3U};

    RopeGraph() {
        const uint32_t x_dims[3] = {kPositions, kHeads, kRopeDim};
        const uint32_t table_dims[2] = {kTableRows, kRopeDim};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 3U, x_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 2U, table_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 2U, table_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[3].shape, 3U, x_dims));
        slots[0].elem_count = kRopeCount;
        slots[0].dtype = INFR_DTYPE_F32;
        slots[1].elem_count = kRopeTableCount;
        slots[1].dtype = INFR_DTYPE_F32;
        slots[1].is_parameter = 1U; /* constants, but declared parameters: proves they get nothing */
        slots[2].elem_count = kRopeTableCount;
        slots[2].dtype = INFR_DTYPE_F32;
        slots[2].is_parameter = 1U;
        slots[3].elem_count = kRopeCount;
        slots[3].dtype = INFR_DTYPE_F32;

        params.positions = kPositions;
        params.start = 0U;
        node.op = "rope";
        node.inputs = inputs;
        node.input_count = 3U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
    }
};

std::vector<float> rope_gradient(const std::vector<float> &input, std::vector<float> *table_grads) {
    RopeGraph probe;
    Regions regions;
    /* `rdim` floats of scratch: `infr_rope_f32` rotates with a working copy of the two halves, and
     * the graph lends its own region here (a training graph would have to be given one).
     *
     * `dim` 个 float 的临时空间：`infr_rope_f32` 用一份两半区的拷贝来旋转，而这里由图层借出自己
     * 的区域（训练图则必须被给一块）。 */
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 4U, &probe.node, 1U, &regions.workspace,
                                       &regions.activation, &regions.state));
    std::memcpy(infr_graph_slot_data(&graph, 0U), input.data(), input.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kRopeCos.data(), kRopeCos.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), kRopeSin.data(), kRopeSin.size() * sizeof(float));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    auto *seed_slot = static_cast<float *>(infr_graph_grad_data(&graph, 3U));
    for (uint32_t i = 0U; i < kRopeCount; ++i) {
        seed_slot[i] = kRopeSeed[i];
    }
    EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));
    if (table_grads != nullptr) {
        for (uint32_t table = 1U; table <= 2U; ++table) {
            const auto *grad = static_cast<const float *>(infr_graph_grad_data(&graph, table));
            table_grads->insert(table_grads->end(), grad, grad + kRopeTableCount);
        }
    }
    const auto *grad = static_cast<const float *>(infr_graph_grad_data(&graph, 0U));
    return std::vector<float>(grad, grad + kRopeCount);
}

float rope_value(const std::vector<float> &input) {
    RopeGraph probe;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 4U, &probe.node, 1U, &regions.workspace,
                                       &regions.activation, &regions.state));
    std::memcpy(infr_graph_slot_data(&graph, 0U), input.data(), input.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kRopeCos.data(), kRopeCos.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), kRopeSin.data(), kRopeSin.size() * sizeof(float));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto *out = static_cast<const float *>(infr_graph_slot_data(&graph, 3U));
    float total = 0.0F;
    for (uint32_t i = 0U; i < kRopeCount; ++i) {
        total += kRopeSeed[i] * out[i];
    }
    return total;
}

} // namespace

TEST(ComposedGrad, EmbeddingIsDifferentiableAsAnAccumulatingScatter) {
    /* A non-uniform seed: with ones, every selected row's gradient would be a row of ones and a
     * scatter that lost the seed's shape would still match.
     *
     * 非均匀种子：用全 1 的话，每个被选中行的梯度都会是一行 1，而一个弄丢了种子形状的 scatter
     * 也对得上。 */
    const std::vector<float> seed = {1.0F, -2.0F, 0.5F, 3.0F, -0.25F, 1.5F};
    const std::vector<float> analytic = embedding_gradient(kTable, seed);

    for (uint32_t element = 0U; element < kTableCount; ++element) {
        /* The step is `1e-2` here, not the harness's `1e-3`, and the reason is measured rather than
         * defensive: the differentiated quantity is a weighted sum of three output rows, so it sits
         * around 4 while the perturbed element is around 0.5. At `h = 1e-3` the two samples differ by
         * `1e-3` against a rounding floor of `2.4e-7` each, and the difference came back with a
         * relative error of **2.7e-4** -- four times over INV-9's tolerance, from a reverse that is
         * exactly right. Widening the step is the fix the shared harness documents for the same
         * effect (`grad_fd::step_for`); the tolerance itself is left alone.
         *
         * 这里的步长是 `1e-2` 而不是骨架的 `1e-3`，理由是**量出来的**而不是防御性的：被微分的量是
         * 三行输出的加权和，量级约 4，而被扰动的元素约 0.5。`h = 1e-3` 时两个采样只差 `1e-3`，各自
         * 的舍入底噪是 `2.4e-7`，差分回来的相对误差是 **2.7e-4**——是 INV-9 容差的四倍，而反向完全
         * 正确。放大步长正是共用骨架为同一效应写下的做法（`grad_fd::step_for`）；容差本身不动。 */
        const float magnitude = std::fabs(kTable[element]) > 1.0F ? std::fabs(kTable[element]) : 1.0F;
        const float h = 1e-2F * magnitude;
        std::vector<float> up = kTable;
        std::vector<float> down = kTable;
        up[element] += h;
        down[element] -= h;
        const float difference = (embedding_value(up, seed) - embedding_value(down, seed)) / (2.0F * h);
        EXPECT_LE(grad_fd::relative_error(analytic[element], difference), grad_fd::kTolerance)
            << "table element " << element;
    }

    /* The accumulation, exactly: row 2 was named twice, so its gradient is exactly twice the seed
     * rows that named it; row 1 was named never, so it is exactly zero -- not "within tolerance of
     * zero", which an overwrite-style reverse would also satisfy.
     *
     * 累加，精确地：第 2 行被点名两次，所以它的梯度恰好是点名它的那些种子行之和的两倍；第 1 行
     * 一次也没被点名，所以恰好为零——不是"在零的容差内"，那是一个覆盖式反向也能满足的说法。 */
    for (uint32_t d = 0U; d < kDim; ++d) {
        EXPECT_EQ(seed[d] + seed[4U + d], analytic[(2U * kDim) + d]) << "row 2 element " << d;
        EXPECT_EQ(0.0F, analytic[kDim + d]) << "row 1 element " << d;
    }
    /* Row 0 was named once (token 1), so it is that seed row and nothing else.
     *
     * 第 0 行被点名一次（token 1），所以它就是那一行种子，别的不含。 */
    for (uint32_t d = 0U; d < kDim; ++d) {
        EXPECT_EQ(seed[2U + d], analytic[d]) << "row 0 element " << d;
    }
}

TEST(ComposedGrad, RopeIsDifferentiableAsTheTransposedRotation) {
    std::vector<float> table_grads;
    const std::vector<float> analytic = rope_gradient(kRopeInput, &table_grads);

    for (uint32_t element = 0U; element < kRopeCount; ++element) {
        const float h = grad_fd::step_for(kRopeInput[element]);
        std::vector<float> up = kRopeInput;
        std::vector<float> down = kRopeInput;
        up[element] += h;
        down[element] -= h;
        const float difference = (rope_value(up) - rope_value(down)) / (2.0F * h);
        EXPECT_LE(grad_fd::relative_error(analytic[element], difference), grad_fd::kTolerance)
            << "input element " << element;
    }

    /* The tables are constants by contract, so they receive exactly nothing -- asserted rather than
     * assumed, because a reverse that rotated the *tables* instead of the input would still be a
     * rotation and would still agree with a difference taken against the input.
     *
     * 角度表按契约是常量，所以它们恰好一无所获——断言而不是假定，因为一个旋转**表**而不是输入的
     * 反向仍然是旋转，对输入的差分也仍然对得上。 */
    for (size_t i = 0U; i < table_grads.size(); ++i) {
        EXPECT_EQ(0.0F, table_grads[i]) << "table element " << i;
    }
}

TEST(ComposedGrad, AFreezenEmbeddingTableLearnsNothing) {
    /* Freezing is the one thing a table's gradient buffer is allowed to refuse: `writable` answers
     * "may this run learn this?" and a frozen parameter reads back exactly zero. The reverse has to
     * go through that door -- an accumulating scatter that wrote straight into the buffer would
     * teach a frozen table on every step, silently.
     *
     * 冻结是表的梯度缓冲唯一被允许拒绝的事：`writable` 回答的是"这一次允许学它吗"，而冻结的参数
     * 读回来恰好是零。反向必须走那道门——直接往缓冲里写的累加 scatter 会每步都悄悄教会一张冻结
     * 的表。
     */
    const std::vector<float> seed = {1.0F, -2.0F, 0.5F, 3.0F, -0.25F, 1.5F};
    EmbeddingGraph probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 3U, &probe.node, 1U, nullptr,
                                       &regions.activation, &regions.state));
    ASSERT_EQ(INFR_OK, infr_graph_set_trainable(&graph, nullptr, 0U));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kTable.data(), kTable.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kIndices.data(), kIndices.size() * sizeof(int32_t));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    auto *seed_slot = static_cast<float *>(infr_graph_grad_data(&graph, 2U));
    for (uint32_t i = 0U; i < kOutCount; ++i) {
        seed_slot[i] = seed[i];
    }
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
    const auto *grad = static_cast<const float *>(infr_graph_grad_data(&graph, 0U));
    for (uint32_t i = 0U; i < kTableCount; ++i) {
        EXPECT_EQ(0.0F, grad[i]) << "frozen table element " << i;
    }
}

TEST(ComposedGrad, TheEmbeddingReverseReadsTheIndicesSlotNotTheForwardsCopy) {
    /* A gather's gradient with respect to the table depends on **`dy` and the index slot**, and on
     * nothing the forward produced -- so a caller is free to write new tokens and take the gradient
     * without a second forward. This is what the reverse's own bound check exists for: it cannot
     * assume the forward ran with the indices now in the slot, and it must not write outside the
     * table when they name a row that is not there.
     *
     * 汇聚对表的梯度只取决于 **`dy` 与下标槽**，与一次前向产出的任何东西无关——所以调用方可以写
     * 新的 token 再取梯度，不必再跑一次前向。反向自己的上界检查正是为此存在：它不能假定前向用的是
     * 此刻槽里的下标，而当下标点到一行并不存在的行时，它绝不能写到表外面去。
     */
    EmbeddingGraph probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 3U, &probe.node, 1U, nullptr,
                                       &regions.activation, &regions.state));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kTable.data(), kTable.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kIndices.data(), kIndices.size() * sizeof(int32_t));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    /* All three tokens now name row 1, which the forward never read.
     *
     * 三个 token 现在都点名第 1 行——前向一次也没读过它。 */
    const std::vector<int32_t> rewritten = {1, 1, 1};
    std::memcpy(infr_graph_slot_data(&graph, 1U), rewritten.data(), rewritten.size() * sizeof(int32_t));
    auto *seed = static_cast<float *>(infr_graph_grad_data(&graph, 2U));
    for (uint32_t i = 0U; i < kOutCount; ++i) {
        seed[i] = 1.0F;
    }
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
    const auto *grad = static_cast<const float *>(infr_graph_grad_data(&graph, 0U));
    for (uint32_t d = 0U; d < kDim; ++d) {
        EXPECT_EQ(3.0F, grad[kDim + d]) << "row 1 element " << d;
        EXPECT_EQ(0.0F, grad[d]) << "row 0 element " << d;
        EXPECT_EQ(0.0F, grad[(2U * kDim) + d]) << "row 2 element " << d;
    }

    /* And an index past the table is refused by the reverse rather than written past the end.
     *
     * 而越界的下标会被反向拒绝，而不是写到表末尾之外。 */
    const std::vector<int32_t> too_far = {0, kVocabulary, 1};
    std::memcpy(infr_graph_slot_data(&graph, 1U), too_far.data(), too_far.size() * sizeof(int32_t));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_backward(&graph));
}
