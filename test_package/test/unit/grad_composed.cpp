// The composed operators that are differentiable **through the graph API**, and the line where that
// stops.
//
// `census_gate` R14 puts a `grad` cell on every composed row, and its own note says why the cell
// cannot be left empty: a composed operator's derivative is not implied by its parts, so "no
// decision" would read as a decision. These three -- `mean`, `softmax`, `layer_norm` -- are the
// ones whose derivative a graph can actually reach today: each is a short composition of nodes
// that carry reverses, and a single-row form is what a dense adaptation head uses. The test builds
// the composition node by node, fills the constants it needs, and compares the graph's gradient
// against a difference -- so the claim is that the derivative *is* reachable, not that it is
// implied.
//
// Each case also checks a closed form or an invariant a difference cannot see: the mean's partials
// are all 1/n, and both normalisations must have gradients that sum to zero. A reverse that dropped
// the normaliser's own derivative agrees with a difference on a scaled singleton and fails these.
//
// The rest of the composed surface is `no-grad` in the matrix with its reason written down. The
// interesting one there is `lstm`: one cell is at least seventeen nodes against the graph's cap of
// sixteen, which is a work item about the node vocabulary rather than a missing formula.
//
// 这里测的是**能通过图 API 求导**的组合算子，以及那条线停在哪里。`census_gate` R14 给每一行组合算子
// 都放了 `grad` 格，它自己的注释说了为什么不能留空：组合算子的导数不由它的部分组成，所以"没有决定"
// 会被读成一个决定。这三个——`mean`、`softmax`、`layer_norm`——是今天的图真能到达的：每一个都是若干
// **带反向的节点**的短组合，而单行形式正是稠密自适应头用的形状。测试逐个节点把组合搭出来、把常量填进去，
// 再把图的梯度与差分对照，所以主张是"导数可达"，不是"导数被蕴含"。
//
// 每个用例还额外检查一条差分看不出来的闭式或不变量：均值每个偏导都是 1/n，两个归一化的梯度之和必须
// 为零。漏掉归一化自身导数那一项的反向，会在"同一比例"的单元素上与差分相符，却在这里失败。
//
// 组合面其余的条目在矩阵里是 `no-grad`，理由写下来了。其中有意思的是 `lstm`：一个单元至少十七个节点，
// 而图的上限是十六——那是一条关于节点词汇的工作项，不是一个缺掉的公式。
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

/* One probe shape for all three: a single row of four values. A second row would make `sum`'s
 * scalar result ambiguous, and a scalar reduction is exactly what these three operators need.
 *
 * 三个用例共用一种探针形状：一行四个值。第二行会让 `sum` 的标量结果失去意义，而这三个算子要的正是
 * 标量归约。 */
constexpr uint32_t kN = 4U;

/* A scalar the composition reads from its own slot: `scale` and `shift` take their constant as an
 * input, which is how a caller would use them too.
 *
 * 组合从自己的槽里读的标量：`scale` 与 `shift` 的常量是一个输入，调用方也正是这样用的。 */
struct Constant {
    uint32_t slot;
    float value;
};

struct Case {
    const infr_graph_slot* slots;
    uint32_t slot_count;
    const infr_graph_node* nodes;
    uint32_t node_count;
    const Constant* constants;
    uint32_t constant_count;
    uint32_t input_slot;   /* the slot the difference is taken against */
    uint32_t output_slot;  /* the slot the seed is written to */
    uint32_t output_count; /* how many elements that seed covers */
    size_t retain_bytes;
};

void build(const Case& probe, const std::vector<float>& input, infr_graph* graph, infr_activation_region* activation,
           std::vector<uint8_t>* storage) {
    storage->assign(probe.retain_bytes, 0U);
    EXPECT_EQ(INFR_OK, infr_activation_init(activation, storage->data(), storage->size()));
    EXPECT_EQ(INFR_OK, infr_graph_init(graph, INFR_GRAPH_GRAD, probe.slots, probe.slot_count, probe.nodes,
                                       probe.node_count, nullptr, activation, nullptr));
    std::copy(input.begin(), input.end(), static_cast<float*>(infr_graph_slot_data(graph, probe.input_slot)));
    for (uint32_t i = 0U; i < probe.constant_count; ++i) {
        static_cast<float*>(infr_graph_slot_data(graph, probe.constants[i].slot))[0] = probe.constants[i].value;
    }
}

/* `d(sum(output))/d(input)`, from one forward, a seed of ones, and one reverse pass. */
std::vector<float> graph_gradient(const Case& probe, const std::vector<float>& input) {
    std::vector<uint8_t> storage;
    infr_activation_region activation{};
    infr_graph graph{};
    build(probe, input, &graph, &activation, &storage);
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    float* seed = static_cast<float*>(infr_graph_grad_data(&graph, probe.output_slot));
    for (uint32_t i = 0U; i < probe.output_count; ++i) {
        seed[i] = 1.0F;
    }
    EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));
    const auto* grad = static_cast<const float*>(infr_graph_grad_data(&graph, probe.input_slot));
    return std::vector<float>(grad, grad + kN);
}

/* `sum(output)` after one forward: the quantity the seeded gradient differentiates. */
float graph_value(const Case& probe, const std::vector<float>& input) {
    std::vector<uint8_t> storage;
    infr_activation_region activation{};
    infr_graph graph{};
    build(probe, input, &graph, &activation, &storage);
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* out = static_cast<const float*>(infr_graph_slot_data(&graph, probe.output_slot));
    float total = 0.0F;
    for (uint32_t i = 0U; i < probe.output_count; ++i) {
        total += out[i];
    }
    return total;
}

void expect_matches_difference(const Case& probe, const std::vector<float>& input) {
    const std::vector<float> analytic = graph_gradient(probe, input);
    for (uint32_t i = 0U; i < kN; ++i) {
        const float h = grad_fd::step_for(input[i]);
        std::vector<float> up = input;
        std::vector<float> down = input;
        up[i] += h;
        down[i] -= h;
        const float difference = (graph_value(probe, up) - graph_value(probe, down)) / (2.0F * h);
        EXPECT_NEAR(difference, analytic[i], 1e-3F) << "element " << i;
    }
}

/* Every gradient of a shift-invariant output sums to zero -- the invariant both normalisations have
 * to satisfy, and the one a reverse that forgot the normaliser's own term fails.
 *
 * 平移不变输出的梯度之和为零——两个归一化都必须满足它，而漏掉归一化自身那一项的反向会违反它。 */
void expect_zero_sum(const std::vector<float>& values) {
    float total = 0.0F;
    for (float value : values) {
        total += value;
    }
    EXPECT_NEAR(0.0F, total, 1e-5F) << "a normalisation's gradient sums to zero";
}

// ---------------------------------------------------------------------------------------------
// mean: sum then scale by 1/n.

/* The mean of a row is one number, and `scale` is elementwise over its first input's extent -- so
 * the output slot is a scalar too. Writing it as four elements was the first version of this table
 * and the graph refused it, correctly: a `scale` whose output extent disagrees with its input's
 * would write past what the node computed.
 *
 * 一行的均值是一个数，而 `scale` 按第一个输入的元素数逐元素作用——所以输出槽也是标量。这张表的第一
 * 版把它写成四个元素，图拒绝了它，而且拒绝得对：输出宽度与输入不一致的 `scale` 会写出它算过的范围。 */
const infr_graph_slot kMeanSlots[4] = {
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},
};
const uint32_t kMeanSumIn[1] = {0};
const uint32_t kMeanSumOut[1] = {1};
const uint32_t kMeanScaleIn[2] = {1, 2};
const uint32_t kMeanOut[1] = {3};
const infr_graph_node kMeanNodes[2] = {
    {.op = "sum", .inputs = kMeanSumIn, .input_count = 1, .outputs = kMeanSumOut, .output_count = 1},
    {.op = "scale", .inputs = kMeanScaleIn, .input_count = 2, .outputs = kMeanOut, .output_count = 1},
};
const Constant kMeanConstants[1] = {{2, 0.25F}};
const Case kMean = {kMeanSlots, 4, kMeanNodes, 2, kMeanConstants, 1, 0, 3, 1U, 512U};

// ---------------------------------------------------------------------------------------------
// softmax over a single row: exp, sum, rsqrt, square the reciprocal, scale.

const infr_graph_slot kSoftmaxSlots[6] = {
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* 0 x */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* 1 exp(x) */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 2 sum */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 3 rsqrt(sum) */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 4 1/sum */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* 5 softmax */
};
const uint32_t kSoftmaxExpIn[1] = {0};
const uint32_t kSoftmaxExpOut[1] = {1};
const uint32_t kSoftmaxSumIn[1] = {1};
const uint32_t kSoftmaxSumOut[1] = {2};
const uint32_t kSoftmaxRsqrtIn[1] = {2};
const uint32_t kSoftmaxRsqrtOut[1] = {3};
const uint32_t kSoftmaxSquareIn[2] = {3, 3};
const uint32_t kSoftmaxSquareOut[1] = {4};
const uint32_t kSoftmaxScaleIn[2] = {1, 4};
const uint32_t kSoftmaxOut[1] = {5};
const infr_graph_node kSoftmaxNodes[5] = {
    {.op = "exp", .inputs = kSoftmaxExpIn, .input_count = 1, .outputs = kSoftmaxExpOut, .output_count = 1},
    {.op = "sum", .inputs = kSoftmaxSumIn, .input_count = 1, .outputs = kSoftmaxSumOut, .output_count = 1},
    {.op = "rsqrt", .inputs = kSoftmaxRsqrtIn, .input_count = 1, .outputs = kSoftmaxRsqrtOut, .output_count = 1},
    {.op = "mul", .inputs = kSoftmaxSquareIn, .input_count = 2, .outputs = kSoftmaxSquareOut, .output_count = 1},
    {.op = "scale", .inputs = kSoftmaxScaleIn, .input_count = 2, .outputs = kSoftmaxOut, .output_count = 1},
};
const Case kSoftmax = {kSoftmaxSlots, 6, kSoftmaxNodes, 5, nullptr, 0, 0, 5, kN, 1024U};

// ---------------------------------------------------------------------------------------------
// layer_norm over a single row with eps folded in: mu, x-mu, var, rsqrt(var+eps), scale.

enum : uint32_t {
    LN_X = 0,
    LN_CENTRED = 1,
    LN_SQUARED = 2,
    LN_SUM = 3,
    LN_MU = 4,
    LN_NEG_MU = 5,
    LN_SQ_SUM = 6,
    LN_VAR = 7,
    LN_VAR_EPS = 8,
    LN_RSTD = 9,
    LN_OUT = 10,
    LN_INV_N = 11,
    LN_MINUS_ONE = 12,
    LN_EPS = 13,
    LN_SLOTS = 14,
};

const infr_graph_slot kLayerNormSlots[LN_SLOTS] = {
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* x */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* centred */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* squared */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* sum */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* mu */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* -mu */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* sum of squares */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* var */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* var + eps */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* rstd */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* out */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 1/n */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* -1 */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* eps */
};

const uint32_t kLnSumIn[1] = {LN_X};
const uint32_t kLnSumOut[1] = {LN_SUM};
const uint32_t kLnMuIn[2] = {LN_SUM, LN_INV_N};
const uint32_t kLnMuOut[1] = {LN_MU};
const uint32_t kLnNegIn[2] = {LN_MU, LN_MINUS_ONE};
const uint32_t kLnNegOut[1] = {LN_NEG_MU};
const uint32_t kLnShiftIn[2] = {LN_X, LN_NEG_MU};
const uint32_t kLnShiftOut[1] = {LN_CENTRED};
const uint32_t kLnSquareIn[2] = {LN_CENTRED, LN_CENTRED};
const uint32_t kLnSquareOut[1] = {LN_SQUARED};
const uint32_t kLnSqSumIn[1] = {LN_SQUARED};
const uint32_t kLnSqSumOut[1] = {LN_SQ_SUM};
const uint32_t kLnVarIn[2] = {LN_SQ_SUM, LN_INV_N};
const uint32_t kLnVarOut[1] = {LN_VAR};
const uint32_t kLnEpsIn[2] = {LN_VAR, LN_EPS};
const uint32_t kLnEpsOut[1] = {LN_VAR_EPS};
const uint32_t kLnRstdIn[1] = {LN_VAR_EPS};
const uint32_t kLnRstdOut[1] = {LN_RSTD};
const uint32_t kLnScaleIn[2] = {LN_CENTRED, LN_RSTD};
const uint32_t kLnOut[1] = {LN_OUT};

const infr_graph_node kLayerNormNodes[10] = {
    {.op = "sum", .inputs = kLnSumIn, .input_count = 1, .outputs = kLnSumOut, .output_count = 1},
    {.op = "scale", .inputs = kLnMuIn, .input_count = 2, .outputs = kLnMuOut, .output_count = 1},
    {.op = "scale", .inputs = kLnNegIn, .input_count = 2, .outputs = kLnNegOut, .output_count = 1},
    {.op = "shift", .inputs = kLnShiftIn, .input_count = 2, .outputs = kLnShiftOut, .output_count = 1},
    {.op = "mul", .inputs = kLnSquareIn, .input_count = 2, .outputs = kLnSquareOut, .output_count = 1},
    {.op = "sum", .inputs = kLnSqSumIn, .input_count = 1, .outputs = kLnSqSumOut, .output_count = 1},
    {.op = "scale", .inputs = kLnVarIn, .input_count = 2, .outputs = kLnVarOut, .output_count = 1},
    {.op = "shift", .inputs = kLnEpsIn, .input_count = 2, .outputs = kLnEpsOut, .output_count = 1},
    {.op = "rsqrt", .inputs = kLnRstdIn, .input_count = 1, .outputs = kLnRstdOut, .output_count = 1},
    {.op = "scale", .inputs = kLnScaleIn, .input_count = 2, .outputs = kLnOut, .output_count = 1},
};
const Constant kLayerNormConstants[3] = {{LN_INV_N, 0.25F}, {LN_MINUS_ONE, -1.0F}, {LN_EPS, 0.01F}};
const Case kLayerNorm = {
    kLayerNormSlots, LN_SLOTS, kLayerNormNodes, 10, kLayerNormConstants, 3, LN_X, LN_OUT, kN, 2048U};

class ComposedGrad : public grad_fd::Fixture {};

TEST_F(ComposedGrad, MeanIsDifferentiableAsSumThenScale) {
    const std::vector<float> input = {0.5F, -1.0F, 0.25F, 1.5F};
    expect_matches_difference(kMean, input);
    /* And the closed form: every input's partial is 1/n. Checking it separately means a graph that
     * differentiates *something* consistently cannot pass by agreeing with itself.
     *
     * 再看闭式：每个输入的偏导都是 1/n。单独检查它，意味着一个"一致地对某个东西求导"的图不能靠自
     * 己跟自己一致而通过。 */
    const std::vector<float> analytic = graph_gradient(kMean, input);
    for (uint32_t i = 0U; i < kN; ++i) {
        EXPECT_NEAR(1.0F / static_cast<float>(kN), analytic[i], 1e-6F) << "element " << i;
    }
}

TEST_F(ComposedGrad, SoftmaxIsDifferentiableAsExpSumRsqrtMulScale) {
    const std::vector<float> logits = {0.5F, -1.0F, 0.25F, 1.5F};
    expect_matches_difference(kSoftmax, logits);
    expect_zero_sum(graph_gradient(kSoftmax, logits));
}

TEST_F(ComposedGrad, LayerNormIsDifferentiableAsItsOwnArithmetic) {
    const std::vector<float> input = {0.5F, -1.0F, 0.25F, 1.5F};
    expect_matches_difference(kLayerNorm, input);
    expect_zero_sum(graph_gradient(kLayerNorm, input));
}

} // namespace
