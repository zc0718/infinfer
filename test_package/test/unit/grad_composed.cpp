// The composed operators that are differentiable **through the graph API**, and the line where that
// stops.
//
// `census_gate` R14 puts a `grad` cell on every composed row, and its own note says why the cell
// cannot be left empty: a composed operator's derivative is not implied by its parts, so "no
// decision" would read as a decision. These six -- `mean`, `softmax`, `layer_norm`, `rms_norm`,
// `attention`, `attention_cache` -- are the ones whose derivative a graph can actually reach today:
// each is a short composition of nodes that carry reverses, and a single-row form is what a dense
// adaptation head uses. The test builds the composition node by node, fills the constants it needs,
// and compares the graph's gradient against a difference -- so the claim is that the derivative
// *is* reachable, not that it is implied.
//
// The other two used to be listed here as blocked by the **node vocabulary** -- "there is no gather
// or permute node" -- and that turned out to be wrong in a way worth keeping: neither operator ever
// needed a permutation over flat slots. `embedding` reads the table's rows by **index** (an int32
// operand, which a slot has always been able to carry) and `rope` rotates element pairs inside its
// own routine from `cos`/`sin` tensor operands. Both are nodes now and both are differentiable, so
// their cases live in `grad_embedding_rope.cpp`.
//
// 其余两行原先在这里被记成被**节点词汇**挡住——"没有 gather、也没有 permute 节点"——而那个说法
// 错了，错得值得留下来：两者从来都不需要平坦槽上的重排。`embedding` 按**下标**读表的行（一个槽
// 一直承载得下的 int32 操作数），`rope` 在自己的例程内部按 `cos`/`sin` 两张张量操作数旋转成对的
// 元素。两者现在都是节点、也都能求导，所以它们的用例在 `grad_embedding_rope.cpp` 里。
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

/* A constant with more than one element -- a key table, a value table. `Constant` writes `[0]`
 * only, which was enough while every composition was a normalisation; attention reads whole tables,
 * and a table of zeros would make every score equal and every gradient zero.
 *
 * 多元素常量——一张 key 表、一张 value 表。`Constant` 只写 `[0]`，在每个组合都是归一化的时候够用；
 * 注意力读整张表，而全零的表会让每个分数相等、每个梯度为零。
 */
struct Vector {
    uint32_t slot;
    const float* values;
    uint32_t count;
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
    /* Appended after the first three cases existed, so their initialisers stay valid: an aggregate
     * that omits these leaves them null, which is exactly "no vector constants".
     *
     * 在前三个用例之后追加，于是它们的初始化式仍然有效：聚合初始化省略这两个就留下空值，
     * 而那正是“没有向量常量”。 */
    const Vector* vectors;
    uint32_t vector_count;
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
    for (uint32_t i = 0U; i < probe.vector_count; ++i) {
        std::copy(probe.vectors[i].values, probe.vectors[i].values + probe.vectors[i].count,
                  static_cast<float*>(infr_graph_slot_data(graph, probe.vectors[i].slot)));
    }
}

/* `d(sum(output))/d(input)`, from one forward, a seed of ones (or `seed`, when given) and one
 * reverse pass. */
std::vector<float> graph_gradient(const Case& probe, const std::vector<float>& input,
                                  const std::vector<float>* seed_values = nullptr) {
    std::vector<uint8_t> storage;
    infr_activation_region activation{};
    infr_graph graph{};
    build(probe, input, &graph, &activation, &storage);
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    float* seed = static_cast<float*>(infr_graph_grad_data(&graph, probe.output_slot));
    for (uint32_t i = 0U; i < probe.output_count; ++i) {
        seed[i] = seed_values == nullptr ? 1.0F : (*seed_values)[i];
    }
    EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));
    const auto* grad = static_cast<const float*>(infr_graph_grad_data(&graph, probe.input_slot));
    return std::vector<float>(grad, grad + kN);
}

/* `sum(output)` after one forward: the quantity the seeded gradient differentiates. With a seed,
 * `sum(seed * output)` -- the weight matters for an output that sums to zero on its own.
 *
 * 一次前向之后的 `sum(output)`：被种了梯度的那个量。给了种子则是 `sum(seed * output)`——当输出
 * 自身的和为零时，这个权重是决定性的。 */
float graph_value(const Case& probe, const std::vector<float>& input, const std::vector<float>* seed_values = nullptr) {
    std::vector<uint8_t> storage;
    infr_activation_region activation{};
    infr_graph graph{};
    build(probe, input, &graph, &activation, &storage);
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* out = static_cast<const float*>(infr_graph_slot_data(&graph, probe.output_slot));
    float total = 0.0F;
    for (uint32_t i = 0U; i < probe.output_count; ++i) {
        total += seed_values == nullptr ? out[i] : (*seed_values)[i] * out[i];
    }
    return total;
}

void expect_matches_difference(const Case& probe, const std::vector<float>& input,
                               const std::vector<float>* seed_values = nullptr) {
    const std::vector<float> analytic = graph_gradient(probe, input, seed_values);
    for (uint32_t i = 0U; i < kN; ++i) {
        const float h = grad_fd::step_for(input[i]);
        std::vector<float> up = input;
        std::vector<float> down = input;
        up[i] += h;
        down[i] -= h;
        const float difference =
            (graph_value(probe, up, seed_values) - graph_value(probe, down, seed_values)) / (2.0F * h);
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

// ---------------------------------------------------------------------------------------------
// rms_norm: mean of squares, + eps, rsqrt, scale. No mean subtraction, so unlike the two centred
// normalisations its gradient does **not** sum to zero -- which is why this case carries no
// `expect_zero_sum`: asserting it here would be asserting the wrong invariant.
//
// rms_norm：平方的均值、加 eps、开方取倒数、缩放。不减均值，所以与两个居中归一化不同，它的梯度
// **不**为零和——这就是本用例不带 `expect_zero_sum` 的原因：在这里断言它等于断言错的不变量。

enum : uint32_t {
    RMS_X = 0,
    RMS_SQUARED = 1,
    RMS_SUM = 2,
    RMS_MS = 3,
    RMS_MS_EPS = 4,
    RMS_RSTD = 5,
    RMS_OUT = 6,
    RMS_EPS = 7,
    RMS_INV_N = 8,
    RMS_SLOTS = 9,
};

const infr_graph_slot kRmsSlots[RMS_SLOTS] = {
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* 0 x */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* 1 x^2 */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 2 sum of squares */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 3 mean of squares */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 4 + eps */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 5 rstd */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* 6 out */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 7 eps */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 8 1/n */
};

const uint32_t kRmsSquareIn[2] = {RMS_X, RMS_X};
const uint32_t kRmsSquareOut[1] = {RMS_SQUARED};
const uint32_t kRmsSumIn[1] = {RMS_SQUARED};
const uint32_t kRmsSumOut[1] = {RMS_SUM};
const uint32_t kRmsMeanIn[2] = {RMS_SUM, RMS_INV_N};
const uint32_t kRmsMeanOut[1] = {RMS_MS};
const uint32_t kRmsEpsIn[2] = {RMS_MS, RMS_EPS};
const uint32_t kRmsEpsOut[1] = {RMS_MS_EPS};
const uint32_t kRmsRstdIn[1] = {RMS_MS_EPS};
const uint32_t kRmsRstdOut[1] = {RMS_RSTD};
const uint32_t kRmsScaleIn[2] = {RMS_X, RMS_RSTD};
const uint32_t kRmsOut[1] = {RMS_OUT};

const infr_graph_node kRmsNodes[6] = {
    {.op = "mul", .inputs = kRmsSquareIn, .input_count = 2, .outputs = kRmsSquareOut, .output_count = 1},
    {.op = "sum", .inputs = kRmsSumIn, .input_count = 1, .outputs = kRmsSumOut, .output_count = 1},
    {.op = "scale", .inputs = kRmsMeanIn, .input_count = 2, .outputs = kRmsMeanOut, .output_count = 1},
    {.op = "add", .inputs = kRmsEpsIn, .input_count = 2, .outputs = kRmsEpsOut, .output_count = 1},
    {.op = "rsqrt", .inputs = kRmsRstdIn, .input_count = 1, .outputs = kRmsRstdOut, .output_count = 1},
    {.op = "scale", .inputs = kRmsScaleIn, .input_count = 2, .outputs = kRmsOut, .output_count = 1},
};
const Constant kRmsConstants[2] = {{RMS_EPS, 0.01F}, {RMS_INV_N, 1.0F / static_cast<float>(kN)}};
const Case kRmsNorm = {kRmsSlots, RMS_SLOTS, kRmsNodes, 6, kRmsConstants, 2, RMS_X, RMS_OUT, kN, 2048U};

// ---------------------------------------------------------------------------------------------
// attention, one query row: `scores = q K^T`, stable softmax, then `p V`.
//
// The `max` node inside it has no reverse (the matrix keeps its own cell `no-grad`), and this case
// is what makes that acceptable rather than a hole: the maximum is subtracted before `exp` and the
// softmax is invariant to a constant shift, so the missing partial cancels exactly. Asserting it in
// prose would be a claim; running the difference is a measurement.
//
// 一行 query 的 attention：`scores = q K^T`、稳定 softmax、再 `p V`。
//
// 其中的 `max` 节点没有反向（矩阵把它自己的格记为 `no-grad`），而这个用例正是让那件事可以接受、
// 而不是一个窟窿：最大值在 `exp` 之前被减掉，而 softmax 对常数平移不变，所以缺失的那个偏导恰好
// 相消。写在散文里是一个主张；把差分跑出来是一次测量。

enum : uint32_t {
    ATT_Q = 0,
    ATT_K = 1,
    ATT_SCORES = 2,
    ATT_MAX = 3,
    ATT_NEG_MAX = 4,
    ATT_SHIFTED = 5,
    ATT_EXP = 6,
    ATT_Z = 7,
    ATT_RSQRT = 8,
    ATT_INV = 9,
    ATT_P = 10,
    ATT_V = 11,
    ATT_OUT = 12,
    ATT_MINUS_ONE = 13,
    ATT_SLOTS = 14,
};

const infr_graph_slot kAttentionSlots[ATT_SLOTS] = {
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0},  /* 0 q, one row of d_k */
    {.elem_count = 16U, .rows = 4, .cols = kN, .is_parameter = 0}, /* 1 K: four keys of d_k */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},    /* 2 scores */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},    /* 3 max */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},    /* 4 -max */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},    /* 5 scores - max */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},    /* 6 exp */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},    /* 7 sum */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},    /* 8 rsqrt(sum) */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},    /* 9 1/sum */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},    /* 10 p */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},    /* 11 V */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},    /* 12 out */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},    /* 13 -1 */
};

const uint32_t kAttFcIn[2] = {ATT_Q, ATT_K};
const uint32_t kAttFcOut[1] = {ATT_SCORES};
const uint32_t kAttMaxIn[1] = {ATT_SCORES};
const uint32_t kAttMaxOut[1] = {ATT_MAX};
const uint32_t kAttNegIn[2] = {ATT_MAX, ATT_MINUS_ONE};
const uint32_t kAttNegOut[1] = {ATT_NEG_MAX};
const uint32_t kAttShiftIn[2] = {ATT_SCORES, ATT_NEG_MAX};
const uint32_t kAttShiftOut[1] = {ATT_SHIFTED};
const uint32_t kAttExpIn[1] = {ATT_SHIFTED};
const uint32_t kAttExpOut[1] = {ATT_EXP};
const uint32_t kAttSumIn[1] = {ATT_EXP};
const uint32_t kAttSumOut[1] = {ATT_Z};
const uint32_t kAttRsqrtIn[1] = {ATT_Z};
const uint32_t kAttRsqrtOut[1] = {ATT_RSQRT};
const uint32_t kAttSquareIn[2] = {ATT_RSQRT, ATT_RSQRT};
const uint32_t kAttSquareOut[1] = {ATT_INV};
const uint32_t kAttScaleIn[2] = {ATT_EXP, ATT_INV};
const uint32_t kAttScaleOut[1] = {ATT_P};
const uint32_t kAttOutIn[2] = {ATT_P, ATT_V};
const uint32_t kAttOut[1] = {ATT_OUT};

const infr_graph_node kAttentionNodes[10] = {
    {.op = "fc", .inputs = kAttFcIn, .input_count = 2, .outputs = kAttFcOut, .output_count = 1},
    {.op = "max", .inputs = kAttMaxIn, .input_count = 1, .outputs = kAttMaxOut, .output_count = 1},
    {.op = "scale", .inputs = kAttNegIn, .input_count = 2, .outputs = kAttNegOut, .output_count = 1},
    {.op = "shift", .inputs = kAttShiftIn, .input_count = 2, .outputs = kAttShiftOut, .output_count = 1},
    {.op = "exp", .inputs = kAttExpIn, .input_count = 1, .outputs = kAttExpOut, .output_count = 1},
    {.op = "sum", .inputs = kAttSumIn, .input_count = 1, .outputs = kAttSumOut, .output_count = 1},
    {.op = "rsqrt", .inputs = kAttRsqrtIn, .input_count = 1, .outputs = kAttRsqrtOut, .output_count = 1},
    {.op = "mul", .inputs = kAttSquareIn, .input_count = 2, .outputs = kAttSquareOut, .output_count = 1},
    {.op = "scale", .inputs = kAttScaleIn, .input_count = 2, .outputs = kAttScaleOut, .output_count = 1},
    {.op = "fc", .inputs = kAttOutIn, .input_count = 2, .outputs = kAttOut, .output_count = 1},
};

/* Four distinct keys against a query with distinct entries: the scores land far enough apart that
 * the softmax is not uniform, because a uniform softmax has a zero Jacobian and would let a broken
 * reverse pass.
 *
 * 四把互不相同的 key 对一个各分量互不相同的 query：分数彼此拉得开，softmax 因此不均匀——均匀的
 * softmax Jacobian 为零，会让一个坏的反向也过关。 */
const float kAttentionKeyTable[16] = {0.5F,   0.25F, -0.5F,  1.0F,  //
                                      1.0F,   -0.5F, 0.5F,   0.25F, //
                                      -0.25F, 0.75F, 0.5F,   -1.0F, //
                                      0.25F,  0.5F,  -0.75F, 1.25F};
const float kAttentionValueTable[4] = {1.0F, -0.5F, 0.25F, 2.0F};

const Constant kAttentionConstants[1] = {{ATT_MINUS_ONE, -1.0F}};
const Vector kAttentionVectors[2] = {{ATT_K, kAttentionKeyTable, 16U}, {ATT_V, kAttentionValueTable, 4U}};
const Case kAttention = {
    kAttentionSlots,   ATT_SLOTS, kAttentionNodes, 10, kAttentionConstants, 1, ATT_Q, ATT_OUT, 1U, 4096U,
    kAttentionVectors, 2U};

// ---------------------------------------------------------------------------------------------
// attention_cache: the same arithmetic with the **cached keys** as the differentiated input. Once a
// KV cache exists this is the gradient a training loop needs -- the query is fixed by the step, the
// keys are what the loss reaches back into -- so it is a different claim from `attention`'s, not a
// second copy of it. `d_k` is one here so the four keys are four floats: the probe perturbs every
// element of the input slot, and a wider key would leave most of it unmeasured.
//
// attention_cache：同一套算术，但被求导的输入是**缓存里的 key**。有了 KV cache 之后，这才是训练
// 循环要的那个梯度——query 由这一步固定，key 才是损失回溯所及的东西——所以它与 `attention` 是
// 不同的主张，不是它的第二份拷贝。这里 `d_k` 取 1，于是四把 key 就是四个 float：探针会扰动输入槽
// 的每一个元素，更宽的 key 会让大部分元素没被量到。

enum : uint32_t {
    AC_K = 0,
    AC_Q = 1,
    AC_SCORES = 2,
    AC_MAX = 3,
    AC_NEG_MAX = 4,
    AC_SHIFTED = 5,
    AC_EXP = 6,
    AC_Z = 7,
    AC_RSQRT = 8,
    AC_INV = 9,
    AC_P = 10,
    AC_V = 11,
    AC_OUT = 12,
    AC_MINUS_ONE = 13,
    AC_SLOTS = 14,
};

const infr_graph_slot kAttentionCacheSlots[AC_SLOTS] = {
    {.elem_count = kN, .rows = 4, .cols = 1, .is_parameter = 0}, /* 0 K: four cached keys, d_k = 1 */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* 1 q */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},  /* 2 scores */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* 3 max */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* 4 -max */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},  /* 5 scores - max */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},  /* 6 exp */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* 7 sum */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* 8 rsqrt(sum) */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* 9 1/sum */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},  /* 10 p */
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},  /* 11 V */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* 12 out */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* 13 -1 */
};

const uint32_t kAcFcIn[2] = {AC_Q, AC_K};
const uint32_t kAcFcOut[1] = {AC_SCORES};
const uint32_t kAcMaxIn[1] = {AC_SCORES};
const uint32_t kAcMaxOut[1] = {AC_MAX};
const uint32_t kAcNegIn[2] = {AC_MAX, AC_MINUS_ONE};
const uint32_t kAcNegOut[1] = {AC_NEG_MAX};
const uint32_t kAcShiftIn[2] = {AC_SCORES, AC_NEG_MAX};
const uint32_t kAcShiftOut[1] = {AC_SHIFTED};
const uint32_t kAcExpIn[1] = {AC_SHIFTED};
const uint32_t kAcExpOut[1] = {AC_EXP};
const uint32_t kAcSumIn[1] = {AC_EXP};
const uint32_t kAcSumOut[1] = {AC_Z};
const uint32_t kAcRsqrtIn[1] = {AC_Z};
const uint32_t kAcRsqrtOut[1] = {AC_RSQRT};
const uint32_t kAcSquareIn[2] = {AC_RSQRT, AC_RSQRT};
const uint32_t kAcSquareOut[1] = {AC_INV};
const uint32_t kAcScaleIn[2] = {AC_EXP, AC_INV};
const uint32_t kAcScaleOut[1] = {AC_P};
const uint32_t kAcOutIn[2] = {AC_P, AC_V};
const uint32_t kAcOut[1] = {AC_OUT};

const infr_graph_node kAttentionCacheNodes[10] = {
    {.op = "fc", .inputs = kAcFcIn, .input_count = 2, .outputs = kAcFcOut, .output_count = 1},
    {.op = "max", .inputs = kAcMaxIn, .input_count = 1, .outputs = kAcMaxOut, .output_count = 1},
    {.op = "scale", .inputs = kAcNegIn, .input_count = 2, .outputs = kAcNegOut, .output_count = 1},
    {.op = "shift", .inputs = kAcShiftIn, .input_count = 2, .outputs = kAcShiftOut, .output_count = 1},
    {.op = "exp", .inputs = kAcExpIn, .input_count = 1, .outputs = kAcExpOut, .output_count = 1},
    {.op = "sum", .inputs = kAcSumIn, .input_count = 1, .outputs = kAcSumOut, .output_count = 1},
    {.op = "rsqrt", .inputs = kAcRsqrtIn, .input_count = 1, .outputs = kAcRsqrtOut, .output_count = 1},
    {.op = "mul", .inputs = kAcSquareIn, .input_count = 2, .outputs = kAcSquareOut, .output_count = 1},
    {.op = "scale", .inputs = kAcScaleIn, .input_count = 2, .outputs = kAcScaleOut, .output_count = 1},
    {.op = "fc", .inputs = kAcOutIn, .input_count = 2, .outputs = kAcOut, .output_count = 1},
};

const Constant kAttentionCacheConstants[2] = {{AC_Q, 0.75F}, {AC_MINUS_ONE, -1.0F}};
const Vector kAttentionCacheVectors[1] = {{AC_V, kAttentionValueTable, 4U}};
const Case kAttentionCache = {
    kAttentionCacheSlots,   AC_SLOTS, kAttentionCacheNodes, 10, kAttentionCacheConstants, 2, AC_K, AC_OUT, 1U, 4096U,
    kAttentionCacheVectors, 1U};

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
    /* And a **weighted** seed, which is not a repeat of the line above. Layer norm's output sums to
     * zero by construction, so with a ones seed the quantity being differentiated is identically
     * zero and the normaliser's own path drops out of the difference -- measured: a reversed sign in
     * `rsqrt`'s reverse left this test green while `rms_norm`, `softmax` and the two attentions went
     * red. A seed that is not constant makes `sum(seed * out)` depend on `rstd`, so the path this
     * test exists to check is actually in the difference.
     *
     * 再加一次**加权**种子，这不是上一行的重复。层归一化的输出按构造和为零，于是在全 1 种子下被
     * 求导的量恒等于零，归一化自身那条路径从差分里掉了出去——**实测**：把 `rsqrt` 反向的符号取反，
     * 这条测试仍然绿，而 `rms_norm`、`softmax` 与两个注意力全红。一个非常数种子让
     * `sum(seed * out)` 依赖 `rstd`，这条测试存在的意义才真的进了差分。 */
    const std::vector<float> weighted = {1.0F, -2.0F, 0.5F, 3.0F};
    expect_matches_difference(kLayerNorm, input, &weighted);
}

TEST_F(ComposedGrad, RmsNormIsDifferentiableAsItsOwnArithmetic) {
    const std::vector<float> input = {0.5F, -1.0F, 0.25F, 1.5F};
    expect_matches_difference(kRmsNorm, input);
}

TEST_F(ComposedGrad, AttentionIsDifferentiableThroughTheSoftmaxShift) {
    /* The claim this name makes is narrow on purpose: differentiable **through** the shift, i.e.
     * the `max` node's missing partial cancels because the softmax is invariant to it. It is not a
     * claim that a reduce-max can be differentiated.
     *
     * 这个名字主张得很窄，这是故意的：**经由**那个平移量可微，即 `max` 节点缺失的偏导因为 softmax
     * 对它不变而相消。它并不主张归约 max 可以求导。 */
    const std::vector<float> query = {0.5F, -1.0F, 0.25F, 1.5F};
    expect_matches_difference(kAttention, query);
}

TEST_F(ComposedGrad, AttentionCacheBacksGradientIntoTheKeys) {
    const std::vector<float> keys = {0.5F, -1.0F, 0.25F, 1.5F};
    expect_matches_difference(kAttentionCache, keys);
}


// ---------------------------------------------------------------------------------------------
// relu6 and hard_swish: the two activations a MobileNetV3 head passes through, built the way the
// matrix says they are built -- `relu6 = minimum(relu(x), 6)` and `hard_swish =
// x * scale(minimum(relu(shift(x, +3)), 6), 1/6)`. Every part already claims `grad: done`, so what
// these cases buy is the claim on the **composition**: the mask of `relu`, the clamp of `minimum`
// and (for hard_swish) the product rule around them, all at once.
//
// relu6 与 hard_swish：MobileNetV3 的头要经过的两个激活，按矩阵说它们是怎么拼的就怎么拼。每个分项都
// 已经 `grad: done`，所以这两个用例买到的是**组合**上的主张：`relu` 的掩码、`minimum` 的夹紧，以及
// （对 hard_swish）包着它们的那条乘积法则，一起成立。
enum : uint32_t {
    R6_X = 0,
    R6_RELU = 1,
    R6_SIX = 2,
    R6_Y = 3,
    R6_SLOTS = 4,
};

const infr_graph_slot kRelu6Slots[R6_SLOTS] = {
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0},
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0},
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0},
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0},
};
const uint32_t kR6ReluIn[1] = {R6_X};
const uint32_t kR6ReluOut[1] = {R6_RELU};
const uint32_t kR6MinIn[2] = {R6_RELU, R6_SIX};
const uint32_t kR6MinOut[1] = {R6_Y};
const infr_graph_node kRelu6Nodes[2] = {
    {.op = "relu", .inputs = kR6ReluIn, .input_count = 1, .outputs = kR6ReluOut, .output_count = 1},
    {.op = "minimum", .inputs = kR6MinIn, .input_count = 2, .outputs = kR6MinOut, .output_count = 1},
};
const float kR6SixValues[kN] = {6.0F, 6.0F, 6.0F, 6.0F};
const Vector kRelu6Vectors[1] = {{R6_SIX, kR6SixValues, kN}};
const Case kRelu6 = {kRelu6Slots, R6_SLOTS, kRelu6Nodes, 2, nullptr, 0, R6_X, R6_Y, kN, 1024U, kRelu6Vectors, 1};

enum : uint32_t {
    HS_X = 0,
    HS_SHIFTED = 1,
    HS_RELU = 2,
    HS_CLAMPED = 3,
    HS_SCALED = 4,
    HS_THREE = 5,
    HS_SIX = 6,
    HS_SIXTH = 7,
    HS_Y = 8,
    HS_SLOTS = 9,
};

const infr_graph_slot kHardSwishSlots[HS_SLOTS] = {
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* x */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* x + 3 */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* relu */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* clamp */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* / 6 */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* + 3 */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* 6 */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},   /* 1/6 */
    {.elem_count = kN, .rows = 1, .cols = kN, .is_parameter = 0}, /* y */
};
const uint32_t kHsShiftIn[2] = {HS_X, HS_THREE};
const uint32_t kHsShiftOut[1] = {HS_SHIFTED};
const uint32_t kHsReluIn[1] = {HS_SHIFTED};
const uint32_t kHsReluOut[1] = {HS_RELU};
const uint32_t kHsMinIn[2] = {HS_RELU, HS_SIX};
const uint32_t kHsMinOut[1] = {HS_CLAMPED};
const uint32_t kHsScaleIn[2] = {HS_CLAMPED, HS_SIXTH};
const uint32_t kHsScaleOut[1] = {HS_SCALED};
const uint32_t kHsMulIn[2] = {HS_X, HS_SCALED};
const uint32_t kHsMulOut[1] = {HS_Y};
const infr_graph_node kHardSwishNodes[5] = {
    {.op = "shift", .inputs = kHsShiftIn, .input_count = 2, .outputs = kHsShiftOut, .output_count = 1},
    {.op = "relu", .inputs = kHsReluIn, .input_count = 1, .outputs = kHsReluOut, .output_count = 1},
    {.op = "minimum", .inputs = kHsMinIn, .input_count = 2, .outputs = kHsMinOut, .output_count = 1},
    {.op = "scale", .inputs = kHsScaleIn, .input_count = 2, .outputs = kHsScaleOut, .output_count = 1},
    {.op = "mul", .inputs = kHsMulIn, .input_count = 2, .outputs = kHsMulOut, .output_count = 1},
};
const Constant kHardSwishConstants[2] = {{HS_THREE, 3.0F}, {HS_SIXTH, 1.0F / 6.0F}};
const float kHsSixValues[kN] = {6.0F, 6.0F, 6.0F, 6.0F};
const Vector kHardSwishVectors[1] = {{HS_SIX, kHsSixValues, kN}};
const Case kHardSwish = {kHardSwishSlots,   HS_SLOTS, kHardSwishNodes, 5, kHardSwishConstants, 2, HS_X, HS_Y, kN, 2048U,
                         kHardSwishVectors, 1};

TEST_F(ComposedGrad, Relu6IsDifferentiableAsItsMask) {
    /* The probe stays inside `(0, 6)` for the positive entries and below zero for the negative one,
     * so the mask is not straddled by the difference step: a case that sat on a kink would be
     * measuring the step, not the derivative.
     *
     * 探针的正项落在 `(0, 6)` 内、负项在零以下，于是差分步不会跨过掩码边界：坐在折点上的用例量的是
     * 步长，不是导数。 */
    const std::vector<float> input = {0.5F, -1.0F, 0.25F, 1.5F};
    expect_matches_difference(kRelu6, input);
}

TEST_F(ComposedGrad, HardSwishIsDifferentiableAsItsOwnArithmetic) {
    /* `hard_swish`'s derivative is the clamp **plus** the product rule's second term, and the second
     * term is the one a mask-only reverse would drop. The probe includes a positive value inside the
     * clamp, where both terms are live.
     *
     * `hard_swish` 的导数是那条夹紧**加上**乘积法则的第二项，而第二项正是"只写掩码"的反向会漏掉的。
     * 探针含一个落在夹紧区间内的正值，那里两项都活着。 */
    const std::vector<float> input = {0.5F, -1.0F, 0.25F, 1.5F};
    expect_matches_difference(kHardSwish, input);
}

} // namespace
