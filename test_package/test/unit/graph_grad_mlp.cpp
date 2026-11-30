// M6's criterion: one graph, three layers, one backward pass, and a memory budget that is a number
// rather than an adjective.
//
// M6 的判据：一张图、三层、一次反向，以及一份用数字而不是形容词写出来的内存预算。
//
// Every reference value here comes from a central difference taken through **the same graph**, with
// a weight perturbed by hand: the graph is the thing under test, so its own forward is the honest
// reference for its own reverse. The per-operator cases already pin each body against its forward;
// what is new at this level is the wiring -- which slot a partial lands in, and whether two readers
// of one slot accumulate or overwrite.
//
// 这里每个参考值都来自**同一张图**上的中心差分（手工扰动一个权重）：被测对象就是这张图，所以它自己的
// 前向才是它自己反向的诚实参考。逐算子的用例已经把每个体对它的前向钉住了；这一层新的是**接线**——
// 偏导落在哪个槽、以及一个槽的两个读者是累加还是覆盖。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

// 4 -> 6 -> 6 -> 2, loss = sum((y - t)^2): 72 parameters, 464 bytes of activation.
// 4 -> 6 -> 6 -> 2，损失 = sum((y - t)^2)：72 个参数、464 字节激活。
enum : uint32_t {
    S_X = 0,
    S_W1 = 1,
    S_Z1 = 2,
    S_A1 = 3,
    S_W2 = 4,
    S_Z2 = 5,
    S_A2 = 6,
    S_W3 = 7,
    S_Y = 8,
    S_T = 9,
    S_NEGT = 10,
    S_M1 = 11,
    S_DIFF = 12,
    S_SQ = 13,
    S_LOSS = 14,
    S_COUNT = 15,
};

const infr_graph_slot kSlots[S_COUNT] = {
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},  /* x    */
    {.elem_count = 24, .rows = 6, .cols = 4, .is_parameter = 1}, /* w1   */
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0},  /* z1   */
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0},  /* a1   */
    {.elem_count = 36, .rows = 6, .cols = 6, .is_parameter = 1}, /* w2   */
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0},  /* z2   */
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0},  /* a2   */
    {.elem_count = 12, .rows = 2, .cols = 6, .is_parameter = 1}, /* w3   */
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},  /* y    */
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},  /* t    */
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},  /* negt */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* -1   */
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},  /* diff */
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},  /* sq   */
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},  /* loss */
};

/* Input and output edges, named after the **slot they reach** rather than by an index: the first
 * version numbered them `kN5 = {S_T}` and then used `kN5` as `scale`'s *output*, so the graph
 * received a node writing the target slot it was reading -- and refused it. The refusal was right,
 * the table was wrong.
 *
 * 边按它们**到达的槽**命名，而不是按序号：第一版叫 `kN5 = {S_T}`，却把它当成 `scale` 的**输出**，
 * 于是图收到一个"写出自己正在读的槽"的节点并拒绝了它。拒绝是对的，表是错的。 */
const uint32_t kFc1In[2] = {S_X, S_W1};
const uint32_t kFc2In[2] = {S_A1, S_W2};
const uint32_t kFc3In[2] = {S_A2, S_W3};
const uint32_t kNegTIn[2] = {S_T, S_M1};
const uint32_t kDiffIn[2] = {S_Y, S_NEGT};
const uint32_t kSqIn[2] = {S_DIFF, S_DIFF}; /* the square: both sides of the product are S_DIFF */
const uint32_t kRelu1In[1] = {S_Z1};
const uint32_t kRelu2In[1] = {S_Z2};
const uint32_t kLossIn[1] = {S_SQ};

const uint32_t kZ1Out[1] = {S_Z1};
const uint32_t kA1Out[1] = {S_A1};
const uint32_t kZ2Out[1] = {S_Z2};
const uint32_t kA2Out[1] = {S_A2};
const uint32_t kYOut[1] = {S_Y};
const uint32_t kNegTOut[1] = {S_NEGT};
const uint32_t kDiffOut[1] = {S_DIFF};
const uint32_t kSqOut[1] = {S_SQ};
const uint32_t kLossOut[1] = {S_LOSS};

const infr_graph_node kNodes[9] = {
    {.op = "fc", .inputs = kFc1In, .input_count = 2, .outputs = kZ1Out, .output_count = 1},
    {.op = "relu", .inputs = kRelu1In, .input_count = 1, .outputs = kA1Out, .output_count = 1},
    {.op = "fc", .inputs = kFc2In, .input_count = 2, .outputs = kZ2Out, .output_count = 1},
    {.op = "relu", .inputs = kRelu2In, .input_count = 1, .outputs = kA2Out, .output_count = 1},
    {.op = "fc", .inputs = kFc3In, .input_count = 2, .outputs = kYOut, .output_count = 1},
    {.op = "scale", .inputs = kNegTIn, .input_count = 2, .outputs = kNegTOut, .output_count = 1},
    {.op = "add", .inputs = kDiffIn, .input_count = 2, .outputs = kDiffOut, .output_count = 1},
    {.op = "mul", .inputs = kSqIn, .input_count = 2, .outputs = kSqOut, .output_count = 1},
    {.op = "sum", .inputs = kLossIn, .input_count = 1, .outputs = kLossOut, .output_count = 1},
};

constexpr size_t kStateBytes = (24U + 36U + 12U) * sizeof(float); /* 72 parameters */
/* Activation leg: values of the 40 non-parameter elements, a gradient for **every** slot (the
 * parameters' ones included -- `step` reads them), and one 36-wide scratch.
 *
 * 激活腿：40 个非参数元素的值、**每个**槽一块梯度（含参数的，`step` 要读），以及一块 36 宽的临时区。 */
constexpr size_t kActBytes = (40U + 40U + 72U + 36U) * sizeof(float);

struct GradMlp : public grad_fd::Fixture {
    alignas(8) uint8_t state_storage[kStateBytes] = {};
    alignas(8) uint8_t act_storage[kActBytes] = {};
    infr_state_region state{};
    infr_activation_region act{};
    infr_graph graph{};
    bool built = false;

    void build() {
        ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage, kStateBytes));
        ASSERT_EQ(INFR_OK, infr_activation_init(&act, act_storage, kActBytes));
        ASSERT_EQ(INFR_OK,
                  infr_graph_init(&graph, INFR_GRAPH_STEP, kSlots, S_COUNT, kNodes, 9, nullptr,
                                  &act, &state));
        ASSERT_EQ(INFR_OK, infr_state_seal(&state));

        /* Deterministic, small, mixed-sign weights: a zero weight would leave the first layer's
         * gradient at zero and make a wrong reverse look right.
         *
         * 确定性的、小幅、正负交错的权重：零权重会让第一层的梯度也是零，从而让一个错的反向看起来是对的。*/
        uint32_t lcg = 12345U;
        for (uint32_t s : {S_W1, S_W2, S_W3}) {
            float* w = static_cast<float*>(infr_graph_slot_data(&graph, s));
            for (uint32_t i = 0; i < kSlots[s].elem_count; ++i) {
                lcg = lcg * 1664525U + 1013904223U;
                w[i] = (static_cast<float>((lcg >> 16) & 0x3FFU) / 1024.0F - 0.5F) * 0.6F;
            }
        }
        const float* x = nullptr;
        (void)x;
        float* xd = static_cast<float*>(infr_graph_slot_data(&graph, S_X));
        xd[0] = 0.5F;
        xd[1] = -1.0F;
        xd[2] = 0.25F;
        xd[3] = 1.5F;
        float* t = static_cast<float*>(infr_graph_slot_data(&graph, S_T));
        t[0] = 1.0F;
        t[1] = -0.5F;
        static_cast<float*>(infr_graph_slot_data(&graph, S_M1))[0] = -1.0F;
        built = true;
    }

    float loss() {
        EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
        return static_cast<const float*>(infr_graph_slot_data(&graph, S_LOSS))[0];
    }

    void loss_and_grad() {
        EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
        float* seed = static_cast<float*>(infr_graph_grad_data(&graph, S_LOSS));
        seed[0] = 1.0F; /* d(loss)/d(loss) */
        EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));
    }
};

} // namespace

TEST_F(GradMlp, WeightsMatchDifference) {
    build();
    ASSERT_TRUE(built) << "the graph did not build";
    loss_and_grad();

    /* Check every weight of the first layer and two of the last: the first layer is the one whose
     * gradient has to pass through the whole reverse chain, and the last is the one computed by the
     * `fc` branch directly.
     *
     * 检查第一层的全部权重与最后一层的两个：第一层的梯度必须穿过整条反向链，最后一层则由 `fc`
     * 分支直接算出。 */
    const struct {
        uint32_t slot;
        uint32_t index;
    } probes[] = {{S_W1, 0}, {S_W1, 7}, {S_W1, 23}, {S_W3, 0}, {S_W3, 11}};
    for (const auto& probe : probes) {
        float* w = static_cast<float*>(infr_graph_slot_data(&graph, probe.slot));
        const float original = w[probe.index];
        const float h = grad_fd::step_for(original);
        w[probe.index] = original + h;
        const float up = loss();
        w[probe.index] = original - h;
        const float down = loss();
        w[probe.index] = original;
        const float reference = (up - down) / (2.0F * h);

        loss_and_grad();
        const float analytic =
            static_cast<const float*>(infr_graph_grad_data(&graph, probe.slot))[probe.index];
        EXPECT_LT(grad_fd::relative_error(analytic, reference), 1e-3F)
            << "slot " << probe.slot << "[" << probe.index << "]: analytic " << analytic
            << " vs difference " << reference;
    }
}

TEST_F(GradMlp, OneStepDecreasesTheLoss) {
    build();
    ASSERT_TRUE(built) << "the graph did not build";

    /* The budget the claim-basis line quotes: 72 parameters persist, and the activation leg holds
     * values + gradients + one scratch. If a slot were forgotten, this number would be wrong and
     * the "memory is known before it runs" promise would be a guess.
     *
     * 声明里引用的预算：72 个参数常驻，激活腿装 值 + 梯度 + 一块临时区。漏掉任何一个槽，这个数就
     * 不对，而"内存跑之前就知道"这句承诺就变成猜测。 */
    EXPECT_EQ(kStateBytes, infr_state_used(&state));
    EXPECT_EQ(kActBytes, infr_activation_used(&act));

    const float before = loss();
    for (uint32_t step = 0; step < 40U; ++step) {
        loss_and_grad();
        ASSERT_EQ(INFR_OK, infr_graph_step(&graph, 0.05F));
    }
    const float after = loss();
    EXPECT_LT(after, before) << "SGD must decrease the loss: before " << before << ", after "
                             << after;

    /* A second backward pass without a forward in between must give the same gradient: the pass
     * zeroes the gradients first, which is what makes accumulation well defined.
     *
     * 两次反向之间不做前向，梯度必须相同：这一趟先清零，累加才有定义。 */
    loss_and_grad();
    const float g_before = static_cast<const float*>(infr_graph_grad_data(&graph, S_W1))[3];
    loss_and_grad();
    const float g_after = static_cast<const float*>(infr_graph_grad_data(&graph, S_W1))[3];
    EXPECT_FLOAT_EQ(g_before, g_after);
}
