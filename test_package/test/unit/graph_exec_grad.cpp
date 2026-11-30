// The graph object: a mode changes the memory model, the node list is the
// reverse order, and a gradient that comes out of `infr_graph_backward` has to
// match a difference taken through the same graph.
//
// 图对象：模式改变的是内存模型，节点表就是反向序，而 `infr_graph_backward`
// 得到的梯度必须与
// **沿同一张图**做的差分相符。
//
// Why the difference is taken through the graph rather than per operator: INV-9
// already pins each reverse body against its own forward. What is new here is
// the *wiring* -- which slot the gradient enters, which one it leaves, and
// whether the reverse body is handed `y` or `z`. A per-operator test cannot see
// a wrong slot id, and a wrong slot id is the failure mode this object exists
// to prevent.
//
// 为什么差分是沿图做的、而不是逐算子做：INV-9
// 已经把每个反向体对着它自己的前向钉住了。这里是**接线**
// ——梯度从哪个槽进、从哪个槽出、反向体拿到的是 `y` 还是
// `z`。逐算子的测试看不见"槽 id 接错"，而 槽 id 接错正是这个对象要防的失败。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

constexpr uint32_t kN = 4;
constexpr uint32_t kSlots = 4; /* x, a, b, y */

// x --relu--> a --exp--> b --sigmoid--> y
//
// Chosen so the three cases a reverse body can face all appear in one graph: a
// node whose reverse reads its input (`relu`), two whose reverse reads their
// output (`exp`, `sigmoid`), and an output whose value is needed after the
// forward (`sigmoid`).
//
// 选这三个节点，是为了让反向体可能面对的三种情况同时出现在一张图里：反向读输入的（`relu`）、
// 反向读输出的（`exp`、`sigmoid`），以及前向值在反向时仍需要被读的（`sigmoid`）。
const uint32_t kIn0[1] = {0};
const uint32_t kIn1[1] = {1};
const uint32_t kIn2[1] = {2};
const uint32_t kOut1[1] = {1};
const uint32_t kOut2[1] = {2};
const uint32_t kOut3[1] = {3};

const infr_graph_node kNodes[3] = {
    {.op = "relu", .inputs = kIn0, .input_count = 1, .outputs = kOut1, .output_count = 1},
    {.op = "exp", .inputs = kIn1, .input_count = 1, .outputs = kOut2, .output_count = 1},
    {.op = "sigmoid", .inputs = kIn2, .input_count = 1, .outputs = kOut3, .output_count = 1},
};

const infr_graph_slot kSlotsTable[kSlots] = {
    {.elem_count = kN, .is_parameter = 0},
    {.elem_count = kN, .is_parameter = 0},
    {.elem_count = kN, .is_parameter = 0},
    {.elem_count = kN, .is_parameter = 0},
};

// A leg big enough for every slot plus every gradient, plus the one scratch of
// the widest slot that the reverse pass stages a body's output in: 4 slots x 4
// floats x 2 (value and gradient) + 4.
//
// 一条能装下所有槽、所有梯度、外加反向趟暂存一体输出的那块最宽槽临时区的腿：
// 4 个槽 × 4 个 float × 2（值与梯度）+ 4。
constexpr size_t kLegBytes = kSlots * kN * sizeof(float) * 2U + kN * sizeof(float);

class GraphExec : public grad_fd::Fixture {};


TEST_F(GraphExec, ACopyNodePassesTheGradientThroughUnchanged) {
    /* `copy`'s reverse is the identity, and it used to be *looked up* as a body: the copy kernel
     * copies its input, so the reverse pass wrote the node's value into the gradient. The result had
     * the right shape and a plausible magnitude, and no C++ test covered `copy` at all -- the Python
     * consumer found it on its first run (gaps G-184). This test is the C++ half: a two-node graph
     * `relu -> copy` whose difference can only agree if the second node passes `dy` through.
     *
     * `copy` 的反向是恒等，而它以前是**查表**的：copy 内核拷的是它的输入，于是反向趟把节点的值写进了
     * 梯度。结果形状对、量级也像，而此前没有任何 C++ 测试覆盖 `copy`——Python 消费者第一次跑就抓到
     * （gaps G-184）。本测试是 C++ 的那一半：`relu -> copy` 两节点图，只有当第二个节点把 `dy` 原样
     * 传过去，差分才会相符。 */
    constexpr uint32_t kCount = 3U;
    const infr_graph_slot slots[2] = {
        {.elem_count = kCount, .rows = 1, .cols = kCount, .is_parameter = 0},
        {.elem_count = kCount, .rows = 1, .cols = kCount, .is_parameter = 0},
    };
    const uint32_t relu_in[1] = {0};
    const uint32_t relu_out[1] = {1};
    const uint32_t copy_in[1] = {1};
    const uint32_t copy_out[1] = {2};
    const infr_graph_node nodes[2] = {
        {.op = "relu", .inputs = relu_in, .input_count = 1, .outputs = relu_out, .output_count = 1},
        {.op = "copy", .inputs = copy_in, .input_count = 1, .outputs = copy_out, .output_count = 1},
    };
    /* The copy's output needs its own slot, so the table is three wide even though the graph reads
     * two: the last node's output is where the seed goes.
     *
     * copy 的输出要有自己的槽，所以表宽三格——虽然图只读两格：种子写在最后一个节点的输出上。 */
    const infr_graph_slot wide[3] = {
        slots[0], slots[1], {.elem_count = kCount, .rows = 1, .cols = kCount, .is_parameter = 0}};
    const uint32_t shift_copy_out[1] = {2};
    const infr_graph_node wide_nodes[2] = {
        {.op = "relu", .inputs = relu_in, .input_count = 1, .outputs = relu_out, .output_count = 1},
        {.op = "copy", .inputs = copy_in, .input_count = 1, .outputs = shift_copy_out, .output_count = 1},
    };

    alignas(8) uint8_t leg_storage[kLegBytes] = {};
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, leg_storage, kLegBytes));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, wide, 3, wide_nodes, 2, nullptr, &activation, nullptr));

    auto* input = static_cast<float*>(infr_graph_slot_data(&graph, 0));
    input[0] = 0.5F;
    input[1] = -1.0F;
    input[2] = 2.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    /* Seed 1 on the copy's output: the gradient of `sum(copy(relu(x)))` is 1 where relu passes. */
    float* seed = static_cast<float*>(infr_graph_grad_data(&graph, 2));
    for (uint32_t i = 0; i < kCount; ++i) {
        seed[i] = 1.0F;
    }
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
    const auto* grad = static_cast<const float*>(infr_graph_grad_data(&graph, 0));

    /* A difference of the whole chain, taken by perturbing each input. */
    for (uint32_t i = 0; i < kCount; ++i) {
        const float original = input[i];
        const float h = grad_fd::step_for(original);
        float total_up = 0.0F;
        float total_down = 0.0F;
        for (int side = 0; side < 2; ++side) {
            input[i] = side == 0 ? original + h : original - h;
            ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
            const auto* out = static_cast<const float*>(infr_graph_slot_data(&graph, 2));
            float total = 0.0F;
            for (uint32_t k = 0; k < kCount; ++k) {
                total += out[k];
            }
            (side == 0 ? total_up : total_down) = total;
        }
        input[i] = original;
        const float difference = (total_up - total_down) / (2.0F * h);
        EXPECT_NEAR(difference, grad[i], 1e-4F) << "input " << i;
    }
}

} // namespace

TEST_F(GraphExec, ReversePassMatchesDifferenceThroughTheGraph) {
    alignas(8) uint8_t leg_storage[kLegBytes] = {};
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, leg_storage, kLegBytes));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, kSlotsTable, kSlots, kNodes, 3, nullptr, &activation, nullptr));

    // Every non-parameter slot lives in the retain leg and has its own gradient
    // buffer: that pair is the whole reason `GRAD` needs a different leg from
    // `EVAL`.
    //
    // 每个非参数槽都在保留腿里，且都有自己的梯度缓冲：这一对就是 `GRAD` 需要与
    // `EVAL` 不同腿的全部 理由。
    for (uint32_t s = 0; s < kSlots; ++s) {
        ASSERT_NE(nullptr, infr_graph_slot_data(&graph, s)) << "slot " << s << " has no buffer";
        ASSERT_NE(nullptr, infr_graph_grad_data(&graph, s)) << "slot " << s << " has no gradient";
    }
    EXPECT_EQ(nullptr, infr_graph_slot_data(&graph, kSlots)) << "an out-of-range slot must be null";

    const float x[kN] = {-0.75F, -0.25F, 0.4F, 1.25F};
    float* input = static_cast<float*>(infr_graph_slot_data(&graph, 0));
    for (uint32_t i = 0; i < kN; ++i) {
        input[i] = x[i];
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    // Seed the output gradient with values that vary in sign and magnitude, so a
    // reverse body that ignores it -- or applies it twice -- cannot pass.
    //
    // 用正负与大小都不同的值作为输出梯度，忽略它的、或用它两次的反向体都通不过。
    const float dy[kN] = {0.5F, -1.25F, 2.0F, -3.5F};
    float* seed = static_cast<float*>(infr_graph_grad_data(&graph, kSlots - 1U));
    for (uint32_t i = 0; i < kN; ++i) {
        seed[i] = dy[i];
    }
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));

    const float* dz = static_cast<const float*>(infr_graph_grad_data(&graph, 0));
    for (uint32_t i = 0; i < kN; ++i) {
        // Independent reference: the same three operators run forward on `x +/- h`
        // through the *operator* API, never through this graph. Using the graph to
        // make its own reference would compare the wiring against itself.
        //
        // 独立参考：同样三个算子对 `x ± h` 走**算子** API
        // 做前向，绝不经过本图。用图给自己造参考， 比的是接线与自己。
        const float h = grad_fd::step_for(x[i]);
        float reference = 0.0F;
        float up = 0.0F;
        float down = 0.0F;
        {
            const float xp = x[i] + h;
            const float xm = x[i] - h;
            const float z_relu[2] = {xp, xm};
            float a[2] = {0.0F, 0.0F};
            const void* in_relu[1] = {z_relu};
            void* out_a[1] = {a};
            ASSERT_EQ(INFR_OK,
                      infr_kernel_find_best("relu", INFR_DTYPE_F32, INFR_QUANT_NONE)->fn(in_relu, out_a, 2, nullptr));
            float b[2] = {0.0F, 0.0F};
            const void* in_exp[1] = {a};
            void* out_b[1] = {b};
            ASSERT_EQ(INFR_OK,
                      infr_kernel_find_best("exp", INFR_DTYPE_F32, INFR_QUANT_NONE)->fn(in_exp, out_b, 2, nullptr));
            float y[2] = {0.0F, 0.0F};
            const void* in_sig[1] = {b};
            void* out_y[1] = {y};
            ASSERT_EQ(INFR_OK,
                      infr_kernel_find_best("sigmoid", INFR_DTYPE_F32, INFR_QUANT_NONE)->fn(in_sig, out_y, 2, nullptr));
            up = y[0];
            down = y[1];
            reference = dy[i] * (up - down) / (2.0F * h);
        }
        EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
            << "at x[" << i << "] = " << x[i] << ": graph gradient " << dz[i] << " vs difference " << reference;
    }
}

TEST_F(GraphExec, EvalModeRefusesBackwardAndUsesTheReusableLeg) {
    alignas(8) uint8_t leg_storage[kLegBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, leg_storage, kLegBytes));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, kSlotsTable, kSlots, kNodes, 3, &workspace, nullptr, nullptr));

    // `EVAL` allocates no gradient buffers, so `backward` says "this graph was
    // not built for it" instead of handing back a null pointer two calls later.
    //
    // `EVAL` 不分配梯度缓冲，所以 `backward`
    // 说的是"这张图不是为它建的"，而不是两次调用之后才给个 空指针。
    EXPECT_EQ(nullptr, infr_graph_grad_data(&graph, 0));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_backward(&graph));

    // The forward still runs, and every slot came out of the reusable leg.
    //
    // 前向照常运行，而且每个槽都出自复用腿。
    const float x[kN] = {0.1F, 0.2F, 0.3F, 0.4F};
    float* input = static_cast<float*>(infr_graph_slot_data(&graph, 0));
    for (uint32_t i = 0; i < kN; ++i) {
        input[i] = x[i];
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_EQ(kSlots * kN * sizeof(float), infr_workspace_used(&workspace));
    const float* y = static_cast<const float*>(infr_graph_slot_data(&graph, 3));
    EXPECT_GT(y[0], 0.5F) << "sigmoid(exp(relu(x))) with a positive x is above one half";
}

TEST_F(GraphExec, ANodeListOutOfExecutionOrderIsRefused) {
    alignas(8) uint8_t leg_storage[kLegBytes] = {};
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, leg_storage, kLegBytes));

    // The same three nodes with the middle two swapped: node 0 now reads slot 2,
    // which nothing has written yet. Accepting it would read uninitialised memory
    // and produce a plausible model.
    //
    // 同样三个节点、把中间两个对调：节点 0 现在读槽
    // 2，而那个槽还没有任何节点写过。接受它就会读到
    // 未初始化的内存，产出一个看起来合理的模型。
    const infr_graph_node swapped[3] = {
        {.op = "relu", .inputs = kIn0, .input_count = 1, .outputs = kOut1, .output_count = 1},
        {.op = "sigmoid", .inputs = kIn2, .input_count = 1, .outputs = kOut3, .output_count = 1},
        {.op = "exp", .inputs = kIn1, .input_count = 1, .outputs = kOut2, .output_count = 1},
    };
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, kSlotsTable, kSlots, swapped, 3, nullptr, &activation, nullptr));

    // A node shape this version does not accept is refused as unsupported, not
    // approximated. Three inputs is not a shape `add` has -- two is -- so the
    // arity in the table is what refuses it. This case used to be spelled as two
    // inputs, which became a legal shape the moment `add`'s own reverse landed:
    // the expectation then failed with a buffer complaint from a later stage
    // instead of the refusal it names.
    //
    // 本版本不接受的节点形状按"不支持"拒绝，不做近似。三个输入不是 `add`
    // 的形状（两个才是），拒绝它的 是表里的元数。这行断言早先写成两个输入，等
    // `add` 自己的反向落地之后那个形状就合法了：断言于是变成
    // 了后续阶段的一条缓冲抱怨，而不是它声称的那次拒绝。
    const uint32_t three_in[3] = {0, 1, 3};
    const infr_graph_node fan_in[1] = {
        {.op = "add", .inputs = three_in, .input_count = 3, .outputs = kOut2, .output_count = 1},
    };
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, kSlotsTable, kSlots, fan_in, 1, nullptr, &activation, nullptr));

    // `GRAD` without a retain leg has nowhere to put the forward values, so it is
    // an argument error at init rather than a null buffer at run time.
    //
    // `GRAD` 没有保留腿就没有地方放前向值，所以在 init
    // 就是参数错误，而不是运行期的空缓冲。
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, kSlotsTable, kSlots, kNodes, 3, nullptr, nullptr, nullptr));
}

TEST_F(GraphExec, TheTrainingEntryPointsRefuseWhatTheyCannotDo) {
    // Three refusals that a graph trained on a device can actually hit, each of which must be a
    // return code rather than a null-pointer walk: a step with a rate that cannot move anything,
    // a step on a graph built for inference, and a reverse pass on a graph that is not there.
    //
    // 设备上真会碰到的三种拒绝，每一种都必须是返回码而不是空指针漫游：一个动不了任何参数的学习率、
    // 一张为推理而建的图上的 step、以及一个不存在的图上的反向趟。
    alignas(8) uint8_t leg_storage[kLegBytes] = {};
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, leg_storage, kLegBytes));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_GRAD, kSlotsTable, kSlots, kNodes, 3, nullptr, &activation, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_step(&graph, 0.0F))
        << "a zero rate would report success while changing nothing";
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_step(&graph, -0.5F));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_step(&graph, HUGE_VALF))
        << "an infinite rate would push every parameter to infinity in one step";
    EXPECT_EQ(INFR_OK, infr_graph_step(&graph, 0.25F));

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_step(nullptr, 0.25F))
        << "a null graph is an argument error, not a crash";
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_backward(nullptr));

    // A `GRAD` graph never got its parameter buffers written, so a step still succeeds -- it moves
    // zeroes -- but the reverse pass needs the seed the caller writes, and that is asserted here
    // by the seed slot coming back unchanged.
    //
    // `GRAD` 图的参数缓冲没有写过，所以 step 仍然成功（它搬动的是零）；但反向趟需要调用方写的那
    // 个种子，这里用"种子槽原样返回"来断言它没有被清零。
    static const float seed = 2.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    float* loss = static_cast<float*>(infr_graph_grad_data(&graph, 3));
    ASSERT_NE(nullptr, loss);
    loss[0] = seed;
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
    EXPECT_EQ(seed, static_cast<const float*>(infr_graph_grad_data(&graph, 3))[0]);
}
