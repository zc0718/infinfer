// `lstm_fused` as a graph node: fifteen operands, one output, nothing aliased.
//
// `lstm_fused` 作为图节点：十五个操作数、一个输出、没有别名。
//
// The row said for a while that this could not be a node "because the graph has no way to hold the
// state tuple". It was the fourth version of the same wrong diagnosis -- the routine is a **whole
// unrolled sequence with no state kept between calls**, so `h_0` and `c_0` are ordinary inputs and
// the only output is every step's hidden state. What kept it out was `arity`: twelve weights are
// separate tensors, and fifteen is a number.
//
// 那一行曾长期写着它"不能成为节点，因为图没有办法装下状态元组"。那是同一个错误诊断的第四版——该例程是
// **整条展开的序列、调用之间不留状态**，所以 `h_0` 与 `c_0` 就是普通输入，唯一输出是每一步的隐藏状态。
// 真正挡住它的是 `arity`：十二份权重是彼此独立的张量，而十五是个数字。
//
// The numbers are the **same** ones `graph_lstm_fused.cpp` pins against a float64 Python reference:
// the point of this file is that the graph path produces them too, so the two paths are compared
// through one set of published values rather than through each other.
//
// 数值用的是 `graph_lstm_fused.cpp` 与 float64 Python 参考对过的那**同一组**：本文件的要点是图那条路也
// 产出它们，于是两条路是通过一组公开的数字相互对照，而不是彼此对照。
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kHidden = 2U;
constexpr uint32_t kInput = 2U;
constexpr uint32_t kSteps = 3U;
constexpr uint32_t kOperands = 15U;

/* Row-major `[hidden][input]` and `[hidden][hidden]`, in the operator's gate order `i, f, c, o`.
 *
 * 行主序的 `[hidden][input]` 与 `[hidden][hidden]`，按算子的门序 `i, f, c, o`。 */
const std::vector<float> kInputToInput = {0.10F, -0.20F, 0.30F, 0.40F};
const std::vector<float> kInputToForget = {-0.10F, 0.05F, 0.20F, -0.30F};
const std::vector<float> kInputToCell = {0.25F, 0.15F, -0.35F, 0.45F};
const std::vector<float> kInputToOutput = {0.05F, -0.25F, 0.15F, 0.35F};
const std::vector<float> kRecurrentToInput = {0.11F, 0.22F, -0.33F, 0.44F};
const std::vector<float> kRecurrentToForget = {-0.11F, 0.22F, 0.33F, -0.44F};
const std::vector<float> kRecurrentToCell = {0.55F, -0.66F, 0.77F, 0.88F};
const std::vector<float> kRecurrentToOutput = {-0.55F, -0.66F, 0.77F, -0.88F};
const std::vector<float> kInputBias = {0.01F, -0.02F};
const std::vector<float> kForgetBias = {0.03F, -0.04F};
const std::vector<float> kCellBias = {0.05F, 0.06F};
const std::vector<float> kOutputBias = {-0.07F, 0.08F};
const std::vector<float> kActivations = {0.5F, -1.0F, 1.5F, 0.25F, -0.75F, 2.0F};
const std::vector<float> kZeroState = {0.0F, 0.0F};

/* Python, `double`, same rule as the direct-call test:
 *   step0 h = [0.007776734451761789, -0.09838609638221307]
 *   step1 h = [0.12771849304837998, -0.22226776497835085]
 *   step2 h = [0.09981687703906073, 0.24882661226409064]
 *
 * Python、`double`，与直接调用那条测试同一个规矩。 */
const std::vector<float> kExpected = {0.007776734F,  -0.098386096F, 0.127718493F,
                                      -0.222267765F, 0.099816877F,  0.248826612F};

struct Fixture {
    infr_graph_slot slots[16] = {};
    infr_graph_node node{};
    infr_lstm_fused_params params{};
    uint32_t inputs[kOperands] = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U, 14U};
    uint32_t outputs[1] = {15U};

    Fixture() {
        const uint32_t input_dims[3] = {1U, kSteps, kInput};
        const uint32_t out_dims[3] = {1U, kSteps, kHidden};
        const uint32_t state_dims[2] = {1U, kHidden};
        const uint32_t matrix_input_dims[2] = {kHidden, kInput};
        const uint32_t matrix_hidden_dims[2] = {kHidden, kHidden};
        const uint32_t bias_dims[1] = {kHidden};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 3U, input_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 2U, state_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 2U, state_dims));
        for (uint32_t w = 0U; w < 4U; ++w) {
            EXPECT_EQ(INFR_OK, infr_shape_init(&slots[3U + w].shape, 2U, matrix_input_dims));
            EXPECT_EQ(INFR_OK, infr_shape_init(&slots[7U + w].shape, 2U, matrix_hidden_dims));
            EXPECT_EQ(INFR_OK, infr_shape_init(&slots[11U + w].shape, 1U, bias_dims));
        }
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[15].shape, 3U, out_dims));
        slots[0].elem_count = kSteps * kInput;
        slots[1].elem_count = kHidden;
        slots[2].elem_count = kHidden;
        for (uint32_t w = 0U; w < 4U; ++w) {
            slots[3U + w].elem_count = kHidden * kInput;
            slots[3U + w].is_parameter = 1U;
            slots[7U + w].elem_count = kHidden * kHidden;
            slots[7U + w].is_parameter = 1U;
            slots[11U + w].elem_count = kHidden;
            slots[11U + w].is_parameter = 1U;
        }
        slots[15].elem_count = kSteps * kHidden;
        for (uint32_t s = 0U; s < 16U; ++s) {
            slots[s].dtype = INFR_DTYPE_F32;
        }

        params.timesteps = kSteps;
        params.input_size = kInput;
        params.hidden_size = kHidden;

        node.op = "lstm_fused";
        node.inputs = inputs;
        node.input_count = kOperands;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
    }
};

/* The twelve weights in the order the node's operand list names them.
 *
 * 十二份权重，按节点操作数列表点名它们的顺序。 */
void write_weights(const infr_graph& graph) {
    const std::vector<float>* bundle[12] = {
        &kInputToInput,    &kInputToForget,     &kInputToCell, &kInputToOutput, &kRecurrentToInput, &kRecurrentToForget,
        &kRecurrentToCell, &kRecurrentToOutput, &kInputBias,   &kForgetBias,    &kCellBias,         &kOutputBias};
    for (uint32_t w = 0U; w < 12U; ++w) {
        auto* destination = static_cast<float*>(infr_graph_slot_data(&graph, 3U + w));
        std::memcpy(destination, bundle[w]->data(), bundle[w]->size() * sizeof(float));
    }
}

} // namespace

TEST(GraphLstmFusedNode, TheWholeSequenceMatchesThePublishedReference) {
    Fixture probe;
    /* The twelve weights live on the state leg, so this graph needs a state region as well as a
     * workspace -- the same split an `EVAL` graph makes for any node with parameters.
     *
     * 十二份权重在状态腿上，所以这张图除了工作区还需要一块状态区域——`EVAL` 图对有参数的节点都是这样分的。 */
    std::vector<uint8_t> state_storage(1024U, 0U);
    std::vector<uint8_t> workspace_storage(4096U, 0U);
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 16U, &probe.node, 1U, &workspace, nullptr, &state));
    std::memcpy(infr_graph_slot_data(&graph, 0U), kActivations.data(), kActivations.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kZeroState.data(), kZeroState.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), kZeroState.data(), kZeroState.size() * sizeof(float));
    write_weights(graph);
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 15U));
    for (uint32_t i = 0U; i < kSteps * kHidden; ++i) {
        EXPECT_NEAR(kExpected[i], y[i], 1e-6F) << "output element " << i;
    }
}

TEST(GraphLstmFusedNode, AnOutputThatDisagreesWithTheParametersIsRefusedAtInit) {
    Fixture probe;
    probe.params.hidden_size = kHidden + 1U;
    std::vector<uint8_t> state_storage(1024U, 0U);
    std::vector<uint8_t> workspace_storage(4096U, 0U);
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 16U, &probe.node, 1U, &workspace, nullptr, &state));
}
