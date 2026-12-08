// `svdf` as a graph node -- the only row with **two** output slots, and the only one whose second
// output is also an input.
//
// `svdf` 作为图节点——唯一有两个输出槽的行，也是唯一"第二个输出同时是输入"的行。
//
// Why two slots and not one alias: the routine writes the activations into `output` and **then**
// shifts the delay line in `state`, so making them the same buffer would have the shift destroy the
// output. The node names `{output, state}` and the state is also `inputs[3]`; the graph checks that
// identity instead of trusting the caller to have meant it.
//
// 为什么是两个槽而不是一个别名：例程把激活写进 `output`、**然后**才在 `state` 里移位延迟线，所以让两者
// 共用一块缓冲会让那次移位毁掉输出。节点记 `{output, state}`，而 state 同时是 `inputs[3]`；图层**查**
// 这个同一性，而不是相信调用方本意如此。
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kFilters = 2U;
constexpr uint32_t kInput = 2U;
constexpr uint32_t kUnits = 2U;
constexpr uint32_t kMemory = 3U;

/* A delay line that is **not** zero: with an all-zero state the update would be invisible, and the
 * whole point of the second output is that the caller can see it advance.
 *
 * 一条**非零**的延迟线：全零状态下那次更新看不见，而第二个输出的全部意义就是让调用方看见它推进。
 */
const std::vector<float> kState = {0.1F, -0.2F, 0.3F, 0.4F, -0.5F, 0.6F};
const std::vector<float> kActivations = {0.5F, -1.0F};
const std::vector<float> kFeatures = {0.25F, -0.5F, 0.75F, 0.5F}; /* [filters, input] */
const std::vector<float> kTimes = {0.5F, -0.25F, -0.75F, 0.5F};   /* [filters, units] */
const std::vector<float> kBias = {0.1F, -0.1F};
constexpr uint32_t kOperands = 5U;

struct Fixture {
    infr_graph_slot slots[7] = {};
    infr_graph_node node{};
    infr_svdf_params params{};
    uint32_t inputs[kOperands] = {0U, 1U, 2U, 3U, 4U};
    uint32_t outputs[2] = {5U, 3U}; /* the output, and the **same slot** as `inputs[3]` */

    Fixture() {
        const uint32_t input_dims[2] = {1U, kInput};
        const uint32_t feature_dims[2] = {kFilters, kInput};
        const uint32_t time_dims[2] = {kFilters, kUnits};
        const uint32_t state_dims[3] = {1U, kMemory, kFilters};
        const uint32_t bias_dims[1] = {kUnits};
        const uint32_t out_dims[2] = {1U, kUnits};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 2U, input_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 2U, feature_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 2U, time_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[3].shape, 3U, state_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[4].shape, 1U, bias_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[5].shape, 2U, out_dims));
        slots[0].elem_count = kInput;
        slots[1].elem_count = kFilters * kInput;
        slots[2].elem_count = kFilters * kUnits;
        slots[3].elem_count = kMemory * kFilters;
        slots[4].elem_count = kUnits;
        slots[5].elem_count = kUnits;
        for (uint32_t s = 0U; s < 6U; ++s) {
            slots[s].dtype = INFR_DTYPE_F32;
        }
        (void)slots[6];

        params.num_filters = kFilters;
        params.num_units = kUnits;
        params.memory_size = kMemory;

        node.op = "svdf";
        node.inputs = inputs;
        node.input_count = kOperands;
        node.outputs = outputs;
        node.output_count = 2U;
        node.params = &params;
    }
};

struct Regions {
    std::vector<uint8_t> workspace_storage = std::vector<uint8_t>(2048U, 0U);
    std::vector<uint8_t> state_storage = std::vector<uint8_t>(512U, 0U);
    std::vector<uint8_t> activation_storage = std::vector<uint8_t>(8192U, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    infr_activation_region activation{};

    Regions() {
        EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
        EXPECT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
        EXPECT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
    }
};

void fill(const Fixture& probe, const infr_graph& graph) {
    std::memcpy(infr_graph_slot_data(&graph, 0U), kActivations.data(), kActivations.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), kFeatures.data(), kFeatures.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), kTimes.data(), kTimes.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 3U), kState.data(), kState.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 4U), kBias.data(), kBias.size() * sizeof(float));
    (void)probe;
}

} // namespace

TEST(GraphSvdfNode, TheOutputAndTheAdvancedStateBothComeOut) {
    Fixture probe;
    Regions regions;
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 6U, &probe.node, 1U, &regions.workspace,
                                       nullptr, nullptr));
    fill(probe, graph);
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    /* The comparison is against the **routine**, called directly with the same buffers. That is the
     * wiring claim and nothing more: both paths run the same body, so what this pins is that the
     * graph passed the right operands -- including the one that is both an output and an input.
     *
     * 对照的是**例程**本身：用同样的缓冲直接调一次。这是接线主张、仅此而已：两条路跑同一个体，所以这里
     * 钉住的是图传对了操作数——包括那个"既是输出又是输入"的槽。 */
    std::vector<float> expected_output(kUnits, 0.0F);
    std::vector<float> expected_state = kState;
    const uint32_t input_dims[2] = {1U, kInput};
    const uint32_t feature_dims[2] = {kFilters, kInput};
    const uint32_t time_dims[2] = {kFilters, kUnits};
    const uint32_t state_dims[3] = {1U, kMemory, kFilters};
    const uint32_t bias_dims[1] = {kUnits};
    const uint32_t out_dims[2] = {1U, kUnits};
    infr_shape shapes[5] = {};
    ASSERT_EQ(INFR_OK, infr_shape_init(&shapes[0], 2U, input_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&shapes[1], 2U, feature_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&shapes[2], 2U, time_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&shapes[3], 3U, state_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&shapes[4], 2U, out_dims));
    infr_tensor x{};
    infr_tensor wf{};
    infr_tensor wt{};
    infr_tensor st{};
    infr_tensor out{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&x, const_cast<float*>(kActivations.data()), INFR_DTYPE_F32, &shapes[0]));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&wf, const_cast<float*>(kFeatures.data()), INFR_DTYPE_F32, &shapes[1]));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&wt, const_cast<float*>(kTimes.data()), INFR_DTYPE_F32, &shapes[2]));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&st, expected_state.data(), INFR_DTYPE_F32, &shapes[3]));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out, expected_output.data(), INFR_DTYPE_F32, &shapes[4]));
    std::vector<uint8_t> direct_storage(2048U, 0U);
    infr_workspace direct_workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&direct_workspace, direct_storage.data(), direct_storage.size()));
    ASSERT_EQ(INFR_OK, infr_svdf_f32(&x, &wf, &wt, kBias.data(), &st, &probe.params, &out, &direct_workspace));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 5U));
    for (uint32_t u = 0U; u < kUnits; ++u) {
        EXPECT_EQ(expected_output[u], y[u]) << "output element " << u;
    }
    const auto* advanced = static_cast<const float*>(infr_graph_slot_data(&graph, 3U));
    uint32_t moved = 0U;
    for (uint32_t i = 0U; i < kMemory * kFilters; ++i) {
        EXPECT_EQ(expected_state[i], advanced[i]) << "state element " << i;
        if (advanced[i] != kState[i]) {
            ++moved;
        }
    }
    /* And the state actually moved: a graph that wired the second output to a fresh slot, or that
     * dropped it, would compare equal above only if the state never advanced at all.
     *
     * 而且状态确实推进了：把第二个输出接到一个新槽、或干脆丢掉它的图，只有在状态根本不动时才会在上面
     * 比较相等。 */
    EXPECT_GT(moved, 0U) << "the delay line must have advanced";
}

TEST(GraphSvdfNode, ATrainingGraphRefusesTheInPlaceSlot) {
    /* The forward overwrites the state a reverse would have to read, and `svdf` has no reverse
     * either way -- so the combination is refused at init instead of failing later with a status
     * that would blame the wrong thing.
     *
     * 前向会覆盖反向必须读的那个状态，而 `svdf` 本来也没有反向——所以这个组合在初始化时就被拒，而不是
     * 稍后以一个怪错对象的状码失败。 */
    Fixture probe;
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_init(&graph, INFR_GRAPH_GRAD, probe.slots, 6U, &probe.node, 1U,
                                                    &regions.workspace, &regions.activation, &regions.state));
}

TEST(GraphSvdfNode, ASecondOutputThatIsNotTheStateSlotIsRefused) {
    Fixture probe;
    probe.outputs[1] = 4U; /* the bias slot: a different slot, so the state would never advance */
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_init(&graph, INFR_GRAPH_EVAL, probe.slots, 6U, &probe.node, 1U,
                                                         &regions.workspace, nullptr, nullptr));
}
