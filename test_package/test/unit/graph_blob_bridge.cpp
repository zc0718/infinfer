// The public bridge from a decoded `.infr` image to a runnable graph: `plan`, `build`,
// `infr_graph_init`, `constants`, run -- with no Python and no test-side translator.
//
// 从解出的 `.infr` 映像到可运行图的公开桥：`plan`、`build`、`infr_graph_init`、`constants`、运行
// ——不经过 Python，也没有测试侧的翻译器。
//
// What this file pins, beyond the numbers:
//   * a fused activation becomes a chain: the producer writes a scratch slot the image never named,
//     and the chain writes the slot it did (`k2_conv_micro`'s two ReLUs);
//   * `plan`'s `state_bytes` / `workspace_bytes` are real floors: a leg of exactly those sizes is
//     consumed to the byte by `infr_graph_init`;
//   * per-channel scale tables are copied into the parameter arena the caller keeps alive
//     (`k2_i8_conv`), instead of being refused;
//   * a zero-parameter image needs no parameter arena at all (`leaky_relu`);
//   * every remaining operator's four-word record translates into the typed struct the executor
//     reads (`k5_composed/*`, `k4_slice`, `matmul`, `transconv`, `fc_i4group`, `seg_head`),
//     including the `output` declaration that names two answers;
//   * every fused activation lowers into a runnable chain, including the counted constants of
//     `relu_n1_to_1` and `hard_sigmoid`; `split` runs both halves;
//   * the stateful operators reorder the image's operand list into the executor's (`lstm_fused`,
//     `svdf`, including the in-place state as the second output);
//   * short capacities, null buffers, a misaligned arena, malformed records and the vocabulary the
//     executor has no row for are refused with the documented codes.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string& path) {
    const auto bytes = read_bytes(path);
    std::vector<float> values(bytes.size() / sizeof(float), 0.0F);
    if (!values.empty()) {
        std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
    }
    return values;
}

std::string kat_dir(const char* name) { return std::string(RESOURCES_PATH) + "/kat/" + name; }

struct alignas(8) ParamWord {
    std::uint8_t bytes[8]{};
};

struct Bridge {
    infr_blob_graph blob{};
    infr_blob_plan plan{};
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::vector<std::uint32_t> edges;
    std::vector<ParamWord> params;
    std::vector<std::uint8_t> workspace_storage;
    std::vector<std::uint8_t> state_storage;
    infr_workspace workspace{};
    infr_state_region state{};
    infr_graph graph{};
};

bool open_and_plan(const std::vector<unsigned char>& bytes, Bridge* out) {
    if (infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &out->blob) != INFR_OK) {
        return false;
    }
    return infr_blob_graph_plan(&out->blob, &out->plan) == INFR_OK;
}

bool build_and_init(Bridge* bridge, std::size_t workspace_headroom) {
    bridge->slots.resize(bridge->plan.slot_count);
    bridge->nodes.resize(bridge->plan.node_count);
    bridge->edges.resize(bridge->plan.edge_count);
    bridge->params.resize((static_cast<std::size_t>(bridge->plan.param_bytes) + 7U) / 8U);
    if (infr_blob_graph_build(&bridge->blob, bridge->slots.data(), bridge->plan.slot_count, bridge->nodes.data(),
                              bridge->plan.node_count, bridge->edges.data(), bridge->plan.edge_count,
                              bridge->params.empty() ? nullptr : static_cast<void*>(bridge->params.data()),
                              bridge->plan.param_bytes) != INFR_OK) {
        return false;
    }
    bridge->workspace_storage.assign(static_cast<std::size_t>(bridge->plan.workspace_bytes) + workspace_headroom, 0U);
    bridge->state_storage.assign(bridge->plan.state_bytes, 0U);
    if (infr_workspace_init(&bridge->workspace, bridge->workspace_storage.data(), bridge->workspace_storage.size()) !=
            INFR_OK ||
        infr_state_init(&bridge->state, bridge->state_storage.data(), bridge->state_storage.size()) != INFR_OK) {
        return false;
    }
    return infr_graph_init(&bridge->graph, INFR_GRAPH_EVAL, bridge->slots.data(), bridge->plan.slot_count,
                           bridge->nodes.data(), bridge->plan.node_count, &bridge->workspace, nullptr,
                           &bridge->state) == INFR_OK;
}

/* A tiny v4 encoder so a test can put one node in front of the bridge without a fixture: slots with
 * no payload are runtime buffers, and every node spells its operands as two lists.
 *
 * 一个极小的 v4 编码器，让测试不必准备夹具就能把一条节点送进公开桥：没有载荷的槽是运行期
 * 缓冲，每条节点用两张表拼出操作数。 */
constexpr std::uint8_t kOpInput = 0U;
constexpr std::uint8_t kOpOutput = 28U;
constexpr std::uint8_t kOpConv2d = 1U;
constexpr std::uint8_t kOpMaxPool2d = 2U;
constexpr std::uint8_t kOpAdd = 6U;
constexpr std::uint8_t kOpTranspose = 8U;
constexpr std::uint8_t kOpResize = 10U;
constexpr std::uint8_t kOpPad = 18U;
constexpr std::uint8_t kOpTransposeConv = 20U;
constexpr std::uint8_t kOpActivation = 29U;
constexpr std::uint8_t kOpSplit = 36U;
constexpr std::uint8_t kActNone = 0U;
constexpr std::uint8_t kActRelu = 1U;
constexpr std::uint8_t kActReluN1To1 = 2U;
constexpr std::uint8_t kActRelu6 = 3U;
constexpr std::uint8_t kActTanh = 4U;
constexpr std::uint8_t kActSignBit = 5U;
constexpr std::uint8_t kActHardSwish = 6U;
constexpr std::uint8_t kActHardSigmoid = 7U;
constexpr std::uint8_t kActSigmoid = 9U;

void put_u32(std::vector<unsigned char>* out, std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        out->push_back(static_cast<unsigned char>((value >> shift) & 0xFFU));
    }
}

struct SyntheticSlot {
    std::string name;
    std::vector<std::uint32_t> dims;
    std::vector<unsigned char> payload;
    std::uint8_t dtype = 1U;
    std::uint8_t quant = 0U;
    std::vector<float> scales;
};

struct SyntheticNode {
    std::uint8_t op = kOpInput;
    std::uint8_t act = kActNone;
    std::vector<std::uint32_t> inputs;
    std::vector<std::uint32_t> outputs;
    std::array<std::uint32_t, 4> params{0U, 0U, 0U, 0U};
};

std::vector<unsigned char> make_v4_blob(const std::vector<SyntheticSlot>& slots,
                                        const std::vector<SyntheticNode>& nodes) {
    std::vector<unsigned char> out;
    const unsigned char magic[8] = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};
    out.insert(out.end(), magic, magic + 8);
    put_u32(&out, 4U);
    put_u32(&out, static_cast<std::uint32_t>(nodes.size()));
    put_u32(&out, static_cast<std::uint32_t>(slots.size()));
    put_u32(&out, 0U);
    for (const auto& node : nodes) {
        out.push_back(node.op);
        out.push_back(node.act);
        out.push_back(static_cast<unsigned char>(node.inputs.size()));
        out.push_back(static_cast<unsigned char>(node.outputs.size()));
        for (std::uint32_t ref : node.inputs) {
            put_u32(&out, ref);
        }
        for (std::uint32_t ref : node.outputs) {
            put_u32(&out, ref);
        }
        for (std::size_t i = node.inputs.size() + node.outputs.size(); i < 10U; ++i) {
            put_u32(&out, 0xFFFFFFFFU);
        }
        for (std::uint32_t word : node.params) {
            put_u32(&out, word);
        }
    }
    for (const auto& slot : slots) {
        std::string name = slot.name.substr(0U, 15U);
        name.resize(16U, '\0');
        out.insert(out.end(), name.begin(), name.end());
        put_u32(&out, slot.dtype);
        put_u32(&out, static_cast<std::uint32_t>(slot.dims.size()));
        for (std::size_t i = 0U; i < 4U; ++i) {
            put_u32(&out, i < slot.dims.size() ? slot.dims[i] : 0U);
        }
        put_u32(&out, static_cast<std::uint32_t>(slot.payload.size()));
        out.push_back(slot.quant);
        out.push_back(0U);
        out.push_back(0U);
        out.push_back(0U);
        put_u32(&out, 0U);
        put_u32(&out, 0U);
        put_u32(&out, static_cast<std::uint32_t>(slot.scales.size()));
        out.insert(out.end(), slot.payload.begin(), slot.payload.end());
        for (float scale : slot.scales) {
            std::uint32_t bits = 0U;
            std::memcpy(&bits, &scale, sizeof(bits));
            put_u32(&out, bits);
        }
    }
    return out;
}

SyntheticSlot runtime_slot(const char* name, std::uint32_t extent) {
    SyntheticSlot slot;
    slot.name = name;
    slot.dims = {extent};
    return slot;
}

SyntheticSlot constant_slot(const char* name, const std::vector<float>& values) {
    SyntheticSlot slot;
    slot.name = name;
    slot.dims = {static_cast<std::uint32_t>(values.size())};
    slot.payload.resize(values.size() * sizeof(float));
    if (!values.empty()) {
        std::memcpy(slot.payload.data(), values.data(), slot.payload.size());
    }
    return slot;
}

SyntheticNode input_node(std::uint32_t slot_index) {
    SyntheticNode node;
    node.op = kOpInput;
    node.outputs = {slot_index};
    return node;
}

} // namespace

TEST(GraphBlobBridge, K2LowersActivationsAndReproducesTheCommittedExpectation) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const auto bytes = read_bytes(kat_dir("k2_conv_micro") + "/model.blob");
    Bridge b{};
    ASSERT_TRUE(open_and_plan(bytes, &b));

    EXPECT_EQ(14U, b.plan.slot_count);      /* 12 image slots + one scratch per fused ReLU */
    EXPECT_EQ(8U, b.plan.node_count);       /* 6 records + one lowered ReLU node each */
    EXPECT_EQ(21U, b.plan.edge_count);      /* 17 record refs + 2 * (1 in + 1 out) */
    EXPECT_EQ(140U, b.plan.param_bytes);    /* conv @0 (52), pool @56 (28), conv @88 (52) */
    EXPECT_EQ(1640U, b.plan.state_bytes);   /* six parameter slots */
    EXPECT_EQ(27752U, b.plan.workspace_bytes); /* ten runtime slots + two scratch copies */

    /* The floors are exact, not optimistic: `infr_graph_init` consumes every byte they report. */
    std::vector<std::uint8_t> exact_ws(b.plan.workspace_bytes, 0U);
    std::vector<std::uint8_t> exact_state(b.plan.state_bytes, 0U);
    infr_workspace exact_workspace{};
    infr_state_region exact_state_region{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&exact_workspace, exact_ws.data(), exact_ws.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&exact_state_region, exact_state.data(), exact_state.size()));
    Bridge exact{};
    exact.blob = b.blob;
    exact.plan = b.plan;
    exact.slots = b.slots;
    exact.nodes = b.nodes;
    exact.edges = b.edges;
    exact.params = b.params;
    exact.workspace = exact_workspace;
    exact.state = exact_state_region;
    /* Build into fresh tables first, then initialise with the exact legs. */
    exact.slots.resize(b.plan.slot_count);
    exact.nodes.resize(b.plan.node_count);
    exact.edges.resize(b.plan.edge_count);
    exact.params.resize((static_cast<std::size_t>(b.plan.param_bytes) + 7U) / 8U);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&exact.blob, exact.slots.data(), exact.plan.slot_count,
                                             exact.nodes.data(), exact.plan.node_count, exact.edges.data(),
                                             exact.plan.edge_count, static_cast<void*>(exact.params.data()),
                                             exact.plan.param_bytes));
    ASSERT_EQ(INFR_OK, infr_graph_init(&exact.graph, INFR_GRAPH_EVAL, exact.slots.data(), exact.plan.slot_count,
                                       exact.nodes.data(), exact.plan.node_count, &exact.workspace, nullptr,
                                       &exact.state));
    EXPECT_EQ(static_cast<std::size_t>(b.plan.workspace_bytes), infr_workspace_used(&exact.workspace));
    EXPECT_EQ(static_cast<std::size_t>(b.plan.state_bytes), infr_state_used(&exact.state));

    ASSERT_TRUE(build_and_init(&b, 1U << 20U));

    ASSERT_STREQ("input", b.nodes[0].op);
    ASSERT_STREQ("conv2d", b.nodes[1].op);
    ASSERT_STREQ("relu", b.nodes[2].op);
    ASSERT_STREQ("max_pool2d", b.nodes[3].op);
    ASSERT_STREQ("conv2d", b.nodes[4].op);
    ASSERT_STREQ("relu", b.nodes[5].op);
    ASSERT_STREQ("mean", b.nodes[6].op);
    ASSERT_STREQ("fc", b.nodes[7].op);

    /* Producer writes the scratch slot (12), and the chain writes the image's slot (1). */
    ASSERT_EQ(1U, b.nodes[1].output_count);
    EXPECT_EQ(12U, b.nodes[1].outputs[0]);
    ASSERT_NE(nullptr, b.nodes[1].params);
    const auto* first = static_cast<const infr_conv2d_params*>(b.nodes[1].params);
    EXPECT_EQ(3U, first->kernel_h);
    EXPECT_EQ(3U, first->kernel_w);
    EXPECT_EQ(8U, first->out_channels);
    EXPECT_EQ(1U, first->in_channels);
    EXPECT_EQ(1U, first->stride_h);
    EXPECT_EQ(1U, first->stride_w);
    EXPECT_EQ(1U, first->pad_h);
    EXPECT_EQ(1U, first->pad_bottom);
    EXPECT_EQ(1U, first->pad_right);
    EXPECT_EQ(1U, first->groups);
    EXPECT_EQ(1U, first->dilation_h);
    EXPECT_EQ(1U, first->dilation_w);

    ASSERT_EQ(1U, b.nodes[2].input_count);
    EXPECT_EQ(12U, b.nodes[2].inputs[0]);
    ASSERT_EQ(1U, b.nodes[2].output_count);
    EXPECT_EQ(1U, b.nodes[2].outputs[0]);

    ASSERT_NE(nullptr, b.nodes[3].params);
    const auto* pool = static_cast<const infr_pool_params*>(b.nodes[3].params);
    EXPECT_EQ(2U, pool->kernel_h);
    EXPECT_EQ(2U, pool->stride_h);
    EXPECT_EQ(8U, pool->channels);

    ASSERT_NE(nullptr, b.nodes[4].params);
    const auto* depthwise = static_cast<const infr_conv2d_params*>(b.nodes[4].params);
    EXPECT_EQ(16U, depthwise->out_channels);
    EXPECT_EQ(8U, depthwise->in_channels);
    EXPECT_EQ(8U, depthwise->groups);
    EXPECT_EQ(13U, b.nodes[4].outputs[0]);
    EXPECT_EQ(13U, b.nodes[5].inputs[0]);
    EXPECT_EQ(3U, b.nodes[5].outputs[0]);
    EXPECT_EQ(nullptr, b.nodes[6].params);
    EXPECT_EQ(3U, b.nodes[6].inputs[0]);
    EXPECT_EQ(nullptr, b.nodes[7].params);
    EXPECT_EQ(4U, b.nodes[7].inputs[0]);

    EXPECT_EQ(2048U, b.slots[12].elem_count);
    EXPECT_EQ(0U, b.slots[12].is_parameter);
    EXPECT_EQ(1024U, b.slots[13].elem_count);
    EXPECT_EQ(0U, b.slots[13].is_parameter);
    EXPECT_EQ(10U, b.slots[5].cols);
    EXPECT_EQ(1U, b.slots[5].rows);

    uint32_t input_index = 0U;
    uint32_t output_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "input", &input_index));
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "out", &output_index));
    const auto input_bytes = read_bytes(kat_dir("k2_conv_micro") + "/input.bin");
    const auto expect = read_floats(kat_dir("k2_conv_micro") + "/expect_fp32.bin");
    void* input_data = infr_graph_slot_data(&b.graph, input_index);
    ASSERT_NE(nullptr, input_data);
    std::memcpy(input_data, input_bytes.data(), input_bytes.size());

    EXPECT_EQ(6, infr_blob_graph_constants(&b.blob, &b.graph)) << "the six parameter slots carry bytes";
    ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));
    EXPECT_EQ(static_cast<std::size_t>(b.plan.workspace_bytes), infr_workspace_used(&b.workspace));

    const auto* got = static_cast<const float*>(infr_graph_slot_data(&b.graph, output_index));
    ASSERT_NE(nullptr, got);
    ASSERT_EQ(expect.size(), static_cast<std::size_t>(b.slots[output_index].elem_count));
    infr_test::expect_float_buffers_near(expect.data(), got, expect.size(), "k2_conv_micro via plan/build");
}

TEST(GraphBlobBridge, LeakyReluRunsWithNoParameterArena) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const auto bytes = read_bytes(kat_dir("leaky_relu") + "/model.blob");
    Bridge b{};
    ASSERT_TRUE(open_and_plan(bytes, &b));
    EXPECT_EQ(3U, b.plan.slot_count);
    EXPECT_EQ(3U, b.plan.node_count);
    EXPECT_EQ(5U, b.plan.edge_count);
    EXPECT_EQ(0U, b.plan.param_bytes) << "the slope is an operand slot, not a parameter struct";
    EXPECT_EQ(4U, b.plan.state_bytes);
    EXPECT_EQ(128U, b.plan.workspace_bytes);

    ASSERT_TRUE(build_and_init(&b, 0U)) << "a zero-byte parameter arena must be allowed";
    ASSERT_STREQ("leaky_relu", b.nodes[1].op);
    EXPECT_EQ(2U, b.nodes[1].input_count);
    EXPECT_EQ(nullptr, b.nodes[1].params);

    uint32_t x_index = 0U;
    uint32_t y_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "x", &x_index));
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "y", &y_index));
    const auto input_bytes = read_bytes(kat_dir("leaky_relu") + "/input.f32");
    const auto expect_bytes = read_bytes(kat_dir("leaky_relu") + "/expect.f32");
    void* x = infr_graph_slot_data(&b.graph, x_index);
    ASSERT_NE(nullptr, x);
    std::memcpy(x, input_bytes.data(), input_bytes.size());

    EXPECT_EQ(1, infr_blob_graph_constants(&b.blob, &b.graph)) << "the slope slot is the only constant";
    ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&b.graph, y_index));
    ASSERT_NE(nullptr, y);
    ASSERT_EQ(expect_bytes.size(), static_cast<std::size_t>(b.slots[y_index].elem_count) * sizeof(float));
    EXPECT_EQ(0, std::memcmp(y, expect_bytes.data(), expect_bytes.size())) << "the slope is 2**-3, so bitwise";
}

TEST(GraphBlobBridge, PerChannelScaleTablesAreCopiedIntoTheArenaAndTheI8ChainRuns) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const auto bytes = read_bytes(kat_dir("k2_i8_conv") + "/model.blob");
    Bridge b{};
    ASSERT_TRUE(open_and_plan(bytes, &b));
    EXPECT_EQ(7U, b.plan.slot_count);
    EXPECT_EQ(3U, b.plan.node_count);
    EXPECT_EQ(9U, b.plan.edge_count);
    EXPECT_EQ(140U, b.plan.param_bytes);  /* two 12-byte tables, then two 52-byte conv structs */
    EXPECT_EQ(108U, b.plan.state_bytes);  /* 54->56, 12, 27->28, 12 */
    EXPECT_EQ(108U, b.plan.workspace_bytes);

    ASSERT_TRUE(build_and_init(&b, 1U << 20U));
    ASSERT_STREQ("conv2d", b.nodes[1].op);
    ASSERT_NE(nullptr, b.nodes[1].params);
    const auto* first = static_cast<const infr_conv2d_params*>(b.nodes[1].params);
    EXPECT_EQ(3U, first->kernel_h);
    EXPECT_EQ(3U, first->out_channels);
    EXPECT_EQ(2U, first->in_channels);
    EXPECT_EQ(1U, first->groups);
    EXPECT_EQ(0U, first->pad_h);
    const auto* second = static_cast<const infr_conv2d_params*>(b.nodes[2].params);
    ASSERT_NE(nullptr, second);
    EXPECT_EQ(3U, second->groups);
    EXPECT_EQ(3U, second->in_channels);
    EXPECT_EQ(1U, second->pad_h);
    EXPECT_EQ(1U, second->pad_bottom);

    const auto* arena_begin = reinterpret_cast<const std::uint8_t*>(b.params.data());
    const auto* arena_end = arena_begin + b.plan.param_bytes;
    ASSERT_EQ(INFR_QUANT_PER_CHANNEL, b.slots[1].quant.kind);
    EXPECT_EQ(3U, b.slots[1].quant.channel_count);
    ASSERT_NE(nullptr, b.slots[1].quant.channel_scales);
    EXPECT_GE(reinterpret_cast<const std::uint8_t*>(b.slots[1].quant.channel_scales), arena_begin);
    EXPECT_LE(reinterpret_cast<const std::uint8_t*>(b.slots[1].quant.channel_scales + 3U), arena_end);
    EXPECT_FLOAT_EQ(0.01F, b.slots[1].quant.channel_scales[0]);
    EXPECT_FLOAT_EQ(0.013F, b.slots[1].quant.channel_scales[1]);
    EXPECT_FLOAT_EQ(0.016F, b.slots[1].quant.channel_scales[2]);
    ASSERT_EQ(INFR_QUANT_PER_CHANNEL, b.slots[4].quant.kind);
    ASSERT_NE(nullptr, b.slots[4].quant.channel_scales);
    EXPECT_FLOAT_EQ(0.012F, b.slots[4].quant.channel_scales[0]);
    EXPECT_FLOAT_EQ(0.015F, b.slots[4].quant.channel_scales[1]);
    EXPECT_FLOAT_EQ(0.018F, b.slots[4].quant.channel_scales[2]);

    uint32_t input_index = 0U;
    uint32_t output_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "input", &input_index));
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "conv", &output_index));
    const auto input = read_bytes(kat_dir("k2_i8_conv") + "/input.i8");
    const auto expect = read_bytes(kat_dir("k2_i8_conv") + "/expect.i8");
    void* input_data = infr_graph_slot_data(&b.graph, input_index);
    ASSERT_NE(nullptr, input_data);
    std::memcpy(input_data, input.data(), input.size());

    EXPECT_EQ(4, infr_blob_graph_constants(&b.blob, &b.graph));
    ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));

    const auto* got = static_cast<const std::int8_t*>(infr_graph_slot_data(&b.graph, output_index));
    ASSERT_NE(nullptr, got);
    ASSERT_EQ(expect.size(), static_cast<std::size_t>(b.slots[output_index].elem_count));
    infr_test::expect_i8_buffers_parity(reinterpret_cast<const std::int8_t*>(expect.data()), got, expect.size(),
                                        "k2_i8_conv via plan/build");
}

TEST(GraphBlobBridge, EveryFusedActivationLowersToARunnableChain) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const float x[4] = {-3.0F, -0.5F, 0.5F, 3.0F};
    const float y[4] = {-0.25F, 2.0F, 0.25F, 4.0F};
    const float sums[4] = {-3.25F, 1.5F, 0.75F, 7.0F};
    struct Case {
        const char* act;
        std::uint8_t code;
        std::uint32_t expected_slots;
        std::uint32_t expected_nodes;
        int expected_constants;
    };
    const Case kCases[] = {
        {"relu", kActRelu, 4U, 4U, 0},           {"relu6", kActRelu6, 4U, 4U, 0},
        {"tanh", kActTanh, 4U, 4U, 0},           {"hard_swish", kActHardSwish, 4U, 4U, 0},
        {"hard_sigmoid", kActHardSigmoid, 8U, 6U, 2},
        {"sigmoid", kActSigmoid, 4U, 4U, 0},     {"relu_n1_to_1", kActReluN1To1, 7U, 5U, 2},
    };
    for (const Case& item : kCases) {
        SCOPED_TRACE(item.act);
        SyntheticNode fused;
        fused.op = kOpAdd;
        fused.act = item.code;
        fused.inputs = {0U, 1U};
        fused.outputs = {2U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("y", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), input_node(1U), fused});
        Bridge b{};
        ASSERT_TRUE(open_and_plan(bytes, &b));
        EXPECT_EQ(item.expected_slots, b.plan.slot_count);
        EXPECT_EQ(item.expected_nodes, b.plan.node_count);
        EXPECT_EQ(0U, b.plan.param_bytes);
        ASSERT_TRUE(build_and_init(&b, 1U << 20U));

        void* x_data = infr_graph_slot_data(&b.graph, 0U);
        void* y_data = infr_graph_slot_data(&b.graph, 1U);
        ASSERT_NE(nullptr, x_data);
        ASSERT_NE(nullptr, y_data);
        std::memcpy(x_data, x, sizeof(x));
        std::memcpy(y_data, y, sizeof(y));

        EXPECT_EQ(item.expected_constants, infr_blob_graph_constants(&b.blob, &b.graph));
        ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
        ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));

        const auto* got = static_cast<const float*>(infr_graph_slot_data(&b.graph, 2U));
        ASSERT_NE(nullptr, got);
        for (std::size_t i = 0U; i < 4U; ++i) {
            const double v = static_cast<double>(sums[i]);
            double expected = 0.0;
            if (std::strcmp(item.act, "relu") == 0) {
                expected = v > 0.0 ? v : 0.0;
            } else if (std::strcmp(item.act, "relu6") == 0) {
                expected = v < 0.0 ? 0.0 : (v > 6.0 ? 6.0 : v);
            } else if (std::strcmp(item.act, "relu_n1_to_1") == 0) {
                expected = v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v);
            } else if (std::strcmp(item.act, "tanh") == 0) {
                expected = std::tanh(v);
            } else if (std::strcmp(item.act, "sigmoid") == 0) {
                expected = 1.0 / (1.0 + std::exp(-v));
            } else {
                const double clamped = v + 3.0 < 0.0 ? 0.0 : (v + 3.0 > 6.0 ? 6.0 : v + 3.0);
                expected = std::strcmp(item.act, "hard_swish") == 0 ? v * clamped / 6.0 : clamped / 6.0;
            }
            EXPECT_NEAR(expected, static_cast<double>(got[i]), 1e-5) << "element " << i;
        }
    }
}

TEST(GraphBlobBridge, ActivationNodeCopiesOnNoneAndRunsSigmoid) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const float x[4] = {-2.0F, 0.0F, 1.0F, 3.0F};
    struct Case {
        std::uint8_t code;
        bool copies;
    };
    const Case kCases[] = {{kActNone, true}, {kActSigmoid, false}};
    for (const Case& item : kCases) {
        SCOPED_TRACE(static_cast<int>(item.code));
        SyntheticNode act;
        act.op = kOpActivation;
        act.act = item.code;
        act.inputs = {0U};
        act.outputs = {1U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), act});
        Bridge b{};
        ASSERT_TRUE(open_and_plan(bytes, &b));
        EXPECT_EQ(2U, b.plan.slot_count);
        EXPECT_EQ(2U, b.plan.node_count);
        EXPECT_EQ(3U, b.plan.edge_count);
        ASSERT_TRUE(build_and_init(&b, 1U << 20U));
        void* input = infr_graph_slot_data(&b.graph, 0U);
        ASSERT_NE(nullptr, input);
        std::memcpy(input, x, sizeof(x));
        EXPECT_EQ(0, infr_blob_graph_constants(&b.blob, &b.graph));
        ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
        ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));
        const auto* got = static_cast<const float*>(infr_graph_slot_data(&b.graph, 1U));
        ASSERT_NE(nullptr, got);
        for (std::size_t i = 0U; i < 4U; ++i) {
            const double expected =
                item.copies ? static_cast<double>(x[i]) : 1.0 / (1.0 + std::exp(-static_cast<double>(x[i])));
            EXPECT_NEAR(expected, static_cast<double>(got[i]), 1e-5) << "element " << i;
        }
    }
}

TEST(GraphBlobBridge, SplitTranscribesAndProducesBothHalves) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    SyntheticNode split;
    split.op = kOpSplit;
    split.inputs = {0U};
    split.outputs = {1U, 2U};
    const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("y0", 2U), runtime_slot("y1", 2U)},
                                    {input_node(0U), split});
    Bridge b{};
    ASSERT_TRUE(open_and_plan(bytes, &b));
    EXPECT_EQ(3U, b.plan.slot_count);
    EXPECT_EQ(2U, b.plan.node_count);
    EXPECT_EQ(4U, b.plan.edge_count);
    EXPECT_EQ(4U, b.plan.param_bytes);
    ASSERT_TRUE(build_and_init(&b, 1U << 20U));

    const float x[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    void* input = infr_graph_slot_data(&b.graph, 0U);
    ASSERT_NE(nullptr, input);
    std::memcpy(input, x, sizeof(x));
    EXPECT_EQ(0, infr_blob_graph_constants(&b.blob, &b.graph));
    ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));

    const float expect_low[2] = {1.0F, 2.0F};
    const float expect_high[2] = {3.0F, 4.0F};
    const auto* low = static_cast<const float*>(infr_graph_slot_data(&b.graph, 1U));
    const auto* high = static_cast<const float*>(infr_graph_slot_data(&b.graph, 2U));
    ASSERT_NE(nullptr, low);
    ASSERT_NE(nullptr, high);
    for (std::size_t i = 0U; i < 2U; ++i) {
        EXPECT_EQ(expect_low[i], low[i]) << "low half element " << i;
        EXPECT_EQ(expect_high[i], high[i]) << "high half element " << i;
    }
}

TEST(GraphBlobBridge, LstmFusedAndSvdfTranslateTheirTypedParameters) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    {
        const auto bytes = read_bytes(kat_dir("lstm_fused") + "/model.blob");
        Bridge b{};
        ASSERT_TRUE(open_and_plan(bytes, &b));
        EXPECT_EQ(16U, b.plan.slot_count);
        EXPECT_EQ(2U, b.plan.node_count);
        EXPECT_EQ(17U, b.plan.edge_count);
        EXPECT_EQ(12U, b.plan.param_bytes);
        EXPECT_EQ(176U, b.plan.state_bytes);
        EXPECT_EQ(48U, b.plan.workspace_bytes);
        ASSERT_TRUE(build_and_init(&b, 1U << 20U));
        ASSERT_STREQ("lstm_fused", b.nodes[1].op);
        ASSERT_NE(nullptr, b.nodes[1].params);
        const auto* params = static_cast<const infr_lstm_fused_params*>(b.nodes[1].params);
        EXPECT_EQ(3U, params->timesteps);
        EXPECT_EQ(2U, params->input_size);
        EXPECT_EQ(2U, params->hidden_size);
        EXPECT_EQ(15U, b.nodes[1].input_count);
        EXPECT_EQ(1U, b.nodes[1].output_count);
        EXPECT_EQ(13U, b.nodes[1].inputs[1]) << "h0 moves to the second operand";
        EXPECT_EQ(14U, b.nodes[1].inputs[2]) << "c0 moves to the third operand";
        EXPECT_EQ(1U, b.nodes[1].inputs[3]) << "the weights follow the states";

        uint32_t input_index = 0U;
        uint32_t output_index = 0U;
        ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "lstm_x", &input_index));
        ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "lstm_y", &output_index));
        constexpr float kActivations[6] = {0.5F, -1.0F, 1.5F, 0.25F, -0.75F, 2.0F};
        void* input = infr_graph_slot_data(&b.graph, input_index);
        ASSERT_NE(nullptr, input);
        std::memcpy(input, kActivations, sizeof(kActivations));
        EXPECT_EQ(14, infr_blob_graph_constants(&b.blob, &b.graph));
        ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
        ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));

        const auto expect = read_floats(kat_dir("lstm_fused") + "/expect.f32");
        const auto* got = static_cast<const float*>(infr_graph_slot_data(&b.graph, output_index));
        ASSERT_NE(nullptr, got);
        ASSERT_EQ(expect.size(), static_cast<std::size_t>(b.slots[output_index].elem_count));
        for (std::size_t i = 0U; i < expect.size(); ++i) {
            EXPECT_NEAR(static_cast<double>(expect[i]), static_cast<double>(got[i]), 1e-6) << "element " << i;
        }
    }
    {
        const auto bytes = read_bytes(kat_dir("svdf") + "/model.blob");
        Bridge b{};
        ASSERT_TRUE(open_and_plan(bytes, &b));
        EXPECT_EQ(6U, b.plan.slot_count);
        EXPECT_EQ(2U, b.plan.node_count);
        EXPECT_EQ(8U, b.plan.edge_count);
        EXPECT_EQ(12U, b.plan.param_bytes);
        /* `svdf_state` is a persistent runtime slot, so its 24 bytes are now on the state leg
         * (48 -> 72) rather than the workspace leg (44 -> 20). The flag was read into
         * `infr_blob_slot` but dropped before the graph; this expectation moves with the fix.
         *
         * `svdf_state` 是持久运行期槽，因此它的 24 字节现在记在持久腿（48 -> 72）而不是工作区腿
         * （44 -> 20）。这个标志原先读进 `infr_blob_slot` 却在进入图之前被丢掉；这条期望随修复
         * 一起移动。 */
        EXPECT_EQ(72U, b.plan.state_bytes);
        EXPECT_EQ(20U, b.plan.workspace_bytes);
        ASSERT_TRUE(build_and_init(&b, 1U << 20U));
        ASSERT_STREQ("svdf", b.nodes[1].op);
        ASSERT_NE(nullptr, b.nodes[1].params);
        const auto* params = static_cast<const infr_svdf_params*>(b.nodes[1].params);
        EXPECT_EQ(2U, params->num_filters);
        EXPECT_EQ(2U, params->num_units);
        EXPECT_EQ(3U, params->memory_size);
        EXPECT_EQ(5U, b.nodes[1].input_count);
        EXPECT_EQ(2U, b.nodes[1].output_count) << "the in-place state is the second output";
        EXPECT_EQ(4U, b.nodes[1].inputs[3]) << "the state is the fourth operand";
        EXPECT_EQ(3U, b.nodes[1].inputs[4]) << "the bias is the fifth operand";
        EXPECT_EQ(b.nodes[1].inputs[3], b.nodes[1].outputs[1]);
        EXPECT_EQ(0U, b.slots[4].is_parameter) << "the memory slot is runtime, not a constant";
        EXPECT_EQ(1U, b.slots[4].persistent) << "the persistent flag reaches the graph slot";

        uint32_t input_index = 0U;
        uint32_t output_index = 0U;
        ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "svdf_x", &input_index));
        ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "svdf_y", &output_index));
        ASSERT_EQ(3, infr_blob_graph_constants(&b.blob, &b.graph));
        ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
        const auto input0 = read_floats(kat_dir("svdf") + "/input0.f32");
        const auto input1 = read_floats(kat_dir("svdf") + "/input1.f32");
        const auto expect0 = read_floats(kat_dir("svdf") + "/expect0.f32");
        const auto expect1 = read_floats(kat_dir("svdf") + "/expect1.f32");
        void* input = infr_graph_slot_data(&b.graph, input_index);
        ASSERT_NE(nullptr, input);
        std::memcpy(input, input0.data(), input0.size() * sizeof(float));
        ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));
        const auto* got = static_cast<const float*>(infr_graph_slot_data(&b.graph, output_index));
        ASSERT_NE(nullptr, got);
        ASSERT_EQ(expect0.size(), static_cast<std::size_t>(b.slots[output_index].elem_count));
        for (std::size_t i = 0U; i < expect0.size(); ++i) {
            EXPECT_EQ(expect0[i], got[i]) << "first call element " << i;
        }
        std::memcpy(input, input1.data(), input1.size() * sizeof(float));
        ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));
        for (std::size_t i = 0U; i < expect1.size(); ++i) {
            EXPECT_EQ(expect1[i], got[i]) << "second call element " << i;
        }
    }
}

TEST(GraphBlobBridge, EveryParameterisedFixtureRunsThroughThePublicBridge) {
    struct Case {
        const char* dir;
        const char* input_slot;
        const char* output_slot;
        const char* input_file;
        const char* expect_file;
        bool bitwise;
    };
    const Case kCases[] = {
        {"k5_composed/transpose", "input", "output", "input.bin", "expect_fp32.bin", true},
        {"k5_composed/concat", "input", "output", "input.bin", "expect_fp32.bin", true},
        {"k5_composed/resize", "input", "output", "input.bin", "expect_fp32.bin", true},
        {"k5_composed/pad", "input", "output", "input.bin", "expect_fp32.bin", true},
        {"k5_composed/sub", "input", "output", "input.bin", "expect_fp32.bin", true},
        {"k5_composed/maximum", "input", "output", "input.bin", "expect_fp32.bin", true},
        {"k5_composed/minimum", "input", "output", "input.bin", "expect_fp32.bin", true},
        {"k5_composed/softmax", "input", "output", "input.bin", "expect_fp32.bin", false},
        {"k5_composed/layer_norm", "input", "output", "input.bin", "expect_fp32.bin", false},
        {"k4_slice", "input", "output", "input.bin", "expect_fp32.bin", true},
        {"matmul", "ma", "my", "input_a.f32", "expect_y.f32", false},
        {"transconv", "tconv_x", "tconv_y", "input.f32", "expect.f32", false},
        {"fc_i4group", "x", "y", "input.f32", "expect.f32", false},
    };
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    for (const Case& item : kCases) {
        SCOPED_TRACE(item.dir);
        Bridge b{};
        const auto bytes = read_bytes(kat_dir(item.dir) + "/model.blob");
        ASSERT_TRUE(open_and_plan(bytes, &b));
        ASSERT_TRUE(build_and_init(&b, 1U << 20U));

        uint32_t input_index = 0U;
        uint32_t output_index = 0U;
        ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, item.input_slot, &input_index));
        ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, item.output_slot, &output_index));
        const auto input_bytes = read_bytes(kat_dir(item.dir) + "/" + item.input_file);
        const auto expect = read_floats(kat_dir(item.dir) + "/" + item.expect_file);
        void* input_data = infr_graph_slot_data(&b.graph, input_index);
        ASSERT_NE(nullptr, input_data);
        std::memcpy(input_data, input_bytes.data(), input_bytes.size());

        ASSERT_GE(infr_blob_graph_constants(&b.blob, &b.graph), 0);
        ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
        ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph)) << item.dir;

        const auto* got = static_cast<const float*>(infr_graph_slot_data(&b.graph, output_index));
        ASSERT_NE(nullptr, got);
        ASSERT_EQ(expect.size(), static_cast<std::size_t>(b.slots[output_index].elem_count));
        if (item.bitwise) {
            for (std::size_t i = 0; i < expect.size(); ++i) {
                EXPECT_EQ(0, std::memcmp(&expect[i], &got[i], sizeof(float))) << "element " << i;
            }
        } else {
            infr_test::expect_float_buffers_near(expect.data(), got, expect.size(), item.dir);
        }
    }
}

TEST(GraphBlobBridge, SegHeadDeclaresTwoOutputsAndEachIsItsOwnAnswer) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const auto bytes = read_bytes(kat_dir("seg_head") + "/model.blob");
    Bridge b{};
    ASSERT_TRUE(open_and_plan(bytes, &b));
    EXPECT_EQ(7U, b.plan.slot_count);
    EXPECT_EQ(5U, b.plan.node_count);
    EXPECT_EQ(12U, b.plan.edge_count);
    EXPECT_EQ(148U, b.plan.param_bytes);  /* conv @0, transpose_conv @56, conv @96 */
    EXPECT_EQ(168U, b.plan.state_bytes);
    EXPECT_EQ(864U, b.plan.workspace_bytes);
    ASSERT_TRUE(build_and_init(&b, 1U << 20U));

    ASSERT_STREQ("output", b.nodes[4].op);
    ASSERT_EQ(2U, b.nodes[4].input_count);
    EXPECT_EQ(0U, b.nodes[4].output_count);
    ASSERT_NE(nullptr, b.nodes[2].params);
    const auto* up = static_cast<const infr_conv_transpose_params*>(b.nodes[2].params);
    EXPECT_EQ(2U, up->kernel_h);
    EXPECT_EQ(2U, up->kernel_w);
    EXPECT_EQ(2U, up->stride_h);
    EXPECT_EQ(2U, up->stride_w);
    EXPECT_EQ(4U, up->in_channels);
    EXPECT_EQ(2U, up->out_channels);

    uint32_t input_index = 0U;
    uint32_t mask_index = 0U;
    uint32_t proto_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "seg_x", &input_index));
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "seg_mask", &mask_index));
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&b.blob, "seg_proto", &proto_index));
    const auto input = read_floats(kat_dir("seg_head") + "/input.f32");
    const auto expect_mask = read_floats(kat_dir("seg_head") + "/expect_mask.f32");
    const auto expect_proto = read_floats(kat_dir("seg_head") + "/expect_proto.f32");
    void* input_data = infr_graph_slot_data(&b.graph, input_index);
    ASSERT_NE(nullptr, input_data);
    std::memcpy(input_data, input.data(), input.size() * sizeof(float));

    EXPECT_EQ(3, infr_blob_graph_constants(&b.blob, &b.graph));
    ASSERT_EQ(INFR_OK, infr_state_seal(&b.state));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&b.graph));

    const auto* mask = static_cast<const float*>(infr_graph_slot_data(&b.graph, mask_index));
    const auto* proto = static_cast<const float*>(infr_graph_slot_data(&b.graph, proto_index));
    ASSERT_NE(nullptr, mask);
    ASSERT_NE(nullptr, proto);
    ASSERT_EQ(expect_mask.size(), static_cast<std::size_t>(b.slots[mask_index].elem_count));
    ASSERT_EQ(expect_proto.size(), static_cast<std::size_t>(b.slots[proto_index].elem_count));
    for (std::size_t i = 0; i < expect_mask.size(); ++i) {
        EXPECT_EQ(expect_mask[i], mask[i]) << "mask element " << i;
    }
    for (std::size_t i = 0; i < expect_proto.size(); ++i) {
        EXPECT_EQ(expect_proto[i], proto[i]) << "prototype element " << i;
    }
}

TEST(GraphBlobBridge, RefusesShortCapacitiesBadArgumentsAndUnsupportedImages) {
    const auto bytes = read_bytes(kat_dir("k2_conv_micro") + "/model.blob");
    Bridge b{};
    ASSERT_TRUE(open_and_plan(bytes, &b));
    infr_blob_graph unopened{};
    infr_blob_plan scratch{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan(nullptr, &scratch));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan(&b.blob, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan(&unopened, &scratch));

    std::vector<infr_graph_slot> slots(b.plan.slot_count);
    std::vector<infr_graph_node> nodes(b.plan.node_count);
    std::vector<std::uint32_t> edges(b.plan.edge_count);
    std::vector<ParamWord> params((static_cast<std::size_t>(b.plan.param_bytes) + 7U) / 8U);
    void* param_begin = static_cast<void*>(params.data());
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build(&b.blob, slots.data(), b.plan.slot_count - 1U, nodes.data(), b.plan.node_count,
                                    edges.data(), b.plan.edge_count, param_begin, b.plan.param_bytes));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build(&b.blob, slots.data(), b.plan.slot_count, nodes.data(), b.plan.node_count - 1U,
                                    edges.data(), b.plan.edge_count, param_begin, b.plan.param_bytes));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build(&b.blob, slots.data(), b.plan.slot_count, nodes.data(), b.plan.node_count,
                                    edges.data(), b.plan.edge_count - 1U, param_begin, b.plan.param_bytes));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build(&b.blob, slots.data(), b.plan.slot_count, nodes.data(), b.plan.node_count,
                                    edges.data(), b.plan.edge_count, param_begin, b.plan.param_bytes - 1U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build(&b.blob, nullptr, b.plan.slot_count, nodes.data(), b.plan.node_count,
                                    edges.data(), b.plan.edge_count, param_begin, b.plan.param_bytes));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build(&b.blob, slots.data(), b.plan.slot_count, nodes.data(), b.plan.node_count,
                                    edges.data(), b.plan.edge_count, nullptr, b.plan.param_bytes));

    std::vector<std::uint8_t> raw(static_cast<std::size_t>(b.plan.param_bytes) + 16U, 0U);
    std::uint8_t* misaligned = raw.data();
    while ((reinterpret_cast<std::uintptr_t>(misaligned) % 8U) == 0U) {
        ++misaligned;
    }
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build(&b.blob, slots.data(), b.plan.slot_count, nodes.data(), b.plan.node_count,
                                    edges.data(), b.plan.edge_count, misaligned, b.plan.param_bytes));

    const auto per_channel = read_bytes(kat_dir("k5_composed/div") + "/model.blob");
    infr_blob_graph per_channel_blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(per_channel.data(), static_cast<std::uint32_t>(per_channel.size()),
                                            &per_channel_blob));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&per_channel_blob, &scratch))
        << "`div` with p[0] == 1 is a per-channel factor form with no executor node";

    const auto onnx = read_bytes(kat_dir("onnx_subset") + "/model.blob");
    infr_blob_graph onnx_blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(onnx.data(), static_cast<std::uint32_t>(onnx.size()), &onnx_blob));
    infr_blob_plan onnx_plan{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&onnx_blob, &onnx_plan))
        << "the per-channel factor form of `mul`/`div` has no executor node";
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_blob_graph_build(&onnx_blob, nullptr, 0U, nullptr, 0U, nullptr, 0U, nullptr, 0U));

    const auto lstm = read_bytes(kat_dir("k6_lstm") + "/model.blob");
    infr_blob_graph lstm_blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(lstm.data(), static_cast<std::uint32_t>(lstm.size()), &lstm_blob));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&lstm_blob, &scratch)) << "the executor has no `lstm` row";

    const auto nms = read_bytes(kat_dir("nms_kat") + "/nms_imported.blob");
    infr_blob_graph nms_blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(nms.data(), static_cast<std::uint32_t>(nms.size()), &nms_blob));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&nms_blob, &scratch)) << "the executor has no `nms` row";
}

TEST(GraphBlobBridge, RefusesMalformedSyntheticRecords) {
    auto plan_status = [](const std::vector<unsigned char>& image, infr_blob_plan* plan) {
        infr_blob_graph blob{};
        const infr_status opened =
            infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob);
        if (opened != INFR_OK) {
            return opened;
        }
        return infr_blob_graph_plan(&blob, plan);
    };
    infr_blob_plan scratch{};

    /* A producer with the wrong arity, rank or slot reference. */
    {
        SyntheticNode conv;
        conv.op = kOpConv2d;
        conv.inputs = {0U};
        conv.outputs = {1U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), conv});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "conv2d with one input";
    }
    {
        SyntheticNode conv;
        conv.op = kOpConv2d;
        conv.inputs = {0U, 1U};
        conv.outputs = {2U};
        const auto bytes = make_v4_blob(
            {runtime_slot("x", 4U), runtime_slot("w", 4U), runtime_slot("out", 4U)},
            {input_node(0U), input_node(1U), conv});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "conv2d with rank-1 operands";
    }
    {
        SyntheticNode conv;
        conv.op = kOpConv2d;
        conv.inputs = {0U, 99U};
        conv.outputs = {1U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), conv});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "conv2d with a dangling filter";
    }
    {
        SyntheticNode pool;
        pool.op = kOpMaxPool2d;
        pool.outputs = {1U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), pool});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "max_pool2d with no input";
    }
    {
        SyntheticNode pool;
        pool.op = kOpMaxPool2d;
        pool.inputs = {0U};
        pool.outputs = {1U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), pool});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "max_pool2d on rank 1";
    }
    {
        SyntheticNode transpose;
        transpose.op = kOpTranspose;
        transpose.inputs = {0U};
        transpose.outputs = {1U};
        transpose.params[0] = 5U;
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), transpose});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "transpose rank above the maximum";
    }
    {
        SyntheticNode pad;
        pad.op = kOpPad;
        pad.outputs = {1U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), pad});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "pad with no input";
    }
    {
        SyntheticNode resize;
        resize.op = kOpResize;
        resize.inputs = {0U};
        resize.outputs = {1U};
        resize.params[0] = 2U;
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), resize});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "resize mode above bilinear";
    }
    {
        SyntheticNode tconv;
        tconv.op = kOpTransposeConv;
        tconv.inputs = {0U};
        tconv.outputs = {1U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), tconv});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "transpose_conv with one input";
    }
    {
        SyntheticNode tconv;
        tconv.op = kOpTransposeConv;
        tconv.inputs = {0U, 1U};
        tconv.outputs = {2U};
        const auto bytes = make_v4_blob(
            {runtime_slot("x", 4U), runtime_slot("w", 4U), runtime_slot("out", 4U)},
            {input_node(0U), input_node(1U), tconv});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "transpose_conv on rank 1";
    }

    /* Declaration and activation rules. */
    {
        SyntheticNode decl = input_node(0U);
        decl.act = kActRelu;
        const auto bytes = make_v4_blob({runtime_slot("x", 4U)}, {decl});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "a declaration with an activation";
    }
    {
        SyntheticNode add;
        add.op = kOpAdd;
        add.act = 250U;
        add.inputs = {0U, 1U};
        add.outputs = {2U};
        const auto bytes = make_v4_blob(
            {runtime_slot("x", 4U), runtime_slot("y", 4U), runtime_slot("out", 4U)},
            {input_node(0U), input_node(1U), add});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "unknown activation code";
    }
    {
        SyntheticNode add;
        add.op = kOpAdd;
        add.act = kActSignBit;
        add.inputs = {0U, 1U};
        add.outputs = {2U};
        const auto bytes = make_v4_blob(
            {runtime_slot("x", 4U), runtime_slot("y", 4U), runtime_slot("out", 4U)},
            {input_node(0U), input_node(1U), add});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "sign_bit has no lowering";
    }
    {
        SyntheticNode add;
        add.op = kOpAdd;
        add.act = kActRelu6;
        add.inputs = {0U, 1U};
        add.outputs = {2U};
        SyntheticSlot quantized = runtime_slot("out", 4U);
        quantized.dtype = 2U;
        const auto bytes = make_v4_blob(
            {runtime_slot("x", 4U), runtime_slot("y", 4U), quantized},
            {input_node(0U), input_node(1U), add});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "relu6 needs an fp32 output";
    }
    {
        SyntheticNode add;
        add.op = kOpAdd;
        add.act = kActRelu;
        add.inputs = {0U, 1U};
        add.outputs = {2U, 3U};
        const auto bytes =
            make_v4_blob({runtime_slot("x", 4U), runtime_slot("y", 4U), runtime_slot("out", 4U),
                          runtime_slot("out2", 4U)},
                         {input_node(0U), input_node(1U), add});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "a fused node has one output";
    }
    {
        SyntheticNode add;
        add.op = kOpAdd;
        add.act = kActRelu;
        add.inputs = {0U, 1U};
        add.outputs = {99U};
        const auto bytes = make_v4_blob(
            {runtime_slot("x", 4U), runtime_slot("y", 4U), runtime_slot("out", 4U)},
            {input_node(0U), input_node(1U), add});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "a dangling fused output";
    }
    {
        SyntheticNode act;
        act.op = kOpActivation;
        act.act = kActRelu;
        act.inputs = {0U, 1U};
        act.outputs = {2U};
        const auto bytes = make_v4_blob(
            {runtime_slot("x", 4U), runtime_slot("y", 4U), runtime_slot("out", 4U)},
            {input_node(0U), input_node(1U), act});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "an activation takes one input";
    }
    {
        SyntheticNode act;
        act.op = kOpActivation;
        act.act = kActSignBit;
        act.inputs = {0U};
        act.outputs = {1U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), act});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "sign_bit has no lowering";
    }
    {
        SyntheticNode act;
        act.op = kOpActivation;
        act.act = kActRelu;
        act.inputs = {0U};
        act.outputs = {99U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), runtime_slot("out", 4U)},
                                        {input_node(0U), act});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "a dangling activation output";
    }
    {
        SyntheticNode act;
        act.op = kOpActivation;
        act.act = kActRelu6;
        act.inputs = {0U};
        act.outputs = {1U};
        SyntheticSlot quantized = runtime_slot("out", 4U);
        quantized.dtype = 2U;
        const auto bytes = make_v4_blob({runtime_slot("x", 4U), quantized}, {input_node(0U), act});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "relu6 needs an fp32 output";
    }

    /* Slot headers the loader cannot honour. */
    {
        SyntheticSlot broken = runtime_slot("q", 4U);
        broken.quant = 2U;
        const auto bytes = make_v4_blob({broken}, {});
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, plan_status(bytes, &scratch)) << "per-channel without a table";
    }
    {
        SyntheticSlot broken = runtime_slot("b", 4U);
        broken.dtype = 0U;
        const auto bytes = make_v4_blob({broken}, {input_node(0U)});
        infr_blob_graph blob{};
        ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&blob, &scratch));
        uint32_t index = 0U;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_slot_index(&blob, "b", &index));
        EXPECT_EQ(1U, infr_blob_graph_ref_capacity(&blob));
        infr_blob_slot slot{};
        infr_blob_node node{};
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_slot(&blob, 0U, &slot));
        EXPECT_EQ(INFR_OK, infr_blob_graph_node(&blob, 0U, &node));
        std::vector<infr_graph_slot> slots(1U);
        std::vector<infr_graph_node> nodes(1U);
        uint32_t refs[1] = {0U};
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_to_runtime(&blob, slots.data(), nodes.data(), refs, 1U));
        infr_graph graph{};
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_constants(&blob, &graph));
    }
    {
        SyntheticSlot broken = runtime_slot("m", 4U);
        broken.payload = {1U, 2U, 3U};
        const auto bytes = make_v4_blob({broken}, {input_node(0U)});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "payload shorter than the dims";
    }
    {
        SyntheticSlot broken = runtime_slot("q", 4U);
        broken.quant = 9U;
        const auto bytes = make_v4_blob({broken}, {input_node(0U)});
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(bytes, &scratch)) << "unknown quantisation kind";
    }

    /* Decoder-level refusals: header, magic, version, extent, and an unknown opcode. */
    {
        const unsigned char tiny[4] = {0U, 0U, 0U, 0U};
        infr_blob_graph blob{};
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_open(tiny, 3U, &blob));
        const std::vector<unsigned char> zeros(24U, 0U);
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_open(zeros.data(), 24U, &blob));
    }
    {
        const auto valid = make_v4_blob({runtime_slot("x", 4U)}, {input_node(0U)});
        std::vector<unsigned char> wrong_version = valid;
        wrong_version[8U] = 1U;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(wrong_version, &scratch)) << "version below v2";
        std::vector<unsigned char> truncated(24U, 0U);
        std::memcpy(truncated.data(), valid.data(), 8U);
        for (std::size_t i = 0U; i < 4U; ++i) {
            truncated[8U + i] = valid[8U + i];
            truncated[12U + i] = 0U;
        }
        truncated[16U] = 1U;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(truncated, &scratch)) << "declared slot past the image";
        std::vector<unsigned char> trailing = valid;
        trailing.push_back(0U);
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, plan_status(trailing, &scratch)) << "trailing bytes after the last slot";
    }
    {
        SyntheticNode unknown;
        unknown.op = 250U;
        unknown.outputs = {0U};
        const auto bytes = make_v4_blob({runtime_slot("x", 4U)}, {unknown});
        infr_blob_graph blob{};
        ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&blob, &scratch));
        EXPECT_EQ(0U, infr_blob_graph_ref_capacity(&blob));
        infr_blob_node node{};
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_node(&blob, 0U, &node));
        infr_graph graph{};
        EXPECT_EQ(0, infr_blob_graph_constants(&blob, &graph)) << "an untranslatable node keeps the payload count";
    }
    {
        SyntheticSlot broken = runtime_slot("q", 4U);
        broken.quant = 2U;
        const auto bytes = make_v4_blob({broken}, {});
        infr_blob_graph blob{};
        ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
        infr_graph graph{};
        EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT), infr_blob_graph_constants(&blob, &graph));
    }

    /* The remaining public-API argument guards. */
    {
        const auto bytes = read_bytes(kat_dir("k2_conv_micro") + "/model.blob");
        infr_blob_graph blob{};
        ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
        infr_blob_graph unopened{};
        infr_blob_slot slot{};
        infr_blob_node node{};
        uint32_t index = 0U;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_slot(nullptr, 0U, &slot));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_slot(&blob, 0U, nullptr));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_slot(&unopened, 0U, &slot));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_slot(&blob, 999U, &slot));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_node(nullptr, 0U, &node));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_node(&blob, 0U, nullptr));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_node(&blob, 999U, &node));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_slot_index(nullptr, "x", &index));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_slot_index(&blob, nullptr, &index));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_slot_index(&blob, "x", nullptr));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_slot_index(&blob, "missing", &index));
        EXPECT_EQ(0U, infr_blob_graph_ref_capacity(nullptr));
        EXPECT_EQ(0U, infr_blob_graph_ref_capacity(&unopened));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_build(&unopened, nullptr, 0U, nullptr, 0U, nullptr, 0U,
                                                                   nullptr, 0U));
        std::vector<infr_graph_slot> slots(1U);
        std::vector<infr_graph_node> nodes(1U);
        uint32_t refs[1] = {0U};
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
                  infr_blob_graph_to_runtime(nullptr, slots.data(), nodes.data(), refs, 1U));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
                  infr_blob_graph_to_runtime(&blob, nullptr, nodes.data(), refs, 1U));
        EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
                  infr_blob_graph_to_runtime(&blob, slots.data(), nodes.data(), refs, 0U));
        infr_graph graph{};
        EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT),
                  infr_blob_graph_constants(&blob, &graph));
        EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT),
                  infr_blob_graph_constants(nullptr, &graph));
        EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT),
                  infr_blob_graph_constants(&blob, nullptr));
        EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT),
                  infr_blob_graph_constants(&unopened, &graph));
    }
}

TEST(GraphBlobBridge, PlanPreflightReportsNeedsAgainstProfileCaps) {
    infr_runtime_profile profile{};
    ASSERT_EQ(INFR_OK, infr_runtime_limits(&profile));

    const auto fits_bytes = make_v4_blob({runtime_slot("x", 4U)}, {input_node(0U)});
    infr_blob_graph fits{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(fits_bytes.data(), static_cast<std::uint32_t>(fits_bytes.size()),
                                            &fits));
    infr_plan_preflight fitting{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_preflight(&fits, &fitting));
    EXPECT_EQ(static_cast<std::uint32_t>(sizeof(infr_plan_preflight)), fitting.struct_size);
    EXPECT_EQ(INFR_PLAN_PREFLIGHT_VERSION, fitting.version);
    EXPECT_EQ(1U, fitting.plan.slot_count);
    EXPECT_EQ(1U, fitting.plan.node_count);
    EXPECT_EQ(profile.graph_max_slots, fitting.available_slots);
    EXPECT_EQ(profile.graph_max_nodes, fitting.available_nodes);
    EXPECT_EQ(0U, fitting.deficit_slots);
    EXPECT_EQ(0U, fitting.deficit_nodes);

    /* The same 33-slot/33-node blob is accepted by the default profile and refused by the
     * 32-slot profile; the branch follows the caps compiled into this test binary. */
    constexpr std::uint32_t kProbeSlots = 33U;
    std::vector<SyntheticSlot> probe_slots;
    std::vector<SyntheticNode> probe_nodes;
    for (std::uint32_t i = 0U; i < kProbeSlots; ++i) {
        probe_slots.push_back(runtime_slot(("p" + std::to_string(i)).c_str(), 1U));
        probe_nodes.push_back(input_node(i));
    }
    const auto probe_bytes = make_v4_blob(probe_slots, probe_nodes);
    infr_blob_graph probe_blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(probe_bytes.data(), static_cast<std::uint32_t>(probe_bytes.size()),
                                            &probe_blob));
    infr_blob_plan probe_plan{};
    infr_plan_preflight probe_preflight{};
    if (profile.graph_max_slots >= kProbeSlots && profile.graph_max_nodes >= kProbeSlots) {
        ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&probe_blob, &probe_plan));
        EXPECT_EQ(kProbeSlots, probe_plan.slot_count);
        EXPECT_EQ(kProbeSlots, probe_plan.node_count);
        ASSERT_EQ(INFR_OK, infr_blob_graph_plan_preflight(&probe_blob, &probe_preflight));
        EXPECT_EQ(0U, probe_preflight.deficit_slots);
        EXPECT_EQ(0U, probe_preflight.deficit_nodes);
    } else {
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&probe_blob, &probe_plan));
        ASSERT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_blob_graph_plan_preflight(&probe_blob, &probe_preflight));
        EXPECT_EQ(kProbeSlots, probe_preflight.plan.slot_count);
        EXPECT_EQ(kProbeSlots, probe_preflight.plan.node_count);
        EXPECT_EQ(kProbeSlots > profile.graph_max_slots ? kProbeSlots - profile.graph_max_slots : 0U,
                  probe_preflight.deficit_slots);
        EXPECT_EQ(kProbeSlots > profile.graph_max_nodes ? kProbeSlots - profile.graph_max_nodes : 0U,
                  probe_preflight.deficit_nodes);
    }

    const std::uint32_t over = profile.graph_max_slots + 1U;
    std::vector<SyntheticSlot> slots;
    std::vector<SyntheticNode> nodes;
    slots.reserve(over);
    nodes.reserve(over);
    for (std::uint32_t i = 0U; i < over; ++i) {
        slots.push_back(runtime_slot(("s" + std::to_string(i)).c_str(), 1U));
        nodes.push_back(input_node(i));
    }
    const auto over_bytes = make_v4_blob(slots, nodes);
    infr_blob_graph too_large{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(over_bytes.data(), static_cast<std::uint32_t>(over_bytes.size()),
                                            &too_large));
    infr_blob_plan strict{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&too_large, &strict));
    infr_plan_preflight preflight{};
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_blob_graph_plan_preflight(&too_large, &preflight));
    EXPECT_EQ(static_cast<std::uint32_t>(sizeof(infr_plan_preflight)), preflight.struct_size);
    EXPECT_EQ(INFR_PLAN_PREFLIGHT_VERSION, preflight.version);
    EXPECT_EQ(over, preflight.plan.slot_count);
    EXPECT_EQ(over, preflight.plan.node_count);
    EXPECT_EQ(profile.graph_max_slots, preflight.available_slots);
    EXPECT_EQ(profile.graph_max_nodes, preflight.available_nodes);
    EXPECT_EQ(1U, preflight.deficit_slots);
    EXPECT_EQ(1U, preflight.deficit_nodes);

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_preflight(nullptr, &preflight));
    infr_blob_graph unopened{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_preflight(&unopened, &preflight));
    infr_plan_preflight undersized{};
    undersized.struct_size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_preflight(&fits, &undersized));
}

TEST(GraphBlobBridge, PlanReportP1ReusesNonOverlappingWorkspaceSlots) {
    std::vector<SyntheticSlot> slots = {
        runtime_slot("x", 1U),
        runtime_slot("y", 1U),
        runtime_slot("z", 1U),
        runtime_slot("w", 1U),
    };
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    SyntheticNode first;
    first.op = kOpActivation;
    first.act = kActRelu;
    first.inputs = {0U};
    first.outputs = {1U};
    nodes.push_back(first);
    SyntheticNode second = first;
    second.inputs = {1U};
    second.outputs = {2U};
    nodes.push_back(second);
    SyntheticNode third = first;
    third.inputs = {0U};
    third.outputs = {3U};
    nodes.push_back(third);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {3U};
    nodes.push_back(out);

    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));

    infr_plan_report p0{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &p0, nullptr));
    EXPECT_EQ(16U, p0.workspace_floor);
    EXPECT_EQ(16U, p0.workspace_peak);
    EXPECT_EQ(0U, p0.reused_slot_count);

    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE);
    infr_plan_report p1{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &p1, nullptr));
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE) |
                  static_cast<std::uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE),
              p1.pass_mask);
    EXPECT_EQ(4U, p1.slot_count);
    EXPECT_EQ(5U, p1.node_count);
    EXPECT_EQ(8U, p1.edge_count);
    EXPECT_EQ(16U, p1.workspace_floor);
    EXPECT_EQ(12U, p1.workspace_peak);
    EXPECT_EQ(1U, p1.reused_slot_count);
    EXPECT_EQ(p0.state_floor, p1.state_floor);
    EXPECT_EQ(p0.state_floor, p1.state_peak);
}

TEST(GraphBlobBridge, PlanReportP2DropsUnreachableTranslatedNodes) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    std::vector<SyntheticSlot> slots = {
        runtime_slot("x", 1U), runtime_slot("y", 1U),    runtime_slot("out", 1U),
        runtime_slot("d1", 1U), runtime_slot("d2", 1U),
    };
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    nodes.push_back(input_node(1U));
    SyntheticNode used;
    used.op = kOpActivation;
    used.act = kActRelu;
    used.inputs = {0U};
    used.outputs = {2U};
    nodes.push_back(used);
    SyntheticNode dead_fused;
    dead_fused.op = kOpAdd;
    dead_fused.act = kActRelu;
    dead_fused.inputs = {0U, 1U};
    dead_fused.outputs = {3U};
    nodes.push_back(dead_fused);
    SyntheticNode dead_plain;
    dead_plain.op = kOpActivation;
    dead_plain.act = kActRelu;
    dead_plain.inputs = {1U};
    dead_plain.outputs = {4U};
    nodes.push_back(dead_plain);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {2U};
    nodes.push_back(out);

    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));

    infr_plan_report p0{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &p0, nullptr));
    EXPECT_EQ(7U, p0.node_count);
    EXPECT_EQ(6U, p0.slot_count);
    EXPECT_EQ(0U, p0.dropped_node_count);

    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD);
    infr_plan_report p2{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &p2, nullptr));
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE) |
                  static_cast<std::uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD),
              p2.pass_mask);
    EXPECT_EQ(5U, p2.slot_count);
    EXPECT_EQ(4U, p2.node_count);
    EXPECT_EQ(5U, p2.edge_count);
    EXPECT_EQ(3U, p2.dropped_node_count);
    EXPECT_EQ(p0.node_count - p2.node_count, p2.dropped_node_count);

    std::vector<infr_graph_slot> graph_slots(p2.slot_count);
    std::vector<infr_graph_node> graph_nodes(p2.node_count);
    std::vector<std::uint32_t> edge_storage(p2.edge_count);
    infr_blob_graph unopened{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_build_plan(nullptr, &options, graph_slots.data(),
                                                                    p2.slot_count, graph_nodes.data(),
                                                                    p2.node_count, edge_storage.data(),
                                                                    p2.edge_count, nullptr, 0U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_build_plan(&unopened, &options, graph_slots.data(),
                                                                    p2.slot_count, graph_nodes.data(),
                                                                    p2.node_count, edge_storage.data(),
                                                                    p2.edge_count, nullptr, 0U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_build_plan(&blob, &options, nullptr, p2.slot_count,
                                                                    graph_nodes.data(), p2.node_count,
                                                                    edge_storage.data(), p2.edge_count, nullptr,
                                                                    0U));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build_plan(&blob, &options, graph_slots.data(), p2.slot_count - 1U,
                                         graph_nodes.data(), p2.node_count, edge_storage.data(), p2.edge_count,
                                         nullptr, 0U));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build_plan(&blob, &options, graph_slots.data(), p2.slot_count,
                                         graph_nodes.data(), p2.node_count - 1U, edge_storage.data(),
                                         p2.edge_count, nullptr, 0U));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build_plan(&blob, &options, graph_slots.data(), p2.slot_count,
                                         graph_nodes.data(), p2.node_count, edge_storage.data(),
                                         p2.edge_count - 1U, nullptr, 0U));
    infr_plan_options bad_options{};
    bad_options.struct_size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build_plan(&blob, &bad_options, graph_slots.data(), p2.slot_count,
                                         graph_nodes.data(), p2.node_count, edge_storage.data(), p2.edge_count,
                                         nullptr, 0U));
    bad_options = {};
    bad_options.pass_mask = 0x20U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_blob_graph_build_plan(&blob, &bad_options, graph_slots.data(), p2.slot_count,
                                         graph_nodes.data(), p2.node_count, edge_storage.data(), p2.edge_count,
                                         nullptr, 0U));
    ASSERT_EQ(INFR_OK, infr_blob_graph_build_plan(&blob, &options, graph_slots.data(), p2.slot_count,
                                                  graph_nodes.data(), p2.node_count, edge_storage.data(),
                                                  p2.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> workspace_storage(p2.workspace_floor, 0U);
    std::vector<std::uint8_t> state_storage(p2.state_floor, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, graph_slots.data(), p2.slot_count,
                                       graph_nodes.data(), p2.node_count, &workspace, nullptr, &state));
    *static_cast<float*>(infr_graph_slot_data(&graph, 0U)) = 3.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_FLOAT_EQ(3.0F, *static_cast<const float*>(infr_graph_slot_data(&graph, 2U)));
}

TEST(GraphBlobBridge, PlanReportP2FoldsConstantReluWithBudget) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const std::vector<float> values = {-1.5F, 0.0F, -0.0F, 3.25F};
    std::vector<SyntheticSlot> slots = {constant_slot("c", values), runtime_slot("y", 4U)};
    std::vector<SyntheticNode> nodes;
    SyntheticNode relu;
    relu.op = kOpActivation;
    relu.act = kActRelu;
    relu.inputs = {0U};
    relu.outputs = {1U};
    nodes.push_back(relu);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {1U};
    nodes.push_back(out);
    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));

    infr_plan_report p0{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &p0, nullptr));
    EXPECT_EQ(2U, p0.slot_count);
    EXPECT_EQ(2U, p0.node_count);
    EXPECT_EQ(3U, p0.edge_count);
    EXPECT_EQ(16U, p0.state_floor);
    EXPECT_EQ(16U, p0.workspace_floor);
    EXPECT_EQ(0U, p0.dropped_node_count);

    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD);
    infr_plan_report p2{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &p2, nullptr));
    EXPECT_EQ(2U, p2.slot_count);
    EXPECT_EQ(1U, p2.node_count);
    EXPECT_EQ(1U, p2.edge_count);
    EXPECT_EQ(32U, p2.state_floor);
    EXPECT_EQ(0U, p2.workspace_floor);
    EXPECT_EQ(1U, p2.dropped_node_count);

    std::vector<infr_graph_slot> p0_slots(p0.slot_count);
    std::vector<infr_graph_node> p0_nodes(p0.node_count);
    std::vector<std::uint32_t> p0_edges(p0.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&blob, p0_slots.data(), p0.slot_count, p0_nodes.data(), p0.node_count,
                                             p0_edges.data(), p0.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> p0_ws(p0.workspace_floor, 0U);
    std::vector<std::uint8_t> p0_state(p0.state_floor, 0U);
    infr_workspace p0_workspace{};
    infr_state_region p0_state_region{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&p0_workspace, p0_ws.data(), p0_ws.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&p0_state_region, p0_state.data(), p0_state.size()));
    infr_graph p0_graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&p0_graph, INFR_GRAPH_EVAL, p0_slots.data(), p0.slot_count, p0_nodes.data(),
                                       p0.node_count, &p0_workspace, nullptr, &p0_state_region));
    EXPECT_EQ(1, infr_blob_graph_constants(&blob, &p0_graph));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&p0_graph));
    const auto* p0_output = static_cast<const float*>(infr_graph_slot_data(&p0_graph, 1U));
    ASSERT_NE(nullptr, p0_output);
    const std::vector<float> witnessed(p0_output, p0_output + values.size());

    std::vector<infr_graph_slot> p2_slots(p2.slot_count);
    std::vector<infr_graph_node> p2_nodes(p2.node_count);
    std::vector<std::uint32_t> p2_edges(p2.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build_plan(&blob, &options, p2_slots.data(), p2.slot_count, p2_nodes.data(),
                                                  p2.node_count, p2_edges.data(), p2.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> p2_ws(16U, 0U);
    std::vector<std::uint8_t> p2_state(p2.state_floor, 0U);
    infr_workspace p2_workspace{};
    infr_state_region p2_state_region{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&p2_workspace, p2_ws.data(), p2_ws.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&p2_state_region, p2_state.data(), p2_state.size()));
    infr_graph p2_graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&p2_graph, INFR_GRAPH_EVAL, p2_slots.data(), p2.slot_count, p2_nodes.data(),
                                       p2.node_count, &p2_workspace, nullptr, &p2_state_region));
    infr_plan_options bad_options{};
    bad_options.struct_size = 1U;
    EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT),
              infr_blob_graph_constants_plan(&blob, &bad_options, &p2_graph));
    bad_options = {};
    bad_options.version = 2U;
    EXPECT_EQ(static_cast<int32_t>(INFR_ERR_UNSUPPORTED),
              infr_blob_graph_constants_plan(&blob, &bad_options, &p2_graph));
    bad_options = {};
    bad_options.flags = 1U;
    EXPECT_EQ(static_cast<int32_t>(INFR_ERR_UNSUPPORTED),
              infr_blob_graph_constants_plan(&blob, &bad_options, &p2_graph));
    bad_options = {};
    bad_options.pass_mask = 0x20U;
    EXPECT_EQ(static_cast<int32_t>(INFR_ERR_UNSUPPORTED),
              infr_blob_graph_constants_plan(&blob, &bad_options, &p2_graph));
    EXPECT_EQ(2, infr_blob_graph_constants_plan(&blob, &options, &p2_graph));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&p2_graph));
    const auto* p2_output = static_cast<const float*>(infr_graph_slot_data(&p2_graph, 1U));
    ASSERT_NE(nullptr, p2_output);
    ASSERT_EQ(values.size(), witnessed.size());
    EXPECT_EQ(0, std::memcmp(witnessed.data(), p2_output, witnessed.size() * sizeof(float)));

    std::vector<SyntheticSlot> budget_slots;
    budget_slots.push_back(constant_slot("c", values));
    for (std::uint32_t i = 0U; i < 5U; ++i) {
        budget_slots.push_back(runtime_slot(("y" + std::to_string(i)).c_str(), 4U));
    }
    std::vector<SyntheticNode> budget_nodes;
    for (std::uint32_t i = 0U; i < 5U; ++i) {
        SyntheticNode chain_relu;
        chain_relu.op = kOpActivation;
        chain_relu.act = kActRelu;
        chain_relu.inputs = {i};
        chain_relu.outputs = {i + 1U};
        budget_nodes.push_back(chain_relu);
    }
    SyntheticNode budget_out;
    budget_out.op = kOpOutput;
    budget_out.inputs = {5U};
    budget_nodes.push_back(budget_out);
    const auto budget_bytes = make_v4_blob(budget_slots, budget_nodes);
    infr_blob_graph budget_blob{};
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(budget_bytes.data(), static_cast<std::uint32_t>(budget_bytes.size()), &budget_blob));
    infr_plan_report budget_p0{};
    infr_plan_report budget_p2{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&budget_blob, nullptr, &budget_p0, nullptr));
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&budget_blob, &options, &budget_p2, nullptr));
    EXPECT_EQ(budget_p0.slot_count, budget_p2.slot_count);
    EXPECT_EQ(budget_p0.node_count, budget_p2.node_count);
    EXPECT_EQ(budget_p0.edge_count, budget_p2.edge_count);
    EXPECT_EQ(budget_p0.state_floor, budget_p2.state_floor);
    EXPECT_EQ(budget_p0.workspace_floor, budget_p2.workspace_floor);
    EXPECT_EQ(0U, budget_p2.dropped_node_count);

    std::vector<SyntheticSlot> chain_slots = {
        constant_slot("c", values),
        runtime_slot("y1", 4U),
        runtime_slot("y2", 4U),
    };
    std::vector<SyntheticNode> chain_nodes;
    SyntheticNode first_relu;
    first_relu.op = kOpActivation;
    first_relu.act = kActRelu;
    first_relu.inputs = {0U};
    first_relu.outputs = {1U};
    chain_nodes.push_back(first_relu);
    SyntheticNode second_relu = first_relu;
    second_relu.inputs = {1U};
    second_relu.outputs = {2U};
    chain_nodes.push_back(second_relu);
    SyntheticNode chain_out;
    chain_out.op = kOpOutput;
    chain_out.inputs = {2U};
    chain_nodes.push_back(chain_out);
    const auto chain_bytes = make_v4_blob(chain_slots, chain_nodes);
    infr_blob_graph chain_blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(chain_bytes.data(), static_cast<std::uint32_t>(chain_bytes.size()),
                                            &chain_blob));
    infr_plan_report chain_report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&chain_blob, &options, &chain_report, nullptr));
    EXPECT_EQ(3U, chain_report.slot_count);
    EXPECT_EQ(1U, chain_report.node_count);
    EXPECT_EQ(1U, chain_report.edge_count);
    EXPECT_EQ(48U, chain_report.state_floor);
    EXPECT_EQ(0U, chain_report.workspace_floor);
    EXPECT_EQ(2U, chain_report.dropped_node_count);
    std::vector<infr_graph_slot> chain_graph_slots(chain_report.slot_count);
    std::vector<infr_graph_node> chain_graph_nodes(chain_report.node_count);
    std::vector<std::uint32_t> chain_edges(chain_report.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build_plan(&chain_blob, &options, chain_graph_slots.data(),
                                                  chain_report.slot_count, chain_graph_nodes.data(),
                                                  chain_report.node_count, chain_edges.data(), chain_report.edge_count,
                                                  nullptr, 0U));
    std::vector<std::uint8_t> chain_ws(16U, 0U);
    std::vector<std::uint8_t> chain_state(chain_report.state_floor, 0U);
    infr_workspace chain_workspace{};
    infr_state_region chain_state_region{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&chain_workspace, chain_ws.data(), chain_ws.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&chain_state_region, chain_state.data(), chain_state.size()));
    infr_graph chain_graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&chain_graph, INFR_GRAPH_EVAL, chain_graph_slots.data(),
                                       chain_report.slot_count, chain_graph_nodes.data(), chain_report.node_count,
                                       &chain_workspace, nullptr, &chain_state_region));
    EXPECT_EQ(3, infr_blob_graph_constants_plan(&chain_blob, &options, &chain_graph));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&chain_graph));
    const auto* chain_output = static_cast<const float*>(infr_graph_slot_data(&chain_graph, 2U));
    ASSERT_NE(nullptr, chain_output);
    EXPECT_EQ(0, std::memcmp(witnessed.data(), chain_output, witnessed.size() * sizeof(float)));
}

TEST(GraphBlobBridge, PlanBuildDceKeepsLoweringConstantsAligned) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    std::vector<SyntheticSlot> slots = {
        runtime_slot("x", 4U),
        runtime_slot("y", 4U),
        runtime_slot("dead_y", 4U),
    };
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    SyntheticNode dead;
    dead.op = kOpActivation;
    dead.act = kActHardSigmoid;
    dead.inputs = {0U};
    dead.outputs = {2U};
    nodes.push_back(dead);
    SyntheticNode live;
    live.op = kOpActivation;
    live.act = kActHardSigmoid;
    live.inputs = {0U};
    live.outputs = {1U};
    nodes.push_back(live);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {1U};
    nodes.push_back(out);
    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));

    infr_plan_report p0{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &p0, nullptr));
    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P2_DCE_FOLD);
    infr_plan_report p2{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &p2, nullptr));
    EXPECT_LT(p2.slot_count, p0.slot_count);
    EXPECT_LT(p2.node_count, p0.node_count);

    std::vector<infr_graph_slot> p0_slots(p0.slot_count);
    std::vector<infr_graph_node> p0_nodes(p0.node_count);
    std::vector<std::uint32_t> p0_edges(p0.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&blob, p0_slots.data(), p0.slot_count, p0_nodes.data(), p0.node_count,
                                             p0_edges.data(), p0.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> p0_ws(p0.workspace_floor + 64U, 0U);
    std::vector<std::uint8_t> p0_state(p0.state_floor, 0U);
    infr_workspace p0_workspace{};
    infr_state_region p0_state_region{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&p0_workspace, p0_ws.data(), p0_ws.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&p0_state_region, p0_state.data(), p0_state.size()));
    infr_graph p0_graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&p0_graph, INFR_GRAPH_EVAL, p0_slots.data(), p0.slot_count, p0_nodes.data(),
                                       p0.node_count, &p0_workspace, nullptr, &p0_state_region));
    EXPECT_GT(infr_blob_graph_constants(&blob, &p0_graph), 0);
    const float inputs[4] = {-3.0F, 0.0F, 3.0F, 12.0F};
    std::memcpy(infr_graph_slot_data(&p0_graph, 0U), inputs, sizeof(inputs));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&p0_graph));
    const auto* p0_output = static_cast<const float*>(infr_graph_slot_data(&p0_graph, 1U));
    ASSERT_NE(nullptr, p0_output);
    std::array<float, 4> witnessed{};
    std::memcpy(witnessed.data(), p0_output, sizeof(witnessed));

    std::vector<infr_graph_slot> p2_slots(p2.slot_count);
    std::vector<infr_graph_node> p2_nodes(p2.node_count);
    std::vector<std::uint32_t> p2_edges(p2.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build_plan(&blob, &options, p2_slots.data(), p2.slot_count, p2_nodes.data(),
                                                  p2.node_count, p2_edges.data(), p2.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> p2_ws(p2.workspace_floor + 64U, 0U);
    std::vector<std::uint8_t> p2_state(p2.state_floor, 0U);
    infr_workspace p2_workspace{};
    infr_state_region p2_state_region{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&p2_workspace, p2_ws.data(), p2_ws.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&p2_state_region, p2_state.data(), p2_state.size()));
    infr_graph p2_graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&p2_graph, INFR_GRAPH_EVAL, p2_slots.data(), p2.slot_count, p2_nodes.data(),
                                       p2.node_count, &p2_workspace, nullptr, &p2_state_region));
    EXPECT_GT(infr_blob_graph_constants_plan(&blob, &options, &p2_graph), 0);
    std::memcpy(infr_graph_slot_data(&p2_graph, 0U), inputs, sizeof(inputs));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&p2_graph));
    const auto* p2_output = static_cast<const float*>(infr_graph_slot_data(&p2_graph, 1U));
    ASSERT_NE(nullptr, p2_output);
    EXPECT_EQ(0, std::memcmp(witnessed.data(), p2_output, sizeof(witnessed)));
}

TEST(GraphBlobBridge, PlanReportP3RecordsLoweredFusionDecisions) {
    std::vector<SyntheticSlot> slots = {
        runtime_slot("x", 1U),
        runtime_slot("mid", 1U),
        runtime_slot("out", 1U),
    };
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    SyntheticNode relu;
    relu.op = kOpActivation;
    relu.act = kActRelu;
    relu.inputs = {0U};
    relu.outputs = {1U};
    nodes.push_back(relu);
    SyntheticNode tanh_node;
    tanh_node.op = kOpActivation;
    tanh_node.act = kActTanh;
    tanh_node.inputs = {1U};
    tanh_node.outputs = {2U};
    nodes.push_back(tanh_node);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {2U};
    nodes.push_back(out);

    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
    infr_plan_report p0{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &p0, nullptr));
    EXPECT_EQ(4U, p0.node_count);

    infr_plan_decision entries[2]{};
    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P3_FUSE_DECISION);
    options.decision_capacity = 2U;
    infr_plan_report p3{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &p3, entries));
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE) |
                  static_cast<std::uint32_t>(INFR_PLAN_PASS_P3_FUSE_DECISION),
              p3.pass_mask);
    EXPECT_EQ(p0.node_count, p3.node_count);
    EXPECT_EQ(p0.edge_count, p3.edge_count);
    EXPECT_EQ(2U, p3.decision_count);
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_PASS_P3_FUSE_DECISION), entries[0].pass);
    EXPECT_EQ(1U, entries[0].node_index);
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_DECISION_CHOICE_KEEP_LOWERED), entries[0].choice);
    EXPECT_EQ(0U, entries[0].detail);
    EXPECT_EQ(2U, entries[1].node_index);
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_PASS_P3_FUSE_DECISION), entries[1].pass);
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_DECISION_CHOICE_KEEP_LOWERED), entries[1].choice);
    EXPECT_EQ(0U, entries[1].detail);

    infr_plan_decision short_entries[2]{};
    short_entries[1].pass = 0xDEADBEEFU;
    options.decision_capacity = 1U;
    infr_plan_report short_report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &short_report, short_entries));
    EXPECT_EQ(2U, short_report.decision_count);
    EXPECT_EQ(0U, std::memcmp(&short_entries[0], &entries[0], sizeof(entries[0])));
    EXPECT_EQ(0xDEADBEEFU, short_entries[1].pass);

    options.decision_capacity = 0U;
    infr_plan_report null_report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &null_report, nullptr));
    EXPECT_EQ(2U, null_report.decision_count);
}

TEST(GraphBlobBridge, PlanReportP4RecordsVendorDecisionAndKeepsTables) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    std::vector<SyntheticSlot> slots = {
        runtime_slot("x", 4U),
        runtime_slot("y", 4U),
        runtime_slot("t", 4U),
        runtime_slot("out", 4U),
    };
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    nodes.push_back(input_node(1U));
    SyntheticNode add1;
    add1.op = kOpAdd;
    add1.act = kActNone;
    add1.inputs = {0U, 1U};
    add1.outputs = {2U};
    nodes.push_back(add1);
    SyntheticNode add2 = add1;
    add2.inputs = {2U, 0U};
    add2.outputs = {3U};
    nodes.push_back(add2);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {3U};
    nodes.push_back(out);
    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));

    infr_plan_report p0{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &p0, nullptr));

    bool vendor_ok = false;
    std::uint32_t expected_detail = 0U;
    infr_backend_query query{};
    query.struct_size = static_cast<std::uint32_t>(sizeof(query));
    query.op = "add";
    query.dtype = INFR_DTYPE_F32;
    query.quant = INFR_QUANT_NONE;
    query.layout = INFR_BACKEND_LAYOUT_ANY;
    for (std::uint32_t b = 0U; b < infr_backend_descriptor_count(); ++b) {
        const infr_backend_descriptor* backend = infr_backend_descriptor_at(b);
        if ((backend == nullptr) || (backend->tier != INFR_TIER_VENDOR)) {
            continue;
        }
        if (infr_backend_descriptor_query(backend, &query) == INFR_OK) {
            vendor_ok = true;
            expected_detail = backend->uses_threads != 0U ? 1U : 0U;
            break;
        }
    }

    infr_plan_decision entries[4]{};
    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P4_VENDOR);
    options.decision_capacity = 4U;
    infr_plan_report p4{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &p4, entries));
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE) |
                  static_cast<std::uint32_t>(INFR_PLAN_PASS_P4_VENDOR),
              p4.pass_mask);
    EXPECT_EQ(p0.slot_count, p4.slot_count);
    EXPECT_EQ(p0.node_count, p4.node_count);
    EXPECT_EQ(p0.edge_count, p4.edge_count);
    EXPECT_EQ(p0.param_bytes, p4.param_bytes);
    EXPECT_EQ(p0.state_floor, p4.state_floor);
    EXPECT_EQ(p0.workspace_floor, p4.workspace_floor);
    EXPECT_EQ(0U, p4.prepack_bytes);
    EXPECT_EQ(0U, p4.scratch_peak);
    EXPECT_EQ(2U, p4.decision_count);
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_PASS_P4_VENDOR), entries[0].pass);
    EXPECT_EQ(2U, entries[0].node_index);
    EXPECT_EQ(static_cast<std::uint32_t>(vendor_ok ? INFR_PLAN_DECISION_CHOICE_VENDOR
                                                   : INFR_PLAN_DECISION_CHOICE_SCALAR_FALLBACK),
              entries[0].choice);
    EXPECT_EQ(expected_detail, entries[0].detail);
    EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_PASS_P4_VENDOR), entries[1].pass);
    EXPECT_EQ(3U, entries[1].node_index);
    EXPECT_EQ(entries[0].choice, entries[1].choice);

    infr_plan_decision entries_again[4]{};
    infr_plan_report p4_again{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &p4_again, entries_again));
    EXPECT_EQ(0, std::memcmp(entries, entries_again, sizeof(entries)));
    EXPECT_EQ(p4.pass_mask, p4_again.pass_mask);
    EXPECT_EQ(p4.decision_count, p4_again.decision_count);

    infr_plan_decision short_entries[2]{};
    short_entries[1].pass = 0xDEADBEEFU;
    options.decision_capacity = 1U;
    infr_plan_report short_report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &short_report, short_entries));
    EXPECT_EQ(2U, short_report.decision_count);
    EXPECT_EQ(0, std::memcmp(&short_entries[0], &entries[0], sizeof(entries[0])));
    EXPECT_EQ(0xDEADBEEFU, short_entries[1].pass);

    options.decision_capacity = 0U;
    infr_plan_report null_report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &null_report, nullptr));
    EXPECT_EQ(2U, null_report.decision_count);

    options.decision_capacity = 0U;
    std::vector<infr_graph_slot> graph_slots(p4.slot_count);
    std::vector<infr_graph_node> graph_nodes(p4.node_count);
    std::vector<std::uint32_t> edge_storage(p4.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build_plan(&blob, &options, graph_slots.data(), p4.slot_count,
                                                  graph_nodes.data(), p4.node_count, edge_storage.data(),
                                                  p4.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> workspace_storage(p4.workspace_floor, 0U);
    std::vector<std::uint8_t> state_storage(p4.state_floor, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, graph_slots.data(), p4.slot_count,
                                       graph_nodes.data(), p4.node_count, &workspace, nullptr, &state));
    EXPECT_EQ(0, infr_blob_graph_constants_plan(&blob, &options, &graph));
    *static_cast<float*>(infr_graph_slot_data(&graph, 0U)) = 1.0F;
    *static_cast<float*>(infr_graph_slot_data(&graph, 1U)) = 2.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_FLOAT_EQ(4.0F, *static_cast<const float*>(infr_graph_slot_data(&graph, 3U)));
}

TEST(GraphBlobBridge, RuntimeReuseMatchesP1WorkspacePeak) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    std::vector<SyntheticSlot> slots = {
        runtime_slot("x", 1U),
        runtime_slot("y", 1U),
        runtime_slot("z", 1U),
        runtime_slot("w", 1U),
    };
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    SyntheticNode first;
    first.op = kOpActivation;
    first.act = kActRelu;
    first.inputs = {0U};
    first.outputs = {1U};
    nodes.push_back(first);
    SyntheticNode second = first;
    second.inputs = {1U};
    second.outputs = {2U};
    nodes.push_back(second);
    SyntheticNode third = first;
    third.inputs = {0U};
    third.outputs = {3U};
    nodes.push_back(third);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {3U};
    nodes.push_back(out);

    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE);
    infr_plan_report report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));

    std::vector<infr_graph_slot> graph_slots(report.slot_count);
    std::vector<infr_graph_node> graph_nodes(report.node_count);
    std::vector<std::uint32_t> edges(report.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&blob, graph_slots.data(), report.slot_count, graph_nodes.data(),
                                             report.node_count, edges.data(), report.edge_count, nullptr, 0U));

    std::vector<std::uint8_t> workspace_bytes(report.workspace_peak, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init_ex(&graph, INFR_GRAPH_EVAL, graph_slots.data(), report.slot_count,
                                          graph_nodes.data(), report.node_count, &workspace, nullptr, nullptr,
                                          static_cast<std::uint32_t>(INFR_GRAPH_INIT_REUSE_WORKSPACE)));
    EXPECT_EQ(static_cast<std::size_t>(report.workspace_peak), infr_workspace_used(&workspace));
    EXPECT_EQ(infr_graph_slot_data(&graph, 1U), infr_graph_slot_data(&graph, 3U));
    EXPECT_NE(infr_graph_slot_data(&graph, 0U), infr_graph_slot_data(&graph, 1U));
    EXPECT_NE(infr_graph_slot_data(&graph, 1U), infr_graph_slot_data(&graph, 2U));
    *static_cast<float*>(infr_graph_slot_data(&graph, 0U)) = 3.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_FLOAT_EQ(3.0F, *static_cast<const float*>(infr_graph_slot_data(&graph, 3U)));

    std::vector<std::uint8_t> tight_bytes(report.workspace_peak, 0U);
    infr_workspace tight{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&tight, tight_bytes.data(), tight_bytes.size()));
    infr_graph plain{};
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_graph_init(&plain, INFR_GRAPH_EVAL, graph_slots.data(), report.slot_count, graph_nodes.data(),
                              report.node_count, &tight, nullptr, nullptr));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init_ex(&plain, INFR_GRAPH_EVAL, graph_slots.data(), report.slot_count, graph_nodes.data(),
                                 report.node_count, &tight, nullptr, nullptr, 0x80U));
    std::vector<std::uint8_t> activation_bytes(64U, 0U);
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, activation_bytes.data(), activation_bytes.size()));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init_ex(&plain, INFR_GRAPH_GRAD, graph_slots.data(), report.slot_count, graph_nodes.data(),
                                 report.node_count, &tight, &activation, nullptr,
                                 static_cast<std::uint32_t>(INFR_GRAPH_INIT_REUSE_WORKSPACE)));
}

TEST(GraphBlobBridge, RuntimeReuseKeepsOverlappingWorkspaceSlotsDistinct) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    std::vector<SyntheticSlot> slots = {
        runtime_slot("x", 1U),   runtime_slot("y", 1U), runtime_slot("a", 1U),
        runtime_slot("b", 1U),   runtime_slot("out", 1U),
    };
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    nodes.push_back(input_node(1U));
    SyntheticNode relu_x;
    relu_x.op = kOpActivation;
    relu_x.act = kActRelu;
    relu_x.inputs = {0U};
    relu_x.outputs = {2U};
    nodes.push_back(relu_x);
    SyntheticNode relu_y = relu_x;
    relu_y.inputs = {1U};
    relu_y.outputs = {3U};
    nodes.push_back(relu_y);
    SyntheticNode add;
    add.op = kOpAdd;
    add.inputs = {2U, 3U};
    add.outputs = {4U};
    nodes.push_back(add);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {4U};
    nodes.push_back(out);

    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE);
    infr_plan_report report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    EXPECT_EQ(20U, report.workspace_floor);
    EXPECT_EQ(12U, report.workspace_peak);
    EXPECT_EQ(2U, report.reused_slot_count);

    std::vector<infr_graph_slot> graph_slots(report.slot_count);
    std::vector<infr_graph_node> graph_nodes(report.node_count);
    std::vector<std::uint32_t> edges(report.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&blob, graph_slots.data(), report.slot_count, graph_nodes.data(),
                                             report.node_count, edges.data(), report.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> workspace_bytes(report.workspace_peak, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init_ex(&graph, INFR_GRAPH_EVAL, graph_slots.data(), report.slot_count,
                                          graph_nodes.data(), report.node_count, &workspace, nullptr, nullptr,
                                          static_cast<std::uint32_t>(INFR_GRAPH_INIT_REUSE_WORKSPACE)));
    EXPECT_EQ(static_cast<std::size_t>(report.workspace_peak), infr_workspace_used(&workspace));
    const void* x_data = infr_graph_slot_data(&graph, 0U);
    const void* y_data = infr_graph_slot_data(&graph, 1U);
    const void* a_data = infr_graph_slot_data(&graph, 2U);
    const void* b_data = infr_graph_slot_data(&graph, 3U);
    EXPECT_NE(x_data, y_data);
    EXPECT_NE(x_data, a_data);
    EXPECT_NE(y_data, a_data);
    EXPECT_NE(a_data, b_data);
    *static_cast<float*>(infr_graph_slot_data(&graph, 0U)) = 3.0F;
    *static_cast<float*>(infr_graph_slot_data(&graph, 1U)) = 5.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_FLOAT_EQ(8.0F, *static_cast<const float*>(infr_graph_slot_data(&graph, 4U)));
}

TEST(GraphBlobBridge, RuntimeReuseFallsBackBeyondBoundedTracker) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    constexpr std::uint32_t kSlotCount = 97U;
    std::vector<SyntheticSlot> slots;
    slots.reserve(kSlotCount);
    for (std::uint32_t i = 0U; i < kSlotCount; ++i) {
        slots.push_back(runtime_slot(("s" + std::to_string(i)).c_str(), 1U));
    }
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    for (std::uint32_t i = 1U; i < kSlotCount; ++i) {
        SyntheticNode relu;
        relu.op = kOpActivation;
        relu.act = kActRelu;
        relu.inputs = {i - 1U};
        relu.outputs = {i};
        nodes.push_back(relu);
    }
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {kSlotCount - 1U};
    nodes.push_back(out);

    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE);
    infr_plan_report report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    EXPECT_EQ(kSlotCount, report.slot_count);
    EXPECT_EQ(0U, report.reused_slot_count);
    EXPECT_EQ(report.workspace_floor, report.workspace_peak);
    EXPECT_EQ(kSlotCount * 4U, report.workspace_floor);

    std::vector<infr_graph_slot> graph_slots(report.slot_count);
    std::vector<infr_graph_node> graph_nodes(report.node_count);
    std::vector<std::uint32_t> edges(report.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&blob, graph_slots.data(), report.slot_count, graph_nodes.data(),
                                             report.node_count, edges.data(), report.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> workspace_bytes(report.workspace_peak, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init_ex(&graph, INFR_GRAPH_EVAL, graph_slots.data(), report.slot_count,
                                          graph_nodes.data(), report.node_count, &workspace, nullptr, nullptr,
                                          static_cast<std::uint32_t>(INFR_GRAPH_INIT_REUSE_WORKSPACE)));
    EXPECT_EQ(static_cast<std::size_t>(report.workspace_peak), infr_workspace_used(&workspace));
}

TEST(GraphBlobBridge, RuntimeReuseFallsBackBeyondCompactByteBound) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    std::vector<SyntheticSlot> slots = {
        runtime_slot("x", 65536U),
        runtime_slot("y", 65536U),
        runtime_slot("z", 65536U),
        runtime_slot("w", 65536U),
    };
    std::vector<SyntheticNode> nodes;
    nodes.push_back(input_node(0U));
    SyntheticNode first;
    first.op = kOpActivation;
    first.act = kActRelu;
    first.inputs = {0U};
    first.outputs = {1U};
    nodes.push_back(first);
    SyntheticNode second = first;
    second.inputs = {1U};
    second.outputs = {2U};
    nodes.push_back(second);
    SyntheticNode third = first;
    third.inputs = {0U};
    third.outputs = {3U};
    nodes.push_back(third);
    SyntheticNode out;
    out.op = kOpOutput;
    out.inputs = {3U};
    nodes.push_back(out);

    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE);
    infr_plan_report report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    EXPECT_EQ(0U, report.reused_slot_count);
    EXPECT_EQ(report.workspace_floor, report.workspace_peak);
    EXPECT_EQ(4U * 65536U * 4U, report.workspace_floor);

    std::vector<infr_graph_slot> graph_slots(report.slot_count);
    std::vector<infr_graph_node> graph_nodes(report.node_count);
    std::vector<std::uint32_t> edges(report.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&blob, graph_slots.data(), report.slot_count, graph_nodes.data(),
                                             report.node_count, edges.data(), report.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> workspace_bytes(report.workspace_peak, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init_ex(&graph, INFR_GRAPH_EVAL, graph_slots.data(), report.slot_count,
                                          graph_nodes.data(), report.node_count, &workspace, nullptr, nullptr,
                                          static_cast<std::uint32_t>(INFR_GRAPH_INIT_REUSE_WORKSPACE)));
    EXPECT_EQ(static_cast<std::size_t>(report.workspace_peak), infr_workspace_used(&workspace));
}

TEST(GraphBlobBridge, RuntimeReuseFallsBackBeyondCompactNodeBound) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    std::vector<SyntheticSlot> slots = {runtime_slot("a", 1U), runtime_slot("b", 1U)};
    std::vector<SyntheticNode> nodes;
    for (std::uint32_t i = 0U; i < 254U; ++i) {
        nodes.push_back(input_node(0U));
    }
    nodes.push_back(input_node(1U));

    const auto bytes = make_v4_blob(slots, nodes);
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P1_LIVENESS_REUSE);
    infr_plan_report report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    EXPECT_EQ(255U, report.node_count);
    EXPECT_EQ(0U, report.reused_slot_count);
    EXPECT_EQ(report.workspace_floor, report.workspace_peak);

    std::vector<infr_graph_slot> graph_slots(report.slot_count);
    std::vector<infr_graph_node> graph_nodes(report.node_count);
    std::vector<std::uint32_t> edges(report.edge_count);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&blob, graph_slots.data(), report.slot_count, graph_nodes.data(),
                                             report.node_count, edges.data(), report.edge_count, nullptr, 0U));
    std::vector<std::uint8_t> workspace_bytes(report.workspace_peak, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init_ex(&graph, INFR_GRAPH_EVAL, graph_slots.data(), report.slot_count,
                                          graph_nodes.data(), report.node_count, &workspace, nullptr, nullptr,
                                          static_cast<std::uint32_t>(INFR_GRAPH_INIT_REUSE_WORKSPACE)));
    EXPECT_EQ(static_cast<std::size_t>(report.workspace_peak), infr_workspace_used(&workspace));
}
