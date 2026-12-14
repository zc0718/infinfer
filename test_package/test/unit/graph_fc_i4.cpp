// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_fc_i4.cpp
 *
 * @brief [en] The fused four-bit dot as a **graph node**: three operands, one float output, and the
 * group size derived from the two extents rather than carried anywhere.
 * @brief [zh] 作为**图节点**的融合四比特点积：三个操作数、一个 float 输出，组大小由两个范围推出而
 * 不携带在任何地方。
 * @note [en] Why a graph case on top of `kernel_fc_i4.cpp`: that one calls the routine, so it says
 * nothing about the three things the graph layer owns -- that the packed row for column `o` starts
 * `k / 2` bytes in, that the scale slice for it starts `k / group` entries in, and that the group is
 * the quotient of two checked extents. Each of those is a pointer arithmetic a caller would have to
 * get right, and a wrong one still produces a plausible dot product.
 * @note [zh] 为什么在 `kernel_fc_i4.cpp` 之上还要一份图用例：那一份调的是例程，所以它说不出图层拥有
 * 的那三件事——第 `o` 列的打包行从第 `k / 2` 个字节起、它的 scale 切片从第 `k / group` 项起、以及
 * 组大小是两个**已检查**范围的商。三件都是调用方本要自己算对的指针算术，而算错照样给出看起来合理的
 * 点积。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kK = 64U;
constexpr std::uint32_t kN = 4U;
constexpr std::uint32_t kGroup = 32U;
constexpr std::uint32_t kWeightValues = kN * kK;
constexpr std::uint32_t kPackedBytes = kWeightValues / 2U;
constexpr std::uint32_t kScales = kWeightValues / kGroup;

std::vector<std::uint8_t> packed_weights() {
    std::vector<std::uint8_t> bytes(kPackedBytes, 0U);
    for (std::uint32_t i = 0U; i < kWeightValues; ++i) {
        const std::uint8_t nibble = static_cast<std::uint8_t>(i % 16U);
        bytes[i / 2U] = static_cast<std::uint8_t>(bytes[i / 2U] | (nibble << ((i % 2U) * 4U)));
    }
    return bytes;
}

std::vector<float> scales() {
    std::vector<float> out(kScales);
    for (std::uint32_t g = 0U; g < kScales; ++g) {
        out[g] = 0.02F + 0.001F * static_cast<float>(g);
    }
    return out;
}

std::vector<float> activations() {
    std::vector<float> x(kK);
    for (std::uint32_t i = 0U; i < kK; ++i) {
        x[i] = static_cast<float>(static_cast<int>(i % 7U) - 3) * 0.25F;
    }
    return x;
}

/* The reference, written twice on purpose: it unpacks the same bytes and divides the same indices, so
 * a graph that agrees with it agrees about the packing rather than about a shared helper.
 *
 * 参照实现刻意写成两份：它解同一批字节、做同一份除法，于是与它相符的图相符的是**打包本身**，而不是
 * 一个共用的助手。
 */
std::vector<double> reference(const std::vector<std::uint8_t>& packed, const std::vector<float>& scale,
                              const std::vector<float>& x) {
    std::vector<double> y(kN, 0.0);
    for (std::uint32_t o = 0U; o < kN; ++o) {
        double acc = 0.0;
        for (std::uint32_t i = 0U; i < kK; ++i) {
            const std::uint32_t flat = o * kK + i;
            const std::uint32_t shift = (flat & 1U) != 0U ? 4U : 0U;
            const int code = static_cast<int>((packed[flat / 2U] >> shift) & 0x0FU) - 8;
            acc += static_cast<double>(x[i]) * static_cast<double>(code) * static_cast<double>(scale[flat / kGroup]);
        }
        y[o] = acc;
    }
    return y;
}

} // namespace

TEST(GraphFcI4, TheNodeRunsTheFusedDotAndAgreesWithThePacking) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    const std::vector<std::uint8_t> packed = packed_weights();
    const std::vector<float> scale = scales();
    const std::vector<float> x_in = activations();

    infr_shape packed_shape{};
    infr_shape scale_shape{};
    infr_shape x_shape{};
    infr_shape y_shape{};
    const std::uint32_t packed_dims[1] = {kPackedBytes};
    const std::uint32_t scale_dims[1] = {kScales};
    const std::uint32_t x_dims[2] = {1U, kK};
    const std::uint32_t y_dims[2] = {1U, kN};
    ASSERT_EQ(INFR_OK, infr_shape_init(&packed_shape, 1U, packed_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&scale_shape, 1U, scale_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&x_shape, 2U, x_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&y_shape, 2U, y_dims));

    infr_graph_slot slots[4]{};
    slots[0].dtype = INFR_DTYPE_I8;
    slots[0].shape = packed_shape;
    slots[0].elem_count = kPackedBytes;
    /* The record the graph reads to tell "a packed payload" from "a plain int8 one": the mixed-dtype
     * rule refuses an integer boundary operand with no record at all.
     *
     * 图用来区分"打包载荷"与"普通 int8 载荷"的记录：混合精度规则会拒绝一个没有任何记录的整数边界
     * 操作数。 */
    slots[0].quant.kind = INFR_QUANT_PER_GROUP;
    slots[0].quant.channel_count = kGroup;
    slots[1].dtype = INFR_DTYPE_F32;
    slots[1].shape = x_shape;
    slots[1].elem_count = kK;
    slots[1].rows = 1U;
    slots[1].cols = kK;
    slots[2].dtype = INFR_DTYPE_F32;
    slots[2].shape = scale_shape;
    slots[2].elem_count = kScales;
    slots[3].dtype = INFR_DTYPE_F32;
    slots[3].shape = y_shape;
    slots[3].elem_count = kN;
    slots[3].rows = 1U;
    slots[3].cols = kN;

    const std::uint32_t inputs[3] = {0U, 1U, 2U};
    const std::uint32_t outputs[1] = {3U};
    infr_graph_node node{};
    node.op = "fc_i4";
    node.inputs = inputs;
    node.input_count = 3U;
    node.outputs = outputs;
    node.output_count = 1U;

    alignas(8) std::uint8_t workspace_bytes[1024] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr));

    std::memcpy(infr_graph_slot_data(&graph, 0U), packed.data(), packed.size());
    std::memcpy(infr_graph_slot_data(&graph, 1U), x_in.data(), x_in.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), scale.data(), scale.size() * sizeof(float));

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 3U));
    ASSERT_NE(nullptr, y);
    const std::vector<double> expect = reference(packed, scale, x_in);
    for (std::uint32_t o = 0U; o < kN; ++o) {
        EXPECT_NEAR(expect[o], static_cast<double>(y[o]), 1e-5) << "column " << o;
    }
}

TEST(GraphFcI4, TheGraphRefusesAScaleTableThatDoesNotDivideTheWeights) {
    /* A scale per 3 values is not a group this operator can describe: the group size is the quotient
     * of the two extents, and a quotient with a remainder would silently round the last group's
     * boundary.
     *
     * "每 3 个值一个 scale"不是这个算子描述得了的分组：组大小是两个范围的商，带余数的商会把最后一组的
     * 边界悄悄取整。 */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    infr_shape packed_shape{};
    infr_shape scale_shape{};
    infr_shape x_shape{};
    infr_shape y_shape{};
    const std::uint32_t packed_dims[1] = {kPackedBytes};
    const std::uint32_t scale_dims[1] = {7U};
    const std::uint32_t x_dims[2] = {1U, kK};
    const std::uint32_t y_dims[2] = {1U, kN};
    ASSERT_EQ(INFR_OK, infr_shape_init(&packed_shape, 1U, packed_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&scale_shape, 1U, scale_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&x_shape, 2U, x_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&y_shape, 2U, y_dims));

    infr_graph_slot slots[4]{};
    slots[0].dtype = INFR_DTYPE_I8;
    slots[0].shape = packed_shape;
    slots[0].elem_count = kPackedBytes;
    slots[0].quant.kind = INFR_QUANT_PER_GROUP;
    slots[0].quant.channel_count = kGroup;
    slots[1].dtype = INFR_DTYPE_F32;
    slots[1].shape = x_shape;
    slots[1].elem_count = kK;
    slots[1].rows = 1U;
    slots[1].cols = kK;
    slots[2].dtype = INFR_DTYPE_F32;
    slots[2].shape = scale_shape;
    slots[2].elem_count = 7U;
    slots[3].dtype = INFR_DTYPE_F32;
    slots[3].shape = y_shape;
    slots[3].elem_count = kN;
    slots[3].rows = 1U;
    slots[3].cols = kN;

    const std::uint32_t inputs[3] = {0U, 1U, 2U};
    const std::uint32_t outputs[1] = {3U};
    infr_graph_node node{};
    node.op = "fc_i4";
    node.inputs = inputs;
    node.input_count = 3U;
    node.outputs = outputs;
    node.output_count = 1U;

    alignas(8) std::uint8_t workspace_bytes[1024] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr));
}
