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
 * @file graph_i8_d5.cpp
 * @brief [en] INT8 D5 graph cases: three-record arithmetic wiring and quantised activations.
 * @brief [zh] INT8 D5 图用例：三记录算术接线与量化激活。
 * @note [en] The kernel bodies were already exercised by the scalar parity tests. These cases
 *            judge the **graph layer**: that the slot quantisation records reach the three-record
 *            requantising helpers, and that int8 `relu6`/`hard_swish` nodes use the quantised
 *            activation table rather than casting bytes to floats.
 * @note [zh] 内核体已由标量 parity 测试判过；这些用例判的是**图层**：槽的量化记录确实送到三记录
 *           再量化 helper，以及 int8 的 `relu6`/`hard_swish` 节点走量化激活表而不是把字节强转成
 *            float。
 * @since 0.1.0
 */

namespace {

infr_quant per_tensor(float scale, std::int32_t zero_point) {
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = scale;
    quant.zero_point = zero_point;
    return quant;
}

infr_status run_i8_binary(const char *op, const infr_quant &qa, const infr_quant &qb,
                          const infr_quant &qy, const std::vector<std::int8_t> &a,
                          const std::vector<std::int8_t> &b, std::vector<std::int8_t> *out) {
    const std::uint32_t n = static_cast<std::uint32_t>(a.size());
    infr_graph_slot slots[3]{};
    const std::uint32_t dims[1] = {n};
    for (infr_graph_slot &slot : slots) {
        (void)infr_shape_init(&slot.shape, 1U, dims);
        slot.elem_count = n;
        slot.dtype = INFR_DTYPE_I8;
    }
    slots[0].quant = qa;
    slots[1].quant = qb;
    slots[2].quant = qy;
    std::uint32_t inputs[2] = {0U, 1U};
    std::uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    node.op = op;
    node.inputs = inputs;
    node.input_count = 2U;
    node.outputs = outputs;
    node.output_count = 1U;
    std::vector<unsigned char> storage(4096U, 0U);
    infr_workspace workspace{};
    infr_graph graph{};
    infr_status status = infr_workspace_init(&workspace, storage.data(), storage.size());
    if (status != INFR_OK) {
        return status;
    }
    status = infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr,
                             nullptr);
    if (status != INFR_OK) {
        return status;
    }
    void *ain = infr_graph_slot_data(&graph, 0U);
    void *bin = infr_graph_slot_data(&graph, 1U);
    if (ain == nullptr || bin == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    std::memcpy(ain, a.data(), a.size());
    std::memcpy(bin, b.data(), b.size());
    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return status;
    }
    const auto *y = static_cast<const std::int8_t *>(infr_graph_slot_data(&graph, 2U));
    if (y == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out->assign(y, y + n);
    return INFR_OK;
}

infr_status run_i8_activation(const char *op, const infr_quant &q,
                              const std::vector<std::int8_t> &x, std::vector<std::int8_t> *out) {
    const std::uint32_t n = static_cast<std::uint32_t>(x.size());
    infr_graph_slot slots[2]{};
    const std::uint32_t dims[1] = {n};
    for (infr_graph_slot &slot : slots) {
        (void)infr_shape_init(&slot.shape, 1U, dims);
        slot.elem_count = n;
        slot.dtype = INFR_DTYPE_I8;
        slot.quant = q;
    }
    std::uint32_t inputs[1] = {0U};
    std::uint32_t outputs[1] = {1U};
    infr_graph_node node{};
    node.op = op;
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    std::vector<unsigned char> storage(4096U, 0U);
    infr_workspace workspace{};
    infr_graph graph{};
    infr_status status = infr_workspace_init(&workspace, storage.data(), storage.size());
    if (status != INFR_OK) {
        return status;
    }
    status = infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr,
                             nullptr);
    if (status != INFR_OK) {
        return status;
    }
    void *xin = infr_graph_slot_data(&graph, 0U);
    if (xin == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    std::memcpy(xin, x.data(), x.size());
    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return status;
    }
    const auto *y = static_cast<const std::int8_t *>(infr_graph_slot_data(&graph, 1U));
    if (y == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out->assign(y, y + n);
    return INFR_OK;
}

std::int8_t quantize_i8(float value, const infr_quant &q) {
    const float scaled = std::roundf(value / q.scale) + static_cast<float>(q.zero_point);
    if (scaled <= -128.0F) {
        return static_cast<std::int8_t>(-128);
    }
    if (scaled >= 127.0F) {
        return static_cast<std::int8_t>(127);
    }
    return static_cast<std::int8_t>(scaled);
}

} // namespace

TEST(GraphI8Arith, MulRequantisesWithSlotRecords) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_quant qa = per_tensor(0.5F, 0);
    const infr_quant qb = per_tensor(0.25F, 0);
    const infr_quant qy = per_tensor(0.125F, 0);
    const std::vector<std::int8_t> a = {2, -2, 10};
    const std::vector<std::int8_t> b = {4, 4, -4};
    std::vector<std::int8_t> y;
    ASSERT_EQ(INFR_OK, run_i8_binary("mul", qa, qb, qy, a, b, &y));
    const std::vector<std::int8_t> want = {8, -8, -40};
    EXPECT_EQ(want, y);
    /* A shared-record body would have used qy for both inputs and produced 1, -1, -5. */
    EXPECT_NE(1, static_cast<int>(y[0])) << "zero point/scale records were not passed per operand";
}

TEST(GraphI8Arith, AddAndSubRequantiseWithSlotRecords) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_quant qa = per_tensor(0.5F, 0);
    const infr_quant qb = per_tensor(0.25F, 0);
    const infr_quant qy = per_tensor(0.125F, 0);
    const std::vector<std::int8_t> a = {4, -4, 2};
    const std::vector<std::int8_t> b = {4, 4, -2};
    std::vector<std::int8_t> sum;
    std::vector<std::int8_t> difference;
    ASSERT_EQ(INFR_OK, run_i8_binary("add", qa, qb, qy, a, b, &sum));
    ASSERT_EQ(INFR_OK, run_i8_binary("sub", qa, qb, qy, a, b, &difference));
    EXPECT_EQ((std::vector<std::int8_t>{24, -8, 4}), sum);
    EXPECT_EQ((std::vector<std::int8_t>{8, -24, 12}), difference);
}

TEST(GraphI8Arith, AsymmetricZeroPointsSurviveThreeRecordAddSubMulAndSat) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    /* Ratio one for add/sub: each term is scaled by its own record, only the sum clamps. */
    const infr_quant qa = per_tensor(0.25F, -100);
    const infr_quant qb = per_tensor(0.25F, 50);
    const infr_quant qy = per_tensor(0.25F, -10);
    const std::vector<std::int8_t> a = {-128, 100, 0, 10, -100};
    const std::vector<std::int8_t> b = {127, -128, 50, 20, -100};
    std::vector<std::int8_t> sum;
    std::vector<std::int8_t> difference;
    ASSERT_EQ(INFR_OK, run_i8_binary("add", qa, qb, qy, a, b, &sum));
    ASSERT_EQ(INFR_OK, run_i8_binary("sub", qa, qb, qy, a, b, &difference));
    EXPECT_EQ((std::vector<std::int8_t>{39, 12, 90, 70, -128}), sum);
    EXPECT_EQ((std::vector<std::int8_t>{-115, 127, 90, 127, 127}), difference);

    /* Mul ratio = 0.5 * 0.5 / 0.25 = 1, with both input zero points non-zero. */
    const infr_quant ma = per_tensor(0.5F, -20);
    const infr_quant mb = per_tensor(0.5F, 40);
    const infr_quant my = per_tensor(0.25F, -7);
    const std::vector<std::int8_t> left = {127, -128, 0, 5, 10};
    const std::vector<std::int8_t> right = {127, -128, 40, 50, 10};
    std::vector<std::int8_t> product;
    ASSERT_EQ(INFR_OK, run_i8_binary("mul", ma, mb, my, left, right, &product));
    EXPECT_EQ((std::vector<std::int8_t>{127, 127, -7, 127, -128}), product);
}

TEST(GraphI8Activation, Relu6MatchesQuantizedDefinition) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_quant q = per_tensor(0.05F, -100);
    std::vector<std::int8_t> x(256U);
    for (int value = -128; value <= 127; ++value) {
        x[static_cast<std::size_t>(value + 128)] = static_cast<std::int8_t>(value);
    }
    std::vector<std::int8_t> y;
    ASSERT_EQ(INFR_OK, run_i8_activation("relu6", q, x, &y));
    for (std::size_t i = 0U; i < x.size(); ++i) {
        float real = (static_cast<float>(x[i]) - static_cast<float>(q.zero_point)) * q.scale;
        real = real < 0.0F ? 0.0F : (real > 6.0F ? 6.0F : real);
        EXPECT_EQ(static_cast<int>(quantize_i8(real, q)), static_cast<int>(y[i])) << "at q " << static_cast<int>(x[i]);
    }
}

TEST(GraphI8Activation, HardSwishMatchesQuantizedDefinition) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_quant q = per_tensor(0.05F, -100);
    std::vector<std::int8_t> x(256U);
    for (int value = -128; value <= 127; ++value) {
        x[static_cast<std::size_t>(value + 128)] = static_cast<std::int8_t>(value);
    }
    std::vector<std::int8_t> y;
    ASSERT_EQ(INFR_OK, run_i8_activation("hard_swish", q, x, &y));
    for (std::size_t i = 0U; i < x.size(); ++i) {
        const float value = (static_cast<float>(x[i]) - static_cast<float>(q.zero_point)) * q.scale;
        float shifted = value + 3.0F;
        shifted = shifted < 0.0F ? 0.0F : (shifted > 6.0F ? 6.0F : shifted);
        EXPECT_EQ(static_cast<int>(quantize_i8(value * shifted / 6.0F, q)), static_cast<int>(y[i]))
            << "at q " << static_cast<int>(x[i]);
    }
}
