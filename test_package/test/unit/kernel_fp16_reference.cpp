// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] D6 phase-1 FP16 scalar reference cells: f32 arithmetic, RNE binary16 storage.
 * @brief [zh] D6 phase-1 FP16 标量参考格：f32 算术、RNE binary16 存储。
 * @note [en] Every expected value is computed the same way the contract says: convert inputs to
 *            f32, do the arithmetic in f32, then round once with `infr_f16_from_f32()`. The tests
 *            also pin the `uint16_t` storage width through graph dispatch so a byte-width mistake
 *            cannot hide behind a kernel-only check.
 * @note [zh] 每个期望值都按契约算：输入转 f32、在 f32 中运算、再用 `infr_f16_from_f32()` 舍一次。
 *            用例同时通过图分派钉住 `uint16_t` 存储宽度，避免字节宽度错误只在核内测试里看不见。
 * @since 0.1.0
 */

namespace {

const infr_kernel_desc* fp16_cell(const char *name) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    return infr_kernel_find(name, INFR_DTYPE_F16, INFR_QUANT_NONE, INFR_TIER_SCALAR);
}

uint16_t from_f32(float value) { return infr_f16_from_f32(value); }
float to_f32(uint16_t bits) { return infr_f16_to_f32(bits); }

std::vector<uint16_t> bits_of(const std::vector<float> &values) {
    std::vector<uint16_t> out;
    out.reserve(values.size());
    for (float value : values) {
        out.push_back(from_f32(value));
    }
    return out;
}

} // namespace

TEST(KernelFp16Reference, UnaryCellsMatchF32Oracle) {
    struct Case {
        const char *name;
        std::vector<float> input;
        float (*apply)(float);
    };
    const Case cases[] = {
        {"relu", {-3.0F, -0.0F, 0.5F, 3.0F, 128.0F},
         [](float x) { return x > 0.0F ? x : 0.0F; }},
        {"exp", {-5.0F, 0.0F, 1.0F, 8.0F}, [](float x) { return std::exp(x); }},
        {"rsqrt", {0.25F, 1.0F, 4.0F, 16.0F}, [](float x) { return 1.0F / std::sqrt(x); }},
        {"sigmoid", {-6.0F, -1.0F, 0.0F, 1.0F, 6.0F},
         [](float x) { return 1.0F / (1.0F + std::exp(-x)); }},
        {"tanh", {-3.0F, -0.5F, 0.0F, 0.5F, 3.0F}, [](float x) { return std::tanh(x); }},
    };
    for (const Case &item : cases) {
        const infr_kernel_desc *cell = fp16_cell(item.name);
        ASSERT_NE(nullptr, cell) << item.name << " fp16/none/scalar is not registered";
        ASSERT_NE(nullptr, cell->fn);
        const std::vector<uint16_t> input = bits_of(item.input);
        std::vector<uint16_t> output(input.size(), 0U);
        const void *inputs[1] = {input.data()};
        void *outputs[1] = {output.data()};
        ASSERT_EQ(INFR_OK, cell->fn(inputs, outputs, static_cast<uint32_t>(input.size()), nullptr));
        for (std::size_t i = 0U; i < input.size(); ++i) {
            const float expected = item.apply(to_f32(input[i]));
            EXPECT_EQ(static_cast<unsigned>(from_f32(expected)), static_cast<unsigned>(output[i]))
                << item.name << " element " << i;
        }
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, cell->fn(nullptr, outputs, 1U, nullptr));
    }
}

TEST(KernelFp16Reference, ElementwiseBinaryCellsMatchF32Oracle) {
    const std::vector<uint16_t> a =
        bits_of({2.0F, -3.0F, 0.5F, 1.25F, -0.0F, 8.0F, 0.125F});
    const std::vector<uint16_t> b =
        bits_of({0.5F, 2.0F, -1.0F, 0.25F, 1.0F, -2.0F, 8.0F});
    struct Case {
        const char *name;
        float (*apply)(float, float);
    };
    const Case cases[] = {
        {"add", [](float x, float z) { return x + z; }},
        {"sub", [](float x, float z) { return x - z; }},
        {"mul", [](float x, float z) { return x * z; }},
        {"div", [](float x, float z) { return x / z; }},
        {"maximum", [](float x, float z) { return (x >= z) ? x : z; }},
        {"minimum", [](float x, float z) { return (x <= z) ? x : z; }},
    };
    for (const Case &item : cases) {
        const infr_kernel_desc *cell = fp16_cell(item.name);
        ASSERT_NE(nullptr, cell) << item.name << " fp16/none/scalar is not registered";
        std::vector<uint16_t> output(a.size(), 0U);
        const void *inputs[2] = {a.data(), b.data()};
        void *outputs[1] = {output.data()};
        ASSERT_EQ(INFR_OK, cell->fn(inputs, outputs, static_cast<uint32_t>(a.size()), nullptr));
        for (std::size_t i = 0U; i < a.size(); ++i) {
            const float expected = item.apply(to_f32(a[i]), to_f32(b[i]));
            EXPECT_EQ(static_cast<unsigned>(from_f32(expected)), static_cast<unsigned>(output[i]))
                << item.name << " element " << i;
        }
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, cell->fn(nullptr, outputs, 1U, nullptr));
    }

    const infr_kernel_desc *maximum = fp16_cell("maximum");
    const infr_kernel_desc *minimum = fp16_cell("minimum");
    ASSERT_NE(nullptr, maximum);
    ASSERT_NE(nullptr, minimum);
    const uint16_t nan_bits = static_cast<uint16_t>(0x7E01U);
    const uint16_t tie = from_f32(2.0F);
    const uint16_t pair_a[2] = {nan_bits, tie};
    const uint16_t pair_b[2] = {tie, nan_bits};
    uint16_t out_max[2] = {};
    uint16_t out_min[2] = {};
    const void *max_in[2] = {pair_a, pair_b};
    void *max_out[1] = {out_max};
    void *min_out[1] = {out_min};
    ASSERT_EQ(INFR_OK, maximum->fn(max_in, max_out, 2U, nullptr));
    ASSERT_EQ(INFR_OK, minimum->fn(max_in, min_out, 2U, nullptr));
    EXPECT_TRUE(std::isnan(to_f32(out_max[0])));
    EXPECT_TRUE(std::isnan(to_f32(out_max[1])));
    EXPECT_TRUE(std::isnan(to_f32(out_min[0])));
    EXPECT_TRUE(std::isnan(to_f32(out_min[1])));
}

TEST(KernelFp16Reference, ParameterizedAndCopyCellsMatchF32Oracle) {
    const infr_kernel_desc *copy = fp16_cell("copy");
    const infr_kernel_desc *scale = fp16_cell("scale");
    const infr_kernel_desc *shift = fp16_cell("shift");
    const infr_kernel_desc *leaky = fp16_cell("leaky_relu");
    ASSERT_NE(nullptr, copy);
    ASSERT_NE(nullptr, scale);
    ASSERT_NE(nullptr, shift);
    ASSERT_NE(nullptr, leaky);

    const uint16_t raw[] = {0x0000U, 0x8000U, 0x0001U, 0x03FFU, 0x7C00U, 0xFC00U, 0x7E01U, 0x3C00U};
    uint16_t copied[8] = {};
    const void *copy_in[1] = {raw};
    void *copy_out[1] = {copied};
    ASSERT_EQ(INFR_OK, copy->fn(copy_in, copy_out, 8U, nullptr));
    EXPECT_EQ(0, std::memcmp(raw, copied, sizeof(raw)));

    const std::vector<uint16_t> input =
        bits_of({-3.0F, -0.5F, 0.0F, 0.25F, 2.0F, 7.0F});
    const uint16_t parameter = from_f32(0.125F);
    std::vector<uint16_t> scaled(input.size(), 0U);
    std::vector<uint16_t> shifted(input.size(), 0U);
    std::vector<uint16_t> leaked(input.size(), 0U);
    const void *scale_in[2] = {input.data(), &parameter};
    const void *shift_in[2] = {input.data(), &parameter};
    const void *leaky_in[2] = {input.data(), &parameter};
    void *scale_out[1] = {scaled.data()};
    void *shift_out[1] = {shifted.data()};
    void *leaky_out[1] = {leaked.data()};
    ASSERT_EQ(INFR_OK, scale->fn(scale_in, scale_out, static_cast<uint32_t>(input.size()), nullptr));
    ASSERT_EQ(INFR_OK, shift->fn(shift_in, shift_out, static_cast<uint32_t>(input.size()), nullptr));
    ASSERT_EQ(INFR_OK, leaky->fn(leaky_in, leaky_out, static_cast<uint32_t>(input.size()), nullptr));
    const float parameter_value = to_f32(parameter);
    for (std::size_t i = 0U; i < input.size(); ++i) {
        const float value = to_f32(input[i]);
        EXPECT_EQ(static_cast<unsigned>(from_f32(value * parameter_value)),
                  static_cast<unsigned>(scaled[i]));
        EXPECT_EQ(static_cast<unsigned>(from_f32(value + parameter_value)),
                  static_cast<unsigned>(shifted[i]));
        const float expected_leaky = value >= 0.0F ? value : parameter_value * value;
        EXPECT_EQ(static_cast<unsigned>(from_f32(expected_leaky)),
                  static_cast<unsigned>(leaked[i]));
    }
}

TEST(KernelFp16Reference, ReductionCellsMatchF32Oracle) {
    const infr_kernel_desc *sum = fp16_cell("sum");
    const infr_kernel_desc *max = fp16_cell("max");
    ASSERT_NE(nullptr, sum);
    ASSERT_NE(nullptr, max);
    const std::vector<uint16_t> input =
        bits_of({1.5F, -0.25F, 3.0F, 0.125F, -2.0F});

    uint16_t sum_out = 0U;
    const void *sum_in[1] = {input.data()};
    void *sum_outputs[1] = {&sum_out};
    ASSERT_EQ(INFR_OK, sum->fn(sum_in, sum_outputs, static_cast<uint32_t>(input.size()), nullptr));
    float acc = 0.0F;
    for (uint16_t bits : input) {
        acc += to_f32(bits);
    }
    EXPECT_EQ(static_cast<unsigned>(from_f32(acc)), static_cast<unsigned>(sum_out));

    uint16_t max_out = 0U;
    const void *max_in[1] = {input.data()};
    void *max_outputs[1] = {&max_out};
    ASSERT_EQ(INFR_OK, max->fn(max_in, max_outputs, static_cast<uint32_t>(input.size()), nullptr));
    float best = to_f32(input[0]);
    for (std::size_t i = 1U; i < input.size(); ++i) {
        const float value = to_f32(input[i]);
        if (value > best) {
            best = value;
        }
    }
    EXPECT_EQ(static_cast<unsigned>(from_f32(best)), static_cast<unsigned>(max_out));

    uint16_t zero_sum = 1U;
    void *zero_out[1] = {&zero_sum};
    ASSERT_EQ(INFR_OK, sum->fn(sum_in, zero_out, 0U, nullptr));
    EXPECT_EQ(0U, zero_sum);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, max->fn(max_in, max_outputs, 0U, nullptr));
}

TEST(KernelFp16Reference, FcAndDwconvCellsMatchF32Oracle) {
    const infr_kernel_desc *fc = fp16_cell("fc");
    const infr_kernel_desc *dwconv = fp16_cell("dwconv3x3");
    ASSERT_NE(nullptr, fc);
    ASSERT_NE(nullptr, dwconv);

    const std::vector<uint16_t> x = bits_of({1.0F, 2.0F, 3.0F});
    const std::vector<uint16_t> weights =
        bits_of({0.5F, -1.0F, 2.0F, 3.0F, 1.0F, -0.5F});
    uint16_t fc_out[2] = {};
    infr_quant quant{};
    quant.kind = INFR_QUANT_NONE;
    quant.channel_count = 2U;
    const void *fc_in[2] = {x.data(), weights.data()};
    void *fc_outputs[1] = {fc_out};
    ASSERT_EQ(INFR_OK, fc->fn(fc_in, fc_outputs, 3U, &quant));
    for (std::uint32_t row = 0U; row < 2U; ++row) {
        float acc = 0.0F;
        for (std::uint32_t k = 0U; k < 3U; ++k) {
            acc += to_f32(x[k]) * to_f32(weights[row * 3U + k]);
        }
        EXPECT_EQ(static_cast<unsigned>(from_f32(acc)), static_cast<unsigned>(fc_out[row]));
    }

    const std::vector<float> window_f = {1.0F, 2.0F, -1.0F, 0.5F, 3.0F, 0.0F, 2.0F, -2.0F, 1.0F,
                                         0.25F, -1.0F, 2.0F, 1.5F, -0.5F, 3.0F, 0.0F, 1.0F, -2.0F};
    const std::vector<float> kernel_f = {0.5F, 1.0F, -0.5F, 2.0F, 0.25F, 1.0F, -1.0F, 1.5F, 0.75F,
                                         1.0F, -2.0F, 0.5F, 0.25F, -0.75F, 2.0F, 1.25F, 0.5F, -1.0F};
    const std::vector<uint16_t> window = bits_of(window_f);
    const std::vector<uint16_t> kernel = bits_of(kernel_f);
    uint16_t conv_out[2] = {};
    const void *dw_in[2] = {window.data(), kernel.data()};
    void *dw_outputs[1] = {conv_out};
    ASSERT_EQ(INFR_OK, dwconv->fn(dw_in, dw_outputs, 2U, nullptr));
    for (std::uint32_t r = 0U; r < 2U; ++r) {
        float acc = 0.0F;
        for (std::uint32_t j = 0U; j < 9U; ++j) {
            acc += to_f32(window[r * 9U + j]) * to_f32(kernel[r * 9U + j]);
        }
        EXPECT_EQ(static_cast<unsigned>(from_f32(acc)), static_cast<unsigned>(conv_out[r]));
    }
}

TEST(KernelFp16Reference, GraphDispatchesFp16ElementwiseAndFc) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    {
        const std::uint32_t dims[1] = {3U};
        infr_graph_slot slots[4]{};
        for (infr_graph_slot &slot : slots) {
            ASSERT_EQ(INFR_OK, infr_shape_init(&slot.shape, 1U, dims));
            slot.dtype = INFR_DTYPE_F16;
            slot.elem_count = 3U;
        }
        std::uint32_t add_inputs[2] = {0U, 1U};
        std::uint32_t add_outputs[1] = {2U};
        std::uint32_t relu_inputs[1] = {2U};
        std::uint32_t relu_outputs[1] = {3U};
        infr_graph_node nodes[2]{};
        nodes[0].op = "add";
        nodes[0].inputs = add_inputs;
        nodes[0].input_count = 2U;
        nodes[0].outputs = add_outputs;
        nodes[0].output_count = 1U;
        nodes[1].op = "relu";
        nodes[1].inputs = relu_inputs;
        nodes[1].input_count = 1U;
        nodes[1].outputs = relu_outputs;
        nodes[1].output_count = 1U;
        std::vector<std::uint8_t> storage(4096U, 0U);
        infr_workspace workspace{};
        infr_graph graph{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
        ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, nodes, 2U, &workspace,
                                           nullptr, nullptr));
        const std::vector<uint16_t> a = bits_of({1.5F, -2.0F, 0.25F});
        const std::vector<uint16_t> b = bits_of({2.0F, -1.0F, 0.5F});
        auto *slot_a = static_cast<uint16_t *>(infr_graph_slot_data(&graph, 0U));
        auto *slot_b = static_cast<uint16_t *>(infr_graph_slot_data(&graph, 1U));
        std::memcpy(slot_a, a.data(), sizeof(uint16_t) * a.size());
        std::memcpy(slot_b, b.data(), sizeof(uint16_t) * b.size());
        ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
        const auto *out = static_cast<const uint16_t *>(infr_graph_slot_data(&graph, 3U));
        for (std::size_t i = 0U; i < a.size(); ++i) {
            const uint16_t summed = from_f32(to_f32(a[i]) + to_f32(b[i]));
            const float value = to_f32(summed);
            const uint16_t expected = from_f32(value > 0.0F ? value : 0.0F);
            EXPECT_EQ(static_cast<unsigned>(expected), static_cast<unsigned>(out[i]));
        }
    }
    {
        const std::uint32_t x_dims[2] = {1U, 3U};
        const std::uint32_t w_dims[2] = {2U, 3U};
        const std::uint32_t y_dims[2] = {1U, 2U};
        infr_graph_slot slots[3]{};
        ASSERT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 2U, x_dims));
        ASSERT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 2U, w_dims));
        ASSERT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 2U, y_dims));
        slots[0].dtype = INFR_DTYPE_F16;
        slots[0].elem_count = 3U;
        slots[0].rows = 1U;
        slots[0].cols = 3U;
        slots[1].dtype = INFR_DTYPE_F16;
        slots[1].elem_count = 6U;
        slots[1].rows = 2U;
        slots[1].cols = 3U;
        slots[2].dtype = INFR_DTYPE_F16;
        slots[2].elem_count = 2U;
        slots[2].rows = 1U;
        slots[2].cols = 2U;
        std::uint32_t inputs[2] = {0U, 1U};
        std::uint32_t outputs[1] = {2U};
        infr_graph_node node{};
        node.op = "fc";
        node.inputs = inputs;
        node.input_count = 2U;
        node.outputs = outputs;
        node.output_count = 1U;
        std::vector<std::uint8_t> storage(4096U, 0U);
        infr_workspace workspace{};
        infr_graph graph{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
        ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace,
                                           nullptr, nullptr));
        const std::vector<uint16_t> x = bits_of({1.0F, 2.0F, 3.0F});
        const std::vector<uint16_t> w = bits_of({0.5F, -1.0F, 2.0F, 3.0F, 1.0F, -0.5F});
        std::memcpy(infr_graph_slot_data(&graph, 0U), x.data(), sizeof(uint16_t) * x.size());
        std::memcpy(infr_graph_slot_data(&graph, 1U), w.data(), sizeof(uint16_t) * w.size());
        ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
        const auto *out = static_cast<const uint16_t *>(infr_graph_slot_data(&graph, 2U));
        for (std::uint32_t row = 0U; row < 2U; ++row) {
            float acc = 0.0F;
            for (std::uint32_t k = 0U; k < 3U; ++k) {
                acc += to_f32(x[k]) * to_f32(w[row * 3U + k]);
            }
            EXPECT_EQ(static_cast<unsigned>(from_f32(acc)), static_cast<unsigned>(out[row]));
        }
    }
}
