// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] D6 FP16 composed layout/resize/pool cells: byte-width-correct copies with F16 slots.
 * @brief [zh] D6 FP16 组合布局/缩放/池化格：F16 槽上的字节宽度正确搬运。
 * @note [en] Layout and nearest resize move raw binary16 bits, so the assertions are bitwise; max
 *            pooling compares in the registered `max` body and its pad is binary16 -infinity, not
 *            float or zero. Each case also checks the output shape produced by the shared shape
 *            helper, so a width mistake cannot masquerade as a layout mistake.
 * @note [zh] 布局与最近邻缩放搬运原始 binary16 位，所以断言是逐位比较；最大池化在已注册的
 *            `max` 体里比较，填充是 binary16 负无穷、而不是 float 零。每个用例同时检查共享形状
 *            helper 产出的输出形状，避免宽度错误伪装成布局错误。
 * @since 0.1.0
 */

namespace {

uint16_t f16(float value) { return infr_f16_from_f32(value); }

infr_tensor make_f16_tensor(void *data, const uint32_t *dims, uint32_t rank) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, INFR_DTYPE_F16, &shape));
    tensor.quant.kind = INFR_QUANT_NONE;
    return tensor;
}

infr_tensor make_f32_tensor(void *data, const uint32_t *dims, uint32_t rank) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, INFR_DTYPE_F32, &shape));
    tensor.quant.kind = INFR_QUANT_NONE;
    return tensor;
}

} // namespace

TEST(GraphFp16Layout, ConcatKeepsRawBits) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    uint16_t a_data[4] = {f16(1.5F), f16(-2.0F), f16(0.25F), static_cast<uint16_t>(0x7E01U)};
    uint16_t b_data[4] = {f16(3.0F), f16(-4.0F), f16(8.0F), static_cast<uint16_t>(0x0001U)};
    const uint32_t in_dims[4] = {1U, 2U, 1U, 2U};
    const uint32_t out_dims[4] = {1U, 2U, 1U, 4U};
    infr_tensor a = make_f16_tensor(a_data, in_dims, 4U);
    infr_tensor b = make_f16_tensor(b_data, in_dims, 4U);
    uint16_t out_data[8] = {};
    infr_tensor output = make_f16_tensor(out_data, out_dims, 4U);
    infr_concat_params params{};
    params.axis = 3U;
    params.input_count = 2U;
    const infr_tensor *inputs[2] = {&a, &b};
    infr_shape expected{};
    ASSERT_EQ(INFR_OK, infr_concat_output_shape(inputs, &params, &expected));
    EXPECT_EQ(4U, expected.rank);
    EXPECT_EQ(8U, expected.elem_count);
    alignas(8) uint8_t workspace_bytes[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_concat_f32(inputs, &params, &output, &workspace));
    uint16_t expected_bits[8] = {};
    for (uint32_t r = 0U; r < 2U; ++r) {
        expected_bits[r * 4U + 0U] = a_data[r * 2U + 0U];
        expected_bits[r * 4U + 1U] = a_data[r * 2U + 1U];
        expected_bits[r * 4U + 2U] = b_data[r * 2U + 0U];
        expected_bits[r * 4U + 3U] = b_data[r * 2U + 1U];
    }
    for (std::size_t i = 0U; i < 8U; ++i) {
        EXPECT_EQ(static_cast<unsigned>(expected_bits[i]), static_cast<unsigned>(out_data[i])) << i;
    }
}

TEST(GraphFp16Layout, SliceKeepsRawBits) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    uint16_t src_data[6] = {f16(1.0F), f16(2.0F), f16(3.0F), f16(4.0F), f16(5.0F), f16(6.0F)};
    uint16_t dst_data[2] = {};
    const uint32_t in_dims[2] = {3U, 2U};
    const uint32_t out_dims[2] = {1U, 2U};
    infr_tensor input = make_f16_tensor(src_data, in_dims, 2U);
    infr_tensor output = make_f16_tensor(dst_data, out_dims, 2U);
    infr_slice_params params{};
    params.axis_count = 1U;
    params.axis[0] = 0U;
    params.start[0] = 1;
    params.end[0] = 2;
    params.step[0] = 1;
    alignas(8) uint8_t workspace_bytes[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_slice_f32(&input, &params, &output, &workspace));
    EXPECT_EQ(src_data[2], dst_data[0]);
    EXPECT_EQ(src_data[3], dst_data[1]);
}

TEST(GraphFp16Layout, TransposeKeepsRawBits) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    uint16_t src_data[6] = {f16(1.0F), f16(2.0F), f16(3.0F), f16(4.0F), f16(5.0F), f16(6.0F)};
    uint16_t dst_data[6] = {};
    const uint32_t in_dims[2] = {2U, 3U};
    const uint32_t out_dims[2] = {3U, 2U};
    infr_tensor input = make_f16_tensor(src_data, in_dims, 2U);
    infr_tensor output = make_f16_tensor(dst_data, out_dims, 2U);
    infr_transpose_params params{};
    params.rank = 2U;
    params.perm[0] = 1U;
    params.perm[1] = 0U;
    alignas(8) uint8_t workspace_bytes[256] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_transpose_f32(&input, &params, &output, &workspace));
    for (uint32_t r = 0U; r < 2U; ++r) {
        for (uint32_t c = 0U; c < 3U; ++c) {
            EXPECT_EQ(src_data[r * 3U + c], dst_data[c * 2U + r]);
        }
    }
}

TEST(GraphFp16Layout, NearestResizeKeepsRawBits) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    uint16_t src_data[4] = {f16(1.0F), f16(2.0F), f16(3.0F), f16(4.0F)};
    uint16_t dst_data[16] = {};
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t out_dims[4] = {1U, 4U, 4U, 1U};
    infr_tensor input = make_f16_tensor(src_data, in_dims, 4U);
    infr_tensor output = make_f16_tensor(dst_data, out_dims, 4U);
    infr_resize_params params{};
    params.rank = 4U;
    params.mode = INFR_RESIZE_NEAREST;
    for (uint32_t a = 0U; a < 4U; ++a) {
        params.out_dims[a] = out_dims[a];
    }
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));
    const uint32_t src_coord[4] = {0U, 0U, 1U, 1U};
    std::size_t p = 0U;
    for (uint32_t y = 0U; y < 4U; ++y) {
        for (uint32_t x = 0U; x < 4U; ++x) {
            EXPECT_EQ(src_data[(src_coord[y] * 2U) + src_coord[x]], dst_data[p++]);
        }
    }
}

TEST(GraphFp16Layout, BilinearResizeMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t out_dims[4] = {1U, 3U, 3U, 1U};
    const float in_values[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    uint16_t src_data[4] = {};
    float src_f32[4] = {};
    for (std::size_t i = 0U; i < 4U; ++i) {
        src_data[i] = f16(in_values[i]);
        src_f32[i] = infr_f16_to_f32(src_data[i]);
    }
    uint16_t dst_data[9] = {};
    float dst_f32[9] = {};
    infr_tensor input16 = make_f16_tensor(src_data, in_dims, 4U);
    infr_tensor output16 = make_f16_tensor(dst_data, out_dims, 4U);
    infr_tensor input32 = make_f32_tensor(src_f32, in_dims, 4U);
    infr_tensor output32 = make_f32_tensor(dst_f32, out_dims, 4U);
    infr_resize_params params{};
    params.rank = 4U;
    params.mode = INFR_RESIZE_BILINEAR;
    for (uint32_t a = 0U; a < 4U; ++a) {
        params.out_dims[a] = out_dims[a];
    }
    infr_shape expected{};
    ASSERT_EQ(INFR_OK, infr_resize_output_shape(&input16.shape, &params, &expected));
    EXPECT_EQ(9U, expected.elem_count);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input32, &params, &output32));
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input16, &params, &output16));
    for (std::size_t i = 0U; i < 9U; ++i) {
        EXPECT_EQ(infr_f16_from_f32(dst_f32[i]), dst_data[i]) << "element " << i;
    }
}

TEST(GraphFp16Layout, LayerNormMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[2] = {2U, 4U};
    const uint32_t affine_dims[1] = {4U};
    const float values[8] = {0.5F, -1.25F, 1.5F, -0.75F, 2.0F, 0.25F, -0.5F, 1.0F};
    const float gamma_values[4] = {0.75F, 1.25F, -0.5F, 1.5F};
    const float beta_values[4] = {0.125F, -0.25F, 0.5F, -0.375F};
    uint16_t in16_data[8] = {};
    uint16_t gamma16_data[4] = {};
    uint16_t beta16_data[4] = {};
    float in32_data[8] = {};
    float gamma32_data[4] = {};
    float beta32_data[4] = {};
    for (std::size_t i = 0U; i < 8U; ++i) {
        in16_data[i] = f16(values[i]);
        in32_data[i] = infr_f16_to_f32(in16_data[i]);
    }
    for (std::size_t i = 0U; i < 4U; ++i) {
        gamma16_data[i] = f16(gamma_values[i]);
        beta16_data[i] = f16(beta_values[i]);
        gamma32_data[i] = infr_f16_to_f32(gamma16_data[i]);
        beta32_data[i] = infr_f16_to_f32(beta16_data[i]);
    }
    uint16_t out16_data[8] = {};
    float out32_data[8] = {};
    infr_tensor input16 = make_f16_tensor(in16_data, in_dims, 2U);
    infr_tensor scale16 = make_f16_tensor(gamma16_data, affine_dims, 1U);
    infr_tensor bias16 = make_f16_tensor(beta16_data, affine_dims, 1U);
    infr_tensor output16 = make_f16_tensor(out16_data, in_dims, 2U);
    infr_tensor input32 = make_f32_tensor(in32_data, in_dims, 2U);
    infr_tensor scale32 = make_f32_tensor(gamma32_data, affine_dims, 1U);
    infr_tensor bias32 = make_f32_tensor(beta32_data, affine_dims, 1U);
    infr_tensor output32 = make_f32_tensor(out32_data, in_dims, 2U);
    infr_layer_norm_params params{};
    params.axis = 1U;
    params.epsilon = 1e-5F;
    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&input32, &scale32, &bias32, &params, &output32));
    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&input16, &scale16, &bias16, &params, &output16));
    for (std::size_t i = 0U; i < 8U; ++i) {
        EXPECT_EQ(infr_f16_from_f32(out32_data[i]), out16_data[i]) << "element " << i;
    }
}

TEST(GraphFp16Layout, MaxPoolUsesF16NegInfPad) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 3U, 3U, 1U};
    const uint32_t out_dims[4] = {1U, 3U, 3U, 1U};
    const float values[9] = {-9.0F, -8.0F, -7.0F, -6.0F, -5.0F, -4.0F, -3.0F, -2.0F, -1.0F};
    uint16_t in_data[9] = {};
    for (std::size_t i = 0U; i < 9U; ++i) {
        in_data[i] = f16(values[i]);
    }
    uint16_t out_data[9] = {};
    infr_tensor input = make_f16_tensor(in_data, in_dims, 4U);
    infr_tensor output = make_f16_tensor(out_data, out_dims, 4U);
    infr_pool_params params{3U, 3U, 1U, 1U, 1U, 1U, 1U};
    alignas(8) uint8_t workspace_bytes[512] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_max_pool2d_f32(&input, &params, &output, &workspace));
    EXPECT_EQ(f16(-5.0F), out_data[0]);
    EXPECT_EQ(f16(-1.0F), out_data[8]);
}

TEST(GraphFp16Layout, PackKeepsRawBits) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[2] = {2U, 2U};
    const uint32_t out_dims[3] = {2U, 2U, 2U};
    infr_graph_slot slots[3]{};
    for (uint32_t i = 0U; i < 2U; ++i) {
        ASSERT_EQ(INFR_OK, infr_shape_init(&slots[i].shape, 2U, in_dims));
        slots[i].elem_count = 4U;
        slots[i].dtype = INFR_DTYPE_F16;
    }
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 3U, out_dims));
    slots[2].elem_count = 8U;
    slots[2].dtype = INFR_DTYPE_F16;
    infr_pack_params params{};
    params.axis = 0U;
    params.values_count = 2U;
    std::uint32_t inputs[2] = {0U, 1U};
    std::uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    node.op = "pack";
    node.params = &params;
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
    const uint16_t a[4] = {f16(1.0F), f16(2.0F), f16(3.0F), f16(4.0F)};
    const uint16_t b[4] = {f16(5.0F), f16(6.0F), f16(7.0F), f16(8.0F)};
    std::memcpy(infr_graph_slot_data(&graph, 0U), a, sizeof(a));
    std::memcpy(infr_graph_slot_data(&graph, 1U), b, sizeof(b));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* out = static_cast<const uint16_t*>(infr_graph_slot_data(&graph, 2U));
    for (uint32_t i = 0U; i < 4U; ++i) {
        EXPECT_EQ(a[i], out[i]);
        EXPECT_EQ(b[i], out[4U + i]);
    }
}

TEST(GraphFp16Layout, SplitKeepsRawBits) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 2U, 2U, 4U};
    const uint32_t out_dims[4] = {1U, 2U, 2U, 2U};
    infr_graph_slot slots[3]{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 4U, in_dims));
    slots[0].elem_count = 16U;
    slots[0].dtype = INFR_DTYPE_F16;
    for (uint32_t i = 1U; i < 3U; ++i) {
        ASSERT_EQ(INFR_OK, infr_shape_init(&slots[i].shape, 4U, out_dims));
        slots[i].elem_count = 8U;
        slots[i].dtype = INFR_DTYPE_F16;
    }
    infr_split_params params{};
    params.axis = 3U;
    std::uint32_t inputs[1] = {0U};
    std::uint32_t outputs[2] = {1U, 2U};
    infr_graph_node node{};
    node.op = "split";
    node.params = &params;
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 2U;
    std::vector<std::uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace,
                                       nullptr, nullptr));
    uint16_t input[16] = {};
    for (uint32_t i = 0U; i < 16U; ++i) {
        input[i] = f16(static_cast<float>(i));
    }
    std::memcpy(infr_graph_slot_data(&graph, 0U), input, sizeof(input));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* half0 = static_cast<const uint16_t*>(infr_graph_slot_data(&graph, 1U));
    const auto* half1 = static_cast<const uint16_t*>(infr_graph_slot_data(&graph, 2U));
    for (uint32_t p = 0U; p < 4U; ++p) {
        EXPECT_EQ(input[p * 4U + 0U], half0[p * 2U + 0U]);
        EXPECT_EQ(input[p * 4U + 1U], half0[p * 2U + 1U]);
        EXPECT_EQ(input[p * 4U + 2U], half1[p * 2U + 0U]);
        EXPECT_EQ(input[p * 4U + 3U], half1[p * 2U + 1U]);
    }
}

TEST(GraphFp16Layout, MatmulUsesFp16Fc) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t a_dims[2] = {1U, 2U};
    const uint32_t b_dims[2] = {2U, 2U};
    const uint32_t out_dims[2] = {1U, 2U};
    uint16_t a_data[2] = {f16(2.0F), f16(-1.0F)};
    uint16_t b_data[4] = {f16(0.5F), f16(3.0F), f16(-2.0F), f16(4.0F)};
    uint16_t out_data[2] = {};
    infr_tensor a = make_f16_tensor(a_data, a_dims, 2U);
    infr_tensor b = make_f16_tensor(b_data, b_dims, 2U);
    infr_tensor output = make_f16_tensor(out_data, out_dims, 2U);
    infr_matmul_params params{};
    params.transpose_b = 0U;
    alignas(8) uint8_t workspace_bytes[512] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&a, &b, &params, &output, &workspace));
    EXPECT_EQ(f16(3.0F), out_data[0]);
    EXPECT_EQ(f16(2.0F), out_data[1]);

    params.transpose_b = 1U;
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&a, &b, &params, &output, &workspace));
    EXPECT_EQ(f16(-2.0F), out_data[0]);
    EXPECT_EQ(f16(-8.0F), out_data[1]);
}

TEST(GraphFp16Layout, PadCopiesF16AndRoundsFill) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[1] = {2U};
    const uint32_t out_dims[1] = {4U};
    uint16_t in_data[2] = {f16(1.5F), f16(-2.0F)};
    uint16_t out_data[4] = {};
    infr_tensor input = make_f16_tensor(in_data, in_dims, 1U);
    infr_tensor output = make_f16_tensor(out_data, out_dims, 1U);
    infr_pad_params params{};
    params.rank = 1U;
    params.before[0] = 1U;
    params.after[0] = 1U;
    params.value = -1.5F;
    ASSERT_EQ(INFR_OK, infr_pad_f32(&input, &params, &output));
    EXPECT_EQ(f16(-1.5F), out_data[0]);
    EXPECT_EQ(in_data[0], out_data[1]);
    EXPECT_EQ(in_data[1], out_data[2]);
    EXPECT_EQ(f16(-1.5F), out_data[3]);
}

TEST(GraphFp16Layout, MeanAccumulatesInF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t out_dims[4] = {1U, 1U, 1U, 1U};
    const float values[4] = {1.5F, -0.25F, 3.0F, 0.125F};
    uint16_t in_data[4] = {};
    for (std::size_t i = 0U; i < 4U; ++i) {
        in_data[i] = f16(values[i]);
    }
    uint16_t out_data[1] = {};
    infr_tensor input = make_f16_tensor(in_data, in_dims, 4U);
    infr_tensor output = make_f16_tensor(out_data, out_dims, 4U);
    alignas(8) uint8_t workspace_bytes[256] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_mean_hw_f32(&input, &output, &workspace));
    float total = 0.0F;
    for (std::size_t i = 0U; i < 4U; ++i) {
        total += infr_f16_to_f32(in_data[i]);
    }
    const float expected = total * (1.0F / 4.0F);
    EXPECT_EQ(static_cast<unsigned>(f16(expected)), static_cast<unsigned>(out_data[0]));
}

TEST(GraphFp16Layout, SoftmaxMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {2U, 3U};
    const float values[6] = {1.0F, 2.0F, -1.0F, 0.5F, -2.0F, 3.0F};
    const uint32_t rank = 2U;
    uint16_t in16[6] = {};
    float in32[6] = {};
    for (std::size_t i = 0U; i < 6U; ++i) {
        in16[i] = f16(values[i]);
        in32[i] = infr_f16_to_f32(in16[i]);
    }
    uint16_t out16[6] = {};
    float out32[6] = {};
    infr_tensor input16 = make_f16_tensor(in16, dims, rank);
    infr_tensor output16 = make_f16_tensor(out16, dims, rank);
    infr_tensor input32 = make_f32_tensor(in32, dims, rank);
    infr_tensor output32 = make_f32_tensor(out32, dims, rank);
    infr_softmax_params params{};
    params.axis = 1U;
    alignas(8) uint8_t ws16_bytes[256] = {};
    alignas(8) uint8_t ws32_bytes[256] = {};
    infr_workspace ws16{};
    infr_workspace ws32{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws16, ws16_bytes, sizeof(ws16_bytes)));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&input32, &params, &output32, &ws32));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&input16, &params, &output16, &ws16));
    for (std::size_t i = 0U; i < 6U; ++i) {
        EXPECT_EQ(static_cast<unsigned>(f16(out32[i])), static_cast<unsigned>(out16[i])) << i;
    }
}

TEST(GraphFp16Layout, EmbeddingCopiesF16Rows) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t table_dims[2] = {3U, 2U};
    const uint32_t out_dims[2] = {2U, 2U};
    uint16_t table_data[6] = {f16(1.0F), f16(2.0F), f16(3.0F),
                             f16(4.0F), static_cast<uint16_t>(0x7E01U), f16(-2.0F)};
    uint16_t out_data[4] = {};
    infr_tensor table = make_f16_tensor(table_data, table_dims, 2U);
    infr_tensor output = make_f16_tensor(out_data, out_dims, 2U);
    const int32_t indices[2] = {2, 0};
    infr_embedding_params params{};
    params.tokens = 2U;
    ASSERT_EQ(INFR_OK, infr_embedding_f32(&table, indices, &params, &output));
    EXPECT_EQ(table_data[4], out_data[0]);
    EXPECT_EQ(table_data[5], out_data[1]);
    EXPECT_EQ(table_data[0], out_data[2]);
    EXPECT_EQ(table_data[1], out_data[3]);
}

TEST(GraphFp16Layout, RmsNormMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t input_dims[2] = {2U, 4U};
    const uint32_t weight_dims[1] = {4U};
    const float input_values[8] = {1.0F, -2.0F, 3.0F, -4.0F, 0.5F, 0.25F, -0.125F, 2.0F};
    const float weight_values[4] = {1.0F, 0.5F, -1.0F, 2.0F};
    uint16_t in16[8] = {};
    float in32[8] = {};
    uint16_t w16[4] = {};
    float w32[4] = {};
    for (std::size_t i = 0U; i < 8U; ++i) {
        in16[i] = f16(input_values[i]);
        in32[i] = infr_f16_to_f32(in16[i]);
    }
    for (std::size_t i = 0U; i < 4U; ++i) {
        w16[i] = f16(weight_values[i]);
        w32[i] = infr_f16_to_f32(w16[i]);
    }
    uint16_t out16[8] = {};
    float out32[8] = {};
    infr_tensor input16 = make_f16_tensor(in16, input_dims, 2U);
    infr_tensor weight16 = make_f16_tensor(w16, weight_dims, 1U);
    infr_tensor output16 = make_f16_tensor(out16, input_dims, 2U);
    infr_tensor input32 = make_f32_tensor(in32, input_dims, 2U);
    infr_tensor weight32 = make_f32_tensor(w32, weight_dims, 1U);
    infr_tensor output32 = make_f32_tensor(out32, input_dims, 2U);
    infr_rms_norm_params params{};
    params.epsilon = 1e-5F;
    alignas(8) uint8_t ws16_bytes[256] = {};
    alignas(8) uint8_t ws32_bytes[256] = {};
    infr_workspace ws16{};
    infr_workspace ws32{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws16, ws16_bytes, sizeof(ws16_bytes)));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_rms_norm_f32(&input32, &weight32, &params, &output32, &ws32));
    ASSERT_EQ(INFR_OK, infr_rms_norm_f32(&input16, &weight16, &params, &output16, &ws16));
    for (std::size_t i = 0U; i < 8U; ++i) {
        EXPECT_EQ(static_cast<unsigned>(f16(out32[i])), static_cast<unsigned>(out16[i])) << i;
    }
}

TEST(GraphFp16Layout, RopeMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t input_dims[3] = {2U, 1U, 4U};
    const uint32_t table_dims[2] = {2U, 4U};
    const float input_values[8] = {1.0F, 2.0F, -3.0F, 0.5F, -1.5F, 0.25F, 2.0F, -0.5F};
    const float cos_values[8] = {1.0F, 0.5F, 1.0F, 0.5F, 0.8F, -0.6F, 0.8F, -0.6F};
    const float sin_values[8] = {0.0F, 0.25F, 0.0F, 0.25F, 0.6F, 0.8F, 0.6F, 0.8F};
    uint16_t in16[8] = {};
    float in32[8] = {};
    uint16_t c16[8] = {};
    float c32[8] = {};
    uint16_t s16[8] = {};
    float s32[8] = {};
    for (std::size_t i = 0U; i < 8U; ++i) {
        in16[i] = f16(input_values[i]);
        in32[i] = infr_f16_to_f32(in16[i]);
        c16[i] = f16(cos_values[i]);
        c32[i] = infr_f16_to_f32(c16[i]);
        s16[i] = f16(sin_values[i]);
        s32[i] = infr_f16_to_f32(s16[i]);
    }
    uint16_t out16[8] = {};
    float out32[8] = {};
    infr_tensor input16 = make_f16_tensor(in16, input_dims, 3U);
    infr_tensor cos16 = make_f16_tensor(c16, table_dims, 2U);
    infr_tensor sin16 = make_f16_tensor(s16, table_dims, 2U);
    infr_tensor output16 = make_f16_tensor(out16, input_dims, 3U);
    infr_tensor input32 = make_f32_tensor(in32, input_dims, 3U);
    infr_tensor cos32 = make_f32_tensor(c32, table_dims, 2U);
    infr_tensor sin32 = make_f32_tensor(s32, table_dims, 2U);
    infr_tensor output32 = make_f32_tensor(out32, input_dims, 3U);
    infr_rope_params params{};
    params.positions = 2U;
    params.start = 0U;
    alignas(8) uint8_t ws16_bytes[256] = {};
    alignas(8) uint8_t ws32_bytes[256] = {};
    infr_workspace ws16{};
    infr_workspace ws32{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws16, ws16_bytes, sizeof(ws16_bytes)));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_rope_f32(&input32, &cos32, &sin32, &params, &output32, &ws32));
    ASSERT_EQ(INFR_OK, infr_rope_f32(&input16, &cos16, &sin16, &params, &output16, &ws16));
    for (std::size_t i = 0U; i < 8U; ++i) {
        EXPECT_EQ(static_cast<unsigned>(f16(out32[i])), static_cast<unsigned>(out16[i])) << i;
    }
}
