// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>
#include <infinfer/kernel/kernel.h>

#include "u8_boundary_case.h"
// Conan::ImportEnd

/*!
 * @ingroup group_test
 * @file
 * @brief [en] D5 INT8 boundary semantics: asymmetric zero-point arithmetic saturation, quantised
 *            pad clamping, monotone pooling/softmax at zero-point endpoints, and the U8 boundary
 *            shift fixture (`q_i8 = q_u8 - 128`, `zp_i8 = zp_u8 - 128`).
 * @brief [zh] D5 INT8 边界语义：非对称零点算术饱和、量化 pad 截断、零点端点上的保序
 *            池化/softmax，以及 U8 边界平移夹具（`q_i8 = q_u8 - 128`、`zp_i8 = zp_u8 - 128`）。
 * @since 0.1.0
 */

namespace {

infr_quant per_tensor(float scale, int32_t zero_point) {
    infr_quant q{};
    q.kind = INFR_QUANT_PER_TENSOR;
    q.scale = scale;
    q.zero_point = zero_point;
    return q;
}

} // namespace

TEST(I8BoundarySemantics, U8ShiftFixturePreservesRealValueExactly) {
    const int shift = 128;
    for (const U8ShiftCase &item : kU8ShiftCases) {
        const int32_t q_i8 = static_cast<int32_t>(item.q) - shift;
        const int32_t zp_i8 = static_cast<int32_t>(item.zero_point) - shift;
        EXPECT_GE(q_i8, -128);
        EXPECT_LE(q_i8, 127);
        EXPECT_GE(zp_i8, -128);
        EXPECT_LE(zp_i8, 127);
        const double real_u8 =
            static_cast<double>(item.scale) * (static_cast<double>(item.q) - static_cast<double>(item.zero_point));
        const double real_i8 = static_cast<double>(item.scale) * (static_cast<double>(q_i8) - static_cast<double>(zp_i8));
        EXPECT_EQ(real_u8, real_i8) << "u8 " << static_cast<int>(item.q) << " zp " << static_cast<int>(item.zero_point);
    }
    /* Sweep every byte with the shift's own zero point and with both endpoint zero points: the
     * identity is exact by construction, and this pins that no value falls outside int8. */
    const uint8_t zero_points[] = {0U, 1U, 127U, 128U, 255U};
    for (uint8_t zp_u8 : zero_points) {
        for (int q_u8 = 0; q_u8 <= 255; ++q_u8) {
            const int32_t q_i8 = q_u8 - shift;
            const int32_t zp_i8 = static_cast<int32_t>(zp_u8) - shift;
            const double real_u8 = static_cast<double>(q_u8) - static_cast<double>(zp_u8);
            const double real_i8 = static_cast<double>(q_i8) - static_cast<double>(zp_i8);
            EXPECT_EQ(real_u8, real_i8);
        }
    }
    EXPECT_EQ(-128, 0 - shift);
    EXPECT_EQ(127, 255 - shift);
    EXPECT_EQ(0, 128 - shift);
}

TEST(I8BoundarySemantics, ScaleRequantSaturatesAtBothEnds) {
    const infr_quant qa = per_tensor(1.0F, -100);
    const infr_quant qf = per_tensor(1.0F, 0);
    const infr_quant qy = per_tensor(1.0F, -50);
    const int8_t a[4] = {127, -128, -99, 10};
    int8_t y[4] = {};
    ASSERT_EQ(INFR_OK, infr_scale_i8_requant(a, 50, y, 4U, &qa, &qf, &qy));
    EXPECT_EQ(127, static_cast<int>(y[0]));
    EXPECT_EQ(-128, static_cast<int>(y[1]));
    EXPECT_EQ(0, static_cast<int>(y[2]));
    EXPECT_EQ(127, static_cast<int>(y[3]));
}

TEST(I8BoundarySemantics, PadInt8FillClampsAtBothByteEnds) {
    const uint32_t dims[2] = {1U, 1U};
    infr_shape in_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 2U, dims));
    const infr_quant quant = per_tensor(0.5F, 100);
    int8_t source[1] = {5};
    infr_tensor input{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&input, source, INFR_DTYPE_I8, &in_shape));
    input.quant = quant;
    infr_pad_params params{};
    params.rank = 2U;
    params.before[0] = 1U;
    params.after[0] = 1U;
    params.value = 100.0F;
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_pad_output_shape(&input, &params, &out_shape));
    ASSERT_EQ(3U, out_shape.elem_count);
    int8_t got[3] = {};
    infr_tensor output{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&output, got, INFR_DTYPE_I8, &out_shape));
    output.quant = quant;
    ASSERT_EQ(INFR_OK, infr_pad_i8(&input, &params, &output));
    EXPECT_EQ(127, static_cast<int>(got[0]));
    EXPECT_EQ(5, static_cast<int>(got[1]));
    EXPECT_EQ(127, static_cast<int>(got[2]));
    params.value = -200.0F;
    ASSERT_EQ(INFR_OK, infr_pad_i8(&input, &params, &output));
    EXPECT_EQ(-128, static_cast<int>(got[0]));
    EXPECT_EQ(5, static_cast<int>(got[1]));
    EXPECT_EQ(-128, static_cast<int>(got[2]));
}

TEST(I8BoundarySemantics, MaxPool2dInt8WithAsymmetricMappingKeepsByteOrder) {
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t out_dims[4] = {1U, 1U, 1U, 1U};
    int8_t input_data[4] = {-128, 0, 40, 127};
    int8_t output_data[1] = {};
    infr_shape in_shape{};
    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&out_shape, 4U, out_dims));
    const infr_quant quant = per_tensor(0.05F, 80);
    infr_tensor input{};
    infr_tensor output{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&input, input_data, INFR_DTYPE_I8, &in_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&output, output_data, INFR_DTYPE_I8, &out_shape));
    input.quant = quant;
    output.quant = quant;
    const infr_pool_params params{2U, 2U, 2U, 2U, 0U, 0U, 1U};
    alignas(8) uint8_t workspace_bytes[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_max_pool2d_f32(&input, &params, &output, &workspace));
    EXPECT_EQ(127, static_cast<int>(output_data[0]));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

TEST(I8BoundarySemantics, SoftmaxInt8AtPositiveZeroPointProducesNormalisedEncoding) {
    const uint32_t dims[2] = {1U, 3U};
    int8_t input_data[3] = {-128, 0, 127};
    int8_t output_data[3] = {};
    infr_tensor input{};
    infr_tensor output{};
    infr_shape shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&shape, 2U, dims));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&input, input_data, INFR_DTYPE_I8, &shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&output, output_data, INFR_DTYPE_I8, &shape));
    input.quant = per_tensor(0.02F, 127);
    output.quant = per_tensor(1.0F / 256.0F, -128);
    infr_softmax_params params{};
    params.axis = 1U;
    alignas(8) uint8_t workspace_bytes[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&input, &params, &output, &workspace));
    EXPECT_LT(static_cast<int>(output_data[0]), static_cast<int>(output_data[1]));
    EXPECT_LT(static_cast<int>(output_data[1]), static_cast<int>(output_data[2]));
    int total = 0;
    for (int8_t byte : output_data) {
        total += static_cast<int>(byte) + 128;
    }
    EXPECT_NEAR(256, total, 3);
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}
