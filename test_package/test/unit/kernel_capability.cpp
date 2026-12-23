// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] Kernel capability records and the explicit-parameter v2 channel.
 * @brief [zh] 内核能力记录与显式参数 v2 通道。
 * @note [en] The matrix-derived capability query reports declared/implemented
 * flags and explicit parameter metadata without a second hand-written table; the
 * int4 cells use the v2 channel to move their group size out of the overloaded
 * `infr_quant::channel_count` while the legacy body remains callable.
 * @note [zh] 矩阵派生的能力查询报告声明/实现标志与显式参数元数据，不维护第二张手写表；
 * int4 格通过 v2 通道把组大小移出重载的 `infr_quant::channel_count`，同时旧主体仍可调用。
 * @since 0.1.0
 */

namespace {

infr_status dummy_v2(const infr_kernel_params* params, const void* const* inputs, void* const* outputs,
                     uint32_t element_count, const infr_quant* quant) {
    (void)params;
    (void)inputs;
    (void)outputs;
    (void)element_count;
    (void)quant;
    return INFR_OK;
}

bool nearly_equal(float lhs, float rhs) {
    const float diff = lhs > rhs ? lhs - rhs : rhs - lhs;
    return diff <= 1e-6F;
}

} // namespace

TEST(KernelCapability, ReportsMatrixMetadataAndLiveImplementation) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());

    infr_kernel_capability_info caps{};
    ASSERT_EQ(INFR_OK,
              infr_kernel_capability("dequantize_i4", INFR_DTYPE_I8, INFR_QUANT_PER_GROUP, INFR_TIER_SCALAR, &caps));
    EXPECT_EQ(sizeof(caps), caps.struct_size);
    EXPECT_EQ(INFR_KERNEL_CAPABILITY_VERSION, caps.version);
    EXPECT_NE(0U, caps.flags & INFR_KERNEL_CAP_DECLARED);
    EXPECT_NE(0U, caps.flags & INFR_KERNEL_CAP_IMPLEMENTED);
    EXPECT_EQ(4U, caps.param_bytes);
    EXPECT_EQ(1U, caps.param_abi_version);
    EXPECT_EQ(4U, caps.scratch_alignment);
    EXPECT_EQ(static_cast<uint32_t>(INFR_KERNEL_TOLERANCE_BIT_EXACT), caps.tolerance);

    caps = {};
    ASSERT_EQ(INFR_OK, infr_kernel_capability("fc_i4", INFR_DTYPE_I8, INFR_QUANT_PER_GROUP, INFR_TIER_SCALAR, &caps));
    EXPECT_EQ(4U, caps.param_bytes);
    EXPECT_EQ(1U, caps.param_abi_version);

    caps = {};
    ASSERT_EQ(INFR_OK, infr_kernel_capability("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR, &caps));
    EXPECT_EQ(0U, caps.param_bytes);
    EXPECT_EQ(0U, caps.param_abi_version);
    EXPECT_EQ(static_cast<uint32_t>(INFR_KERNEL_TOLERANCE_ULP_WINDOW), caps.tolerance);

    caps = {};
    ASSERT_EQ(INFR_OK, infr_kernel_capability("relu", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR, &caps));
    EXPECT_EQ(static_cast<uint32_t>(INFR_KERNEL_TOLERANCE_BIT_EXACT), caps.tolerance);

    /* This host does not register RVV rows, but the matrix declares the cell:
     * the query answers declared without pretending a body is linked. */
    caps = {};
    ASSERT_EQ(INFR_OK, infr_kernel_capability("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_RVV, &caps));
    EXPECT_NE(0U, caps.flags & INFR_KERNEL_CAP_DECLARED);
    EXPECT_EQ(0U, caps.flags & INFR_KERNEL_CAP_IMPLEMENTED);

    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_kernel_capability("no_such_kernel", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR, &caps));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_kernel_capability("dequantize_i4", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR, &caps));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_kernel_capability("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_VENDOR, &caps));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_kernel_capability(nullptr, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR, &caps));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_kernel_capability("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR, nullptr));
    infr_kernel_capability_info too_small{};
    too_small.struct_size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_kernel_capability("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR, &too_small));
}

TEST(KernelCapability, ExplicitParamsDriveInt4CellsWithLegacyCompat) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());

    const infr_kernel_desc* dequant =
        infr_kernel_find("dequantize_i4", INFR_DTYPE_I8, INFR_QUANT_PER_GROUP, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, dequant);
    const uint8_t packed[3] = {0x21U, 0x43U, 0x65U}; // nibbles: 1,2,3,4,5,6 -> codes -7,-6,-5,-4,-3,-2
    float out_v2[6] = {};
    float out_legacy[6] = {};
    const float scales[3] = {0.5F, 1.0F, 2.0F};
    infr_quant quant_dequant{};
    quant_dequant.kind = INFR_QUANT_PER_GROUP;
    quant_dequant.channel_scales = scales;
    quant_dequant.channel_count = 0U; // v2 must not read this overloaded field
    const void* dq_inputs[1] = {packed};
    void* dq_v2_outputs[1] = {out_v2};
    void* dq_legacy_outputs[1] = {out_legacy};
    const infr_group_size_params group_params = {2U};
    infr_kernel_params params = {&group_params, sizeof(group_params), INFR_KERNEL_PARAMS_ABI_VERSION};
    ASSERT_EQ(INFR_OK, infr_kernel_execute(dequant, &params, dq_inputs, dq_v2_outputs, 6U, &quant_dequant));

    infr_quant legacy_quant = quant_dequant;
    legacy_quant.channel_count = 2U;
    ASSERT_EQ(INFR_OK, infr_kernel_execute(dequant, nullptr, dq_inputs, dq_legacy_outputs, 6U, &legacy_quant));
    for (uint32_t i = 0U; i < 6U; ++i) {
        const int32_t code = (int32_t)(i + 1U) - 8;
        EXPECT_TRUE(nearly_equal((float)code * scales[i / 2U], out_v2[i])) << i;
        EXPECT_TRUE(nearly_equal(out_legacy[i], out_v2[i])) << i;
    }

    /* The parameter record itself is validated before the body is called. */
    infr_kernel_params bad_params = params;
    bad_params.bytes = nullptr;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_kernel_execute(dequant, &bad_params, dq_inputs, dq_v2_outputs, 6U, &quant_dequant));
    bad_params = params;
    bad_params.size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_kernel_execute(dequant, &bad_params, dq_inputs, dq_v2_outputs, 6U, &quant_dequant));
    bad_params = params;
    bad_params.abi_version = 99U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_kernel_execute(dequant, &bad_params, dq_inputs, dq_v2_outputs, 6U, &quant_dequant));

    const infr_kernel_desc* fc4 = infr_kernel_find("fc_i4", INFR_DTYPE_I8, INFR_QUANT_PER_GROUP, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, fc4);
    const uint8_t fc_packed[4] = {0x88U, 0x97U, 0xA5U, 0xB3U};
    const float x[8] = {1.0F, 2.0F, 3.0F, 4.0F, -1.0F, 0.5F, 2.0F, 1.0F};
    const float fc_scales[2] = {0.5F, 0.25F};
    float fc_v2 = 0.0F;
    float fc_legacy = 0.0F;
    infr_quant quant_fc = quant_dequant;
    quant_fc.channel_scales = fc_scales;
    const void* fc_inputs[2] = {fc_packed, x};
    void* fc_out_v2[1] = {&fc_v2};
    void* fc_out_legacy[1] = {&fc_legacy};
    const infr_group_size_params fc_group = {4U};
    infr_kernel_params fc_params = {&fc_group, sizeof(fc_group), INFR_KERNEL_PARAMS_ABI_VERSION};
    ASSERT_EQ(INFR_OK, infr_kernel_execute(fc4, &fc_params, fc_inputs, fc_out_v2, 8U, &quant_fc));
    quant_fc.channel_count = 4U;
    ASSERT_EQ(INFR_OK, infr_kernel_execute(fc4, nullptr, fc_inputs, fc_out_legacy, 8U, &quant_fc));
    EXPECT_TRUE(nearly_equal(fc_v2, fc_legacy));

    /* A row without a v2 body must refuse explicit params rather than ignore them. */
    const infr_kernel_desc* relu = infr_kernel_find("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, relu);
    const float relu_in[1] = {-1.0F};
    float relu_out[1] = {};
    const void* relu_inputs[1] = {relu_in};
    void* relu_outputs[1] = {relu_out};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_kernel_execute(relu, &params, relu_inputs, relu_outputs, 1U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kernel_execute(nullptr, nullptr, relu_inputs, relu_outputs, 1U, nullptr));
}

TEST(KernelCapability, RejectsMalformedV2Registration) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_kernel_desc* relu = infr_kernel_find("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, relu);
    infr_kernel_desc_v2 v2{};
    v2.struct_size = sizeof(v2);
    v2.version = INFR_KERNEL_DESC_V2_VERSION;
    v2.name = "relu";
    v2.dtype = INFR_DTYPE_F32;
    v2.quant = INFR_QUANT_NONE;
    v2.tier = INFR_TIER_SCALAR;
    v2.fn = relu->fn;
    v2.fn_v2 = dummy_v2;
    const infr_kernel_desc* copy = infr_kernel_find("copy", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, copy);
    v2.fn = copy->fn;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kernel_register_v2(&v2));

    v2.fn = relu->fn;
    v2.struct_size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kernel_register_v2(&v2));
    v2.struct_size = sizeof(v2);
    v2.version = 99U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kernel_register_v2(&v2));
    v2.version = INFR_KERNEL_DESC_V2_VERSION;
    v2.fn_v2 = nullptr;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kernel_register_v2(&v2));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kernel_register_v2(nullptr));
}
