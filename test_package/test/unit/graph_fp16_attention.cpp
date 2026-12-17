// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] FP16 attention and attention_cache: binary16 is storage/IO only, the f32 cell chain
 *            computes the scores/weights/weighted sum, and the final output rounds once.
 * @brief [zh] FP16 attention 与 attention_cache：binary16 仅作存储/IO，f32 格链计算分数/权重/
 *            加权和，最终输出只舍入一次。
 * @since 0.1.0
 */

namespace {

infr_tensor make_tensor(void *data, infr_dtype dtype, const uint32_t *dims, uint32_t rank) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, dtype, &shape));
    tensor.quant.kind = INFR_QUANT_NONE;
    return tensor;
}

void decode_f16(const uint16_t *src, float *dst, std::size_t count) {
    for (std::size_t i = 0U; i < count; ++i) {
        dst[i] = infr_f16_to_f32(src[i]);
    }
}

} // namespace

TEST(GraphFp16Attention, AttentionMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t q_dims[3] = {2U, 2U, 2U};
    const uint32_t kv_dims[3] = {1U, 2U, 2U};
    const float q_values[8] = {0.5F, -1.0F, 1.5F, 0.25F, -0.75F, 2.0F, 0.125F, -0.5F};
    const float k_values[4] = {0.25F, 1.0F, -0.5F, 0.75F};
    const float v_values[4] = {1.5F, -0.5F, 0.25F, 2.0F};
    uint16_t q16_data[8] = {};
    uint16_t k16_data[4] = {};
    uint16_t v16_data[4] = {};
    float q32_data[8] = {};
    float k32_data[4] = {};
    float v32_data[4] = {};
    for (std::size_t i = 0U; i < 8U; ++i) {
        q16_data[i] = infr_f16_from_f32(q_values[i]);
        decode_f16(&q16_data[i], &q32_data[i], 1U);
    }
    for (std::size_t i = 0U; i < 4U; ++i) {
        k16_data[i] = infr_f16_from_f32(k_values[i]);
        v16_data[i] = infr_f16_from_f32(v_values[i]);
        decode_f16(&k16_data[i], &k32_data[i], 1U);
        decode_f16(&v16_data[i], &v32_data[i], 1U);
    }
    uint16_t out16_data[8] = {};
    float out32_data[8] = {};
    infr_tensor q16 = make_tensor(q16_data, INFR_DTYPE_F16, q_dims, 3U);
    infr_tensor k16 = make_tensor(k16_data, INFR_DTYPE_F16, kv_dims, 3U);
    infr_tensor v16 = make_tensor(v16_data, INFR_DTYPE_F16, kv_dims, 3U);
    infr_tensor o16 = make_tensor(out16_data, INFR_DTYPE_F16, q_dims, 3U);
    infr_tensor q32 = make_tensor(q32_data, INFR_DTYPE_F32, q_dims, 3U);
    infr_tensor k32 = make_tensor(k32_data, INFR_DTYPE_F32, kv_dims, 3U);
    infr_tensor v32 = make_tensor(v32_data, INFR_DTYPE_F32, kv_dims, 3U);
    infr_tensor o32 = make_tensor(out32_data, INFR_DTYPE_F32, q_dims, 3U);
    infr_attention_params params{};
    params.heads = 2U;
    params.scale = 0.5F;
    params.causal = 1U;
    alignas(8) uint8_t ws32_bytes[256] = {};
    alignas(8) uint8_t ws16_bytes[256] = {};
    infr_workspace ws32{};
    infr_workspace ws16{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws16, ws16_bytes, sizeof(ws16_bytes)));
    ASSERT_EQ(INFR_OK, infr_attention_f32(&q32, &k32, &v32, &params, &o32, &ws32));
    ASSERT_EQ(INFR_OK, infr_attention_f32(&q16, &k16, &v16, &params, &o16, &ws16));
    for (std::size_t i = 0U; i < 8U; ++i) {
        EXPECT_EQ(infr_f16_from_f32(out32_data[i]), out16_data[i]) << "element " << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&ws16));
}

TEST(GraphFp16Attention, AttentionCacheMatchesF32ThenRounds) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t q_dims[3] = {2U, 1U, 2U};
    const uint32_t kv_dims[3] = {1U, 1U, 2U};
    const uint32_t cache_dims[3] = {1U, 3U, 2U};
    const float q_values[4] = {0.75F, -1.25F, 1.0F, 0.5F};
    const float k_values[2] = {0.5F, -0.75F};
    const float v_values[2] = {1.25F, -0.25F};
    const float initial_k[2] = {1.5F, -0.5F};
    const float initial_v[2] = {0.25F, 2.0F};
    uint16_t q16_data[4] = {};
    uint16_t k16_data[2] = {};
    uint16_t v16_data[2] = {};
    uint16_t kc16_data[6] = {};
    uint16_t vc16_data[6] = {};
    float q32_data[4] = {};
    float k32_data[2] = {};
    float v32_data[2] = {};
    float kc32_data[6] = {};
    float vc32_data[6] = {};
    for (std::size_t i = 0U; i < 4U; ++i) {
        q16_data[i] = infr_f16_from_f32(q_values[i]);
        decode_f16(&q16_data[i], &q32_data[i], 1U);
    }
    for (std::size_t i = 0U; i < 2U; ++i) {
        k16_data[i] = infr_f16_from_f32(k_values[i]);
        v16_data[i] = infr_f16_from_f32(v_values[i]);
        decode_f16(&k16_data[i], &k32_data[i], 1U);
        decode_f16(&v16_data[i], &v32_data[i], 1U);
        kc16_data[i] = infr_f16_from_f32(initial_k[i]);
        vc16_data[i] = infr_f16_from_f32(initial_v[i]);
        decode_f16(&kc16_data[i], &kc32_data[i], 1U);
        decode_f16(&vc16_data[i], &vc32_data[i], 1U);
    }
    uint16_t out16_data[4] = {};
    float out32_data[4] = {};
    infr_tensor q16 = make_tensor(q16_data, INFR_DTYPE_F16, q_dims, 3U);
    infr_tensor k16 = make_tensor(k16_data, INFR_DTYPE_F16, kv_dims, 3U);
    infr_tensor v16 = make_tensor(v16_data, INFR_DTYPE_F16, kv_dims, 3U);
    infr_tensor kc16 = make_tensor(kc16_data, INFR_DTYPE_F16, cache_dims, 3U);
    infr_tensor vc16 = make_tensor(vc16_data, INFR_DTYPE_F16, cache_dims, 3U);
    infr_tensor o16 = make_tensor(out16_data, INFR_DTYPE_F16, q_dims, 3U);
    infr_tensor q32 = make_tensor(q32_data, INFR_DTYPE_F32, q_dims, 3U);
    infr_tensor k32 = make_tensor(k32_data, INFR_DTYPE_F32, kv_dims, 3U);
    infr_tensor v32 = make_tensor(v32_data, INFR_DTYPE_F32, kv_dims, 3U);
    infr_tensor kc32 = make_tensor(kc32_data, INFR_DTYPE_F32, cache_dims, 3U);
    infr_tensor vc32 = make_tensor(vc32_data, INFR_DTYPE_F32, cache_dims, 3U);
    infr_tensor o32 = make_tensor(out32_data, INFR_DTYPE_F32, q_dims, 3U);
    infr_attention_cache_params params{};
    params.heads = 2U;
    params.position = 1U;
    params.scale = 0.5F;
    alignas(8) uint8_t ws32_bytes[256] = {};
    alignas(8) uint8_t ws16_bytes[256] = {};
    infr_workspace ws32{};
    infr_workspace ws16{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws16, ws16_bytes, sizeof(ws16_bytes)));
    ASSERT_EQ(INFR_OK, infr_attention_cache_f32(&q32, &k32, &v32, &kc32, &vc32, &params, &o32, &ws32));
    ASSERT_EQ(INFR_OK, infr_attention_cache_f32(&q16, &k16, &v16, &kc16, &vc16, &params, &o16, &ws16));
    for (std::size_t i = 0U; i < 4U; ++i) {
        EXPECT_EQ(infr_f16_from_f32(out32_data[i]), out16_data[i]) << "element " << i;
    }
    EXPECT_EQ(k16_data[0], kc16_data[2]);
    EXPECT_EQ(k16_data[1], kc16_data[3]);
    EXPECT_EQ(v16_data[0], vc16_data[2]);
    EXPECT_EQ(v16_data[1], vc16_data[3]);
    EXPECT_EQ(0U, infr_workspace_used(&ws16));
}
