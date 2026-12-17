// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] INT8 LLM shared-chain cells: dequantise to f32, run the registered/reference f32
 *            chain, and quantise the output once with round-half-away plus saturation.
 * @brief [zh] INT8 LLM 共享链格：反量化到 f32、走已注册/参考 f32 链，输出做一次半远离零舍入
 *            加零点与饱和。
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

infr_tensor make_i8(int8_t *data, const uint32_t *dims, uint32_t rank, const infr_quant &quant) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, INFR_DTYPE_I8, &shape));
    tensor.quant = quant;
    return tensor;
}

infr_tensor make_f32(float *data, const uint32_t *dims, uint32_t rank) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, INFR_DTYPE_F32, &shape));
    tensor.quant.kind = INFR_QUANT_NONE;
    return tensor;
}

int8_t ref_quantize(float value, const infr_quant &quant) {
    const float scaled = std::round(value / quant.scale) + static_cast<float>(quant.zero_point);
    if (scaled <= -128.0F) {
        return static_cast<int8_t>(-128);
    }
    if (scaled >= 127.0F) {
        return static_cast<int8_t>(127);
    }
    return static_cast<int8_t>(scaled);
}

void decode(const std::vector<int8_t> &src, const infr_quant &quant, std::vector<float> *dst) {
    dst->resize(src.size());
    for (std::size_t i = 0U; i < src.size(); ++i) {
        (*dst)[i] = (static_cast<float>(src[i]) - static_cast<float>(quant.zero_point)) * quant.scale;
    }
}

} // namespace

TEST(GraphI8Llm, RmsNormMatchesDequantisedF32ThenQuantises) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t x_dims[2] = {2U, 4U};
    const uint32_t w_dims[1] = {4U};
    std::vector<int8_t> x = {2, -1, 0, 3, -4, 1, 2, 0};
    std::vector<int8_t> w = {2, 1, -1, 3};
    const infr_quant qx = per_tensor(0.25F, -1);
    const infr_quant qy = per_tensor(0.1F, -2);
    const float w_scales[4] = {0.5F, 0.25F, 0.5F, 0.25F};
    const int32_t w_zeros[4] = {0, 1, -1, 0};
    infr_quant qw{};
    qw.kind = INFR_QUANT_PER_CHANNEL;
    qw.scale = 0.25F;
    qw.zero_point = 0;
    qw.channel_scales = w_scales;
    qw.channel_zero_points = w_zeros;
    qw.channel_count = 4U;
    qw.axis = 0U;
    std::vector<int8_t> out(8U, 0);
    infr_tensor x_t = make_i8(x.data(), x_dims, 2U, qx);
    infr_tensor w_t = make_i8(w.data(), w_dims, 1U, qw);
    infr_tensor y_t = make_i8(out.data(), x_dims, 2U, qy);
    infr_rms_norm_params params{};
    params.epsilon = 1e-5F;
    alignas(8) uint8_t ws_bytes[256] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, ws_bytes, sizeof(ws_bytes)));
    ASSERT_EQ(INFR_OK, infr_rms_norm_f32(&x_t, &w_t, &params, &y_t, &workspace));

    std::vector<float> x_f;
    std::vector<float> w_f;
    std::vector<float> y_f(8U, 0.0F);
    decode(x, qx, &x_f);
    for (std::size_t i = 0U; i < w.size(); ++i) {
        w_f.push_back((static_cast<float>(w[i]) - static_cast<float>(w_zeros[i])) * w_scales[i]);
    }
    infr_tensor x32 = make_f32(x_f.data(), x_dims, 2U);
    infr_tensor w32 = make_f32(w_f.data(), w_dims, 1U);
    infr_tensor y32 = make_f32(y_f.data(), x_dims, 2U);
    infr_workspace ws32{};
    alignas(8) uint8_t ws32_bytes[256] = {};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_rms_norm_f32(&x32, &w32, &params, &y32, &ws32));
    for (std::size_t i = 0U; i < out.size(); ++i) {
        EXPECT_EQ(static_cast<int>(ref_quantize(y_f[i], qy)), static_cast<int>(out[i])) << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    infr_quant bad_x = qx;
    bad_x.kind = INFR_QUANT_PER_CHANNEL;
    infr_tensor bad_t = make_i8(x.data(), x_dims, 2U, bad_x);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_rms_norm_f32(&bad_t, &w_t, &params, &y_t, &workspace));
}

TEST(GraphI8Llm, LayerNormMatchesDequantisedF32ThenQuantises) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t x_dims[2] = {2U, 3U};
    const uint32_t a_dims[1] = {3U};
    std::vector<int8_t> x = {2, -1, 0, 3, -2, 1};
    std::vector<int8_t> gamma = {2, 1, -1};
    std::vector<int8_t> beta = {1, 0, -2};
    const infr_quant qx = per_tensor(0.2F, -5);
    const infr_quant qy = per_tensor(0.15F, 2);
    const float gamma_scales[3] = {0.5F, 0.25F, 0.5F};
    const int32_t gamma_zeros[3] = {0, 0, 0};
    infr_quant qg{};
    qg.kind = INFR_QUANT_PER_CHANNEL;
    qg.scale = 0.5F;
    qg.zero_point = 0;
    qg.channel_scales = gamma_scales;
    qg.channel_zero_points = gamma_zeros;
    qg.channel_count = 3U;
    qg.axis = 0U;
    const infr_quant qb = per_tensor(0.25F, -1);
    std::vector<int8_t> out(6U, 0);
    infr_tensor x_t = make_i8(x.data(), x_dims, 2U, qx);
    infr_tensor g_t = make_i8(gamma.data(), a_dims, 1U, qg);
    infr_tensor b_t = make_i8(beta.data(), a_dims, 1U, qb);
    infr_tensor y_t = make_i8(out.data(), x_dims, 2U, qy);
    infr_layer_norm_params params{};
    params.axis = 1U;
    params.epsilon = 1e-5F;
    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&x_t, &g_t, &b_t, &params, &y_t));

    std::vector<float> x_f;
    std::vector<float> g_f;
    std::vector<float> b_f;
    decode(x, qx, &x_f);
    for (std::size_t i = 0U; i < gamma.size(); ++i) {
        g_f.push_back((static_cast<float>(gamma[i]) - static_cast<float>(gamma_zeros[i])) * gamma_scales[i]);
    }
    decode(beta, qb, &b_f);
    std::vector<float> y_f(6U, 0.0F);
    infr_tensor x32 = make_f32(x_f.data(), x_dims, 2U);
    infr_tensor g32 = make_f32(g_f.data(), a_dims, 1U);
    infr_tensor b32 = make_f32(b_f.data(), a_dims, 1U);
    infr_tensor y32 = make_f32(y_f.data(), x_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_layer_norm_f32(&x32, &g32, &b32, &params, &y32));
    for (std::size_t i = 0U; i < out.size(); ++i) {
        EXPECT_EQ(static_cast<int>(ref_quantize(y_f[i], qy)), static_cast<int>(out[i])) << i;
    }
}

TEST(GraphI8Llm, RopeMatchesDequantisedF32ThenQuantises) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t x_dims[3] = {2U, 2U, 4U};
    const uint32_t t_dims[2] = {2U, 4U};
    std::vector<int8_t> x = {2, -1, 0, 3, -4, 1, 2, 0, 1, 2, -3, 4, 0, -2, 1, 3};
    std::vector<int8_t> c = {10, 20, 30, 10, 5, 15, 25, 5};
    std::vector<int8_t> s = {0, 5, -5, 0, 1, 2, -2, 1};
    const infr_quant qx = per_tensor(0.1F, -3);
    const infr_quant qc = per_tensor(0.01F, 0);
    const infr_quant qs = per_tensor(0.01F, 0);
    const infr_quant qy = per_tensor(0.1F, 1);
    std::vector<int8_t> out(16U, 0);
    infr_tensor x_t = make_i8(x.data(), x_dims, 3U, qx);
    infr_tensor c_t = make_i8(c.data(), t_dims, 2U, qc);
    infr_tensor s_t = make_i8(s.data(), t_dims, 2U, qs);
    infr_tensor y_t = make_i8(out.data(), x_dims, 3U, qy);
    infr_rope_params params{};
    params.positions = 2U;
    params.start = 0U;
    alignas(8) uint8_t ws_bytes[256] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, ws_bytes, sizeof(ws_bytes)));
    ASSERT_EQ(INFR_OK, infr_rope_f32(&x_t, &c_t, &s_t, &params, &y_t, &workspace));

    std::vector<float> x_f;
    std::vector<float> c_f;
    std::vector<float> s_f;
    decode(x, qx, &x_f);
    decode(c, qc, &c_f);
    decode(s, qs, &s_f);
    std::vector<float> y_f(16U, 0.0F);
    infr_tensor x32 = make_f32(x_f.data(), x_dims, 3U);
    infr_tensor c32 = make_f32(c_f.data(), t_dims, 2U);
    infr_tensor s32 = make_f32(s_f.data(), t_dims, 2U);
    infr_tensor y32 = make_f32(y_f.data(), x_dims, 3U);
    infr_workspace ws32{};
    alignas(8) uint8_t ws32_bytes[256] = {};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_rope_f32(&x32, &c32, &s32, &params, &y32, &ws32));
    for (std::size_t i = 0U; i < out.size(); ++i) {
        EXPECT_EQ(static_cast<int>(ref_quantize(y_f[i], qy)), static_cast<int>(out[i])) << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

TEST(GraphI8Llm, AttentionMatchesDequantisedF32ThenQuantises) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t q_dims[3] = {2U, 2U, 2U};
    const uint32_t kv_dims[3] = {1U, 2U, 2U};
    std::vector<int8_t> q = {2, -1, 0, 3, -4, 1, 2, 0};
    std::vector<int8_t> k = {2, 1, -1, 3};
    std::vector<int8_t> v = {4, -2, 1, 3};
    const infr_quant qq = per_tensor(0.1F, -4);
    const infr_quant qk = per_tensor(0.15F, 3);
    const infr_quant qv = per_tensor(0.2F, -2);
    const infr_quant qy = per_tensor(0.1F, 5);
    std::vector<int8_t> out(8U, 0);
    infr_tensor q_t = make_i8(q.data(), q_dims, 3U, qq);
    infr_tensor k_t = make_i8(k.data(), kv_dims, 3U, qk);
    infr_tensor v_t = make_i8(v.data(), kv_dims, 3U, qv);
    infr_tensor y_t = make_i8(out.data(), q_dims, 3U, qy);
    infr_attention_params params{};
    params.heads = 2U;
    params.scale = 0.5F;
    params.causal = 1U;
    alignas(8) uint8_t ws_bytes[512] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, ws_bytes, sizeof(ws_bytes)));
    ASSERT_EQ(INFR_OK, infr_attention_f32(&q_t, &k_t, &v_t, &params, &y_t, &workspace));

    std::vector<float> q_f;
    std::vector<float> k_f;
    std::vector<float> v_f;
    decode(q, qq, &q_f);
    decode(k, qk, &k_f);
    decode(v, qv, &v_f);
    std::vector<float> y_f(8U, 0.0F);
    infr_tensor q32 = make_f32(q_f.data(), q_dims, 3U);
    infr_tensor k32 = make_f32(k_f.data(), kv_dims, 3U);
    infr_tensor v32 = make_f32(v_f.data(), kv_dims, 3U);
    infr_tensor y32 = make_f32(y_f.data(), q_dims, 3U);
    infr_workspace ws32{};
    alignas(8) uint8_t ws32_bytes[512] = {};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_attention_f32(&q32, &k32, &v32, &params, &y32, &ws32));
    for (std::size_t i = 0U; i < out.size(); ++i) {
        EXPECT_EQ(static_cast<int>(ref_quantize(y_f[i], qy)), static_cast<int>(out[i])) << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

TEST(GraphI8Llm, AttentionCacheMatchesDequantisedF32ThenQuantises) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t q_dims[3] = {2U, 1U, 2U};
    const uint32_t kv_dims[3] = {1U, 1U, 2U};
    const uint32_t cache_dims[3] = {1U, 3U, 2U};
    std::vector<int8_t> q = {1, -1, 0, 2};
    std::vector<int8_t> k = {2, 0};
    std::vector<int8_t> v = {3, -1};
    std::vector<int8_t> kc = {4, 1, 0, 0, 0, 0};
    std::vector<int8_t> vc = {2, 3, 0, 0, 0, 0};
    const infr_quant qq = per_tensor(0.1F, -2);
    const infr_quant qk = per_tensor(0.15F, 1);
    const infr_quant qv = per_tensor(0.2F, -1);
    const infr_quant qy = per_tensor(0.1F, 3);
    std::vector<int8_t> out(4U, 0);
    infr_tensor q_t = make_i8(q.data(), q_dims, 3U, qq);
    infr_tensor k_t = make_i8(k.data(), kv_dims, 3U, qk);
    infr_tensor v_t = make_i8(v.data(), kv_dims, 3U, qv);
    infr_tensor kc_t = make_i8(kc.data(), cache_dims, 3U, qk);
    infr_tensor vc_t = make_i8(vc.data(), cache_dims, 3U, qv);
    infr_tensor y_t = make_i8(out.data(), q_dims, 3U, qy);
    infr_attention_cache_params params{};
    params.heads = 2U;
    params.position = 1U;
    params.scale = 0.5F;
    alignas(8) uint8_t ws_bytes[512] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, ws_bytes, sizeof(ws_bytes)));
    ASSERT_EQ(INFR_OK, infr_attention_cache_f32(&q_t, &k_t, &v_t, &kc_t, &vc_t, &params, &y_t, &workspace));

    std::vector<float> q_f;
    std::vector<float> k_f;
    std::vector<float> v_f;
    std::vector<float> kc_f;
    std::vector<float> vc_f;
    decode(q, qq, &q_f);
    decode(k, qk, &k_f);
    decode(v, qv, &v_f);
    decode(kc, qk, &kc_f);
    decode(vc, qv, &vc_f);
    std::vector<float> y_f(4U, 0.0F);
    infr_tensor q32 = make_f32(q_f.data(), q_dims, 3U);
    infr_tensor k32 = make_f32(k_f.data(), kv_dims, 3U);
    infr_tensor v32 = make_f32(v_f.data(), kv_dims, 3U);
    infr_tensor kc32 = make_f32(kc_f.data(), cache_dims, 3U);
    infr_tensor vc32 = make_f32(vc_f.data(), cache_dims, 3U);
    infr_tensor y32 = make_f32(y_f.data(), q_dims, 3U);
    infr_workspace ws32{};
    alignas(8) uint8_t ws32_bytes[512] = {};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws32, ws32_bytes, sizeof(ws32_bytes)));
    ASSERT_EQ(INFR_OK, infr_attention_cache_f32(&q32, &k32, &v32, &kc32, &vc32, &params, &y32, &ws32));
    for (std::size_t i = 0U; i < out.size(); ++i) {
        EXPECT_EQ(static_cast<int>(ref_quantize(y_f[i], qy)), static_cast<int>(out[i])) << i;
    }
    EXPECT_EQ(k[0], kc[2]);
    EXPECT_EQ(k[1], kc[3]);
    EXPECT_EQ(v[0], vc[2]);
    EXPECT_EQ(v[1], vc[3]);
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    const infr_quant qk_bad = per_tensor(0.15F, 2);
    infr_tensor kc_bad = make_i8(kc.data(), cache_dims, 3U, qk_bad);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_attention_cache_f32(&q_t, &k_t, &v_t, &kc_bad, &vc_t, &params, &y_t, &workspace));
}
