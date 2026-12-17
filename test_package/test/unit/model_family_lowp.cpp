// Conan::ImportStart
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Model-family FP16 block evidence: speech, vision, detection/segmentation and
 *            decoder chains run in f16 and are compared against the same decoded inputs through
 *            the f32 chain, with tolerance read from a fixture manifest.
 * @brief [zh] 模型族 FP16 块证据：语音、视觉、检测/分割与解码链以 f16 运行，并与同一批已解码输入
 *            走 f32 链的结果比较，容差从夹具清单读取。
 * @since 0.1.0
 */

namespace {

double fixture_tolerance(const char *key) {
#ifdef RESOURCES_PATH
    const std::string path = std::string(RESOURCES_PATH) + "/kat/lowp_blocks.json";
#else
    const std::string path = "test_package/resources/kat/lowp_blocks.json";
#endif
    std::ifstream stream(path);
    if (!stream.good()) {
        ADD_FAILURE() << "cannot open tolerance fixture " << path;
        return 0.0;
    }
    std::ostringstream text;
    text << stream.rdbuf();
    const std::string body = text.str();
    const std::string needle = std::string("\"") + key + "\"";
    const std::size_t name = body.find(needle);
    if (name == std::string::npos) {
        ADD_FAILURE() << "tolerance key " << key << " missing from " << path;
        return 0.0;
    }
    const std::size_t colon = body.find(':', name + needle.size());
    if (colon == std::string::npos) {
        ADD_FAILURE() << "malformed tolerance fixture " << path;
        return 0.0;
    }
    return std::strtod(body.c_str() + colon + 1U, nullptr);
}

infr_tensor make_f16(uint16_t *data, const uint32_t *dims, uint32_t rank) {
    infr_tensor tensor{};
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&tensor, data, INFR_DTYPE_F16, &shape));
    tensor.quant.kind = INFR_QUANT_NONE;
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

std::vector<uint16_t> encode_f16(const std::vector<float> &values) {
    std::vector<uint16_t> out(values.size());
    for (std::size_t i = 0U; i < values.size(); ++i) {
        out[i] = infr_f16_from_f32(values[i]);
    }
    return out;
}

std::vector<float> decode_f16(const std::vector<uint16_t> &values) {
    std::vector<float> out(values.size());
    for (std::size_t i = 0U; i < values.size(); ++i) {
        out[i] = infr_f16_to_f32(values[i]);
    }
    return out;
}

infr_workspace workspace(std::vector<uint8_t> *storage) {
    infr_workspace ws{};
    EXPECT_EQ(INFR_OK, infr_workspace_init(&ws, storage->data(), storage->size()));
    return ws;
}

infr_status relu_f16(uint16_t *data, uint32_t count) {
    const infr_kernel_desc *body = infr_kernel_find_best("relu", INFR_DTYPE_F16, INFR_QUANT_NONE);
    if (body == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const void *inputs[1] = {data};
    void *outputs[1] = {data};
    return body->fn(inputs, outputs, count, nullptr);
}

infr_status relu_f32(float *data, uint32_t count) {
    const infr_kernel_desc *body = infr_kernel_find_best("relu", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (body == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const void *inputs[1] = {data};
    void *outputs[1] = {data};
    return body->fn(inputs, outputs, count, nullptr);
}

infr_conv2d_params conv_params(uint32_t kh, uint32_t kw, uint32_t pad, uint32_t in_c, uint32_t out_c,
                               uint32_t groups) {
    infr_conv2d_params p{};
    p.kernel_h = kh;
    p.kernel_w = kw;
    p.stride_h = 1U;
    p.stride_w = 1U;
    p.pad_h = pad;
    p.pad_w = pad;
    p.in_channels = in_c;
    p.out_channels = out_c;
    p.groups = groups;
    return p;
}

void expect_f16_close(const std::vector<float> &reference, const std::vector<uint16_t> &actual,
                      double max_abs, const char *what) {
    const double max_rel = fixture_tolerance("fp16_max_rel");
    ASSERT_EQ(reference.size(), actual.size());
    double worst_abs = 0.0;
    double worst_ratio = 0.0;
    for (std::size_t i = 0U; i < reference.size(); ++i) {
        const double got = static_cast<double>(infr_f16_to_f32(actual[i]));
        const double diff = std::fabs(got - static_cast<double>(reference[i]));
        const double bound = max_abs + max_rel * std::fabs(static_cast<double>(reference[i]));
        worst_abs = std::max(worst_abs, diff);
        worst_ratio = std::max(worst_ratio, diff / bound);
        EXPECT_LE(diff, bound) << what << " element " << i << " got " << got << " ref "
                               << reference[i] << " abs_bound " << max_abs << " rel_bound " << max_rel;
    }
    std::cout << "[lowp] " << what << " worst_abs=" << worst_abs << " worst_tolerance_ratio="
              << worst_ratio << "\n";
}

std::vector<float> sample_values(std::size_t count, float offset, float step) {
    std::vector<float> out(count);
    for (std::size_t i = 0U; i < count; ++i) {
        const float sign = ((i % 3U) == 0U) ? -1.0F : 1.0F;
        out[i] = sign * (offset + step * static_cast<float>(i));
    }
    return out;
}

} // namespace

TEST(ModelFamilyLowp, SpeechBlockFp16MatchesF32WithinTolerance) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const double max_abs = fixture_tolerance("fp16_max_abs");

    const uint32_t in_dims[4] = {1U, 4U, 4U, 1U};
    const uint32_t f1_dims[4] = {2U, 3U, 3U, 1U};
    const uint32_t c1_dims[4] = {1U, 4U, 4U, 2U};
    const uint32_t pool_dims[4] = {1U, 1U, 1U, 2U};
    const uint32_t w2_dims[2] = {2U, 3U};
    const uint32_t logits_dims[2] = {1U, 3U};
    const uint32_t probs_dims[2] = {1U, 3U};

    const std::vector<float> in_ref = sample_values(16U, 0.25F, 0.05F);
    const std::vector<float> f1_ref = sample_values(18U, 0.1F, 0.03F);
    const std::vector<float> w2_ref = sample_values(6U, 0.2F, 0.04F);
    const float bias1[2] = {0.125F, -0.25F};
    std::vector<uint16_t> in16 = encode_f16(in_ref);
    std::vector<uint16_t> f1_16 = encode_f16(f1_ref);
    std::vector<uint16_t> w2_16 = encode_f16(w2_ref);
    std::vector<uint16_t> c1_16(32U);
    std::vector<uint16_t> pool16(2U);
    std::vector<uint16_t> logits16(3U);
    std::vector<uint16_t> probs16(3U);

    std::vector<uint8_t> ws_bytes(256U);
    infr_workspace ws = workspace(&ws_bytes);
    infr_conv2d_params conv = conv_params(3U, 3U, 1U, 1U, 2U, 1U);
    infr_tensor in16_t = make_f16(in16.data(), in_dims, 4U);
    infr_tensor f1_16_t = make_f16(f1_16.data(), f1_dims, 4U);
    infr_tensor c1_16_t = make_f16(c1_16.data(), c1_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&in16_t, &f1_16_t, bias1, &conv, &c1_16_t, &ws));
    ASSERT_EQ(INFR_OK, relu_f16(c1_16.data(), 32U));
    infr_tensor pool16_t = make_f16(pool16.data(), pool_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_mean_hw_f32(&c1_16_t, &pool16_t, &ws));
    const uint32_t row_dims[2] = {1U, 2U};
    infr_tensor row16_t = make_f16(pool16.data(), row_dims, 2U);
    infr_tensor w2_16_t = make_f16(w2_16.data(), w2_dims, 2U);
    infr_tensor logits16_t = make_f16(logits16.data(), logits_dims, 2U);
    infr_matmul_params mm{};
    mm.transpose_b = 0U;
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&row16_t, &w2_16_t, &mm, &logits16_t, &ws));
    infr_tensor probs16_t = make_f16(probs16.data(), probs_dims, 2U);
    infr_softmax_params sm{};
    sm.axis = 1U;
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&logits16_t, &sm, &probs16_t, &ws));

    std::vector<float> in32 = decode_f16(in16);
    std::vector<float> f1_32 = decode_f16(f1_16);
    std::vector<float> w2_32 = decode_f16(w2_16);
    std::vector<float> c1_32(32U);
    std::vector<float> pool32(2U);
    std::vector<float> logits32(3U);
    std::vector<float> probs32(3U);
    std::vector<uint8_t> ws32_bytes(256U);
    infr_workspace ws32 = workspace(&ws32_bytes);
    infr_tensor in32_t = make_f32(in32.data(), in_dims, 4U);
    infr_tensor f1_32_t = make_f32(f1_32.data(), f1_dims, 4U);
    infr_tensor c1_32_t = make_f32(c1_32.data(), c1_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&in32_t, &f1_32_t, bias1, &conv, &c1_32_t, &ws32));
    ASSERT_EQ(INFR_OK, relu_f32(c1_32.data(), 32U));
    infr_tensor pool32_t = make_f32(pool32.data(), pool_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_mean_hw_f32(&c1_32_t, &pool32_t, &ws32));
    infr_tensor row32_t = make_f32(pool32.data(), row_dims, 2U);
    infr_tensor w2_32_t = make_f32(w2_32.data(), w2_dims, 2U);
    infr_tensor logits32_t = make_f32(logits32.data(), logits_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&row32_t, &w2_32_t, &mm, &logits32_t, &ws32));
    infr_tensor probs32_t = make_f32(probs32.data(), probs_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&logits32_t, &sm, &probs32_t, &ws32));

    expect_f16_close(probs32, probs16, max_abs, "speech block final probabilities");
}

TEST(ModelFamilyLowp, VisionBlockFp16MatchesF32WithinTolerance) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const double max_abs = fixture_tolerance("fp16_max_abs");

    const uint32_t in_dims[4] = {1U, 4U, 4U, 2U};
    const uint32_t dense_dims[4] = {2U, 3U, 3U, 2U};
    const uint32_t dw_dims[4] = {2U, 3U, 3U, 1U};
    const uint32_t mid_dims[4] = {1U, 4U, 4U, 2U};
    const uint32_t pool_dims[4] = {1U, 2U, 2U, 2U};
    const uint32_t mean_dims[4] = {1U, 1U, 1U, 2U};
    const uint32_t w2_dims[2] = {2U, 2U};
    const uint32_t out_dims[2] = {1U, 2U};
    const uint32_t row_dims[2] = {1U, 2U};

    const std::vector<float> in_ref = sample_values(32U, 0.2F, 0.025F);
    const std::vector<float> dense_ref = sample_values(36U, 0.05F, 0.015F);
    const std::vector<float> dw_ref = sample_values(18U, 0.08F, 0.02F);
    const std::vector<float> w2_ref = sample_values(4U, 0.1F, 0.05F);
    const float bias1[2] = {0.05F, -0.075F};
    const float bias2[2] = {-0.025F, 0.1F};
    std::vector<uint16_t> in16 = encode_f16(in_ref);
    std::vector<uint16_t> dense16 = encode_f16(dense_ref);
    std::vector<uint16_t> dw16 = encode_f16(dw_ref);
    std::vector<uint16_t> w2_16 = encode_f16(w2_ref);
    std::vector<uint16_t> mid16(32U);
    std::vector<uint16_t> mid2_16(32U);
    std::vector<uint16_t> pool16(8U);
    std::vector<uint16_t> mean16(2U);
    std::vector<uint16_t> out16(2U);

    std::vector<uint8_t> ws_bytes(256U);
    infr_workspace ws = workspace(&ws_bytes);
    infr_tensor in16_t = make_f16(in16.data(), in_dims, 4U);
    infr_tensor dense16_t = make_f16(dense16.data(), dense_dims, 4U);
    infr_tensor mid16_t = make_f16(mid16.data(), mid_dims, 4U);
    const infr_conv2d_params dense = conv_params(3U, 3U, 1U, 2U, 2U, 1U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&in16_t, &dense16_t, bias1, &dense, &mid16_t, &ws));
    infr_tensor dw16_t = make_f16(dw16.data(), dw_dims, 4U);
    infr_tensor mid2_16_t = make_f16(mid2_16.data(), mid_dims, 4U);
    const infr_conv2d_params depthwise = conv_params(3U, 3U, 1U, 2U, 2U, 2U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&mid16_t, &dw16_t, bias2, &depthwise, &mid2_16_t, &ws));
    ASSERT_EQ(INFR_OK, relu_f16(mid2_16.data(), 32U));
    infr_pool_params pool{};
    pool.kernel_h = 2U;
    pool.kernel_w = 2U;
    pool.stride_h = 2U;
    pool.stride_w = 2U;
    pool.pad_h = 0U;
    pool.pad_w = 0U;
    pool.channels = 2U;
    infr_tensor pool16_t = make_f16(pool16.data(), pool_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_max_pool2d_f32(&mid2_16_t, &pool, &pool16_t, &ws));
    infr_tensor mean16_t = make_f16(mean16.data(), mean_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_mean_hw_f32(&pool16_t, &mean16_t, &ws));
    infr_tensor row16_t = make_f16(mean16.data(), row_dims, 2U);
    infr_tensor w2_16_t = make_f16(w2_16.data(), w2_dims, 2U);
    infr_tensor out16_t = make_f16(out16.data(), out_dims, 2U);
    infr_matmul_params mm{};
    mm.transpose_b = 0U;
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&row16_t, &w2_16_t, &mm, &out16_t, &ws));

    std::vector<float> in32 = decode_f16(in16);
    std::vector<float> dense32 = decode_f16(dense16);
    std::vector<float> dw32 = decode_f16(dw16);
    std::vector<float> w2_32 = decode_f16(w2_16);
    std::vector<float> mid32(32U);
    std::vector<float> mid2_32(32U);
    std::vector<float> pool32(8U);
    std::vector<float> mean32(2U);
    std::vector<float> out32(2U);
    std::vector<uint8_t> ws32_bytes(256U);
    infr_workspace ws32 = workspace(&ws32_bytes);
    infr_tensor in32_t = make_f32(in32.data(), in_dims, 4U);
    infr_tensor dense32_t = make_f32(dense32.data(), dense_dims, 4U);
    infr_tensor mid32_t = make_f32(mid32.data(), mid_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&in32_t, &dense32_t, bias1, &dense, &mid32_t, &ws32));
    infr_tensor dw32_t = make_f32(dw32.data(), dw_dims, 4U);
    infr_tensor mid2_32_t = make_f32(mid2_32.data(), mid_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&mid32_t, &dw32_t, bias2, &depthwise, &mid2_32_t, &ws32));
    ASSERT_EQ(INFR_OK, relu_f32(mid2_32.data(), 32U));
    infr_tensor pool32_t = make_f32(pool32.data(), pool_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_max_pool2d_f32(&mid2_32_t, &pool, &pool32_t, &ws32));
    infr_tensor mean32_t = make_f32(mean32.data(), mean_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_mean_hw_f32(&pool32_t, &mean32_t, &ws32));
    infr_tensor row32_t = make_f32(mean32.data(), row_dims, 2U);
    infr_tensor w2_32_t = make_f32(w2_32.data(), w2_dims, 2U);
    infr_tensor out32_t = make_f32(out32.data(), out_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&row32_t, &w2_32_t, &mm, &out32_t, &ws32));

    expect_f16_close(out32, out16, max_abs, "vision block logits");
}

TEST(ModelFamilyLowp, DetectionSegmentationBlockFp16MatchesF32WithinTolerance) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const double max_abs = fixture_tolerance("fp16_max_abs");

    const uint32_t in_dims[4] = {1U, 4U, 4U, 2U};
    const uint32_t dilated_dims[4] = {2U, 3U, 3U, 2U};
    const uint32_t up_dims[4] = {1U, 8U, 8U, 2U};
    const uint32_t skip_dims[4] = {1U, 8U, 8U, 2U};
    const uint32_t cat_dims[4] = {1U, 8U, 8U, 4U};
    const uint32_t head_dims[4] = {2U, 1U, 1U, 4U};
    const uint32_t out_dims[4] = {1U, 8U, 8U, 2U};

    const std::vector<float> in_ref = sample_values(32U, 0.15F, 0.02F);
    const std::vector<float> dilated_ref = sample_values(36U, 0.06F, 0.01F);
    const std::vector<float> skip_ref = sample_values(128U, 0.1F, 0.005F);
    const std::vector<float> head_ref = sample_values(8U, 0.12F, 0.03F);
    const float bias1[2] = {0.04F, -0.06F};
    const float bias2[2] = {-0.02F, 0.08F};
    std::vector<uint16_t> in16 = encode_f16(in_ref);
    std::vector<uint16_t> dil16 = encode_f16(dilated_ref);
    std::vector<uint16_t> skip16 = encode_f16(skip_ref);
    std::vector<uint16_t> head16 = encode_f16(head_ref);
    std::vector<uint16_t> mid16(32U);
    std::vector<uint16_t> up16(128U);
    std::vector<uint16_t> cat16(256U);
    std::vector<uint16_t> out16(128U);

    std::vector<uint8_t> ws_bytes(1024U);
    infr_workspace ws = workspace(&ws_bytes);
    infr_tensor in16_t = make_f16(in16.data(), in_dims, 4U);
    infr_tensor dil16_t = make_f16(dil16.data(), dilated_dims, 4U);
    infr_tensor mid16_t = make_f16(mid16.data(), in_dims, 4U);
    infr_conv2d_params dilated = conv_params(3U, 3U, 1U, 2U, 2U, 1U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&in16_t, &dil16_t, bias1, &dilated, &mid16_t, &ws));
    ASSERT_EQ(INFR_OK, relu_f16(mid16.data(), 32U));
    infr_resize_params resize{};
    resize.rank = 4U;
    resize.out_dims[0] = 1;
    resize.out_dims[1] = 8;
    resize.out_dims[2] = 8;
    resize.out_dims[3] = 2;
    resize.mode = INFR_RESIZE_BILINEAR;
    infr_tensor up16_t = make_f16(up16.data(), up_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&mid16_t, &resize, &up16_t));
    infr_tensor skip16_t = make_f16(skip16.data(), skip_dims, 4U);
    const infr_tensor *cat_inputs[2] = {&up16_t, &skip16_t};
    infr_concat_params cat{};
    cat.axis = 3U;
    cat.input_count = 2U;
    infr_tensor cat16_t = make_f16(cat16.data(), cat_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_concat_f32(cat_inputs, &cat, &cat16_t, &ws));
    infr_tensor head16_t = make_f16(head16.data(), head_dims, 4U);
    infr_tensor out16_t = make_f16(out16.data(), out_dims, 4U);
    infr_conv2d_params head = conv_params(1U, 1U, 0U, 4U, 2U, 1U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&cat16_t, &head16_t, bias2, &head, &out16_t, &ws));

    std::vector<float> in32 = decode_f16(in16);
    std::vector<float> dil32 = decode_f16(dil16);
    std::vector<float> skip32 = decode_f16(skip16);
    std::vector<float> head32 = decode_f16(head16);
    std::vector<float> mid32(32U);
    std::vector<float> up32(128U);
    std::vector<float> cat32(256U);
    std::vector<float> out32(128U);
    std::vector<uint8_t> ws32_bytes(1024U);
    infr_workspace ws32 = workspace(&ws32_bytes);
    infr_tensor in32_t = make_f32(in32.data(), in_dims, 4U);
    infr_tensor dil32_t = make_f32(dil32.data(), dilated_dims, 4U);
    infr_tensor mid32_t = make_f32(mid32.data(), in_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&in32_t, &dil32_t, bias1, &dilated, &mid32_t, &ws32));
    ASSERT_EQ(INFR_OK, relu_f32(mid32.data(), 32U));
    infr_tensor up32_t = make_f32(up32.data(), up_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&mid32_t, &resize, &up32_t));
    infr_tensor skip32_t = make_f32(skip32.data(), skip_dims, 4U);
    const infr_tensor *cat32_inputs[2] = {&up32_t, &skip32_t};
    infr_tensor cat32_t = make_f32(cat32.data(), cat_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_concat_f32(cat32_inputs, &cat, &cat32_t, &ws32));
    infr_tensor head32_t = make_f32(head32.data(), head_dims, 4U);
    infr_tensor out32_t = make_f32(out32.data(), out_dims, 4U);
    ASSERT_EQ(INFR_OK, infr_conv2d_f32(&cat32_t, &head32_t, bias2, &head, &out32_t, &ws32));

    expect_f16_close(out32, out16, max_abs, "detection/segmentation block output");
}

TEST(ModelFamilyLowp, DecoderBlockFp16MatchesF32WithinTolerance) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const double max_abs = fixture_tolerance("fp16_max_abs");

    const uint32_t table_dims[2] = {4U, 4U};
    const uint32_t token_dims[2] = {2U, 4U};
    const uint32_t weight_dims[1] = {4U};
    const uint32_t rope_in_dims[3] = {2U, 1U, 4U};
    const uint32_t table_2d_dims[2] = {2U, 4U};
    const uint32_t qkv_dims[3] = {1U, 2U, 4U};
    const uint32_t attn_out_dims[2] = {2U, 4U};
    const uint32_t proj_dims[2] = {4U, 2U};
    const uint32_t logits_dims[2] = {2U, 2U};

    const std::vector<float> table_ref = sample_values(16U, 0.1F, 0.02F);
    const std::vector<float> norm_ref = {0.5F, 0.75F, 0.25F, 1.0F};
    const std::vector<float> cos_ref = {1.0F, 0.9F, 0.9F, 1.0F, 0.8F, 0.7F, 0.7F, 0.8F};
    const std::vector<float> sin_ref = {0.0F, 0.4F, 0.4F, 0.0F, 0.6F, 0.7F, -0.7F, 0.6F};
    const std::vector<float> proj_ref = sample_values(8U, 0.15F, 0.03F);
    const int32_t indices[2] = {1, 3};
    std::vector<uint16_t> table16 = encode_f16(table_ref);
    std::vector<uint16_t> norm16 = encode_f16(norm_ref);
    std::vector<uint16_t> cos16 = encode_f16(cos_ref);
    std::vector<uint16_t> sin16 = encode_f16(sin_ref);
    std::vector<uint16_t> proj16 = encode_f16(proj_ref);
    std::vector<uint16_t> emb16(8U);
    std::vector<uint16_t> rms16(8U);
    std::vector<uint16_t> rope16(8U);
    std::vector<uint16_t> attn16(8U);
    std::vector<uint16_t> logits16(4U);
    std::vector<uint16_t> probs16(4U);

    std::vector<uint8_t> ws_bytes(512U);
    infr_workspace ws = workspace(&ws_bytes);
    infr_tensor table16_t = make_f16(table16.data(), table_dims, 2U);
    infr_embedding_params embp{};
    embp.tokens = 2U;
    infr_tensor emb16_t = make_f16(emb16.data(), token_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_embedding_f32(&table16_t, indices, &embp, &emb16_t));
    infr_tensor norm16_t = make_f16(norm16.data(), weight_dims, 1U);
    infr_rms_norm_params rmsp{};
    rmsp.epsilon = 1.0e-5F;
    infr_tensor rms16_t = make_f16(rms16.data(), token_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_rms_norm_f32(&emb16_t, &norm16_t, &rmsp, &rms16_t, &ws));
    infr_tensor rope_in16_t = make_f16(rms16.data(), rope_in_dims, 3U);
    infr_tensor cos16_t = make_f16(cos16.data(), table_2d_dims, 2U);
    infr_tensor sin16_t = make_f16(sin16.data(), table_2d_dims, 2U);
    infr_tensor rope16_t = make_f16(rope16.data(), rope_in_dims, 3U);
    infr_rope_params ropep{};
    ropep.positions = 2U;
    ropep.start = 0U;
    ASSERT_EQ(INFR_OK, infr_rope_f32(&rope_in16_t, &cos16_t, &sin16_t, &ropep, &rope16_t, &ws));
    infr_tensor qkv16_t = make_f16(rope16.data(), qkv_dims, 3U);
    infr_attention_params attnp{};
    attnp.heads = 1U;
    attnp.scale = 0.5F;
    attnp.causal = 1U;
    infr_tensor attn16_t = make_f16(attn16.data(), qkv_dims, 3U);
    ASSERT_EQ(INFR_OK, infr_attention_f32(&qkv16_t, &qkv16_t, &qkv16_t, &attnp, &attn16_t, &ws));
    infr_tensor attn_out16_t = make_f16(attn16.data(), attn_out_dims, 2U);
    infr_tensor proj16_t = make_f16(proj16.data(), proj_dims, 2U);
    infr_tensor logits16_t = make_f16(logits16.data(), logits_dims, 2U);
    infr_matmul_params mm{};
    mm.transpose_b = 0U;
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&attn_out16_t, &proj16_t, &mm, &logits16_t, &ws));
    infr_tensor probs16_t = make_f16(probs16.data(), logits_dims, 2U);
    infr_softmax_params sm{};
    sm.axis = 1U;
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&logits16_t, &sm, &probs16_t, &ws));

    std::vector<float> table32 = decode_f16(table16);
    std::vector<float> norm32 = decode_f16(norm16);
    std::vector<float> cos32 = decode_f16(cos16);
    std::vector<float> sin32 = decode_f16(sin16);
    std::vector<float> proj32 = decode_f16(proj16);
    std::vector<float> emb32(8U);
    std::vector<float> rms32(8U);
    std::vector<float> rope32(8U);
    std::vector<float> attn32(8U);
    std::vector<float> logits32(4U);
    std::vector<float> probs32(4U);
    std::vector<uint8_t> ws32_bytes(512U);
    infr_workspace ws32 = workspace(&ws32_bytes);
    infr_tensor table32_t = make_f32(table32.data(), table_dims, 2U);
    infr_tensor emb32_t = make_f32(emb32.data(), token_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_embedding_f32(&table32_t, indices, &embp, &emb32_t));
    infr_tensor norm32_t = make_f32(norm32.data(), weight_dims, 1U);
    infr_tensor rms32_t = make_f32(rms32.data(), token_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_rms_norm_f32(&emb32_t, &norm32_t, &rmsp, &rms32_t, &ws32));
    infr_tensor rope_in32_t = make_f32(rms32.data(), rope_in_dims, 3U);
    infr_tensor cos32_t = make_f32(cos32.data(), table_2d_dims, 2U);
    infr_tensor sin32_t = make_f32(sin32.data(), table_2d_dims, 2U);
    infr_tensor rope32_t = make_f32(rope32.data(), rope_in_dims, 3U);
    ASSERT_EQ(INFR_OK, infr_rope_f32(&rope_in32_t, &cos32_t, &sin32_t, &ropep, &rope32_t, &ws32));
    infr_tensor qkv32_t = make_f32(rope32.data(), qkv_dims, 3U);
    infr_tensor attn32_t = make_f32(attn32.data(), qkv_dims, 3U);
    ASSERT_EQ(INFR_OK, infr_attention_f32(&qkv32_t, &qkv32_t, &qkv32_t, &attnp, &attn32_t, &ws32));
    infr_tensor attn_out32_t = make_f32(attn32.data(), attn_out_dims, 2U);
    infr_tensor proj32_t = make_f32(proj32.data(), proj_dims, 2U);
    infr_tensor logits32_t = make_f32(logits32.data(), logits_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_matmul_f32(&attn_out32_t, &proj32_t, &mm, &logits32_t, &ws32));
    infr_tensor probs32_t = make_f32(probs32.data(), logits_dims, 2U);
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&logits32_t, &sm, &probs32_t, &ws32));

    expect_f16_close(probs32, probs16, max_abs, "decoder block final probabilities");
}
