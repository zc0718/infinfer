/*!
 * @ingroup group_qa
 * @file
 * @brief [en] `k9_fp16_blocks`: vision, detection/segmentation and decoder FP16 blocks on
 *            the target, each compared against its f32 reference chain over the same decoded
 *            inputs using the tolerance emitted from `test_package/resources/kat/lowp_blocks.json`.
 * @brief [zh] 目标端的 `k9_fp16_blocks`：视觉、检测/分割与解码器 FP16 块，各自对照同一批已解码
 *            输入的 f32 参考链，容差由 `test_package/resources/kat/lowp_blocks.json` 发射。
 * @note [en] The chain is self-comparing: the tolerance lives in the fixture metadata and reaches
 *            the image through `generated/kat_fp16_tol.h`, so the target does not inherit host
 *            bytes or a hard-coded threshold.
 * @note [zh] 链自比对：容差来自夹具元数据并经 `generated/kat_fp16_tol.h` 进入镜像，目标端不继承
 *            宿主字节，也没有写死的阈值。
 * @since 0.1.0
 */

// Conan::ImportStart
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "generated/kat_fp16_tol.h"
#include "kat_chain_fp16.h"
// Conan::ImportEnd

static float k9_value(uint32_t seed, uint32_t index) {
    const uint32_t state = (seed * 1664525U) + 1013904223U + (index * 22695477U);
    const int32_t centred = (int32_t)((state >> 8) % 2001U) - 1000;
    return (float)centred / 1000.0F;
}

static void k9_fill_f16(uint16_t *dst, uint32_t count, uint32_t seed, float scale) {
    uint32_t i;
    for (i = 0U; i < count; ++i) {
        dst[i] = infr_f16_from_f32(k9_value(seed, i) * scale);
    }
}

static void k9_decode(const uint16_t *src, float *dst, uint32_t count) {
    uint32_t i;
    for (i = 0U; i < count; ++i) {
        dst[i] = infr_f16_to_f32(src[i]);
    }
}

static infr_status k9_bind(infr_tensor *tensor, void *data, infr_dtype dtype, uint8_t rank,
                           const uint32_t *dims) {
    infr_shape shape;
    infr_status status = infr_shape_init(&shape, rank, dims);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_tensor_init(tensor, data, dtype, &shape);
    if (status != INFR_OK) {
        return status;
    }
    tensor->quant.kind = INFR_QUANT_NONE;
    return INFR_OK;
}

static infr_status k9_workspace(infr_workspace *workspace, uint8_t *bytes, size_t count) {
    return infr_workspace_init(workspace, bytes, count);
}

static infr_status k9_relu(const infr_kernel_desc *body, void *data, uint32_t count) {
    const void *inputs[1];
    void *outputs[1];
    if (body == NULL) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    inputs[0] = data;
    outputs[0] = data;
    return body->fn(inputs, outputs, count, NULL);
}

static infr_conv2d_params k9_conv_params(uint32_t kh, uint32_t kw, uint32_t pad, uint32_t in_c,
                                         uint32_t out_c, uint32_t groups) {
    infr_conv2d_params p;
    memset(&p, 0, sizeof p);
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

static int k9_compare(const float *reference, const uint16_t *actual, uint32_t count,
                      uint32_t block, kat_fp16_result *result) {
    uint32_t i;
    for (i = 0U; i < count; ++i) {
        const double got = (double)infr_f16_to_f32(actual[i]);
        const double diff = fabs(got - (double)reference[i]);
        const double bound =
            (double)KAT_FP16_MAX_ABS + (double)KAT_FP16_MAX_REL * fabs((double)reference[i]);
        if (diff > bound) {
            result->mismatched = block;
            result->length_index = i;
            return 0;
        }
    }
    result->elements += count;
    return 1;
}

static infr_status k9_vision(infr_kernel_desc *relu16, infr_kernel_desc *relu32,
                             kat_fp16_result *result) {
    const uint32_t in_dims[4] = {1U, 4U, 4U, 2U};
    const uint32_t dense_dims[4] = {2U, 3U, 3U, 2U};
    const uint32_t dw_dims[4] = {2U, 3U, 3U, 1U};
    const uint32_t mid_dims[4] = {1U, 4U, 4U, 2U};
    const uint32_t pool_dims[4] = {1U, 2U, 2U, 2U};
    const uint32_t mean_dims[4] = {1U, 1U, 1U, 2U};
    const uint32_t w2_dims[2] = {2U, 2U};
    const uint32_t row_dims[2] = {1U, 2U};
    const uint32_t out_dims[2] = {1U, 2U};
    static uint16_t in16[32], dense16[36], dw16[18], w2_16[4];
    static uint16_t mid16[32], mid2_16[32], pool16[8], mean16[2], out16[2];
    static float in32[32], dense32[36], dw32[18], w2_32[4];
    static float mid32[32], mid2_32[32], pool32[8], mean32[2], out32[2];
    static uint8_t ws16_bytes[512], ws32_bytes[512];
    const float bias1[2] = {0.05F, -0.075F};
    const float bias2[2] = {-0.025F, 0.1F};
    infr_tensor in16_t, dense16_t, dw16_t, mid16_t, mid2_16_t, pool16_t, mean16_t, w2_16_t;
    infr_tensor row16_t, out16_t;
    infr_tensor in32_t, dense32_t, dw32_t, mid32_t, mid2_32_t, pool32_t, mean32_t, w2_32_t;
    infr_tensor row32_t, out32_t;
    infr_conv2d_params dense, depthwise;
    infr_pool_params pool;
    infr_matmul_params mm;
    infr_workspace ws16, ws32;
    infr_status status;

    k9_fill_f16(in16, 32U, 11U, 0.25F);
    k9_fill_f16(dense16, 36U, 12U, 0.2F);
    k9_fill_f16(dw16, 18U, 13U, 0.2F);
    k9_fill_f16(w2_16, 4U, 14U, 0.2F);
    k9_decode(in16, in32, 32U);
    k9_decode(dense16, dense32, 36U);
    k9_decode(dw16, dw32, 18U);
    k9_decode(w2_16, w2_32, 4U);

    status = k9_bind(&in16_t, in16, INFR_DTYPE_F16, 4U, in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&dense16_t, dense16, INFR_DTYPE_F16, 4U, dense_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&dw16_t, dw16, INFR_DTYPE_F16, 4U, dw_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&mid16_t, mid16, INFR_DTYPE_F16, 4U, mid_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&mid2_16_t, mid2_16, INFR_DTYPE_F16, 4U, mid_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&pool16_t, pool16, INFR_DTYPE_F16, 4U, pool_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&mean16_t, mean16, INFR_DTYPE_F16, 4U, mean_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&w2_16_t, w2_16, INFR_DTYPE_F16, 2U, w2_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&row16_t, mean16, INFR_DTYPE_F16, 2U, row_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&out16_t, out16, INFR_DTYPE_F16, 2U, out_dims);
    if (status != INFR_OK) return status;
    status = k9_workspace(&ws16, ws16_bytes, sizeof ws16_bytes);
    if (status != INFR_OK) return status;

    dense = k9_conv_params(3U, 3U, 1U, 2U, 2U, 1U);
    depthwise = k9_conv_params(3U, 3U, 1U, 2U, 2U, 2U);
    status = infr_conv2d_f32(&in16_t, &dense16_t, bias1, &dense, &mid16_t, &ws16);
    if (status != INFR_OK) return status;
    status = infr_conv2d_f32(&mid16_t, &dw16_t, bias2, &depthwise, &mid2_16_t, &ws16);
    if (status != INFR_OK) return status;
    status = k9_relu(relu16, mid2_16, 32U);
    if (status != INFR_OK) return status;
    memset(&pool, 0, sizeof pool);
    pool.kernel_h = 2U;
    pool.kernel_w = 2U;
    pool.stride_h = 2U;
    pool.stride_w = 2U;
    pool.channels = 2U;
    status = infr_max_pool2d_f32(&mid2_16_t, &pool, &pool16_t, &ws16);
    if (status != INFR_OK) return status;
    status = infr_mean_hw_f32(&pool16_t, &mean16_t, &ws16);
    if (status != INFR_OK) return status;
    memset(&mm, 0, sizeof mm);
    status = infr_matmul_f32(&row16_t, &w2_16_t, &mm, &out16_t, &ws16);
    if (status != INFR_OK) return status;

    status = k9_bind(&in32_t, in32, INFR_DTYPE_F32, 4U, in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&dense32_t, dense32, INFR_DTYPE_F32, 4U, dense_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&dw32_t, dw32, INFR_DTYPE_F32, 4U, dw_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&mid32_t, mid32, INFR_DTYPE_F32, 4U, mid_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&mid2_32_t, mid2_32, INFR_DTYPE_F32, 4U, mid_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&pool32_t, pool32, INFR_DTYPE_F32, 4U, pool_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&mean32_t, mean32, INFR_DTYPE_F32, 4U, mean_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&w2_32_t, w2_32, INFR_DTYPE_F32, 2U, w2_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&row32_t, mean32, INFR_DTYPE_F32, 2U, row_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&out32_t, out32, INFR_DTYPE_F32, 2U, out_dims);
    if (status != INFR_OK) return status;
    status = k9_workspace(&ws32, ws32_bytes, sizeof ws32_bytes);
    if (status != INFR_OK) return status;

    status = infr_conv2d_f32(&in32_t, &dense32_t, bias1, &dense, &mid32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_conv2d_f32(&mid32_t, &dw32_t, bias2, &depthwise, &mid2_32_t, &ws32);
    if (status != INFR_OK) return status;
    status = k9_relu(relu32, mid2_32, 32U);
    if (status != INFR_OK) return status;
    status = infr_max_pool2d_f32(&mid2_32_t, &pool, &pool32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_mean_hw_f32(&pool32_t, &mean32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_matmul_f32(&row32_t, &w2_32_t, &mm, &out32_t, &ws32);
    if (status != INFR_OK) return status;

    (void)k9_compare(out32, out16, 2U, 0U, result);
    return INFR_OK;
}

static infr_status k9_speech(infr_kernel_desc *relu16, infr_kernel_desc *relu32,
                             kat_fp16_result *result) {
    const uint32_t in_dims[4] = {1U, 4U, 4U, 1U};
    const uint32_t f1_dims[4] = {2U, 3U, 3U, 1U};
    const uint32_t c1_dims[4] = {1U, 4U, 4U, 2U};
    const uint32_t pool_dims[4] = {1U, 1U, 1U, 2U};
    const uint32_t w2_dims[2] = {2U, 3U};
    const uint32_t row_dims[2] = {1U, 2U};
    const uint32_t logits_dims[2] = {1U, 3U};
    static uint16_t in16[16], f1_16[18], w2_16[6], c1_16[32], pool16[2], logits16[3], probs16[3];
    static float in32[16], f1_32[18], w2_32[6], c1_32[32], pool32[2], logits32[3], probs32[3];
    static uint8_t ws16_bytes[512], ws32_bytes[512];
    const float bias1[2] = {0.125F, -0.25F};
    infr_tensor in16_t, f1_16_t, c1_16_t, pool16_t, row16_t, w2_16_t, logits16_t, probs16_t;
    infr_tensor in32_t, f1_32_t, c1_32_t, pool32_t, row32_t, w2_32_t, logits32_t, probs32_t;
    infr_conv2d_params conv;
    infr_matmul_params mm;
    infr_softmax_params sm;
    infr_workspace ws16, ws32;
    infr_status status;

    k9_fill_f16(in16, 16U, 21U, 0.25F);
    k9_fill_f16(f1_16, 18U, 22U, 0.1F);
    k9_fill_f16(w2_16, 6U, 23U, 0.2F);
    k9_decode(in16, in32, 16U);
    k9_decode(f1_16, f1_32, 18U);
    k9_decode(w2_16, w2_32, 6U);

    status = k9_bind(&in16_t, in16, INFR_DTYPE_F16, 4U, in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&f1_16_t, f1_16, INFR_DTYPE_F16, 4U, f1_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&c1_16_t, c1_16, INFR_DTYPE_F16, 4U, c1_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&pool16_t, pool16, INFR_DTYPE_F16, 4U, pool_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&row16_t, pool16, INFR_DTYPE_F16, 2U, row_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&w2_16_t, w2_16, INFR_DTYPE_F16, 2U, w2_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&logits16_t, logits16, INFR_DTYPE_F16, 2U, logits_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&probs16_t, probs16, INFR_DTYPE_F16, 2U, logits_dims);
    if (status != INFR_OK) return status;
    status = k9_workspace(&ws16, ws16_bytes, sizeof ws16_bytes);
    if (status != INFR_OK) return status;

    conv = k9_conv_params(3U, 3U, 1U, 1U, 2U, 1U);
    status = infr_conv2d_f32(&in16_t, &f1_16_t, bias1, &conv, &c1_16_t, &ws16);
    if (status != INFR_OK) return status;
    status = k9_relu(relu16, c1_16, 32U);
    if (status != INFR_OK) return status;
    status = infr_mean_hw_f32(&c1_16_t, &pool16_t, &ws16);
    if (status != INFR_OK) return status;
    memset(&mm, 0, sizeof mm);
    status = infr_matmul_f32(&row16_t, &w2_16_t, &mm, &logits16_t, &ws16);
    if (status != INFR_OK) return status;
    memset(&sm, 0, sizeof sm);
    sm.axis = 1U;
    status = infr_softmax_f32(&logits16_t, &sm, &probs16_t, &ws16);
    if (status != INFR_OK) return status;

    status = k9_bind(&in32_t, in32, INFR_DTYPE_F32, 4U, in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&f1_32_t, f1_32, INFR_DTYPE_F32, 4U, f1_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&c1_32_t, c1_32, INFR_DTYPE_F32, 4U, c1_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&pool32_t, pool32, INFR_DTYPE_F32, 4U, pool_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&row32_t, pool32, INFR_DTYPE_F32, 2U, row_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&w2_32_t, w2_32, INFR_DTYPE_F32, 2U, w2_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&logits32_t, logits32, INFR_DTYPE_F32, 2U, logits_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&probs32_t, probs32, INFR_DTYPE_F32, 2U, logits_dims);
    if (status != INFR_OK) return status;
    status = k9_workspace(&ws32, ws32_bytes, sizeof ws32_bytes);
    if (status != INFR_OK) return status;

    status = infr_conv2d_f32(&in32_t, &f1_32_t, bias1, &conv, &c1_32_t, &ws32);
    if (status != INFR_OK) return status;
    status = k9_relu(relu32, c1_32, 32U);
    if (status != INFR_OK) return status;
    status = infr_mean_hw_f32(&c1_32_t, &pool32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_matmul_f32(&row32_t, &w2_32_t, &mm, &logits32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_softmax_f32(&logits32_t, &sm, &probs32_t, &ws32);
    if (status != INFR_OK) return status;

    (void)k9_compare(probs32, probs16, 3U, 3U, result);
    return INFR_OK;
}

static infr_status k9_detection_segmentation(infr_kernel_desc *relu16,
                                             infr_kernel_desc *relu32,
                                             kat_fp16_result *result) {
    const uint32_t in_dims[4] = {1U, 4U, 4U, 2U};
    const uint32_t filter_dims[4] = {2U, 3U, 3U, 2U};
    const uint32_t up_dims[4] = {1U, 8U, 8U, 2U};
    const uint32_t cat_dims[4] = {1U, 8U, 8U, 4U};
    const uint32_t head_dims[4] = {2U, 1U, 1U, 4U};
    const uint32_t out_dims[4] = {1U, 8U, 8U, 2U};
    static uint16_t in16[32], filter16[36], skip16[128], head16[8];
    static uint16_t mid16[32], up16[128], cat16[256], out16[128];
    static float in32[32], filter32[36], skip32[128], head32[8];
    static float mid32[32], up32[128], cat32[256], out32[128];
    static uint8_t ws16_bytes[1024], ws32_bytes[1024];
    const float bias1[2] = {0.04F, -0.06F};
    const float bias2[2] = {-0.02F, 0.08F};
    infr_tensor in16_t, filter16_t, mid16_t, up16_t, skip16_t, cat16_t, head16_t, out16_t;
    infr_tensor in32_t, filter32_t, mid32_t, up32_t, skip32_t, cat32_t, head32_t, out32_t;
    const infr_tensor *cat16_inputs[2];
    const infr_tensor *cat32_inputs[2];
    infr_conv2d_params conv, head;
    infr_resize_params resize;
    infr_concat_params cat;
    infr_workspace ws16, ws32;
    infr_status status;

    k9_fill_f16(in16, 32U, 21U, 0.2F);
    k9_fill_f16(filter16, 36U, 22U, 0.15F);
    k9_fill_f16(skip16, 128U, 23U, 0.1F);
    k9_fill_f16(head16, 8U, 24U, 0.2F);
    k9_decode(in16, in32, 32U);
    k9_decode(filter16, filter32, 36U);
    k9_decode(skip16, skip32, 128U);
    k9_decode(head16, head32, 8U);

    status = k9_bind(&in16_t, in16, INFR_DTYPE_F16, 4U, in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&filter16_t, filter16, INFR_DTYPE_F16, 4U, filter_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&mid16_t, mid16, INFR_DTYPE_F16, 4U, in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&up16_t, up16, INFR_DTYPE_F16, 4U, up_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&skip16_t, skip16, INFR_DTYPE_F16, 4U, up_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&cat16_t, cat16, INFR_DTYPE_F16, 4U, cat_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&head16_t, head16, INFR_DTYPE_F16, 4U, head_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&out16_t, out16, INFR_DTYPE_F16, 4U, out_dims);
    if (status != INFR_OK) return status;
    status = k9_workspace(&ws16, ws16_bytes, sizeof ws16_bytes);
    if (status != INFR_OK) return status;

    conv = k9_conv_params(3U, 3U, 1U, 2U, 2U, 1U);
    status = infr_conv2d_f32(&in16_t, &filter16_t, bias1, &conv, &mid16_t, &ws16);
    if (status != INFR_OK) return status;
    status = k9_relu(relu16, mid16, 32U);
    if (status != INFR_OK) return status;
    memset(&resize, 0, sizeof resize);
    resize.rank = 4U;
    resize.out_dims[0] = 1;
    resize.out_dims[1] = 8;
    resize.out_dims[2] = 8;
    resize.out_dims[3] = 2;
    resize.mode = INFR_RESIZE_BILINEAR;
    status = infr_resize_f32(&mid16_t, &resize, &up16_t);
    if (status != INFR_OK) return status;
    cat16_inputs[0] = &up16_t;
    cat16_inputs[1] = &skip16_t;
    memset(&cat, 0, sizeof cat);
    cat.axis = 3U;
    cat.input_count = 2U;
    status = infr_concat_f32(cat16_inputs, &cat, &cat16_t, &ws16);
    if (status != INFR_OK) return status;
    head = k9_conv_params(1U, 1U, 0U, 4U, 2U, 1U);
    status = infr_conv2d_f32(&cat16_t, &head16_t, bias2, &head, &out16_t, &ws16);
    if (status != INFR_OK) return status;

    status = k9_bind(&in32_t, in32, INFR_DTYPE_F32, 4U, in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&filter32_t, filter32, INFR_DTYPE_F32, 4U, filter_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&mid32_t, mid32, INFR_DTYPE_F32, 4U, in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&up32_t, up32, INFR_DTYPE_F32, 4U, up_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&skip32_t, skip32, INFR_DTYPE_F32, 4U, up_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&cat32_t, cat32, INFR_DTYPE_F32, 4U, cat_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&head32_t, head32, INFR_DTYPE_F32, 4U, head_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&out32_t, out32, INFR_DTYPE_F32, 4U, out_dims);
    if (status != INFR_OK) return status;
    status = k9_workspace(&ws32, ws32_bytes, sizeof ws32_bytes);
    if (status != INFR_OK) return status;

    status = infr_conv2d_f32(&in32_t, &filter32_t, bias1, &conv, &mid32_t, &ws32);
    if (status != INFR_OK) return status;
    status = k9_relu(relu32, mid32, 32U);
    if (status != INFR_OK) return status;
    status = infr_resize_f32(&mid32_t, &resize, &up32_t);
    if (status != INFR_OK) return status;
    cat32_inputs[0] = &up32_t;
    cat32_inputs[1] = &skip32_t;
    status = infr_concat_f32(cat32_inputs, &cat, &cat32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_conv2d_f32(&cat32_t, &head32_t, bias2, &head, &out32_t, &ws32);
    if (status != INFR_OK) return status;

    (void)k9_compare(out32, out16, 128U, 1U, result);
    return INFR_OK;
}

static infr_status k9_decoder(kat_fp16_result *result) {
    const uint32_t table_dims[2] = {4U, 4U};
    const uint32_t token_dims[2] = {2U, 4U};
    const uint32_t weight_dims[1] = {4U};
    const uint32_t rope_in_dims[3] = {2U, 1U, 4U};
    const uint32_t angle_dims[2] = {2U, 4U};
    const uint32_t qkv_dims[3] = {1U, 2U, 4U};
    const uint32_t attn_dims[2] = {2U, 4U};
    const uint32_t proj_dims[2] = {4U, 2U};
    const uint32_t logits_dims[2] = {2U, 2U};
    static uint16_t table16[16], norm16[4], cos16[8], sin16[8], proj16[8];
    static uint16_t emb16[8], rms16[8], rope16[8], attn16[8], logits16[4], probs16[4];
    static float table32[16], norm32[4], cos32[8], sin32[8], proj32[8];
    static float emb32[8], rms32[8], rope32[8], attn32[8], logits32[4], probs32[4];
    static uint8_t ws16_bytes[512], ws32_bytes[512];
    const int32_t indices[2] = {1, 3};
    infr_embedding_params embp;
    infr_rms_norm_params rmsp;
    infr_rope_params ropep;
    infr_attention_params attnp;
    infr_matmul_params mm;
    infr_softmax_params sm;
    infr_tensor table16_t, norm16_t, cos16_t, sin16_t, proj16_t;
    infr_tensor emb16_t, rms16_t, rope_in16_t, rope16_t, qkv16_t, attn16_t, attn_out16_t;
    infr_tensor logits16_t, probs16_t;
    infr_tensor table32_t, norm32_t, cos32_t, sin32_t, proj32_t;
    infr_tensor emb32_t, rms32_t, rope_in32_t, rope32_t, qkv32_t, attn32_t, attn_out32_t;
    infr_tensor logits32_t, probs32_t;
    infr_workspace ws16, ws32;
    infr_status status;

    k9_fill_f16(table16, 16U, 31U, 0.2F);
    k9_fill_f16(norm16, 4U, 32U, 0.5F);
    k9_fill_f16(cos16, 8U, 33U, 0.5F);
    k9_fill_f16(sin16, 8U, 34U, 0.5F);
    k9_fill_f16(proj16, 8U, 35U, 0.2F);
    k9_decode(table16, table32, 16U);
    k9_decode(norm16, norm32, 4U);
    k9_decode(cos16, cos32, 8U);
    k9_decode(sin16, sin32, 8U);
    k9_decode(proj16, proj32, 8U);

    status = k9_bind(&table16_t, table16, INFR_DTYPE_F16, 2U, table_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&norm16_t, norm16, INFR_DTYPE_F16, 1U, weight_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&cos16_t, cos16, INFR_DTYPE_F16, 2U, angle_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&sin16_t, sin16, INFR_DTYPE_F16, 2U, angle_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&proj16_t, proj16, INFR_DTYPE_F16, 2U, proj_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&emb16_t, emb16, INFR_DTYPE_F16, 2U, token_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&rms16_t, rms16, INFR_DTYPE_F16, 2U, token_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&rope_in16_t, rms16, INFR_DTYPE_F16, 3U, rope_in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&rope16_t, rope16, INFR_DTYPE_F16, 3U, rope_in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&qkv16_t, rope16, INFR_DTYPE_F16, 3U, qkv_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&attn16_t, attn16, INFR_DTYPE_F16, 3U, qkv_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&attn_out16_t, attn16, INFR_DTYPE_F16, 2U, attn_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&logits16_t, logits16, INFR_DTYPE_F16, 2U, logits_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&probs16_t, probs16, INFR_DTYPE_F16, 2U, logits_dims);
    if (status != INFR_OK) return status;
    status = k9_workspace(&ws16, ws16_bytes, sizeof ws16_bytes);
    if (status != INFR_OK) return status;

    memset(&embp, 0, sizeof embp);
    embp.tokens = 2U;
    memset(&rmsp, 0, sizeof rmsp);
    rmsp.epsilon = 1.0e-5F;
    memset(&ropep, 0, sizeof ropep);
    ropep.positions = 2U;
    memset(&attnp, 0, sizeof attnp);
    attnp.heads = 1U;
    attnp.scale = 0.5F;
    attnp.causal = 1U;
    memset(&mm, 0, sizeof mm);
    memset(&sm, 0, sizeof sm);
    sm.axis = 1U;

    status = infr_embedding_f32(&table16_t, indices, &embp, &emb16_t);
    if (status != INFR_OK) return status;
    status = infr_rms_norm_f32(&emb16_t, &norm16_t, &rmsp, &rms16_t, &ws16);
    if (status != INFR_OK) return status;
    status = infr_rope_f32(&rope_in16_t, &cos16_t, &sin16_t, &ropep, &rope16_t, &ws16);
    if (status != INFR_OK) return status;
    status = infr_attention_f32(&qkv16_t, &qkv16_t, &qkv16_t, &attnp, &attn16_t, &ws16);
    if (status != INFR_OK) return status;
    status = infr_matmul_f32(&attn_out16_t, &proj16_t, &mm, &logits16_t, &ws16);
    if (status != INFR_OK) return status;
    status = infr_softmax_f32(&logits16_t, &sm, &probs16_t, &ws16);
    if (status != INFR_OK) return status;

    status = k9_bind(&table32_t, table32, INFR_DTYPE_F32, 2U, table_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&norm32_t, norm32, INFR_DTYPE_F32, 1U, weight_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&cos32_t, cos32, INFR_DTYPE_F32, 2U, angle_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&sin32_t, sin32, INFR_DTYPE_F32, 2U, angle_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&proj32_t, proj32, INFR_DTYPE_F32, 2U, proj_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&emb32_t, emb32, INFR_DTYPE_F32, 2U, token_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&rms32_t, rms32, INFR_DTYPE_F32, 2U, token_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&rope_in32_t, rms32, INFR_DTYPE_F32, 3U, rope_in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&rope32_t, rope32, INFR_DTYPE_F32, 3U, rope_in_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&qkv32_t, rope32, INFR_DTYPE_F32, 3U, qkv_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&attn32_t, attn32, INFR_DTYPE_F32, 3U, qkv_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&attn_out32_t, attn32, INFR_DTYPE_F32, 2U, attn_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&logits32_t, logits32, INFR_DTYPE_F32, 2U, logits_dims);
    if (status != INFR_OK) return status;
    status = k9_bind(&probs32_t, probs32, INFR_DTYPE_F32, 2U, logits_dims);
    if (status != INFR_OK) return status;
    status = k9_workspace(&ws32, ws32_bytes, sizeof ws32_bytes);
    if (status != INFR_OK) return status;

    status = infr_embedding_f32(&table32_t, indices, &embp, &emb32_t);
    if (status != INFR_OK) return status;
    status = infr_rms_norm_f32(&emb32_t, &norm32_t, &rmsp, &rms32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_rope_f32(&rope_in32_t, &cos32_t, &sin32_t, &ropep, &rope32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_attention_f32(&qkv32_t, &qkv32_t, &qkv32_t, &attnp, &attn32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_matmul_f32(&attn_out32_t, &proj32_t, &mm, &logits32_t, &ws32);
    if (status != INFR_OK) return status;
    status = infr_softmax_f32(&logits32_t, &sm, &probs32_t, &ws32);
    if (status != INFR_OK) return status;

    (void)k9_compare(probs32, probs16, 4U, 2U, result);
    return INFR_OK;
}

int kat_fp16_run(kat_fp16_result *result) {
    const infr_kernel_desc *relu16;
    const infr_kernel_desc *relu32;
    infr_status status;

    if (result == NULL) {
        return (int)INFR_ERR_INVALID_ARGUMENT;
    }
    memset(result, 0, sizeof *result);
    result->mismatched = ~0U;
    result->compared = 1U;
    result->missing = 0U;

    status = infr_kernel_register_scalar();
    if (status != INFR_OK) {
        return (int)status;
    }
    relu16 = infr_kernel_find("relu", INFR_DTYPE_F16, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    relu32 = infr_kernel_find("relu", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    if (relu16 == NULL || relu32 == NULL) {
        result->missing = 1U;
        return (int)INFR_ERR_NOT_IMPLEMENTED;
    }

    status = k9_vision((infr_kernel_desc *)relu16, (infr_kernel_desc *)relu32, result);
    if (status != INFR_OK) return (int)status;
    if (result->mismatched != ~0U) return (int)INFR_OK;
    status = k9_speech((infr_kernel_desc *)relu16, (infr_kernel_desc *)relu32, result);
    if (status != INFR_OK) return (int)status;
    if (result->mismatched != ~0U) return (int)INFR_OK;
    status = k9_detection_segmentation((infr_kernel_desc *)relu16,
                                       (infr_kernel_desc *)relu32, result);
    if (status != INFR_OK) return (int)status;
    if (result->mismatched != ~0U) return (int)INFR_OK;
    status = k9_decoder(result);
    return (int)status;
}
