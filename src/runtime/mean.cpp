// Conan::ImportStart
#include <cmath>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Global average pooling as an L2 composition: `sum`, then `scale`.
 * @brief [zh] 全局平均池化作为 L2 组合：先 `sum`，再 `scale`。
 * @since 0.1.0
 */

/* The plane is gathered into scratch first because the plane of one channel is not
 * contiguous in NHWC: the channel stride is `channels`. Gathering is the only
 * shape-dependent work; the reduction and the multiply both come from the registry,
 * so this operator contains no arithmetic of its own.
 *
 * 先把一个通道的平面 gather 进临时缓冲，因为 NHWC 下单个通道的平面并不连续（通道步长
 * 是 `channels`）。gather 是唯一依赖 shape 的活；归约与乘法都来自注册表，所以本算子
 * 自己没有任何算术。 */

/**
 * @brief [en] Global average pooling: mean over H and W, per channel.
 * @brief [zh] 全局平均池化：对 H、W 求均值，逐通道。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_mean_hw_f32(const infr_tensor* input, infr_tensor* output, infr_workspace* workspace) {
    if (input == nullptr || output == nullptr || workspace == nullptr || input->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (input->shape.rank != 4U || output->shape.rank != 4U) {
        return INFR_ERR_UNSUPPORTED;
    }
    const bool f32_pair = infr_detail::is_f32(input) && infr_detail::is_f32(output);
    const bool f16_pair = input->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    const bool i8_pair = input->dtype == INFR_DTYPE_I8 && output->dtype == INFR_DTYPE_I8;
    if (!f32_pair && !f16_pair && !i8_pair) {
        return INFR_ERR_UNSUPPORTED;
    }
    float quant_scale = 1.0F;
    int32_t quant_zero = 0;
    if (i8_pair) {
        if (input->quant.kind != INFR_QUANT_PER_TENSOR || output->quant.kind != INFR_QUANT_PER_TENSOR ||
            !(input->quant.scale > 0.0F) || !infr_detail::same_quant_mapping(input->quant, output->quant)) {
            return INFR_ERR_UNSUPPORTED;
        }
        quant_scale = input->quant.scale;
        quant_zero = input->quant.zero_point;
    }
    if (input->shape.dims[0] != 1U || output->shape.dims[0] != 1U) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t in_h = input->shape.dims[1];
    const uint32_t in_w = input->shape.dims[2];
    const uint32_t channels = input->shape.dims[3];
    if (output->shape.dims[1] != 1U || output->shape.dims[2] != 1U || output->shape.dims[3] != channels) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    infr_status status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* reduce = infr_kernel_find_best("sum", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* scale = infr_kernel_find_best("scale", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (reduce == nullptr || scale == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    const size_t mark = infr_workspace_mark(workspace);
    const uint32_t plane_len = in_h * in_w;
    void* plane_raw = nullptr;
    status =
        infr_workspace_alloc(workspace, static_cast<size_t>(plane_len) * sizeof(float), alignof(float), &plane_raw);
    if (status != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return status;
    }

    auto* plane = static_cast<float*>(plane_raw);
    const auto* in = f16_pair ? nullptr : (i8_pair ? nullptr : static_cast<const float*>(input->data));
    const auto* in16 = f16_pair ? static_cast<const uint16_t*>(input->data) : nullptr;
    const auto* in8 = i8_pair ? static_cast<const int8_t*>(input->data) : nullptr;
    auto* out = f16_pair ? nullptr : (i8_pair ? nullptr : static_cast<float*>(output->data));
    auto* out16 = f16_pair ? static_cast<uint16_t*>(output->data) : nullptr;
    auto* out8 = i8_pair ? static_cast<int8_t*>(output->data) : nullptr;
    /* One division per channel, not one per element: the reciprocal is computed once
     * and both kernels then see only a multiply. */
    const float factor = 1.0F / static_cast<float>(plane_len);

    for (uint32_t channel = 0U; channel < channels; ++channel) {
        for (uint32_t i = 0U; i < plane_len; ++i) {
            const size_t at = (static_cast<size_t>(i) * channels) + channel;
            if (i8_pair) {
                plane[i] = (static_cast<float>(in8[at]) - static_cast<float>(quant_zero)) * quant_scale;
            } else if (f16_pair) {
                plane[i] = infr_f16_to_f32(in16[at]);
            } else {
                plane[i] = in[at];
            }
        }

        float total = 0.0F;
        const void* sum_inputs[1] = {plane};
        void* sum_output[1] = {&total};
        status = reduce->fn(sum_inputs, sum_output, plane_len, nullptr);
        if (status != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return status;
        }

        float scaled = 0.0F;
        const void* scale_inputs[2] = {&total, &factor};
        void* scale_output[1] = {&scaled};
        status = scale->fn(scale_inputs, scale_output, 1U, nullptr);
        if (status != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return status;
        }
        if (i8_pair) {
            const float quantized = roundf(scaled / quant_scale) + static_cast<float>(quant_zero);
            if (quantized <= -128.0F) {
                out8[channel] = static_cast<int8_t>(-128);
            } else if (quantized >= 127.0F) {
                out8[channel] = static_cast<int8_t>(127);
            } else {
                out8[channel] = static_cast<int8_t>(quantized);
            }
        } else if (f16_pair) {
            out16[channel] = infr_f16_from_f32(scaled);
        } else {
            out[channel] = scaled;
        }
    }

    return infr_workspace_release(workspace, mark);
}
