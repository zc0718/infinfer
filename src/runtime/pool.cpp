// Conan::ImportStart
#include <cmath>
#include <cstring>
#include <limits>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Max pooling as an L2 composition: gather a window, then the registered `max`.
 * @brief [zh] 最大池化作为 L2 组合：gather 一个窗口，再交给已注册的 `max`。
 * @since 0.1.0
 */

/* Two things here are easy to get wrong and are therefore written down where they
 * are implemented rather than only in the header:
 *
 *  1. padding contributes -infinity. A zero pad would beat every negative value in
 *     the window, so a row of zeros would leak into the result and max pooling would
 *     quietly become "max(x, 0)".
 *  2. padding must be smaller than the window, so no output position is entirely
 *     padding -- otherwise the honest answer is -infinity, which is almost never
 *     what the graph meant.
 *
 * 有两件事最容易写错，所以写在实现旁边而不是只在头里：
 *  1. 填充贡献负无穷。填 0 会赢过窗口里所有负值，于是结果里混进一行 0，最大池化就
 *     悄悄变成了 max(x, 0)。
 *  2. 填充必须小于窗口，保证没有哪个输出位置完全落在填充里——否则正确答案是负无穷，
 *     而那几乎从来不是图想要的。
 *
 * int8 joined on 2026-12-03 (G-335/G-336) and it changes rule 1 from "-infinity" to
 * "the dtype's smallest value": for int8 that is INT8_MIN. Zero is a **real value**
 * on an asymmetric range, so a zero pad would pool against a real 0 and produce a
 * plausible-looking wrong answer -- the same failure as fp32, one dtype further in.
 * The rest of the operator is dtype-blind: the window is gathered byte-wise and the
 * comparison stays inside the `max` kernel.
 *
 * int8 于 2026-12-03 加入，它把规则 1 从「负无穷」改写成「该 dtype 的最小值」：对
 * int8 就是 INT8_MIN。非对称区间上 0 是个**真实取值**，填 0 等于拿真正的 0 去争最大，
 * 得到一个看起来合理的错误答案——与 fp32 同一种失败，只是又深一层。算子的其余部分
 * 与 dtype 无关：窗口按字节 gather，比较仍然留在 `max` 内核里。 */

namespace {

struct pool_plan {
    uint32_t in_h;
    uint32_t in_w;
    uint32_t channels;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t kh;
    uint32_t kw;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t pad_h;
    uint32_t pad_w;
};

infr_status build_plan(const infr_tensor* input, const infr_pool_params* params, const infr_tensor* output,
                       pool_plan* plan) {
    if (input->shape.rank != 4U || output->shape.rank != 4U) {
        return INFR_ERR_UNSUPPORTED;
    }
    /* fp32 unquantised, or int8 under any monotone quantisation. The int8 arm does not
     * inspect `quant` on purpose: a window compares values inside one channel, and both
     * per-tensor and per-channel quantisation preserve order there, so the byte maximum
     * is the real maximum either way. Refusing a quant record the body never reads would
     * reject exactly the tensors this operator exists to pool.
     *
     * fp32 未量化，或 int8 配任意保序量化。int8 这一支**故意**不看 `quant`：窗口只在
     * 同一个通道内比较，而逐张量与逐通道量化在那里都保序，所以两种情况下字节最大值都是
     * 实值最大值。拒绝一个本来就没人读的量化记录，等于把这个算子本该池化的张量挡在门外。 */
    const bool input_ok = infr_detail::is_f32(input) || input->dtype == INFR_DTYPE_I8 || input->dtype == INFR_DTYPE_F16;
    const bool output_ok =
        infr_detail::is_f32(output) || output->dtype == INFR_DTYPE_I8 || output->dtype == INFR_DTYPE_F16;
    if (!input_ok || !output_ok || input->dtype != output->dtype) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (!infr_detail::same_quant_mapping(input->quant, output->quant)) {
        /* The window is gathered and pooled in bytes, so the output has to speak the same byte
         * language as the input; TFLite's `MAX_POOL_2D` requires exactly this (G-339).
         *
         * 窗口是按字节 gather 并池化的，所以输出必须与输入说同一种字节语言；TFLite 的
         * `MAX_POOL_2D` 正是这样要求的（G-339）。 */
        return INFR_ERR_UNSUPPORTED;
    }
    if (input->shape.dims[0] != 1U || output->shape.dims[0] != 1U) {
        return INFR_ERR_UNSUPPORTED;
    }

    plan->in_h = input->shape.dims[1];
    plan->in_w = input->shape.dims[2];
    plan->channels = input->shape.dims[3];
    plan->kh = params->kernel_h;
    plan->kw = params->kernel_w;
    plan->stride_h = params->stride_h;
    plan->stride_w = params->stride_w;
    plan->pad_h = params->pad_h;
    plan->pad_w = params->pad_w;

    if (params->channels != plan->channels || output->shape.dims[3] != plan->channels) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* No output position may be entirely padding. */
    if (plan->kh == 0U || plan->kw == 0U || plan->pad_h >= plan->kh || plan->pad_w >= plan->kw) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    uint32_t out_h = 0U;
    uint32_t out_w = 0U;
    infr_status status = infr_detail::out_extent(plan->in_h, plan->kh, plan->pad_h, plan->stride_h, &out_h);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_detail::out_extent(plan->in_w, plan->kw, plan->pad_w, plan->stride_w, &out_w);
    if (status != INFR_OK) {
        return status;
    }
    if (output->shape.dims[1] != out_h || output->shape.dims[2] != out_w) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    plan->out_h = out_h;
    plan->out_w = out_w;
    return INFR_OK;
}

} // namespace

/**
 * @brief [en] Output shape of a pooling operator.
 * @brief [zh] 池化算子的输出形状。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_max_pool2d_output_shape(const infr_pool_params* params, const infr_shape* input_shape,
                                         infr_shape* out_shape) {
    if (params == nullptr || input_shape == nullptr || out_shape == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (input_shape->rank != 4U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (params->kernel_h == 0U || params->kernel_w == 0U || params->pad_h >= params->kernel_h ||
        params->pad_w >= params->kernel_w) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    uint32_t out_h = 0U;
    uint32_t out_w = 0U;
    infr_status status =
        infr_detail::out_extent(input_shape->dims[1], params->kernel_h, params->pad_h, params->stride_h, &out_h);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_detail::out_extent(input_shape->dims[2], params->kernel_w, params->pad_w, params->stride_w, &out_w);
    if (status != INFR_OK) {
        return status;
    }
    const uint32_t dims[4] = {1U, out_h, out_w, params->channels};
    return infr_shape_init(out_shape, 4U, dims);
}

/**
 * @brief [en] fp32 max pooling over an NHWC tensor.
 * @brief [zh] 在 NHWC 张量上做 fp32 最大池化。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_max_pool2d_f32(const infr_tensor* input, const infr_pool_params* params, infr_tensor* output,
                                infr_workspace* workspace) {
    if (input == nullptr || params == nullptr || output == nullptr || workspace == nullptr || input->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    pool_plan plan{};
    infr_status status = build_plan(input, params, output, &plan);
    if (status != INFR_OK) {
        return status;
    }

    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    /* One element width for the pointers, one dtype for the lookup: the `max` kernel reads
     * its count in elements, so the gather below speaks bytes and the kernel stays as it is.
     *
     * 指针用一个元素宽度，查表用一个 dtype：`max` 内核按元素收计数，所以下面的 gather
     * 只说字节，内核保持原样。 */
    const infr_dtype element_dtype = output->dtype;
    const size_t element_bytes = infr_dtype_size(element_dtype);
    const infr_kernel_desc* reduce = infr_kernel_find_best("max", element_dtype, INFR_QUANT_NONE);
    if (reduce == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    const size_t mark = infr_workspace_mark(workspace);
    const size_t window_len = static_cast<size_t>(plan.kh) * plan.kw;
    void* window_raw = nullptr;
    status = infr_workspace_alloc(workspace, window_len * element_bytes, alignof(float), &window_raw);
    if (status != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return status;
    }

    auto* window = static_cast<unsigned char*>(window_raw);
    const auto* in = static_cast<const unsigned char*>(input->data);
    auto* out = static_cast<unsigned char*>(output->data);
    /* The pad is the dtype's minimum, held in a local so its address can be the gather's
     * fallback source: `-inf` for fp32, `INT8_MIN` for int8 (never 0 -- see the file note).
     *
     * 填充值是该 dtype 的最小值，先放进局部变量，好让它的地址充当 gather 的兜底来源：
     * fp32 用 `-inf`，int8 用 `INT8_MIN`（绝不用 0——见文件顶部的说明）。 */
    const float pad_f32 = -std::numeric_limits<float>::infinity();
    const int8_t pad_i8 = std::numeric_limits<int8_t>::min();
    const uint16_t pad_f16 = infr_f16_from_f32(-std::numeric_limits<float>::infinity());
    const auto* pad = element_dtype == INFR_DTYPE_I8
                          ? reinterpret_cast<const unsigned char*>(&pad_i8)
                          : (element_dtype == INFR_DTYPE_F16 ? reinterpret_cast<const unsigned char*>(&pad_f16)
                                                             : reinterpret_cast<const unsigned char*>(&pad_f32));

    for (uint32_t oy = 0U; oy < plan.out_h; ++oy) {
        const int32_t base_y = static_cast<int32_t>(oy * plan.stride_h) - static_cast<int32_t>(plan.pad_h);
        for (uint32_t ox = 0U; ox < plan.out_w; ++ox) {
            const int32_t base_x = static_cast<int32_t>(ox * plan.stride_w) - static_cast<int32_t>(plan.pad_w);
            unsigned char* pixel =
                out + (((static_cast<size_t>(oy) * plan.out_w) + ox) * plan.channels * element_bytes);

            for (uint32_t channel = 0U; channel < plan.channels; ++channel) {
                /* Two spellings of the same tap copy, chosen once per channel on a value that does not
                 * change inside the loop. The fp32 path stores a `float` instead of calling
                 * `memcpy` with a **runtime** length, and the length is what cost: measured, a
                 * 4-byte `memcpy` whose size lives in a variable is 23.9 instructions against the
                 * typed store, i.e. about 70% of a pooling tap (gaps G-529/G-531). The generic path
                 * keeps `memcpy` because int8 needs 1 byte.
                 *
                 * 同一份抽头拷贝的两种写法，按"循环内不变的值"每通道选一次。fp32 路径用一次 `float`
                 * 存储代替带**运行期长度**的 `memcpy`，而贵的就是那个长度：实测 4 字节 `memcpy` 在长度
                 * 取自变量时比类型化存储多 23.9 条，约占池化每个抽头的 70%（gaps G-529/G-531）。
                 * 通用路径保留 `memcpy`，因为 int8 只要 1 字节。 */
                if (element_bytes == sizeof(float)) {
                    for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                        const int32_t iy = base_y + static_cast<int32_t>(ky);
                        for (uint32_t kx = 0U; kx < plan.kw; ++kx) {
                            const int32_t ix = base_x + static_cast<int32_t>(kx);
                            const float* source = &pad_f32;
                            if (iy >= 0 && ix >= 0 && iy < static_cast<int32_t>(plan.in_h) &&
                                ix < static_cast<int32_t>(plan.in_w)) {
                                const size_t pixel_index =
                                    (static_cast<size_t>(iy) * plan.in_w) + static_cast<size_t>(ix);
                                source = reinterpret_cast<const float*>(
                                    in + (((pixel_index * plan.channels) + channel) * element_bytes));
                            }
                            unsigned char* slot = window + (((static_cast<size_t>(ky) * plan.kw) + kx) * element_bytes);
                            *reinterpret_cast<float*>(slot) = *source;
                        }
                    }
                } else {
                    for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                        const int32_t iy = base_y + static_cast<int32_t>(ky);
                        for (uint32_t kx = 0U; kx < plan.kw; ++kx) {
                            const int32_t ix = base_x + static_cast<int32_t>(kx);
                            const unsigned char* source = pad;
                            if (iy >= 0 && ix >= 0 && iy < static_cast<int32_t>(plan.in_h) &&
                                ix < static_cast<int32_t>(plan.in_w)) {
                                const size_t pixel_index =
                                    (static_cast<size_t>(iy) * plan.in_w) + static_cast<size_t>(ix);
                                source = in + (((pixel_index * plan.channels) + channel) * element_bytes);
                            }
                            /* The element copy: `element_bytes` is 1 or 4, both buffers are the caller's,
                         * and the window slot was sized from the same value one line above -- so this is
                         * the bounded form of `memcpy`, not the length-confused one DS121708 exists to
                         * catch. The suppression is the same one `copy.c` and `transpose_conv.cpp` carry,
                         * for the same reason -- and, as in `transpose_conv.cpp`, it has to sit on the
                         * line that carries the call itself: DevSkim reads annotations line by line, so
                         * a two-line call annotated on its second line is not suppressed at all.
                         *
                         * 元素拷贝：`element_bytes` 是 1 或 4，两块缓冲区都归调用方，窗口槽也在上一行
                         * 按同一个值算好——这是 `memcpy` 的**有界**形态，不是 DS121708 要抓的那些长度混淆
                         * 的用法。压制注释与 `copy.c`、`transpose_conv.cpp` 里的是同一条，理由也相同——
                         * 并且与 `transpose_conv.cpp` 一样，它必须挂在**调用所在的那一行**上：DevSkim
                         * 逐行读注解，写成两行的调用只在第二行标注等于没标注。 */
                            unsigned char* slot = window + (((static_cast<size_t>(ky) * plan.kw) + kx) * element_bytes);
                            std::memcpy(slot, source, element_bytes); /* DevSkim: ignore DS121708 */
                        }
                    }
                }
                const void* reduce_inputs[1] = {window};
                void* reduce_output[1] = {pixel + (static_cast<size_t>(channel) * element_bytes)};
                status = reduce->fn(reduce_inputs, reduce_output, static_cast<uint32_t>(window_len), nullptr);
                if (status != INFR_OK) {
                    (void)infr_workspace_release(workspace, mark);
                    return status;
                }
            }
        }
    }

    return infr_workspace_release(workspace, mark);
}
