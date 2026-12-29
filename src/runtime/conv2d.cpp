// Conan::ImportStart
#include <cstdint>
#include <cstring>

#include <infinfer/runtime/backend.h>
#include <infinfer/runtime/graph.h>

#include "conv2d_internal.hpp"
#include "shape_internal.hpp"

/* The gather must stay inlined. `pixel_count` gives it a second call site and GCC then declines to
 * inline it: measured on 2026-12-10 by differencing the two instruction traces symbol by symbol,
 * this lambda alone grew by 667,714 instructions (cortex-a53, 3x3, C=64) while everything else
 * shrank -- pairing on a53 was a net loss for that one reason. Forcing it back in is worth -7.8% on
 * `cortex-a55` (0.3726 -> 0.3434 instructions per MAC) and -3.9% on `cortex-a53` (0.7425 ->
 * 0.7134), and the output is bit-identical (checksum -1610340897 on both grounds).
 *
 * gather 必须保持内联。`pixel_count` 给了它第二个调用点，GCC 于是不再内联：2026-12-10 逐符号差分
 * 实测，仅这个 lambda 就长了 667,714 条指令（cortex-a53，3×3，C=64），其余各项都在缩小——a53 上成对
 * 净亏的唯一原因就是它。强制内联回来值 **−7.8%**（a55，0.3726 → 0.3434 条/MAC）与 **−3.9%**
 * （a53，0.7425 → 0.7134），输出逐位相同（两腿校验和均为 −1610340897）。 */
#if defined(__GNUC__) || defined(__clang__)
#define INFR_CONV2D_ALWAYS_INLINE __attribute__((always_inline))
#else
#define INFR_CONV2D_ALWAYS_INLINE
#endif
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Convolution as an L2 composition: gather, dot product, bias add.
 * @brief [zh] 卷积作为 L2 组合：gather、点积、加偏置。
 * @since 0.1.0
 */

/* Why this file looks like three operators bolted together: it is three
 * operators bolted together, deliberately. The arithmetic is not written here
 * at all -- it is a call to the registered `fc` for the dot product and a call
 * to the registered `add` for the bias. What is written here is only the part
 * that needs shape: which input elements belong to which output pixel, and how
 * much scratch that takes.
 *
 * 本文件看起来像三个算子拼在一起，因为它就是故意的三段拼装：算术一行都不在这里
 * ——点积是对已注册 `fc` 的调用，偏置是对已注册 `add`
 * 的调用。这里写的只有真正需要 shape
 * 的那部分：哪些输入元素属于哪个输出像素，以及为此要借多少临时空间。 */

namespace infr_detail {

/* Everything derived from the tensors and the params, computed once and then
 * only read. Keeping it in one struct is what makes the validation impossible
 * to skip: the loop cannot run without a plan, and a plan cannot exist unless
 * every check passed. */
infr_status build_conv_plan(const infr_tensor* input, const infr_tensor* filter, const infr_conv2d_params* params,
                            const infr_tensor* output, conv_plan* plan) {
    if (input->shape.rank != 4U || filter->shape.rank != 4U || output->shape.rank != 4U) {
        return INFR_ERR_UNSUPPORTED; /* batch-first 3-D and NCHW are out of the
                                    subset */
    }
    if (input->shape.dims[0] != 1U || output->shape.dims[0] != 1U) {
        return INFR_ERR_UNSUPPORTED; /* batch 1 only */
    }

    plan->in_h = input->shape.dims[1];
    plan->in_w = input->shape.dims[2];
    plan->in_c = input->shape.dims[3];
    plan->out_c = output->shape.dims[3];
    plan->kh = params->kernel_h;
    plan->kw = params->kernel_w;
    plan->stride_h = params->stride_h;
    plan->stride_w = params->stride_w;
    plan->pad_h = params->pad_h;
    plan->pad_w = params->pad_w;
    /* A zero on the far side means "mirror the near side", which is what every
   * existing caller passes and what keeps this change backward compatible. The
   * field exists because TF's SAME padding pads one row more at the bottom when
   * an even kernel meets an odd input, and that extra output row cannot be
   * produced from a single `pad_h`.
   *
   * 远端为 0
   * 表示"与近端相同"，这正是所有既有调用者的行为，也是这次改动向后兼容的原因。字段
   * 的存在理由就是 TF 的 SAME 填充：偶数核配奇数输入时下侧多补一行，而单值
   * `pad_h` 产不出那 多出来的一行输出。 */
    plan->pad_bottom = params->pad_bottom != 0U ? params->pad_bottom : params->pad_h;
    plan->pad_right = params->pad_right != 0U ? params->pad_right : params->pad_w;
    plan->groups = params->groups;
    plan->input_zero_point = input->quant.zero_point;
    /* A zero means "dense", which is what every caller before this field existed meant; refusing
     * a zero outright would break those callers over a field they never wrote.
     *
     * 0 表示"稠密"，这正是这个字段存在之前所有调用者的意思；直接拒绝 0 会伤到那些从没写过
     * 这个字段的调用者。 */
    plan->dilation_h = params->dilation_h != 0U ? params->dilation_h : 1U;
    plan->dilation_w = params->dilation_w != 0U ? params->dilation_w : 1U;
    /* The gather still reads one tap per unit step, so a dilated window is *refused* rather than
     * answered with the wrong pixels. The geometry below is already written against the
     * effective kernel, so the only work left when the gather lands is the loop itself.
     *
     * 采集路径仍按单位步长取抽头，所以扩张窗口今天是**拒绝**，不是拿错像素作答。下面的几何
     * 已经按有效核算好，等采集落地时只剩循环本身。 */
    plan->dense_window = ((plan->dilation_h == 1U) && (plan->dilation_w == 1U)) ? 1U : 0U;

    if (params->in_channels != plan->in_c || params->out_channels != plan->out_c) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (plan->groups == 0U || (plan->in_c % plan->groups) != 0U || (plan->out_c % plan->groups) != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The subset the matrix declares: dense (1) and depthwise (in_channels). A
   * general grouped convolution is expressible but not promised, so it is
   * refused rather than half-supported. */
    if (plan->groups != 1U && plan->groups != plan->in_c) {
        return INFR_ERR_UNSUPPORTED;
    }
    plan->in_per_group = plan->in_c / plan->groups;
    plan->out_per_group = plan->out_c / plan->groups;

    /* The filter must agree with the params on every axis it can disagree about.
   */
    if (filter->shape.dims[0] != plan->out_c || filter->shape.dims[1] != plan->kh ||
        filter->shape.dims[2] != plan->kw || filter->shape.dims[3] != plan->in_per_group) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    uint32_t derived_h = 0U;
    uint32_t derived_w = 0U;
    /* The effective kernel, not the filter extent: a dilated window reaches `(k - 1) * d + 1`
     * pixels, and the output shape is defined by that reach.
     *
     * 用有效核而不是滤波器长度：扩张窗口覆盖 `(k - 1) * d + 1` 个像素，输出形状由这个跨度
     * 定义。 */
    const uint32_t eff_h = ((plan->kh - 1U) * plan->dilation_h) + 1U;
    const uint32_t eff_w = ((plan->kw - 1U) * plan->dilation_w) + 1U;
    infr_status status =
        infr_detail::out_extent_asym(plan->in_h, eff_h, plan->pad_h, plan->pad_bottom, plan->stride_h, &derived_h);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_detail::out_extent_asym(plan->in_w, eff_w, plan->pad_w, plan->pad_right, plan->stride_w, &derived_w);
    if (status != INFR_OK) {
        return status;
    }
    /* The caller's output descriptor has to match what the geometry says. A
   * mismatch is a graph bug, and writing anyway would silently shift the whole
   * feature map. */
    if (output->shape.dims[1] != derived_h || output->shape.dims[2] != derived_w) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    plan->out_h = derived_h;
    plan->out_w = derived_w;
    plan->window_len = plan->kh * plan->kw * plan->in_per_group;
    return INFR_OK;
}

/* Read one input element, or 0.0 when the coordinate falls in the padding: the
 * pad is zeros, so "outside" and "zero" are the same contribution and the dot
 * product never needs to know which it saw. */
float gather_one(const float* in, const conv_plan& plan, uint32_t channel, int32_t iy, int32_t ix) {
    if (iy < 0 || ix < 0 || iy >= static_cast<int32_t>(plan.in_h) || ix >= static_cast<int32_t>(plan.in_w)) {
        return 0.0F;
    }
    const uint32_t row = static_cast<uint32_t>(iy) * plan.in_w;
    const uint32_t pixel = row + static_cast<uint32_t>(ix);
    return in[(pixel * plan.in_c) + channel];
}

/* The int8 equivalent, and the reason padding is worth a comment here: in a
 * quantised tensor the value that means "zero" is the zero point, not the byte
 * 0. The operator only admits a zero point of 0 (see the header), so the two
 * coincide and this returns 0; if asymmetric inputs are ever admitted, this is
 * the line that has to change.
 *
 * int8
 * 的对应物，也是填充在这里值得写一条注释的原因：在量化张量里表示“零”的是零点，
 * 而不是字节 0。本算子只接受零点为 0（见头文件），两者因而重合、这里返回
 * 0；将来若 接纳非对称输入，就是这一行要改。 */
int8_t gather_one_i8(const int8_t* in, const conv_plan& plan, uint32_t channel, int32_t iy, int32_t ix) {
    if (iy < 0 || ix < 0 || iy >= static_cast<int32_t>(plan.in_h) || ix >= static_cast<int32_t>(plan.in_w)) {
        /* The padding value is the **quantised zero**, not the raw 0. With a
     * symmetric input they are the same byte, which is why raw 0 was right
     * until asymmetric inputs were supported; with a zero point of -128 they
     * differ, and filling raw 0 makes every edge pixel wrong by `zero_point *
     * (weights that read outside the image)`. The first version of this change
     * kept the raw 0 and corrected afterwards -- the independent reference
     * caught it, because that correction also applied to positions the
     * definition never reads.
     *
     * 填充值是**量化零**，不是原始的 0。对称输入时两者是同一个字节，所以"填
     * 0"一直是对的； 零点为 128 的偏移时它们不同，填原始 0 会让每个边缘像素都差
     * `零点 * (读到界外的权重)` ——这个改动的第一版保留了原始
     * 0、打算事后校正，独立的参考实现当场抓住了它。 */
        return static_cast<int8_t>(plan.input_zero_point);
    }
    const uint32_t row = static_cast<uint32_t>(iy) * plan.in_w;
    const uint32_t pixel = row + static_cast<uint32_t>(ix);
    return in[(static_cast<size_t>(pixel) * plan.in_c) + channel];
}

/* Per-output-channel requantization multiplier, `(input.scale * weight.scale) /
 * output.scale`. A per-tensor filter is the degenerate case and is read through
 * the same helper, so the inner loop never learns which scheme was declared.
 *
 * The ratio is computed in `double` from the three fp32 scales -- the
 * expression and the precision the reference uses -- and
 * `infr_quant_set_requant` then fills the exact fixed-point pair *and* the
 * portable float from that one number, so no caller can see two encodings that
 * disagree about which one to read. */
bool channel_multiplier(const infr_tensor& filter, const infr_tensor& input, const infr_tensor& output,
                        uint32_t channel, infr_quant* quant) {
    const float weight_scale =
        filter.quant.kind == INFR_QUANT_PER_CHANNEL ? filter.quant.channel_scales[channel] : filter.quant.scale;
    if (!(weight_scale > 0.0F)) {
        return false;
    }
    infr_quant_set_requant(quant, (static_cast<double>(input.quant.scale) * static_cast<double>(weight_scale)) /
                                      static_cast<double>(output.quant.scale));
    return quant->requant_multiplier > 0.0F;
}

struct Conv2dTraceWriter {
    infr_conv2d_trace* out;
    uint32_t path;
    uint32_t fallback_mask;

    explicit Conv2dTraceWriter(infr_conv2d_trace* trace)
        : out(trace), path(static_cast<uint32_t>(INFR_CONV2D_PATH_SCALAR)), fallback_mask(0U) {}

    ~Conv2dTraceWriter() {
        if (out != nullptr) {
            out->struct_size = static_cast<uint32_t>(sizeof(*out));
            out->version = INFR_CONV2D_TRACE_VERSION;
            out->path = path;
            out->fallback_mask = fallback_mask;
        }
    }

    void set_path(infr_conv2d_path value) { path = static_cast<uint32_t>(value); }
    void add_fallback(uint32_t bit) { fallback_mask |= bit; }
};

infr_status validate_conv2d_trace(const infr_conv2d_trace* trace) {
    if (trace == nullptr || trace->struct_size == 0U) {
        return INFR_OK;
    }
    if (trace->struct_size < static_cast<uint32_t>(sizeof(infr_conv2d_trace))) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((trace->version != 0U) && (trace->version != INFR_CONV2D_TRACE_VERSION)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return INFR_OK;
}

} // namespace infr_detail

/**
 * @brief [en] Output shape of a convolution, so callers do not re-derive it.
 * @brief [zh] 卷积的输出形状，免得每个调用方自己再推一遍。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_conv2d_output_shape(const infr_conv2d_params* params, const infr_shape* input_shape,
                                     infr_shape* out_shape) {
    if (params == nullptr || input_shape == nullptr || out_shape == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (input_shape->rank != 4U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    uint32_t out_h = 0U;
    uint32_t out_w = 0U;
    const uint32_t dil_h = params->dilation_h != 0U ? params->dilation_h : 1U;
    const uint32_t dil_w = params->dilation_w != 0U ? params->dilation_w : 1U;
    infr_status status = infr_detail::out_extent_asym(
        input_shape->dims[1], ((params->kernel_h - 1U) * dil_h) + 1U, params->pad_h,
        params->pad_bottom != 0U ? params->pad_bottom : params->pad_h, params->stride_h, &out_h);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_detail::out_extent_asym(input_shape->dims[2], ((params->kernel_w - 1U) * dil_w) + 1U, params->pad_w,
                                          params->pad_right != 0U ? params->pad_right : params->pad_w, params->stride_w,
                                          &out_w);
    if (status != INFR_OK) {
        return status;
    }
    const uint32_t dims[4] = {1U, out_h, out_w, params->out_channels};
    return infr_shape_init(out_shape, 4U, dims);
}

/**
 * @brief [en] fp32 convolution (dense or depthwise) over an NHWC tensor.
 * @brief [zh] 在 NHWC 张量上做 fp32 卷积（普通或逐通道）。
 * @since 0.1.0
 */
static infr_status conv2d_f32_impl(const infr_tensor* input, const infr_tensor* filter, const float* bias,
                                   const infr_conv2d_params* params, infr_tensor* output, infr_workspace* workspace,
                                   infr_conv2d_trace* trace) {
    infr_detail::Conv2dTraceWriter trace_out(trace);
    if (input == nullptr || filter == nullptr || params == nullptr || output == nullptr || workspace == nullptr ||
        input->data == nullptr || filter->data == nullptr || output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    /* The dtype gate is checked before the geometry on purpose: the documented
   * contract says an unsupported dtype answers UNSUPPORTED, and a caller whose
   * tensor is the wrong type should not first be told its filter shape is
   * wrong. That order is a promise the f32 tests already pin. */
    const bool f32_pair = infr_detail::is_f32(input) && infr_detail::is_f32(filter) && infr_detail::is_f32(output);
    const bool f16_pair =
        input->dtype == INFR_DTYPE_F16 && filter->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    if (!f32_pair && !f16_pair) {
        return INFR_ERR_UNSUPPORTED;
    }

    infr_detail::conv_plan plan{};
    infr_status status = infr_detail::build_conv_plan(input, filter, params, output, &plan);
    if (status != INFR_OK) {
        return status;
    }
    const bool pretiled = filter->quant.weight_layout == INFR_WEIGHT_K_MAJOR_TILE4;
    if (pretiled && f16_pair) {
        return INFR_ERR_UNSUPPORTED;
    }

    if (f16_pair) {
        trace_out.set_path(INFR_CONV2D_PATH_F16);
        /* FP16 is storage/IO only: gather each window into f32, expand the matching filter
         * rows into f32, let the registered f32 `fc`/`add` cells do the arithmetic, and round
         * each output element once. A per-channel loop covers dense, depthwise and dilated
         * geometry without duplicating the f32 path's batching tiers.
         *
         * FP16 仅作存储/IO：把窗口 gather 到 f32、把对应滤波器行展开到 f32，交给已注册的
         * f32 `fc`/`add` 格计算，最后每个输出元素只舍入一次。逐输出通道循环覆盖稠密、
         * 深卷积与扩张几何，而不复制 f32 路径的批量档位。 */
        status = infr_kernel_init();
        if (status != INFR_OK) {
            return status;
        }
        const infr_kernel_desc* dot = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
        const infr_kernel_desc* sum_vec =
            bias == nullptr ? nullptr : infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
        if (dot == nullptr || (bias != nullptr && sum_vec == nullptr)) {
            return INFR_ERR_NOT_IMPLEMENTED;
        }
        const std::size_t mark = infr_workspace_mark(workspace);
        void* window_raw = nullptr;
        void* weight_raw = nullptr;
        if (infr_workspace_alloc(workspace, static_cast<std::size_t>(plan.window_len) * sizeof(float), alignof(float),
                                 &window_raw) != INFR_OK ||
            infr_workspace_alloc(workspace, static_cast<std::size_t>(plan.window_len) * sizeof(float), alignof(float),
                                 &weight_raw) != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return INFR_ERR_BUFFER_TOO_SMALL;
        }
        auto* window = static_cast<float*>(window_raw);
        auto* weight = static_cast<float*>(weight_raw);
        const auto* in16 = static_cast<const uint16_t*>(input->data);
        const auto* filter16 = static_cast<const uint16_t*>(filter->data);
        auto* out16 = static_cast<uint16_t*>(output->data);
        for (uint32_t oy = 0U; oy < plan.out_h && status == INFR_OK; ++oy) {
            for (uint32_t ox = 0U; ox < plan.out_w && status == INFR_OK; ++ox) {
                const std::int32_t base_y =
                    static_cast<std::int32_t>(oy * plan.stride_h) - static_cast<std::int32_t>(plan.pad_h);
                const std::int32_t base_x =
                    static_cast<std::int32_t>(ox * plan.stride_w) - static_cast<std::int32_t>(plan.pad_w);
                for (uint32_t group = 0U; group < plan.groups; ++group) {
                    uint32_t slot = 0U;
                    for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                        for (uint32_t kx = 0U; kx < plan.kw; ++kx) {
                            const std::int32_t iy = base_y + static_cast<std::int32_t>(ky * plan.dilation_h);
                            const std::int32_t ix = base_x + static_cast<std::int32_t>(kx * plan.dilation_w);
                            for (uint32_t ci = 0U; ci < plan.in_per_group; ++ci) {
                                const uint32_t channel = (group * plan.in_per_group) + ci;
                                if (iy < 0 || ix < 0 || iy >= static_cast<std::int32_t>(plan.in_h) ||
                                    ix >= static_cast<std::int32_t>(plan.in_w)) {
                                    window[slot++] = 0.0F;
                                } else {
                                    const std::size_t at =
                                        (((static_cast<std::size_t>(iy) * plan.in_w) + static_cast<std::size_t>(ix)) *
                                         plan.in_c) +
                                        channel;
                                    window[slot++] = infr_f16_to_f32(in16[at]);
                                }
                            }
                        }
                    }
                    const uint32_t first = group * plan.out_per_group;
                    for (uint32_t local = 0U; local < plan.out_per_group && status == INFR_OK; ++local) {
                        const uint32_t oc = first + local;
                        const uint16_t* weight16 = filter16 + (static_cast<std::size_t>(oc) * plan.window_len);
                        for (uint32_t i = 0U; i < plan.window_len; ++i) {
                            weight[i] = infr_f16_to_f32(weight16[i]);
                        }
                        float value = 0.0F;
                        const void* dot_inputs[2] = {window, weight};
                        void* dot_output[1] = {&value};
                        status = dot->fn(dot_inputs, dot_output, plan.window_len, nullptr);
                        if (status == INFR_OK && bias != nullptr) {
                            float biased = 0.0F;
                            const void* add_inputs[2] = {&value, &bias[oc]};
                            void* add_output[1] = {&biased};
                            status = sum_vec->fn(add_inputs, add_output, 1U, nullptr);
                            value = biased;
                        }
                        if (status == INFR_OK) {
                            const std::size_t out_at =
                                (((static_cast<std::size_t>(oy) * plan.out_w) + ox) * plan.out_c) + oc;
                            out16[out_at] = infr_f16_from_f32(value);
                        }
                    }
                }
            }
        }
        (void)infr_workspace_release(workspace, mark);
        return status;
    }

    /* The float vendor backend gets the whole convolution first, when this build carries one. The
     * contract is the one the int8 seam already states: a refusal falls through to the composition
     * below, so every configuration computes correct numbers and the vendor path is an optimisation,
     * never a requirement. The difference is that there is no size query here -- a float backend owns
     * its own packing buffers -- so the seam is "try, then fall back" rather than "ask, then build".
     *
     * Asymmetric padding is refused for the same reason as in the int8 path: the vendor takes one
     * padding value per axis, and handing it the common value would silently crop one side.
     *
     * float 厂商后端先拿整个卷积，前提是这次构建带着它。契约与 int8 接缝相同：拒绝就落到下面的
     * 组合，于是每种配置都算对，厂商路径是优化、永远不是必需。差别是这里没有尺寸查询——浮点后端
     * 自己拥有打包缓冲——所以接缝是"先试再落回"，而不是"先问再构造"。
     *
     * 非对称填充与 int8 路径同因拒绝：厂商每个轴只收一个填充值，交给它公共值会让一侧静默被裁。 */
    const bool pad_is_square = (params->pad_bottom == 0U || params->pad_bottom == params->pad_h) &&
                               (params->pad_right == 0U || params->pad_right == params->pad_w);
    if (pad_is_square && !pretiled && infr_backend_conv2d_f32_present() != 0) {
        infr_backend_conv2d_f32_args vendor_args{};
        vendor_args.input = static_cast<const float*>(input->data);
        vendor_args.filter = static_cast<const float*>(filter->data);
        vendor_args.bias = bias;
        vendor_args.output = static_cast<float*>(output->data);
        vendor_args.in_h = input->shape.dims[1];
        vendor_args.in_w = input->shape.dims[2];
        vendor_args.in_c = input->shape.dims[3];
        vendor_args.out_h = output->shape.dims[1];
        vendor_args.out_w = output->shape.dims[2];
        vendor_args.out_c = output->shape.dims[3];
        vendor_args.kernel_h = params->kernel_h;
        vendor_args.kernel_w = params->kernel_w;
        vendor_args.stride_h = params->stride_h;
        vendor_args.stride_w = params->stride_w;
        vendor_args.pad_h = params->pad_h;
        vendor_args.pad_w = params->pad_w;
        vendor_args.groups = params->groups;
        if (infr_backend_conv2d_f32(&vendor_args) == INFR_OK) {
            trace_out.set_path(INFR_CONV2D_PATH_VENDOR);
            return INFR_OK;
        }
        trace_out.add_fallback(INFR_CONV2D_FALLBACK_VENDOR_REFUSED);
    }

    /* The composition is the point: both halves come from the registry, so the
   * tier that wins for `fc`/`add` is the tier this operator runs at. Which tier
   * that is is the platform's decision, taken once in `infr_kernel_find_best`.
   */
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* dot = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (dot == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const infr_kernel_desc* sum_vec = nullptr;
    if (bias != nullptr) {
        sum_vec = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
        if (sum_vec == nullptr) {
            return INFR_ERR_NOT_IMPLEMENTED;
        }
    }
    /* A depthwise 3x3 window can be batched: one call for a whole output pixel
   * instead of one call per output channel. Optional on purpose -- if the cell
   * is absent this operator keeps working through `fc`.
   *
   * 深卷积 3×3
   * 窗口可以批处理：一个输出像素一次调用，而不是每个输出通道一次。刻意
   * 做成可选——该格缺席时本算子仍走 `fc` 正常工作。 */
    const infr_kernel_desc* dwconv = infr_kernel_find_best("dwconv3x3", INFR_DTYPE_F32, INFR_QUANT_NONE);

    /* Borrow scratch and hand it back on every path: `EVAL` must not grow with
   * the number of nodes executed. */
    const size_t mark = infr_workspace_mark(workspace);
    void* window_raw = nullptr;
    void* acc_raw = nullptr;
    /* The fused path gathers one window per output channel, so it needs
   * `out_channels * 9` floats where the per-channel path needs a single window.
   *
   * 融合路径要 gather 每个输出通道一个窗口，所以需要 `out_channels * 9` 个
   * float， 而逐通道路径只要一个窗口。 */
    /* `in_per_group == 1` is true for a one-channel dense layer too, so this path answered a dense
     * window over a *dilated* extent until `dense_window` joined the condition: the extent was
     * right and the pixels were not, which is what `conv_dilation.cpp` caught.
     *
     * 单通道的稠密层同样满足 `in_per_group == 1`，所以这条路径曾经在**扩张**范围上答出一个稠密
     * 窗口：范围对、像素错，正是 `conv_dilation.cpp` 抓到的那个样子。 */
    const bool fused3x3 = (plan.kh == 3U) && (plan.kw == 3U) && (plan.in_per_group == 1U) &&
                          (plan.dense_window != 0U) && (dwconv != nullptr);
    /* A pair of pixels along x is answered by ONE `fc` call when the whole channel set is one group
     * and the shape fits the paired body: `window_len` a whole number of sixteen-element passes and
     * at least eight rows. The two windows then sit next to each other in the buffer, the
     * accumulators are window-major, and each weight vector is loaded once for both -- which is the
     * whole point, since the single-window body spends 47% of a pass on weight loads.
     *
     * 当整组通道就是全部输出通道、且形状合得上成对体时，沿 x 相邻的两个像素由**一次** `fc` 调用答完：
     * `window_len` 得是十六的整数倍、行数至少八。此时两个窗口在缓冲里相邻、累加器按窗口优先，
     * 一条权重向量只装载一次供两者共用——这就是全部目的（单窗口体每一轮有 47% 是权重装载）。 */
#if defined(__aarch64__)
    /* The pair body and the packed-weight layout live in the NEON `fc` row, not in the scalar
     * reference: the reference ignores `pixel_count` and `weight_layout`, so a caller that pinned
     * `INFR_TIER_SCALAR` must keep one window and the original row-major weights. The tier check
     * is the same one the 32-bit path below carries for the same reason.
     *
     * 成对体与打包权重布局住在 NEON 的 `fc` 行里，不在标量参考里：参考实现不读
     * `pixel_count` 与 `weight_layout`，所以显式钉住 `INFR_TIER_SCALAR` 的调用方必须保持
     * 单窗口与原始行主序权重。这个档位判断与下面 32 位路径的理由相同。 */
    const uint32_t pair_slots = (!fused3x3 && plan.groups == 1U && plan.out_w >= 2U && (plan.window_len % 16U) == 0U &&
                                 plan.out_per_group >= 8U && (dot->tier == INFR_TIER_ARM_NEON))
                                    ? 2U
                                    : 1U;
#else
    /* The pair is an AArch64-only implementation, so the 32-bit build must not ask for it: the body
     * is compiled out there and asking anyway would leave the second window uncomputed -- the
     * defect found in the int8 path's stale object. This is a build fact, not a second rule.
     *
     * 成对是 **AArch64 专属**实现，32 位构建不能请求它：那里的体被编译掉了，请求它就会让第二个
     * 窗口没人算——正是 int8 路径旧对象上发现的缺陷。这是构建事实，不是第二条规则。 */
    const uint32_t pair_slots = 1U;
#endif
#if defined(__aarch64__)
    const bool packed_consumer = (!fused3x3) && (plan.groups == 1U) && (pair_slots == 2U) &&
                                 ((plan.out_c % 8U) == 0U) && ((plan.window_len % 4U) == 0U) &&
                                 (plan.dense_window != 0U) && (plan.pad_h == 0U) && (plan.pad_w == 0U) &&
                                 (plan.pad_bottom == 0U) && (plan.pad_right == 0U) && ((plan.out_w % 2U) == 0U) &&
                                 (dot->tier == INFR_TIER_ARM_NEON);
#elif defined(__ARM_NEON) && !defined(__aarch64__)
    const bool packed_consumer = (!fused3x3) && (plan.groups == 1U) && ((plan.out_c % 8U) == 0U) &&
                                 ((plan.window_len % 4U) == 0U) && (dot->tier == INFR_TIER_ARM_NEON);
#else
    const bool packed_consumer = false;
#endif
    if (pretiled && !packed_consumer) {
        /* A tiled filter has no row-major copy to fall back on: handing it to a body that reads
         * rows, or to a single-window edge path, would compute wrong numbers silently. Refuse it
         * when this target/geometry has no packed consumer.
         *
         * 分块滤波器没有行主序副本可退回：把它交给按行读取的体或单窗口边界路径，会静默算出
         * 错数。当前目标/几何没有打包消费体时直接拒绝。 */
        return INFR_ERR_UNSUPPORTED;
    }
    const size_t window_floats =
        fused3x3 ? (static_cast<size_t>(plan.out_c) * 9U) : plan.window_len * static_cast<size_t>(pair_slots);
    status = infr_workspace_alloc(workspace, window_floats * sizeof(float), alignof(float), &window_raw);
    if (status == INFR_OK) {
        status = infr_workspace_alloc(workspace, static_cast<size_t>(pair_slots) * plan.out_c * sizeof(float),
                                      alignof(float), &acc_raw);
    }
    if (status != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return status;
    }

    auto* window = static_cast<float*>(window_raw);
    auto* accum = static_cast<float*>(acc_raw);
    const auto* in = static_cast<const float*>(input->data);
    const auto* weights = static_cast<const float*>(filter->data);
    auto* out = static_cast<float*>(output->data);

    /* Halo staging: one padded copy of the input, and from then on every window is an interior
     * window.
     *
     * The border path reads each of `kh * kw * in_c` taps with its own bounds test, and that path
     * measured 6.5% of this operator (15.8% of the int8 one) while the interior bulk move measured
     * zero: the cost is the per-tap work, not the copy. Staging once per call replaces it, and the
     * copy is `(in_h + pad) * (in_w + pad) * in_c` elements -- about two orders of magnitude less
     * than the per-tap work it removes.
     *
     * 边框暂存：只做一次带边框的输入副本，此后每个窗口都是内部窗口。边框路径对 `kh*kw*in_c` 个
     * 抽头各带一次越界判断，实测占本算子 **6.5%**（int8 上 15.8%），而内部批量移动的代价是 **0**：
     * 成本在逐抽头的工作量，不在拷贝。每次调用暂存一次即可替代它，拷贝量是
     * `(in_h+pad)*(in_w+pad)*in_c`，比它去掉的逐抽头工作少两个数量级。 */
    const float* src = in;
    const uint32_t pad_rows = plan.pad_h + plan.pad_bottom;
    const uint32_t pad_cols = plan.pad_w + plan.pad_right;
    if (((pad_rows != 0U) || (pad_cols != 0U)) && plan.in_c != 0U && (plan.dense_window != 0U)) {
        const uint32_t sh = plan.in_h + pad_rows;
        const uint32_t sw = plan.in_w + pad_cols;
        const size_t stage_floats = static_cast<size_t>(sh) * sw * plan.in_c;
        void* stage_raw = nullptr;
        if (infr_workspace_alloc(workspace, stage_floats * sizeof(float), alignof(float), &stage_raw) == INFR_OK) {
            auto* stage = static_cast<float*>(stage_raw);
            std::memset(stage, 0, stage_floats * sizeof(float));
            const size_t row_elems = static_cast<size_t>(plan.in_w) * plan.in_c;
            for (uint32_t y = 0U; y < plan.in_h; ++y) {
                /* Each row copy is bounded by the validated plan geometry: row_elems <= stage width.
                 * 每行拷贝都受已校验的 plan 几何约束：row_elems 不超过 stage 的行宽。 */
                float* dst_row = stage + ((static_cast<size_t>(y + plan.pad_h) * sw + plan.pad_w) * plan.in_c);
                const float* src_row = src + (static_cast<size_t>(y) * row_elems);
                std::memcpy(dst_row, src_row, row_elems * sizeof(float)); /* DevSkim: ignore DS121708 */
            }
            in = stage;
            plan.in_h = sh;
            plan.in_w = sw;
            plan.pad_h = 0U;
            plan.pad_w = 0U;
            plan.pad_bottom = 0U;
            plan.pad_right = 0U;
        } else {
            trace_out.add_fallback(INFR_CONV2D_FALLBACK_HALO_WORKSPACE);
        }
    }

    /* Packed weights, once per call: the four-row tiles `vld4q_f32` wants, built from the rows the
     * caller handed us. The pack is O(out_c * window_len) once, against the O(MACs) the packed body
     * saves -- measured at 0.0012 instructions per MAC for the copy against 0.094 for the loads it
     * removes.
     *
     * 打包权重，每次调用做一次：把调用方给的行重排成 `vld4q_f32` 想要的四行小块。打包是
     * O(out_c * window_len) 的一次开销，对的是打包体省下的 O(MACs)——实测拷贝值 0.0012 条/MAC，
     * 而它去掉的装载值 0.094。 */
    const float* packed_weights = nullptr;
#if defined(__aarch64__)
    if ((!fused3x3) && (plan.groups == 1U) && (pair_slots == 2U) && ((plan.out_c % 8U) == 0U) &&
        ((plan.window_len % 4U) == 0U)) {
        if (pretiled) {
            packed_weights = weights;
        } else {
            const size_t packed_floats = static_cast<size_t>(plan.out_c) * plan.window_len;
            void* packed_raw = nullptr;
            if (infr_workspace_alloc(workspace, packed_floats * sizeof(float), alignof(float), &packed_raw) ==
                INFR_OK) {
                auto* packed = static_cast<float*>(packed_raw);
                const uint32_t k_tiles = plan.window_len / 4U;
                for (uint32_t rb = 0U; rb < plan.out_c / 4U; ++rb) {
                    for (uint32_t kb = 0U; kb < k_tiles; ++kb) {
                        float* tile = packed + ((static_cast<size_t>(rb) * k_tiles + kb) * 16U);
                        for (uint32_t k = 0U; k < 4U; ++k) {
                            for (uint32_t rr = 0U; rr < 4U; ++rr) {
                                tile[(k * 4U) + rr] =
                                    weights[(((static_cast<size_t>(rb) * 4U) + rr) * plan.window_len) + (kb * 4U) + k];
                            }
                        }
                    }
                }
                packed_weights = packed;
            } else {
                trace_out.add_fallback(INFR_CONV2D_FALLBACK_PACK_WORKSPACE);
            }
        }
    }
#endif
#if defined(__ARM_NEON) && !defined(__aarch64__)
    /* The 32-bit NEON tier reads the same tiles, one window per call (there is
     * no pair there: sixteen vector registers cannot hold sixteen
     * accumulators, measured). The tier check matters: a caller that
     * forced the scalar row must not be handed a tiled buffer, because reading
     * it as rows would answer wrong numbers rather than fail.
     *
     * 32 位 NEON 档读同一套小块，一次一个窗口（那里没有成对：十六个向量寄存器
     * 放不下十六个累加器，实测）。这里的档位判断是关键：强制选了标量行的
     * 调用者绝不能拿到分块缓冲——把它当行读会算出错的数字，而不是失败。 */
    if ((!fused3x3) && (plan.groups == 1U) && ((plan.out_c % 8U) == 0U) && ((plan.window_len % 4U) == 0U) &&
        (dot->tier == INFR_TIER_ARM_NEON)) {
        if (pretiled) {
            packed_weights = weights;
        } else {
            const size_t packed_floats = static_cast<size_t>(plan.out_c) * plan.window_len;
            void* packed_raw = nullptr;
            if (infr_workspace_alloc(workspace, packed_floats * sizeof(float), alignof(float), &packed_raw) ==
                INFR_OK) {
                auto* packed = static_cast<float*>(packed_raw);
                const uint32_t k_tiles = plan.window_len / 4U;
                /* Row pointers hoisted out of the tile loop and the sixteen-element tile written as a
                 * flat 4x4: the index expression form costs **twelve** instructions per float on this
                 * target (measured 0.036 instructions per MAC for the pack), which is a tenth of
                 * what the packed body saves. Same permutation, three instructions per float.
                 *
                 * 行指针提到小块循环之外、十六个元素的块写成平铺的 4x4：下标表达式那种写法在这个
                 * 目标上每个 float 要**十二条**指令（实测打包占 0.036 条/MAC），是打包体省下
                 * 的十分之一。同一个置换，每个 float 三条。 */
                for (uint32_t rb = 0U; rb < plan.out_c / 4U; ++rb) {
                    const float* r0 = weights + (static_cast<size_t>(rb) * 4U) * plan.window_len;
                    const float* r1 = r0 + plan.window_len;
                    const float* r2 = r1 + plan.window_len;
                    const float* r3 = r2 + plan.window_len;
                    float* tile = packed + (static_cast<size_t>(rb) * k_tiles * 16U);
                    for (uint32_t kb = 0U; kb < k_tiles; ++kb, r0 += 4U, r1 += 4U, r2 += 4U, r3 += 4U, tile += 16U) {
                        tile[0] = r0[0];
                        tile[1] = r1[0];
                        tile[2] = r2[0];
                        tile[3] = r3[0];
                        tile[4] = r0[1];
                        tile[5] = r1[1];
                        tile[6] = r2[1];
                        tile[7] = r3[1];
                        tile[8] = r0[2];
                        tile[9] = r1[2];
                        tile[10] = r2[2];
                        tile[11] = r3[2];
                        tile[12] = r0[3];
                        tile[13] = r1[3];
                        tile[14] = r2[3];
                        tile[15] = r3[3];
                    }
                }
                packed_weights = packed;
            } else {
                trace_out.add_fallback(INFR_CONV2D_FALLBACK_PACK_WORKSPACE);
            }
        }
    }
#endif

    for (uint32_t oy = 0U; oy < plan.out_h; ++oy) {
        const int32_t base_y = static_cast<int32_t>(oy * plan.stride_h) - static_cast<int32_t>(plan.pad_h);
        uint32_t pw = 1U;
        for (uint32_t ox = 0U; ox < plan.out_w; ox += pw) {
            const int32_t base_x = static_cast<int32_t>(ox * plan.stride_w) - static_cast<int32_t>(plan.pad_w);

            /* Whether this whole window lies inside the input. Computed once per pixel and
             * shared by **both** gather paths: the fused depthwise window (below) and the
             * per-group one (further down), which is what a dense convolution uses. Interior
             * pixels cannot read across the border, so they skip the bounds test entirely; only
             * the frame keeps it, and there are O(in_h + in_w) frame pixels per channel plane,
             * not O(in_h * in_w).
             *
             * 整个窗口是否落在输入内。每像素算一次，**两条** gather 路径共用：融合深卷积窗口
             * （下面）与逐分组窗口（再往下）——稠密卷积走的是后者。内部像素碰不到边界，于是完全
             * 跳过越界判断；只有边框像素保留它，而每个通道平面上这类像素是 O(in_h + in_w) 个，
             * 不是 O(in_h*in_w)。 */
            const bool interior = (plan.dense_window != 0U) && (base_y >= 0) && (base_x >= 0) &&
                                  (base_y + static_cast<int32_t>(plan.kh) <= static_cast<int32_t>(plan.in_h)) &&
                                  (base_x + static_cast<int32_t>(plan.kw) <= static_cast<int32_t>(plan.in_w));
            /* The second window of a pair has its own bounds answer: pairing is only used when both
             * are interior, so the bulk-move gather applies to each of them unchanged.
             *
             * 一对里的第二个窗口有自己的越界答案：只有两个都在内部时才成对，于是批量移动的 gather
             * 对两者都原样成立。 */
            const int32_t base_x2 = base_x + static_cast<int32_t>(plan.stride_w);
            const bool interior2 = (plan.dense_window != 0U) && (base_y >= 0) && (base_x2 >= 0) &&
                                   (base_y + static_cast<int32_t>(plan.kh) <= static_cast<int32_t>(plan.in_h)) &&
                                   (base_x2 + static_cast<int32_t>(plan.kw) <= static_cast<int32_t>(plan.in_w));
            const bool paired = (pair_slots == 2U) && (ox + 1U < plan.out_w) && interior && interior2;
            pw = paired ? 2U : 1U;

            if (fused3x3) {
                /* Depthwise: every channel owns its own window, so gather them all and
         * let one call do the whole pixel.
         *
         * 深卷积：每个通道各有自己的窗口，所以全部 gather 好，一次调用算完整个
         * 像素。 */
                /* One window per **output** channel, not per group: with a single input
         * channel per group a dense convolution (`groups == 1`) and a depthwise
         * one (`groups == out_c`) differ only in which input channel each
         * output channel reads, and this loop covers both. Iterating groups
         * instead filled one window and left the rest reading past it --
         * measured as "odd output elements are zero" in GraphConv2d.
         *
         * 每个**输出**通道一个窗口，而不是每个分组：在「每分组一个输入通道」的前提下，
         * 普通卷积（`groups == 1`）与深卷积（`groups ==
         * out_c`）的差别只在每个输出
         * 通道读哪个输入通道，这个循环两种都覆盖。若按分组迭代，就只填了一个窗口、
         * 其余读到窗口之外——实测表现是 GraphConv2d 里「奇数输出元素为 0」。 */
                /* Two gather paths, same result. Measured on the fused branch, the checked
         * gather was ~4.5 ms of this layer's 4.9 ms once the calls were batched; the split
         * is now shared with the dense path below, where the same test
         * runs `kh * kw` times per output element rather than once per tap per channel.
         *
         * 两条 gather 路径，结果相同。在融合分支上实测：调用被批处理之后，带检查的 gather 占了
         * 这一层 4.9 ms 里的约 4.5 ms；这个分叉现在与下面的稠密路径共用——在那里
         * 同一次判断每个输出元素要跑 `kh * kw` 遍。 */
                if (interior) {
                    for (uint32_t oc = 0U; oc < plan.out_c; ++oc) {
                        const uint32_t group = oc / plan.out_per_group;
                        const float* corner =
                            in +
                            (((static_cast<size_t>(base_y) * plan.in_w) + static_cast<size_t>(base_x)) * plan.in_c) +
                            group;
                        float* w9 = window + (static_cast<size_t>(oc) * 9U);
                        for (uint32_t ky = 0U; ky < 3U; ++ky) {
                            for (uint32_t kx = 0U; kx < 3U; ++kx) {
                                const size_t offset = ((static_cast<size_t>(ky) * plan.in_w) + kx) * plan.in_c;
                                w9[(ky * 3U) + kx] = corner[offset];
                            }
                        }
                    }
                } else {
                    for (uint32_t oc = 0U; oc < plan.out_c; ++oc) {
                        const uint32_t group = oc / plan.out_per_group;
                        float* w9 = window + (static_cast<size_t>(oc) * 9U);
                        for (uint32_t ky = 0U; ky < 3U; ++ky) {
                            for (uint32_t kx = 0U; kx < 3U; ++kx) {
                                const int32_t iy = base_y + static_cast<int32_t>(ky);
                                const int32_t ix = base_x + static_cast<int32_t>(kx);
                                w9[(ky * 3U) + kx] = gather_one(in, plan, group, iy, ix);
                            }
                        }
                    }
                }
                const void* fused_inputs[2] = {window, weights};
                void* fused_output[1] = {accum};
                status = dwconv->fn(fused_inputs, fused_output, plan.out_c, nullptr);
                if (status != INFR_OK) {
                    (void)infr_workspace_release(workspace, mark);
                    return status;
                }
            }
            for (uint32_t group = 0U; !fused3x3 && group < plan.groups; ++group) {
                /* Gather this group's window once, then feed every output channel of
         * the group from it: the gather is the only shape-dependent work. */
                const uint32_t channel_base = group * plan.in_per_group;
                if (paired) {
                    /* One group, both windows interior: a whole window row is one contiguous run in
                     * the input, so each window is three bulk moves -- the same ones the
                     * single-window path makes, done twice.
                     *
                     * 只有一组、两个窗口都在内部：一整行窗口在输入里是连续的一段，所以每个窗口就是三次
                     * 批量移动——与单窗口路径相同的那三次，做两遍。 */
                    const size_t row_elems = static_cast<size_t>(plan.kw) * plan.in_c;
                    for (uint32_t which = 0U; which < 2U; ++which) {
                        float* dst = window + (static_cast<size_t>(which) * plan.window_len);
                        const int32_t bx = base_x + (static_cast<int32_t>(which) * static_cast<int32_t>(plan.stride_w));
                        for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                            const float* row = in + (((static_cast<size_t>(base_y) + ky) * plan.in_w + bx) * plan.in_c);
                            float* dst_row = dst + (static_cast<size_t>(ky) * row_elems);
                            /* row_elems comes from the validated window width and channel count.
                             * row_elems 来自已校验的窗口宽度与通道数。 */
                            std::memcpy(dst_row, row, row_elems * sizeof(float)); /* DevSkim: ignore DS121708 */
                        }
                    }
                } else if (interior) {
                    /* The bounds test costs four compares per tap, and it does not depend on the
           * channel, so the compiler hoists it out of the channel loop -- but it is still
           * `kh * kw` tests per output element, which on a C=4 layer is comparable to the work
           * the taps feed. The interior path computes the row base once and walks it by one
           * channel stride per tap.
           *
           * 越界判断每个抽头 4 次比较，且与通道无关，所以编译器会把它提到通道循环之外——但它仍
           * 是每个输出元素 `kh * kw` 次，在 C=4 的层上已经和它喂的那些抽头同量级。内部路径只算
           * 一次行基址，之后每个抽头按一个通道步长走过去。 */
                    if (plan.groups == 1U) {
                        /* Dense convolution: with one group the window's tap order `(ky, kx, ci)`
                         * and the source's `(row, kx, ci)` order are the same sequence, so a whole
                         * row of the window is one contiguous run of `kw * in_c` floats in the
                         * input as well. Copying it as a run replaces `kw * in_c` scalar
                         * load/store pairs with one bulk move -- same values, same order, same
                         * buffer, so the window contents are bit-identical.
                         *
                         * 稠密卷积：只有一组时，窗口的抽头顺序 `(ky, kx, ci)` 与源的
                         * `(行, kx, ci)` 是同一个序列，所以窗口的一整行在输入里也是 `kw * in_c` 个
                         * 连续的 float。按"一段"拷贝就把 `kw * in_c` 组标量 load/store 换成一次
                         * 批量移动——同样的值、同样的顺序、同一块缓冲，窗口内容逐位相同。 */
                        const size_t row_elems = static_cast<size_t>(plan.kw) * plan.in_c;
                        for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                            const float* row =
                                in + (((static_cast<size_t>(base_y) + ky) * plan.in_w + base_x) * plan.in_c);
                            float* dst_row = window + (static_cast<size_t>(ky) * row_elems);
                            /* row_elems comes from the validated window width and channel count.
                             * row_elems 来自已校验的窗口宽度与通道数。 */
                            std::memcpy(dst_row, row, row_elems * sizeof(float)); /* DevSkim: ignore DS121708 */
                        }
                    } else {
                        for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                            const float* row = in +
                                               (((static_cast<size_t>(base_y) + ky) * plan.in_w + base_x) * plan.in_c) +
                                               channel_base;
                            for (uint32_t kx = 0U; kx < plan.kw; ++kx) {
                                const uint32_t slot = ((ky * plan.kw) + kx) * plan.in_per_group;
                                const float* src = row + (static_cast<size_t>(kx) * plan.in_c);
                                for (uint32_t ci = 0U; ci < plan.in_per_group; ++ci) {
                                    window[slot + ci] = src[ci];
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                        for (uint32_t kx = 0U; kx < plan.kw; ++kx) {
                            const int32_t iy = base_y + static_cast<int32_t>(ky * plan.dilation_h);
                            const int32_t ix = base_x + static_cast<int32_t>(kx * plan.dilation_w);
                            const uint32_t slot = ((ky * plan.kw) + kx) * plan.in_per_group;
                            for (uint32_t ci = 0U; ci < plan.in_per_group; ++ci) {
                                window[slot + ci] = gather_one(in, plan, channel_base + ci, iy, ix);
                            }
                        }
                    }
                }

                /* One call for the whole group, exactly as the int8 path below does: the row count
                 * travels as `channel_count`, the weights of a group are contiguous
                 * (`out_per_group` rows of `window_len`), and the accumulators are contiguous too,
                 * so the activation vector is loaded once per blocked pass instead of once per
                 * output channel. Measured on cortex-a55: the fp32 operator goes from
                 * 1.194 to 0.9x instructions per MAC by this change alone.
                 *
                 * 整组一次调用，与下面的 int8 路径完全相同：行数走 `channel_count`，一组的权重是
                 * 连续的（`out_per_group` 行、每行 `window_len`），累加器也连续，于是激活向量
                 * 每次阻塞传递只装载一次，而不是每个输出通道装载一次。
                 */
                {
                    const uint32_t first = group * plan.out_per_group;
                    const float* group_weights = weights + (static_cast<size_t>(first) * plan.window_len);
                    infr_quant dot_quant{};
                    dot_quant.kind = INFR_QUANT_NONE;
                    dot_quant.channel_count = plan.out_per_group;
                    /* Packed weights are only valid for a pair: the last column of an odd-width
                     * output is answered on its own, and it reads the original rows.
                     *
                     * 打包权重只对“一对”成立：输出宽度为奇数时最后一列单独作答，它读原始的行。 */
#if defined(__aarch64__)
                    const bool use_packed = (packed_weights != nullptr) && (pw == 2U);
#else
                    /* One window per call there, so the pair condition does not
                     * apply -- the buffer's presence is the whole condition. */
                    const bool use_packed = (packed_weights != nullptr);
#endif
                    dot_quant.weight_layout = use_packed ? 1U : 0U;
                    /* `pixel_count` is what makes the pair one call: window-major outputs, so the two
                     * pixels' channel blocks land next to each other in `accum`.
                     *
                     * `pixel_count` 正是“一对像素一次调用”的开关：输出按窗口优先，所以两个像素的通道块
                     * 在 `accum` 里紧挨着。 */
                    dot_quant.pixel_count = pw;
                    const void* dot_inputs[2] = {window, use_packed ? packed_weights : group_weights};
                    void* dot_output[1] = {accum + first};
                    status = dot->fn(dot_inputs, dot_output, plan.window_len, &dot_quant);
                    if (status != INFR_OK) {
                        (void)infr_workspace_release(workspace, mark);
                        return status;
                    }
                }
            }

            /* The epilogue runs once per window: the pair shares its `fc` call, not its output. */
            for (uint32_t pp = 0U; pp < pw; ++pp) {
                float* pixel = out + ((static_cast<size_t>(oy) * plan.out_w) + ox + pp) * plan.out_c;
                const float* accum_pp = accum + (static_cast<size_t>(pp) * plan.out_c);
                if (bias != nullptr) {
                    const void* add_inputs[2] = {accum_pp, bias};
                    void* add_output[1] = {pixel};
                    status = sum_vec->fn(add_inputs, add_output, plan.out_c, nullptr);
                    if (status != INFR_OK) {
                        (void)infr_workspace_release(workspace, mark);
                        return status;
                    }
                } else {
                    for (uint32_t oc = 0U; oc < plan.out_c; ++oc) {
                        pixel[oc] = accum_pp[oc];
                    }
                }
            }
        }
    }

    return infr_workspace_release(workspace, mark);
}

/**
 * @brief [en] Implements the public `infr_conv2d_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_conv2d_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_conv2d_f32(const infr_tensor* input, const infr_tensor* filter, const float* bias,
                            const infr_conv2d_params* params, infr_tensor* output, infr_workspace* workspace) {
    return conv2d_f32_impl(input, filter, bias, params, output, workspace, nullptr);
}

/**
 * @brief [en] Implements the public `infr_conv2d_f32_trace` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_conv2d_f32_trace` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_conv2d_f32_trace(const infr_tensor* input, const infr_tensor* filter, const float* bias,
                                  const infr_conv2d_params* params, infr_tensor* output, infr_workspace* workspace,
                                  infr_conv2d_trace* trace) {
    const infr_status trace_status = infr_detail::validate_conv2d_trace(trace);
    if (trace_status != INFR_OK) {
        return trace_status;
    }
    return conv2d_f32_impl(input, filter, bias, params, output, workspace, trace);
}

/* The quantised counterpart of the operator above. The structure is the same on
 * purpose -- gather, dot product per output channel, offset -- and only two
 * things differ: the gather reads bytes and the last step is a requantization
 * rather than a float add.
 *
 * 上方算子的量化版本。结构刻意保持一致——gather、逐输出通道点积、加偏移——只有两处不同：
 * gather 读的是字节，最后一步是再量化而不是浮点加法。 */

/**
 * @brief [en] int8 convolution (dense or depthwise) over an NHWC tensor, with
 * an int32 bias and one requantization.
 * @brief [zh] 在 NHWC 张量上做 int8 卷积（普通或逐通道），偏置为
 * int32，全程只再量化一次。
 * @since 0.1.0
 */
static infr_status conv2d_i8_impl(const infr_tensor* input, const infr_tensor* filter, const int32_t* bias,
                                  const infr_conv2d_params* params, infr_tensor* output, infr_workspace* workspace,
                                  infr_conv2d_trace* trace) {
    infr_detail::Conv2dTraceWriter trace_out(trace);
    if (input == nullptr || filter == nullptr || params == nullptr || output == nullptr || workspace == nullptr ||
        input->data == nullptr || filter->data == nullptr || output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    /* The subset this operator promises, checked before the geometry for the same
   * reason the f32 operator checks its dtype first: an unsupported dtype
   * answers UNSUPPORTED. Asymmetric input is refused rather than approximated
   * -- the padding value would be wrong, and a wrong padding value is invisible
   * in the output. */
    const bool input_ok =
        input->dtype == INFR_DTYPE_I8 && input->quant.kind == INFR_QUANT_PER_TENSOR && input->quant.scale > 0.0F;
    const bool filter_ok = filter->dtype == INFR_DTYPE_I8 &&
                           ((filter->quant.kind == INFR_QUANT_PER_TENSOR && filter->quant.scale > 0.0F) ||
                            (filter->quant.kind == INFR_QUANT_PER_CHANNEL && filter->quant.channel_scales != nullptr));
    const bool output_ok =
        output->dtype == INFR_DTYPE_I8 && output->quant.kind == INFR_QUANT_PER_TENSOR && output->quant.scale > 0.0F;
    if (!input_ok || !filter_ok || !output_ok) {
        return INFR_ERR_UNSUPPORTED;
    }

    infr_detail::conv_plan plan{};
    infr_status status = infr_detail::build_conv_plan(input, filter, params, output, &plan);
    if (status != INFR_OK) {
        return status;
    }

    /* The vendor backend gets the whole convolution first, when this build
   * carries one.
   *
   * What it removes is the composition, not the arithmetic: the loop below
   * becomes one call per output pixel (and, for a depthwise layer in the
   * shipped model, one call per *pixel* is already most of the time -- 3.47
   * ns/element versus 1.42 ns/element, measured). A vendor library replaces the
   * loop outright.
   *
   * Everything that cannot be expressed in the vendor's parameters is refused
   * here rather than approximated: a group count that is neither one nor
   * `in_c`, a depthwise call with `out_c != in_c`, and asymmetric padding (the
   * common value would silently crop one side). A refusal falls through to the
   * reference composition, which is why the numbers stay correct in every
   * configuration -- the vendor path is an optimisation, never a requirement.
   *
   * 凡是厂商参数表达不了的，这里一律拒绝而不是近似：分组数既不是 1 也不是 `in_c`、
   * 深卷积但 `out_c != in_c`、非对称填充（拿公共值会让一侧静默被裁）。拒绝就落到参考组合——
   * 这就是为什么每种配置下数字都是对的：厂商路径是优化，永远不是必需。 */
    const bool pad_is_square = (params->pad_bottom == 0U || params->pad_bottom == params->pad_h) &&
                               (params->pad_right == 0U || params->pad_right == params->pad_w);
    const uint32_t in_c = input->shape.dims[3];
    /* Depthwise goes through the same seam: the runtime already spells it as a grouped convolution,
     * and the backend owns the filter re-layout the vendor body needs. `out_c != in_c` is
     * left out because that is a channel multiplier, and nothing has measured one yet.
     *
     * 深卷积走同一个接缝：运行时本来就是把它写成分组卷积，而滤波重排由后端负责。
     * `out_c != in_c` 暂未接入，因为那是通道倍数，目前一个也没量过。 */
    const bool groups_ok = params->groups == 1U || (params->groups == in_c && output->shape.dims[3] == in_c);
    /* LCOV_EXCL_START -- a build without a vendor library cannot enter this block: the size query
     * returns 0 and the caller falls through, which is the behaviour that keeps every configuration
     * correct. The lines inside are therefore not *reachable* here, and counting them as uncovered
     * would be measuring the build configuration rather than the code -- this block is measured for
     * real by `prep/measure_cmsis_{conv,dwconv}_i8.py --bridge` on m4-an386 and m7-an500, where the
     * backend is present and the numbers are compared against the scalar reference element by element.
     *
     * LCOV_EXCL_START——没有厂商库的构建进不了这个块：定尺寸查询返回 0，调用方落回，而正是这个
     * 行为让每种配置下的数字都对。所以里面这些行在这里是**不可达**的，把它们算成未覆盖等于在量
     * 构建配置而不是代码——这块由 `prep/measure_cmsis_{conv,dwconv}_i8.py --bridge` 在
     * m4-an386 与 m7-an500 上真量，那里后端在场、结果与标量参考逐元素比对。 */
    if (groups_ok && pad_is_square) {
        const uint32_t in_h = input->shape.dims[1];
        const uint32_t in_w = input->shape.dims[2];
        const uint32_t out_h = output->shape.dims[1];
        const uint32_t out_w = output->shape.dims[2];
        const uint32_t out_c = output->shape.dims[3];
        const uint32_t scratch_bytes = infr_backend_conv2d_i8_scratch_bytes(in_h, in_w, in_c, out_c, params->kernel_h,
                                                                            params->kernel_w, params->groups);
        if (scratch_bytes != 0U && bias != nullptr) {
            const size_t vendor_mark = infr_workspace_mark(workspace);
            void* scratch = nullptr;
            if (infr_workspace_alloc(workspace, scratch_bytes, alignof(int32_t), &scratch) == INFR_OK) {
                infr_backend_conv2d_i8_args args{};
                args.input = input->data;
                args.filter = filter->data;
                args.bias = bias;
                args.output = output->data;
                args.in_h = in_h;
                args.in_w = in_w;
                args.in_c = in_c;
                args.out_h = out_h;
                args.out_w = out_w;
                args.out_c = out_c;
                args.kernel_h = params->kernel_h;
                args.kernel_w = params->kernel_w;
                args.stride_h = params->stride_h;
                args.stride_w = params->stride_w;
                args.pad_h = params->pad_h;
                args.pad_w = params->pad_w;
                args.groups = params->groups;
                args.input_scale = input->quant.scale;
                args.input_zero_point = input->quant.zero_point;
                args.output_scale = output->quant.scale;
                args.output_zero_point = output->quant.zero_point;
                args.filter_scales = filter->quant.channel_scales;
                args.filter_tensor_scale = filter->quant.scale;
                args.scratch = scratch;
                args.scratch_bytes = scratch_bytes;
                if (infr_backend_conv2d_i8(&args) == INFR_OK) {
                    /* Hand the scratch back **before** returning. The failure path below has always
                     * done it; the success path did not, and the difference is invisible to every
                     * measurement that runs one convolution and exits. Measured 2026-12-04: the
                     * `k2i8` chain on `renode-m4-stm32f407` built with CMSIS-NN on exhausted its arena
                     * after a few nodes and returned `KAT_BLOB_ERR_ARENA` (-46). The float vendor path
                     * has no such allocation (the backend owns its buffers), which is why only the int8
                     * face showed it.
                     *
                     * 成功路径也必须把 scratch 还回去。下面的失败路径一直是还的，成功路径没有——
                     * 而“跑一次卷积就退出”的任何量具都看不见这个差别。2026-12-04 实测：`k2i8` 在
                     * `renode-m4-stm32f407` 上带 CMSIS-NN 构建，跑过几个节点后 arena 耗尽，返回
                     * `KAT_BLOB_ERR_ARENA`（-46）。float 厂商路径没有这块分配（后端自己拥有缓冲），
                     * 所以只有 int8 面暴露了它。 */
                    (void)infr_workspace_release(workspace, vendor_mark);
                    trace_out.set_path(INFR_CONV2D_PATH_VENDOR);
                    return INFR_OK;
                }
                trace_out.add_fallback(INFR_CONV2D_FALLBACK_VENDOR_REFUSED);
            } else {
                trace_out.add_fallback(INFR_CONV2D_FALLBACK_VENDOR_SCRATCH);
            }
            (void)infr_workspace_release(workspace, vendor_mark);
        }
    }
    /* LCOV_EXCL_STOP */

    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* dot = infr_kernel_find_best("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR);
    const infr_kernel_desc* requant = infr_kernel_find_best("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR);
    if (dot == nullptr || requant == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    const size_t mark = infr_workspace_mark(workspace);
    void* window_raw = nullptr;
    void* accum_raw = nullptr;
    /* Two windows and two accumulator sets: a pair of pixels is answered by one dot call so the
     * weight rows are read once for both. The second half is unused when the pair cannot happen,
     * which is why the extra bytes are taken here rather than by a second allocation.
     *
     * 两份窗口、两份累加器：一对像素由一次点积调用答完，权重行只读一遍。成对不发生的时候后半段
     * 闲置——所以多出来的字节在这里一起拿，而不是再分配一次。 */
    /* The extra half is only taken when the library's rule says a pair is the better
     * implementation on this build. Allocating it unconditionally cost 32-bit NEON 4.6% even with
     * pairing switched off -- the buffers themselves, not the pairing, were the regression.
     *
     * 多出来的那一半只有在库的规则说"本构建里成对更好"时才拿。无条件分配会让 32 位 NEON 即使
     * 关掉成对也倒赔 4.6%——代价来自缓冲本身，不是成对。 */
    const size_t pair_slots = (infr_kernel_pairs_windows() != 0) ? 2U : 1U;
    status = infr_workspace_alloc(workspace, static_cast<size_t>(pair_slots * plan.window_len) * sizeof(int8_t),
                                  alignof(int8_t), &window_raw);
    if (status == INFR_OK) {
        /* One buffer for the whole pixel's accumulators, because the requantisation
     * can then be one call over `out_c` elements instead of one call per
     * channel. Measured on a depthwise layer of the shipped model (9,216 pixels
     * x 64 channels): 3.47 ns per element when the call is per element, 1.42 ns
     * when it is per pixel -- the call is most of the cost, not the arithmetic.
     *
     * 一整像素的累加器用一块缓冲区，这样再量化可以是一次 `out_c`
     * 元素的调用，而不是每通道一次。 在交付模型的一个 depthwise 层上实测（9,216
     * 像素 × 64 通道）：逐元素调用 3.47 ns/元素， 逐像素调用 1.42
     * ns/元素——成本主要是调用，不是算术。 */
        status = infr_workspace_alloc(workspace, static_cast<size_t>(pair_slots * plan.out_c) * sizeof(int32_t),
                                      alignof(int32_t), &accum_raw);
    }
    void* zero_fix_raw = nullptr;
    if (status == INFR_OK && plan.input_zero_point != 0) {
        status = infr_workspace_alloc(workspace, static_cast<size_t>(plan.out_c) * sizeof(int32_t), alignof(int32_t),
                                      &zero_fix_raw);
    }
    if (status != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return status;
    }

    auto* window = static_cast<int8_t*>(window_raw);
    auto* accum = static_cast<int32_t*>(accum_raw);
    const auto* in = static_cast<const int8_t*>(input->data);
    /* Same halo staging as the fp32 operator, with the padding value the *quantisation* prescribes:
     * a zero byte is not zero, it is `-zero_point` after the offset, so the border is filled with
     * `input_zero_point` and not with 0.
     *
     * 与 fp32 算子同一套边框暂存，但填充值是**量化**规定的：零字节不是零，减掉零点后它是
     * `-zero_point`，所以边框填 `input_zero_point` 而不是 0。 */
    const int8_t* src = in;
    const uint32_t pad_rows = plan.pad_h + plan.pad_bottom;
    const uint32_t pad_cols = plan.pad_w + plan.pad_right;
    if (((pad_rows != 0U) || (pad_cols != 0U)) && plan.in_c != 0U && (plan.dense_window != 0U)) {
        const uint32_t sh = plan.in_h + pad_rows;
        const uint32_t sw = plan.in_w + pad_cols;
        const size_t stage_bytes = static_cast<size_t>(sh) * sw * plan.in_c;
        void* stage_raw = nullptr;
        if (infr_workspace_alloc(workspace, stage_bytes, alignof(int8_t), &stage_raw) == INFR_OK) {
            auto* stage = static_cast<int8_t*>(stage_raw);
            std::memset(stage, static_cast<int>(static_cast<int8_t>(plan.input_zero_point)), stage_bytes);
            const size_t row_elems = static_cast<size_t>(plan.in_w) * plan.in_c;
            for (uint32_t y = 0U; y < plan.in_h; ++y) {
                /* Each row copy is bounded by the validated plan geometry: row_elems <= stage width.
                 * 每行拷贝都受已校验的 plan 几何约束：row_elems 不超过 stage 的行宽。 */
                int8_t* dst_row = stage + ((static_cast<size_t>(y + plan.pad_h) * sw + plan.pad_w) * plan.in_c);
                const int8_t* src_row = src + (static_cast<size_t>(y) * row_elems);
                std::memcpy(dst_row, src_row, row_elems); /* DevSkim: ignore DS121708 */
            }
            in = stage;
            plan.in_h = sh;
            plan.in_w = sw;
            plan.pad_h = 0U;
            plan.pad_w = 0U;
            plan.pad_bottom = 0U;
            plan.pad_right = 0U;
        } else {
            trace_out.add_fallback(INFR_CONV2D_FALLBACK_HALO_WORKSPACE);
        }
    }
    const auto* weights = static_cast<const int8_t*>(filter->data);
    auto* out = static_cast<int8_t*>(output->data);
    auto* zero_fix = static_cast<int32_t*>(zero_fix_raw);
    if (zero_fix != nullptr) {
        /* `-zero_point * sum of that output channel's weights`. The sum runs over
     * the whole window rather than over the pixels that exist, because a padded
     * position now contributes the zero point and has to be corrected with
     * everything else.
     *
     * `-零点 *
     * 该输出通道的权重之和`。求和覆盖整个窗口而不是只覆盖真实像素：填充位置现在贡献
     * 的就是零点，它必须与其余位置一起被校正。 */
        /* The sum used to walk a whole weight block byte by byte: 36,864 scalar iterations,
     * 147,456 instructions, 8.7% of this operator -- and every one of them is a `dot` product
     * against a vector of ones, which is a kernel this library already has. The window buffer
     * is the ones vector (the first gather refills it anyway), so the sum costs one call
     * instead of 36,864 scalar steps, with the same exact int32 addition.
     *
     * 求和原本逐字节扫一整块权重：36,864 次标量迭代、147,456 条指令、占本算子 8.7%——而它们
     * 每一个都是"与全 1 向量做点积"，本库已经有这个内核。窗口缓冲充当那个全 1 向量（第一次
     * gather 本来就会把它填掉），于是求和从 36,864 步标量变成一次调用，算术仍是同一套精确的
     * int32 加法。 */
        if (dot != nullptr && window != nullptr) {
            std::memset(window, 1, static_cast<size_t>(plan.window_len));
            infr_quant sum_quant{};
            sum_quant.kind = INFR_QUANT_PER_TENSOR;
            sum_quant.channel_count = plan.out_c;
            const void* sum_inputs[2] = {window, weights};
            void* sum_outputs[1] = {zero_fix};
            status = dot->fn(sum_inputs, sum_outputs, plan.window_len, &sum_quant);
        } else {
            for (uint32_t oc = 0U; oc < plan.out_c; ++oc) {
                const int8_t* row = weights + (static_cast<size_t>(oc) * plan.window_len);
                int32_t total = 0;
                for (uint32_t k = 0U; k < plan.window_len; ++k) {
                    total += row[k];
                }
                zero_fix[oc] = total;
            }
        }
        if (status == INFR_OK) {
            for (uint32_t oc = 0U; oc < plan.out_c; ++oc) {
                zero_fix[oc] = (bias != nullptr ? bias[oc] : 0) - plan.input_zero_point * zero_fix[oc];
            }
        }
    }

    /* The array above now carries the bias too, so the requantiser adds it once; when the input
     * has no zero point there is no array and the caller's bias goes through untouched. Before
     * this fold the correction was applied per pixel by a loop of its own -- 16,384 iterations,
     * 131,072 instructions, 7.1% of this operator -- to add a constant the requantiser adds
     * anyway.
     *
     * 上面那块数组现在连 bias 一起带着，再量化只加一次；输入没有零点时就没有这块数组，
     * 调用方的 bias 原样传下去。折叠之前，校正是靠一个逐像素循环加的——本形状 16,384 轮、
     * 131,072 条指令、占本算子 7.1%——加的是再量化本来就会加的常量。 */
    const int32_t* eff_bias = (zero_fix != nullptr) ? zero_fix : bias;

    /* A per-channel filter's multiplier is resolved **once per call**, not once per output element.
     * `channel_multiplier` divides two doubles and converts the ratio to a Q0.31 pair, and the
     * measured cost of doing that per element was ~240 instructions per output element at C = 64
     * (3,434 against 3,193 instructions per element, per-channel against per-tensor).
     * The pairs are 12 bytes per channel, which is the price of removing the division from the
     * inner loop; the caller's workspace is where that price is paid, and the header states it.
     *
     * 逐通道滤波器的乘子**每次调用解析一次**，而不是每个输出元素一次。`channel_multiplier` 要做
     * 一次双精度除法并把比值转成 Q0.31 对，而逐元素做这件事的实测代价在 C = 64 时约为**每个输出
     * 元素 240 条指令**（逐通道 3,434 对逐张量 3,193 条/元素）。每通道 12 字节就是
     * "把除法从内层循环里拿掉"的价钱；这笔钱付在调用方的工作区里，头文件写明了它。 */
    struct RequantPair {
        float multiplier;
        int32_t q31;
        int32_t shift;
    };
    RequantPair* pairs = nullptr;
    int32_t* pair_flat = nullptr;
    if (filter->quant.kind == INFR_QUANT_PER_CHANNEL) {
        void* pairs_raw = nullptr;
        status = infr_workspace_alloc(workspace, static_cast<size_t>(plan.out_c) * sizeof(RequantPair),
                                      alignof(RequantPair), &pairs_raw);
        if (status != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return status;
        }
        pairs = static_cast<RequantPair*>(pairs_raw);
        /* The same pairs, flattened to the two-int32-per-channel form `requant` takes. Both arrays
         * are filled from one loop, so they cannot disagree, and `pair_flat` is what lets the
         * operator make **one** call per pixel instead of one per output channel: `infr_quant`
         * documents the field, and the kernel reads it.
         *
         * 同一批乘子对，摊成 `requant` 接受的"每通道两个 int32"形式。两个数组由同一个循环填出，
         * 不可能互相矛盾；正是 `pair_flat` 让算子能**每像素一次**调用而不是每输出通道一次：
         * `infr_quant` 记录了这个字段，内核读它。 */
        void* flat_raw = nullptr;
        status = infr_workspace_alloc(workspace, static_cast<size_t>(plan.out_c) * 2U * sizeof(int32_t),
                                      alignof(int32_t), &flat_raw);
        if (status != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return status;
        }
        pair_flat = static_cast<int32_t*>(flat_raw);
        for (uint32_t oc = 0U; oc < plan.out_c; ++oc) {
            infr_quant resolved{};
            resolved.kind = INFR_QUANT_PER_TENSOR;
            if (!infr_detail::channel_multiplier(*filter, *input, *output, oc, &resolved)) {
                (void)infr_workspace_release(workspace, mark);
                return INFR_ERR_INVALID_ARGUMENT;
            }
            pairs[oc].multiplier = resolved.requant_multiplier;
            pairs[oc].q31 = resolved.requant_multiplier_q31;
            pairs[oc].shift = resolved.requant_shift;
            pair_flat[2U * oc] = resolved.requant_multiplier_q31;
            pair_flat[(2U * oc) + 1U] = resolved.requant_shift;
        }
    }
    /* One record reused across every element: the kernel only reads it, and asking the compiler to
     * zero 48 bytes per element was part of the same cost the pairs above remove.
     *
     * 一条记录跨所有元素复用：内核只读它，而让编译器每个元素都清 48 字节，也是上面那对数组拿掉的
     * 同一笔开销的一部分。 */
    infr_quant element_quant{};
    element_quant.kind = INFR_QUANT_PER_TENSOR;
    element_quant.zero_point = output->quant.zero_point;
    if (pair_flat != nullptr) {
        /* The kernel rejects a record whose portable multiplier is not positive, so channel 0 also
         * fills the scalar trio and the record stays valid. It is not what the per-element loop
         * executes -- the pairs are -- but it gives a reader the value the whole tensor would use.
         *
         * 内核会拒绝可移植乘子非正的记录，所以通道 0 也把标量三件套填上，记录因此保持合法。它
         * **不是**逐元素循环实际执行的东西（执行的是那对乘子），但它让读者看到"整张量"的值。 */
        element_quant.requant_multiplier = pairs[0].multiplier;
        element_quant.requant_multiplier_q31 = pairs[0].q31;
        element_quant.requant_shift = pairs[0].shift;
        element_quant.requant_pairs = pair_flat;
    }

    /* A per-tensor filter resolves **once per call**, not once per pixel. The multiplier depends
     * only on the three quantisation records, none of which changes inside the loops, and resolving
     * it costs a double division and a Q0.31 conversion -- measured at 528 instructions per pixel,
     * which made the "batched" per-tensor path slower than the per-channel one it was supposed to
     * beat (250,037 against 216,246 instructions for the same convolution).
     *
     * 逐张量滤波器**每次调用**解析一次乘子，不是每像素一次。乘子只取决于三条量化记录，而它们在
     * 循环里都不变；解析它要一次 double 除法加一次 Q0.31 转换——实测 **528 条/像素**，正是它让
     * "批处理"的逐张量路径比本该更贵的逐通道路径还慢（同一次卷积 250,037 对 216,246 条）。 */
    const bool per_tensor_filter = filter->quant.kind == INFR_QUANT_PER_TENSOR;
    infr_quant tensor_quant{};
    if (per_tensor_filter) {
        tensor_quant.kind = INFR_QUANT_PER_TENSOR;
        tensor_quant.zero_point = output->quant.zero_point;
        if (!infr_detail::channel_multiplier(*filter, *input, *output, 0U, &tensor_quant)) {
            /* Not an early return: the tail of this function releases the workspace mark, and
             * skipping it would leak the reservation on exactly the error path least likely to be
             * exercised. The loops below are all guarded by `status == INFR_OK`, so setting the
             * code is enough to fall through to the release.
             *
             * 不能提前 return：本函数尾部要释放工作区标记，跳过它就会在这条**最不容易被测到**的
             * 错误路径上泄漏预留。下面的循环都以 `status == INFR_OK` 为条件，所以只需把返回码
             * 置好，自然落到释放那一步。 */
            status = INFR_ERR_INVALID_ARGUMENT;
        }
    }

    for (uint32_t oy = 0U; oy < plan.out_h && status == INFR_OK; ++oy) {
        const int32_t base_y = static_cast<int32_t>(oy * plan.stride_h) - static_cast<int32_t>(plan.pad_h);
        /* A pair of pixels along x is answered by ONE dot call when the whole channel set is one
         * group: then `out_per_group == out_c`, the two windows sit next to each other in the
         * buffer and so do the two accumulator sets, which is exactly the layout `pixel_count`
         * defines. Every other shape keeps one window per call.
         *
         * 当整组通道就是全部输出通道时，沿 x 相邻的两个像素由**一次**点积调用答完：此时
         * `out_per_group == out_c`，两个窗口在缓冲里相邻、两份累加器也相邻，正是 `pixel_count`
         * 定义的布局。其它形状仍是一调用一个窗口。 */
        /* The library owns the rule about whether pairing is the better of its two
         * implementations on this build; the runtime only supplies the shape conditions. Both
         * implementations stay compiled and produce bit-identical output.
         *
         * 成对是不是本构建里更好的那一种实现，由**库**的规则回答；运行时只提供形状条件。两种实现
         * 都留在构建里，输出逐位相同。 */
#if defined(__aarch64__)
        const bool can_pair = (plan.dense_window != 0U) && (plan.groups == 1U) && (plan.out_per_group == plan.out_c) &&
                              (plan.out_w >= 2U) && (infr_kernel_pairs_windows() != 0);
#else
        /* The rule lives in the library and answers 0 on this build; saying so *here* as well is
         * what lets the compiler emit exactly the pre-pairing loop. A runtime false still leaves
         * the general shape in place, and on AArch32 that shape alone measured 3.5% (2026-12-09:
         * 0.8140 with a runtime false, 0.7794 with a compile-time one, baseline 0.7783). The
         * duplication is a build fact, not a second rule: the pair is an AArch64-only
         * implementation, so a 32-bit build does not carry it at all.
         *
         * 规则在库里、本构建答 0；**这里再说一次**，编译器才发得出成对之前的那条循环。运行期的
         * false 仍会把通用形状留在原地，而那个形状在 AArch32 上本身就值 3.5%（实测：运行期 false
         * 0.8140、编译期 false 0.7794、基线 0.7783）。这份重复是**构建事实**、不是第二条规则：
         * 成对是 AArch64 专属实现，32 位构建根本不带它。 */
        const bool can_pair = false;
#endif
        uint32_t pw = 1U;
        for (uint32_t ox = 0U; ox < plan.out_w && status == INFR_OK; ox += pw) {
            const bool paired = can_pair && (ox + 1U < plan.out_w);
            pw = paired ? 2U : 1U;
            const int32_t base_x = static_cast<int32_t>(ox * plan.stride_w) - static_cast<int32_t>(plan.pad_w);
            int8_t* pixel = out + ((static_cast<size_t>(oy) * plan.out_w) + ox) * plan.out_c;

            /* One gather, used once or twice; the channel base travels as an argument. */
            const auto gather_window = [&](int8_t* dst, int32_t bx, uint32_t channel_base) INFR_CONV2D_ALWAYS_INLINE {
                const bool interior = (plan.dense_window != 0U) && (base_y >= 0) && (bx >= 0) &&
                                      (base_y + static_cast<int32_t>(plan.kh) <= static_cast<int32_t>(plan.in_h)) &&
                                      (bx + static_cast<int32_t>(plan.kw) <= static_cast<int32_t>(plan.in_w));
                if (interior && plan.groups == 1U) {
                    const size_t row_bytes = static_cast<size_t>(plan.kw) * plan.in_c;
                    for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                        const int8_t* row = in + (((static_cast<size_t>(base_y) + ky) * plan.in_w + bx) * plan.in_c);
                        int8_t* dst_row = dst + (static_cast<size_t>(ky) * row_bytes);
                        /* row_bytes comes from the validated window width and channel count.
                         * row_bytes 来自已校验的窗口宽度与通道数。 */
                        std::memcpy(dst_row, row, row_bytes); /* DevSkim: ignore DS121708 */
                    }
                } else {
                    for (uint32_t ky = 0U; ky < plan.kh; ++ky) {
                        for (uint32_t kx = 0U; kx < plan.kw; ++kx) {
                            const int32_t iy = base_y + static_cast<int32_t>(ky);
                            const int32_t ix = bx + static_cast<int32_t>(kx);
                            const uint32_t slot = ((ky * plan.kw) + kx) * plan.in_per_group;
                            for (uint32_t ci = 0U; ci < plan.in_per_group; ++ci) {
                                dst[slot + ci] = gather_one_i8(in, plan, channel_base + ci, iy, ix);
                            }
                        }
                    }
                }
            };

            for (uint32_t group = 0U; group < plan.groups; ++group) {
                const uint32_t channel_base = group * plan.in_per_group;
                /* Same split as the fp32 path, and for the same reason: the bounds test is per
                 * tap and independent of the channel, and on the interior there is nothing to test.
                 * With one group the window's `(ky, kx, ci)` order is the input's `(row, kx, ci)`
                 * order, so a whole window row is one contiguous byte run in the input and one
                 * bulk move replaces `kw * in_c` scalar gathers.
                 *
                 * 与 fp32 路径同一个分叉、同一个理由：越界判断按抽头、与通道无关，而内部像素根本
                 * 没有可判的。只有一组时窗口的 `(ky, kx, ci)` 顺序就是输入的 `(行, kx, ci)` 顺序，
                 * 于是一整行窗口在输入里是一段连续字节，一次批量移动代替 `kw * in_c` 次标量 gather。 */
                gather_window(window, base_x, channel_base);
                if (pw == 2U) {
                    gather_window(window + plan.window_len, base_x + static_cast<int32_t>(plan.stride_w), channel_base);
                }

                /* One call for the whole group: the row count travels as `channel_count`, which is
                 * how many output channels the call answers, and every tier's `dot` body loops rows
                 * outside its vector path. This is the call the earlier measurement priced at 41%
                 * of the operator on the SoC: the weights of a group are contiguous
                 * (`out_per_group` rows of `window_len`), and the accumulators are too, so nothing
                 * but the call boundary was ever between the two loops.
                 *
                 * 整组一次调用：行数走 `channel_count`（本次调用要答几个输出通道），每个档位的
                 * `dot` 体都在自己的向量路径**外面**套一层行循环。这就是早先测到在 SoC 上占算子
                 * **41%** 的那个调用：一组的权重是连续的（`out_per_group` 行、
                 * 每行 `window_len`），累加器也是连续的，所以两个循环之间从来只隔着一个调用边界。 */
                {
                    const uint32_t first = group * plan.out_per_group;
                    const int8_t* group_weights = weights + (static_cast<size_t>(first) * plan.window_len);
                    infr_quant dot_quant{};
                    dot_quant.kind = INFR_QUANT_PER_TENSOR;
                    dot_quant.channel_count = plan.out_per_group;
                    /* `pixel_count` is what makes the pair one call: window-major outputs, so the
                     * two pixels' channel blocks land next to each other in `accum`. `pw > 1`
                     * implies one group, hence `first == 0` and the block is `accum[0..2*out_c)`.
                     *
                     * `pixel_count` 正是"一对像素一次调用"的开关：输出按窗口优先，所以两个
                     * 像素的通道块在 `accum` 里紧挨着。`pw > 1` 蕴含只有一组，于是 `first == 0`，
                     * 写的就是 `accum[0..2*out_c)`。 */
                    dot_quant.pixel_count = pw;
                    const void* dot_inputs[2] = {window, group_weights};
                    void* dot_output[1] = {accum + first};
                    status = dot->fn(dot_inputs, dot_output, plan.window_len, &dot_quant);
                    if (status != INFR_OK) {
                        break;
                    }
                }
            }
            if (status != INFR_OK) {
                break;
            }

            /* The correction, the requantisation and the store run once per window: the pair shares
             * its dot call, not its output. `accum` and `pixel` advance one channel block at a time,
             * which is the window-major layout the kernel wrote.
             *
             * 校正、再量化、写回按窗口各跑一次：一对像素共用的是点积调用，不是输出。`accum` 与
             * `pixel` 每次前进一个通道块，正是内核写下的窗口优先布局。 */
            for (uint32_t pp = 0U; pp < pw && status == INFR_OK; ++pp) {
                const int32_t* accum_pw = accum + (static_cast<size_t>(pp) * plan.out_c);
                int8_t* pixel_pw = pixel + (static_cast<size_t>(pp) * plan.out_c);

                /* The requantisation, once per pixel when the multiplier is the same for
       * every channel and once per channel otherwise. Both paths are the same
       * kernel with the same rounding; only the number of calls changes, so a
       * graph with a per-tensor filter gets the batching and a per-channel one
       * keeps the slicing rule quant.c states.
       *
       * 再量化：乘子对所有通道相同时每像素一次，否则每通道一次。两条路走同一个内核、同一条
       * 舍入；变的只是调用次数——所以逐张量滤波器拿到批处理，逐通道的仍遵守
       * quant.c 写的切片 规则。 */
                if (per_tensor_filter) {
                    const void* requant_inputs[2] = {accum_pw, eff_bias};
                    void* requant_outputs[1] = {pixel_pw};
                    status = requant->fn(requant_inputs, requant_outputs, plan.out_c, &tensor_quant);
                    if (status != INFR_OK) {
                        break;
                    }
                } else {
                    /* One call for the whole pixel, exactly like the per-tensor branch: the per-channel
                 * multipliers travel as data (`requant_pairs`), so batching no longer needs one call
                 * per output channel. Measured on the 8x8x4 -> 8 convolution: 216,246 -> 157,727
                 * instructions, 27% of the operator, with the arithmetic and the rounding unchanged.
                 * What used to be here -- a zero-initialised 48-byte record, a double
                 * division and a Q0.31 conversion, per output element -- was ~240 instructions per
                 * element before the pairs existed.
                 *
                 * 整像素一次调用，和逐张量分支完全一样：逐通道乘子作为**数据**（`requant_pairs`）
                 * 一起过去，所以批处理不再需要"每输出通道一次调用"。8x8x4 → 8 通道的卷积实测：
                 * 216,246 → 157,727 条指令，占整个算子 27%，而算术与舍入一个字都没变。
                 * 这里原来的做法——一条清零的 48 字节记录、一次双精度除法、一次
                 * Q0.31 转换，每个输出元素一遍——在乘子对出现之前实测约 240 条指令/元素。 */
                    const void* requant_inputs[2] = {accum_pw, eff_bias};
                    void* requant_outputs[1] = {pixel_pw};
                    status = requant->fn(requant_inputs, requant_outputs, plan.out_c, &element_quant);
                    if (status != INFR_OK) {
                        break;
                    }
                }
            }
        }
    }

    const infr_status released = infr_workspace_release(workspace, mark);
    return status == INFR_OK ? released : status;
}

/**
 * @brief [en] Implements the public `infr_conv2d_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_conv2d_i8` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_conv2d_i8(const infr_tensor* input, const infr_tensor* filter, const int32_t* bias,
                           const infr_conv2d_params* params, infr_tensor* output, infr_workspace* workspace) {
    return conv2d_i8_impl(input, filter, bias, params, output, workspace, nullptr);
}

/**
 * @brief [en] Implements the public `infr_conv2d_i8_trace` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_conv2d_i8_trace` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_conv2d_i8_trace(const infr_tensor* input, const infr_tensor* filter, const int32_t* bias,
                                 const infr_conv2d_params* params, infr_tensor* output, infr_workspace* workspace,
                                 infr_conv2d_trace* trace) {
    const infr_status trace_status = infr_detail::validate_conv2d_trace(trace);
    if (trace_status != INFR_OK) {
        return trace_status;
    }
    return conv2d_i8_impl(input, filter, bias, params, output, workspace, trace);
}
