// Conan::ImportStart
#include <infinfer/runtime/graph.h>

#include <cstring>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Transpose convolution as an L2 composition: gather, dot product, bias add.
 * @brief [zh] 转置卷积作为 L2 组合：gather、点积、加偏置。
 * @since 0.1.0
 */

/* No arithmetic lives in this file, and that is the whole design. A dot product is a call to the
 * registered `fc`, a bias is a call to the registered `add`; what is written here is only the part
 * that needs shape -- which filter taps land on a real input pixel, and where the result goes.
 *
 * 这个文件里一行算术都没有，而这正是设计本身。点积是对已注册 `fc` 的调用，偏置是对已注册 `add` 的
 * 调用；这里写的只有真正需要 shape 的部分——哪些滤波器抽头落在真实输入像素上、结果写到哪儿。 */

namespace {

/* Derived once, then only read -- so the loop cannot run without a plan, and a plan cannot exist
 * unless every check passed.
 *
 * 只推导一次、之后只读——于是循环不可能在没有 plan 的情况下跑，而检查没过就不存在 plan。 */
struct transpose_plan {
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t kh;
    uint32_t kw;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t pad_top;
    uint32_t pad_left;
};

infr_status build_plan(const infr_tensor* input, const infr_tensor* filter, const infr_conv_transpose_params* params,
                       const infr_tensor* output, transpose_plan* plan) {
    if (input->shape.rank != 4U || filter->shape.rank != 4U || output->shape.rank != 4U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t in_h = input->shape.dims[1];
    const uint32_t in_w = input->shape.dims[2];
    const uint32_t in_c = input->shape.dims[3];
    const uint32_t out_h = output->shape.dims[1];
    const uint32_t out_w = output->shape.dims[2];
    const uint32_t out_c = output->shape.dims[3];
    if (params->kernel_h == 0U || params->kernel_w == 0U || params->stride_h == 0U || params->stride_w == 0U ||
        params->in_channels == 0U || params->out_channels == 0U || in_h == 0U || in_w == 0U || out_h == 0U ||
        out_w == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (in_c != params->in_channels || out_c != params->out_channels) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* OHWI, the layout the forward convolution reads and the layout TFLite stores: measured on two
     * real models, `[64, 3, 4, 64]` against a `[1, 1, 5, 64]` input and `[32, 3, 4, 32]` against
     * `[1, 1, 20, 32]`. My first version assumed the transposed convention (HWOC) because the
     * operator is called "transpose"; the arithmetic of a transpose convolution is transposed, its
     * **filter storage is not**.
     *
     * OHWI，前向卷积读的布局，也是 TFLite 存储的布局：在两个真实模型上量过——`[64, 3, 4, 64]` 对
     * `[1, 1, 5, 64]` 输入、`[32, 3, 4, 32]` 对 `[1, 1, 20, 32]`。我的第一版按"转置卷积"这个名字假设
     * 了转置的约定（HWOC）；转置的是**算术**，滤波器的**存储不是**。 */
    if (filter->shape.dims[0] != params->out_channels || filter->shape.dims[1] != params->kernel_h ||
        filter->shape.dims[2] != params->kernel_w || filter->shape.dims[3] != params->in_channels) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The output extent is the caller's statement of intent; check that the padding agrees with it
     * rather than silently computing a different map into the buffer we were handed.
     *
     * 输出尺寸是调用方的主张；这里核对填充是否与它一致，而不是悄悄算出一张不同的图写进别人递来的
     * 缓冲区。 */
    const uint64_t span_h = ((uint64_t)(in_h - 1U) * params->stride_h) + params->kernel_h;
    const uint64_t span_w = ((uint64_t)(in_w - 1U) * params->stride_w) + params->kernel_w;
    if (span_h < (uint64_t)params->pad_top + (uint64_t)params->pad_bottom ||
        span_w < (uint64_t)params->pad_left + (uint64_t)params->pad_right) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((span_h - (uint64_t)params->pad_top - (uint64_t)params->pad_bottom) != out_h ||
        (span_w - (uint64_t)params->pad_left - (uint64_t)params->pad_right) != out_w) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    plan->in_h = in_h;
    plan->in_w = in_w;
    plan->in_c = in_c;
    plan->out_h = out_h;
    plan->out_w = out_w;
    plan->out_c = out_c;
    plan->kh = params->kernel_h;
    plan->kw = params->kernel_w;
    plan->stride_h = params->stride_h;
    plan->stride_w = params->stride_w;
    plan->pad_top = params->pad_top;
    plan->pad_left = params->pad_left;
    return INFR_OK;
}

} // namespace

infr_status infr_conv_transpose_output_shape(const infr_conv_transpose_params* params, const infr_shape* input_shape,
                                             infr_shape* out_shape) {
    if (params == nullptr || input_shape == nullptr || out_shape == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (input_shape->rank != 4U || params->kernel_h == 0U || params->kernel_w == 0U || params->stride_h == 0U ||
        params->stride_w == 0U || params->in_channels == 0U || params->out_channels == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint64_t span_h = ((uint64_t)(input_shape->dims[1] - 1U) * params->stride_h) + params->kernel_h;
    const uint64_t span_w = ((uint64_t)(input_shape->dims[2] - 1U) * params->stride_w) + params->kernel_w;
    const uint64_t drop_h = (uint64_t)params->pad_top + (uint64_t)params->pad_bottom;
    const uint64_t drop_w = (uint64_t)params->pad_left + (uint64_t)params->pad_right;
    if (span_h <= drop_h || span_w <= drop_w) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Built through `infr_shape_init` rather than by assigning fields: a shape carries a derived
     * element count as well as its extents, and a hand-filled struct leaves that field at zero. The
     * first version of this function did exactly that, and the failure surfaced as
     * `infr_tensor_init` refusing a shape the operator had just computed -- which reads like an
     * operator bug and is really a second definition of what a valid shape is.
     *
     * 走 `infr_shape_init` 而不是逐字段赋值：shape 除了各轴长度还带一个派生的元素个数，手工填的结构体
     * 会把这个字段留成零。本函数的第一版正是那样，于是失败表现为 `infr_tensor_init` 拒绝一个刚由算子
     * 算出的形状——看起来像算子的 bug，实际是"合法形状"被定义了第二次。 */
    const uint32_t dims[4] = {1U, (uint32_t)(span_h - drop_h), (uint32_t)(span_w - drop_w), params->out_channels};
    return infr_shape_init(out_shape, 4U, dims);
}

infr_status infr_conv_transpose_f32(const infr_tensor* input, const infr_tensor* filter, const float* bias,
                                    const infr_conv_transpose_params* params, infr_tensor* output,
                                    infr_workspace* workspace) {
    if (input == nullptr || filter == nullptr || params == nullptr || output == nullptr || workspace == nullptr ||
        input->data == nullptr || filter->data == nullptr || output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The dtype gate comes before the geometry, for the same reason it does in the forward
     * convolution: the documented contract answers UNSUPPORTED for an unsupported dtype, and a
     * caller whose tensor is the wrong type should not first be told its filter shape is wrong.
     *
     * dtype 检查排在几何之前，理由与前向卷积相同：契约说"不支持的 dtype 回答 UNSUPPORTED"，而张量
     * 类型错了的调用方不该先被告知滤波器形状有问题。 */
    if (!infr_detail::is_f32(input) || !infr_detail::is_f32(filter) || !infr_detail::is_f32(output)) {
        return INFR_ERR_UNSUPPORTED;
    }
    transpose_plan plan{};
    infr_status status = build_plan(input, filter, params, output, &plan);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* dot = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (dot == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    /* `add` is needed whether or not a bias arrives: the bias step is `0 + bias` and every tap is
     * accumulated with it, so a graph without a bias still runs through the same cell rather than
     * through a second, hand-written accumulation loop.
     *
     * 不管有没有偏置都需要 `add`：偏置步是 `0 + bias`，每个抽头也用它累加，于是没有偏置的图同样
     * 走这个格，而不是走第二段手写的累加循环。 */
    const infr_kernel_desc* sum_vec = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (sum_vec == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const size_t mark = infr_workspace_mark(workspace);
    void* acc_raw = nullptr;
    void* row_raw = nullptr;
    if (infr_workspace_alloc(workspace, (size_t)plan.out_c * sizeof(float), sizeof(float), &acc_raw) != INFR_OK ||
        infr_workspace_alloc(workspace, (size_t)plan.in_c * sizeof(float), sizeof(float), &row_raw) != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    float* acc = (float*)acc_raw;
    float* row = (float*)row_raw;
    const float* input_rows = (const float*)input->data;
    const float* taps = (const float*)filter->data;
    float* out = (float*)output->data;

    for (uint32_t oh = 0U; oh < plan.out_h; ++oh) {
        for (uint32_t ow = 0U; ow < plan.out_w; ++ow) {
            float* pixel = out + (((size_t)oh * plan.out_w) + ow) * plan.out_c;
            std::memset(pixel, 0, (size_t)plan.out_c * sizeof(float));
            if (bias != nullptr) {
                const void* sources[2] = {bias, pixel};
                void* dest = pixel;
                status = sum_vec->fn(sources, &dest, plan.out_c, nullptr);
                if (status != INFR_OK) {
                    (void)infr_workspace_release(workspace, mark);
                    return status;
                }
            }
            for (uint32_t kh = 0U; kh < plan.kh; ++kh) {
                /* A tap contributes only when the corresponding input pixel exists: with a stride
                 * above one, two of every three taps land between pixels, and this is the check
                 * that keeps them out. The subtraction is done on a signed value first, because
                 * `oh + pad_top - kh` can be negative and an unsigned wrap would look like a
                 * huge in-range index.
                 *
                 * 只有对应输入像素存在时抽头才贡献：步长大于 1 时每三个抽头有两个落在像素之间，这
                 * 个检查把它们挡在外面。减法先在**有符号**值上做，因为 `oh + pad_top - kh` 可能为负，
                 * 无符号回绕会看起来像一个巨大的合法下标。 */
                const long long numerator_h = (long long)oh + (long long)plan.pad_top - (long long)kh;
                if (numerator_h < 0 || (numerator_h % (long long)plan.stride_h) != 0) {
                    continue;
                }
                const long long ih = numerator_h / (long long)plan.stride_h;
                if (ih < 0 || (uint64_t)ih >= plan.in_h) {
                    continue;
                }
                for (uint32_t kw = 0U; kw < plan.kw; ++kw) {
                    const long long numerator_w = (long long)ow + (long long)plan.pad_left - (long long)kw;
                    if (numerator_w < 0 || (numerator_w % (long long)plan.stride_w) != 0) {
                        continue;
                    }
                    const long long iw = numerator_w / (long long)plan.stride_w;
                    if (iw < 0 || (uint64_t)iw >= plan.in_w) {
                        continue;
                    }
                    const float* source = input_rows + ((((size_t)ih * plan.in_w) + (size_t)iw) * plan.in_c);
                    std::memcpy(row, source, (size_t)plan.in_c * sizeof(float));
                    for (uint32_t oc = 0U; oc < plan.out_c; ++oc) {
                        /* OHWI: the tap for this output channel is a contiguous `in_channels` row.
                         *
                         * OHWI：这个输出通道的抽头是一段连续的 `in_channels` 行。 */
                        const float* weight = taps + (((((size_t)oc * plan.kh) + kh) * plan.kw) + kw) * plan.in_c;
                        const void* sources[2] = {row, weight};
                        void* dest = &acc[oc];
                        status = dot->fn(sources, &dest, plan.in_c, nullptr);
                        if (status != INFR_OK) {
                            (void)infr_workspace_release(workspace, mark);
                            return status;
                        }
                    }
                    {
                        const void* sources[2] = {acc, pixel};
                        void* dest = pixel;
                        status = sum_vec->fn(sources, &dest, plan.out_c, nullptr);
                        if (status != INFR_OK) {
                            (void)infr_workspace_release(workspace, mark);
                            return status;
                        }
                    }
                }
            }
        }
    }
    (void)infr_workspace_release(workspace, mark);
    return INFR_OK;
}
