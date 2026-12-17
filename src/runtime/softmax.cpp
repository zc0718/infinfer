// Conan::ImportStart
#include <cstddef>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Softmax as an L2 composition: gather a slice, subtract its max, `exp`, `sum`, `scale`.
 * @brief [zh] softmax 作为 L2 组合：取出一个切片，减最大值，`exp`、`sum`、`scale`。
 * @since 0.1.0
 */

/* Three decisions, in the order they cost something.
 *
 * The slice is gathered first because the axis being normalised is not contiguous: elements along
 * it are `inner` apart. This is the same shape `mean` has, and it is the only shape-dependent work
 * in the operator -- every arithmetic step below comes from the registry, so this file contains no
 * arithmetic of its own.
 *
 * The max is subtracted before `exp`, because that is what makes the result finite for logits
 * above ~88: without it `expf` overflows to infinity and the division yields NaN. It is one scalar
 * subtraction per element, spent as a `shift` kernel rather than as a loop here, so the reason the
 * kernel exists is visible at the call site.
 *
 * The divide is `scale` with the reciprocal, computed once per slice: one division instead of one
 * per element, and the same kernel `mean` already uses.
 *
 * 三个决定，按代价从大到小。
 *
 * 先 gather 出切片，因为被归一化的那条轴并不连续：沿它的元素相隔 `inner` 个。这与 `mean`
 * 是同一形状，也是本算子唯一依赖 shape 的活——下面的每一步算术都来自注册表，所以这个文件
 * 自己没有任何算术。
 *
 * 在 `exp` 之前减去最大值，是为了让 logit 超过约 88 时结果仍然有限：不减的话 `expf` 溢出成
 * 无穷、除法得到 NaN。代价是每元素一次标量减法，做成 `shift` 内核而不是这里的循环，这样
 * 那个内核为什么存在，在调用处就能看见。
 *
 * 除法用 `scale` 乘倒数，每个切片只算一次：一次除法而不是每元素一次，且与 `mean` 用的是同
 * 一个内核。
 *
 * int8 does not use that chain, and that is the fourth decision. There is no int8 `exp`
 * primitive, and the composition above would have to grow one -- so instead this operator calls a
 * single row body, `softmax_row`, once per slice. The shape work (gather, stride, scatter) is the
 * same; only arithmetic moved, from five kernels to one. The body fixes the output convention at
 * scale 1/256 and zero point -128, so this operator **checks** the output tensor's quantisation
 * against that and refuses a model that asks for a different one, rather than writing bytes that
 * mean something else.
 *
 * int8 不走那条链，这是第四个决定。没有 int8 的 `exp` 原语，上面的组合就得长出一个——
 * 所以这里改成每个切片调用一次行体 `softmax_row`。shape 的活（gather、步长、scatter）不变，
 * 变的只有算术：五个内核变成一个。行体把输出约定钉在 scale 1/256、零点 -128，所以本算子会
 * **检查**输出张量的量化是否如此，并对要求其它约定的模型拒绝执行，而不是写出含义不同的字节。
 */

/**
 * @brief [en] Softmax over one axis: `exp(x - max(x)) / sum(exp(x - max(x)))`.
 * @brief [zh] 对一条轴做 softmax：`exp(x - max(x)) / sum(exp(x - max(x)))`。
 * @param input [en] fp32 tensor of rank 1..`INFR_TENSOR_MAX_RANK`.
 * @param input [zh] 秩为 1..`INFR_TENSOR_MAX_RANK` 的 fp32 张量。
 * @param params [en] The axis to normalise over.
 * @param params [zh] 被归一化的那条轴。
 * @param output [en] fp32 output with the input's shape; the data is overwritten.
 * @param output [zh] 形状与输入相同的 fp32 输出；数据会被覆盖。
 * @param workspace [en] Scratch source; must hold `dim(axis) + 2` floats.
 * @param workspace [zh] 临时空间来源；需能放下 `dim(axis) + 2` 个 float。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, an axis out of range or a shape
 *         mismatch; INFR_ERR_UNSUPPORTED for a non-fp32 tensor; INFR_ERR_BUFFER_TOO_SMALL when the
 *         workspace cannot hold one slice plus two scalars; INFR_ERR_NOT_IMPLEMENTED when a
 *         required kernel is missing.
 * @since 0.1.0
 */
infr_status infr_softmax_f32(const infr_tensor* input, const infr_softmax_params* params, infr_tensor* output,
                             infr_workspace* workspace) {
    if (input == nullptr || params == nullptr || output == nullptr || workspace == nullptr || input->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool int8_path = input->dtype == INFR_DTYPE_I8;
    const bool f32_pair = infr_detail::is_f32(input) && infr_detail::is_f32(output);
    const bool f16_pair = input->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    if (!int8_path && !f32_pair && !f16_pair) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (input->dtype != output->dtype) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t rank = input->shape.rank;
    if (rank == 0U || rank > INFR_TENSOR_MAX_RANK || params->axis >= rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (output->shape.rank != rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t a = 0U; a < rank; ++a) {
        if (output->shape.dims[a] != input->shape.dims[a]) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }

    size_t outer = 1U;
    size_t inner = 1U;
    for (uint32_t a = 0U; a < params->axis; ++a) {
        outer *= input->shape.dims[a];
    }
    for (uint32_t a = params->axis + 1U; a < rank; ++a) {
        inner *= input->shape.dims[a];
    }
    const uint32_t length = input->shape.dims[params->axis];
    if (length == 0U || outer == 0U || inner == 0U) {
        return INFR_OK; /* An empty tensor has no slice to normalise. */
    }

    const infr_status init = infr_kernel_init();
    if (init != INFR_OK) {
        return init;
    }

    if (int8_path) {
        /* The restricted cell: one row body per slice, and the output convention is a
         * precondition rather than a preference. `scale * 256 == 1` is tested with a whisker of
         * slack because exporters write 1/256 as a decimal; anything further away is a different
         * output encoding and cannot be served by this body.
         *
         * 受限格：每个切片一次行体调用，且输出约定是**前置条件**而不是偏好。
         * `scale * 256 == 1` 带一点余量地检查，因为导出器把 1/256 写成小数；再远就是另一种输出
         * 编码，这个体服务不了。 */
        if (input->quant.kind != INFR_QUANT_PER_TENSOR || !(input->quant.scale > 0.0F)) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (output->quant.kind != INFR_QUANT_PER_TENSOR || output->quant.zero_point != -128) {
            return INFR_ERR_UNSUPPORTED;
        }
        const float output_scale_256 = output->quant.scale * 256.0F;
        if (!(output_scale_256 > 0.999F) || !(output_scale_256 < 1.001F)) {
            return INFR_ERR_UNSUPPORTED;
        }
        /* The row body is the reference implementation's own arithmetic (`infr_softmax_i8`), not the
         * library's table-driven int8 softmax. On the detection head's records the two agree on 210
         * of 232 bytes and differ by one step on the other 22, and one step there is 294 of 1,024 box
         * bytes downstream. The guards above already pin the convention this body assumes,
         * so the table body is not kept as a fallback: it would be unreachable.
         *
         * 行体是**参考实现自己的算术**（`infr_softmax_i8`），不是库里的查表式 int8 softmax。在检测头
         * 自己的记录上，两者在 232 个字节里一致 210 个、其余 22 个差一步；而在那里差一步，下游就是
         * 1,024 个框字节里的 294 个。上面的守卫已经把本本体假定的约定钉死，所以查表本体
         * **不**留作回落——它不可达。 */
        const size_t mark = infr_workspace_mark(workspace);
        void* scratch_raw = nullptr;
        infr_status row_status =
            infr_workspace_alloc(workspace, 2U * static_cast<size_t>(length), alignof(float), &scratch_raw);
        if (row_status != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return row_status;
        }
        auto* gathered = static_cast<int8_t*>(scratch_raw);
        auto* normalised = gathered + length;
        const auto* bytes_in = static_cast<const int8_t*>(input->data);
        auto* bytes_out = static_cast<int8_t*>(output->data);

        for (size_t o = 0U; o < outer; ++o) {
            for (size_t i = 0U; i < inner; ++i) {
                const size_t base = (o * static_cast<size_t>(length) * inner) + i;
                for (uint32_t k = 0U; k < length; ++k) {
                    gathered[k] = bytes_in[base + (static_cast<size_t>(k) * inner)];
                }
                row_status = infr_softmax_i8(gathered, normalised, 1U, length, &input->quant, &output->quant);
                if (row_status != INFR_OK) {
                    (void)infr_workspace_release(workspace, mark);
                    return row_status;
                }
                for (uint32_t k = 0U; k < length; ++k) {
                    bytes_out[base + (static_cast<size_t>(k) * inner)] = normalised[k];
                }
            }
        }
        return infr_workspace_release(workspace, mark);
    }
    const infr_kernel_desc* max = infr_kernel_find_best("max", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* shift = infr_kernel_find_best("shift", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* exp = infr_kernel_find_best("exp", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* sum = infr_kernel_find_best("sum", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* scale = infr_kernel_find_best("scale", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (max == nullptr || shift == nullptr || exp == nullptr || sum == nullptr || scale == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    const size_t mark = infr_workspace_mark(workspace);
    void* slice_raw = nullptr;
    infr_status status =
        infr_workspace_alloc(workspace, (static_cast<size_t>(length) + 2U) * sizeof(float), alignof(float), &slice_raw);
    if (status != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return status;
    }

    auto* slice = static_cast<float*>(slice_raw);
    auto* peak = slice + length;        /* one reduced scalar */
    auto* factor = slice + length + 1U; /* the reciprocal of the sum */
    const auto* in = f16_pair ? nullptr : static_cast<const float*>(input->data);
    const auto* in16 = f16_pair ? static_cast<const uint16_t*>(input->data) : nullptr;
    auto* out = f16_pair ? nullptr : static_cast<float*>(output->data);
    auto* out16 = f16_pair ? static_cast<uint16_t*>(output->data) : nullptr;

    for (size_t o = 0U; o < outer; ++o) {
        for (size_t i = 0U; i < inner; ++i) {
            const size_t base = (o * static_cast<size_t>(length) * inner) + i;
            for (uint32_t k = 0U; k < length; ++k) {
                const size_t at = base + (static_cast<size_t>(k) * inner);
                slice[k] = f16_pair ? infr_f16_to_f32(in16[at]) : in[at];
            }

            const void* reduce_inputs[1] = {slice};
            void* reduce_output[2] = {peak, peak};
            status = max->fn(reduce_inputs, reduce_output, length, nullptr);
            if (status != INFR_OK) {
                (void)infr_workspace_release(workspace, mark);
                return status;
            }

            const float offset = -*peak;
            const void* shift_inputs[2] = {slice, &offset};
            void* shift_output[1] = {slice};
            status = shift->fn(shift_inputs, shift_output, length, nullptr);
            if (status != INFR_OK) {
                (void)infr_workspace_release(workspace, mark);
                return status;
            }

            status = exp->fn(reduce_inputs, shift_output, length, nullptr);
            if (status != INFR_OK) {
                (void)infr_workspace_release(workspace, mark);
                return status;
            }

            status = sum->fn(reduce_inputs, reduce_output, length, nullptr);
            if (status != INFR_OK) {
                (void)infr_workspace_release(workspace, mark);
                return status;
            }

            *factor = 1.0F / *peak;
            const void* scale_inputs[2] = {slice, factor};
            void* scale_output[1] = {slice};
            status = scale->fn(scale_inputs, scale_output, length, nullptr);
            if (status != INFR_OK) {
                (void)infr_workspace_release(workspace, mark);
                return status;
            }

            for (uint32_t k = 0U; k < length; ++k) {
                const size_t at = base + (static_cast<size_t>(k) * inner);
                if (f16_pair) {
                    out16[at] = infr_f16_from_f32(slice[k]);
                } else {
                    out[at] = slice[k];
                }
            }
        }
    }

    return infr_workspace_release(workspace, mark);
}
