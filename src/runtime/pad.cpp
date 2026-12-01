// Conan::ImportStart
#include <cstddef>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Constant padding: the operator a model uses to make an odd extent even.
 * @brief [zh] 常量填充：模型把奇数尺寸凑成偶数时用的算子。
 * @note [en] Why this is a composed operator and not a kernel: the pad amounts are per-axis, and
 *            a kernel signature carries no shape -- only a pointer, a length and the quantisation.
 *            What a kernel *can* do is copy a run,
 *            so the loop here is the same one `slice` uses in reverse -- per output row, one
 *            `copy` for the part that came from the input and two fills for the parts that did
 *            not.
 * @note [zh] 为什么这是组合算子而不是内核：填充量是逐轴的，而内核签名里只有指针、长度与量化
 *            参数，没有形状。
 *            内核**能**做的是拷贝一段，所以这里的循环就是 `slice` 的反向版本——每个输出行一次
 *            `copy` 搬来输入的那部分，两段填充补上不是输入的部分。
 * @note [en] Only the constant mode exists. TFLite's `PAD`/`PADV2` and ONNX's `Pad` with
 *            `mode=constant` are what the census found in real models; `REFLECT` and `EDGE` are
 *            different operators with different index arithmetic, and declaring them here without
 *            a body would put two cells in the census that nothing can fill.
 * @note [zh] 只有常量模式。清点到的真实模型用的是 TFLite `PAD`/`PADV2` 与 ONNX `mode=constant`
 *            的 `Pad`；`REFLECT`/`EDGE` 是索引算术完全不同的另外两个算子，在这里声明却没有实现体
 *            等于往 census 里放两格永远填不上的东西。
 * @since 0.1.0
 */

namespace {

/* A row fill that goes through nothing but the pointer: the value is a constant, so this is a
 * store loop and a kernel call would only add a lookup.
 *
 * 只碰指针的行填充：值是常量，所以这就是一个写循环，走内核调用只会多一次查表。 */
void fill(float* row, uint32_t count, float value) {
    for (uint32_t i = 0U; i < count; ++i) {
        row[i] = value;
    }
}

} // namespace

infr_status infr_pad_output_shape(const infr_tensor* input, const infr_pad_params* params, infr_shape* out_shape) {
    uint32_t dims[INFR_TENSOR_MAX_RANK] = {0U};
    uint32_t axis;

    if (input == nullptr || params == nullptr || out_shape == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (params->rank == 0U || params->rank > INFR_TENSOR_MAX_RANK || params->rank != input->shape.rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (axis = 0U; axis < params->rank; ++axis) {
        dims[axis] = input->shape.dims[axis] + params->before[axis] + params->after[axis];
    }
    return infr_shape_init(out_shape, params->rank, dims);
}

infr_status infr_pad_f32(const infr_tensor* input, const infr_pad_params* params, infr_tensor* output) {
    const infr_kernel_desc* copy;
    infr_shape want;
    infr_status status;
    uint32_t rank;
    uint32_t in[INFR_TENSOR_MAX_RANK] = {0U};
    uint32_t out[INFR_TENSOR_MAX_RANK] = {0U};
    uint32_t stride[INFR_TENSOR_MAX_RANK] = {0U};
    uint32_t coord[INFR_TENSOR_MAX_RANK] = {0U};
    uint32_t last;
    uint32_t outer;
    uint32_t row;
    float* dst;
    const float* src;

    status = infr_pad_output_shape(input, params, &want);
    if (status != INFR_OK) {
        return status;
    }
    if (output->dtype != INFR_DTYPE_F32 || output->shape.rank != want.rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (rank = 0U; rank < want.rank; ++rank) {
        if (output->shape.dims[rank] != want.dims[rank]) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        in[rank] = input->shape.dims[rank];
        out[rank] = want.dims[rank];
    }
    /* The innermost axis carries the runs, so its stride is 1 and the outer strides are the
     * input's own row-major strides -- computed here rather than taken on trust from a caller
     * whose tensor might be a view.
     *
     * 末轴承载连续段，所以它的步长是 1，外层步长就是输入自己的行主序步长——在这里算出来，而不是
     * 相信调用方的张量（它可能是个视图）。 */
    last = rank - 1U;
    stride[last] = 1U;
    for (row = last; row > 0U; --row) {
        stride[row - 1U] = stride[row] * in[row];
    }
    outer = 1U;
    for (row = 0U; row < last; ++row) {
        outer *= out[row];
    }

    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    copy = infr_kernel_find_best("copy", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (copy == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    for (row = 0U; row < outer; ++row) {
        /* Decompose the output row index into the outer axes, then subtract the near pad to get
         * the input coordinate. A row whose input coordinate falls outside the input is entirely
         * padding, which is the case a test that only pads at the end never exercises.
         *
         * 把输出行下标拆成外层各轴的坐标，再减去近端填充得到输入坐标。输入坐标落到输入之外的
         * 行整行都是填充——这正是"只在末尾填充"的测试永远测不到的那一档。 */
        uint32_t rest = row;
        bool inside = true;
        ptrdiff_t offset = 0;
        dst = static_cast<float*>(output->data) + (static_cast<size_t>(row) * out[last]);
        for (uint32_t axis = 0U; axis < last; ++axis) {
            const uint32_t extent = out[last - 1U - axis];
            coord[last - 1U - axis] = rest % extent;
            rest /= extent;
        }
        for (uint32_t axis = 0U; axis < last; ++axis) {
            if (coord[axis] < params->before[axis] || coord[axis] >= params->before[axis] + in[axis]) {
                inside = false;
                break;
            }
            offset += static_cast<ptrdiff_t>(coord[axis] - params->before[axis]) * stride[axis];
        }
        fill(dst, params->before[last], params->value);
        if (!inside) {
            fill(dst + params->before[last], in[last], params->value);
        } else {
            const void* copy_in[1] = {static_cast<const float*>(input->data) + offset};
            void* copy_out[1] = {dst + params->before[last]};
            status = copy->fn(copy_in, copy_out, in[last], nullptr);
            if (status != INFR_OK) {
                return status;
            }
        }
        fill(dst + params->before[last] + in[last], params->after[last], params->value);
    }
    return INFR_OK;
}
