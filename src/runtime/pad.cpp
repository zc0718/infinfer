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

void fill(int8_t* row, uint32_t count, int8_t value) {
    for (uint32_t i = 0U; i < count; ++i) {
        row[i] = value;
    }
}

void fill(uint16_t* row, uint32_t count, uint16_t value) {
    for (uint32_t i = 0U; i < count; ++i) {
        row[i] = value;
    }
}

/* The byte a quantised pad writes: in the quantised domain "zero" is the **zero point**, not the
 * byte `0`. Writing `0` into a tensor whose zero point is `-1` (this detector's input) would fill
 * the border with a real value one step away from zero, and the first convolution would see a
 * frame that is not there. `params->value` stays meaningful -- a model that pads with `v` gets
 * `round(v / scale) + zero_point` -- so the general case is served by the same expression.
 *
 * 量化填充写下的字节：在量化域里「零」是**零点**而不是字节 `0`。往一个零点为 `-1` 的
 * 张量里写 `0`（这个检测器的输入就是），边框上填的就不是零、而是差一步的实值，第一个卷积
 * 会看见一个并不存在的边框。`params->value` 仍然有意义——以 `v` 填充的模型得到
 * `round(v / scale) + zero_point`——所以同一条表达式就服务了一般情形。 */
int8_t pad_byte(const infr_quant* quant, float value) {
    double byte = static_cast<double>(quant->zero_point);
    if (value != 0.0F) {
        byte += static_cast<double>(value) / static_cast<double>(quant->scale);
    }
    if (byte <= -128.0) {
        return static_cast<int8_t>(-128);
    }
    if (byte >= 127.0) {
        return static_cast<int8_t>(127);
    }
    return static_cast<int8_t>(byte >= 0.0 ? byte + 0.5 : byte - 0.5);
}

/* The row loop itself, once, for both widths. A second copy of this loop would be a second
 * definition of where the input lands inside a padded row, and the two would drift on exactly
 * the case nothing tests: a row that is padding on both sides.
 *
 * 行循环本体，两种宽度共用一份。这个循环的第二个拷贝就是「输入落在填充行的哪里」的第二个定义，
 * 而两者会恰好在那没有任何测试覆盖的情形上漂移：两侧都是填充的行。 */
template <typename Element>
infr_status pad_body(const infr_tensor* input, const infr_pad_params* params, infr_tensor* output, Element fill_value,
                     infr_dtype dtype) {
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
    Element* dst;

    status = infr_pad_output_shape(input, params, &want);
    if (status != INFR_OK) {
        return status;
    }
    if (output->dtype != dtype || output->shape.rank != want.rank) {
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
    last = (want.rank > 0U && want.rank <= INFR_TENSOR_MAX_RANK) ? want.rank - 1U : 0U;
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
    copy = infr_kernel_find_best("copy", dtype, INFR_QUANT_NONE);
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
        dst = static_cast<Element*>(output->data) + (static_cast<size_t>(row) * out[last]);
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
        fill(dst, params->before[last], fill_value);
        if (!inside) {
            fill(dst + params->before[last], in[last], fill_value);
        } else {
            const void* copy_in[1] = {static_cast<const Element*>(input->data) + offset};
            void* copy_out[1] = {dst + params->before[last]};
            status = copy->fn(copy_in, copy_out, in[last], nullptr);
            if (status != INFR_OK) {
                return status;
            }
        }
        fill(dst + params->before[last] + in[last], params->after[last], fill_value);
    }
    return INFR_OK;
}

} // namespace

/**
 * @brief [en] Implements the public `infr_pad_output_shape` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_pad_output_shape` API。
 * @since 0.1.0
 * @attacher
 */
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

/**
 * @brief [en] Implements the public `infr_pad_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_pad_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_pad_f32(const infr_tensor* input, const infr_pad_params* params, infr_tensor* output) {
    if (input == nullptr || params == nullptr || output == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (input->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16) {
        if (!infr_detail::same_quant_mapping(input->quant, output->quant)) {
            return INFR_ERR_UNSUPPORTED;
        }
        return pad_body<uint16_t>(input, params, output, infr_f16_from_f32(params->value), INFR_DTYPE_F16);
    }
    return pad_body<float>(input, params, output, params->value, INFR_DTYPE_F32);
}

/**
 * @brief [en] Implements the public `infr_pad_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_pad_i8` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_pad_i8(const infr_tensor* input, const infr_pad_params* params, infr_tensor* output) {
    if (input == nullptr || params == nullptr || output == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Width first, then the mapping. A caller that handed this entry point an fp32 tensor has made an
     * argument mistake, and the two quantisation records of an fp32 tensor and an int8 one differ for
     * a reason that has nothing to do with the mistake -- reporting "unsupported quantisation" there
     * would name the wrong problem.
     *
     * 先看宽度、再看映射。把 fp32 张量交给本入口的调用方犯的是参数错误，而一个 fp32 与一个 int8
     * 张量的两份量化记录不同，其理由与这个错误毫无关系——在那里报「不支持的量化」等于点错了问题。
     */
    if (input->dtype != INFR_DTYPE_I8 || output->dtype != INFR_DTYPE_I8) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* A pad moves bytes and changes where they sit; it never changes what a byte means. Two
     * different mappings would produce a tensor whose border is a different real value from its
     * interior, and nothing downstream could tell -- the same reason `concat` refuses it (G-339).
     *
     * 填充搬字节、只改变它们的位置，从不改变一个字节的含义。两份不同的映射会产出一个边框与内部
     * 实值不同的张量，而下游无从分辨——`concat` 拒绝同一件事的理由（G-339）。 */
    if (!infr_detail::same_quant_mapping(input->quant, output->quant)) {
        return INFR_ERR_UNSUPPORTED;
    }
    return pad_body<int8_t>(input, params, output, pad_byte(&input->quant, params->value), INFR_DTYPE_I8);
}
