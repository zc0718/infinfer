// Conan::ImportStart
#include <infinfer/runtime/graph.h>

#include <cstdint>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Rotary position embedding as an L2 composition of `mul`, `scale` and `add`.
 * @brief [zh] 旋转位置编码，作为 `mul`、`scale`、`add` 的 L2 组合。
 * @since 0.1.0
 */

/* The pairing is the whole operator and it is written out rather than derived: with the "rotate
 * half" convention element `i` of the lower half mixes with element `i` of the upper half, so the
 * two halves are computed against each other with pointer offsets. An interleaved convention would
 * also run, produce plausible numbers, and be wrong -- the same failure shape as a permuted gate.
 *
 * 配对就是本算子的全部，而它是**写出来**的而不是推导出来的：在"旋转一半"约定下，低半区的第 `i` 个元素
 * 与高半区的第 `i` 个元素混合，所以两个半区按指针偏移互相计算。交错约定也照样能跑、照样产出看起来合理
 * 的数字，而且是错的——与门序搞错是同一种失败形状。 */

namespace {

struct rope_plan {
    std::uint32_t positions;
    std::uint32_t start;
    std::uint32_t heads;
    std::uint32_t dim;
    std::uint32_t half;
};

infr_status build_plan(const infr_tensor* input, const infr_tensor* cos_table, const infr_tensor* sin_table,
                       const infr_rope_params* params, const infr_tensor* output, rope_plan* plan) {
    if (input->shape.rank != 3U || cos_table->shape.rank != 2U || sin_table->shape.rank != 2U ||
        output->shape.rank != 3U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::uint32_t positions = input->shape.dims[0];
    const std::uint32_t heads = input->shape.dims[1];
    const std::uint32_t dim = input->shape.dims[2];
    if (positions == 0U || heads == 0U || dim == 0U || (dim % 2U) != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The tables must cover the rows this call reads, and no more is required: a decoder keeps one table
     * of every position it can ever reach and passes `start` per step, so demanding exactly `positions`
     * rows would refuse the only shape the decode path has.
     *
     * 表必须覆盖本次调用读的那些行，此外不要求更多：解码器保留一张覆盖所有可能位置的表、每步传
     * `start`，所以要求行数恰好等于 `positions` 会把解码路径唯一的形状拒之门外。 */
    if (params->positions != positions || cos_table->shape.dims[1] != dim || sin_table->shape.dims[1] != dim ||
        cos_table->shape.dims[0] < params->start + positions || sin_table->shape.dims[0] < params->start + positions ||
        output->shape.dims[0] != positions || output->shape.dims[1] != heads || output->shape.dims[2] != dim) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    plan->positions = positions;
    plan->start = params->start;
    plan->heads = heads;
    plan->dim = dim;
    plan->half = dim / 2U;
    return INFR_OK;
}

} // namespace

/**
 * @brief [en] Implements the public `infr_rope_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_rope_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_rope_f32(const infr_tensor* input, const infr_tensor* cos_table, const infr_tensor* sin_table,
                          const infr_rope_params* params, infr_tensor* output, infr_workspace* workspace) {
    if (input == nullptr || cos_table == nullptr || sin_table == nullptr || params == nullptr || output == nullptr ||
        workspace == nullptr || input->data == nullptr || cos_table->data == nullptr || sin_table->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool f32_pair = infr_detail::is_f32(input) && infr_detail::is_f32(cos_table) &&
                          infr_detail::is_f32(sin_table) && infr_detail::is_f32(output);
    const bool f16_pair = input->dtype == INFR_DTYPE_F16 && cos_table->dtype == INFR_DTYPE_F16 &&
                          sin_table->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    const bool i8_quad = input->dtype == INFR_DTYPE_I8 && cos_table->dtype == INFR_DTYPE_I8 &&
                         sin_table->dtype == INFR_DTYPE_I8 && output->dtype == INFR_DTYPE_I8;
    if (!f32_pair && !f16_pair && !i8_quad) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (i8_quad &&
        (!infr_detail::per_tensor_i8_ok(input->quant) || !infr_detail::per_tensor_i8_ok(cos_table->quant) ||
         !infr_detail::per_tensor_i8_ok(sin_table->quant) || !infr_detail::per_tensor_i8_ok(output->quant))) {
        return INFR_ERR_UNSUPPORTED;
    }
    rope_plan plan{};
    infr_status status = build_plan(input, cos_table, sin_table, params, output, &plan);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* multiply = infr_kernel_find_best("mul", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* scaled = infr_kernel_find_best("scale", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* plus = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (multiply == nullptr || scaled == nullptr || plus == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const std::size_t mark = infr_workspace_mark(workspace);
    void* scratch_raw = nullptr;
    const std::size_t scratch_floats = ((f16_pair || i8_quad) ? 5U : 1U) * static_cast<std::size_t>(plan.dim);
    if (infr_workspace_alloc(workspace, scratch_floats * sizeof(float), alignof(float), &scratch_raw) != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    auto* scratch = static_cast<float*>(scratch_raw);
    if (f16_pair) {
        auto* row = scratch;
        auto* cbuf = scratch + plan.dim;
        auto* sbuf = scratch + (2U * plan.dim);
        auto* obuf = scratch + (3U * plan.dim);
        auto* tmp = scratch + (4U * plan.dim);
        const auto* in16 = static_cast<const uint16_t*>(input->data);
        const auto* cos16 = static_cast<const uint16_t*>(cos_table->data);
        const auto* sin16 = static_cast<const uint16_t*>(sin_table->data);
        auto* out16 = static_cast<uint16_t*>(output->data);
        const float minus_one = -1.0F;
        status = INFR_OK;
        for (std::uint32_t position = 0U; position < plan.positions && status == INFR_OK; ++position) {
            const uint16_t* cos16_row = cos16 + ((std::size_t)(plan.start + position) * plan.dim);
            const uint16_t* sin16_row = sin16 + ((std::size_t)(plan.start + position) * plan.dim);
            for (std::uint32_t k = 0U; k < plan.dim; ++k) {
                cbuf[k] = infr_f16_to_f32(cos16_row[k]);
                sbuf[k] = infr_f16_to_f32(sin16_row[k]);
            }
            for (std::uint32_t head = 0U; head < plan.heads && status == INFR_OK; ++head) {
                const uint16_t* source16 = in16 + ((((std::size_t)position * plan.heads) + head) * plan.dim);
                uint16_t* dest16 = out16 + ((((std::size_t)position * plan.heads) + head) * plan.dim);
                for (std::uint32_t k = 0U; k < plan.dim; ++k) {
                    row[k] = infr_f16_to_f32(source16[k]);
                }
                const void* first_in[2] = {row, cbuf};
                const void* second_in[2] = {row + plan.half, sbuf};
                const void* negate_in[2] = {tmp, &minus_one};
                const void* lower_sum[2] = {obuf, tmp};
                const void* third_in[2] = {row + plan.half, cbuf + plan.half};
                const void* fourth_in[2] = {row, sbuf + plan.half};
                const void* upper_sum[2] = {obuf + plan.half, tmp};
                void* lower_out = obuf;
                void* tmp_out = tmp;
                void* tmp_again = tmp;
                void* upper_out = obuf + plan.half;
                void* tmp_fourth = tmp;
                status = multiply->fn(first_in, &lower_out, plan.half, nullptr);
                if (status == INFR_OK) {
                    status = multiply->fn(second_in, &tmp_out, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = scaled->fn(negate_in, &tmp_again, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = plus->fn(lower_sum, &lower_out, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = multiply->fn(third_in, &upper_out, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = multiply->fn(fourth_in, &tmp_fourth, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = plus->fn(upper_sum, &upper_out, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    for (std::uint32_t k = 0U; k < plan.dim; ++k) {
                        dest16[k] = infr_f16_from_f32(obuf[k]);
                    }
                }
            }
        }
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    if (i8_quad) {
        auto* row = scratch;
        auto* cbuf = scratch + plan.dim;
        auto* sbuf = scratch + (2U * plan.dim);
        auto* obuf = scratch + (3U * plan.dim);
        auto* tmp = scratch + (4U * plan.dim);
        const auto* in8 = static_cast<const int8_t*>(input->data);
        const auto* cos8 = static_cast<const int8_t*>(cos_table->data);
        const auto* sin8 = static_cast<const int8_t*>(sin_table->data);
        auto* out8 = static_cast<int8_t*>(output->data);
        const float minus_one = -1.0F;
        status = INFR_OK;
        for (std::uint32_t position = 0U; position < plan.positions && status == INFR_OK; ++position) {
            const int8_t* cos8_row = cos8 + ((std::size_t)(plan.start + position) * plan.dim);
            const int8_t* sin8_row = sin8 + ((std::size_t)(plan.start + position) * plan.dim);
            for (std::uint32_t k = 0U; k < plan.dim; ++k) {
                cbuf[k] = infr_detail::dequantize_i8(cos8_row[k], cos_table->quant);
                sbuf[k] = infr_detail::dequantize_i8(sin8_row[k], sin_table->quant);
            }
            for (std::uint32_t head = 0U; head < plan.heads && status == INFR_OK; ++head) {
                const int8_t* source8 = in8 + ((((std::size_t)position * plan.heads) + head) * plan.dim);
                int8_t* dest8 = out8 + ((((std::size_t)position * plan.heads) + head) * plan.dim);
                for (std::uint32_t k = 0U; k < plan.dim; ++k) {
                    row[k] = infr_detail::dequantize_i8(source8[k], input->quant);
                }
                const void* first_in[2] = {row, cbuf};
                const void* second_in[2] = {row + plan.half, sbuf};
                const void* negate_in[2] = {tmp, &minus_one};
                const void* lower_sum[2] = {obuf, tmp};
                const void* third_in[2] = {row + plan.half, cbuf + plan.half};
                const void* fourth_in[2] = {row, sbuf + plan.half};
                const void* upper_sum[2] = {obuf + plan.half, tmp};
                void* lower_out = obuf;
                void* tmp_out = tmp;
                void* tmp_again = tmp;
                void* upper_out = obuf + plan.half;
                void* tmp_fourth = tmp;
                status = multiply->fn(first_in, &lower_out, plan.half, nullptr);
                if (status == INFR_OK) {
                    status = multiply->fn(second_in, &tmp_out, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = scaled->fn(negate_in, &tmp_again, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = plus->fn(lower_sum, &lower_out, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = multiply->fn(third_in, &upper_out, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = multiply->fn(fourth_in, &tmp_fourth, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    status = plus->fn(upper_sum, &upper_out, plan.half, nullptr);
                }
                if (status == INFR_OK) {
                    for (std::uint32_t k = 0U; k < plan.dim; ++k) {
                        dest8[k] = infr_detail::quantize_i8(obuf[k], output->quant);
                    }
                }
            }
        }
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    const auto* in = static_cast<const float*>(input->data);
    const auto* cosine = static_cast<const float*>(cos_table->data);
    const auto* sine = static_cast<const float*>(sin_table->data);
    auto* out = static_cast<float*>(output->data);
    const float minus_one = -1.0F;

    for (std::uint32_t position = 0U; position < plan.positions; ++position) {
        const float* cos_row = cosine + ((std::size_t)(plan.start + position) * plan.dim);
        const float* sin_row = sine + ((std::size_t)(plan.start + position) * plan.dim);
        for (std::uint32_t head = 0U; head < plan.heads; ++head) {
            const float* source = in + ((((std::size_t)position * plan.heads) + head) * plan.dim);
            float* dest = out + ((((std::size_t)position * plan.heads) + head) * plan.dim);
            /* Lower half: `x_lo * cos_lo - x_hi * sin_lo`. The terms are the same `mul` and `add`
             * the rest of the library uses; the negation is one `scale` with a constant, which is
             * a multiplication like any other.
             *
             * 低半区：`x_lo * cos_lo - x_hi * sin_lo`。每一项都是本库别处同样在用的 `mul` 与 `add`；
             * 取负就是一次带常数的 `scale`，与任何乘法一样。 */
            const void* first_in[2] = {source, cos_row};
            const void* second_in[2] = {source + plan.half, sin_row};
            const void* negate_in[2] = {scratch, &minus_one};
            const void* lower_sum[2] = {dest, scratch};
            const void* third_in[2] = {source + plan.half, cos_row + plan.half};
            const void* fourth_in[2] = {source, sin_row + plan.half};
            const void* upper_sum[2] = {dest + plan.half, scratch};
            void* dest_lower = dest;
            void* scratch_out = scratch;
            void* scratch_again = scratch;
            void* lower_out = dest;
            void* dest_upper = dest + plan.half;
            void* scratch_third = scratch;
            void* upper_out = dest + plan.half;
            /* The six steps are chained rather than checked one by one, as in the operators next to
             * this one: a separate exit per step would add lines no test can reach, and a gate that
             * cannot fire is not a gate.
             *
             * 六步按链式调用，而不是逐次检查，与旁边的算子相同：每一步一个独立出口会多出测试到不了
             * 的行，而打不响的门禁不是门禁。 */
            status = multiply->fn(first_in, &dest_lower, plan.half, nullptr);
            if (status == INFR_OK) {
                status = multiply->fn(second_in, &scratch_out, plan.half, nullptr);
            }
            if (status == INFR_OK) {
                status = scaled->fn(negate_in, &scratch_again, plan.half, nullptr);
            }
            if (status == INFR_OK) {
                status = plus->fn(lower_sum, &lower_out, plan.half, nullptr);
            }
            if (status == INFR_OK) {
                status = multiply->fn(third_in, &dest_upper, plan.half, nullptr);
            }
            if (status == INFR_OK) {
                status = multiply->fn(fourth_in, &scratch_third, plan.half, nullptr);
            }
            if (status == INFR_OK) {
                status = plus->fn(upper_sum, &upper_out, plan.half, nullptr);
            }
            if (status != INFR_OK) {
                goto cleanup;
            }
        }
    }
    status = INFR_OK;

/* One release for every exit, as in the operators next to this one. */
/* 每个出口只有一次释放，与旁边那些算子相同。 */
cleanup:
    (void)infr_workspace_release(workspace, mark);
    return status;
}
