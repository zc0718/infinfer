// Conan::ImportStart
#include <infinfer/runtime/graph.h>

#include <cstdint>
#include <cstring>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Root-mean-square normalisation as an L2 composition of six registered cells.
 * @brief [zh] 均方根归一化，作为六个已注册格的 L2 组合。
 * @since 0.1.0
 */

/* What this file writes is the part that needs shape: which elements form a row, and the order the
 * six cells are called in. The arithmetic itself belongs to `mul`, `sum`, `scale`, `add` and
 * `rsqrt`, so a tier that speeds any of them up speeds this operator up.
 *
 * 这里写的只有真正需要 shape 的部分：哪些元素构成一行，以及六个格以什么顺序被调用。算术本身属于
 * `mul`、`sum`、`scale`、`add` 与 `rsqrt`，所以其中任何一格变快，本算子就变快。 */

namespace {

struct rms_plan {
    uint32_t rows;
    uint32_t last;
};

infr_status build_plan(const infr_tensor* input, const infr_tensor* weight, const infr_tensor* output, rms_plan* plan) {
    if (input->shape.rank == 0U || weight->shape.rank != 1U || output->shape.rank != input->shape.rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    uint32_t last = 1U;
    uint32_t rows = 1U;
    for (uint32_t axis = 0U; axis < input->shape.rank; ++axis) {
        if (axis + 1U == input->shape.rank) {
            last = input->shape.dims[axis];
        } else {
            rows *= input->shape.dims[axis];
        }
    }
    if (last == 0U || weight->shape.dims[0] != last) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t axis = 0U; axis < input->shape.rank; ++axis) {
        if (output->shape.dims[axis] != input->shape.dims[axis]) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    plan->rows = rows;
    plan->last = last;
    return INFR_OK;
}

} // namespace

/**
 * @brief [en] Implements the public `infr_rms_norm_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_rms_norm_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_rms_norm_f32(const infr_tensor* input, const infr_tensor* weight, const infr_rms_norm_params* params,
                              infr_tensor* output, infr_workspace* workspace) {
    if (input == nullptr || weight == nullptr || params == nullptr || output == nullptr || workspace == nullptr ||
        input->data == nullptr || weight->data == nullptr || output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool f32_pair = infr_detail::is_f32(input) && infr_detail::is_f32(weight) && infr_detail::is_f32(output);
    const bool f16_pair =
        input->dtype == INFR_DTYPE_F16 && weight->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    const bool i8_triple =
        input->dtype == INFR_DTYPE_I8 && weight->dtype == INFR_DTYPE_I8 && output->dtype == INFR_DTYPE_I8;
    if (!f32_pair && !f16_pair && !i8_triple) {
        return INFR_ERR_UNSUPPORTED;
    }
    rms_plan plan{};
    infr_status status = build_plan(input, weight, output, &plan);
    if (status != INFR_OK) {
        return status;
    }
    if (i8_triple && (!infr_detail::per_tensor_i8_ok(input->quant) || !infr_detail::per_tensor_i8_ok(output->quant) ||
                      !infr_detail::affine_i8_ok(weight->quant, plan.last))) {
        return INFR_ERR_UNSUPPORTED;
    }
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    /* Five lookups, not six: the squares and the final weighting are the same cell, and asking the
     * registry twice for it was a second thing that could disagree about which tier serves `mul`.
     *
     * 五次查找而不是六次：平方与最后的加权是同一个格，向注册表要两遍，等于多了一样可能对「哪一档服务
     * `mul`」产生分歧的东西。 */
    const infr_kernel_desc* multiply = infr_kernel_find_best("mul", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* total = infr_kernel_find_best("sum", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* scaled = infr_kernel_find_best("scale", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* plus = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* root = infr_kernel_find_best("rsqrt", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (multiply == nullptr || total == nullptr || scaled == nullptr || plus == nullptr || root == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    /* One workspace for every row: the squares, then the row itself scaled by the reciprocal root.
     * Reused rather than allocated per row, because `EVAL` must not grow with the row count.
     *
     * 所有行共用一块临时区：先是平方，然后是乘过倒数根的那一行。复用而不是逐行申请，因为 `EVAL` 不随行数
     * 增长。 */
    const std::size_t mark = infr_workspace_mark(workspace);
    void* scratch_raw = nullptr;
    const std::size_t scratch_floats = ((f16_pair || i8_triple) ? 2U : 1U) * static_cast<std::size_t>(plan.last);
    if (infr_workspace_alloc(workspace, scratch_floats * sizeof(float), alignof(float), &scratch_raw) != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    auto* scratch = static_cast<float*>(scratch_raw);
    if (f16_pair) {
        auto* row = scratch;
        auto* tmp = scratch + plan.last;
        const auto* in16 = static_cast<const uint16_t*>(input->data);
        const auto* gain16 = static_cast<const uint16_t*>(weight->data);
        auto* out16 = static_cast<uint16_t*>(output->data);
        const float inverse16 = 1.0F / static_cast<float>(plan.last);
        status = INFR_OK;
        for (uint32_t r = 0U; r < plan.rows && status == INFR_OK; ++r) {
            const uint16_t* source16 = in16 + (static_cast<size_t>(r) * plan.last);
            uint16_t* dest16 = out16 + (static_cast<size_t>(r) * plan.last);
            for (uint32_t i = 0U; i < plan.last; ++i) {
                row[i] = infr_f16_to_f32(source16[i]);
            }
            float sum = 0.0F;
            float mean = 0.0F;
            float reciprocal = 0.0F;
            const void* square_in[2] = {row, row};
            const void* mean_in[2] = {&sum, &inverse16};
            const void* plus_in[2] = {&mean, &params->epsilon};
            const void* row_in[2] = {row, &reciprocal};
            const void* total_in[1] = {tmp};
            const void* root_in[1] = {&sum};
            void* tmp_out = tmp;
            void* sum_out = &sum;
            void* mean_out = &mean;
            void* reciprocal_out = &reciprocal;
            status = multiply->fn(square_in, &tmp_out, plan.last, nullptr);
            if (status == INFR_OK) {
                status = total->fn(total_in, &sum_out, plan.last, nullptr);
            }
            if (status == INFR_OK) {
                status = scaled->fn(mean_in, &mean_out, 1U, nullptr);
            }
            if (status == INFR_OK) {
                status = plus->fn(plus_in, &sum_out, 1U, nullptr);
            }
            if (status == INFR_OK) {
                status = root->fn(root_in, &reciprocal_out, 1U, nullptr);
            }
            if (status == INFR_OK) {
                status = scaled->fn(row_in, &tmp_out, plan.last, nullptr);
            }
            if (status == INFR_OK) {
                for (uint32_t i = 0U; i < plan.last; ++i) {
                    row[i] = infr_f16_to_f32(gain16[i]);
                }
                const void* weighted_in[2] = {tmp, row};
                void* weighted_out[1] = {tmp};
                status = multiply->fn(weighted_in, weighted_out, plan.last, nullptr);
            }
            if (status == INFR_OK) {
                for (uint32_t i = 0U; i < plan.last; ++i) {
                    dest16[i] = infr_f16_from_f32(tmp[i]);
                }
            }
        }
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    if (i8_triple) {
        auto* row = scratch;
        auto* tmp = scratch + plan.last;
        const auto* in8 = static_cast<const int8_t*>(input->data);
        const auto* gain8 = static_cast<const int8_t*>(weight->data);
        auto* out8 = static_cast<int8_t*>(output->data);
        const float inverse8 = 1.0F / static_cast<float>(plan.last);
        status = INFR_OK;
        for (uint32_t r = 0U; r < plan.rows && status == INFR_OK; ++r) {
            const int8_t* source8 = in8 + (static_cast<size_t>(r) * plan.last);
            int8_t* dest8 = out8 + (static_cast<size_t>(r) * plan.last);
            for (uint32_t i = 0U; i < plan.last; ++i) {
                row[i] = infr_detail::dequantize_i8(source8[i], input->quant);
            }
            float sum = 0.0F;
            float mean = 0.0F;
            float reciprocal = 0.0F;
            const void* square_in[2] = {row, row};
            const void* mean_in[2] = {&sum, &inverse8};
            const void* plus_in[2] = {&mean, &params->epsilon};
            const void* row_in[2] = {row, &reciprocal};
            const void* total_in[1] = {tmp};
            const void* root_in[1] = {&sum};
            void* tmp_out = tmp;
            void* sum_out = &sum;
            void* mean_out = &mean;
            void* reciprocal_out = &reciprocal;
            status = multiply->fn(square_in, &tmp_out, plan.last, nullptr);
            if (status == INFR_OK) {
                status = total->fn(total_in, &sum_out, plan.last, nullptr);
            }
            if (status == INFR_OK) {
                status = scaled->fn(mean_in, &mean_out, 1U, nullptr);
            }
            if (status == INFR_OK) {
                status = plus->fn(plus_in, &sum_out, 1U, nullptr);
            }
            if (status == INFR_OK) {
                status = root->fn(root_in, &reciprocal_out, 1U, nullptr);
            }
            if (status == INFR_OK) {
                status = scaled->fn(row_in, &tmp_out, plan.last, nullptr);
            }
            if (status == INFR_OK) {
                for (uint32_t i = 0U; i < plan.last; ++i) {
                    const float gain_scale = infr_detail::quant_channel_scale(weight->quant, i);
                    const int32_t gain_zero = infr_detail::quant_channel_zero(weight->quant, i);
                    row[i] = (static_cast<float>(gain8[i]) - static_cast<float>(gain_zero)) * gain_scale;
                }
                const void* weighted_in[2] = {tmp, row};
                void* weighted_out[1] = {tmp};
                status = multiply->fn(weighted_in, weighted_out, plan.last, nullptr);
            }
            if (status == INFR_OK) {
                for (uint32_t i = 0U; i < plan.last; ++i) {
                    dest8[i] = infr_detail::quantize_i8(tmp[i], output->quant);
                }
            }
        }
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    const auto* in = static_cast<const float*>(input->data);
    const auto* gain = static_cast<const float*>(weight->data);
    auto* out = static_cast<float*>(output->data);
    const float inverse = 1.0F / static_cast<float>(plan.last);

    for (uint32_t row = 0U; row < plan.rows; ++row) {
        const float* source = in + ((size_t)row * plan.last);
        float* dest = out + ((size_t)row * plan.last);
        /* The six cells are chained `while ok` rather than checked six times: every one of them
         * returns either OK or a status that the next call must not paper over, so the chain stops
         * at the first failure and the row is abandoned whole. Checking each call separately wrote
         * seven early exits that no test can reach -- a gate that cannot fire is not a gate.
         *
         * 六个格按 `while ok` 串起来，而不是逐次检查：每一次要么 OK、要么返回一个不该被下一次调用
         * 掩盖的状态，所以链在第一次失败处停下、整行作废。逐次检查写下了七个任何测试都到不了的提前
         * 退出——打不响的门禁不是门禁。 */
        float sum = 0.0F;
        float mean = 0.0F;
        float reciprocal = 0.0F;
        const void* square_in[2] = {source, source};
        const void* mean_in[2] = {&sum, &inverse};
        const void* plus_in[2] = {&mean, &params->epsilon};
        const void* row_in[2] = {source, &reciprocal};
        const void* weighted_in[2] = {scratch, gain};
        const void* total_in[1] = {scratch};
        const void* root_in[1] = {&sum};
        void* scratch_out = scratch;
        void* sum_out = &sum;
        void* mean_out = &mean;
        void* row_out = scratch;
        void* weighted_out = dest;
        void* reciprocal_out = &reciprocal;
        status = multiply->fn(square_in, &scratch_out, plan.last, nullptr);
        if (status == INFR_OK) {
            status = total->fn(total_in, &sum_out, plan.last, nullptr);
        }
        if (status == INFR_OK) {
            status = scaled->fn(mean_in, &mean_out, 1U, nullptr);
        }
        /* `sum` is reused for the shifted mean: the accumulator has been read into `mean` by the
         * step above, so the slot is free and one fewer scalar lives on the stack.
         *
         * `sum` 被复用来装平移后的均值：上一步已把它读进 `mean`，所以这个位置空了，栈上少一个标量。 */
        if (status == INFR_OK) {
            status = plus->fn(plus_in, &sum_out, 1U, nullptr);
        }
        if (status == INFR_OK) {
            status = root->fn(root_in, &reciprocal_out, 1U, nullptr);
        }
        if (status == INFR_OK) {
            status = scaled->fn(row_in, &row_out, plan.last, nullptr);
        }
        if (status == INFR_OK) {
            status = multiply->fn(weighted_in, &weighted_out, plan.last, nullptr);
        }
        if (status != INFR_OK) {
            goto cleanup;
        }
    }
    status = INFR_OK;

/* One release for every exit, as in the operators that came before this one: the duplicated pair
 * after each cell call made the function longer and left lines no test can reach.
 *
 * 每个出口只有一次释放，与此前的算子相同：每个格调用后重复的那两行既拉长函数，又留下测试到不了的行。 */
cleanup:
    (void)infr_workspace_release(workspace, mark);
    return status;
}
