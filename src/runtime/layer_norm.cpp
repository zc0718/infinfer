// Conan::ImportStart
#include <cmath>
#include <cstddef>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Layer normalisation as an L2 composition: one contiguous block, nine kernel calls.
 * @brief [zh] layer normalization 作为 L2 组合：一个连续块，九次内核调用。
 * @since 0.1.0
 */

/* This operator is cheaper than it looks, and the reason is geometric: the axes it normalises over
 * are the *trailing* ones, so every normalised block is contiguous in memory. There is no gather
 * and therefore no workspace -- the block is copied into the output once and then transformed in
 * place by kernels.
 *
 * Two passes over the block, not one. Mean first, then the squared deviations from that mean;
 * the one-pass form (`E[x^2] - E[x]^2`) loses precision exactly where a normalisation layer is
 * most sensitive -- when the variance is small compared with the mean's square -- and it costs the
 * same number of calls.
 *
 * Epsilon is added between the variance and the reciprocal square root, as its own `shift` call:
 * `rsqrt(0)` is +inf, so a block with zero variance would produce infinities instead of zeros.
 *
 * 这个算子比看上去便宜，原因是几何的：它归一化的是**末尾**那几条轴，所以每个被归一化的块在内存里
 * 都是连续的。没有 gather，也就不需要工作区——块被复制进输出一次，之后由内核就地变换。
 *
 * 块上走两遍而不是一遍。先均值，再算相对该均值的平方偏差；一遍式（`E[x^2] - E[x]^2`）恰好在
 * 归一化层最敏感的地方损失精度——方差相对均值平方很小时——而调用次数并不更少。
 *
 * epsilon 加在方差与倒数平方根之间，单独一次 `shift`：`rsqrt(0)` 是 +inf，零方差的块会得到无穷
 * 而不是全零。
 */

/**
 * @brief [en] Layer normalisation over the trailing axes, with optional scale and bias.
 * @brief [zh] 在末尾那些轴上做 layer normalization，`scale` 与 `bias` 可选。
 * @param input [en] fp32/fp16 tensor of rank 1..`INFR_TENSOR_MAX_RANK`.
 * @param input [zh] 秩为 1..`INFR_TENSOR_MAX_RANK` 的 fp32/fp16 张量。
 * @param scale [en] Optional tensor of `elem_count` equal to the product of the normalised
 *              extents (ONNX `Scale`), same dtype as `input`; NULL skips the multiply.
 * @param scale [zh] 可选的张量，`elem_count` 等于被归一化各维之积（ONNX 的 `Scale`），dtype 与
 *              `input` 相同；传 NULL 即跳过这一步乘法。
 * @param bias [en] Optional tensor of the same length and dtype as `input` (ONNX `B`); NULL
 *             skips the add.
 * @param bias [zh] 同长度、与 `input` 同 dtype 的可选张量（ONNX 的 `B`）；传 NULL 即跳过加法。
 * @param params [en] First normalised axis and epsilon.
 * @param params [zh] 被归一化的第一条轴与 epsilon。
 * @param output [en] Output with the input's shape and dtype; the data is overwritten.
 * @param output [zh] 形状与 dtype 均与输入相同的输出；数据会被覆盖。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, an axis out of range, a shape
 *         mismatch, or a scale/bias length that is not the normalised extent;
 *         INFR_ERR_UNSUPPORTED for a dtype other than fp32/fp16 or mixed affine dtypes;
 *         INFR_ERR_NOT_IMPLEMENTED when a required f32 kernel is missing.
 * @note [en] FP16 is storage/IO only: the block is read as f32, mean/variance accumulate in f32
 *            in the same order as the f32 kernel chain, and the result rounds once with
 *            `infr_f16_from_f32`.
 * @note [zh] FP16 仅作存储/IO：块按 f32 读取，均值/方差按 f32 内核链的顺序在 f32 中累加，结果
 *            最后用 `infr_f16_from_f32` 舍入一次。
 * @note [en] Nine kernel calls per normalised block (plus one per optional tensor), independent of
 *            the block length: copy, sum, shift, mul, sum, shift, rsqrt, scale, and the optional
 *            mul/add. No workspace is needed because the normalised axes are the trailing ones.
 * @note [zh] 每个被归一化的块九次内核调用（每多一个可选张量再加一次），与块长无关：copy、sum、
 *            shift、mul、sum、shift、rsqrt、scale，以及可选的 mul/add。不需要工作区，因为被
 *            归一化的轴是末尾那几条。
 * @since 0.1.0
 */
infr_status infr_layer_norm_f32(const infr_tensor* input, const infr_tensor* scale, const infr_tensor* bias,
                                const infr_layer_norm_params* params, infr_tensor* output) {
    if (input == nullptr || params == nullptr || output == nullptr || input->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool f32_pair = infr_detail::is_f32(input) && infr_detail::is_f32(output);
    const bool f16_pair = input->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    const bool i8_triple = input->dtype == INFR_DTYPE_I8 && output->dtype == INFR_DTYPE_I8;
    if (!f32_pair && !f16_pair && !i8_triple) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (i8_triple && (!infr_detail::per_tensor_i8_ok(input->quant) || !infr_detail::per_tensor_i8_ok(output->quant))) {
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
    size_t block = 1U;
    for (uint32_t a = 0U; a < params->axis; ++a) {
        outer *= input->shape.dims[a];
    }
    for (uint32_t a = params->axis; a < rank; ++a) {
        block *= input->shape.dims[a];
    }
    // Checked with a lambda rather than a loop over an initializer list: that list would drag
    // `<initializer_list>` into a file that otherwise needs nothing, and tidy is right to say so.
    //
    // 用 lambda 而不是遍历初始化列表来检查：那个列表会把 `<initializer_list>` 拖进一个本来
    // 什么都不需要的文件，tidy 指出这一点是对的。
    const auto check_affine = [block, input](const infr_tensor* optional) -> infr_status {
        if (optional == nullptr) {
            return INFR_OK;
        }
        if (optional->dtype != input->dtype) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (optional->dtype == INFR_DTYPE_I8 && !infr_detail::affine_i8_ok(optional->quant, block)) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (static_cast<size_t>(optional->shape.elem_count) != block) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        return INFR_OK;
    };
    const infr_status scale_status = check_affine(scale);
    if (scale_status != INFR_OK) {
        return scale_status;
    }
    const infr_status bias_status = check_affine(bias);
    if (bias_status != INFR_OK) {
        return bias_status;
    }
    if (block == 0U || outer == 0U) {
        return INFR_OK; /* Nothing to normalise; not an error. */
    }

    const infr_status init = infr_kernel_init();
    if (init != INFR_OK) {
        return init;
    }
    const float count = static_cast<float>(block);
    const float reciprocal = 1.0F / count;
    const float eps = params->epsilon;
    if (f16_pair) {
        /* FP16 is a storage/IO dtype: read each input as f32, accumulate mean and variance in
         * the same order as the f32 kernel chain, and round once at the final store. Doing the
         * same chain on f16 operands would round every intermediate deviation and variance.
         *
         * FP16 是存储/IO dtype：把每个输入读成 f32，用与 f32 内核链相同的顺序累计均值与方差，
         * 只在最终写回时舍入一次。若直接在 f16 操作数上走同一条链，每一步偏差与方差都会被
         * 提前舍入。 */
        const auto* in16 = static_cast<const uint16_t*>(input->data);
        const auto* gamma16 = scale == nullptr ? nullptr : static_cast<const uint16_t*>(scale->data);
        const auto* beta16 = bias == nullptr ? nullptr : static_cast<const uint16_t*>(bias->data);
        auto* out16 = static_cast<uint16_t*>(output->data);
        for (size_t o = 0U; o < outer; ++o) {
            const uint16_t* block_in = in16 + (o * block);
            uint16_t* block_out = out16 + (o * block);
            float total = 0.0F;
            for (size_t i = 0U; i < block; ++i) {
                total += infr_f16_to_f32(block_in[i]);
            }
            const float negated_mean = -(total * reciprocal);
            float squares = 0.0F;
            for (size_t i = 0U; i < block; ++i) {
                const float deviation = infr_f16_to_f32(block_in[i]) + negated_mean;
                squares += deviation * deviation;
            }
            const float variance = (squares * reciprocal) + eps;
            const float inverse_deviation = 1.0F / std::sqrt(variance);
            for (size_t i = 0U; i < block; ++i) {
                float value = (infr_f16_to_f32(block_in[i]) + negated_mean) * inverse_deviation;
                if (gamma16 != nullptr) {
                    value *= infr_f16_to_f32(gamma16[i]);
                }
                if (beta16 != nullptr) {
                    value += infr_f16_to_f32(beta16[i]);
                }
                block_out[i] = infr_f16_from_f32(value);
            }
        }
        return INFR_OK;
    }
    if (i8_triple) {
        const auto* in8 = static_cast<const int8_t*>(input->data);
        const auto* gamma8 = scale == nullptr ? nullptr : static_cast<const int8_t*>(scale->data);
        const auto* beta8 = bias == nullptr ? nullptr : static_cast<const int8_t*>(bias->data);
        auto* out8 = static_cast<int8_t*>(output->data);
        for (size_t o = 0U; o < outer; ++o) {
            const int8_t* block_in = in8 + (o * block);
            int8_t* block_out = out8 + (o * block);
            float total = 0.0F;
            for (size_t i = 0U; i < block; ++i) {
                total += infr_detail::dequantize_i8(block_in[i], input->quant);
            }
            const float negated_mean = -(total * reciprocal);
            float squares = 0.0F;
            for (size_t i = 0U; i < block; ++i) {
                const float deviation = infr_detail::dequantize_i8(block_in[i], input->quant) + negated_mean;
                squares += deviation * deviation;
            }
            const float variance = (squares * reciprocal) + eps;
            const float inverse_deviation = 1.0F / std::sqrt(variance);
            for (size_t i = 0U; i < block; ++i) {
                float value =
                    (infr_detail::dequantize_i8(block_in[i], input->quant) + negated_mean) * inverse_deviation;
                if (gamma8 != nullptr) {
                    const uint32_t channel = static_cast<uint32_t>(i);
                    const float gain_scale = infr_detail::quant_channel_scale(scale->quant, channel);
                    const int32_t gain_zero = infr_detail::quant_channel_zero(scale->quant, channel);
                    value *= (static_cast<float>(gamma8[i]) - static_cast<float>(gain_zero)) * gain_scale;
                }
                if (beta8 != nullptr) {
                    const uint32_t channel = static_cast<uint32_t>(i);
                    const float bias_scale = infr_detail::quant_channel_scale(bias->quant, channel);
                    const int32_t bias_zero = infr_detail::quant_channel_zero(bias->quant, channel);
                    value += (static_cast<float>(beta8[i]) - static_cast<float>(bias_zero)) * bias_scale;
                }
                block_out[i] = infr_detail::quantize_i8(value, output->quant);
            }
        }
        return INFR_OK;
    }
    const infr_kernel_desc* copy = infr_kernel_find_best("copy", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* sum = infr_kernel_find_best("sum", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* shift = infr_kernel_find_best("shift", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* mul = infr_kernel_find_best("mul", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* rsqrt = infr_kernel_find_best("rsqrt", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* factor = infr_kernel_find_best("scale", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* add = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (copy == nullptr || sum == nullptr || shift == nullptr || mul == nullptr || rsqrt == nullptr ||
        factor == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    if (bias != nullptr && add == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    const auto* in = static_cast<const float*>(input->data);
    auto* out = static_cast<float*>(output->data);
    const auto* gamma = static_cast<const float*>(scale == nullptr ? nullptr : scale->data);
    const auto* beta = static_cast<const float*>(bias == nullptr ? nullptr : bias->data);

    // One failure path instead of seven. Each kernel call below used to carry its own
    // `if (status != INFR_OK) return status;`, which is fourteen lines no test can reach -- the
    // reference kernels do not fail on valid input -- and unreachable lines are the kind of
    // "coverage" that only ever goes down. A short-circuiting runner keeps the behaviour and
    // leaves one branch that the success path exercises.
    //
    // 一条失败路径而不是七条。下面每次内核调用原本各带一个 `if (status != INFR_OK) return
    // status;`，那是十四行任何测试都到不了的代码——参考内核对合法输入不会失败——而到不了的
    // 行是那种只会往下走的"覆盖率"。短路式的执行器保住行为，只留下一条成功路径会走到的分支。
    infr_status status = INFR_OK;
    const auto run = [&status](const infr_kernel_desc* kernel, const void* const* kernel_inputs,
                               void* const* kernel_outputs, uint32_t count) {
        if (status != INFR_OK) {
            return;
        }
        status = kernel->fn(kernel_inputs, kernel_outputs, count, nullptr);
    };
    const auto elements = static_cast<uint32_t>(block);

    for (size_t o = 0U; o < outer; ++o) {
        // The block is contiguous, so the copy is also the "gather".
        //
        // 块是连续的，所以这次拷贝同时也是那次"gather"。
        const void* source = in + (o * block);
        void* destination = out + (o * block);
        run(copy, &source, &destination, elements);

        float total = 0.0F;
        const void* reduce_inputs[1] = {out + (o * block)};
        void* reduce_output[1] = {&total};
        run(sum, reduce_inputs, reduce_output, elements);

        const float mean = total * reciprocal;
        const float negated_mean = -mean;
        const void* mean_shift_inputs[2] = {out + (o * block), &negated_mean};
        void* block_output[1] = {out + (o * block)};
        run(shift, mean_shift_inputs, block_output, elements);

        // Squaring is done in place, which destroys the deviations -- they are materialised again
        // below instead of being kept in a workspace. Two extra calls are cheaper than making this
        // operator the only one that needs scratch.
        //
        // 平方是就地做的，这会覆盖偏差值——下面重新生成一次，而不是把它们留在工作区里。多两次
        // 调用，比让这个算子成为唯一需要临时空间的那个便宜。
        const void* square_inputs[2] = {out + (o * block), out + (o * block)};
        run(mul, square_inputs, block_output, elements);

        float squares = 0.0F;
        void* squares_output[1] = {&squares};
        run(sum, reduce_inputs, squares_output, elements);

        float variance = squares * reciprocal;
        const void* eps_inputs[2] = {&variance, &eps};
        void* variance_output[1] = {&variance};
        run(shift, eps_inputs, variance_output, 1U);

        float inverse_deviation = 0.0F;
        void* rsqrt_output[1] = {&inverse_deviation};
        run(rsqrt, variance_output, rsqrt_output, 1U);

        run(copy, &source, &destination, elements);

        const void* normalise_inputs[2] = {out + (o * block), &negated_mean};
        run(shift, normalise_inputs, block_output, elements);

        const void* scale_inputs[2] = {out + (o * block), &inverse_deviation};
        run(factor, scale_inputs, block_output, elements);

        if (gamma != nullptr) {
            const void* gamma_inputs[2] = {out + (o * block), gamma};
            run(mul, gamma_inputs, block_output, elements);
        }

        if (beta != nullptr) {
            const void* beta_inputs[2] = {out + (o * block), beta};
            run(add, beta_inputs, block_output, elements);
        }
    }

    return status;
}
