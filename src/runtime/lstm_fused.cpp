// Conan::ImportStart
#include <cstddef>
#include <cstdint>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The sequence-level fused LSTM: `T` steps of one layer, in the layout TFLite's
 *            `UNIDIRECTIONAL_SEQUENCE_LSTM` gives its gates.
 * @brief [zh] 序列级 fused LSTM：一层的 `T` 步，门按 TFLite 的
 *            `UNIDIRECTIONAL_SEQUENCE_LSTM` 给出的布局。
 * @note [en] A second composition rather than a second arithmetic. Every multiply-add here goes
 *            through the same five registered kernels the ONNX-shaped `infr_lstm_f32` uses
 *            (`fc`, `add`, `mul`, `sigmoid`, `tanh`); what differs is how they are driven. That
 *            distinction is the whole reason this file exists: folding TFLite's four `[H, I]`
 *            matrices into the ONNX-shaped `[4H, I]` one would cost `4 * H * I` floats of scratch
 *            (525 KB at `H = 128`, `I = 257`), which is exactly the memory a target board does not
 *            have.
 * @note [zh] 这里是第二份**组合**，不是第二份算术。这里的每个乘加都走 ONNX 形状的
 *            `infr_lstm_f32` 用的同五个已注册内核（`fc`、`add`、`mul`、`sigmoid`、`tanh`）；
 *            不同的是驱动方式。这个区别正是本文件存在的全部理由：把 TFLite 的四份 `[H, I]` 矩阵
 *            折成 ONNX 形状的 `[4H, I]` 一份，要 `4 * H * I` 个 float 的暂存（`H = 128`、
 *            `I = 257` 时是 525 KB），那正是目标板没有的内存。
 * @note [en] The gate order is the operator's: `i, f, c, o`. ONNX's is `i, o, f, c`. Both runs are
 *            written out as four named pointers instead of being derived from an index, because a
 *            permuted gate still produces plausible numbers and would be found by a test that
 *            compares against an independent implementation -- never by a reader.
 * @note [zh] 门序是该算子的：`i, f, c, o`；ONNX 的是 `i, o, f, c`。两套顺序写成四个具名指针，而
 *            不是由下标推导，因为门序搞错仍会算出看起来合理的数字，只能靠"与独立实现比对"的测试
 *            发现，不可能靠读代码发现。
 * @since 0.1.0
 */

namespace {

/* The four optional families this subset refuses, checked by name so a caller that hands one over
 * learns which one and not merely "unsupported".
 *
 * 本子集拒绝的四类可选操作数，按名字检查，于是传入它们的调用方知道是哪一类，而不只是
 * "unsupported"。
 */
const char* first_unsupported_optional(const infr_lstm_fused_weights& weights) {
    if (weights.cell_to_input != nullptr || weights.cell_to_forget != nullptr || weights.cell_to_output != nullptr) {
        return "peephole weights";
    }
    if (weights.projection != nullptr) {
        return "projection weights";
    }
    if (weights.input_layer_norm_coefficient != nullptr || weights.forget_layer_norm_coefficient != nullptr ||
        weights.cell_layer_norm_coefficient != nullptr || weights.output_layer_norm_coefficient != nullptr) {
        return "layer-normalisation coefficients";
    }
    return nullptr;
}

} // namespace

/**
 * @brief [en] A whole unrolled sequence of one fused LSTM layer.
 * @brief [zh] 一层 fused LSTM 的整条展开序列。
 * @param input [en] fp32 `[1, T, I]`.
 * @param input [zh] fp32 `[1, T, I]`。
 * @param initial_output_state [en] fp32 `[1, H]`.
 * @param initial_output_state [zh] fp32 `[1, H]`。
 * @param initial_cell_state [en] fp32 `[1, H]`.
 * @param initial_cell_state [zh] fp32 `[1, H]`。
 * @param weights [en] The four gate matrices, four recurrent matrices, four biases.
 * @param weights [zh] 四个门矩阵、四个循环矩阵、四个偏置。
 * @param params [en] `T`, `I`, `H`.
 * @param params [zh] `T`、`I`、`H`。
 * @param output [en] fp32 `[1, T, H]`.
 * @param output [zh] fp32 `[1, T, H]`。
 * @param workspace [en] `10 * H` floats.
 * @param workspace [zh] `10 * H` 个 float。
 * @since 0.1.0
 */
infr_status infr_lstm_fused_f32(const infr_tensor* input, const infr_tensor* initial_output_state,
                                const infr_tensor* initial_cell_state, const infr_lstm_fused_weights* weights,
                                const infr_lstm_fused_params* params, infr_tensor* output, infr_workspace* workspace) {
    if (input == nullptr || initial_output_state == nullptr || initial_cell_state == nullptr || weights == nullptr ||
        params == nullptr || output == nullptr || workspace == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (input->data == nullptr || initial_output_state->data == nullptr || initial_cell_state->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_tensor* required[12];
    required[0] = weights->input_to_input;
    required[1] = weights->input_to_forget;
    required[2] = weights->input_to_cell;
    required[3] = weights->input_to_output;
    required[4] = weights->recurrent_to_input;
    required[5] = weights->recurrent_to_forget;
    required[6] = weights->recurrent_to_cell;
    required[7] = weights->recurrent_to_output;
    required[8] = weights->input_gate_bias;
    required[9] = weights->forget_gate_bias;
    required[10] = weights->cell_gate_bias;
    required[11] = weights->output_gate_bias;
    for (const infr_tensor* tensor : required) {
        if (tensor == nullptr || tensor->data == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    /* The optional families this subset refuses. A name is returned so an importer can say *which*
     * one the model carries; the caller sees only `UNSUPPORTED`, which is the contract.
     *
     * 本子集拒绝的可选操作数族。返回名字是为了让导入器能说出模型带的是**哪一类**；调用方只看到
     * `UNSUPPORTED`，那是契约。
     */
    if (first_unsupported_optional(*weights) != nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (!infr_detail::is_f32(input) || !infr_detail::is_f32(initial_output_state) ||
        !infr_detail::is_f32(initial_cell_state) || !infr_detail::is_f32(output)) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (const infr_tensor* tensor : required) {
        if (!infr_detail::is_f32(tensor)) {
            return INFR_ERR_UNSUPPORTED;
        }
    }

    const uint32_t timesteps = params->timesteps;
    const uint32_t input_size = params->input_size;
    const uint32_t hidden = params->hidden_size;
    if (timesteps == 0U || input_size == 0U || hidden == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (hidden > (UINT32_MAX / 10U)) {
        return INFR_ERR_UNSUPPORTED;
    }
    /* Ranks, one for one with the record: the activation is `[1, T, I]`, the states and the output
     * are `[1, *, H]`, the gate matrices are `[H, I]` or `[H, H]`, the biases are `[H]`.
     *
     * 秩与该记录一一对应：激活是 `[1, T, I]`，状态与输出是 `[1, *, H]`，门矩阵是 `[H, I]` 或
     * `[H, H]`，偏置是 `[H]`。
     */
    if (input->shape.rank != 3U || input->shape.dims[0] != 1U || input->shape.dims[1] != timesteps ||
        input->shape.dims[2] != input_size) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (initial_output_state->shape.rank != 2U || initial_output_state->shape.dims[0] != 1U ||
        initial_output_state->shape.dims[1] != hidden || initial_cell_state->shape.rank != 2U ||
        initial_cell_state->shape.dims[0] != 1U || initial_cell_state->shape.dims[1] != hidden) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (output->shape.rank != 3U || output->shape.dims[0] != 1U || output->shape.dims[1] != timesteps ||
        output->shape.dims[2] != hidden) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_tensor* input_matrices[4];
    input_matrices[0] = weights->input_to_input;
    input_matrices[1] = weights->input_to_forget;
    input_matrices[2] = weights->input_to_cell;
    input_matrices[3] = weights->input_to_output;
    for (const infr_tensor* matrix : input_matrices) {
        if (matrix->shape.rank != 2U || matrix->shape.dims[0] != hidden || matrix->shape.dims[1] != input_size) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    const infr_tensor* recurrent_matrices[4];
    recurrent_matrices[0] = weights->recurrent_to_input;
    recurrent_matrices[1] = weights->recurrent_to_forget;
    recurrent_matrices[2] = weights->recurrent_to_cell;
    recurrent_matrices[3] = weights->recurrent_to_output;
    for (const infr_tensor* matrix : recurrent_matrices) {
        if (matrix->shape.rank != 2U || matrix->shape.dims[0] != hidden || matrix->shape.dims[1] != hidden) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    const infr_tensor* biases[4];
    biases[0] = weights->input_gate_bias;
    biases[1] = weights->forget_gate_bias;
    biases[2] = weights->cell_gate_bias;
    biases[3] = weights->output_gate_bias;
    for (const infr_tensor* bias : biases) {
        if (bias->shape.rank != 1U || bias->shape.dims[0] != hidden) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }

    const infr_status init = infr_kernel_init();
    if (init != INFR_OK) {
        return init;
    }
    const infr_kernel_desc* dot = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* plus = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* times = infr_kernel_find_best("mul", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* logistic = infr_kernel_find_best("sigmoid", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* squash = infr_kernel_find_best("tanh", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (dot == nullptr || plus == nullptr || times == nullptr || logistic == nullptr || squash == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    /* Four rows of `hidden` for the gates, four more for the recurrent contribution (so the fold is
     * one `add` over the whole gate width), one for the cell state that survives between steps, and
     * one temporary. Ten rows, borrowed and handed back on every path.
     *
     * 四行 `hidden` 放门，再四行放循环贡献（于是折进是一次整门宽的 `add`），一行放跨步存活的元胞
     * 状态，一行临时。十行，每个返回路径上都借出并归还。
     */
    const size_t mark = infr_workspace_mark(workspace);
    void* rows_raw = nullptr;
    const size_t rows_bytes = static_cast<size_t>(10U) * hidden * sizeof(float);
    infr_status status = infr_workspace_alloc(workspace, rows_bytes, alignof(float), &rows_raw);
    if (status != INFR_OK) {
        return status;
    }
    auto* gates = static_cast<float*>(rows_raw);
    auto* recurrent = gates + (4U * hidden);
    auto* cell = recurrent + (4U * hidden);
    auto* temporary = cell + hidden;
    float* gate_i = gates;
    float* gate_f = gates + hidden;
    float* gate_c = gates + (2U * hidden);
    float* gate_o = gates + (3U * hidden);

    const auto* activations = static_cast<const float*>(input->data);
    const auto* hidden_state = static_cast<const float*>(initial_output_state->data);
    auto* out = static_cast<float*>(output->data);

    const auto run = [&status](const infr_kernel_desc* kernel, const void* const* kernel_inputs,
                               void* const* kernel_outputs, uint32_t count) {
        if (status != INFR_OK) {
            return;
        }
        status = kernel->fn(kernel_inputs, kernel_outputs, count, nullptr);
    };

    for (uint32_t index = 0U; index < hidden; ++index) {
        cell[index] = static_cast<const float*>(initial_cell_state->data)[index];
    }

    for (uint32_t step = 0U; step < timesteps && status == INFR_OK; ++step) {
        const float* x_row = activations + (static_cast<size_t>(step) * input_size);
        float* out_row = out + (static_cast<size_t>(step) * hidden);

        /* Input projections: one `fc` per gate row, because the reference cell produces a single
         * accumulator per call. Gate `g` occupies `gates + g * hidden` in the operator's order.
         *
         * 输入投影：每个门行一次 `fc`，因为参考格每次调用只产出一个累加值。第 `g` 个门按算子顺序
         * 落在 `gates + g * hidden`。
         */
        for (uint32_t gate = 0U; gate < 4U; ++gate) {
            const auto* matrix = static_cast<const float*>(input_matrices[gate]->data);
            for (uint32_t row = 0U; row < hidden; ++row) {
                const void* kernel_inputs[2] = {matrix + (static_cast<size_t>(row) * input_size), x_row};
                void* kernel_outputs[1] = {gates + (gate * hidden) + row};
                run(dot, kernel_inputs, kernel_outputs, input_size);
            }
        }
        for (uint32_t gate = 0U; gate < 4U; ++gate) {
            const auto* matrix = static_cast<const float*>(recurrent_matrices[gate]->data);
            for (uint32_t row = 0U; row < hidden; ++row) {
                const void* kernel_inputs[2] = {matrix + (static_cast<size_t>(row) * hidden), hidden_state};
                void* kernel_outputs[1] = {recurrent + (gate * hidden) + row};
                run(dot, kernel_inputs, kernel_outputs, hidden);
            }
        }
        {
            const void* kernel_inputs[2] = {gates, recurrent};
            void* kernel_outputs[1] = {gates};
            run(plus, kernel_inputs, kernel_outputs, 4U * hidden);
        }
        for (uint32_t gate = 0U; gate < 4U; ++gate) {
            const void* kernel_inputs[2] = {gates + (gate * hidden), biases[gate]->data};
            void* kernel_outputs[1] = {gates + (gate * hidden)};
            run(plus, kernel_inputs, kernel_outputs, hidden);
        }
        /* `i`, `f` and `o` squash with the logistic function, the candidate `c` with `tanh`. The
         * four calls are separate because the two activations are different kernels -- there is no
         * "activation" parameter in the kernel contract, by design.
         *
         * `i`、`f`、`o` 用 logistic，候选 `c` 用 `tanh`。四次调用分开，因为两种激活是不同内核
         * ——按设计，内核契约里没有"激活"这个参数。
         */
        {
            const void* kernel_inputs[1] = {gate_i};
            void* kernel_outputs[1] = {gate_i};
            run(logistic, kernel_inputs, kernel_outputs, hidden);
        }
        {
            const void* kernel_inputs[1] = {gate_f};
            void* kernel_outputs[1] = {gate_f};
            run(logistic, kernel_inputs, kernel_outputs, hidden);
        }
        {
            const void* kernel_inputs[1] = {gate_c};
            void* kernel_outputs[1] = {gate_c};
            run(squash, kernel_inputs, kernel_outputs, hidden);
        }
        {
            const void* kernel_inputs[1] = {gate_o};
            void* kernel_outputs[1] = {gate_o};
            run(logistic, kernel_inputs, kernel_outputs, hidden);
        }
        /* `c' = f * c + i * g`, then `h' = o * tanh(c')`. The two products share the temporary row
         * one after the other, so the workspace stays at ten rows.
         *
         * `c' = f * c + i * g`，然后 `h' = o * tanh(c')`。两个积先后共用同一行临时空间，于是工作区
         * 保持十行。
         */
        {
            const void* kernel_inputs[2] = {gate_f, cell};
            void* kernel_outputs[1] = {temporary};
            run(times, kernel_inputs, kernel_outputs, hidden);
        }
        {
            const void* kernel_inputs[2] = {gate_i, gate_c};
            void* kernel_outputs[1] = {cell};
            run(times, kernel_inputs, kernel_outputs, hidden);
        }
        {
            const void* kernel_inputs[2] = {temporary, cell};
            void* kernel_outputs[1] = {cell};
            run(plus, kernel_inputs, kernel_outputs, hidden);
        }
        {
            const void* kernel_inputs[1] = {cell};
            void* kernel_outputs[1] = {temporary};
            run(squash, kernel_inputs, kernel_outputs, hidden);
        }
        {
            const void* kernel_inputs[2] = {gate_o, temporary};
            void* kernel_outputs[1] = {out_row};
            run(times, kernel_inputs, kernel_outputs, hidden);
        }
        hidden_state = out_row;
    }

    const infr_status released = infr_workspace_release(workspace, mark);
    return status != INFR_OK ? status : released;
}

/**
 * @brief [en] F16-storage entry for the fused LSTM: the same unrolled composition with F32 arithmetic.
 * @brief [zh] 融合 LSTM 的 F16 存储入口：同一份展开组合，使用 F32 算术。
 * @note [en] The scalar F16 contract is storage/IO, not a second arithmetic contract.  This adapter
 *            converts the F16 input, state, weights and output views to F32 workspace copies, calls
 *            the exact F32 body, and rounds the final output back through the shared conversion.
 * @note [zh] 标量 F16 契约是存储/IO，不是第二套算术契约。本适配器把 F16 输入、状态、权重与输出视图
 *            转成 F32 工作区副本，调用现有 F32 本体，最后通过共享转换把输出舍回 F16。
 * @since 0.1.0
 */
infr_status infr_lstm_fused_f16(const infr_tensor* input, const infr_tensor* initial_output_state,
                                const infr_tensor* initial_cell_state, const infr_lstm_fused_weights* weights,
                                const infr_lstm_fused_params* params, infr_tensor* output, infr_workspace* workspace) {
    if (input == nullptr || initial_output_state == nullptr || initial_cell_state == nullptr || weights == nullptr ||
        params == nullptr || output == nullptr || workspace == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (input->data == nullptr || initial_output_state->data == nullptr || initial_cell_state->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_tensor* required[12];
    required[0] = weights->input_to_input;
    required[1] = weights->input_to_forget;
    required[2] = weights->input_to_cell;
    required[3] = weights->input_to_output;
    required[4] = weights->recurrent_to_input;
    required[5] = weights->recurrent_to_forget;
    required[6] = weights->recurrent_to_cell;
    required[7] = weights->recurrent_to_output;
    required[8] = weights->input_gate_bias;
    required[9] = weights->forget_gate_bias;
    required[10] = weights->cell_gate_bias;
    required[11] = weights->output_gate_bias;
    for (const infr_tensor* tensor : required) {
        if (tensor == nullptr || tensor->data == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        if (tensor->dtype != INFR_DTYPE_F16) {
            return INFR_ERR_UNSUPPORTED;
        }
    }
    if (input->dtype != INFR_DTYPE_F16 || initial_output_state->dtype != INFR_DTYPE_F16 ||
        initial_cell_state->dtype != INFR_DTYPE_F16 || output->dtype != INFR_DTYPE_F16) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (first_unsupported_optional(*weights) != nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }

    const size_t mark = infr_workspace_mark(workspace);
    const auto convert = [workspace](const infr_tensor* source, infr_tensor* destination) {
        const size_t count = (size_t)source->shape.elem_count;
        if (count != 0U && count > (SIZE_MAX / sizeof(float))) {
            return INFR_ERR_BUFFER_TOO_SMALL;
        }
        void* raw = nullptr;
        const infr_status allocated = infr_workspace_alloc(workspace, count * sizeof(float), alignof(float), &raw);
        if (allocated != INFR_OK) {
            return allocated;
        }
        const auto* bits = static_cast<const uint16_t*>(source->data);
        auto* values = static_cast<float*>(raw);
        for (size_t index = 0U; index < count; ++index) {
            values[index] = infr_f16_to_f32(bits[index]);
        }
        *destination = *source;
        destination->data = raw;
        destination->dtype = INFR_DTYPE_F32;
        destination->quant = infr_quant{};
        return INFR_OK;
    };

    infr_tensor input_f32{};
    infr_tensor hidden_f32{};
    infr_tensor cell_f32{};
    infr_tensor output_f32{};
    infr_tensor weight_f32[12];
    infr_status status = convert(input, &input_f32);
    if (status == INFR_OK)
        status = convert(initial_output_state, &hidden_f32);
    if (status == INFR_OK)
        status = convert(initial_cell_state, &cell_f32);
    if (status == INFR_OK)
        status = convert(output, &output_f32);
    for (uint32_t index = 0U; index < 12U && status == INFR_OK; ++index) {
        status = convert(required[index], &weight_f32[index]);
    }
    if (status != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return status;
    }

    infr_lstm_fused_weights converted{};
    converted.input_to_input = &weight_f32[0];
    converted.input_to_forget = &weight_f32[1];
    converted.input_to_cell = &weight_f32[2];
    converted.input_to_output = &weight_f32[3];
    converted.recurrent_to_input = &weight_f32[4];
    converted.recurrent_to_forget = &weight_f32[5];
    converted.recurrent_to_cell = &weight_f32[6];
    converted.recurrent_to_output = &weight_f32[7];
    converted.input_gate_bias = &weight_f32[8];
    converted.forget_gate_bias = &weight_f32[9];
    converted.cell_gate_bias = &weight_f32[10];
    converted.output_gate_bias = &weight_f32[11];

    status = infr_lstm_fused_f32(&input_f32, &hidden_f32, &cell_f32, &converted, params, &output_f32, workspace);
    if (status == INFR_OK) {
        const auto* values = static_cast<const float*>(output_f32.data);
        auto* out16 = static_cast<uint16_t*>(output->data);
        const size_t count = (size_t)output->shape.elem_count;
        for (size_t index = 0U; index < count; ++index) {
            out16[index] = infr_f16_from_f32(values[index]);
        }
    }
    const infr_status released = infr_workspace_release(workspace, mark);
    return status != INFR_OK ? status : released;
}
