// Conan::ImportStart
#include <cstddef>
#include <cstdint>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] One LSTM step as an L2 composition: two gate matvecs, five activations, three adds.
 * @brief [zh] 一次 LSTM 步进作为 L2 组合：两次门矩阵向量乘、五次激活、三次加法。
 * @since 0.2.0
 */

/* One step, and no state inside the operator. `h` and `c` are inputs and outputs at the same time,
 * so the recurrent state is exactly the tensors the caller passes -- nothing is remembered between
 * calls, and unrolling a sequence of T steps is T calls. The gate order is ONNX's
 * `i, o, f, c`; PyTorch's `i, f, g, o` is a permutation an importer has to do, and it is worth
 * naming because every gate has the same shape: a wrong order yields plausible numbers, not a
 * crash.
 *
 * Nothing in this file does arithmetic. `fc` produces one gate row at a time (the reference cell is
 * a single dot product per call, exactly as `conv2d` uses it), `add` accumulates the recurrent
 * contribution and the bias, and the activations are the two cells that exist for this operator:
 * `sigmoid` for the three gates and `tanh` for the candidate and for the output squash.
 *
 * 一步，且算子内部没有状态。`h` 与 `c` 同时是输入和输出，所以循环状态恰好就是调用方传进来的
 * 张量——调用之间不记任何东西，而展开 T 步就是 T 次调用。门序是 ONNX 的
 * `i, o, f, c`；PyTorch 的 `i, f, g, o` 是导入器必须做的一次置换，值得点出来是因为每个门形状
 * 相同：门序错了会得到看起来合理的数字，而不是崩溃。
 *
 * 这个文件不做任何算术。`fc` 一次产出一行门（参考格每次调用一个点积，`conv2d` 就是这么用的），
 * `add` 累加循环贡献与偏置，激活是两个为这个算子存在的格：三个门用 `sigmoid`，候选值与输出
 * 压缩用 `tanh`。
 */

/**
 * @brief [en] One LSTM step: `[x, h, c, W, R, b] -> [h', c']`, ONNX gate order `i, o, f, c`.
 * @brief [zh] 一次 LSTM 步进：`[x, h, c, W, R, b] -> [h', c']`，门序为 ONNX 的 `i, o, f, c`。
 * @param x [en] fp32 input of shape `[batch, input_size]`.
 * @param x [zh] 形状为 `[batch, input_size]` 的 fp32 输入。
 * @param h [en] fp32 hidden state of shape `[batch, hidden]`.
 * @param h [zh] 形状为 `[batch, hidden]` 的 fp32 隐藏状态。
 * @param c [en] fp32 cell state of shape `[batch, hidden]`.
 * @param c [zh] 形状为 `[batch, hidden]` 的 fp32 元胞状态。
 * @param w [en] fp32 input weights of shape `[4*hidden, input_size]`.
 * @param w [zh] 形状为 `[4*hidden, input_size]` 的 fp32 输入权重。
 * @param r [en] fp32 recurrent weights of shape `[4*hidden, hidden]`.
 * @param r [zh] 形状为 `[4*hidden, hidden]` 的 fp32 循环权重。
 * @param b [en] Optional fp32 gate biases, `4*hidden` elements; NULL skips the add.
 * @param b [zh] 可选的 fp32 门偏置，`4*hidden` 个元素；传 NULL 跳过加法。
 * @param params [en] The hidden width.
 * @param params [zh] 隐藏宽度。
 * @param h_out [en] fp32 output of shape `[batch, hidden]`; may alias `h`.
 * @param h_out [zh] 形状为 `[batch, hidden]` 的 fp32 输出；可以与 `h` 同一块内存。
 * @param c_out [en] fp32 output of shape `[batch, hidden]`; may alias `c`.
 * @param c_out [zh] 形状为 `[batch, hidden]` 的 fp32 输出；可以与 `c` 同一块内存。
 * @param workspace [en] Scratch source; must hold `8 * hidden` floats.
 * @param workspace [zh] 临时空间来源；需能放下 `8 * hidden` 个 float。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank that is not 2, a shape
 *         that does not agree with `hidden`, or a zero extent; INFR_ERR_UNSUPPORTED for a non-fp32
 *         tensor or a gate block wider than `UINT32_MAX`; INFR_ERR_BUFFER_TOO_SMALL when the
 *         workspace cannot hold `8 * hidden` floats; INFR_ERR_NOT_IMPLEMENTED when a required
 *         kernel is missing.
 * @note [en] `h_out` may alias `h` and `c_out` may alias `c`, which is what a sequence loop wants:
 *            the recurrent contribution is read before the output row is written. `x` may not
 *            alias either output.
 * @note [zh] `h_out` 可以与 `h` 同一块内存、`c_out` 可以与 `c` 同一块内存，这正是序列循环想要的：
 *            循环贡献在输出行被写之前就已经读完。`x` 不得与任一输出重叠。
 * @since 0.2.0
 */
infr_status infr_lstm_f32(const infr_tensor* x, const infr_tensor* h, const infr_tensor* c, const infr_tensor* w,
                          const infr_tensor* r, const infr_tensor* b, const infr_lstm_params* params,
                          infr_tensor* h_out, infr_tensor* c_out, infr_workspace* workspace) {
    if (x == nullptr || h == nullptr || c == nullptr || w == nullptr || r == nullptr || params == nullptr ||
        h_out == nullptr || c_out == nullptr || workspace == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (x->data == nullptr || h->data == nullptr || c->data == nullptr || w->data == nullptr || r->data == nullptr ||
        h_out->data == nullptr || c_out->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (b != nullptr && b->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!infr_detail::is_f32(x) || !infr_detail::is_f32(h) || !infr_detail::is_f32(c) || !infr_detail::is_f32(w) ||
        !infr_detail::is_f32(r) || !infr_detail::is_f32(h_out) || !infr_detail::is_f32(c_out)) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (b != nullptr && !infr_detail::is_f32(b)) {
        return INFR_ERR_UNSUPPORTED;
    }

    const uint32_t hidden = params->hidden;
    if (hidden == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (hidden > (UINT32_MAX / 4U)) {
        /* The gate block is `4 * hidden` wide and every kernel call takes that as a uint32 count.
         *
         * 门块宽度是 `4 * hidden`，而每次内核调用的计数是 uint32。 */
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t gates_width = hidden * 4U;

    /* Rank 2 everywhere: `[batch, input_size]` for `x`, `[batch, hidden]` for the state, and
     * `[4*hidden, k]` for the two weight matrices. Rank 1 would have been a second spelling of the
     * same thing, and two spellings of a shape is how a shape bug hides.
     *
     * 处处秩为 2：`x` 是 `[batch, input_size]`，状态是 `[batch, hidden]`，两个权重矩阵是
     * `[4*hidden, k]`。秩 1 会是同一件事的第二种写法，而形状的两种写法正是形状 bug 藏身的方式。
     */
    if (x->shape.rank != 2U || h->shape.rank != 2U || c->shape.rank != 2U || w->shape.rank != 2U ||
        r->shape.rank != 2U || h_out->shape.rank != 2U || c_out->shape.rank != 2U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t batch = x->shape.dims[0];
    const uint32_t input_size = x->shape.dims[1];
    if (batch == 0U || input_size == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool state_shape_agrees = h->shape.dims[0] == batch && h->shape.dims[1] == hidden &&
                                    c->shape.dims[0] == batch && c->shape.dims[1] == hidden &&
                                    h_out->shape.dims[0] == batch && h_out->shape.dims[1] == hidden &&
                                    c_out->shape.dims[0] == batch && c_out->shape.dims[1] == hidden;
    if (!state_shape_agrees) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (w->shape.dims[0] != gates_width || w->shape.dims[1] != input_size || r->shape.dims[0] != gates_width ||
        r->shape.dims[1] != hidden) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (b != nullptr && static_cast<uint32_t>(b->shape.elem_count) != gates_width) {
        return INFR_ERR_INVALID_ARGUMENT;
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

    /* Borrowed and handed back on every path: `EVAL` must not grow with the number of nodes.
     * Two rows of `4 * hidden`: the gates, and the recurrent contribution that is then folded in.
     * The second row is reused for the `f*c` product and the `i*g` product, which need `hidden`
     * floats each.
     *
     * 在每个返回路径上借出并归还：`EVAL` 不随节点数增长。两行 `4 * hidden`：门，以及随后被折进来
     * 的循环贡献。第二行还会被复用来放 `f*c` 与 `i*g` 的积，各需 `hidden` 个 float。
     */
    const size_t mark = infr_workspace_mark(workspace);
    void* gates_raw = nullptr;
    const size_t gates_bytes = static_cast<size_t>(gates_width) * sizeof(float);
    infr_status status = infr_workspace_alloc(workspace, gates_bytes * 2U, alignof(float), &gates_raw);
    if (status != INFR_OK) {
        return status;
    }

    const auto* in = static_cast<const float*>(x->data);
    const auto* hidden_in = static_cast<const float*>(h->data);
    const auto* cell_in = static_cast<const float*>(c->data);
    const auto* w_data = static_cast<const float*>(w->data);
    const auto* r_data = static_cast<const float*>(r->data);
    const auto* bias = b == nullptr ? nullptr : static_cast<const float*>(b->data);
    auto* hidden_out = static_cast<float*>(h_out->data);
    auto* cell_out = static_cast<float*>(c_out->data);
    auto* gates = static_cast<float*>(gates_raw);
    auto* scratch = gates + gates_width;

    /* One failure path instead of eleven: a per-call `if (status != INFR_OK) return status;` would
     * be lines no test can reach, because the reference kernels do not fail on valid input.
     *
     * 一条失败路径而不是十一条：每次调用各带一个 `if (status != INFR_OK) return status;` 会是任何
     * 测试都到不了的代码——参考内核对合法输入不会失败。
     */
    const auto run = [&status](const infr_kernel_desc* kernel, const void* const* kernel_inputs,
                               void* const* kernel_outputs, uint32_t count) {
        if (status != INFR_OK) {
            return;
        }
        status = kernel->fn(kernel_inputs, kernel_outputs, count, nullptr);
    };

    for (uint32_t n = 0U; n < batch; ++n) {
        const float* x_row = in + (static_cast<size_t>(n) * input_size);
        const float* h_row = hidden_in + (static_cast<size_t>(n) * hidden);
        const float* c_row = cell_in + (static_cast<size_t>(n) * hidden);
        float* h_dst = hidden_out + (static_cast<size_t>(n) * hidden);
        float* c_dst = cell_out + (static_cast<size_t>(n) * hidden);

        /* Gates from the input: one `fc` (dot product) per gate row, which is how the reference
         * cell is meant to be driven -- it produces a single accumulator per call.
         *
         * 输入侧的门：每个门行一次 `fc`（点积），参考格本来就是这么驱动的——每次调用产出一个
         * 累加值。 */
        for (uint32_t g = 0U; g < gates_width; ++g) {
            const void* inputs[2] = {w_data + (static_cast<size_t>(g) * input_size), x_row};
            void* outputs[1] = {gates + g};
            run(dot, inputs, outputs, input_size);
        }
        /* Recurrent contribution into the scratch row, then folded in with one `add`: the kernel
         * contract has no accumulate flag, so the fold is a call, not a mode.
         *
         * 循环贡献先写进暂存行，再用一次 `add` 折进来：内核契约没有累加标志，所以"折进"是一次
         * 调用，而不是一个模式。 */
        for (uint32_t g = 0U; g < gates_width; ++g) {
            const void* inputs[2] = {r_data + (static_cast<size_t>(g) * hidden), h_row};
            void* outputs[1] = {scratch + g};
            run(dot, inputs, outputs, hidden);
        }
        {
            const void* inputs[2] = {gates, scratch};
            void* outputs[1] = {gates};
            run(plus, inputs, outputs, gates_width);
        }
        if (bias != nullptr) {
            const void* inputs[2] = {gates, bias};
            void* outputs[1] = {gates};
            run(plus, inputs, outputs, gates_width);
        }

        /* The four gates are contiguous runs of `hidden` floats, in ONNX order `i, o, f, c`.
         *
         * 四个门是四段连续的 `hidden` 个 float，顺序是 ONNX 的 `i, o, f, c`。 */
        float* gate_i = gates;
        float* gate_o = gates + hidden;
        float* gate_f = gates + (2U * hidden);
        float* gate_g = gates + (3U * hidden);
        /* Three explicit calls rather than a loop over an initializer list: that list would drag
         * `<initializer_list>` into a file that otherwise needs nothing, and tidy is right to say
         * so.
         *
         * 三次显式调用而不是遍历初始化列表：那个列表会把 `<initializer_list>` 拖进一个本来什么
         * 都不需要的文件，tidy 指出这一点是对的。 */
        {
            const void* inputs[1] = {gate_i};
            void* outputs[1] = {gate_i};
            run(logistic, inputs, outputs, hidden);
        }
        {
            const void* inputs[1] = {gate_o};
            void* outputs[1] = {gate_o};
            run(logistic, inputs, outputs, hidden);
        }
        {
            const void* inputs[1] = {gate_f};
            void* outputs[1] = {gate_f};
            run(logistic, inputs, outputs, hidden);
        }
        {
            const void* inputs[1] = {gate_g};
            void* outputs[1] = {gate_g};
            run(squash, inputs, outputs, hidden);
        }

        /* `c' = f * c + i * g`, then `h' = o * tanh(c')`. The two products land in the scratch
         * row's two halves, so the outputs can alias their inputs: `c_row` and `h_row` are read
         * before either destination is written.
         *
         * `c' = f * c + i * g`，然后 `h' = o * tanh(c')`。两个积落在暂存行的两半，于是输出可以与
         * 输入同一块内存：`c_row` 与 `h_row` 都在任一目标被写之前读完。 */
        {
            const void* inputs[2] = {gate_f, c_row};
            void* outputs[1] = {scratch};
            run(times, inputs, outputs, hidden);
        }
        {
            const void* inputs[2] = {gate_i, gate_g};
            void* outputs[1] = {scratch + hidden};
            run(times, inputs, outputs, hidden);
        }
        {
            const void* inputs[2] = {scratch, scratch + hidden};
            void* outputs[1] = {c_dst};
            run(plus, inputs, outputs, hidden);
        }
        {
            const void* inputs[1] = {c_dst};
            void* outputs[1] = {scratch};
            run(squash, inputs, outputs, hidden);
        }
        {
            const void* inputs[2] = {gate_o, scratch};
            void* outputs[1] = {h_dst};
            run(times, inputs, outputs, hidden);
        }
    }

    const infr_status released = infr_workspace_release(workspace, mark);
    return status != INFR_OK ? status : released;
}
