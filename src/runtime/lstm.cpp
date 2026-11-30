// Conan::ImportStart
#include <cstddef>
#include <cstdint>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] One LSTM step as an L2 composition of kernels, shaped like `onnx.LSTM` at
 *            `seq_length == 1`.
 * @brief [zh] 以 `seq_length == 1` 的 `onnx.LSTM` 为形状，把一次 LSTM 步进写成内核的 L2 组合。
 * @since 0.2.0
 */

/* The ONNX input list is the specification, not merely an inspiration. `X, W, R, B, initial_h,
 * initial_c, P` arrive in that order and the two outputs are `Y_h` and `Y_c`; the equations are
 * ONNX's, including the two details that are easy to get backwards and therefore are stated here
 * rather than left to the code:
 *
 *   - the `i` and `f` peepholes multiply the **previous** cell state, the `o` peephole multiplies
 *     the **new** one (so the output gate cannot be activated with the other three);
 *   - `B` is `[Wb[iofc], Rb[iofc]]` and the operator performs that sum, which is where ONNX puts it.
 *
 * One step, and no state inside the operator: `h` and `c` are inputs and outputs at the same time,
 * so unrolling a sequence of T steps is T calls by whoever owns the sequence.
 *
 * Everything below goes through the kernel registry except the `clip` clamp. There is no clamp
 * kernel: `max` is the *reduce* max (TFLite `REDUCE_MAX`), and composing `clip` out of `relu`/
 * `scale`/`shift` costs eight calls per gate row and reads as obfuscation. So the clamp is a
 * comparison loop here, it is the only arithmetic in this file, and NaN passes through unchanged
 * because every comparison with NaN is false.
 *
 * ONNX 的输入列表就是规格，而不只是灵感来源。`X, W, R, B, initial_h, initial_c, P` 按这个顺序
 * 到达，两个输出是 `Y_h` 与 `Y_c`；方程用 ONNX 的，包括两处最容易弄反、因此写在这里而不是留给
 * 代码去表达的细节：
 *
 *   - `i` 与 `f` 的窥孔乘的是**上一步**的元胞状态，`o` 的窥孔乘的是**新的**那个（所以输出门不能
 *     和另外三个门一起激活）；
 *   - `B` 是 `[Wb[iofc], Rb[iofc]]`，这次相加由算子完成——ONNX 就把它放在这里。
 *
 * 一步，且算子内部没有状态：`h` 与 `c` 同时是输入和输出，所以展开 T 步就是拥有序列的那一方调用
 * T 次。
 *
 * 下面所有算术都走内核注册表，只有 `clip` 的钳位例外。库里没有 clamp 内核：`max` 是**归约**的
 * `max`（TFLite `REDUCE_MAX`），而用 `relu`/`scale`/`shift` 拼出 `clip` 每个门行要八次调用，
 * 读起来像在打哑谜。所以钳位是本文件里的一个比较循环，也是本文件唯一的算术；NaN 原样通过，
 * 因为任何与 NaN 的比较都为假。
 */

namespace {

/* Clamp every element to `[-limit, +limit]`; `limit <= 0` means "not specified" in ONNX and the
 * caller skips the call entirely.
 *
 * 把每个元素钳到 `[-limit, +limit]`；`limit <= 0` 在 ONNX 里表示"未指定"，调用方会直接跳过。
 */
void clip_in_place(float* data, uint32_t count, float limit) {
    for (uint32_t index = 0U; index < count; ++index) {
        if (data[index] > limit) {
            data[index] = limit;
        } else if (data[index] < -limit) {
            data[index] = -limit;
        }
    }
}

} // namespace

/**
 * @brief [en] One LSTM step, shaped exactly like `onnx.LSTM` with `seq_length == 1`.
 * @brief [zh] 一次 LSTM 步进，形状与 `seq_length == 1` 的 `onnx.LSTM` 完全一致。
 * @param x [en] fp32 `[batch, input_size]`; ONNX `X` at `seq_length == 1`.
 * @param x [zh] fp32 `[batch, input_size]`；即 `seq_length == 1` 时的 ONNX `X`。
 * @param w [en] ONNX `W`: `[dirs, 4*hidden, input_size]`.
 * @param w [zh] ONNX 的 `W`：`[dirs, 4*hidden, input_size]`。
 * @param r [en] ONNX `R`: `[dirs, 4*hidden, hidden]`.
 * @param r [zh] ONNX 的 `R`：`[dirs, 4*hidden, hidden]`。
 * @param b [en] Optional ONNX `B`: `[dirs, 8*hidden]`; the two halves are summed here.
 * @param b [zh] 可选的 ONNX `B`：`[dirs, 8*hidden]`；两半在这里相加。
 * @param h [en] ONNX `initial_h`: `[dirs, batch, hidden]`; may alias `h_out`.
 * @param h [zh] ONNX 的 `initial_h`：`[dirs, batch, hidden]`；可与 `h_out` 同一块内存。
 * @param c [en] ONNX `initial_c`: `[dirs, batch, hidden]`; may alias `c_out`.
 * @param c [zh] ONNX 的 `initial_c`：`[dirs, batch, hidden]`；可与 `c_out` 同一块内存。
 * @param p [en] Optional ONNX `P`: `[dirs, 3*hidden]`, order `i, o, f`.
 * @param p [zh] 可选的 ONNX `P`：`[dirs, 3*hidden]`，顺序 `i, o, f`。
 * @param params [en] Hidden width, direction count (only 1) and the clip threshold.
 * @param params [zh] 隐藏宽度、方向数（只允许 1）与钳位阈值。
 * @param h_out [en] `Y_h`: `[dirs, batch, hidden]`.
 * @param h_out [zh] `Y_h`：`[dirs, batch, hidden]`。
 * @param c_out [en] `Y_c`: `[dirs, batch, hidden]`.
 * @param c_out [zh] `Y_c`：`[dirs, batch, hidden]`。
 * @param workspace [en] Scratch source; must hold `8 * hidden` floats.
 * @param workspace [zh] 临时空间来源；需能放下 `8 * hidden` 个 float。
 * @since 0.2.0
 */
infr_status infr_lstm_f32(const infr_tensor* x, const infr_tensor* w, const infr_tensor* r, const infr_tensor* b,
                          const infr_tensor* h, const infr_tensor* c, const infr_tensor* p,
                          const infr_lstm_params* params, infr_tensor* h_out, infr_tensor* c_out,
                          infr_workspace* workspace) {
    if (x == nullptr || w == nullptr || r == nullptr || h == nullptr || c == nullptr || params == nullptr ||
        h_out == nullptr || c_out == nullptr || workspace == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (x->data == nullptr || w->data == nullptr || r->data == nullptr || h->data == nullptr || c->data == nullptr ||
        h_out->data == nullptr || c_out->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((b != nullptr && b->data == nullptr) || (p != nullptr && p->data == nullptr)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!infr_detail::is_f32(x) || !infr_detail::is_f32(w) || !infr_detail::is_f32(r) || !infr_detail::is_f32(h) ||
        !infr_detail::is_f32(c) || !infr_detail::is_f32(h_out) || !infr_detail::is_f32(c_out)) {
        return INFR_ERR_UNSUPPORTED;
    }
    if ((b != nullptr && !infr_detail::is_f32(b)) || (p != nullptr && !infr_detail::is_f32(p))) {
        return INFR_ERR_UNSUPPORTED;
    }
    /* `direction != forward` is a sequence-level question, not a cell-level one: a caller that wants
     * it runs this operator once per direction. Refusing beats quietly doing one direction.
     *
     * `direction != forward` 是序列层面的事，不是单元层面的事：要它的调用方按方向各调一次本算子。
     * 拒绝好过悄悄只做一个方向。 */
    if (params->dirs != 1U) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (params->clip < 0.0F) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t hidden = params->hidden;
    const uint32_t dirs = params->dirs;
    if (hidden == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (hidden > (UINT32_MAX / 8U)) {
        /* `4 * hidden` addresses a gate block and `8 * hidden` a bias tensor, both as uint32 counts.
         *
         * `4 * hidden` 是门块的宽度、`8 * hidden` 是偏置张量的长度，两者都按 uint32 计数。 */
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t gates_width = hidden * 4U;
    const uint32_t bias_width = hidden * 8U;
    const uint32_t peephole_width = hidden * 3U;

    /* ONNX's ranks, one for one: `W`/`R` carry the direction axis, `B`/`P` are `[dirs, k]`, the state
     * tensors are `[dirs, batch, hidden]`. `x` is the one rank that differs, because collapsing the
     * sequence axis is exactly what "one step" means.
     *
     * ONNX 的秩，一一对应：`W`/`R` 带方向轴，`B`/`P` 是 `[dirs, k]`，状态张量是
     * `[dirs, batch, hidden]`。唯一不同的是 `x` 的秩——折叠序列轴正是"一步"的含义。 */
    if (x->shape.rank != 2U || w->shape.rank != 3U || r->shape.rank != 3U || h->shape.rank != 3U ||
        c->shape.rank != 3U || h_out->shape.rank != 3U || c_out->shape.rank != 3U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t batch = x->shape.dims[0];
    const uint32_t input_size = x->shape.dims[1];
    if (batch == 0U || input_size == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (w->shape.dims[0] != dirs || w->shape.dims[1] != gates_width || w->shape.dims[2] != input_size ||
        r->shape.dims[0] != dirs || r->shape.dims[1] != gates_width || r->shape.dims[2] != hidden) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (h->shape.dims[0] != dirs || h->shape.dims[1] != batch || h->shape.dims[2] != hidden ||
        c->shape.dims[0] != dirs || c->shape.dims[1] != batch || c->shape.dims[2] != hidden ||
        h_out->shape.dims[0] != dirs || h_out->shape.dims[1] != batch || h_out->shape.dims[2] != hidden ||
        c_out->shape.dims[0] != dirs || c_out->shape.dims[1] != batch || c_out->shape.dims[2] != hidden) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (b != nullptr && (b->shape.rank != 2U || b->shape.dims[0] != dirs || b->shape.dims[1] != bias_width)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (p != nullptr && (p->shape.rank != 2U || p->shape.dims[0] != dirs || p->shape.dims[1] != peephole_width)) {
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

    /* Borrowed and handed back on every path: `EVAL` must not grow with the number of nodes. Two rows
     * of `4 * hidden`: the gates, and the recurrent contribution that is then folded in. The second
     * row is reused for the peephole terms, the `f*c` and `i*g` products, and `tanh(c')` -- all of
     * which need `hidden` floats each and never at the same time.
     *
     * 在每个返回路径上借出并归还：`EVAL` 不随节点数增长。两行 `4 * hidden`：门，以及随后被折进来
     * 的循环贡献。第二行还会被复用来放窥孔项、`f*c` 与 `i*g` 的积、以及 `tanh(c')`——它们各需
     * `hidden` 个 float，且从不同时用到。 */
    const size_t mark = infr_workspace_mark(workspace);
    void* gates_raw = nullptr;
    const size_t gates_bytes = static_cast<size_t>(gates_width) * sizeof(float);
    infr_status status = infr_workspace_alloc(workspace, gates_bytes * 2U, alignof(float), &gates_raw);
    if (status != INFR_OK) {
        return status;
    }

    const auto* in = static_cast<const float*>(x->data);
    const auto* w_data = static_cast<const float*>(w->data);
    const auto* r_data = static_cast<const float*>(r->data);
    const auto* bias = b == nullptr ? nullptr : static_cast<const float*>(b->data);
    const auto* peep = p == nullptr ? nullptr : static_cast<const float*>(p->data);
    const auto* hidden_in = static_cast<const float*>(h->data);
    const auto* cell_in = static_cast<const float*>(c->data);
    auto* hidden_out = static_cast<float*>(h_out->data);
    auto* cell_out = static_cast<float*>(c_out->data);
    auto* gates = static_cast<float*>(gates_raw);
    auto* scratch = gates + gates_width;
    const float clip_limit = params->clip;

    /* One failure path instead of eleven: a per-call `if (status != INFR_OK) return status;` would be
     * lines no test can reach, because the reference kernels do not fail on valid input.
     *
     * 一条失败路径而不是十一条：每次调用各带一个 `if (status != INFR_OK) return status;` 会是任何
     * 测试都到不了的代码——参考内核对合法输入不会失败。 */
    const auto run = [&status](const infr_kernel_desc* kernel, const void* const* kernel_inputs,
                               void* const* kernel_outputs, uint32_t count) {
        if (status != INFR_OK) {
            return;
        }
        status = kernel->fn(kernel_inputs, kernel_outputs, count, nullptr);
    };

    /* The four gates are contiguous runs of `hidden` floats, in ONNX order `i, o, f, c`.
     *
     * 四个门是四段连续的 `hidden` 个 float，顺序是 ONNX 的 `i, o, f, c`。 */
    float* gate_i = gates;
    float* gate_o = gates + hidden;
    float* gate_f = gates + (2U * hidden);
    float* gate_g = gates + (3U * hidden);
    const float* peep_i = peep;
    const float* peep_o = peep == nullptr ? nullptr : peep + hidden;
    const float* peep_f = peep == nullptr ? nullptr : peep + (2U * hidden);

    for (uint32_t n = 0U; n < batch; ++n) {
        const float* x_row = in + (static_cast<size_t>(n) * input_size);
        const float* h_row = hidden_in + (static_cast<size_t>(n) * hidden);
        const float* c_row = cell_in + (static_cast<size_t>(n) * hidden);
        float* h_dst = hidden_out + (static_cast<size_t>(n) * hidden);
        float* c_dst = cell_out + (static_cast<size_t>(n) * hidden);

        /* Gates from the input: one `fc` (dot product) per gate row, which is how the reference cell
         * is meant to be driven -- it produces a single accumulator per call.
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
        /* ONNX `B` is `[Wb[iofc], Rb[iofc]]`; the sum is this operator's job, and it is two `add`
         * calls rather than one because a third gate-width row would cost workspace for nothing.
         *
         * ONNX 的 `B` 是 `[Wb[iofc], Rb[iofc]]`，相加是本算子的活；这里是两次 `add` 而不是一次，
         * 因为再要一行门宽的空间只为了省一次调用并不划算。 */
        if (bias != nullptr) {
            {
                const void* inputs[2] = {gates, bias};
                void* outputs[1] = {gates};
                run(plus, inputs, outputs, gates_width);
            }
            {
                const void* inputs[2] = {gates, bias + gates_width};
                void* outputs[1] = {gates};
                run(plus, inputs, outputs, gates_width);
            }
        }
        /* Peepholes on `i` and `f` use the **previous** cell state; the `o` peephole needs the new
         * one and is applied below, after `c'` exists. Getting this backwards still produces
         * plausible numbers, which is why it is spelled out in both comments.
         *
         * `i` 与 `f` 的窥孔用**上一步**的元胞状态；`o` 的窥孔要新的那个，所以在下面 `c'` 算出来
         * 之后才施加。弄反了同样会得到看起来合理的数字，所以中英文注释都把它写明。 */
        if (peep != nullptr) {
            {
                const void* inputs[2] = {peep_f, c_row};
                void* outputs[1] = {scratch};
                run(times, inputs, outputs, hidden);
            }
            {
                const void* inputs[2] = {gate_f, scratch};
                void* outputs[1] = {gate_f};
                run(plus, inputs, outputs, hidden);
            }
            {
                const void* inputs[2] = {peep_i, c_row};
                void* outputs[1] = {scratch};
                run(times, inputs, outputs, hidden);
            }
            {
                const void* inputs[2] = {gate_i, scratch};
                void* outputs[1] = {gate_i};
                run(plus, inputs, outputs, hidden);
            }
        }
        /* ONNX `clip` bounds the input of the activations, so it happens here for `i`, `f` and `g`,
         * and after the `o` peephole for `o`.
         *
         * ONNX 的 `clip` 钳的是激活之前的输入，所以 `i`、`f`、`g` 在这里做，而 `o` 在它的窥孔之后。 */
        if (clip_limit > 0.0F) {
            clip_in_place(gate_i, hidden, clip_limit);
            clip_in_place(gate_f, hidden, clip_limit);
            clip_in_place(gate_g, hidden, clip_limit);
        }
        /* Three explicit calls rather than a loop over an initializer list: that list would drag
         * `<initializer_list>` into a file that otherwise needs nothing, and tidy is right to say so.
         * The output gate is deliberately absent -- it waits for its peephole term.
         *
         * 三次显式调用而不是遍历初始化列表：那个列表会把 `<initializer_list>` 拖进一个本来什么
         * 都不需要的文件，tidy 指出这一点是对的。输出门刻意不在这里——它在等自己的窥孔项。 */
        {
            const void* inputs[1] = {gate_i};
            void* outputs[1] = {gate_i};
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
        /* The `o` peephole, then its clamp, then its activation -- in that order, because ONNX's
         * `ot` is `f(... + Po . Ct + ...)` and `Ct` is the value just written.
         *
         * `o` 的窥孔、它的钳位、它的激活——顺序如此，因为 ONNX 的 `ot` 是
         * `f(... + Po . Ct + ...)`，而 `Ct` 就是刚写下的那个值。 */
        if (peep != nullptr) {
            const void* inputs[2] = {peep_o, c_dst};
            void* outputs[1] = {scratch};
            run(times, inputs, outputs, hidden);
            {
                const void* add_inputs[2] = {gate_o, scratch};
                void* add_outputs[1] = {gate_o};
                run(plus, add_inputs, add_outputs, hidden);
            }
        }
        if (clip_limit > 0.0F) {
            clip_in_place(gate_o, hidden, clip_limit);
        }
        {
            const void* inputs[1] = {gate_o};
            void* outputs[1] = {gate_o};
            run(logistic, inputs, outputs, hidden);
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
