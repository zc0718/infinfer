// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] `infr_lstm_f32`: ONNX-shaped one step against a double reference, a sequence, the
 *            optional `P`/`clip` path, and the rejections.
 * @brief [zh] `infr_lstm_f32`：ONNX 形状的单步，对着 double 参考、一个序列、`P`/`clip` 可选路径，
 *            以及各类拒绝。
 * @note [en] The reference is written here in `double` straight from the ONNX definition, gate order
 *            `i, o, f, c`, with `B = [Wb, Rb]` summed and the peepholes on the cell states ONNX
 *            names (`i`/`f` on the previous one, `o` on the new one). Writing it independently is
 *            the whole point: a cell that transposes a weight, swaps two gates, or peeks at the
 *            wrong cell state produces numbers that look plausible, so "it ran" is not evidence.
 * @note [zh] 参考按 ONNX 的定义用 `double` 独立写在这里，门序 `i, o, f, c`，`B = [Wb, Rb]` 相加，
 *            窥孔按 ONNX 点名的元胞状态施加（`i`/`f` 用上一步的，`o` 用新的）。独立写出来才是
 *            重点：把权重转置了、把两个门对调了、或者窥错了元胞状态的单元会产出看起来合理的
 *            数字，所以"它跑通了"不算证据。
 * @since 0.1.0
 */

namespace {

infr_tensor make_tensor(float *data, uint32_t rows, uint32_t cols) {
    infr_tensor t{};
    t.data = data;
    t.dtype = INFR_DTYPE_F32;
    t.quant.kind = INFR_QUANT_NONE;
    t.shape.rank = 2U;
    t.shape.dims[0] = rows;
    t.shape.dims[1] = cols;
    t.shape.elem_count = rows * cols;
    return t;
}

/** ONNX's rank-3 form: `[dirs, rows, cols]`, used for `W`, `R` and the state tensors.
 *
 *  ONNX 的秩 3 形式 `[dirs, rows, cols]`，用于 `W`、`R` 与状态张量。 */
infr_tensor make_tensor3(float *data, uint32_t dirs, uint32_t rows, uint32_t cols) {
    infr_tensor t{};
    t.data = data;
    t.dtype = INFR_DTYPE_F32;
    t.quant.kind = INFR_QUANT_NONE;
    t.shape.rank = 3U;
    t.shape.dims[0] = dirs;
    t.shape.dims[1] = rows;
    t.shape.dims[2] = cols;
    t.shape.elem_count = dirs * rows * cols;
    return t;
}

/** Deterministic but irregular weights: every gate row sees a different pattern, so an
 *  index mix-up cannot cancel out.
 *
 *  确定但不规则的权重：每个门行看到的模式都不同，于是下标写错不会互相抵消。 */
std::vector<float> weights(size_t count, int seed) {
    std::vector<float> w(count);
    for (size_t i = 0; i < count; ++i) {
        const int value = static_cast<int>((i * 37U + static_cast<size_t>(seed) * 11U) % 23U) - 11;
        w[i] = static_cast<float>(value) * 0.05F;
    }
    return w;
}

struct Step {
    std::vector<double> hidden;
    std::vector<double> cell;
};

/** The reference step, written from the ONNX equations rather than from the implementation.
 *
 *  参考步进，按 ONNX 的方程写，而不是照着实现写。 */
Step reference_step(const std::vector<double> &x, size_t input_size, const std::vector<double> &h,
                    const std::vector<double> &c, const std::vector<double> &w, const std::vector<double> &r,
                    const std::vector<double> *b, const std::vector<double> *p, double clip, size_t hidden) {
    const size_t gates = 4U * hidden;
    std::vector<double> z(gates, 0.0);
    for (size_t g = 0; g < gates; ++g) {
        double total = 0.0;
        for (size_t k = 0; k < input_size; ++k) {
            total += w[(g * input_size) + k] * x[k];
        }
        for (size_t j = 0; j < hidden; ++j) {
            total += r[(g * hidden) + j] * h[j];
        }
        if (b != nullptr) {
            /* ONNX `B` is `[Wb, Rb]`; the two halves are summed. */
            total += (*b)[g] + (*b)[gates + g];
        }
        z[g] = total;
    }
    const auto clamp = [clip](double v) {
        if (clip <= 0.0) {
            return v;
        }
        return v > clip ? clip : (v < -clip ? -clip : v);
    };
    const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    /* `P` is `[Pi, Po, Pf]`; `i` and `f` use the previous cell state, `o` waits for the new one. */
    if (p != nullptr) {
        for (size_t j = 0; j < hidden; ++j) {
            z[j] += (*p)[j] * c[j];
            z[(2U * hidden) + j] += (*p)[(2U * hidden) + j] * c[j];
        }
    }
    Step out;
    out.hidden.assign(hidden, 0.0);
    out.cell.assign(hidden, 0.0);
    for (size_t j = 0; j < hidden; ++j) {
        const double i_gate = sigmoid(clamp(z[j]));                      /* input  */
        const double f_gate = sigmoid(clamp(z[(2U * hidden) + j]));      /* forget */
        const double candidate = std::tanh(clamp(z[(3U * hidden) + j])); /* cell   */
        const double cell = (f_gate * c[j]) + (i_gate * candidate);
        out.cell[j] = cell;
        double o_z = z[hidden + j];
        if (p != nullptr) {
            o_z += (*p)[hidden + j] * cell;
        }
        const double o_gate = sigmoid(clamp(o_z)); /* output */
        out.hidden[j] = o_gate * std::tanh(cell);
    }
    return out;
}

} // namespace

TEST(GraphLstmF32, OneStepMatchesTheReference) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t batch = 2U;
    const uint32_t input_size = 3U;
    const uint32_t hidden = 2U;

    std::vector<float> x_data = {0.5F, -1.0F, 2.0F, 0.25F, 0.75F, -0.5F};
    std::vector<float> h_data = {0.1F, -0.2F, 0.3F, 0.4F};
    std::vector<float> c_data = {0.9F, -0.8F, 0.7F, -0.6F};
    std::vector<float> w_data = weights(4U * hidden * input_size, 1);
    std::vector<float> r_data = weights(4U * hidden * hidden, 2);
    std::vector<float> b_data = weights(8U * hidden, 3);
    std::vector<float> h_out((batch * hidden), 0.0F);
    std::vector<float> c_out((batch * hidden), 0.0F);

    infr_tensor x = make_tensor(x_data.data(), batch, input_size);
    infr_tensor h = make_tensor3(h_data.data(), 1U, batch, hidden);
    infr_tensor c = make_tensor3(c_data.data(), 1U, batch, hidden);
    infr_tensor w = make_tensor3(w_data.data(), 1U, 4U * hidden, input_size);
    infr_tensor r = make_tensor3(r_data.data(), 1U, 4U * hidden, hidden);
    infr_tensor b = make_tensor(b_data.data(), 1U, 8U * hidden);
    infr_tensor h_next = make_tensor3(h_out.data(), 1U, batch, hidden);
    infr_tensor c_next = make_tensor3(c_out.data(), 1U, batch, hidden);
    infr_lstm_params params{};
    params.hidden = hidden;
    params.dirs = 1U;

    float bytes[32] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    ASSERT_EQ(INFR_OK, infr_lstm_f32(&x, &w, &r, &b, &h, &c, nullptr, &params, &h_next, &c_next, &ws));

    const std::vector<double> wd(w_data.begin(), w_data.end());
    const std::vector<double> rd(r_data.begin(), r_data.end());
    const std::vector<double> bd(b_data.begin(), b_data.end());
    for (uint32_t n = 0U; n < batch; ++n) {
        const std::vector<double> xr(x_data.begin() + (n * input_size), x_data.begin() + ((n + 1U) * input_size));
        const std::vector<double> hr(h_data.begin() + (n * hidden), h_data.begin() + ((n + 1U) * hidden));
        const std::vector<double> cr(c_data.begin() + (n * hidden), c_data.begin() + ((n + 1U) * hidden));
        const Step expected = reference_step(xr, input_size, hr, cr, wd, rd, &bd, nullptr, 0.0, hidden);
        for (uint32_t j = 0U; j < hidden; ++j) {
            EXPECT_NEAR(expected.hidden[j], static_cast<double>(h_out[(n * hidden) + j]), 1e-6)
                << "batch " << n << " hidden " << j;
            EXPECT_NEAR(expected.cell[j], static_cast<double>(c_out[(n * hidden) + j]), 1e-6)
                << "batch " << n << " cell " << j;
        }
    }
}

TEST(GraphLstmF32, PeepholesAndClipMatchTheReference) {
    /* The two ONNX features that are easy to implement backwards: `o`'s peephole reads the cell
     * state this step just produced, and `clip` bounds the pre-activation rather than the output.
     * A `clip` on the output would pass a test with no peepholes, so both are exercised together.
     *
     * 两个最容易做反的 ONNX 特性：`o` 的窥孔读的是本步刚产出的元胞状态，而 `clip` 钳的是激活之前
     * 的输入而不是输出。把 `clip` 作用在输出上的写法在没有窥孔时也能通过，所以两者一起验。 */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t batch = 1U;
    const uint32_t input_size = 2U;
    const uint32_t hidden = 3U;

    std::vector<float> x_data = {1.5F, -0.75F};
    std::vector<float> h_data = {0.2F, -0.1F, 0.05F};
    std::vector<float> c_data = {0.4F, -0.3F, 0.25F};
    std::vector<float> w_data = weights(4U * hidden * input_size, 6);
    std::vector<float> r_data = weights(4U * hidden * hidden, 7);
    std::vector<float> b_data = weights(8U * hidden, 8);
    std::vector<float> p_data = weights(3U * hidden, 9);
    std::vector<float> h_out(batch * hidden, 0.0F);
    std::vector<float> c_out(batch * hidden, 0.0F);

    infr_tensor x = make_tensor(x_data.data(), batch, input_size);
    infr_tensor h = make_tensor3(h_data.data(), 1U, batch, hidden);
    infr_tensor c = make_tensor3(c_data.data(), 1U, batch, hidden);
    infr_tensor w = make_tensor3(w_data.data(), 1U, 4U * hidden, input_size);
    infr_tensor r = make_tensor3(r_data.data(), 1U, 4U * hidden, hidden);
    infr_tensor b = make_tensor(b_data.data(), 1U, 8U * hidden);
    infr_tensor p = make_tensor(p_data.data(), 1U, 3U * hidden);
    infr_tensor h_next = make_tensor3(h_out.data(), 1U, batch, hidden);
    infr_tensor c_next = make_tensor3(c_out.data(), 1U, batch, hidden);
    infr_lstm_params params{};
    params.hidden = hidden;
    params.dirs = 1U;
    params.clip = 0.6F;

    float bytes[48] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    ASSERT_EQ(INFR_OK, infr_lstm_f32(&x, &w, &r, &b, &h, &c, &p, &params, &h_next, &c_next, &ws));

    const std::vector<double> wd(w_data.begin(), w_data.end());
    const std::vector<double> rd(r_data.begin(), r_data.end());
    const std::vector<double> bd(b_data.begin(), b_data.end());
    const std::vector<double> pd(p_data.begin(), p_data.end());
    const std::vector<double> xr(x_data.begin(), x_data.end());
    const std::vector<double> hr(h_data.begin(), h_data.end());
    const std::vector<double> cr(c_data.begin(), c_data.end());
    /* The unclipped reference has to disagree somewhere, or the clip assertion below would pass on a
     * build that ignores `clip` entirely.
     *
     * 不带钳位的参考必须在某处不同，否则"忽略 `clip` 的实现"也能让下面的断言通过。 */
    const Step loose = reference_step(xr, input_size, hr, cr, wd, rd, &bd, &pd, 0.0, hidden);
    const Step expected = reference_step(xr, input_size, hr, cr, wd, rd, &bd, &pd, 0.6, hidden);
    bool any_different = false;
    for (uint32_t j = 0U; j < hidden; ++j) {
        if (std::fabs(loose.hidden[j] - expected.hidden[j]) > 1e-9 ||
            std::fabs(loose.cell[j] - expected.cell[j]) > 1e-9) {
            any_different = true;
        }
    }
    ASSERT_TRUE(any_different) << "the fixture does not reach the clip threshold; the test proves nothing";

    for (uint32_t j = 0U; j < hidden; ++j) {
        EXPECT_NEAR(expected.hidden[j], static_cast<double>(h_out[j]), 1e-6) << "hidden " << j;
        EXPECT_NEAR(expected.cell[j], static_cast<double>(c_out[j]), 1e-6) << "cell " << j;
    }
}

TEST(GraphLstmF32, ASequenceThreadsTheStateInPlace) {
    /* The interesting property is aliasing: the sequence loop wants `h_out == h` and `c_out == c`,
     * and the operator has to read the recurrent contribution and the old cell before it writes
     * either. A copy-per-step caller would hide that bug.
     *
     * 有意思的性质是别名：序列循环想要 `h_out == h`、`c_out == c`，而算子必须在写之前读完循环
     * 贡献与旧元胞。每一步拷贝一次的调用方会把这个问题藏起来。 */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t input_size = 2U;
    const uint32_t hidden = 3U;
    const size_t steps = 4U;

    std::vector<float> w_data = weights(4U * hidden * input_size, 4);
    std::vector<float> r_data = weights(4U * hidden * hidden, 5);
    std::vector<float> state_h(hidden, 0.0F);
    std::vector<float> state_c(hidden, 0.0F);
    std::vector<double> expected_h(hidden, 0.0);
    std::vector<double> expected_c(hidden, 0.0);

    infr_tensor w = make_tensor3(w_data.data(), 1U, 4U * hidden, input_size);
    infr_tensor r = make_tensor3(r_data.data(), 1U, 4U * hidden, hidden);
    infr_tensor h = make_tensor3(state_h.data(), 1U, 1U, hidden);
    infr_tensor c = make_tensor3(state_c.data(), 1U, 1U, hidden);
    infr_lstm_params params{};
    params.hidden = hidden;
    params.dirs = 1U;

    const std::vector<double> wd(w_data.begin(), w_data.end());
    const std::vector<double> rd(r_data.begin(), r_data.end());

    float bytes[24] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));

    for (size_t t = 0; t < steps; ++t) {
        std::vector<float> x_data = {static_cast<float>(t) * 0.5F, 1.0F - (static_cast<float>(t) * 0.25F)};
        infr_tensor x = make_tensor(x_data.data(), 1U, input_size);
        ASSERT_EQ(INFR_OK, infr_lstm_f32(&x, &w, &r, nullptr, &h, &c, nullptr, &params, &h, &c, &ws));

        const std::vector<double> xr(x_data.begin(), x_data.end());
        const Step expected = reference_step(xr, input_size, expected_h, expected_c, wd, rd, nullptr, nullptr, 0.0, hidden);
        expected_h = expected.hidden;
        expected_c = expected.cell;
        for (uint32_t j = 0U; j < hidden; ++j) {
            EXPECT_NEAR(expected_h[j], static_cast<double>(state_h[j]), 1e-6) << "step " << t;
            EXPECT_NEAR(expected_c[j], static_cast<double>(state_c[j]), 1e-6) << "step " << t;
        }
    }
}

TEST(GraphLstmF32, RejectsWhatItCannotCompute) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t input_size = 2U;
    const uint32_t hidden = 2U;
    std::vector<float> x_data(2U, 0.5F);
    std::vector<float> state(2U, 0.0F);
    std::vector<float> w_data(4U * hidden * input_size, 0.1F);
    std::vector<float> r_data(4U * hidden * hidden, 0.1F);
    std::vector<float> bias_data(8U * hidden, 0.0F);
    std::vector<float> out_data(4U, 0.0F);

    infr_tensor x = make_tensor(x_data.data(), 1U, input_size);
    infr_tensor h = make_tensor3(state.data(), 1U, 1U, hidden);
    infr_tensor c = make_tensor3(state.data(), 1U, 1U, hidden);
    infr_tensor w = make_tensor3(w_data.data(), 1U, 4U * hidden, input_size);
    infr_tensor r = make_tensor3(r_data.data(), 1U, 4U * hidden, hidden);
    infr_tensor b = make_tensor(bias_data.data(), 1U, 8U * hidden);
    infr_tensor h_out = make_tensor3(out_data.data(), 1U, 1U, hidden);
    infr_tensor c_out = make_tensor3(out_data.data(), 1U, 1U, hidden);
    infr_lstm_params params{};
    params.hidden = hidden;
    params.dirs = 1U;

    float bytes[32] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(nullptr, &w, &r, &b, &h, &c, nullptr, &params, &h_out, &c_out, &ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(&x, &w, &r, &b, &h, &c, nullptr, nullptr, &h_out, &c_out, &ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(&x, &w, &r, &b, &h, &c, nullptr, &params, &h_out, &c_out, nullptr));
    /* A NULL bias is not an error: it is ONNX's "not specified" and the sequence test above runs on
     * it. Asserting the opposite here is what the first version of this test did.
     *
     * NULL 偏置不是错误：它是 ONNX 的"未指定"，上面的序列用例就跑在它上面。这个测试的第一版
     * 断言的恰好相反。 */

    /* `direction != forward` is refused rather than silently half-done: a bidirectional model that
     * ran one direction would produce plausible numbers for half the outputs.
     *
     * `direction != forward` 是拒绝而不是悄悄做一半：双向模型只跑一个方向，会产出一半看起来
     * 合理的输出。 */
    infr_lstm_params bidirectional{};
    bidirectional.hidden = hidden;
    bidirectional.dirs = 2U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_lstm_f32(&x, &w, &r, &b, &h, &c, nullptr, &bidirectional, &h_out, &c_out, &ws));

    infr_lstm_params no_dirs{};
    no_dirs.hidden = hidden;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_lstm_f32(&x, &w, &r, &b, &h, &c, nullptr, &no_dirs, &h_out, &c_out, &ws));

    /* A zero hidden width is not a shape we can compute, and a workspace that cannot hold two gate
     * rows is a caller error, not something to paper over.
     *
     * 隐藏宽度为零不是能算的形状，而放不下两行门的临时空间是调用方的错误，不该糊过去。 */
    infr_lstm_params zero_hidden{};
    zero_hidden.hidden = 0U;
    zero_hidden.dirs = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(&x, &w, &r, &b, &h, &c, nullptr, &zero_hidden, &h_out, &c_out, &ws));

    float tiny[4] = {};
    infr_workspace small_ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&small_ws, tiny, sizeof(tiny)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_lstm_f32(&x, &w, &r, &b, &h, &c, nullptr, &params, &h_out, &c_out, &small_ws));

    /* The rank-2 spelling of `W` is not accepted: ONNX's `W` carries the direction axis, and two
     * spellings of one shape is how a shape bug hides.
     *
     * 不接受 `W` 的秩 2 写法：ONNX 的 `W` 带方向轴，而一个形状两种写法正是形状 bug 藏身的方式。 */
    infr_tensor flat_w = make_tensor(w_data.data(), 4U * hidden, input_size);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(&x, &flat_w, &r, &b, &h, &c, nullptr, &params, &h_out, &c_out, &ws));

    /* One gate row short is a caller bug that would otherwise be read out of bounds.
     *
     * 少一个门行是调用方的 bug，否则会被越界读。 */
    infr_tensor short_w = make_tensor3(w_data.data(), 1U, (4U * hidden) - 1U, input_size);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(&x, &short_w, &r, &b, &h, &c, nullptr, &params, &h_out, &c_out, &ws));

    /* `B` is `[dirs, 8*hidden]`; the pre-summed `4*hidden` form is no longer a second spelling.
     *
     * `B` 是 `[dirs, 8*hidden]`；预先相加的 `4*hidden` 形式不再是第二种写法。 */
    infr_tensor short_b = make_tensor(bias_data.data(), 1U, 4U * hidden);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(&x, &w, &r, &short_b, &h, &c, nullptr, &params, &h_out, &c_out, &ws));

    /* `P` is `[dirs, 3*hidden]`, order `i, o, f`.
     *
     * `P` 是 `[dirs, 3*hidden]`，顺序 `i, o, f`。 */
    infr_tensor short_p = make_tensor(bias_data.data(), 1U, hidden);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(&x, &w, &r, nullptr, &h, &c, &short_p, &params, &h_out, &c_out, &ws));

    /* A negative clip threshold is not "no clipping"; ONNX spells that as absent.
     *
     * 负的钳位阈值不是"不钳位"；ONNX 用"不出现"来表达这件事。 */
    infr_lstm_params negative_clip{};
    negative_clip.hidden = hidden;
    negative_clip.dirs = 1U;
    negative_clip.clip = -1.0F;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_lstm_f32(&x, &w, &r, &b, &h, &c, nullptr, &negative_clip, &h_out, &c_out, &ws));

    /* An int32 input is a different operator, not a cast this one performs.
     *
     * int32 输入是另一个算子，不是这个算子替调用方做的转换。 */
    infr_tensor wrong_dtype = x;
    wrong_dtype.dtype = INFR_DTYPE_I32;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_lstm_f32(&wrong_dtype, &w, &r, &b, &h, &c, nullptr, &params, &h_out, &c_out, &ws));

    /* Rank 1 is a second spelling of the same shape, and this operator accepts one spelling.
     *
     * 秩 1 是同一形状的第二种写法，而本算子只接受一种。 */
    infr_tensor flat = x;
    flat.shape.rank = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_f32(&flat, &w, &r, &b, &h, &c, nullptr, &params, &h_out, &c_out, &ws));
}
