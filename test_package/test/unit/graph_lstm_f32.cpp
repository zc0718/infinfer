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
 * @brief [en] `infr_lstm_f32`: one step against a double reference, a sequence, and the rejections.
 * @brief [zh] `infr_lstm_f32`：单步对着 double 参考、一个序列，以及各类拒绝。
 * @note [en] The reference is written here in `double` from the ONNX definition, gate order
 *            `i, o, f, c`. Writing it independently is the whole point: a cell that transposes a
 *            weight or swaps two gates produces numbers that look plausible, so "it ran" is not
 *            evidence.
 * @note [zh] 参考按 ONNX 的定义用 `double` 独立写在这里，门序 `i, o, f, c`。独立写出来才是重点：
 *            把权重转置了、或者把两个门对调的单元会产出看起来合理的数字，所以"它跑通了"不算证据。
 * @since 0.2.0
 */

namespace {

infr_tensor make_tensor(float* data, uint32_t rows, uint32_t cols) {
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

/** The reference step, written from the definition rather than from the implementation. */
Step reference_step(const std::vector<double>& x, size_t input_size, const std::vector<double>& h,
                    const std::vector<double>& c, const std::vector<double>& w, const std::vector<double>& r,
                    const std::vector<double>* b, size_t hidden) {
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
            total += (*b)[g];
        }
        z[g] = total;
    }
    const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    Step out;
    out.hidden.assign(hidden, 0.0);
    out.cell.assign(hidden, 0.0);
    for (size_t j = 0; j < hidden; ++j) {
        const double i_gate = sigmoid(z[j]);                      /* input  */
        const double o_gate = sigmoid(z[hidden + j]);             /* output */
        const double f_gate = sigmoid(z[(2U * hidden) + j]);      /* forget */
        const double candidate = std::tanh(z[(3U * hidden) + j]); /* cell   */
        const double cell = (f_gate * c[j]) + (i_gate * candidate);
        out.cell[j] = cell;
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
    std::vector<float> b_data = weights(4U * hidden, 3);
    std::vector<float> h_out((batch * hidden), 0.0F);
    std::vector<float> c_out((batch * hidden), 0.0F);

    infr_tensor x = make_tensor(x_data.data(), batch, input_size);
    infr_tensor h = make_tensor(h_data.data(), batch, hidden);
    infr_tensor c = make_tensor(c_data.data(), batch, hidden);
    infr_tensor w = make_tensor(w_data.data(), 4U * hidden, input_size);
    infr_tensor r = make_tensor(r_data.data(), 4U * hidden, hidden);
    infr_tensor b = make_tensor(b_data.data(), 1U, 4U * hidden);
    infr_tensor h_next = make_tensor(h_out.data(), batch, hidden);
    infr_tensor c_next = make_tensor(c_out.data(), batch, hidden);
    infr_lstm_params params{};
    params.hidden = hidden;

    float bytes[16] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    ASSERT_EQ(INFR_OK, infr_lstm_f32(&x, &h, &c, &w, &r, &b, &params, &h_next, &c_next, &ws));

    const std::vector<double> wd(w_data.begin(), w_data.end());
    const std::vector<double> rd(r_data.begin(), r_data.end());
    const std::vector<double> bd(b_data.begin(), b_data.end());
    for (uint32_t n = 0U; n < batch; ++n) {
        const std::vector<double> xr(x_data.begin() + (n * input_size), x_data.begin() + ((n + 1U) * input_size));
        const std::vector<double> hr(h_data.begin() + (n * hidden), h_data.begin() + ((n + 1U) * hidden));
        const std::vector<double> cr(c_data.begin() + (n * hidden), c_data.begin() + ((n + 1U) * hidden));
        const Step expected = reference_step(xr, input_size, hr, cr, wd, rd, &bd, hidden);
        for (uint32_t j = 0U; j < hidden; ++j) {
            EXPECT_NEAR(expected.hidden[j], static_cast<double>(h_out[(n * hidden) + j]), 1e-6)
                << "batch " << n << " hidden " << j;
            EXPECT_NEAR(expected.cell[j], static_cast<double>(c_out[(n * hidden) + j]), 1e-6)
                << "batch " << n << " cell " << j;
        }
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

    infr_tensor w = make_tensor(w_data.data(), 4U * hidden, input_size);
    infr_tensor r = make_tensor(r_data.data(), 4U * hidden, hidden);
    infr_tensor h = make_tensor(state_h.data(), 1U, hidden);
    infr_tensor c = make_tensor(state_c.data(), 1U, hidden);
    infr_lstm_params params{};
    params.hidden = hidden;

    const std::vector<double> wd(w_data.begin(), w_data.end());
    const std::vector<double> rd(r_data.begin(), r_data.end());

    float bytes[24] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));

    for (size_t t = 0; t < steps; ++t) {
        std::vector<float> x_data = {static_cast<float>(t) * 0.5F, 1.0F - (static_cast<float>(t) * 0.25F)};
        infr_tensor x = make_tensor(x_data.data(), 1U, input_size);
        ASSERT_EQ(INFR_OK, infr_lstm_f32(&x, &h, &c, &w, &r, nullptr, &params, &h, &c, &ws));

        const std::vector<double> xr(x_data.begin(), x_data.end());
        const Step expected = reference_step(xr, input_size, expected_h, expected_c, wd, rd, nullptr, hidden);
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
    std::vector<float> bias_data(4U * hidden, 0.0F);
    std::vector<float> out(2U, 0.0F);

    infr_tensor x = make_tensor(x_data.data(), 1U, input_size);
    infr_tensor h = make_tensor(state.data(), 1U, hidden);
    infr_tensor c = make_tensor(state.data(), 1U, hidden);
    infr_tensor w = make_tensor(w_data.data(), 4U * hidden, input_size);
    infr_tensor r = make_tensor(r_data.data(), 4U * hidden, hidden);
    infr_tensor b = make_tensor(bias_data.data(), 1U, 4U * hidden);
    infr_tensor h_out = make_tensor(out.data(), 1U, hidden);
    infr_tensor c_out = make_tensor(out.data(), 1U, hidden);
    infr_lstm_params params{};
    params.hidden = hidden;

    float bytes[16] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_f32(nullptr, &h, &c, &w, &r, &b, &params, &h_out, &c_out, &ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_f32(&x, &h, &c, &w, &r, &b, nullptr, &h_out, &c_out, &ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_f32(&x, &h, &c, &w, &r, &b, &params, &h_out, &c_out, nullptr));
    /* A NULL bias is not an error: it is the documented "no bias" spelling, and the sequence test
     * above runs on it. Asserting the opposite here is what the first version of this test did.
     *
     * NULL 偏置不是错误：它是文档化的"无偏置"写法，上面的序列用例就跑在它上面。这个测试的第一版
     * 断言的恰好相反。 */

    /* A zero hidden width is not a shape we can compute, and a workspace that cannot hold two gate
     * rows is a caller error, not something to paper over.
     *
     * 隐藏宽度为零不是能算的形状，而放不下两行门的临时空间是调用方的错误，不该糊过去。 */
    infr_lstm_params zero_hidden{};
    zero_hidden.hidden = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_f32(&x, &h, &c, &w, &r, &b, &zero_hidden, &h_out, &c_out, &ws));

    float tiny[4] = {};
    infr_workspace small_ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&small_ws, tiny, sizeof(tiny)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_lstm_f32(&x, &h, &c, &w, &r, &b, &params, &h_out, &c_out, &small_ws));

    /* The weight matrix has to be `[4*hidden, input_size]`; one row short is a caller bug that
     * would otherwise be read out of bounds.
     *
     * 权重矩阵必须是 `[4*hidden, input_size]`；少一行是调用方的 bug，否则会被越界读。 */
    infr_tensor short_w = make_tensor(w_data.data(), (4U * hidden) - 1U, input_size);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_f32(&x, &h, &c, &short_w, &r, &b, &params, &h_out, &c_out, &ws));

    /* An int32 input is a different operator, not a cast this one performs.
     *
     * int32 输入是另一个算子，不是这个算子替调用方做的转换。 */
    infr_tensor wrong_dtype = x;
    wrong_dtype.dtype = INFR_DTYPE_I32;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_lstm_f32(&wrong_dtype, &h, &c, &w, &r, &b, &params, &h_out, &c_out, &ws));

    /* Rank 1 is a second spelling of the same shape, and this operator accepts one spelling.
     *
     * 秩 1 是同一形状的第二种写法，而本算子只接受一种。 */
    infr_tensor flat = x;
    flat.shape.rank = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_lstm_f32(&flat, &h, &c, &w, &r, &b, &params, &h_out, &c_out, &ws));
}
